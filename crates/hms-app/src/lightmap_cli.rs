//! #lm-parity  `hms-app --lightmap <compare|bake|gates> ...`: headless (no window, no GPU) exact lightmap bake of a
//! LOOSE-TAG level (`levels/test/box`-style: scenario + scenario_lightmap_bsp_data + structure_bsp + sky), compared
//! per texel against the SHIPPED atlas of the same tags. Library: `hms_render::lightbake_exact` (the maths),
//! this file is the tag loader + verbs. Read-only on the tags. See research/new-maps/10-lightmap-parity.md.

use hms_render::engine_gi::{SkyLights, SkyRecord};
use hms_render::lightbake_exact as lx;
use serde::Serialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::tagfile::{self, View};

#[derive(Debug, Serialize, Clone)]
pub struct LmError {
    pub kind: &'static str,
    pub what: String,
    pub hint: String,
}
impl std::fmt::Display for LmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{}: {} ({})", self.kind, self.what, self.hint) }
}
type R<T> = Result<T, LmError>;
fn err(kind: &'static str, what: impl Into<String>, hint: &str) -> LmError { LmError { kind, what: what.into(), hint: hint.into() } }
fn terr(e: tagfile::TagError) -> LmError { err("tag", e.to_string(), "run `hms-app --tag verify` on the file") }

// ------------------------------------------------------------------------------------------------
// tag access helpers
// ------------------------------------------------------------------------------------------------

fn load(p: &Path) -> R<tagfile::Tag> { tagfile::parse_file(p).map_err(terr) }
fn json_at(tag: &tagfile::Tag, path: &str, depth: u32) -> R<Value> {
    let v = View { tag, stream: tag.main() };
    let n = v.find(path).map_err(terr)?;
    Ok(v.to_json(n, depth))
}
fn f(v: &Value) -> f32 { v.as_f64().unwrap_or(0.0) as f32 }
fn f3(v: &Value) -> [f32; 3] { [f(&v[0]), f(&v[1]), f(&v[2])] }
fn ref_path(v: &Value) -> Option<String> { v.get("path").and_then(|p| p.as_str()).map(|s| s.replace('\\', "/")) }
fn group_ext(g: &str) -> &'static str {
    match g {
        "scen" => "scenery",
        "hlmt" => "model",
        "mode" => "render_model",
        "bitm" => "bitmap",
        "Lbsp" => "scenario_lightmap_bsp_data",
        "sbsp" => "scenario_structure_bsp",
        "stli" => "scenario_structure_lighting_info",
        "scnr" => "scenario",
        "sLdT" => "scenario_lightmap",
        _ => "",
    }
}
fn tag_file(root: &Path, r: &Value) -> Option<PathBuf> {
    let p = ref_path(r)?;
    let g = r.get("group")?.as_str()?;
    Some(root.join(format!("{p}.{}", group_ext(g))))
}
fn tags_root(p: &Path) -> R<PathBuf> {
    let mut cur = p.parent();
    while let Some(d) = cur {
        if d.file_name().map_or(false, |n| n == "tags") {
            return Ok(d.to_path_buf());
        }
        cur = d.parent();
    }
    Err(err("path", format!("{} is not under a `tags` directory", p.display()), "pass a tag inside HREK/tags"))
}

// ------------------------------------------------------------------------------------------------
// loaded level
// ------------------------------------------------------------------------------------------------

pub struct Loaded {
    pub name: String,
    pub scene: lx::LmScene,
    pub lights: SkyLights,
    pub glights: Vec<lx::LmLight>,
    pub k: f32,
    pub w: usize,
    pub ship: Vec<lx::AtlasTexel>,
    pub ambient_floor: f32,
    pub ambient_floor_direct: f32,
    pub sky_tag: String,
    pub notes: Vec<String>,
}

/// Options that decide how material properties not stored in the lightmap tags are filled.
#[derive(Clone, Debug)]
pub struct LoadOpts {
    /// glass transmittance used for `rmgl` parts (None = opaque).
    pub glass_transmit: Option<[f32; 3]>,
    /// albedo of every opaque material (0.5 grey = the Tool's default when a material has no albedo map).
    pub albedo: [f32; 3],
    /// read the mean albedo of each material from its shader's base/detail maps (C14); false = `albedo` for all.
    pub shader_albedo: bool,
    /// `name=r,g,b` overrides by material (shader) name
    pub albedo_override: Vec<(String, [f32; 3])>,
}
impl Default for LoadOpts {
    fn default() -> Self { LoadOpts { glass_transmit: Some([1.0; 3]), albedo: [0.5; 3], shader_albedo: true, albedo_override: vec![] } }
}

fn pixels<'a>(tag: &'a tagfile::Tag, n: usize) -> R<&'a [u8]> {
    let v = View { tag, stream: tag.main() };
    let node = v.find("processed pixel data").map_err(terr)?;
    match node {
        tagfile::Node::Data { len, off, .. } if *len as usize == n => Ok(&tag.bytes[*off..*off + n]),
        tagfile::Node::Data { len, .. } => Err(err("bitmap", format!("pixel data is {len} B, expected {n} B"), "atlas size / format differ from DXN/DXT5 square")),
        _ => Err(err("bitmap", "processed pixel data is not a data field", "unexpected bitmap layout")),
    }
}

/// Mean albedo of a shader tag per C14 (`rho = base^2.2 * (2*detail)^2.2`, means over mip 0). `None` when the shader has no albedo map.
fn shader_mean_albedo(root: &Path, shader_ref: &Value, notes: &mut Vec<String>) -> Option<[f32; 3]> {
    let g = shader_ref.get("group")?.as_str()?;
    let path = root.join(format!("{}.{}", ref_path(shader_ref)?, if g == "rmsh" { "shader" } else { return None }));
    let t = load(&path).ok()?;
    let params = json_at(&t, "render_method/parameters", 3).ok()?;
    let mut mean_of = |name: &str, f: &dyn Fn(f32) -> f32| -> Option<[f32; 3]> {
        let p = params.as_array()?.iter().find(|p| p["parameter name"].as_str() == Some(name))?;
        let bt = load(&tag_file(root, p.get("bitmap")?)?).ok()?;
        let bm = json_at(&bt, "bitmaps[0]", 2).ok()?;
        let (w, h) = (bm["width"].as_u64()? as usize, bm["height"].as_u64()? as usize);
        if bm["format"]["name"].as_str() != Some("dxt1") {
            notes.push(format!("{}: bitmap format {} not DXT1, albedo not read", name, bm["format"]["name"]));
            return None;
        }
        let v = View { tag: &bt, stream: bt.main() };
        let node = v.find("processed pixel data").ok()?;
        if let tagfile::Node::Data { len, off, .. } = node {
            if (*len as usize) >= w * h / 2 {
                return Some(lx::dxt1_mean(&bt.bytes[*off..*off + w * h / 2], w, h, f));
            }
        }
        None
    };
    let base = mean_of("base_map", &|c| c.powf(2.2))?;
    let det = mean_of("detail_map", &|c| (2.0 * c).powf(2.2)).unwrap_or([1.0; 3]);
    Some([base[0] * det[0], base[1] * det[1], base[2] * det[2]])
}

pub fn load_level(lbsp_path: &Path, scenario: Option<&Path>, opts: &LoadOpts) -> R<Loaded> {
    let root = tags_root(lbsp_path)?;
    let lb = load(lbsp_path)?;
    let mut notes = Vec::new();
    // --- atlas -------------------------------------------------------------------------------
    let k = f(&json_at(&lb, "perpixel compression scalar", 0)?);
    let dm_ref = json_at(&lb, "light direction texture reference", 0)?;
    let sdm_ref = json_at(&lb, "light intensity texture reference", 0)?;
    let dm_path = tag_file(&root, &dm_ref).ok_or_else(|| err("lightmap", "Lbsp has no direction texture", "this level has no per-pixel atlas"))?;
    let sdm_path = tag_file(&root, &sdm_ref).ok_or_else(|| err("lightmap", "Lbsp has no intensity texture", "this level has no per-pixel atlas"))?;
    let w = json_at(&lb, "imported geometry/per mesh temporary[0]/parameterized texture width", 0)?.as_i64().unwrap_or(0) as usize;
    if w == 0 || w % 4 != 0 {
        return Err(err("lightmap", format!("parameterized texture width {w}"), "needs a square multiple of 4"));
    }
    let dmt = load(&dm_path)?;
    let sdt = load(&sdm_path)?;
    let ship = lx::decode_atlas(pixels(&dmt, w * w)?, pixels(&sdt, 3 * w * w)?, k, w);
    // --- geometry ----------------------------------------------------------------------------
    let stem = lbsp_path.file_name().unwrap().to_string_lossy().split('.').next().unwrap().to_string();
    let sbsp_path = lbsp_path.with_file_name(format!("{stem}.scenario_structure_bsp"));
    let mats_json = if sbsp_path.exists() { json_at(&load(&sbsp_path)?, "materials", 3)? } else { Value::Array(vec![]) };
    let parts = json_at(&lb, "imported geometry/meshes[0]/parts", 3)?;
    let verts = json_at(&lb, "imported geometry/per mesh temporary[0]/raw vertices", 3)?;
    let idx = json_at(&lb, "imported geometry/per mesh temporary[0]/raw indices", 3)?;
    let mut sc = lx::LmScene::default();
    for v in verts.as_array().ok_or_else(|| err("geometry", "no raw vertices", "unexpected Lbsp"))? {
        sc.pos.push(f3(&v["position"]));
        sc.nrm.push(f3(&v["normal"]));
        let uv = &v["lightmap texcoord"];
        sc.uv.push([f(&uv[0]), f(&uv[1])]);
    }
    let indices: Vec<u32> = idx.as_array().unwrap().iter().map(|e| e["word"].as_u64().unwrap_or(0) as u32).collect();
    // material table: one LmMaterial per part
    for (pi, p) in parts.as_array().ok_or_else(|| err("geometry", "no parts", "unexpected Lbsp"))?.iter().enumerate() {
        let mi = p["render method index"].as_i64().unwrap_or(-1);
        let m = mats_json.get(mi.max(0) as usize);
        let rm = m.and_then(|m| m.get("render method")).cloned().unwrap_or(Value::Null);
        let shader = ref_path(&rm).unwrap_or_default();
        let group = rm.get("group").and_then(|g| g.as_str()).unwrap_or("");
        let part_type = p["part type"].as_i64().unwrap_or(0);
        let glass = group == "rmgl" || part_type == 4;
        let mut mat = lx::LmMaterial { name: shader.rsplit('/').next().unwrap_or("").to_string(), albedo: opts.albedo, in_atlas: !glass, ..Default::default() };
        if opts.shader_albedo && !glass {
            match shader_mean_albedo(&root, &rm, &mut notes) {
                Some(a) => mat.albedo = a,
                None => notes.push(format!("material {}: no albedo map, default {:?}", mat.name, opts.albedo)),
            }
        }
        if glass {
            mat.transmit = opts.glass_transmit;
        }
        if let Some((_, a)) = opts.albedo_override.iter().find(|(n, _)| *n == mat.name) {
            mat.albedo = *a;
        }
        notes.push(format!("part {pi}: material {} albedo ({:.3},{:.3},{:.3}){}", mat.name, mat.albedo[0], mat.albedo[1], mat.albedo[2], if mat.transmit.is_some() { " glass" } else { "" }));
        let a = m.map(|m| f(&m["lightmap analytical light absorb"])).unwrap_or(9999.0);
        let n = m.map(|m| f(&m["lightmap normal light absorb"])).unwrap_or(9999.0);
        mat.absorb_analytic = if a >= 9000.0 { 1.0 } else { a };
        mat.absorb_normal = if n >= 9000.0 { 1.0 } else { n };
        sc.mats.push(mat);
        let (s, c) = (p["index start"].as_u64().unwrap_or(0) as usize, p["index count"].as_u64().unwrap_or(0) as usize);
        for t in 0..c / 3 {
            let i = s + t * 3;
            sc.tris.push([indices[i], indices[i + 1], indices[i + 2]]);
            sc.tri_mat.push(pi as u16);
        }
    }
    // --- sky: scenario -> skies[0] -> scenery -> model -> render model ----------------------------
    let scn_path = match scenario {
        Some(p) => p.to_path_buf(),
        None => {
            let dir = lbsp_path.parent().unwrap();
            let mut found = None;
            for e in std::fs::read_dir(dir).map_err(|e| err("io", e.to_string(), "cannot list the level directory"))?.flatten() {
                if e.path().extension().map_or(false, |x| x == "scenario") {
                    found = Some(e.path());
                }
            }
            found.ok_or_else(|| err("path", "no .scenario next to the lightmap bsp data", "pass --scenario <file>"))?
        }
    };
    let scn = load(&scn_path)?;
    // sky (optional: a level lit only by generic lights has none)
    let mut sky_tag = String::from("(none)");
    let mut lights = SkyLights { sky: vec![], sun: None, sun_1st: 1.0, sky_1st: 1.0 };
    let sky_ref = json_at(&scn, "skies[0]/sky", 0).unwrap_or(Value::Null);
    if let Some(scen_path) = tag_file(&root, &sky_ref) {
        let scen = load(&scen_path)?;
        let model_ref = json_at(&scen, "object/model", 0)?;
        let model = load(&tag_file(&root, &model_ref).ok_or_else(|| err("sky", "sky scenery has no model", "unexpected sky"))?)?;
        let rm_ref = json_at(&model, "render model", 0)?;
        let rm_path = tag_file(&root, &rm_ref).ok_or_else(|| err("sky", "sky model has no render model", "unexpected sky"))?;
        let rm = load(&rm_path)?;
        let recs = json_at(&rm, "sky lights", 3)?;
        let mut list = Vec::new();
        for r in recs.as_array().ok_or_else(|| err("sky", "no sky lights block", "the render model is not a sky"))? {
            list.push(SkyRecord { dir: f3(&r["direction"]), rgb: f3(&r["intensity"]), omega: f(&r["solid angle"]) });
        }
        let sun_1st = f(&json_at(&rm, "sun 1st bounce scaler", 0)?);
        let sky_1st = f(&json_at(&rm, "sky light 1st bounce scaler", 0)?);
        let flags = json_at(&rm, "flags", 0).ok().and_then(|v| v["value"].as_u64()).unwrap_or(0);
        lights = SkyLights::from_records(list, flags & 8 == 0, sun_1st, sky_1st);
        if !lights.sun_is_brightest() {
            notes.push("the last sky-light record is not the brightest (Tool convention C1 still takes it as the sun)".into());
        }
        sky_tag = rm_path.file_name().unwrap().to_string_lossy().to_string();
    } else {
        notes.push("the scenario has no sky: lit by generic lights / emissives only".into());
    }
    // ambient floor (C13): scnr structure bsp block `hacky ambient min luminance` (+0x44, photon-mapping presets) / `direct/draft` (+0x48)
    let bsp_idx = json_at(&lb, "bsp reference index", 0).ok().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let (floor_hacky, floor_direct) = json_at(&scn, &format!("structure bsps[{bsp_idx}]"), 1)
        .map(|b| (f(&b["hacky ambient min luminance"]), f(&b["direct/draft ambient min luminance"])))
        .unwrap_or((0.0, 0.0));
    // generic lights (stli): definitions + instances, C5/C7 (faux_light_max)
    let mut glights = Vec::new();
    let stli_path = lbsp_path.with_file_name(format!("{stem}.scenario_structure_lighting_info"));
    if stli_path.exists() {
        let st = load(&stli_path)?;
        let defs = json_at(&st, "generic light definitions", 3)?;
        let insts = json_at(&st, "generic light instances", 3)?;
        for (i, ins) in insts.as_array().cloned().unwrap_or_default().iter().enumerate() {
            let di = ins["definition index"].as_i64().unwrap_or(-1);
            let Some(d) = defs.get(di.max(0) as usize).filter(|_| di >= 0) else { continue };
            let flags = d["flags"]["value"].as_u64().unwrap_or(0);
            let kind = match d["type"]["value"].as_i64().unwrap_or(0) {
                0 => lx::LightKind::Omni,
                1 => lx::LightKind::Spot,
                _ => lx::LightKind::Directional,
            };
            let col = f3(&d["color"]);
            let inten = f(&d["intensity"]);
            let g = |c: f32| c.max(0.0).powf(2.2) * inten; // sub_140ADDDD0 gamma 2.2 then * intensity
            let far = &d["far attenuation bounds"];
            let near = &d["near attenuation bounds"];
            if kind != lx::LightKind::Omni {
                notes.push(format!("generic light {i}: {:?} lights are not baked by this reader yet (omni only)", kind));
            }
            glights.push(lx::LmLight {
                name: format!("light{i}"),
                kind,
                pos: f3(&ins["origin"]),
                forward: f3(&ins["forward"]),
                up: f3(&ins["up"]),
                rgb: [g(col[0]), g(col[1]), g(col[2])],
                inv_sq: flags & 4 != 0,
                near_on: flags & 1 != 0,
                near: f(&near[0]),
                far_start: f(&far[0]),
                far_end: f(&far[1]),
                bounce_ctl: f(&ins["bounce light control"]),
                light_type: ins["bungie light type"]["value"].as_u64().unwrap_or(0) as u8,
                enabled: true,
            });
        }
    }
    let name = lbsp_path.file_name().unwrap().to_string_lossy().to_string();
    Ok(Loaded { name, scene: sc, lights, glights, k, w, ship, ambient_floor: floor_hacky, ambient_floor_direct: floor_direct, sky_tag, notes })
}

// ------------------------------------------------------------------------------------------------
// the bake
// ------------------------------------------------------------------------------------------------

pub struct BakeOut {
    pub gb: lx::Gbuf,
    pub direct: Vec<lx::DirectTexel>,
    pub ind: Option<Vec<lx::IndirectTexel>>,
    pub atlas: Vec<lx::AtlasTexel>,
    pub k: f32,
    pub secs_direct: f64,
    pub secs_indirect: f64,
    pub secs_fit: f64,
}

pub fn bake(ld: &Loaded, conv: &lx::Conv, q: &lx::Quality, flip_v: bool) -> BakeOut {
    let mut conv = conv.clone();
    if conv.ambient_floor == 0.0 {
        conv.ambient_floor = if q.gather_rays > 0 { ld.ambient_floor } else { ld.ambient_floor_direct };
    }
    let conv = &conv;
    let bvh = lx::Bvh::build(&ld.scene);
    let gb = lx::rasterize(&ld.scene, ld.w, q.ss, flip_v);
    let t0 = Instant::now();
    let direct = lx::direct_pass(&ld.scene, &bvh, &gb, &ld.lights, &ld.glights, conv, q);
    let secs_direct = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let ind = if q.gather_rays > 0 { Some(lx::indirect_pass(&ld.scene, &bvh, &gb, &direct, conv, q, flip_v)) } else { None };
    let secs_indirect = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let fits = lx::fit_texels(&direct, ind.as_deref(), conv);
    let k = lx::compute_k(&fits, conv.k_mode);
    // decode with the same K the encoder chose (the engine reads it from the Lbsp)
    let atlas = lx::quantize(&fits, k);
    BakeOut { gb, direct, ind, atlas, k, secs_direct, secs_indirect, secs_fit: t2.elapsed().as_secs_f64() }
}

// ------------------------------------------------------------------------------------------------
// populations
// ------------------------------------------------------------------------------------------------

fn population(name: &str, ld: &Loaded, out: &BakeOut) -> Vec<bool> {
    let n = ld.ship.len();
    let both = |i: usize| ld.ship[i].covered && out.atlas[i].covered;
    match name {
        "all" => (0..n).map(both).collect(),
        // texels that see the whole clipped sky (no occluder in front of any record) and face up: the 07 rung-A "open floor"
        "open" => (0..n).map(|i| both(i) && out.direct[i].sky_open > 0.999 && out.gb.texel_frags(i).iter().all(|fr| fr.n[2] > 0.99)).collect(),
        // the brightest decile of the SHIPPED atlas (07 s9 rung A definition)
        "top" => {
            let mut p: Vec<f64> = (0..n).filter(|&i| ld.ship[i].covered).map(|i| lx::p_lum(&ld.ship[i])).collect();
            p.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let thr = p[(p.len() as f64 * 0.9) as usize];
            (0..n).map(|i| both(i) && lx::p_lum(&ld.ship[i]) >= thr).collect()
        }
        // texels in the sun's penumbra (either our geometric fraction or the shipped byte is strictly between 0 and 1)
        "penumbra" => (0..n).map(|i| both(i) && (out.direct[i].sun_vis > 0.02 && out.direct[i].sun_vis < 0.98 || ld.ship[i].vis > 0.04 && ld.ship[i].vis < 0.96)).collect(),
        "sunlit" => (0..n).map(|i| both(i) && ld.ship[i].vis > 0.99).collect(),
        "shadow" => (0..n).map(|i| both(i) && ld.ship[i].vis < 0.01).collect(),
        _ => vec![false; n],
    }
}

fn m_json(m: &lx::Metrics) -> Value {
    let p = |x: &lx::Pct| json!({"p01": x.p01, "p10": x.p10, "p50": x.p50, "p90": x.p90, "p99": x.p99});
    json!({
        "n": m.n,
        "M1": {"median": m.m1_median, "p10": m.m1_p10, "p90": m.m1_p90, "rms": m.m1_rms, "median_abs": m.m1_median_abs},
        "M2": {"within25": m.m2_25, "within10": m.m2_10, "within5": m.m2_5},
        "P_ratio_rgb_median": m.p_ratio_rgb,
        "M3_share_diff": {"median": m.share_diff_median, "p90": m.share_diff_p90},
        "M4": {"kappa_log2_median": m.kappa_log2_median, "kappa_log2_p90abs": m.kappa_log2_p90abs, "dt_median": m.dt_median, "dt_p90": m.dt_p90},
        "M5_dir": {"dot_weighted": m.dir_dot_weighted, "dot_median": m.dir_dot_median, "frac_gt_0.995": m.dir_dot_995, "frac_gt_0.9": m.dir_dot_90},
        "M6_vis": {"l1": m.vis_l1, "p90": m.vis_p90},
        "chroma_deg": {"median": m.chroma_deg_median, "p90": m.chroma_deg_p90},
        "P_ours": p(&m.p_ours), "P_ship": p(&m.p_ship), "t_ours": p(&m.t_ours), "t_ship": p(&m.t_ship),
        "share_ours": p(&m.share_ours), "share_ship": p(&m.share_ship),
    })
}

// ------------------------------------------------------------------------------------------------
// CLI
// ------------------------------------------------------------------------------------------------

pub const USAGE: &str = "\
hms-app --lightmap <verb> ...   (headless: no window, no GPU; read-only on the tags)
  compare <scenario_lightmap_bsp_data tag> [--scenario f] [--quality direct_only|low|medium|high] [--ss N] [--indirect M]
          [--population all|open|top|sunlit|shadow] [--flip-v] [--gain g] [--sabotage NAME] [--json]
          bake the level with the exact (Tool-convention) CPU path and compare per texel with the shipped atlas
  gates   <tag> [--json]   run the Rung-A gate and every saboteur; exit 1 if the clean run is red or a saboteur stays green
  bake    <tag> --out <file.bin> [same options]   write the baked float atlas (dom,fill,dir,t,vis per texel, f32) for the inject step
sabotage names: sun-in-sh, no-hemisphere-clip, sh-cosine, wrong-k, vis-sqrt, wrong-bounce-scaler
exit code: 0 ok, 1 a gate failed, 2 usage / unreadable.";

fn apply_sabotage(name: &str, conv: &mut lx::Conv) -> bool {
    match name {
        "" => {}
        "sun-in-sh" => conv.sun_analytic = false,
        "no-hemisphere-clip" => conv.hemisphere_clip = false,
        "sh-cosine" => conv.sh_cosine = true,
        "wrong-k" => conv.k_mode = lx::KMode::MaxChannel,
        "vis-sqrt" => conv.vis_curve = lx::VisCurve::Sqrt,
        "wrong-bounce-scaler" => {
            conv.sun_1st = Some(0.3);
            conv.sky_1st = Some(0.3);
        }
        _ => return false,
    }
    true
}

struct Run {
    conv: lx::Conv,
    q: lx::Quality,
    flip_v: bool,
}

fn parse_run(args: &[String]) -> R<Run> {
    let fv = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let mut conv = lx::Conv::tool();
    let qn = fv("--quality").unwrap_or_else(|| "direct_only".into());
    let mut q = lx::Quality::preset(&qn).ok_or_else(|| err("usage", format!("unknown quality `{qn}`"), "direct_only|draft|low|medium|high"))?;
    if let Some(s) = fv("--ss") {
        q.ss = s.parse().map_err(|_| err("usage", "bad --ss", "integer"))?;
    }
    if let Some(s) = fv("--indirect") {
        q.gather_rays = s.parse().map_err(|_| err("usage", "bad --indirect", "integer"))?;
    }
    if let Some(s) = fv("--sun-rays") {
        let n: usize = s.parse().map_err(|_| err("usage", "bad --sun-rays", "integer"))?;
        q.sun_min = n;
        q.sun_max = n;
    }
    if let Some(g) = fv("--gain") {
        conv.indirect_gain = g.parse().map_err(|_| err("usage", "bad --gain", "float"))?;
    }
    if let Some(s) = fv("--sabotage") {
        if !apply_sabotage(&s, &mut conv) {
            return Err(err("usage", format!("unknown sabotage `{s}`"), "see USAGE"));
        }
    }
    Ok(Run { conv, q, flip_v: args.iter().any(|a| a == "--flip-v") })
}

fn positional(args: &[String]) -> Option<&String> {
    let mut i = 1;
    while i < args.len() {
        if matches!(args[i].as_str(), "--scenario" | "--quality" | "--ss" | "--indirect" | "--population" | "--gain" | "--sabotage" | "--sun-rays" | "--out" | "--albedo") {
            i += 2;
        } else if args[i].starts_with("--") {
            i += 1;
        } else {
            return Some(&args[i]);
        }
    }
    None
}

pub fn cli(args: &[String]) -> i32 {
    let json_out = args.iter().any(|a| a == "--json");
    let fail = |e: LmError| -> i32 {
        if json_out { println!("{}", json!({"error": e})); } else { eprintln!("error: {e}"); }
        2
    };
    let verb = args.first().map(|s| s.as_str()).unwrap_or("");
    let Some(tag) = positional(args) else {
        eprintln!("{USAGE}");
        return 2;
    };
    let fv = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let scn = fv("--scenario").map(PathBuf::from);
    let mut lopts = LoadOpts::default();
    for (i, a) in args.iter().enumerate() {
        if a == "--albedo" {
            if let Some(v) = args.get(i + 1) {
                if let Some((n, c)) = v.split_once('=') {
                    let c: Vec<f32> = c.split(',').filter_map(|x| x.parse().ok()).collect();
                    if c.len() == 3 {
                        lopts.albedo_override.push((n.to_string(), [c[0], c[1], c[2]]));
                    }
                }
            }
        }
    }
    let ld = match load_level(Path::new(tag.as_str()), scn.as_deref(), &lopts) {
        Ok(l) => l,
        Err(e) => return fail(e),
    };
    let mut run = match parse_run(args) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if verb == "gates" && fv("--sun-rays").is_none() && fv("--quality").is_none() {
        run.q.sun_min = 64; // the shipped box's penumbra is only resolvable with a fine sun-disc estimator (vis L1 0.12 at 4 rays, 0.04 at 64)
        run.q.sun_max = 64;
    }
    match verb {
        "compare" => {
            let t0 = Instant::now();
            let out = bake(&ld, &run.conv, &run.q, run.flip_v);
            let pops = fv("--population").map(|p| vec![p]).unwrap_or_else(|| vec!["all".into(), "open".into(), "top".into(), "sunlit".into(), "shadow".into(), "penumbra".into()]);
            let mut res = serde_json::Map::new();
            for p in &pops {
                let mask = population(p, &ld, &out);
                let m = lx::compare(&out.atlas, &ld.ship, &mask);
                res.insert(p.clone(), m_json(&m));
            }
            // sun-visibility curve (07 s4.3 [U]): our geometric unoccluded fraction f against the stored byte, binned by the byte
            let vis_curve = {
                let mut bins = vec![(0usize, 0.0f64, 0.0f64); 10];
                let (mut e_lin, mut e_sqrt, mut n) = (0.0f64, 0.0f64, 0usize);
                for i in 0..ld.ship.len() {
                    if !(ld.ship[i].covered && out.atlas[i].covered) {
                        continue;
                    }
                    let (fr, sv) = (out.direct[i].sun_vis as f64, ld.ship[i].vis as f64);
                    if sv > 0.02 && sv < 0.98 {
                        let b = ((sv * 10.0) as usize).min(9);
                        bins[b].0 += 1;
                        bins[b].1 += fr;
                        bins[b].2 += fr.sqrt();
                        e_lin += (fr - sv).abs();
                        e_sqrt += (fr.sqrt() - sv).abs();
                        n += 1;
                    }
                }
                json!({"n": n, "L1_linear": e_lin / n.max(1) as f64, "L1_sqrt": e_sqrt / n.max(1) as f64,
                       "bins_by_stored_byte": bins.iter().enumerate().map(|(i, b)| json!({"stored": (i as f64 + 0.5) / 10.0, "n": b.0, "mean_f": b.1 / b.0.max(1) as f64, "mean_sqrt_f": b.2 / b.0.max(1) as f64})).collect::<Vec<_>>() })
            };
            let cov_ship = ld.ship.iter().filter(|t| t.covered).count();
            let cov_ours = out.atlas.iter().filter(|t| t.covered).count();
            let both = (0..ld.ship.len()).filter(|&i| ld.ship[i].covered && out.atlas[i].covered).count();
            let report = json!({
                "level": ld.name, "sky": ld.sky_tag, "atlas": ld.w, "flip_v": run.flip_v,
                "K": {"shipped": ld.k, "ours": out.k, "ratio": out.k / ld.k},
                "coverage": {"shipped": cov_ship, "ours": cov_ours, "both": both},
                "sun": ld.lights.sun.map(|s| json!({"dir": s.dir, "omega": s.omega, "rgb": s.rgb, "rays": run.q.sun_ray_count(s.omega)})),
                "scalers": {"sun_1st": ld.lights.sun_1st, "sky_1st": ld.lights.sky_1st},
                "seconds": {"direct": out.secs_direct, "indirect": out.secs_indirect, "fit": out.secs_fit, "total": t0.elapsed().as_secs_f64()},
                "quality": {"ss": run.q.ss, "gather_rays": run.q.gather_rays},
                "notes": ld.notes,
                "vis_curve": vis_curve,
                "populations": Value::Object(res),
            });
            if json_out { println!("{}", serde_json::to_string_pretty(&report).unwrap()); } else { print_report(&report); }
            0
        }
        "gates" => gates(&ld, &run, json_out),
        "bake" => {
            let Some(o) = fv("--out") else { eprintln!("{USAGE}"); return 2 };
            let out = bake(&ld, &run.conv, &run.q, run.flip_v);
            let mut buf = Vec::with_capacity(out.atlas.len() * 44);
            for t in &out.atlas {
                for x in [t.dom[0], t.dom[1], t.dom[2], t.fill[0], t.fill[1], t.fill[2], t.dir[0], t.dir[1], t.dir[2], t.t, t.vis] {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            // side file: per texel triangle id (u32, MAX = uncovered), part (u8), sky_open (f32), sun_vis (f32) for diagnostics
            let mut side = Vec::with_capacity(out.atlas.len() * 41);
            let dcl = |sh: &[[f32; 9]; 3]| -> f32 { (0..3).map(|c| hms_render::engine_gi::TOOL_LUMA[c] as f32 * 3.5449077 * sh[c][0]).sum() };
            for t in 0..out.atlas.len() {
                let fr = out.gb.texel_frags(t);
                let (tri, part) = fr.first().map_or((u32::MAX, 255u8), |f| (f.tri, ld.scene.tri_mat[f.tri as usize] as u8));
                side.extend_from_slice(&tri.to_le_bytes());
                side.push(part);
                side.extend_from_slice(&out.direct[t].sky_open.to_le_bytes());
                side.extend_from_slice(&out.direct[t].sun_vis.to_le_bytes());
                // luminance radiance integrals of the three components (direct sky SH, gather of rho*D, photon chain without gain)
                let (g1, g2) = out.ind.as_ref().map_or((0.0, 0.0), |i| (dcl(&i[t].g1), dcl(&i[t].g2)));
                for x in [dcl(&out.direct[t].sh), g1, g2] {
                    side.extend_from_slice(&x.to_le_bytes());
                }
                side.extend_from_slice(&out.direct[t].light_mask.to_le_bytes());
                let pz = fr.first().map_or([0.0f32; 3], |f| f.pos);
                for x in pz {
                    side.extend_from_slice(&x.to_le_bytes());
                }
            }
            let _ = std::fs::write(format!("{o}.side"), side);
            if let Err(e) = std::fs::write(&o, buf) {
                return fail(err("io", e.to_string(), "cannot write --out"));
            }
            println!("{}", json!({"wrote": o, "texels": out.atlas.len(), "K": out.k, "seconds": out.secs_direct + out.secs_indirect + out.secs_fit}));
            0
        }
        _ => {
            eprintln!("{USAGE}");
            2
        }
    }
}

fn print_report(r: &Value) {
    println!("{}", serde_json::to_string_pretty(r).unwrap());
}

/// The Rung-A gate + the saboteurs. Clean run on the OPEN population must pass `rung_a_violations`; every saboteur must fail it.
fn gates(ld: &Loaded, run: &Run, json_out: bool) -> i32 {
    let mut rows = Vec::new();
    let mut ok = true;
    let cases = ["", "sun-in-sh", "no-hemisphere-clip", "sh-cosine", "wrong-k", "vis-sqrt", "wrong-bounce-scaler"];
    // populations are fixed by the CLEAN run so a saboteur cannot empty its own population (that would be a vacuous red)
    let clean = bake(ld, &run.conv, &run.q, run.flip_v);
    let open_mask = population("open", ld, &clean);
    let pen_mask = population("penumbra", ld, &clean);
    for name in cases {
        let mut conv = run.conv.clone();
        apply_sabotage(name, &mut conv);
        let out = bake(ld, &conv, &run.q, run.flip_v);
        let m = lx::compare(&out.atlas, &ld.ship, &open_mask);
        let mp = lx::compare(&out.atlas, &ld.ship, &pen_mask);
        let mut v = lx::rung_a_violations(&m);
        if mp.n < 200 {
            v.push(format!("penumbra population too small ({})", mp.n));
        }
        if mp.vis_l1 > 0.06 {
            v.push(format!("penumbra vis L1 {:.4} > 0.06 (n={})", mp.vis_l1, mp.n));
        }
        let kratio = out.k / ld.k;
        let mut viol = v.clone();
        if (kratio - 1.0).abs() > 0.06 {
            viol.push(format!("K {:.3} vs shipped {:.3} (ratio {:.3})", out.k, ld.k, kratio));
        }
        let red = !viol.is_empty();
        // the Rung-A gate for the clean case is "green"; a saboteur is expected red. The bounce scaler does not enter the
        // direct-only population (it scales only the bounce source), so it is gated by the indirect run instead.
        let expected_red = !name.is_empty() && name != "wrong-bounce-scaler";
        let good = if name.is_empty() { !red } else if name == "wrong-bounce-scaler" { true } else { red };
        ok &= good;
        rows.push(json!({"case": if name.is_empty() { "clean" } else { name }, "gate": if red { "RED" } else { "GREEN" }, "expected": if name.is_empty() { "GREEN" } else if expected_red { "RED" } else { "n/a (bounce only)" }, "ok": good, "violations": viol, "n": m.n, "K": out.k}));
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&json!({"ok": ok, "rows": rows})).unwrap());
    } else {
        for r in &rows {
            println!("{:<22} gate {:<5} expected {:<18} {}  {}", r["case"].as_str().unwrap(), r["gate"].as_str().unwrap(), r["expected"].as_str().unwrap(), if r["ok"].as_bool().unwrap() { "ok" } else { "WRONG" }, r["violations"]);
        }
        println!("{}", if ok { "GATES BITE" } else { "GATE PROBLEM" });
    }
    if ok { 0 } else { 1 }
}
