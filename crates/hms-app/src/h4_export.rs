//! #h4-export  Headless, read-only Halo 4 asset exporter for the offline "H4 -> Reach" library
//! importer (Cortex Infinity's swap pipelines). No window, no GPU, never writes to a cache.
//!
//!   hms-app --h4-export list   <map>                       objects with a render model + sbsp
//!                                                           materials ranked by world area (JSON)
//!   hms-app --h4-export export <map> <outdir> [opts]       write the files below
//!       --models <substr,...>   render models whose mode / object tag name contains a substring
//!       --bsp                   every BSP material (+ its area) and its bitmaps
//!       --bsp-geometry          also the BSP meshes (world space) per material, for previews
//!       --materials <substr,..> only BSP materials whose name contains a substring
//!       --no-bitmaps            materials.json only (surveys)
//!
//!   hms-app --h4-export models <map> <store> [keys.txt]    every `mode` tag of the map: writes
//!       <store>/maps/<map file stem>.json (inventory: models, materials, bitmap references) and, for the model keys
//!       listed in keys.txt, <store>/models/<key>/{model.json, geom.bin}: the NATIVE vertex buffers (skin indices /
//!       weights included) + triangle lists. Nothing that exists is rewritten. Materials and bitmaps are keyed by
//!       map-independent 64-bit ids (bitmap id = FNV-1a of the lower-case tag name = the `h4_bitmap_<id>` entry).
//!
//! <map> is a path or a bare Halo 4 / Halo 2 Anniversary map name (`ca_forge_ravine`, `ca_relic`); `--h2a-export` is an alias.
//! Output (all little-endian):
//!   materials.json  {mat tag idx: {name, mats, kind, blend, layer_blend, bools, textures[], floats[]}}
//!   bitmaps.json    {bitm tag idx: {name, w, h, levels, format, dxgi, usage, file}}
//!   bitmaps/<idx>_<basename>.dds   the largest mip chain the cache ships (DX10 header, raw blocks;
//!                                   BC7 / BC6H / BC4 included: the DXGI byte is the resource's own)
//!   models/<safe mode name>/model.json + geom.bin   every mesh (all LODs / permutations):
//!       per vertex 13 f32 = pos3 normal3 uv2 tangent4 blend1, then u32 triangle-list indices;
//!       parts {material, start, count}, regions / permutations (mesh ranges), nodes, markers
//!   bsp.json        per sbsp: material -> world-space area, triangle count, steep share
//!   bsp_geom/<sbsp>_<mat idx>.bin  (with --bsp-geometry) world-space triangles of that material:
//!       per vertex 13 f32 (same layout), u32 indices.
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::h4::cache::{ByteRead, H4Cache};
use crate::h4::{bitmaps, geometry, materials, objects};

pub const USAGE: &str = "usage: hms-app --h4-export list <map> | export <map> <outdir> [--models a,b] [--bsp] [--bsp-geometry] [--materials a,b]";

fn resolve_map(p: &str) -> Result<PathBuf> {
    let path = Path::new(p);
    if path.is_file() { return Ok(path.to_path_buf()); }
    // Halo 4 first, then Halo 2 Anniversary MP (groundhog: the same H4-derived cache format, read by the same reader)
    let stem = p.trim_end_matches(".map");
    let dirs: Vec<PathBuf> = [crate::h4::cache::maps_dir(), crate::h4::cache::h2a_maps_dir()].into_iter().flatten().collect();
    for dir in &dirs {
        let q = dir.join(format!("{stem}.map"));
        if q.is_file() { return Ok(q); }
    }
    bail!("{p}: not a file and not in {:?}", dirs)
}

fn safe(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' { c } else { '_' }).collect()
}
fn base(s: &str) -> &str { s.rsplit('\\').next().unwrap_or(s) }

pub fn cli(args: &[String]) -> i32 {
    let r = match args.first().map(|s| s.as_str()) {
        Some("library-bitmaps") if args.len() == 3 => library_bitmaps(&args[1], Path::new(&args[2])),
        Some("list") if args.len() >= 2 => list(&args[1]),
        Some("models") if args.len() >= 3 => models_native(&args[1], Path::new(&args[2]), args.get(3).map(Path::new)),
        Some("export") if args.len() >= 3 => export(&args[1], Path::new(&args[2]), &args[3..]),
        _ => { eprintln!("{USAGE}"); return 2; }
    };
    match r { Ok(()) => 0, Err(e) => { eprintln!("h4-export: {e:#}"); 1 } }
}

// ------------------------------------------------------------------------------------ bitmaps

/// (block bytes or bytes per pixel, compressed) for a DXGI format.
fn dxgi_desc(dxgi: u32) -> Option<(usize, bool)> {
    Some(match dxgi {
        70..=72 | 79..=81 => (8, true),          // BC1, BC4
        73..=78 | 82..=84 | 94..=99 => (16, true), // BC2 BC3 BC5 BC6H BC7
        87 | 88 | 90 | 91 | 27..=29 | 24 | 26 => (4, false),
        10 | 11 | 13 => (8, false),              // R16G16B16A16
        2 => (16, false),                        // R32G32B32A32_FLOAT
        49..=52 => (2, false),                   // R8G8
        61..=65 => (1, false),                   // R8, A8
        85 | 86 => (2, false),                   // B5G6R5 / B5G5R5A1
        _ => return None,
    })
}
/// Fallback when the resource has no DXGI byte: the engine bitmap format enum.
fn format_dxgi(format: i16) -> Option<u32> {
    Some(match format { 14 => 71, 15 => 74, 16 => 77, 38 => 84, 36 => 80, 11 => 87, 22 => 51, 30 => 11, _ => return None })
}
fn level_size(w: u32, h: u32, block: usize, compressed: bool) -> usize {
    if compressed { (w.max(1).div_ceil(4) * h.max(1).div_ceil(4)) as usize * block } else { (w.max(1) * h.max(1)) as usize * block }
}

pub struct ExportedBitmap { pub dds: Vec<u8>, pub w: u32, pub h: u32, pub mips: u32, pub dxgi: u32, pub info: bitmaps::BitmapInfo, pub usage: i32 }

/// The largest 2D mip chain the cache ships for `tag` as a DDS (generalises
/// bitmaps::load_base_texture to every DXGI format, BC7 / BC6H included).
pub fn export_bitmap(c: &H4Cache, tag: usize) -> Result<ExportedBitmap> {
    let info = bitmaps::bitmap_info(c, tag).ok_or_else(|| anyhow!("no bitmap element"))?;
    if info.kind != 0 { bail!("bitmap type {} (not 2D)", info.kind); }
    let m = c.tag_meta(tag).ok_or_else(|| anyhow!("meta"))?;
    let usage = c.data().i32_at(m);
    let (_, ro) = c.block(m + bitmaps::OFF_BITM_RESOURCES).ok_or_else(|| anyhow!("no resources block"))?;
    let e = c.resource_by_id(c.data().u32_at(ro)).ok_or_else(|| anyhow!("resource id does not resolve"))?;
    if !c.kind_is(e.kind, H4Cache::RES_BITMAP) { bail!("resource type {} is not a bitmap", e.kind); }
    let dd = c.definition(e);
    let dxgi = dd.get(bitmaps::DEF_DXGI_FORMAT).map(|b| *b as u32).filter(|&v| v != 0)
        .or_else(|| format_dxgi(info.format)).ok_or_else(|| anyhow!("unknown format {}", info.format))?;
    let (block, compressed) = dxgi_desc(dxgi).ok_or_else(|| anyhow!("unsupported DXGI {dxgi} (format {})", info.format))?;
    let mut levels: Vec<(u32, u32, usize)> = Vec::new();
    let (mut w, mut h) = (info.w as u32, info.h as u32);
    for _ in 0..info.levels.clamp(1, 16) {
        levels.push((w, h, level_size(w, h, block, compressed)));
        if w <= 1 && h <= 1 { break; }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    let mut streams: Vec<(u32, usize, u32)> = Vec::new();
    for k in 0..3 {
        let size = dd.i32_at(k * 20).max(0) as usize;
        if let Some(addr) = e.fixup_at((k * 20 + 12) as u32) {
            if size > 0 { streams.push((addr >> 28, size, addr)); }
        }
    }
    let find = |nib: u32| streams.iter().find(|s| s.0 == nib).copied();
    let primary = find(4).ok_or_else(|| anyhow!("no primary stream"))?;
    let mut start_l = None;
    for l in 0..levels.len() {
        let s: usize = levels[l..].iter().map(|x| x.2).sum();
        if s == primary.1 { start_l = Some(l); break; }
    }
    if start_l.is_none() && primary.1 > 0 {
        let l = match (find(6).is_some(), find(8).is_some()) { (true, true) => 2, (true, false) => 1, _ => 0 }.min(levels.len() - 1);
        let s: usize = levels[l..].iter().map(|x| x.2).sum();
        if primary.1 > s { start_l = Some(l); }
    }
    let start_l = start_l.ok_or_else(|| anyhow!("primary stream {} B matches no mip tail ({}x{} dxgi {dxgi})", primary.1, info.w, info.h))?;
    let mut chunks: Vec<Vec<u8>> = Vec::new();
    let mut top = start_l;
    if start_l >= 1 {
        let m0 = find(6).filter(|s| s.1 == levels[0].2).and_then(|s| c.stream_bytes(e, s.2, s.1).ok());
        let m1 = levels.get(1).and_then(|l1| find(8).filter(|s| s.1 == l1.2)).and_then(|s| c.stream_bytes(e, s.2, s.1).ok());
        match (start_l, m0, m1) {
            (2, Some(a), Some(b)) => { chunks.push(a); chunks.push(b); top = 0; }
            (2, None, Some(b)) => { chunks.push(b); top = 1; }
            (1, Some(a), _) => { chunks.push(a); top = 0; }
            _ => {}
        }
    }
    let tail_len: usize = levels[start_l..].iter().map(|x| x.2).sum();
    chunks.push(c.stream_bytes(e, primary.2, tail_len.min(primary.1))?);
    let (tw, th) = (levels[top].0, levels[top].1);
    let mips = (levels.len() - top) as u32;
    let mut dds = bitmaps::dds_header_dxt10(tw, th, mips, dxgi);
    for ch in chunks { dds.extend_from_slice(&ch); }
    Ok(ExportedBitmap { dds, w: tw, h: th, mips, dxgi, info, usage })
}

// ------------------------------------------------------------------------------------ materials

/// The postprocess texture-xform block is indexed by the texture's SAMPLER INDEX (element byte 0x13), not by the
/// element's position: `ca_forge_island` `island_terrain` has samplers 0, 2..9 (no 1) and 10 xforms with
/// xform[1] = (0, 0, 0, 0); read by position every texture after the blend map took its neighbour's tiling
/// (r_color 0x, g_color 40x instead of 120x). materials::load_material reads by position; corrected here.
fn fix_xforms(c: &H4Cache, mut m: materials::H4Material) -> materials::H4Material {
    let Some(mt) = c.tag_meta(m.mat_tag) else { return m };
    let Some((_, pe)) = c.block(mt + materials::OFF_MAT_POSTPROCESS) else { return m };
    let d = c.data();
    let (tn, tp) = c.block(pe + materials::PP_TEXTURES).unwrap_or((0, 0));
    let (xn, xp) = c.block(pe + materials::PP_TEX_XFORMS).unwrap_or((0, 0));
    for (k, t) in m.textures.iter_mut().enumerate().take(tn) {
        let slot = d.u8_at(tp + k * materials::TEX_ELEM + materials::TEX_SAMPLER_INDEX) as usize;
        if slot < xn {
            let x = xp + slot * 16;
            t.xform = [d.f32_at(x), d.f32_at(x + 4), d.f32_at(x + 8), d.f32_at(x + 12)];
        }
    }
    m
}

/// Raw postprocess texture elements (24 B each) and the xform block (16 B each), for layout checks.
fn material_raw(c: &H4Cache, mat_tag: usize) -> Value {
    let Some(mt) = c.tag_meta(mat_tag) else { return Value::Null };
    let Some((_, pe)) = c.block(mt + materials::OFF_MAT_POSTPROCESS) else { return Value::Null };
    let d = c.data();
    let hex = |o: usize, n: usize| d.get(o..o + n).map(|b| b.iter().map(|x| format!("{x:02x}")).collect::<String>()).unwrap_or_default();
    let (tn, tp) = c.block(pe + materials::PP_TEXTURES).unwrap_or((0, 0));
    let (xn, xp) = c.block(pe + materials::PP_TEX_XFORMS).unwrap_or((0, 0));
    json!({"tex": (0..tn.min(64)).map(|k| hex(tp + k * materials::TEX_ELEM, materials::TEX_ELEM)).collect::<Vec<_>>(),
           "xform": (0..xn.min(64)).map(|k| { let x = xp + k * 16; [d.f32_at(x), d.f32_at(x + 4), d.f32_at(x + 8), d.f32_at(x + 12)] }).collect::<Vec<_>>()})
}

/// HMS's decoded shading model of the material (h4::shading, read from the srf_* DXBC). The Forge Island DLC
/// copies (`srf_fi_*`) are looked up under their base family name (the copies carry the same parameter list
/// [I: names + slot counts compared, constants not disassembled]); `family_alias` records that.
fn shading_json(m: &materials::H4Material) -> Value {
    use crate::h4::shading::H4Shading;
    let mut mm = m.clone();
    let leaf = m.mats_name.rsplit('\\').next().unwrap_or("").to_ascii_lowercase();
    let alias = leaf.strip_prefix("srf_fi_").map(|r| format!("srf_{r}"));
    if let Some(a) = &alias { mm.mats_name = format!("shaders\\material_shaders\\materials\\{a}"); }
    let s = H4Shading::from_material(&mm);
    let lay = s.layered.as_ref().map(|l| json!({"blend": l.blend, "layer_co": l.layer_co, "layer_co_xform": l.layer_co_xform,
        "layer_nm": l.layer_nm, "layer_nm_xform": l.layer_nm_xform, "layer_tint": l.layer_tint, "all_detail": l.all_detail,
        "all_detail_xform": l.all_detail_xform, "blend1": l.blend1, "blend2": l.blend2, "mask_mode": l.mask_mode}));
    let snow = s.snow.as_ref().map(|w| json!({"color1_tint": w.color1_tint, "spec1_color": w.spec1_color, "spec1_intensity": w.spec1_intensity,
        "spec1_power": w.spec1_power, "bias": w.bias, "coverage_scale": w.coverage_scale, "coverage_power": w.coverage_power,
        "normal_blend": w.normal_blend, "alpha_mask_weight": w.alpha_mask_weight, "dir": w.dir}));
    let t = &s.tex;
    json!({"family": s.family, "family_alias": alias, "known": s.known, "spec_model": format!("{:?}", s.spec_model), "spec_src": format!("{:?}", s.spec_src),
        "tex": {"color": [t.color, t.color_xform], "normal": [t.normal, t.normal_xform], "normal_detail": [t.normal_detail, t.normal_detail_xform],
                "color_detail": [t.color_detail, t.color_detail_xform], "specular": [t.specular, t.specular_xform], "control": [t.control, t.control_xform],
                "self_illum": [t.self_illum, t.self_illum_xform], "color1": [t.color1, t.color1_xform], "normal1": [t.normal1, t.normal1_xform],
                "pcc": [t.pcc, t.pcc_xform]},
        "albedo_tint": s.albedo_tint, "diffuse_intensity": s.diffuse_intensity, "spec_mask_alpha_weight": s.spec_mask_alpha_weight,
        "detail_spec_weight": s.detail_spec_weight, "spec_color": s.spec_color, "spec_intensity": s.spec_intensity, "rough_min": s.rough_min,
        "rough_max": s.rough_max, "spec_tint_by_albedo": s.spec_tint_by_albedo, "diffspec": s.diffspec, "refl_tint": s.refl_tint,
        "refl_intensity": s.refl_intensity, "fresnel": [s.fresnel_scale, s.fresnel_power, s.fresnel_weight, s.fresnel_invert],
        "env_lit_by_diffuse": s.env_lit_by_diffuse, "normal_detail_strength": s.normal_detail_strength,
        "self_illum_color": s.self_illum_color, "self_illum_intensity": s.self_illum_intensity, "self_illum_mode": s.self_illum_mode,
        "layered": lay, "snow": snow})
}

fn material_json(c: &H4Cache, m: &materials::H4Material) -> Value {
    json!({"raw": material_raw(c, m.mat_tag), "shading": shading_json(m),
        "name": m.name, "mats": m.mats_name, "kind": format!("{:?}", m.kind),
        "blend": m.blend_mode_raw, "layer_blend": m.layer_blend, "pp_flags": m.pp_flags, "bools": m.bools,
        "mats_flags": m.mats_flags, "physics": m.physics, "reflected": m.names_from_reflection,
        "textures": m.textures.iter().map(|t| json!({
            "name": t.name, "bitmap": t.bitm, "bitmap_name": t.bitm.map(|b| c.tag_name(b).to_string()), "xform": t.xform,
        })).collect::<Vec<_>>(),
        "floats": m.floats.iter().map(|(n, v)| json!({"name": n, "v": v})).collect::<Vec<_>>(),
    })
}

struct Sink { out: PathBuf, mats: BTreeMap<usize, Value>, bitms: BTreeSet<usize>, no_bitmaps: bool }

impl Sink {
    fn add_material(&mut self, c: &H4Cache, mat_tag: usize) {
        if self.mats.contains_key(&mat_tag) { return; }
        let m = fix_xforms(c, materials::load_material(c, mat_tag));
        for t in &m.textures { if let Some(b) = t.bitm { self.bitms.insert(b); } }
        self.mats.insert(mat_tag, material_json(c, &m));
    }
    fn finish(&self, c: &H4Cache) -> Result<()> {
        std::fs::write(self.out.join("materials.json"), serde_json::to_vec_pretty(&self.mats)?)?;
        if self.no_bitmaps { eprintln!("h4-export: {} materials (bitmaps not written)", self.mats.len()); return Ok(()); }
        let bd = self.out.join("bitmaps");
        std::fs::create_dir_all(&bd)?;
        let mut bj = BTreeMap::new();
        let (mut ok, mut bad) = (0, 0);
        for &b in &self.bitms {
            let name = c.tag_name(b).to_string();
            match export_bitmap(c, b) {
                Ok(x) => {
                    let file = format!("{b}_{}.dds", safe(base(&name)));
                    std::fs::write(bd.join(&file), &x.dds)?;
                    bj.insert(b, json!({"name": name, "w": x.w, "h": x.h, "src_w": x.info.w, "src_h": x.info.h, "levels": x.mips,
                        "format": x.info.format, "dxgi": x.dxgi, "srgb": bitmaps::dxgi_is_srgb(x.dxgi), "usage": x.usage, "file": format!("bitmaps/{file}")}));
                    ok += 1;
                }
                Err(e) => {
                    let i = bitmaps::bitmap_info(c, b);
                    bj.insert(b, json!({"name": name, "error": format!("{e:#}"), "format": i.map(|i| i.format), "kind": i.map(|i| i.kind),
                        "dxgi": bitmaps::bitmap_dxgi(c, b)}));
                    bad += 1;
                }
            }
        }
        std::fs::write(self.out.join("bitmaps.json"), serde_json::to_vec_pretty(&bj)?)?;
        eprintln!("h4-export: {} materials, {ok} bitmaps written, {bad} skipped -> {}", self.mats.len(), self.out.display());
        Ok(())
    }
}

// ------------------------------------------------------------------------------------ models

const OBJECT_CLASSES: &[&[u8; 4]] = &[b"scen", b"bloc", b"crat", b"mach", b"ctrl", b"eqip", b"weap", b"vehi", b"bipd", b"proj", b"term", b"efsc", b"ssce", b"gint"];

/// (object tag, class, mode tag) for every object of the listed classes that has a render model.
fn object_models(c: &H4Cache) -> Vec<(usize, String, usize)> {
    let mut out = Vec::new();
    for cl in OBJECT_CLASSES {
        for t in c.find_tags(cl) {
            if let Some(mode) = objects::model_of(c, t) { out.push((t, String::from_utf8_lossy(&cl[..]).into_owned(), mode)); }
        }
    }
    out
}

fn push_vert(buf: &mut Vec<u8>, v: &geometry::H4Vertex, xf: Option<&glam::Mat4>) {
    let (p, n, t) = match xf {
        Some(m) => {
            let p = m.transform_point3(glam::Vec3::from(v.pos));
            let n = m.transform_vector3(glam::Vec3::from(v.normal)).normalize_or_zero();
            let t = m.transform_vector3(glam::Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2])).normalize_or_zero();
            (p.to_array(), n.to_array(), [t.x, t.y, t.z, v.tangent[3]])
        }
        None => (v.pos, v.normal, v.tangent),
    };
    for f in p.iter().chain(n.iter()).chain(v.uv.iter()).chain(t.iter()).chain(std::iter::once(&v.blend)) {
        buf.extend_from_slice(&f.to_le_bytes());
    }
}

fn export_model(c: &H4Cache, sink: &mut Sink, mode: usize, users: &[(usize, String)]) -> Result<String> {
    let model = objects::load_model(c, mode)?;
    let dir_name = safe(base(&model.name));
    let dir = sink.out.join("models").join(&dir_name);
    std::fs::create_dir_all(&dir)?;
    let d = c.data();
    let mm = c.tag_meta(mode).ok_or_else(|| anyhow!("mode meta"))?;
    let mut bin: Vec<u8> = Vec::new();
    let mut meshes = Vec::new();
    for (i, _) in model.meshes.iter().enumerate() {
        let info = model.mesh_info[i];
        let mut mj = json!({"index": i, "rigid_node": info.node, "vertex_type": info.vertex_type, "flags": info.flags, "index_type": info.index_type});
        match objects::decode_model_mesh(c, &model, i) {
            Ok(Some(dm)) => {
                let voff = bin.len();
                for v in &dm.verts { push_vert(&mut bin, v, None); }
                let ioff = bin.len();
                for &ix in &dm.indices { bin.extend_from_slice(&ix.to_le_bytes()); }
                mj["vertex_offset"] = json!(voff);
                mj["vertex_count"] = json!(dm.verts.len());
                mj["index_offset"] = json!(ioff);
                mj["index_count"] = json!(dm.indices.len());
                mj["parts"] = json!(dm.parts.iter().map(|p| json!({"material": p.material, "start": p.index_start, "count": p.index_count})).collect::<Vec<_>>());
            }
            Ok(None) => { mj["empty"] = json!(true); }
            Err(e) => { mj["error"] = json!(format!("{e:#}")); }
        }
        meshes.push(mj);
    }
    let mats: Vec<Value> = model.materials.iter().map(|m| {
        if let Some(t) = m { sink.add_material(c, *t); }
        json!({"mat": m, "name": m.map(|t| c.tag_name(t).to_string())})
    }).collect();
    // markers
    let mut markers = Vec::new();
    if let Some((ng, og)) = c.block(mm + crate::h4::attach::OFF_MODE_MARKER_GROUPS) {
        for gi in 0..ng.min(4096) {
            let g = og + gi * crate::h4::attach::MARKER_GROUP_ELEM;
            let sid = d.u32_at(g);
            let frames = crate::h4::attach::marker_frames_all(c, mode, sid);
            markers.push(json!({"name": c.sid(sid), "frames": frames.iter().map(|m| m.to_cols_array()).collect::<Vec<_>>()}));
        }
    }
    let regions: Vec<Value> = model.regions.iter().map(|r| json!({"name": r.name, "permutations": r.permutations.iter().map(|p| json!({
        "name": p.name, "mesh_index": p.mesh_index, "mesh_count": p.mesh_count})).collect::<Vec<_>>()})).collect();
    let nodes: Vec<Value> = model.nodes.iter().map(|n| json!({"name": n.name, "parent": n.parent, "first_child": n.first_child, "next_sibling": n.next_sibling,
        "translation": n.translation, "rotation": n.rotation, "scale": n.scale, "inverse": n.inverse})).collect();
    let users: Vec<Value> = users.iter().map(|(t, cl)| {
        let hl = objects::hlmt_of(c, *t);
        json!({"tag": t, "class": cl, "name": c.tag_name(*t), "hlmt": hl.map(|h| c.tag_name(h).to_string()),
            "default_change_colors": objects::default_change_colors(c, *t, objects::default_variant_sid(c, *t))})
    }).collect();
    let mj = json!({"tag": mode, "name": model.name, "map": c.map_name, "materials": mats, "meshes": meshes, "regions": regions,
        "lod0_meshes": model.lod0_meshes, "nodes": nodes, "markers": markers, "objects": users,
        "vertex_layout": "13 f32: pos3 normal3 uv2 tangent4 blend1 (model space, world units)"});
    std::fs::write(dir.join("model.json"), serde_json::to_vec_pretty(&mj)?)?;
    std::fs::File::create(dir.join("geom.bin"))?.write_all(&bin)?;
    Ok(dir_name)
}

// ------------------------------------------------------------------------------------ BSP

fn tri_area(a: glam::Vec3, b: glam::Vec3, c: glam::Vec3) -> (f32, f32) {
    let n = (b - a).cross(c - a);
    let l = n.length();
    (0.5 * l, if l > 0.0 { n.z / l } else { 1.0 })
}

fn bsp_pass(c: &H4Cache, sink: &mut Sink, geom: bool, filt: &[String]) -> Result<Value> {
    let mut all = Vec::new();
    for sb in c.find_tags(b"sbsp") {
        let mats = materials::load_bsp_materials(c, sb);
        let bsp = match geometry::load_bsp(c, sb) { Ok(b) => b, Err(e) => { eprintln!("  {}: {e:#}", c.tag_name(sb)); continue; } };
        // material -> (area, steep area, tris); optional geometry buffers
        let mut acc: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
        let mut gbuf: BTreeMap<usize, (Vec<u8>, Vec<u32>, u32)> = BTreeMap::new();
        let wanted = |mi: usize| -> bool {
            let n = mats.get(mi).map(|m| m.name.to_ascii_lowercase()).unwrap_or_default();
            filt.is_empty() || filt.iter().any(|f| n.contains(f.as_str()))
        };
        let mut draws: Vec<(usize, Option<glam::Mat4>)> = bsp.clusters.iter().filter(|&&m| m >= 0).map(|&m| (m as usize, None)).collect();
        for inst in &bsp.instances { if inst.mesh >= 0 { draws.push((inst.mesh as usize, Some(bsp.instance_matrix(inst)))); } }
        let mut cache_dm: BTreeMap<usize, Option<geometry::DecodedMesh>> = BTreeMap::new();
        for (mi, xf) in &draws {
            let dm = cache_dm.entry(*mi).or_insert_with(|| geometry::decode_mesh(c, &bsp, *mi).ok().flatten());
            let Some(dm) = dm.as_ref() else { continue };
            let wp: Vec<glam::Vec3> = dm.verts.iter().map(|v| { let p = glam::Vec3::from(v.pos); xf.map_or(p, |m| m.transform_point3(p)) }).collect();
            for p in &dm.parts {
                let (s, n) = (p.index_start as usize, p.index_count as usize);
                if p.material < 0 || s + n > dm.indices.len() { continue; }
                let mat = p.material as usize;
                let e = acc.entry(mat).or_default();
                for t in dm.indices[s..s + n].chunks_exact(3) {
                    let (a, b, cc) = (t[0] as usize, t[1] as usize, t[2] as usize);
                    if a >= wp.len() || b >= wp.len() || cc >= wp.len() { continue; }
                    let (ar, nz) = tri_area(wp[a], wp[b], wp[cc]);
                    e.0 += ar as f64;
                    if nz < 0.7 { e.1 += ar as f64; }
                    e.2 += 1;
                }
                if geom && wanted(mat) {
                    let g = gbuf.entry(mat).or_default();
                    let base_v = g.2;
                    // only the vertices this part references would be tighter; whole mesh is simpler
                    for v in &dm.verts { push_vert(&mut g.0, v, xf.as_ref()); }
                    g.2 += dm.verts.len() as u32;
                    for &ix in &dm.indices[s..s + n] { g.1.push(base_v + ix); }
                }
            }
        }
        let mut list = Vec::new();
        for (mi, m) in mats.iter().enumerate() {
            let (area, steep, tris) = acc.get(&mi).copied().unwrap_or_default();
            if m.mat_tag != 0 && m.name != "<null>" && wanted(mi) { sink.add_material(c, m.mat_tag); }
            let mut e = json!({"index": mi, "mat": if m.name == "<null>" { None } else { Some(m.mat_tag) }, "name": m.name, "mats": m.mats_name,
                "kind": format!("{:?}", m.kind), "area_wu2": area, "steep_share": if area > 0.0 { steep / area } else { 0.0 }, "triangles": tris});
            if let Some((vb, ib, _)) = gbuf.get(&mi) {
                let gd = sink.out.join("bsp_geom");
                std::fs::create_dir_all(&gd)?;
                let file = format!("{}_{mi}.bin", safe(base(c.tag_name(sb))));
                let mut f = std::fs::File::create(gd.join(&file))?;
                f.write_all(&(vb.len() as u32 / 52).to_le_bytes())?;
                f.write_all(&(ib.len() as u32).to_le_bytes())?;
                f.write_all(vb)?;
                for ix in ib { f.write_all(&ix.to_le_bytes())?; }
                e["geometry"] = json!(format!("bsp_geom/{file}"));
            }
            list.push(e);
        }
        all.push(json!({"sbsp": sb, "name": c.tag_name(sb), "materials": list}));
    }
    Ok(json!(all))
}

// ------------------------------------------------------------------------------------ commands

/// Export each named 2D bitmap once across installed maps, including tags unused by BSP materials.
fn library_bitmaps(map: &str, out: &Path) -> Result<()> {
    let c = H4Cache::open(&resolve_map(map)?)?;
    let mut written = 0;
    let mut skipped = 0;
    for tag in c.find_tags(b"bitm") {
        let name = c.tag_name(tag);
        if name.is_empty() { continue; }
        let hash = name.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b.to_ascii_lowercase() as u64).wrapping_mul(0x100000001b3));
        let id = format!("h4_bitmap_{hash:016x}");
        let dir = out.join(&id);
        if dir.join("entry.txt").is_file() { continue; }
        let x = match export_bitmap(&c, tag) { Ok(x) => x, Err(_) => { skipped += 1; continue } };
        std::fs::create_dir_all(&dir)?;
        let role = if x.usage == 36 || name.to_ascii_lowercase().contains("normal") { "normal" } else { "albedo" };
        let text = format!("format = rlib1\nid = {id}\nname = {}\nkind = texture\nsource = Halo 4\ntexture = texture.dds\ntexture_role = {role}\nnormal_y = down\nkeywords = {name}, {}\n", base(name), c.map_name);
        std::fs::write(dir.join("texture.dds"), x.dds)?;
        std::fs::write(dir.join("entry.tmp"), text)?;
        std::fs::rename(dir.join("entry.tmp"), dir.join("entry.txt"))?;
        written += 1;
    }
    eprintln!("{}: {written} added, {skipped} unsupported bitmap occurrences", c.map_name);
    Ok(())
}

// ------------------------------------------------------------------------------------ native model store

const OFF_MODE_NODE_MAPS: usize = 0xBC;
const FNV: u64 = 0xcbf29ce484222325;
fn fnv(h: u64, b: &[u8]) -> u64 { b.iter().fold(h, |h, x| (h ^ *x as u64).wrapping_mul(0x100000001b3)) }
fn name_id(s: &str) -> u64 { fnv(FNV, s.to_ascii_lowercase().as_bytes()) }

/// Triangle list + rewritten parts of one index buffer (the conversion objects::decode_mesh_generic does, for every vertex type).
fn triangle_list(iraw: &[u8], strip: bool, nv: u32, parts: &[geometry::Part]) -> (Vec<u32>, Vec<geometry::Part>) {
    let total = parts.iter().map(|p| p.index_start as usize + p.index_count as usize).max().unwrap_or(0);
    let wide = nv > 65535 || (total > 0 && iraw.len() >= total * 4 && iraw.len() < total * 6);
    let raw: Vec<u32> = if wide { (0..iraw.len() / 4).map(|k| iraw.u32_at(k * 4)).collect() } else { (0..iraw.len() / 2).map(|k| iraw.u16_at(k * 2) as u32).collect() };
    if !strip { return (raw, parts.to_vec()); }
    let (mut out, mut op) = (Vec::new(), Vec::new());
    for p in parts {
        let start = out.len() as u32;
        let (s, n) = (p.index_start as usize, p.index_count as usize);
        if n >= 3 && s + n <= raw.len() {
            for j in 0..n - 2 {
                let (mut a, mut b, c) = (raw[s + j], raw[s + j + 1], raw[s + j + 2]);
                if a == b || b == c || a == c || a >= nv || b >= nv || c >= nv { continue; }
                if j & 1 == 1 { std::mem::swap(&mut a, &mut b); }
                out.extend_from_slice(&[a, b, c]);
            }
        }
        op.push(geometry::Part { material: p.material, index_start: start, index_count: out.len() as u32 - start });
    }
    (out, op)
}

/// The permutation element is 28 B (name sid, i16 mesh index, i16 mesh count, 20 B more), not the 16 B that
/// objects::load_model steps by: there every permutation after a region's first reads as garbage (Elite `armor`:
/// 'ranger', '', 'wea_storm_dmr_...'), so armour sets / damage states / vehicle variants resolve to no mesh. Re-read here.
fn fix_permutations(c: &H4Cache, mut m: objects::H4Model) -> objects::H4Model {
    const ELEM: usize = 28;
    let d = c.data();
    let Some((_, or)) = c.tag_meta(m.tag).and_then(|mm| c.block(mm + objects::OFF_MODE_REGIONS)) else { return m };
    for (i, r) in m.regions.iter_mut().enumerate() {
        let Some((np, op)) = c.block(or + i * objects::REGION_ELEM + 4) else { continue };
        r.permutations = (0..np.min(4096)).map(|k| { let p = op + k * ELEM; objects::H4Permutation {
            name: c.sid(d.u32_at(p)), sid: d.u32_at(p), mesh_index: d.i16_at(p + 4), mesh_count: d.i16_at(p + 6) } }).collect();
    }
    m
}

/// One model's geom.bin (native vertex buffers, u16 / u32 triangle lists, 4-byte aligned) and its mesh table.
fn native_geometry(c: &H4Cache, model: &objects::H4Model) -> (Vec<u8>, Vec<Value>, u64) {
    let g = &model.geometry;
    let mut bin: Vec<u8> = Vec::new();
    let mut vb_at: BTreeMap<u32, usize> = BTreeMap::new();
    let mut meshes = Vec::new();
    let mut hash = FNV;
    for (i, m) in model.meshes.iter().enumerate() {
        let info = model.mesh_info[i];
        let mut mj = json!({"index": i, "rigid_node": info.node, "vertex_type": info.vertex_type, "flags": info.flags, "index_type": info.index_type});
        // decorators have NO index buffer: the vertex buffer itself is the strip (vertex type 15, vb kind 24 / 32 B)
        let no_ib = m.ib[0] < 0 && m.ib[1] < 0;
        if m.parts.is_empty() || m.vb[0] < 0 { mj["empty"] = json!(true); meshes.push(mj); continue; }
        let r = (|| -> Result<()> {
            let e = c.resources.get(g.entry).ok_or_else(|| anyhow!("geometry entry"))?;
            let vb = g.vertex_buffer(m.vb[0]).ok_or_else(|| anyhow!("vb {} out of range", m.vb[0]))?;
            let (strip, iraw) = if no_ib {
                if vb.count > 65535 { bail!("non-indexed mesh with {} vertices", vb.count); }
                let seq: Vec<u8> = (0..vb.count as u16).flat_map(|i| i.to_le_bytes()).collect();
                (match info.index_type { 3 => false, 5 => true, t => bail!("non-indexed primitive type {t}") }, seq)
            } else {
                let ib = g.ibs.get(m.ib_index() as usize).ok_or_else(|| anyhow!("ib {} out of range", m.ib_index()))?;
                (match (ib.fmt, info.index_type) { (3, _) => false, (5, _) | (_, 5) => true, (f, _) => bail!("unsupported index format {f}") },
                 c.stream_bytes(e, ib.addr, ib.size as usize)?)
            };
            if vb.stride < 36 && vb.kind != 24 { bail!("vertex type {} stride {} has no position / normal layout", vb.kind, vb.stride); }
            let (mut idx, mut parts) = triangle_list(&iraw, strip, vb.count, &m.parts);
            let len = vb.count as usize * vb.stride as usize;
            if no_ib {
                // the strip restarts by repeating VERTICES: drop the triangles with two equal positions
                let v = c.stream_bytes(e, vb.addr, len)?;
                let pos = |i: u32| { let o = i as usize * vb.stride as usize; v[o..o + 12].to_vec() };
                let (mut out, mut op) = (Vec::new(), Vec::new());
                for p in &parts {
                    let start = out.len() as u32;
                    for t in idx[p.index_start as usize..(p.index_start + p.index_count) as usize].chunks_exact(3) {
                        let (x, y, z) = (pos(t[0]), pos(t[1]), pos(t[2]));
                        if x != y && y != z && x != z { out.extend_from_slice(t); }
                    }
                    op.push(geometry::Part { material: p.material, index_start: start, index_count: out.len() as u32 - start });
                }
                idx = out;
                parts = op;
                mj["non_indexed"] = json!(true);
            }
            let voff = match vb_at.get(&vb.addr) {
                Some(&o) => o,
                None => {
                    let o = bin.len();
                    bin.extend_from_slice(&c.stream_bytes(e, vb.addr, len)?);
                    vb_at.insert(vb.addr, o);
                    o
                }
            };
            hash = fnv(hash, &bin[voff..voff + len]);
            let ioff = bin.len();
            let small = vb.count <= 65536;
            for &ix in &idx { if small { bin.extend_from_slice(&(ix.min(65535) as u16).to_le_bytes()) } else { bin.extend_from_slice(&ix.to_le_bytes()) } }
            while bin.len() % 4 != 0 { bin.push(0); }
            hash = fnv(hash, &bin[ioff..]);
            let b = &m.bounds;
            for f in b.pos_min.iter().chain(&b.pos_max).chain(&b.uv_min).chain(&b.uv_max) { hash = fnv(hash, &f.to_le_bytes()); }
            for p in &parts { hash = fnv(hash, &p.index_start.to_le_bytes()); hash = fnv(hash, &p.index_count.to_le_bytes()); }
            mj["vb_kind"] = json!(vb.kind);
            mj["stride"] = json!(vb.stride);
            mj["vertex_offset"] = json!(voff);
            mj["vertex_count"] = json!(vb.count);
            mj["index_offset"] = json!(ioff);
            mj["index_count"] = json!(idx.len());
            mj["index_bytes"] = json!(if small { 2 } else { 4 });
            mj["bounds"] = json!({"flags": b.flags, "pos_min": b.pos_min, "pos_max": b.pos_max, "uv_min": b.uv_min, "uv_max": b.uv_max});
            mj["parts"] = json!(parts.iter().map(|p| json!({"material": p.material, "start": p.index_start, "count": p.index_count})).collect::<Vec<_>>());
            Ok(())
        })();
        if let Err(e) = r { mj["error"] = json!(format!("{e:#}")); }
        meshes.push(mj);
    }
    (bin, meshes, hash)
}

/// material_json with every tag index replaced by the map-independent bitmap id; (material id, json).
fn portable_material(c: &H4Cache, tag: usize, bitms: &mut BTreeMap<String, Value>) -> (u64, Value) {
    let m = fix_xforms(c, materials::load_material(c, tag));
    let mut v = material_json(c, &m);
    v.as_object_mut().unwrap().remove("raw");
    let mut id = |t: u64| -> u64 {
        let t = t as usize;
        let n = c.tag_name(t);
        let k = name_id(n);
        bitms.entry(k.to_string()).or_insert_with(|| {
            let i = bitmaps::bitmap_info(c, t);
            json!({"name": n, "kind": i.as_ref().map(|i| i.kind), "w": i.as_ref().map(|i| i.w), "h": i.as_ref().map(|i| i.h), "dxgi": bitmaps::bitmap_dxgi(c, t)})
        });
        k
    };
    for t in v["textures"].as_array_mut().unwrap() { if let Some(b) = t["bitmap"].as_u64() { t["bitmap"] = json!(id(b)); } }
    for (_, t) in v["shading"]["tex"].as_object_mut().unwrap() { if let Some(b) = t[0].as_u64() { t[0] = json!(id(b)); } }
    // the layered (terrain) block also names bitmaps by tag index; the same textures are in `textures` by name
    v["shading"]["layered"] = Value::Null;
    (fnv(FNV, v.to_string().as_bytes()), v)
}

fn models_native(map: &str, store: &Path, keys: Option<&Path>) -> Result<()> {
    let path = resolve_map(map)?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let want: BTreeSet<String> = match keys { Some(k) => std::fs::read_to_string(k)?.lines().map(|l| l.trim().to_string()).collect(), None => BTreeSet::new() };
    let c = H4Cache::open(&path)?;
    let mut users: BTreeMap<usize, Vec<(usize, String)>> = BTreeMap::new();
    for (t, cl, mode) in object_models(&c) { users.entry(mode).or_default().push((t, cl)); }
    let (mut mats, mut bitms) = (BTreeMap::<String, Value>::new(), BTreeMap::<String, Value>::new());
    let mut mat_ids: BTreeMap<usize, u64> = BTreeMap::new();
    let mut inv = Vec::new();
    let mut written = 0;
    for mode in c.find_tags(b"mode") {
        let name = c.tag_name(mode).to_string();
        let none = Vec::new();
        let us = users.get(&mode).unwrap_or(&none);
        let uj: Vec<Value> = us.iter().map(|(t, cl)| json!({"class": cl, "name": c.tag_name(*t)})).collect();
        let model = match objects::load_model(&c, mode).map(|m| fix_permutations(&c, m)) { Ok(m) => m, Err(e) => {
            // why: the resource id in the tag, whether that resource entry is live, and how many meshes the tag declares
            let mm = c.tag_meta(mode).unwrap_or(0);
            let rid = c.data().u32_at(mm + objects::OFF_MODE_GEOMETRY_RID);
            let res = c.resource_by_id(rid).map(|e| json!({"kind": e.kind, "owner": String::from_utf8_lossy(&e.owner), "segment": e.segment, "def_len": e.def_len, "live": e.is_live()}));
            let nm = c.block(mm + objects::OFF_MODE_MESHES).map_or(0, |b| b.0);
            let cnt: Vec<(usize, usize)> = (0..objects::MODE_STRUCT_SIZE).step_by(4).filter_map(|o| c.block(mm + o).map(|b| (o, b.0))).collect();
            let near = c.resources.get((rid & 0xFFFF) as usize).map(|e| json!({"datum": e.datum, "kind": e.kind, "owner": String::from_utf8_lossy(&e.owner), "segment": e.segment, "def_len": e.def_len}));
            inv.push(json!({"name": name, "objects": uj, "error": format!("{e:#}"), "rid": rid, "resource": res, "slot": near, "mesh_count": nm, "blocks": cnt}));
            continue;
        } };
        let (bin, mut meshes, hash) = native_geometry(&c, &model);
        // mode +0xBC: per-mesh node map (12 B elements, u8 block), present on skeletons too large for one bone palette
        // (Master Chief: 120 nodes): the vertex's node index goes through it. Mesh 0's map has 24 entries, its vertices use 0..23.
        if let Some((n, o)) = c.tag_meta(mode).and_then(|mm| c.block(mm + OFF_MODE_NODE_MAPS)) {
            for (i, m) in meshes.iter_mut().enumerate().take(n) {
                if let Some((k, p)) = c.block(o + i * 12) { m["node_map"] = json!(c.data().get(p..p + k).unwrap_or(&[])); }
            }
        }
        let key = format!("{}.{:08x}{:08x}", safe(base(&name)), name_id(&name) as u32, hash as u32);
        let mj: Vec<Value> = model.materials.iter().map(|m| match m {
            Some(t) => {
                let id = *mat_ids.entry(*t).or_insert_with(|| { let (id, v) = portable_material(&c, *t, &mut bitms); mats.insert(id.to_string(), v); id });
                json!({"mat": id, "name": c.tag_name(*t)})
            }
            None => json!({"mat": null, "name": null}),
        }).collect();
        // triangles per material slot over the default (permutation 0) meshes and over every mesh
        let (mut t0, mut ta): (BTreeMap<i64, u64>, BTreeMap<i64, u64>) = Default::default();
        let mut verts = 0u64;
        for (i, m) in meshes.iter().enumerate() {
            verts += m["vertex_count"].as_u64().unwrap_or(0);
            for p in m["parts"].as_array().into_iter().flatten() {
                let (s, n) = (p["material"].as_i64().unwrap_or(-1), p["count"].as_u64().unwrap_or(0) / 3);
                *ta.entry(s).or_default() += n;
                if model.lod0_meshes.contains(&i) || model.regions.is_empty() { *t0.entry(s).or_default() += n; }
            }
        }
        let errs: Vec<&Value> = meshes.iter().filter_map(|m| m.get("error")).collect();
        inv.push(json!({"name": name, "key": key, "geometry": format!("{hash:016x}"), "bytes": bin.len(), "vertices": verts, "meshes": meshes.len(),
            "tris_default": t0, "tris_all": ta, "mesh_errors": errs, "nodes": model.nodes.len(), "objects": uj, "materials": mj}));
        if !want.contains(&key) { continue; }
        let dir = store.join("models").join(&key);
        if dir.join("model.json").is_file() { continue; }
        let d = c.data();
        let mm = c.tag_meta(mode).ok_or_else(|| anyhow!("mode meta"))?;
        let mut markers = Vec::new();
        if let Some((ng, og)) = c.block(mm + crate::h4::attach::OFF_MODE_MARKER_GROUPS) {
            for gi in 0..ng.min(4096) {
                let sid = d.u32_at(og + gi * crate::h4::attach::MARKER_GROUP_ELEM);
                let fr = crate::h4::attach::marker_frames_all(&c, mode, sid);
                markers.push(json!({"name": c.sid(sid), "frames": fr.iter().map(|m| m.to_cols_array()).collect::<Vec<_>>()}));
            }
        }
        let regions: Vec<Value> = model.regions.iter().map(|r| json!({"name": r.name, "permutations": r.permutations.iter().map(|p| json!({
            "name": p.name, "mesh_index": p.mesh_index, "mesh_count": p.mesh_count})).collect::<Vec<_>>()})).collect();
        let nodes: Vec<Value> = model.nodes.iter().map(|n| json!({"name": n.name, "parent": n.parent, "first_child": n.first_child, "next_sibling": n.next_sibling,
            "translation": n.translation, "rotation": n.rotation, "scale": n.scale, "inverse": n.inverse})).collect();
        // the model variants (armour sets, vehicle loadouts) as mesh lists, once per hlmt
        let mut seen = BTreeSet::new();
        let oj: Vec<Value> = us.iter().map(|(t, cl)| {
            let hl = objects::hlmt_of(&c, *t);
            let dv = objects::default_variant_sid(&c, *t);
            let variants: Vec<Value> = match hl { Some(h) if seen.insert(h) => objects::hlmt_variant_sids(&c, h).iter().enumerate()
                .map(|(k, s)| json!({"name": c.sid(*s), "meshes": objects::variant_meshes(&c, *t, &model, Some(k))})).collect(), _ => Vec::new() };
            json!({"class": cl, "name": c.tag_name(*t), "hlmt": hl.map(|h| c.tag_name(h).to_string()), "default_variant": c.sid(dv),
                "default_change_colors": objects::default_change_colors(&c, *t, dv), "variants": variants})
        }).collect();
        let out = json!({"format": "h4native1", "name": name, "map": stem, "materials": mj, "meshes": meshes, "regions": regions,
            "lod0_meshes": if model.regions.is_empty() { (0..model.meshes.len()).collect::<Vec<_>>() } else { model.lod0_meshes.clone() },
            "nodes": nodes, "markers": markers, "objects": oj});
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("geom.bin"), &bin)?;
        std::fs::write(dir.join("model.tmp"), serde_json::to_vec(&out)?)?;
        std::fs::rename(dir.join("model.tmp"), dir.join("model.json"))?; // model.json present = the folder is complete
        written += 1;
    }
    // decorator sets: the render models' own material is the placeholder `invalid`; the texture is the `dctr` tag's:
    // LOD render models @0x00 / 0x10 / 0x20 / 0x30, bitmap @0x50
    let mut decs = Vec::new();
    for t in c.find_tags(b"dctr") {
        let Some(m) = c.tag_meta(t) else { continue };
        let lods: Vec<&str> = [0, 0x10, 0x20, 0x30].iter().filter_map(|o| c.tag_ref_of(m + o, b"mode")).map(|i| c.tag_name(i)).collect();
        let Some(i) = c.tag_ref_of(m + 0x50, b"bitm") else { continue };
        let (n, b) = (c.tag_name(i), bitmaps::bitmap_info(&c, i));
        let k = name_id(n);
        bitms.entry(k.to_string()).or_insert_with(|| json!({"name": n, "kind": b.as_ref().map(|i| i.kind), "w": b.as_ref().map(|i| i.w), "h": b.as_ref().map(|i| i.h), "dxgi": bitmaps::bitmap_dxgi(&c, i)}));
        decs.push(json!({"name": c.tag_name(t), "lods": lods, "bitmap": k}));
    }
    // bitmaps the texture library does not hold: keys.txt lines `bitmap:<decimal id>`
    let mut nb = 0;
    for (k, b) in bitms.iter_mut() {
        if !want.contains(&format!("bitmap:{k}")) { continue; }
        let f = store.join("bitmaps").join(format!("{:016x}.dds", k.parse::<u64>()?));
        if f.is_file() { continue; }
        let name = b["name"].as_str().unwrap_or("").to_string();
        let Some(t) = c.find_tags(b"bitm").into_iter().find(|&t| c.tag_name(t) == name) else { continue };
        match export_bitmap(&c, t) {
            Ok(x) => { std::fs::create_dir_all(store.join("bitmaps"))?; std::fs::write(&f, &x.dds)?; nb += 1; }
            Err(e) => b["error"] = json!(format!("{e:#}")),
        }
    }
    let md = store.join("maps");
    std::fs::create_dir_all(&md)?;
    let f = md.join(format!("{}.json", safe(&stem)));
    let t = f.with_extension("tmp");
    std::fs::write(&t, serde_json::to_vec(&json!({"map": stem, "models": inv, "materials": mats, "bitmaps": bitms, "decorators": decs}))?)?;
    std::fs::rename(&t, &f)?;
    eprintln!("h4-export: {stem}: {} mode tags, {} materials, {} bitmaps referenced, {written} models + {nb} bitmaps written", inv.len(), mats.len(), bitms.len());
    Ok(())
}

fn list(map: &str) -> Result<()> {
    let path = resolve_map(map)?;
    let c = H4Cache::open(&path)?;
    let mut by_mode: BTreeMap<usize, Vec<(usize, String)>> = BTreeMap::new();
    for (t, cl, mode) in object_models(&c) { by_mode.entry(mode).or_default().push((t, cl)); }
    let mut objs = Vec::new();
    for (mode, users) in &by_mode {
        let (meshes, bounds) = match objects::load_model(&c, *mode) {
            Ok(m) => {
                let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
                for &mi in &m.lod0_meshes { let b = &m.meshes[mi].bounds; for k in 0..3 { mn[k] = mn[k].min(b.pos_min[k]); mx[k] = mx[k].max(b.pos_max[k]); } }
                (m.meshes.len(), json!([mn, mx]))
            }
            Err(e) => (0, json!(format!("{e:#}"))),
        };
        objs.push(json!({"mode": mode, "name": c.tag_name(*mode), "meshes": meshes, "lod0_bounds": bounds,
            "objects": users.iter().map(|(t, cl)| json!({"tag": t, "class": cl, "name": c.tag_name(*t)})).collect::<Vec<_>>()}));
    }
    let mut sink = Sink { out: PathBuf::new(), mats: BTreeMap::new(), bitms: BTreeSet::new(), no_bitmaps: true };
    let bsp = bsp_pass(&c, &mut sink, false, &[])?;
    println!("{}", serde_json::to_string_pretty(&json!({"map": c.map_name, "path": path, "models": objs, "bsp": bsp}))?);
    Ok(())
}

fn export(map: &str, out: &Path, opts: &[String]) -> Result<()> {
    let path = resolve_map(map)?;
    let c = H4Cache::open(&path)?;
    std::fs::create_dir_all(out)?;
    let arg = |k: &str| opts.iter().position(|a| a == k).and_then(|i| opts.get(i + 1)).map(|s| s.split(',').map(|x| x.to_ascii_lowercase()).filter(|x| !x.is_empty()).collect::<Vec<_>>());
    let mut sink = Sink { out: out.to_path_buf(), mats: BTreeMap::new(), bitms: BTreeSet::new(), no_bitmaps: opts.iter().any(|a| a == "--no-bitmaps") };
    if let Some(filt) = arg("--models") {
        let mut by_mode: BTreeMap<usize, Vec<(usize, String)>> = BTreeMap::new();
        for (t, cl, mode) in object_models(&c) { by_mode.entry(mode).or_default().push((t, cl)); }
        // a mode with no object user can still be named directly
        for m in c.find_tags(b"mode") { by_mode.entry(m).or_default(); }
        let mut done = Vec::new();
        for (mode, users) in &by_mode {
            let names: Vec<String> = std::iter::once(c.tag_name(*mode).to_ascii_lowercase()).chain(users.iter().map(|(t, _)| c.tag_name(*t).to_ascii_lowercase())).collect();
            if !filt.iter().any(|f| names.iter().any(|n| n.contains(f.as_str()))) { continue; }
            match export_model(&c, &mut sink, *mode, users) {
                Ok(d) => done.push(json!({"mode": mode, "name": c.tag_name(*mode), "dir": format!("models/{d}")})),
                Err(e) => eprintln!("  model {}: {e:#}", c.tag_name(*mode)),
            }
        }
        eprintln!("h4-export: {} models", done.len());
        std::fs::write(out.join("models.json"), serde_json::to_vec_pretty(&done)?)?;
    }
    if opts.iter().any(|a| a == "--bsp" || a == "--bsp-geometry") {
        let filt = arg("--materials").unwrap_or_default();
        let bsp = bsp_pass(&c, &mut sink, opts.iter().any(|a| a == "--bsp-geometry"), &filt)?;
        std::fs::write(out.join("bsp.json"), serde_json::to_vec_pretty(&bsp)?)?;
    }
    std::fs::write(out.join("source.json"), serde_json::to_vec_pretty(&json!({"game": if c.engine == crate::h4::cache::Engine::H2A { "Halo 2 Anniversary" } else { "Halo 4" }, "map": c.map_name, "path": path, "exporter": "hms-app --h4-export"}))?)?;
    sink.finish(&c)
}
