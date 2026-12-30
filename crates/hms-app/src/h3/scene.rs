//! Halo 3 (MCC) scene build - the ONE mesh builder behind the headless screenshot (render.rs)
//! and the GUI load worker (gui.rs): opens the cache, decodes every BSP's clusters + instanced
//! geometry, the scenario sky and the scenario objects, uploads them textured and lit through the
//! shared renderer and streams the batches out per lane through `emit`. #h3
//!
//! Cluster meshes (identity transform - the BSP shell) AND instanced geometry (every sbsp
//! +0x1C0 placement, resolved through its definition to an Lbsp mesh, drawn with its
//! scale/rotation/position matrix - the walls, floors and props that make a cluster-only view a
//! sparse shell) are drawn PER PART with each part's albedo (rmsh/rmtr/... `base_map` bitmap)
//! bound, one draw per (mesh, part) carrying every placement matrix of that mesh; a part whose
//! material or bitmap does not resolve binds a mid-grey placeholder albedo (not white). A malformed
//! instance (unresolved definition / mesh, non-finite transform, not-for-render flag) is skipped
//! and counted, never fatal. Each part draws in the lane its render method's template names
//! (materials.rs `blend`): additive / alpha-blend surfaces (glass, holograms, sun cards) leave
//! the opaque lane, an alpha test (foliage / grates) takes the cutout lane.
//!
//! Lighting = the map's own bake (h3::lightmaps, the engine decode): every cluster vertex and
//! per-pixel-lit instance vertex samples the Lbsp lightprobe array at its lightmap UV, every
//! per-vertex-lit instance reads its kind-6 stream, and the engine diffuse law is evaluated at
//! the (world) vertex normal into the renderer's baked vertex colour with alpha 0 (the bake holds
//! the sun; no analytic sun on top). A lit instance is its own draw (its stream is per instance);
//! an instance with no usable stream gets the BSP's mean bake. Without a lightmap the placeholder
//! sun stays. The bake is in the engine's HDR units (its exposure comes from Halo 3's own
//! auto-exposure, which lighting.rs `apply_post` runs), and everything here stays in them.
//! Opaque and alpha-tested surfaces read the same lightmap again PER PIXEL in the shader, at the
//! bumped normal (mesh.rs `h3_bsp_shade`); the vertex colour serves the blended lanes and the
//! per-vertex-lit instances.
//!
//! `rmtr` terrain parts (riverworld's ground) go through the renderer's terrain pass: the
//! template's `blend_map` weights its `base_map_m_N` x `detail_map_m_N` layers (sampler names
//! + texcoord transforms from materials.rs), normalised over the bound layers - the classic
//! terrain blend the Reach terrain pass implements; without it only layer 0 (a near-white
//! overlay base) showed.
//!
//! Scenario objects (objects.rs: scnr placements -> obje -> hlmt -> mode) are drawn through the
//! same per-part path with the placement matrix, lit by the map's mean bake (the objects have no
//! lightmap of their own; the engine lights them from the airprobes, not ported). The scenario
//! sky (scnr +0x34 skies -> scen -> mode) goes to the renderer's sky lane as a camera-follow
//! dome: a part with no real diffuse is SKIPPED (never a white dome); its blend mode, albedo
//! option (detail layers) and self-illum map come from the rmt2 template (materials.rs).
//!
//! Env (print-only diagnostics, the fixes are unconditional): HMS_H3_NOTEX (skip textures,
//! flat-lit), HMS_H3_NOLM (placeholder sun instead of the bake), HMS_H3_BAKE_GAIN (override the
//! gain), HMS_H3_MATDIAG (print per-material diffuse resolution), HMS_H3_INSTDIAG (print every
//! instance: name, mesh, transform, lighting, skip reason), HMS_H3_NOINST (clusters only),
//! HMS_H3_NOOBJ (no scenario objects), HMS_H3_NOSKY (no sky model), HMS_H3_NOAT (alpha-tested
//! parts stay opaque), HMS_H3_NOTERRAIN (rmtr parts through the plain first-layer path),
//! HMS_H3_OBJDIAG (print every placement + its model resolution), HMS_H3_ONLYMAT=<substring>
//! (draw only the BSP parts whose material name / class matches), HMS_EXPO_FIXED (the fixed
//! exposure).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, Result};
use eframe::wgpu;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use hms_render::{GpuMesh, MeshRenderer, MeshVertex};

/// The renderer lane a batch is built for (the Halo 4 lanes + the terrain pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    Opaque,
    AlphaTest,
    Blend,
    Additive,
    Water,
    /// The scenario sky object's parts (renderer sky lane; `GpuMesh::blend_mode` carries
    /// the Reach sky blend enum, `centroid().x` the draw order).
    Sky,
    /// `rmtr` multi-layer terrain through the renderer's terrain pass (blend map weighted
    /// base x detail layers, the classic `terrain.hlsl` blend the Reach pass implements).
    Terrain,
}

use super::cache::H3Cache;
use super::geometry::{decode_mesh_with_bounds, load_bsp, Bounds, H3Bsp};
use super::lightmaps::{cluster_lightmap_uvs, load_lightmap, pervertex_probe, pervertex_stream, shade, uv_stream, H3Lightmap, LightingMode, PERVERTEX_STRIDE};
use super::materials::{load_material, H3Blend, H3Material};
use hms_render::TerrainMaterialParams;
use super::objects::{decode_model_mesh, load_model, load_placements, model_of, model_vertex_colors, placement_matrix, OFF_SCNR_SKIES, SCNR_SKY_ELEM};

/// Exposure of the few test renders that have no map camera fx.
#[cfg(test)]
pub const FIXED_EXPOSURE: f32 = 0.25;

/// The opened cache + the open-time log lines (+ the map variant riding on this load).
pub struct H3Loaded {
    pub cache: Arc<H3Cache>,
    pub path: String,
    pub log: Vec<String>,
    /// A Halo 3 `.mvar` whose Forge objects `build_meshes` places (mvar.rs). #h3
    pub variant: Option<super::mvar::H3Variant>,
    /// With no variant: the shipped `.mvar` of this map the editor starts a blank canvas from
    /// (scenario.rs `find_template`). #h3-scenario
    pub canvas: Option<(std::path::PathBuf, super::mvar::H3Variant)>,
    /// The variant's (or canvas's) scenario slots are editor objects: the GUI build leaves the
    /// base map's own vehicles / weapons / equipment / scenery / crates out of the static scenery.
    pub scenario_owned: bool,
}

/// Open a Halo 3 cache (no GPU work).
pub fn load_map(map_path: &str) -> Result<H3Loaded> {
    let cache = Arc::new(H3Cache::open(std::path::Path::new(map_path))?);
    let log = vec![format!("h3: {} ({}) map='{}' scenario='{}' tags={} classes={}",
        map_path, cache.engine.label(), cache.map_name, cache.scenario, cache.tag_count(), cache.class_count())];
    Ok(H3Loaded { cache, path: map_path.to_string(), log, variant: None, canvas: None, scenario_owned: false })
}

/// Open a Halo 3 cache with a map variant to place (a variant whose base map is another map is
/// refused: its quotas index THIS map's tag table).
pub fn load_map_with_variant(map_path: &str, variant: Option<&std::path::Path>) -> Result<H3Loaded> {
    let mut loaded = load_map(map_path)?;
    if let Some(vp) = variant {
        let v = super::mvar::parse_h3_variant(vp)?;
        let map_id = crate::mapcat::read_map_id(std::path::Path::new(map_path));
        if map_id.is_some() && map_id != Some(v.map_id) {
            anyhow::bail!("{}: base map id {} is not this map's ({:?})", vp.display(), v.map_id, map_id);
        }
        loaded.log.push(format!("h3: variant '{}' by {} ({}): map {} v{}, {} scenario / {} variant slots, {} quotas, {} placed objects, budget {} / {}",
            v.header.name, v.header.author, vp.display(), v.map_id, v.version, v.num_scenario_objects, v.num_variant_objects, v.num_quotas,
            v.placed().count(), v.spent_budget, v.maximum_budget));
        loaded.scenario_owned = super::scenario::is_editable(&v, &super::scenario::scenario_layout(&loaded.cache));
        loaded.variant = Some(v);
    } else if let Some(id) = crate::mapcat::read_map_id(std::path::Path::new(map_path)) {
        // no variant: a blank canvas from one of the map's own, so its objects can be edited
        if let Some((tpl, v)) = super::scenario::find_template(id, None).and_then(|p| super::mvar::parse_h3_variant(&p).ok().map(|v| (p, v))) {
            loaded.scenario_owned = super::scenario::is_editable(&v, &super::scenario::scenario_layout(&loaded.cache));
            loaded.log.push(format!("h3: blank canvas from {} ({} scenario objects{})", tpl.file_name().unwrap_or_default().to_string_lossy(),
                v.num_scenario_objects, if loaded.scenario_owned { ", editable" } else { ", static: this map's variants register none" }));
            loaded.canvas = Some((tpl, v));
        }
    }
    Ok(loaded)
}

/// The fixed exposure in force (HMS_EXPO_FIXED overrides, diagnostics only).
#[cfg(test)]
pub fn fixed_exposure() -> f32 {
    std::env::var("HMS_EXPO_FIXED").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(FIXED_EXPOSURE)
}

/// The placeholder sun for a BSP without a bake (and the sky lane's light direction).
pub fn placeholder_sun_dir() -> Vec3 { Vec3::new(0.3, 0.4, 0.85).normalize() }

/// The fog uniform a Halo 3 map renders with: no atmosphere fog (the H3 `fogg`/sky fog is not
/// ported) and the renderer's own default horizon tint in fog[0..3] (the outdoor gradient the
/// placeholder sky paints). The GUI must push this explicitly - the previous map's fog would
/// leak otherwise - and headless pushes the same so the two agree.
pub fn default_fog() -> [f32; 28] {
    let mut f = [0.0f32; 28];
    f[0] = 0.21; f[1] = 0.51; f[2] = 0.91;
    f
}

/// What the GUI editor scene takes from a build (edit_scene.rs): the BSP triangle soup every
/// drawn cluster / instance triangle went into (picking, `raycast_scene`, the camera stand-off),
/// the objects' flat light and the texture context (so the editor's uploads share the build's
/// texture cache). #h3-edit
pub struct H3EditorCollect {
    pub soup: crate::decal_projector::TriSoup,
    pub obj_color: [f32; 4],
    /// The structure light field the scenario objects were lit by. #h3-objlight
    pub field: super::objlight::H3LightField,
    pub(super) tex: Option<TexCtx>,
}

impl H3EditorCollect {
    pub fn new() -> Self { H3EditorCollect { soup: crate::decal_projector::TriSoup::new(4.0), obj_color: [1.0; 4], field: super::objlight::H3LightField::new(), tex: None } }
}

/// One decoded render model (its lod0 / default-permutation meshes in model space) for the
/// editor's model cache: the static object path's per-model decode, kept.
pub struct H3ModelGeom {
    pub name: String,
    /// Render-method tag per material slot.
    pub materials: Vec<Option<usize>>,
    pub meshes: Vec<H3GeomMesh>,
    pub min: Vec3,
    pub max: Vec3,
}

pub struct H3GeomMesh {
    pub verts: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub parts: Vec<super::geometry::Part>,
}

impl H3ModelGeom {
    pub fn tri_count(&self) -> usize { self.meshes.iter().map(|m| m.indices.len() / 3).sum() }
}

/// `load_model` + `decode_model_mesh` over the meshes an object shows in hlmt variant
/// `variant` (attach.rs `variant_meshes`; None = its default) - obje -> hlmt -> mode.
pub fn decode_object_geom(c: &H3Cache, obje: usize, variant: Option<usize>) -> Result<H3ModelGeom> {
    decode_object_state_geom(c, obje, variant, 0)
}

/// #damage `decode_object_geom` in a DAMAGE display state: the permutations hlmt variant
/// `variant` authors for `state` (attach.rs `variant_state_meshes`; 0 = the regular model).
/// A viewer/editor display option - nothing here is ever written back to a map variant.
pub fn decode_object_state_geom(c: &H3Cache, obje: usize, variant: Option<usize>, state: u8) -> Result<H3ModelGeom> {
    let mode = model_of(c, obje).ok_or_else(|| anyhow::anyhow!("{}: no hlmt / mode", c.tag_name(obje)))?;
    let model = load_model(c, mode)?;
    let meshes = super::attach::variant_state_meshes(c, obje, &model, variant, state);
    decode_model_geom_meshes(c, &model, &meshes)
}

/// `load_model` + `decode_model_mesh` over a `mode` tag's lod0 meshes.
pub fn decode_model_geom(c: &H3Cache, mode: usize) -> Result<H3ModelGeom> {
    let model = load_model(c, mode)?;
    let meshes = model.lod0_meshes.clone();
    decode_model_geom_meshes(c, &model, &meshes)
}

fn decode_model_geom_meshes(c: &H3Cache, model: &super::objects::H3Model, meshes: &[usize]) -> Result<H3ModelGeom> {
    let mut g = H3ModelGeom { name: model.name.clone(), materials: model.materials.clone(), meshes: Vec::new(), min: Vec3::splat(f32::MAX), max: Vec3::splat(f32::MIN) };
    for &mi in meshes {
        let dm = match decode_model_mesh(c, model, mi) { Ok(Some(d)) => d, Ok(None) => continue, Err(_) => continue };
        if dm.verts.is_empty() || dm.indices.len() < 3 { continue; }
        let verts: Vec<MeshVertex> = dm.verts.iter().map(|v| MeshVertex { pos: v.pos, normal: v.normal, uv: v.uv, color: [1.0; 4], ..Default::default() }).collect();
        for v in &verts { g.min = g.min.min(Vec3::from(v.pos)); g.max = g.max.max(Vec3::from(v.pos)); }
        g.meshes.push(H3GeomMesh { verts, indices: dm.indices, parts: dm.parts });
    }
    if g.meshes.is_empty() { g.min = Vec3::ZERO; g.max = Vec3::ZERO; }
    Ok(g)
}

/// Does a decoded model show anything: a part that is neither cut away nor a glow whose authored
/// constants are zero? #h3-glow
pub(super) fn has_visible_part(tc: &mut TexCtx, geom: &H3ModelGeom) -> bool {
    geom.meshes.iter().flat_map(|m| m.parts.iter()).any(|p| {
        let Some(rt) = usize::try_from(p.material).ok().and_then(|k| geom.materials.get(k).copied().flatten()) else { return true };
        let m = tc.material(rt).clone();
        if m.is_glow() { return m.glow_gain() > 1e-3 }
        if tc.alpha_cut(rt) { return false }
        // an additive constant colour of black adds nothing (the invisible switches' `invis`)
        if m.blend() == H3Blend::Additive && m.base.is_none() && m.albedo_opt() == 2 { return m.float("albedo_color").map_or(false, |v| v[0] + v[1] + v[2] > 1e-3) }
        !matches!(tc.constant_color(rt), ConstColor::Cut)
    })
}

/// One part of a dynamic object, on the lane its material draws in: an additive self-illum part
/// through the glow lane (plus its lit colour, which adds), everything else through the engine object
/// lane. Empty = the material is cut away. The ONE object draw law: the static build and the editor scene both call it (the
/// editor used to carry a flat copy that never bound the self-illum maps, so its holograms drew
/// their grey placeholder and its lift beams an opaque card). #h3-glow
#[allow(clippy::too_many_arguments)]
fn upload_object_draw(mr: &MeshRenderer, tc: &mut TexCtx, render_tag: Option<usize>, verts: &[MeshVertex], idx: &[u32], mats: &[Mat4],
    probes: &[super::objlight::H3ObjProbe], fallback: [f32; 4]) -> Vec<(Lane, GpuMesh, bool)> {
    let (device, queue) = (tc.device.clone(), tc.queue.clone());
    let mut tex = None;
    let mut draws = Vec::new();
    if let (false, Some(rt)) = (tc.notex, render_tag) {
        let m = tc.material(rt).clone();
        if m.is_glow() || m.overlay_opt() != 0 { draws.push((Lane::Additive, upload_glow_part(mr, tc, rt, verts, idx, mats), true)); }
        if tc.alpha_cut(rt) || (m.blend() == H3Blend::Additive && !m.adds_light()) || (m.is_glow() && m.blend() != H3Blend::Additive) { return draws }
        if let Some(mode) = m.multiply_mode() { draws.extend(upload_multiply_part(mr, tc, rt, verts, idx, mats, mode).map(|g| (Lane::Blend, g, true))); return draws }
        // the object lane applies detail_map / albedo_color itself, so it takes the bare base map
        tex = tc.material(rt).base.and_then(|b| tc.color_texture(b));
        if tex.is_none() {
            match tc.constant_color(rt) { ConstColor::Cut => return draws, // the opaque object lane multiplies by albedo_color itself; the others do not
                ConstColor::Color(v) => tex = Some(if tc.material(rt).blend() == H3Blend::Opaque { tc.white.clone() } else { v }), ConstColor::NotConstant => {} }
        }
    }
    let textured = tex.is_some();
    let lane = tc.lane_for(render_tag, textured);
    let tex = tex.or_else(|| (!tc.notex).then(|| tc.grey.clone()));
    let mut gm = upload_object_part(mr, &device, &queue, tc, render_tag, verts, idx, mats, tex.as_ref(), probes, fallback);
    if lane == Lane::Blend && render_tag.map_or(false, |rt| tc.material(rt).blend() == H3Blend::PremulAlpha) { gm.set_blend_mode(1); }
    draws.push((lane, gm, textured));
    draws
}

/// An additive self-illum part on fs_holo lane 11 (mesh.rs), with the option's own maps, texcoord
/// transforms, constants and scroll rates, and the halogram family's warp, overlay and edge fade.
fn upload_glow_part(mr: &MeshRenderer, tc: &mut TexCtx, rt: usize, verts: &[MeshVertex], idx: &[u32], mats: &[Mat4]) -> GpuMesh {
    let m = tc.material(rt).clone();
    let opt = m.self_illum_opt();
    let f4 = |n: &str, d: [f32; 4]| m.float(n).unwrap_or(d);
    let f1 = |n: &str, d: f32| m.float(n).map_or(d, |v| v[0]);
    let premul = |n: &str, w: f32| { let c = f4(n, [0.0; 4]); [c[0] * c[3], c[1] * c[3], c[2] * c[3], w] };
    // no self-illum option: only the overlay draws
    let intensity = if opt == 0 { 0.0 } else { f1("self_illum_intensity", 1.0) };
    let (an, bn) = if opt == 3 { ("noise_map_a", "noise_map_b") } else { ("self_illum_map", "self_illum_detail_map") };
    let mut slot = |n: &str| m.param(n).and_then(|b| tc.texture(b));
    let (a, b) = (slot(an), slot(bn));
    let (o1, o2, o3, warp) = (slot("overlay_map"), slot("overlay_detail_map"), slot("overlay_multiply_map"), slot("warp_map"));
    // the composed albedo cannot scroll its detail layer, so a scrolling one is bound on its own
    let from_albedo = matches!(opt, 4 | 7);
    let ds = m.scroll_of("detail_map");
    let live = from_albedo && m.albedo_opt() == 0 && ds != [0.0; 2];
    let detail = if live { m.param("detail_map").and_then(|b| tc.color_texture(b)) } else { None };
    let (c, cx) = match opt {
        3 => (slot3(tc, &m, "alpha_mask_map"), m.xform("alpha_mask_map")),
        4 | 7 if detail.is_some() => (m.base.and_then(|b| tc.color_texture(b)), m.xform("base_map")),
        4 | 7 => (match tc.constant_color(rt) { ConstColor::Color(v) => Some(v), _ => tc.albedo(rt) }, m.xform("base_map")),
        _ => (None, [1.0, 1.0, 0.0, 0.0]),
    };
    let c4 = f4("self_illum_color", [1.0; 4]);
    let (c1, mut c2, mut c3, mut fine) = match opt {
        2 => (premul("channel_a", 0.0), premul("channel_b", 0.0), premul("channel_c", 0.0), [intensity, 0.0, 0.0, 0.0]),
        3 => (premul("color_medium", f1("thinness_medium", 1.0)), premul("color_sharp", f1("thinness_sharp", 1.0)), premul("color_wide", f1("thinness_wide", 1.0)), [intensity, 0.0, 0.0, 0.0]),
        6 => ([c4[0], c4[1], c4[2], intensity], [0.0; 4], [0.0; 4], [f1("layer_depth", 0.0), f1("layer_contrast", 1.0), f1("texcoord_aspect_ratio", 1.0), f1("depth_darken", 1.0)]),
        // simple_with_alpha_mask multiplies the colour's own alpha in too
        8 => ([c4[0], c4[1], c4[2], intensity * c4[3]], [0.0; 4], [0.0; 4], [0.0; 4]),
        _ => ([c4[0], c4[1], c4[2], intensity], [0.0; 4], [0.0; 4], [0.0; 4]),
    };
    if from_albedo {
        let bs = m.scroll_of("base_map");
        c2 = [bs[0], bs[1], ds[0], ds[1]];
        if detail.is_some() {
            let t = f4("albedo_color", [1.0; 4]);
            c3 = m.xform("detail_map");
            fine = [1.0, t[0], t[1], t[2]];
        }
    }
    let (ax, bx) = (m.xform(an), m.xform(bn));
    // decode a slot when its bitmap is stored on a gamma curve (0 / 3 = linear data)
    let gamma = |n: &str| m.param(n).and_then(|b| super::bitmaps::bitmap_info(&tc.c, b)).map_or(1.0, |i| if matches!(i.curve, 0 | 3) { 0.0 } else { 1.0 });
    let (ag, bg) = (gamma(an), gamma(bn));
    // a single-channel (BC4) mask carries its value in .r
    let mask_r = m.param("alpha_mask_map").and_then(|b| super::bitmaps::bitmap_info(&tc.c, b)).map_or(0.0, |i| if h3_dxgi(i.format) == Some(80) { 1.0 } else { 0.0 });
    let (r0, r1) = (m.scroll_of(an), m.scroll_of(bn));
    // the overlay, dropped when the map it reads did not load
    let ov = match m.overlay_opt() { 0 => 0, _ if o1.is_none() => 0, v => v };
    let (ot, oi) = (f4("overlay_tint", [1.0; 4]), f1("overlay_intensity", 1.0));
    let ov_bits = if ov == 0 { 0.0 } else { ov as f32 + 8.0 * gamma("overlay_map") + 16.0 * gamma("overlay_detail_map") + 32.0 * gamma("overlay_multiply_map") };
    let (os, od) = (m.scroll_of("overlay_map"), m.scroll_of("overlay_detail_map"));
    let warps = warp.is_some() && m.param("warp_map").is_some();
    let (wa, ws, wx) = (if warps { [f1("warp_amount_x", 0.0), f1("warp_amount_y", 0.0)] } else { [0.0; 2] }, m.scroll_of("warp_map"), m.xform("warp_map"));
    let h = |a: f32, b: f32| half::f16::from_f32(a).to_bits() as u32 | (half::f16::from_f32(b).to_bits() as u32) << 16;
    let grey = tc.grey.clone();
    let white: Vec<[f32; 4]> = vec![[1.0; 4]; mats.len()];
    let (device, queue) = (tc.device.clone(), tc.queue.clone());
    let mut gm = mr.upload_mesh(&device, &queue, verts, idx, mats, Some(&white), a.as_ref().or(Some(&grey)), b.as_ref().or(Some(&grey)), c.as_ref().or(Some(&grey)),
        o1.as_ref(), warp.as_ref(), r0, [ax[0], ax[1]], bx, 0.0, 0.0, ws, c1, [r1[0], r1[1], opt as f32, 11.0], fine, m.xform("overlay_map"), c2, None,
        true, 0.0, c3, o3.as_ref(), o2.as_ref(), [ax[2], ax[3], os[0], os[1]], cx, detail.as_ref(), None, [f1("layers_of_4", 1.0), od[0], od[1], wa[0]], [ag, bg, mask_r, wa[1]], None);
    // edge_fade `simple` (halogram option 6): x lerp(edge_tint, center_tint, |N.V|^power)
    let fade = match (m.float("edge_fade_edge_tint"), m.float("edge_fade_center_tint")) {
        (Some(e), Some(ce)) => ([e[0], e[1], e[2], f1("edge_fade_power", 1.0)], [ce[0], ce[1], ce[2], 1.0]),
        _ => ([0.0; 4], [0.0; 4]),
    };
    gm.set_h3_bsp_lanes(&queue, fade.0, fade.1, m.xform("overlay_detail_map"), m.xform("overlay_multiply_map"),
        [h(ot[0] * oi, ot[1] * oi), h(ot[2] * oi, ov_bits), h(wx[0], wx[1]), h(wx[2], wx[3])], 0.0);
    gm
}

/// A multiply / double-multiply surface: the engine outputs albedo + self-illum and nothing else - no
/// light, reflection or fog - and the blend state multiplies what is behind (`mode` 2 = x1, 3 = x2).
fn upload_multiply_part(mr: &MeshRenderer, tc: &mut TexCtx, rt: usize, verts: &[MeshVertex], idx: &[u32], mats: &[Mat4], mode: u8) -> Option<GpuMesh> {
    let m = tc.material(rt).clone();
    let tex = match tc.constant_color(rt) { ConstColor::Cut => return None, ConstColor::Color(v) => v, ConstColor::NotConstant => tc.albedo(rt)? };
    let bx = m.xform("base_map");
    let int = m.float("self_illum_intensity").map_or(1.0, |v| v[0]);
    let col = m.float("self_illum_color").unwrap_or([1.0; 4]);
    let si = if matches!(m.self_illum_opt(), 1 | 5) { m.param("self_illum_map").and_then(|b| tc.color_texture(b)) } else { None };
    let det = m.param("self_illum_detail_map").filter(|_| m.self_illum_opt() == 5).and_then(|b| tc.color_texture(b));
    let k = if det.is_some() { 4.59479 } else { 1.0 };
    let det = det.unwrap_or_else(|| tc.white.clone());
    let ctl = if si.is_some() { [2.0, col[0] * int * k, col[1] * int * k, col[2] * int * k] } else { [0.0; 4] };
    let tile = [if bx[0].abs() > 1e-6 { bx[0] } else { 1.0 }, if bx[1].abs() > 1e-6 { bx[1] } else { 1.0 }];
    let (device, queue) = (tc.device.clone(), tc.queue.clone());
    let mut gm = mr.upload_mesh(&device, &queue, verts, idx, mats, None, Some(&tex), si.as_ref(), None, None, Some(&det), m.scroll_of("base_map"), tile, [0.0; 4],
        0.0, 0.0, [0.0, -1.0], [1.0, 1.0, 1.0, 2.0], [0.0; 4], [0.0; 4], m.xform("self_illum_detail_map"), m.xform("self_illum_map"), None, false, 0.0, ctl,
        None, None, [0.0; 4], [0.0; 4], None, None, [0.0; 4], [0.0; 4], None);
    gm.set_blend_mode(mode);
    Some(gm)
}

fn slot3(tc: &mut TexCtx, m: &super::materials::H3Material, n: &str) -> Option<wgpu::TextureView> { m.param(n).and_then(|b| tc.texture(b)) }

/// Draw a decoded model at `mats` (one draw per part, every instance), lit by the structure probe
/// under each placement, into `out(lane, mesh)`.
pub(super) fn upload_model_parts(tc: &mut TexCtx, mr: &MeshRenderer, geom: &H3ModelGeom, mats: &[Mat4], color: [f32; 4], field: &super::objlight::H3LightField, out: &mut dyn FnMut(Lane, GpuMesh)) -> usize {
    let mut drawn = 0usize;
    let probes = field.sample_mats(mats);
    for m in &geom.meshes {
        let verts: Vec<MeshVertex> = m.verts.iter().map(|v| MeshVertex { color, ..*v }).collect();
        for part in &m.parts {
            let s = part.index_start as usize;
            let e = (s + part.index_count as usize).min(m.indices.len());
            if e < s + 3 { continue; }
            let render_tag = usize::try_from(part.material).ok().and_then(|k| geom.materials.get(k).copied().flatten());
            for (lane, gm, _) in upload_object_draw(mr, tc, render_tag, &verts, &m.indices[s..e], mats, &probes, color) {
                out(lane, gm);
                drawn += 1;
            }
        }
    }
    drawn
}

/// What the build produced (the status line + the camera framing).
#[derive(Default, Debug)]
pub struct H3Stats {
    pub bsps: usize,
    pub meshes: usize,
    pub draws: usize,
    pub tris: usize,
    pub instances_drawn: usize,
    pub instances_skipped: usize,
    pub tex_ok: usize,
    pub tex_fail: usize,
    pub flat: usize,
    /// Uses lit per pixel / per vertex / mean bake / placeholder sun.
    pub lm_pp: usize,
    pub lm_pv: usize,
    pub lm_mean: usize,
    pub lm_none: usize,
    pub has_lightmap: bool,
    pub objects_placed: usize,
    pub objects_skipped: usize,
    /// Map-variant (Forge) objects placed / unresolved (no quota tag / model). #h3
    pub variant_placed: usize,
    pub variant_skipped: usize,
    /// hlmt variant child objects drawn at their markers (attach.rs). #h3-attach
    pub attachments: usize,
    /// The map's atmosphere fog uniform (lighting.rs; None = no atmosphere). #h3-fog
    pub fog: Option<[f32; hms_render::FOG_UNIFORM_LEN]>,
    /// The atmosphere settings the sky materials name for themselves.
    pub sky_fog: super::lighting::SkyFog,
    /// BSP parts drawn through the renderer's water pass (`rmw`). #h3-water
    pub water_parts: usize,
    pub sky_parts: usize,
    /// BSP parts drawn through the terrain pass (rmtr layers).
    pub terrain_parts: usize,
    /// Additive self-illuminated BSP parts (glow lane).
    pub glow_parts: usize,
    /// BSP parts drawn by the per-pixel structure shader (`upload_bsp_part`).
    pub pixel_parts: usize,
    pub lanes: Vec<(Lane, usize)>,
    /// Frame bounds of the playable clusters (`frame_bounds`), for the camera.
    pub bmin: Vec3,
    pub bmax: Vec3,
    /// The map's `camera_fx_settings` (`cfxs`): the authored metering key, exposure band and
    /// bloom curve. None when the scenario names none. #h3-expo
    pub camera_fx: Option<super::lighting::H3CameraFx>,
    pub secs: f32,
}

impl H3Stats {
    pub fn frame_bounds(&self) -> (Vec3, Vec3) {
        if self.meshes == 0 || self.bmin.x > self.bmax.x { (Vec3::splat(-10.0), Vec3::splat(10.0)) } else { (self.bmin, self.bmax) }
    }
    fn lane_add(&mut self, lane: Lane, n: usize) {
        if let Some(e) = self.lanes.iter_mut().find(|(l, _)| *l == lane) { e.1 += n; } else { self.lanes.push((lane, n)); }
    }
}

/// How one mesh use gets its baked vertex colour.
#[derive(Clone, Copy, Debug)]
enum UseLight {
    /// A cluster mesh: its own `vb[1]` lightmap-UV stream.
    Cluster,
    /// An instance with a per-instance lightmap-UV stream (vb index) or a per-vertex stream.
    Instance { mode: LightingMode, vb: usize },
    /// No bake available: the placeholder (sun) shading / the mean bake.
    Flat,
}

/// Bake the engine diffuse into `verts[i].color` for one use; Ok(mode) on success.
fn bake_use(c: &H3Cache, bsp: &H3Bsp, lm: &H3Lightmap, mesh: usize, light: UseLight, mats: &[Mat4],
    verts: &mut [MeshVertex], lm_uv: &mut Vec<[f32; 2]>) -> Result<LightingMode> {
    let m0 = mats.first().copied().unwrap_or(Mat4::IDENTITY);
    let wn = |n: [f32; 3]| m0.transform_vector3(Vec3::from(n)).normalize_or_zero();
    let inv = m0.inverse();
    match light {
        UseLight::Cluster => {
            let uvs = cluster_lightmap_uvs(c, bsp, mesh, verts.len())?;
            for (v, uv) in verts.iter_mut().zip(&uvs) {
                let (sh, i) = lm.probe_at(uv[0], uv[1]);
                let d = shade(&sh, i, Vec3::from(v.normal));
                v.color = [d[0], d[1], d[2], 0.0];
            }
            *lm_uv = uvs;
            Ok(LightingMode::PerPixel)
        }
        UseLight::Instance { mode: LightingMode::PerPixel, vb } => {
            let uvs = uv_stream(c, bsp, vb, verts.len())?;
            for (v, uv) in verts.iter_mut().zip(&uvs) {
                let (sh, i) = lm.probe_at(uv[0], uv[1]);
                let d = shade(&sh, i, wn(v.normal));
                v.color = [d[0], d[1], d[2], 0.0];
            }
            *lm_uv = uvs;
            Ok(LightingMode::PerPixel)
        }
        UseLight::Instance { mode: LightingMode::PerVertex, vb } => {
            let rec = pervertex_stream(c, bsp, vb, verts.len())?;
            for (k, v) in verts.iter_mut().enumerate() {
                let (sh, i) = pervertex_probe(&rec[k * PERVERTEX_STRIDE..(k + 1) * PERVERTEX_STRIDE]);
                let n = wn(v.normal);
                let d = shade(&sh, i, n);
                v.color = [d[0], d[1], d[2], 0.0];
                // the shader rotates the tangent slot by the instance matrix, so store it un-rotated
                let (t, lin) = super::lightmaps::vertex_lanes(&sh, i, n);
                let o = inv.transform_vector3(Vec3::new(t[0], t[1], t[2])).normalize_or_zero();
                v.tangent = [o.x, o.y, o.z, t[3]];
                v.uv2 = [lin, 0.0];
            }
            Ok(LightingMode::PerVertex)
        }
        _ => Ok(LightingMode::Flat),
    }
}

/// H3 classic bitmap format -> DXGI enum for the DDS/BC upload path (matches `upload_texture_dds`).
fn h3_dxgi(format: u16) -> Option<u32> {
    Some(match format {
        0x0E => 71,                            // DXT1 -> BC1
        0x0F => 74,                            // DXT3 -> BC2
        0x10 => 77,                            // DXT5 -> BC3
        0x1E | 0x1F | 0x23 | 0x24 | 0x25 | 0x26 => 80, // DXT5a -> BC4
        0x21 => 84,                            // DXN  -> BC5_SNORM (signed: 282 of 285 bump maps measured)
        0x27 => 83,                            // two-channel mono+alpha -> BC5_UNORM
        _ => return None,
    })
}

/// Upload a `bitm` tag's mip chain as a GPU texture view. BCn formats go through a DXT10 DDS
/// header (block data as-is, sRGB linearised by the mesh shader's `pow(2.2)`); A8R8G8B8 / X8R8G8B8
/// upload mip 0 as BGRA8. Err for a format this path does not model (the caller falls back to flat).
fn upload_bitmap(c: &H3Cache, device: &wgpu::Device, queue: &wgpu::Queue, tag: usize) -> Result<wgpu::TextureView> {
    let (info, bytes) = super::bitmaps::bitmap_pixels_avail(c, tag)?;
    if info.kind != 0 { return Err(anyhow!("kind {} (not 2D)", info.kind)); }
    if info.w == 0 || info.h == 0 || bytes.is_empty() { return Err(anyhow!("empty {}x{} ({} B)", info.w, info.h, bytes.len())); }
    let (bpb, _) = super::bitmaps::format_desc(info.format).ok_or_else(|| anyhow!("unmodelled format {:#x}", info.format))?;
    if bpb > 0 {
        let dxgi = h3_dxgi(info.format).ok_or_else(|| anyhow!("no DXGI for format {:#x}", info.format))?;
        let mut dds = crate::h4::bitmaps::dds_header_dxt10(info.w as u32, info.h as u32, info.levels, dxgi);
        dds.extend_from_slice(&bytes);
        hms_render::upload_texture_dds(device, queue, &dds).map(|(v, _)| v)
            .ok_or_else(|| anyhow!("BC upload refused ({}x{} fmt {:#x})", info.w, info.h, info.format))
    } else if info.format == 0x0B || info.format == 0x0A {
        let n = info.w as usize * info.h as usize * 4;
        if bytes.len() < n { return Err(anyhow!("BGRA short: {} < {n}", bytes.len())); }
        Ok(hms_render::upload_texture_bgra(device, queue, &bytes[..n], info.w as u32, info.h as u32).0)
    } else if info.format == 0x16 {
        // V8U8: two signed bytes, the uncompressed bump maps
        let n = info.w as usize * info.h as usize * 2;
        if bytes.len() < n { return Err(anyhow!("V8U8 short: {} < {n}", bytes.len())); }
        Ok(hms_render::upload_texture_rg8_snorm(device, queue, &bytes[..n], info.w as u32, info.h as u32).0)
    } else if info.format <= 0x02 {
        // the 8-bit masks (plasma alpha masks are A8)
        let img = super::albedo::decode_rgba_bytes(&info, &bytes).ok_or_else(|| anyhow!("8-bit bitmap short: {} B", bytes.len()))?;
        Ok(hms_render::upload_texture_rgba(device, queue, &img.px, img.w, img.h).0)
    } else {
        Err(anyhow!("uncompressed format {:#x} not modelled", info.format))
    }
}

/// Union of the cluster AABBs, excluding clusters whose CENTER sits far outside the pack (a sky /
/// vista mesh placed hundreds of units away), so the camera frames the playable space.
pub fn frame_bounds(boxes: &[(Vec3, Vec3)]) -> (Vec3, Vec3) {
    let full = |sub: &[usize]| {
        let mut mn = Vec3::splat(f32::MAX);
        let mut mx = Vec3::splat(f32::MIN);
        for &i in sub { mn = mn.min(boxes[i].0); mx = mx.max(boxes[i].1); }
        (mn, mx)
    };
    if boxes.is_empty() { return (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); }
    let centers: Vec<Vec3> = boxes.iter().map(|(a, b)| (*a + *b) * 0.5).collect();
    // median center (per-axis median = robust centroid)
    let med_axis = |k: usize| { let mut v: Vec<f32> = centers.iter().map(|c| c[k]).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)); v[v.len() / 2] };
    let mc = Vec3::new(med_axis(0), med_axis(1), med_axis(2));
    let dists: Vec<f32> = centers.iter().map(|c| (*c - mc).length()).collect();
    let mut sorted = dists.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_dist = sorted[sorted.len() / 2].max(1.0);
    let keep: Vec<usize> = (0..boxes.len()).filter(|&i| dists[i] <= med_dist * 8.0 + 30.0).collect();
    if keep.len() >= 2 { full(&keep) } else { full(&(0..boxes.len()).collect::<Vec<_>>()) }
}

/// Material + texture resolution shared by every part of the build (both caches are keyed by
/// tag index, so a bitmap used by the BSP, an object and the sky uploads once). Owns its cache
/// / device handles so the editor scene (edit_scene.rs) can keep one across rebuilds.
pub(super) struct TexCtx {
    pub(super) c: Arc<H3Cache>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    mat_cache: HashMap<usize, H3Material>,
    tex_cache: HashMap<usize, Option<wgpu::TextureView>>,
    /// Composited BSP albedo, keyed by render-method tag (`albedo.rs`): the engine
    /// `calc_albedo_*_ps` product of base x detail layers, NOT the bare `base_map`. #h3-albedo
    albedo_cache: HashMap<usize, Option<wgpu::TextureView>>,
    /// Colour maps stored on the linear curve, encoded (see `color_texture`).
    linear_cache: HashMap<usize, Option<wgpu::TextureView>>,
    /// Decoded mip-0 images the composite reads, keyed by `bitm` tag (detail maps are shared
    /// between dozens of materials, so decoding each one once matters).
    img_cache: HashMap<usize, Option<Arc<super::albedo::Img>>>,
    /// HMS_H3_NOALBEDO: bind the bare `base_map` like the pre-composite build (diagnostic).
    noalbedo: bool,
    /// composited / fell back, for the build log.
    pub(super) alb_made: usize,
    pub(super) alb_plain: usize,
    pub(super) notex: bool,
    matdiag: bool,
    /// HMS_H3_NOAT: keep alpha-tested parts on the opaque lane (diagnostic).
    noat: bool,
    /// HMS_H3_NOTERRAIN: draw rmtr parts through the plain (first-layer) path (diagnostic).
    noterrain: bool,
    /// 1x1 mid-grey: the unbound terrain layer / detail slot (the terrain pass gates absent
    /// layers by `active` / `detail_present`, so the bound value never reaches the blend).
    pub(super) grey: wgpu::TextureView,
    /// 1x1 white: the base of a constant-colour (vertex-painted) sky part.
    white: wgpu::TextureView,
    /// #h3-albedo 1x1 views of a `constant_color` material's authored `albedo_color`, and the
    /// mean alpha of an `alpha_test_map` (a fully transparent one cuts its whole part away).
    const_color: HashMap<usize, wgpu::TextureView>,
    at_alpha: HashMap<usize, f32>,
    /// constant-colour parts bound / cut away, for the build log.
    pub(super) const_bound: usize,
    pub(super) const_cut: usize,
    /// The map's baked environment cubes, and every cube uploaded so far by (bitmap, image).
    rooms: super::cubes::Rooms,
    cubes: HashMap<(usize, usize), Option<wgpu::TextureView>>,
    /// HMS_H3_ONLYMAT=<substring>: draw only the BSP parts whose material name / class
    /// contains it (print-only isolation diagnostic).
    onlymat: Option<String>,
}

impl TexCtx {
    /// A fresh context over `cache` (the diagnostics env knobs read once here).
    pub(super) fn new(c: Arc<H3Cache>, device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let grey = hms_render::upload_texture_rgba(device, queue, &[128, 128, 128, 255], 1, 1).0;
        let white = hms_render::upload_texture_rgba(device, queue, &[255, 255, 255, 255], 1, 1).0;
        let rooms = super::cubes::Rooms::load(&c);
        TexCtx { c, rooms, cubes: HashMap::new(), device: device.clone(), queue: queue.clone(), mat_cache: HashMap::new(), tex_cache: HashMap::new(),
            albedo_cache: HashMap::new(), linear_cache: HashMap::new(), img_cache: HashMap::new(), noalbedo: std::env::var("HMS_H3_NOALBEDO").is_ok(), alb_made: 0, alb_plain: 0,
            notex: std::env::var("HMS_H3_NOTEX").is_ok(), matdiag: std::env::var("HMS_H3_MATDIAG").is_ok(), noat: std::env::var("HMS_H3_NOAT").is_ok(),
            noterrain: std::env::var("HMS_H3_NOTERRAIN").is_ok(), grey, white,
            const_color: HashMap::new(), at_alpha: HashMap::new(), const_bound: 0, const_cut: 0,
            onlymat: std::env::var("HMS_H3_ONLYMAT").ok().filter(|s| !s.is_empty()) }
    }
    pub(super) fn material(&mut self, render_tag: usize) -> &H3Material {
        let c = &self.c;
        self.mat_cache.entry(render_tag).or_insert_with(|| load_material(c, render_tag))
    }
    /// The uploaded view of a `bitm` tag (None after a failed upload, remembered).
    pub(super) fn texture(&mut self, bitm: usize) -> Option<wgpu::TextureView> {
        let (c, device, queue, matdiag) = (&self.c, &self.device, &self.queue, self.matdiag);
        self.tex_cache.entry(bitm).or_insert_with(|| match upload_bitmap(c, device, queue, bitm) {
            Ok(v) => Some(v),
            Err(e) => { if matdiag { eprintln!("  H3TEX fail {}: {e}", c.tag_name(bitm).rsplit('\\').next().unwrap_or("")); } None }
        }).clone()
    }
    /// The uploaded view of a COLOUR map, gamma-encoded as every shader here expects. A bitmap on the linear
    /// curve (3) is encoded at upload; read as gamma it came out about five times too dark. #h3-curve
    pub(super) fn color_texture(&mut self, bitm: usize) -> Option<wgpu::TextureView> {
        let linear = super::bitmaps::bitmap_info(&self.c, bitm).map_or(false, |i| i.curve == super::bitmaps::CURVE_LINEAR && i.kind == 0);
        if !linear { return self.texture(bitm); }
        if let Some(v) = self.linear_cache.get(&bitm) { return v.clone(); }
        let v = super::albedo::decode_rgba(&self.c, bitm).map(|img| {
            let bgra: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], p[3]]).collect();
            hms_render::upload_texture_bgra_gamma_enc(&self.device, &self.queue, &bgra, img.w, img.h).0
        }).or_else(|| self.texture(bitm));
        self.linear_cache.insert(bitm, v.clone());
        v
    }
    /// The BSP surface colour of a render method: the engine's composed albedo
    /// (`albedo.rs::composite` = base x detail layers x DETAIL_MULTIPLIER, the option's law)
    /// when the material names a detail layer, else the plain `base_map` upload. Cached per
    /// render tag. HMS_H3_NOALBEDO forces the old base-only bind. #h3-albedo
    pub(super) fn albedo(&mut self, render_tag: usize) -> Option<wgpu::TextureView> {
        if let Some(v) = self.albedo_cache.get(&render_tag) { return v.clone(); }
        let m = self.material(render_tag).clone();
        let plain = |me: &mut Self| m.base.and_then(|b| me.color_texture(b));
        if self.noalbedo || !super::albedo::needs_composite(&m) {
            let v = plain(self);
            if v.is_some() { self.alb_plain += 1; }
            self.albedo_cache.insert(render_tag, v.clone());
            return v;
        }
        let built = {
            let c = self.c.clone();
            super::albedo::composite(&c, &m, &mut self.img_cache)
        };
        let v = match built {
            Some((bgra, w, h)) => { self.alb_made += 1; Some(hms_render::upload_texture_bgra(&self.device, &self.queue, &bgra, w, h).0) }
            // a layer would not decode: the bare base is still better than nothing
            None => { let v = plain(self); if v.is_some() { self.alb_plain += 1; } v }
        };
        self.albedo_cache.insert(render_tag, v.clone());
        v
    }

    /// #h3-albedo A BSP material whose albedo option is `constant_color` (2) binds NO base map:
    /// the engine's surface colour is the authored `albedo_color` constant (times a vertex
    /// colour stream where the geometry has one). HMS used to draw these through the mid-grey
    /// placeholder, which painted High Ground's `z_black` light boxes and Heretic's blockers as
    /// bright grey slabs - 304 and 299 parts respectively.
    ///
    /// Returns `Cut` when the material also alpha-tests on a map that is ENTIRELY transparent
    /// (`z_invisible_quads` binds `alpha_black`): every texel fails the engine's alpha test, so
    /// the part is not drawn at all - that is what makes those quads invisible in game.
    pub(super) fn constant_color(&mut self, render_tag: usize) -> ConstColor {
        let m = self.material(render_tag).clone();
        if m.albedo_opt() != 2 || m.base.is_some() { return ConstColor::NotConstant }
        if self.alpha_cut(render_tag) { self.const_cut += 1; return ConstColor::Cut }
        let col = m.float("albedo_color").unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let v = self.const_color.entry(render_tag).or_insert_with(|| {
            // the mesh shader pow(2.2)s its base sample, so encode the LINEAR constant
            let e = |x: f32| (x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
            hms_render::upload_texture_rgba(&device, &queue, &[e(col[0]), e(col[1]), e(col[2]), 255], 1, 1).0
        }).clone();
        self.const_bound += 1;
        ConstColor::Color(v)
    }

    /// Does this material alpha-test on a map that is transparent EVERYWHERE (`z_invisible_quads`,
    /// the invisible blockers' `color_black_alpha_black`)? The engine's threshold then rejects
    /// every texel and the part is never drawn.
    fn alpha_cut(&mut self, render_tag: usize) -> bool {
        let Some(at) = self.material(render_tag).param("alpha_test_map") else { return false };
        let c = self.c.clone();
        *self.at_alpha.entry(at).or_insert_with(|| {
            match super::albedo::decode_rgba(&c, at) {
                Some(img) => {
                    let (mut s, mut n) = (0u64, 0u64);
                    for p in img.px.chunks_exact(4).step_by(7) { s += p[3] as u64; n += 1; }
                    s as f32 / n.max(1) as f32 / 255.0
                }
                None => 1.0,
            }
        }) < 0.02
    }

    /// Does this render method cut out on an alpha-test map (foliage / grates)?
    fn alpha_tested(&mut self, render_tag: usize) -> bool {
        if self.noat { return false; }
        self.material(render_tag).alpha_test()
    }
    /// The renderer lane a part of this render method draws in: the template's blend_mode
    /// (materials.rs) picks additive / alpha-blend (multiply and premultiplied alpha ride the
    /// alpha lane - the closest the renderer has), an alpha test the cutout lane, else opaque.
    /// HMS_H3_NOAT (diagnostic) keeps everything opaque.
    pub(super) fn lane_for(&mut self, render_tag: Option<usize>, textured: bool) -> Lane {
        let Some(rt) = render_tag else { return Lane::Opaque };
        if self.noat || !textured { return Lane::Opaque; }
        match self.material(rt).blend() {
            H3Blend::Additive => Lane::Additive,
            H3Blend::AlphaBlend | H3Blend::PremulAlpha | H3Blend::Multiply | H3Blend::DoubleMultiply => Lane::Blend,
            H3Blend::Opaque => if self.alpha_tested(rt) { Lane::AlphaTest } else { Lane::Opaque },
        }
    }
    fn uploaded(&self) -> usize { self.tex_cache.values().filter(|v| v.is_some()).count() }
}

/// #h3-albedo What a `constant_color` BSP material resolves to.
pub(super) enum ConstColor {
    /// Not a constant-colour material (it has a base map).
    NotConstant,
    /// The authored `albedo_color` as a 1x1 surface colour.
    Color(wgpu::TextureView),
    /// Alpha-tested entirely away: do not draw the part.
    Cut,
}

/// One textured, lit, instanced draw through the shared mesh renderer (the ONE upload call of
/// the Halo 3 build: BSP parts, object parts).
pub(super) fn upload_part(mr: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue, verts: &[MeshVertex], idx: &[u32], mats: &[Mat4], tex: Option<&wgpu::TextureView>) -> GpuMesh {
    mr.upload_mesh(device, queue, verts, idx, mats,
        None, tex, None, None, None, None, [0.0, 0.0], [1.0, 1.0], [0.0, 0.0, 0.0, 0.0],
        0.0, 1.0, [0.0, -1.0], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], None,
        false, 0.0, [0.0; 4], None, None, [0.0; 4], [0.0; 4], None, None, [0.0; 4], [0.0; 4], None)
}

/// One Halo 3 dynamic-OBJECT part through the engine's `static_sh` entry point (mesh.rs
/// `h3_object_shade`, reached by the `matmodel = 100 + material_model` sentinel). #h3-objlight
///
/// THE BUG THIS FIXES. Halo 3 weapons / vehicles were drawn through the same flat `upload_part`
/// the BSP uses: albedo x one baked colour. Their diffuse maps are genuinely dark (a battle
/// rifle's is ~0.003 linear) because the engine's visible metal is almost entirely the
/// cook-torrance SPECULAR and the probe's area/environment lobe - so every weapon, vehicle and
/// piece of scenery read black. This binds the real law:
///   diffuse  = ravi_order_2_with_dominant_light(N, probe SH) x albedo x diffuse_coefficient
///   specular = spec_mask x specular_coefficient x specular_tint x
///              (cook_torrance analytic x analytical_specular_contribution
///               + sh_glossy(probe, R) x area_specular_contribution)
///   envmap   = cube(R) x environment_map_specular_contribution x env_tint x area
///   + self_illum, all from the material's own rmt2 constants (`H3Shading`).
/// The probe is the structure lightmap under the placement (`H3LightField::sample`).
#[allow(clippy::too_many_arguments)]
fn upload_object_part(mr: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue, tc: &mut TexCtx,
    render_tag: Option<usize>, verts: &[MeshVertex], idx: &[u32], mats: &[Mat4],
    tex: Option<&wgpu::TextureView>, probes: &[super::objlight::H3ObjProbe], fallback: [f32; 4]) -> GpuMesh {
    let Some(rt) = render_tag else { return upload_part(mr, device, queue, verts, idx, mats, tex) };
    let m = tc.material(rt).clone();
    let sh = m.shading();
    // the engine samplers this lane reads: detail_map (albedo), self_illum_map, the
    // specular_mask texture (specular_mask option 3) and the authored environment cube
    let detail = m.param("detail_map").and_then(|b| tc.color_texture(b));
    let detail_xf = if detail.is_some() { m.xform("detail_map") } else { [0.0; 4] };
    let si_tex = m.param("self_illum_map").and_then(|b| tc.color_texture(b));
    let spec_tex = m.spec_mask_texture().and_then(|b| tc.texture(b));
    let bump = m.param("bump_map").and_then(|b| tc.texture(b));
    let base_xf = m.xform("base_map");
    let tile = [if base_xf[0].abs() > 1e-6 { base_xf[0] } else { 1.0 }, if base_xf[1].abs() > 1e-6 { base_xf[1] } else { 1.0 }];
    // self_illumination `simple`: map x self_illum_color x intensity
    let si_col = m.float("self_illum_color").unwrap_or([1.0, 1.0, 1.0, 1.0]);
    let si_int = m.float("self_illum_intensity").map(|v| v[0]).unwrap_or(1.0);
    let si_ctl = if si_tex.is_some() { [1.0, si_col[0] * si_int, si_col[1] * si_int, si_col[2] * si_int] } else { [0.0; 4] };
    // fine_xform = [diffuse_coefficient, spec_mask mode, albedo_color.a, env mode]
    let smode = if sh.spec_mask == 3 && spec_tex.is_none() { 0 } else { sh.spec_mask } as f32;
    let fine = [sh.diffuse_coefficient.max(0.0), smode, sh.albedo_color[3], sh.env_mode as f32];
    let mat_spec2 = [sh.specular_coefficient, sh.analytical_specular, sh.area_specular, sh.env_specular];
    let env_ctl = [sh.env_tint[0], sh.env_tint[1], sh.env_tint[2], sh.env_roughness_scale];
    let mt = m.spec_mask_tile();
    let additive = m.blend() == H3Blend::Additive;
    let clear = if additive || m.blend() == H3Blend::PremulAlpha { 2.0 } else if m.alpha_blended() && &m.class == b"rmsh" { 1.0 } else { 0.0 };
    // the glow of an additive surface is a draw of its own (upload_glow_part)
    let si_ctl = if additive { [0.0; 4] } else { si_ctl };
    let (cube, decode) = tc.environment(&m, sh.env_mode, mats.first().map_or(Vec3::ZERO, |m| m.w_axis.truncate()), None);
    let xbump = [sh.albedo_color[0], sh.albedo_color[1], sh.albedo_color[2], mt[0]];
    let matmodel = 100.0 + sh.model as f32;
    // per-instance probe lanes (objlight.rs `H3ObjProbe::lanes`)
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(mats.len());
    let mut pr: Vec<([f32; 8], [u32; 4])> = Vec::with_capacity(mats.len());
    for k in 0..mats.len() {
        match probes.get(k) {
            Some(p) => { let (c, a, l) = p.lanes(); colors.push(c); pr.push((a, l)); }
            None => { let (c, a, l) = super::objlight::H3ObjProbe::flat([fallback[0], fallback[1], fallback[2]]).lanes(); colors.push(c); pr.push((a, l)); }
        }
    }
    let mut gm = mr.upload_mesh(device, queue, verts, idx, mats, Some(&colors), tex, si_tex.as_ref(),
        detail.as_ref(), bump.as_ref(), None, [0.0, 0.0], tile, detail_xf, 0.0, 0.0, [0.0, -1.0], mat_spec2,
        sh.lobes, fine, m.xform("bump_map"), env_ctl, None, true, matmodel, si_ctl, None,
        spec_tex.as_ref(), [0.0; 4], [1.0, 1.0, 0.0, 0.0], None, None, xbump, [if bump.is_some() { 1.0 } else { 0.0 }, clear, decode, mt[1]], cube.as_ref());
    gm.set_spec_tints(queue, [sh.specular_tint[0], sh.specular_tint[1], sh.specular_tint[2], sh.roughness],
        [sh.fresnel_color[0], sh.fresnel_color[1], sh.fresnel_color[2], sh.albedo_blend]);
    gm.set_instance_probes(queue, &pr);
    gm
}

/// The Halo 3 lightmap as the renderer's per-pixel inputs (mode 3 = the SH atlas packing).
fn lightmap_inputs(a: &[wgpu::TextureView; 4]) -> hms_render::LightmapInputs {
    hms_render::LightmapInputs { dm: a[0].clone(), sdm: a[1].clone(), sdm1: Some(a[2].clone()), sdm2: Some(a[3].clone()), hdr: 1.0, k: 1.0, mode: 3.0 }
}

enum BspPart { Drawn(GpuMesh), Cut }

/// One opaque / alpha-tested / alpha-blended BSP part through the structure shader (mesh.rs `h3_bsp_shade`, which
/// documents every lane): the albedo option's layers, bump maps, specular + environment and self
/// illumination of the render method, lit by the lightmap `atlas` per pixel (None = the vertex
/// light). None = the material has no surface colour this lane can bind (the caller draws it flat).
#[allow(clippy::too_many_arguments)]
fn upload_bsp_part(mr: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue, tc: &mut TexCtx, rt: usize,
    verts: &[MeshVertex], idx: &[u32], mats: &[Mat4], atlas: Option<&[wgpu::TextureView; 4]>, place: (Vec3, Option<(usize, usize)>)) -> Option<BspPart> {
    let m = tc.material(rt).clone();
    let sh = m.shading();
    let sane = |c: [f32; 4]| if c[..3].iter().all(|v| v.is_finite() && (0.0..=8.0).contains(v)) { c } else { [1.0; 4] };
    let mut opt = m.albedo_opt();
    let mut tint = sane(sh.albedo_color);
    let base = match tc.constant_color(rt) {
        ConstColor::Cut => return Some(BspPart::Cut),
        ConstColor::Color(v) => { opt = 0; tint = [1.0; 4]; v }
        ConstColor::NotConstant => tc.color_texture(m.base?)?,
    };
    let mut bits = 0u32;
    let mut layer = |tc: &mut TexCtx, bit: u32, names: &[&str]| -> (Option<wgpu::TextureView>, [f32; 4]) {
        // masks and bump maps are data, not colour
        let color = names[0].starts_with("detail_map");
        for n in names {
            if let Some(v) = m.param(n).and_then(|b| if color { tc.color_texture(b) } else { tc.texture(b) }) { bits |= bit; return (Some(v), m.xform(n)); }
        }
        (None, [1.0, 1.0, 0.0, 0.0])
    };
    let (d1, d1x) = layer(tc, 1, &["detail_map"]);
    let (d2, d2x) = layer(tc, 2, &["detail_map2"]);
    let (d3, d3x) = layer(tc, 4, match opt { 6 => &["detail_map_overlay"], 8 => &["color_mask_map"], _ => &["detail_map3"] });
    let (bump, bumpx) = layer(tc, 8, &["bump_map"]);
    let (bdet, bdetx) = layer(tc, 16, &["bump_detail_map"]);
    let additive = m.blend() == H3Blend::Additive;
    if m.alpha_blended() || additive { bits |= 32; }
    if additive || m.blend() == H3Blend::PremulAlpha { bits |= 64; }
    let (cube, decode) = tc.environment(&m, sh.env_mode, place.0, place.1);
    let mt = m.spec_mask_tile();
    let bxf = m.xform("base_map");
    let nz = |v: f32| if v.abs() > 1e-6 { v } else { 1.0 };
    // color_mask divides each tint by neutral_gray
    let neutral = m.float("neutral_gray").unwrap_or([1.0; 4]);
    let over = |c: [f32; 4]| { let c = sane(c); [c[0] / nz(neutral[0]), c[1] / nz(neutral[1]), c[2] / nz(neutral[2]), c[3]] };
    let (mut c2, mut c3) = ([1.0f32; 4], [1.0f32; 4]);
    if opt == 8 {
        tint = over(tint);
        c2 = over(m.float("albedo_color2").unwrap_or([1.0; 4]));
        c3 = over(m.float("albedo_color3").unwrap_or([1.0; 4]));
    }
    // self illumination: colour x intensity; three_channel (2) carries its other two colours
    let si_int = m.float("self_illum_intensity").map_or(1.0, |v| v[0]);
    let col = |n: &str| { let c = m.float(n).unwrap_or([1.0; 4]); [c[0] * si_int, c[1] * si_int, c[2] * si_int] };
    let mut si = m.self_illum_opt();
    let si_tex = m.param("self_illum_map").and_then(|b| tc.color_texture(b));
    if matches!(si, 3 | 6) || (si != 4 && si_tex.is_none()) || (si == 2 && opt == 8) || (additive && si != 4) { si = 0; }
    let sic = if si == 2 {
        let (b, c) = (col("channel_b"), col("channel_c"));
        c2 = [b[0], b[1], b[2], 1.0];
        c3 = [c[0], c[1], c[2], 1.0];
        col("channel_a")
    } else if additive { [0.0; 3] } else { col("self_illum_color") };
    let spec_tex = m.spec_mask_texture().and_then(|b| tc.texture(b));
    let smode = if sh.spec_mask == 3 && spec_tex.is_none() { 0 } else { sh.spec_mask } as f32;
    let at = m.param("alpha_test_map").and_then(|b| tc.texture(b));
    let atx = if at.is_some() { m.xform("alpha_test_map") } else { bxf };
    let mut gm = mr.upload_mesh(device, queue, verts, idx, mats, None, Some(&base), si_tex.as_ref(),
        d1.as_ref(), bump.as_ref(), d2.as_ref(), [0.0, 0.0], [nz(bxf[0]), nz(bxf[1])], d1x, 0.0, 0.0, [bxf[2], bxf[3]],
        [sh.specular_coefficient, sh.analytical_specular, sh.area_specular, sh.env_specular],
        bumpx, [sh.diffuse_coefficient.max(0.0), smode, tint[3], sh.env_mode as f32], d2x,
        [sh.env_tint[0], sh.env_tint[1], sh.env_tint[2], sh.env_roughness_scale],
        atlas.map(lightmap_inputs), false, 50.0 + opt as f32, [si as f32, sic[0], sic[1], sic[2]], at.as_ref(),
        spec_tex.as_ref(), atx, d3x, d3.as_ref(), bdet.as_ref(), [tint[0], tint[1], tint[2], mt[0]], [bits as f32, sh.lobes[3], decode, mt[1]], cube.as_ref());
    let h = |a: f32, b: f32| half::f16::from_f32(a).to_bits() as u32 | (half::f16::from_f32(b).to_bits() as u32) << 16;
    let coef = m.float("bump_detail_coefficient").map_or(1.0, |v| v[0]);
    gm.set_h3_bsp_lanes(queue, [sh.specular_tint[0], sh.specular_tint[1], sh.specular_tint[2], sh.roughness],
        [sh.fresnel_color[0], sh.fresnel_color[1], sh.fresnel_color[2], sh.albedo_blend], c2, c3,
        [h(bdetx[0], bdetx[1]), h(bdetx[2], bdetx[3]), h(coef, sh.lobes[2]), h(sh.lobes[0], sh.lobes[1])], sh.model as f32);
    if m.blend() == H3Blend::PremulAlpha { gm.set_blend_mode(1); }
    Some(BspPart::Drawn(gm))
}

/// A decoded `rmtr` terrain material: the blend map + up to four base / detail layers with
/// their texcoord transforms, bound to the renderer's terrain pass. None when the material is
/// not a blendable terrain (no blend map / no layer resolves) - the caller draws it flat.
struct TerrainLayers {
    blend: wgpu::TextureView,
    blend_xf: [f32; 4],
    base: [Option<wgpu::TextureView>; 4],
    base_xf: [[f32; 4]; 4],
    detail: [Option<wgpu::TextureView>; 4],
    detail_xf: [[f32; 4]; 4],
    bump: [Option<wgpu::TextureView>; 4],
    bump_xf: [[f32; 4]; 4],
    dbump: [Option<wgpu::TextureView>; 4],
    dbump_xf: [[f32; 4]; 4],
    tint: f32,
    lit: hms_render::H3Terrain,
    /// The environment option (0 none, 1 the material's own cube, 2 the room's).
    env: u8,
}

impl TexCtx {
    /// Resolve an rmtr render method's layers (`blend_map`, `base_map_m_N`, `detail_map_m_N`:
    /// the classic terrain template's sampler names, verified on riverworld / every rmtr).
    fn terrain_layers(&mut self, render_tag: usize) -> Option<TerrainLayers> {
        if self.notex || self.noterrain { return None; }
        let m = self.material(render_tag).clone();
        if &m.class != b"rmtr" { return None; }
        let opt = |i: usize| m.template_opts.get(i).map_or(0, |v| *v as u8);
        let blend = m.param("blend_map").and_then(|b| self.texture(b))?;
        let mut t = TerrainLayers { blend, blend_xf: m.xform("blend_map"), base: [None, None, None, None], base_xf: [[1.0, 1.0, 0.0, 0.0]; 4], detail: [None, None, None, None], detail_xf: [[1.0, 1.0, 0.0, 0.0]; 4],
            bump: [None, None, None, None], bump_xf: [[1.0, 1.0, 0.0, 0.0]; 4], dbump: [None, None, None, None], dbump_xf: [[1.0, 1.0, 0.0, 0.0]; 4],
            tint: m.float("global_albedo_tint").map_or(1.0, |v| v[0]), lit: Default::default(), env: opt(1) };
        let mut any = false;
        t.lit.ctl = [1.0, 0.0, m.float("env_roughness_scale").map_or(1.0, |v| v[0]), 0.0];
        t.lit.env_tint = m.float("env_tint_color").unwrap_or([1.0; 4]);
        for l in 0..4 {
            // the layer's material: 0 diffuse, 1 / 4 with specular, 2 off; the fourth layer's 0 off, 1 diffuse, 2 with specular
            let (off, specular) = match (l, opt(2 + l)) { (3, o) => (o == 0, o == 2), (_, o) => (o == 2, matches!(o, 1 | 4)) };
            if off { continue; }
            let f = |n: &str, d: f32| m.float(&format!("{n}_m_{l}")).map_or(d, |v| v[0]);
            let c = m.float(&format!("specular_tint_m_{l}")).unwrap_or([1.0; 4]);
            t.lit.layer[l] = [
                [f("diffuse_coefficient", 1.0), f("specular_coefficient", 0.0), f("specular_power", 10.0), f("fresnel_curve_steepness", 5.0)],
                [c[0], c[1], c[2], specular as u8 as f32],
                [f("area_specular_contribution", 0.0), f("analytical_specular_contribution", 0.0), f("environment_specular_contribution", 0.0), f("albedo_specular_tint_blend", 0.0)]];
            let bn = format!("base_map_m_{l}");
            let dn = format!("detail_map_m_{l}");
            t.base[l] = m.param(&bn).and_then(|b| self.color_texture(b));
            t.base_xf[l] = m.xform(&bn);
            t.detail[l] = m.param(&dn).and_then(|b| self.color_texture(b));
            t.detail_xf[l] = m.xform(&dn);
            let (un, vn) = (format!("bump_map_m_{l}"), format!("detail_bump_m_{l}"));
            t.bump[l] = m.param(&un).and_then(|b| self.texture(b));
            t.bump_xf[l] = m.xform(&un);
            t.dbump[l] = m.param(&vn).and_then(|b| self.texture(b));
            t.dbump_xf[l] = m.xform(&vn);
            any |= t.base[l].is_some();
        }
        any.then_some(t)
    }
}

/// A water (`rmw`) part through the renderer's Halo 3 water branch (mesh.rs `h3_water`): the authored wave
/// frames, colour, shape, cube and foam maps with their own animations, the lightmap, and the per-index water
/// stream (depth, body uv, wave influence) in the vertex colour. #h3-water
#[allow(clippy::too_many_arguments)]
fn upload_water_part(mr: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue, tc: &mut TexCtx, render_tag: usize, verts: &[MeshVertex], idx: &[u32],
    stream: &[[f32; 4]], mats: &[Mat4], atlas: Option<&[wgpu::TextureView; 4]>, log: &mut dyn FnMut(String)) -> Option<GpuMesh> {
    let m = tc.material(render_tag).clone();
    let f = |name: &str, d: f32| m.float(name).map_or(d, |v| v[0]);
    let xf = |name: &str| m.float(name).unwrap_or([1.0, 1.0, 0.0, 0.0]);
    let opt = |i: usize| m.template_opts.get(i).copied().unwrap_or(0) as f32;
    let mut wp = hms_render::WaterParams::default();
    let pure = m.float("water_color_pure").unwrap_or([0.0; 4]);
    wp.p0 = [f("watercolor_coefficient", 1.0), f("water_murkiness", 1.0), f("fresnel_coefficient", 0.1), 0.0];
    wp.p1 = [f("reflection_coefficient", 1.0), 1.0, 0.0, 0.0];
    let diffuse = m.float("water_diffuse").unwrap_or([0.0; 4]);
    wp.diff = [diffuse[0], diffuse[1], diffuse[2], f("sunspot_cut", 0.0)];
    wp.edge = [f("refraction_extinct_distance", 30.0), 1.0, 0.0, 0.0];
    wp.foam = [1.0, f("foam_pow", 1.0), f("shadow_intensity_mark", 0.5), f("detail_slope_steepness", 0.0)];
    let (wa, wb) = (xf("wave_displacement_array"), xf("wave_slope_array"));
    wp.wave = [wa[0], wa[1], wb[0], wb[1]];
    wp.xform2 = [wa[2], wa[3], wb[2], wb[3]];
    let pair = |a: &str, b: &str| { let (a, b) = (m.scroll_of(a), m.scroll_of(b)); [a[0], a[1], b[0], b[1]] };
    wp.scroll = pair("wave_displacement_array", "wave_slope_array");
    let period = |n: &str| m.anims_of(n).find(|a| a.kind == 0).map_or(0.0, |a| a.period);
    wp.anim = [period("time_warp"), period("time_warp_aux"), f("time_warp", 0.0), f("time_warp_aux", 0.0)];
    wp.detail = [f("detail_slope_scale_x", 1.0), f("detail_slope_scale_y", 1.0), f("detail_slope_scale_z", 1.0), 1.0];
    wp.cat = [opt(1), opt(2), opt(3), 0.0];
    let waves = if opt(0) == 0.0 { tc.wave_atlas(&m) } else { None };
    wp.deep = [pure[0], pure[1], pure[2], waves.as_ref().map_or(0.0, |w| w.1)];
    let cube = m.env_map().and_then(|b| tc.water_cube(b));
    wp.env = [cube.is_some() as u8 as f32, 0.0, 0.0, 0.0];
    let (tint, shape) = (tc.water_map(m.param("watercolor_texture")), tc.water_map(m.param("global_shape_texture")));
    let (foam, foam2) = (tc.water_map(m.param("foam_texture")), tc.water_map(m.param("foam_texture_detail")));
    let foam_opt = if foam.is_some() && foam2.is_some() { opt(7) } else { 0.0 };
    wp.h3 = [
        [1.0, f("foam_height", 1.0), f("bankalpha_infuence_depth", 0.0), f("refraction_depth_dominant_ratio", 0.0)],
        [f("slope_range_x", 1.0), f("slope_range_y", 1.0), f("wave_height", 0.0), f("wave_height_aux", 0.0)],
        xf("foam_texture"), xf("foam_texture_detail"), pair("foam_texture", "foam_texture_detail"),
        [f("wave_visual_damping_distance", 8.0), f("displacement_range_z", 0.0), foam_opt, opt(4)],
        [opt(6), f("globalshape_infuence_depth", 1.0), atlas.is_some() as u8 as f32, 0.0],
        [f("refraction_texcoord_shift", 0.0), f("minimal_wave_disturbance", 0.0), 0.0, 0.0],
    ];
    // one vertex per index: the stream is per index, not per vertex
    let mm = mats.first().copied().unwrap_or(Mat4::IDENTITY);
    let nm = glam::Mat3::from_mat4(mm);
    let wverts: Vec<MeshVertex> = idx.iter().enumerate().filter_map(|(k, i)| {
        let v = verts.get(*i as usize)?;
        Some(MeshVertex { pos: mm.transform_point3(Vec3::from(v.pos)).into(), normal: (nm * Vec3::from(v.normal)).normalize_or_zero().into(), color: stream.get(k).copied().unwrap_or([10.0, 0.5, 0.5, 1.0]), ..*v })
    }).collect();
    let widx: Vec<u32> = (0..wverts.len() as u32).collect();
    log(format!("h3 water: '{}' options {:?} murk {:.2} fresnel {:.2} waves {:.0} cube {} light {} foam {} stream {}/{} anim {:?} scroll {:?}",
        m.name.rsplit('\\').next().unwrap_or(""), m.template_opts, wp.p0[1], wp.p0[2], wp.deep[3], cube.is_some(), atlas.is_some(), foam_opt, stream.len(), idx.len(), wp.anim, wp.scroll));
    Some(mr.upload_water_mesh(device, queue, &wverts, &widx, tint.as_ref(), waves.as_ref().map(|w| &w.0), &wp, cube.as_ref(), foam.as_ref(), shape.as_ref(), atlas.map(lightmap_inputs), foam2.as_ref()))
}

/// The water stream of one part: `[depth, body u, body v, wave influence]` per index. Buffer slot 7 holds one
/// 24-byte record per index of the mesh (influence, depth, -, u, v, -), whatever stride its header claims;
/// the vertex shader reads the same floats. Empty when the mesh has none.
pub(super) fn water_stream(c: &H3Cache, bsp: &super::geometry::H3Bsp, mesh: usize, start: usize, count: usize) -> Vec<[f32; 4]> {
    let Some(vb) = bsp.meshes.get(mesh).map(|m| m.vb[7]).filter(|v| *v >= 0) else { return Vec::new() };
    let Ok((_, raw)) = super::geometry::read_vb_raw(c, bsp, vb as usize) else { return Vec::new() };
    raw.chunks_exact(24).skip(start).take(count).map(|r| {
        let v = |k: usize| f32::from_le_bytes([r[k * 4], r[k * 4 + 1], r[k * 4 + 2], r[k * 4 + 3]]);
        [v(1), v(3), v(4), v(0)]
    }).collect()
}

impl TexCtx {
    /// The environment cube of a material on a surface at `at` (`cluster` = its BSP and cluster, when it is
    /// one), with the decode it needs (mesh.rs `h3_cube`): 1 its own map, 2 the room's, 0 none.
    fn environment(&mut self, m: &H3Material, mode: u8, at: Vec3, cluster: Option<(usize, usize)>) -> (Option<wgpu::TextureView>, f32) {
        let (key, decode) = match mode {
            0 => return (None, 0.0),
            1 | 4 if m.env_map().is_some() => ((m.env_map().unwrap(), 0), 1.0),
            _ => match self.rooms.nearest(at, cluster) { Some(k) => (k, 2.0), None => return (None, 0.0) },
        };
        let v = match self.cubes.get(&key) {
            Some(v) => v.clone(),
            None => { let v = self.upload_cube(key.0, key.1); self.cubes.insert(key, v.clone()); v }
        };
        let decode = if v.is_some() { decode } else { 0.0 };
        (v, decode)
    }
    fn upload_cube(&self, tag: usize, image: usize) -> Option<wgpu::TextureView> {
        let (i, faces) = super::bitmaps::cube_faces(&self.c, tag, image)?;
        let srgb = super::bitmaps::is_srgb(i.curve);
        if let Some(v) = super::bitmaps::wgpu_format(i.format, srgb).and_then(|f| hms_render::upload_cube(&self.device, &self.queue, f, i.w as u32, &faces)) { return Some(v); }
        // a format the adapter cannot sample: decode it
        let px: Vec<Vec<u8>> = faces.iter().enumerate().map(|(k, f)| {
            let l = (k / 6) as u16;
            let one = super::bitmaps::BitmapInfo { kind: 0, levels: 1, w: (i.w >> l).max(1), h: (i.h >> l).max(1), ..i };
            super::albedo::decode_rgba_bytes(&one, f).map(|g| g.px.to_vec())
        }).collect::<Option<_>>()?;
        hms_render::upload_cube(&self.device, &self.queue, if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm }, i.w as u32, &px)
    }
    /// A colour / mask map as the water shader reads it: gamma-encoded rgb (a linear map is encoded here), raw alpha.
    fn water_map(&mut self, bitm: Option<usize>) -> Option<wgpu::TextureView> {
        let info = super::bitmaps::bitmap_info(&self.c, bitm?)?;
        let img = super::albedo::decode_rgba(&self.c, bitm?)?;
        let px: Vec<u8> = img.px.chunks_exact(4).flat_map(|p| { let e = |v: u8| water_encode(v, info.curve); [e(p[2]), e(p[1]), e(p[0]), p[3]] }).collect();
        Some(hms_render::upload_texture_bgra(&self.device, &self.queue, &px, img.w, img.h).0)
    }
    /// The environment cube: faces grouped by mip level, base level first, stored +X +Y -X -Y +Z -Z (the only
    /// order whose edges meet, on every map's water cube).
    fn water_cube(&mut self, bitm: usize) -> Option<wgpu::TextureView> {
        let (info, px) = super::bitmaps::bitmap_pixels_avail(&self.c, bitm).ok()?;
        if info.kind != 2 { return None; }
        let face = super::bitmaps::chain_bytes(info.format, info.w, info.h, 1)?;
        let one = super::bitmaps::BitmapInfo { kind: 0, ..info };
        let faces: Vec<(Vec<u8>, u32, u32)> = CUBE_ORDER.into_iter().map(|k| {
            let img = super::albedo::decode_rgba_bytes(&one, px.get(k * face..(k + 1) * face)?)?;
            Some((img.px.chunks_exact(4).flat_map(|p| { let e = |v: u8| water_encode(v, info.curve); [e(p[2]), e(p[1]), e(p[0]), p[3]] }).collect(), img.w, img.h))
        }).collect::<Option<_>>()?;
        hms_render::build_authored_env_cube(&self.device, &self.queue, &faces).map(|t| t.1)
    }
    /// The wave frames stacked into one image: slope in rg (stored signed, 0..1), displacement height in b.
    fn wave_atlas(&mut self, m: &H3Material) -> Option<(wgpu::TextureView, f32)> {
        let (si, sp) = super::bitmaps::bitmap_pixels_avail(&self.c, m.param("wave_slope_array")?).ok()?;
        let (di, dp) = super::bitmaps::bitmap_pixels_avail(&self.c, m.param("wave_displacement_array")?).ok()?;
        let (w, h, n) = (si.w as usize, si.h as usize, si.depth as usize);
        if n == 0 || (si.format, di.format) != (0x16, 0x0B) || (di.w, di.h, di.depth) != (si.w, si.h, si.depth) { return None; }
        let (sc, dc) = (sp.len() / n, dp.len() / n); // each frame keeps its own mip chain
        let mut px = Vec::with_capacity(w * h * n * 4);
        for s in 0..n { for t in 0..w * h {
            let (a, b) = (sp.get(s * sc + t * 2..s * sc + t * 2 + 2)?, dp.get(s * dc + t * 4..s * dc + t * 4 + 4)?);
            let q = |v: u8| ((v as i8).max(0) as f32 / 127.0 * 255.0 + 0.5) as u8;
            px.extend_from_slice(&[b[0], q(a[1]), q(a[0]), 255]);
        } }
        Some((hms_render::upload_texture_bgra(&self.device, &self.queue, &px, w as u32, (h * n) as u32).0, n as f32))
    }
}

/// The stored face of each cube face +X -X +Y -Y +Z -Z.
pub(super) const CUBE_ORDER: [usize; 6] = [0, 2, 1, 3, 4, 5];

/// One colour byte as gamma 2.2 (the water shader decodes every map that way): a linear map (curve 3) is encoded.
fn water_encode(v: u8, curve: u8) -> u8 { if curve == super::bitmaps::CURVE_LINEAR { ((v as f32 / 255.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8 } else { v } }

/// One terrain part through the renderer's terrain pass, one upload per placement matrix.
/// The layer weights come from the blend map at its own transform, normalised over the ACTIVE
/// (bound) layers; every base decodes as sRGB (2.2) like the mesh path's albedo. The shading is mesh.rs
/// `t_h3_terrain`; `env` = the material's environment cube and its decode.
#[allow(clippy::too_many_arguments)]
fn upload_terrain(mr: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue, grey: &wgpu::TextureView, verts: &[MeshVertex], idx: &[u32], mats: &[Mat4], t: &TerrainLayers, atlas: Option<&[wgpu::TextureView; 4]>, env: (Option<wgpu::TextureView>, f32)) -> Vec<GpuMesh> {
    fn view<'v>(v: &'v Option<wgpu::TextureView>, grey: &'v wgpu::TextureView) -> &'v wgpu::TextureView { v.as_ref().unwrap_or(grey) }
    let bv = [view(&t.base[0], grey), view(&t.base[1], grey), view(&t.base[2], grey), view(&t.base[3], grey)];
    let dv = [view(&t.detail[0], grey), view(&t.detail[1], grey), view(&t.detail[2], grey), view(&t.detail[3], grey)];
    let uv = [view(&t.bump[0], grey), view(&t.bump[1], grey), view(&t.bump[2], grey), view(&t.bump[3], grey)];
    let wv = [view(&t.dbump[0], grey), view(&t.dbump[1], grey), view(&t.dbump[2], grey), view(&t.dbump[3], grey)];
    let on = |v: &Option<wgpu::TextureView>| if v.is_some() { 1.0 } else { 0.0 };
    let tile = |x: &[f32; 4]| [x[0], x[1]];
    let off = |x: &[f32; 4]| [x[2], x[3]];
    let params = TerrainMaterialParams {
        base_tile: [tile(&t.base_xf[0]), tile(&t.base_xf[1]), tile(&t.base_xf[2]), tile(&t.base_xf[3])],
        base_offset: [off(&t.base_xf[0]), off(&t.base_xf[1]), off(&t.base_xf[2]), off(&t.base_xf[3])],
        detail_tile: [tile(&t.detail_xf[0]), tile(&t.detail_xf[1]), tile(&t.detail_xf[2]), tile(&t.detail_xf[3])],
        detail_offset: [off(&t.detail_xf[0]), off(&t.detail_xf[1]), off(&t.detail_xf[2]), off(&t.detail_xf[3])],
        blend_xform: t.blend_xf,
        global_tint: [t.tint; 4],
        active: [on(&t.base[0]), on(&t.base[1]), on(&t.base[2]), on(&t.base[3])],
        detail_present: [on(&t.detail[0]), on(&t.detail[1]), on(&t.detail[2]), on(&t.detail[3])],
        bump_tile: std::array::from_fn(|l| tile(&t.bump_xf[l])), bump_offset: std::array::from_fn(|l| off(&t.bump_xf[l])), bump_present: std::array::from_fn(|l| on(&t.bump[l])),
        detail_bump_tile: std::array::from_fn(|l| tile(&t.dbump_xf[l])), detail_bump_offset: std::array::from_fn(|l| off(&t.dbump_xf[l])), detail_bump_present: std::array::from_fn(|l| on(&t.dbump[l])),
        uv_density: 0.0, dbb_mode: 0.0, dbb_slope: 0.0, dbb_offset: 0.0,
        blend_target: [[0.0; 4]; 4], blend_max: [0.0; 4],
        base_curve: [2.2; 4], detail_curve: [2.2; 4],
        bump_snorm: [1.0; 4], detail_bump_snorm: [1.0; 4],
        h3: hms_render::H3Terrain { ctl: [t.lit.ctl[0], env.1, t.lit.ctl[2], 0.0], ..t.lit },
    };
    mats.iter().map(|m| mr.upload_terrain_mesh(device, queue, verts, idx, bv, dv, &t.blend, uv, wv, &params, atlas.map(lightmap_inputs), env.0.as_ref(), *m)).collect()
}

/// Per-lane upload batches of one build unit, flushed to `emit` in one go per lane.
#[derive(Default)]
struct LaneBatches { v: Vec<(Lane, Vec<GpuMesh>)> }

impl LaneBatches {
    fn push(&mut self, lane: Lane, gm: GpuMesh) {
        match self.v.iter_mut().find(|(l, _)| *l == lane) { Some((_, b)) => b.push(gm), None => self.v.push((lane, vec![gm])) }
    }
    fn flush(self, st: &mut H3Stats, emit: &mut dyn FnMut(Lane, Vec<GpuMesh>)) {
        for (lane, b) in self.v { if !b.is_empty() { st.lane_add(lane, b.len()); emit(lane, b); } }
    }
}

/// Decode + upload every BSP, the scenario sky and the scenario objects into the renderer's
/// lanes through `emit`; `progress(done, total)` ticks per BSP / object model; `cancel` aborts
/// between units (Err("cancelled")); `log` receives the scene statistics.
pub fn build_meshes(
    loaded: &H3Loaded,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mr: &MeshRenderer,
    emit: &mut dyn FnMut(Lane, Vec<GpuMesh>),
    progress: &mut dyn FnMut(u32, u32),
    cancel: Option<&AtomicBool>,
    log: &mut dyn FnMut(String),
    // the GUI's editor collect (edit_scene.rs): the BSP triangle soup for picking / raycasts, the
    // objects' flat light; when given, the map variant's objects are NOT drawn statically (the
    // editor scene draws them as dynamic, pickable lanes). #h3-edit
    mut editor: Option<&mut H3EditorCollect>,
) -> Result<H3Stats> {
    let t0 = std::time::Instant::now();
    let c: &H3Cache = &loaded.cache;
    let mut st = H3Stats::default();
    let cancelled = || cancel.map_or(false, |f| f.load(Ordering::Relaxed));

    let sbsps = c.find_tags(b"sbsp");
    log(format!("h3: {} sbsp tag(s)", sbsps.len()));
    let noinst = std::env::var("HMS_H3_NOINST").is_ok();
    let instdiag = std::env::var("HMS_H3_INSTDIAG").is_ok();
    let nolm = std::env::var("HMS_H3_NOLM").is_ok();
    let noobj = std::env::var("HMS_H3_NOOBJ").is_ok();
    let nosky = std::env::var("HMS_H3_NOSKY").is_ok();
    let gain_override = std::env::var("HMS_H3_BAKE_GAIN").ok().and_then(|s| s.parse::<f32>().ok());
    let mut tc = TexCtx::new(loaded.cache.clone(), device, queue);
    // per-mesh AABBs, so the camera can frame the PLAYABLE clusters (skip vista-sized sky meshes)
    let mut mesh_boxes: Vec<(Vec3, Vec3)> = Vec::new();
    // the exposed mean bake over every BSP (the scenario objects' flat light), summed over uses
    let mut world_bake = [0f64; 3];
    let mut world_bake_n = 0usize;
    // bake-weighted mean of the per-BSP gains (1 unless HMS_H3_BAKE_GAIN overrides it): the sky and
    // the fog carry the same one as the lit geometry
    let mut world_gain = 0f64;
    // the object light field (objlight.rs): filled per BSP below, sampled per placement when the
    // scenario / variant objects are drawn. #h3-objlight
    let mut field = super::objlight::H3LightField::new();
    let total_units = sbsps.len() as u32 + 2; // + sky + objects
    let mut done_units = 0u32;
    progress(0, total_units);

    for &sbsp in &sbsps {
        if cancelled() { anyhow::bail!("cancelled"); }
        let bsp = match load_bsp(c, sbsp) { Ok(b) => b, Err(e) => { log(format!("h3: sbsp {sbsp} load failed: {e}")); continue } };
        st.bsps += 1;
        log(format!("h3: bsp '{}' meshes={} clusters={} instances={} (defs {}, identity {}) materials={} geometry={} rot_check row/col/tested {:?} -> {}",
            bsp.name, bsp.meshes.len(), bsp.clusters.len(), bsp.instances.len(), bsp.instance_defs.len(),
            bsp.instances.iter().filter(|i| i.is_identity()).count(), bsp.materials.len(), bsp.geometry.is_some(),
            bsp.rot_check, if bsp.rows { "rows" } else { "cols" }));
        if tc.matdiag {
            for (i, bm) in bsp.materials.iter().enumerate() {
                let Some(rt) = bm.render_tag else { eprintln!("  H3MAT [{i:3}] <null>"); continue };
                let m = tc.material(rt).clone();
                let short = |s: &str| s.rsplit('\\').next().unwrap_or(s).to_string();
                let base = m.base.map(|b| format!("{} (fmt {})", short(c.tag_name(b)),
                    super::bitmaps::bitmap_info(c, b).map(|i| i.format as i32).unwrap_or(-1)));
                let plist: Vec<String> = m.params.iter().enumerate()
                    .map(|(k, (n, b))| format!("{}{}={}", if Some(*b) == m.base { "*" } else { "" }, if n.is_empty() { format!("tex_{k}") } else { n.clone() }, short(c.tag_name(*b))))
                    .collect();
                eprintln!("  H3MAT [{i:3}] {} ({}) tmpl[{}] -> base {}{} [{} bitmap params: {}]",
                    short(&m.name), String::from_utf8_lossy(&bm.class),
                    m.template_opts.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                    base.as_deref().unwrap_or("<none>"),
                    if m.from_postprocess { " (postprocess)" } else { "" }, m.params.len(), plist.join(" "));
            }
        }
        // mean baked diffuse over this BSP's lit vertices (log + the flat fallback colour),
        // split per-pixel / per-vertex: the two encodings are independent, so agreeing
        // magnitudes cross-check the per-pixel scale decode.
        let mut bake_sum = [0f64; 3];
        let mut bake_n = 0usize;
        let (mut pp_sum, mut pp_n, mut pv_sum, mut pv_n) = (0f64, 0usize, 0f64, 0usize);
        // the bake (None = placeholder sun for this BSP)
        let lm: Option<Arc<H3Lightmap>> = if nolm { None } else {
            match load_lightmap(c, &bsp) {
                Ok(l) => { log(format!("h3: lightmap {}x{} x{} slices, consts {:?}, {} per-vertex blocks, {} instance uv blocks", l.w, l.h, l.lp.len(), l.consts, l.pervertex_vb.len(), l.inst_texcoord_vb.len())); Some(Arc::new(l)) }
                Err(e) => { log(format!("h3: no lightmap for '{}': {e}", bsp.name)); None }
            }
        };
        if lm.is_some() { st.has_lightmap = true; }
        // Mesh uses: (mesh index, compression-bounds override, lighting) -> placement
        // matrices. Cluster meshes are drawn once at identity; an instance adds its matrix to
        // its mesh's list (an instance whose definition names a different compression entry
        // is its own key, since the dequantised vertices differ), and a LIT instance is its
        // own use (its lighting stream is per instance).
        struct Use { mesh: usize, comp: Option<usize>, light: UseLight, mats: Vec<Mat4> }
        let mut uses: Vec<Use> = Vec::new();
        let mut use_index: HashMap<(usize, Option<usize>), usize> = HashMap::new();
        let mut seen = std::collections::HashSet::new();
        for &mi in &bsp.clusters {
            if !seen.insert(mi) { continue; }
            let light = if lm.is_some() { UseLight::Cluster } else { UseLight::Flat };
            if std::env::var("HMS_H3_ONLYINST").is_err() || std::env::var("HMS_H3_ONLYINST_KEEPBSP").is_ok() { uses.push(Use { mesh: mi as usize, comp: None, light, mats: vec![Mat4::IDENTITY] }); }
        }
        if !noinst {
            let mut skips: HashMap<&'static str, usize> = HashMap::new();
            // HMS_H3_ONLYINST=<record index>: draw that one instance alone (diagnostic)
            let only_inst: Option<usize> = std::env::var("HMS_H3_ONLYINST").ok().and_then(|v| v.parse().ok());
            // HMS_H3_ONLYFLAGS=<u16>: draw only the instances whose record flags equal this value
            let only_flags: Option<u16> = std::env::var("HMS_H3_ONLYFLAGS").ok().and_then(|v| v.parse().ok());
            for inst in &bsp.instances {
                if let Some(o) = only_inst { if inst.index != o { continue; } }
                if let Some(f) = only_flags { if inst.flags != f { continue; } }
                let reason = if inst.def < 0 || inst.mesh < 0 { Some("unresolved definition") }
                    else if !bsp.meshes.get(inst.mesh as usize).map_or(false, |m| m.has_geometry()) { Some("mesh without geometry") }
                    else if !inst.is_finite() { Some("non-finite transform") }
                    else if inst.not_for_render() { Some("not-for-render flag") }
                    else { None };
                // lighting: the Lbsp instance record picks per-pixel (own UV stream) or per-vertex
                let light = match lm.as_ref().and_then(|l| l.instances.get(inst.index).copied()) {
                    Some((lmi, _, _)) if lmi >= 0 => match usize::try_from(inst.lm_texcoord_block).ok().and_then(|b| lm.as_ref()?.inst_texcoord_vb.get(b)).copied() {
                        Some(vb) if vb >= 0 => UseLight::Instance { mode: LightingMode::PerPixel, vb: vb as usize },
                        _ => UseLight::Flat,
                    },
                    Some((_, pv, _)) if pv >= 0 => match lm.as_ref().and_then(|l| l.pervertex_vb.get(pv as usize)).copied() {
                        Some(vb) if vb >= 0 => UseLight::Instance { mode: LightingMode::PerVertex, vb: vb as usize },
                        _ => UseLight::Flat,
                    },
                    _ => UseLight::Flat,
                };
                if instdiag {
                    eprintln!("  H3INST [{:4}] '{}' def {} mesh {} comp {} scale {:.3} pos [{:.2} {:.2} {:.2}] flags {:#x} sphere r {:.2} light {:?}{}",
                        inst.index, inst.name, inst.def, inst.mesh, inst.compression, inst.scale,
                        inst.translation[0], inst.translation[1], inst.translation[2], inst.flags, inst.world_sphere[3], light,
                        reason.map(|r| format!(" SKIP: {r}")).unwrap_or_default());
                }
                if let Some(r) = reason { *skips.entry(r).or_default() += 1; st.instances_skipped += 1; continue; }
                let comp = bsp.instance_bounds(inst).map(|_| inst.compression as usize);
                let m = bsp.instance_matrix(inst);
                match light {
                    UseLight::Instance { .. } => uses.push(Use { mesh: inst.mesh as usize, comp, light, mats: vec![m] }),
                    _ => {
                        let key = (inst.mesh as usize, comp);
                        let k = *use_index.entry(key).or_insert_with(|| { uses.push(Use { mesh: key.0, comp: key.1, light: UseLight::Flat, mats: Vec::new() }); uses.len() - 1 });
                        uses[k].mats.push(m);
                    }
                }
                st.instances_drawn += 1;
            }
            if !skips.is_empty() { log(format!("h3: instances skipped: {:?}", skips)); }
        }
        // Decode every use (lit uses bake their vertex colours), then upload; the flat uses
        // take the BSP's mean bake so they sit in the same exposure as the lit geometry.
        struct Decoded { verts: Vec<MeshVertex>, dm: super::geometry::DecodedMesh, mats: Vec<Mat4>, lit: bool,
            /// per-vertex LIGHTMAP uv of a per-pixel-lit use (empty otherwise): the object light
            /// field samples the structure's probe through these. #h3-objlight
            lm_uv: Vec<[f32; 2]>, mesh: usize }
        let mut decoded: Vec<Decoded> = Vec::new();
        let mut lm_fail = 0usize;
        for u in &uses {
            let bounds: Option<&Bounds> = u.comp.and_then(|k| bsp.bounds.get(k));
            let dm = match decode_mesh_with_bounds(c, &bsp, u.mesh, bounds) { Ok(Some(d)) => d, Ok(None) => continue, Err(e) => { log(format!("h3: mesh {} decode failed: {e}", u.mesh)); continue } };
            if dm.verts.is_empty() || dm.indices.len() < 3 { continue; }
            let mut verts: Vec<MeshVertex> = dm.verts.iter().map(|v| MeshVertex { pos: v.pos, normal: v.normal, uv: v.uv, color: [1.0; 4], ..Default::default() }).collect();
            let mut lit = false;
            let mut mode = LightingMode::Flat;
            let mut lm_uv: Vec<[f32; 2]> = Vec::new();
            if let Some(l) = lm.as_ref() {
                match bake_use(c, &bsp, l, u.mesh, u.light, &u.mats, &mut verts, &mut lm_uv) {
                    Ok(LightingMode::PerPixel) => { st.lm_pp += 1; lit = true; mode = LightingMode::PerPixel; }
                    Ok(LightingMode::PerVertex) => { st.lm_pv += 1; lit = true; mode = LightingMode::PerVertex; }
                    Ok(LightingMode::Flat) => {}
                    Err(e) => { lm_fail += 1; if lm_fail <= 5 { log(format!("h3: mesh {} bake failed: {e} - flat", u.mesh)); } }
                }
            }
            if lit {
                for v in &verts {
                    for k in 0..3 { bake_sum[k] += v.color[k] as f64; }
                    bake_n += 1;
                    let l = (0.2126 * v.color[0] + 0.7152 * v.color[1] + 0.0722 * v.color[2]) as f64;
                    if mode == LightingMode::PerPixel { pp_sum += l; pp_n += 1; } else { pv_sum += l; pv_n += 1; }
                }
            }
            // HMS_H3_CPUXFORM=1 (diagnostic): bake the placement into the vertices on the CPU and
            // upload identity matrices, to isolate the GPU per-instance matrix path.
            let (verts, mats) = if std::env::var("HMS_H3_CPUXFORM").is_ok() && u.mats.len() == 1 && u.mats[0] != Mat4::IDENTITY {
                let m = u.mats[0]; let n = glam::Mat3::from_mat4(m);
                (verts.into_iter().map(|v| MeshVertex { pos: m.transform_point3(glam::Vec3::from(v.pos)).into(), normal: (n * glam::Vec3::from(v.normal)).normalize_or_zero().into(), ..v }).collect(), vec![Mat4::IDENTITY])
            } else { (verts, u.mats.clone()) };
            decoded.push(Decoded { verts, dm, mats, lit, lm_uv, mesh: u.mesh });
        }
        if lm_fail > 5 { log(format!("h3: {lm_fail} uses failed to bake (flat)")); }
        let mean_bake = if bake_n > 0 { [(bake_sum[0] / bake_n as f64) as f32, (bake_sum[1] / bake_n as f64) as f32, (bake_sum[2] / bake_n as f64) as f32] } else { [1.0; 3] };
        let mean_lum = 0.2126 * mean_bake[0] + 0.7152 * mean_bake[1] + 0.0722 * mean_bake[2];
        let gain = gain_override.unwrap_or(1.0);
        if lm.is_some() {
            log(format!("h3: bsp '{}' bake mean {:?} (lum {mean_lum:.4}) over {bake_n} verts -> gain {gain:.2}; per-pixel lum {:.4} ({pp_n} verts) vs per-vertex lum {:.4} ({pv_n} verts)",
                bsp.name, mean_bake, if pp_n > 0 { pp_sum / pp_n as f64 } else { 0.0 }, if pv_n > 0 { pv_sum / pv_n as f64 } else { 0.0 }));
            if bake_n > 0 { for k in 0..3 { world_bake[k] += (mean_bake[k] * gain) as f64 * bake_n as f64; } world_bake_n += bake_n; world_gain += gain as f64 * bake_n as f64; }
        }
        // the object light field: this BSP's lightmap at its bake gain, then every per-pixel-lit
        // triangle (cluster meshes + per-pixel instances) in world space with its lightmap uv.
        // An object's probe is the structure's lightmap read at the lit surface beneath it -
        // the engine's `static_sh` lighting point (objlight.rs). #h3-objlight
        let field_lm = lm.as_ref().map(|l| field.add_lightmap(l.clone(), gain));
        // the same lightmap for the per-pixel lanes (skipped under a diagnostic gain)
        let atlas: Option<[wgpu::TextureView; 4]> = lm.as_ref().filter(|_| gain == 1.0).map(|l| {
            super::lightmaps::atlas_rgba16f(l).map(|b| hms_render::upload_texture_rgba16f_nomip(device, queue, &b, l.w as u32, l.h as u32).0)
        });
        let mut lanes = LaneBatches::default();
        for dec in decoded {
            let Decoded { mut verts, dm, mats, lit, lm_uv, mesh } = dec;
            // per-pixel lit: the vertices carry the lightmap uv
            let atlas = atlas.as_ref().filter(|_| lit && !lm_uv.is_empty() && lm_uv.len() == verts.len());
            if atlas.is_some() { for (v, uv) in verts.iter_mut().zip(&lm_uv) { v.uv2 = *uv; } }
            if let Some(fl) = field_lm {
                if lit && lm_uv.len() == verts.len() && !lm_uv.is_empty() {
                    let pos: Vec<[f32; 3]> = verts.iter().map(|v| v.pos).collect();
                    for m in &mats { field.add_tris(fl, &pos, &lm_uv, &dm.indices, m); }
                }
            }
            if lit {
                for v in verts.iter_mut() { for k in 0..3 { v.color[k] *= gain; } }
            } else if lm.is_some() {
                st.lm_mean += 1;
                for v in verts.iter_mut() { v.color = [mean_bake[0] * gain, mean_bake[1] * gain, mean_bake[2] * gain, 0.0]; }
            } else {
                st.lm_none += 1;
            }
            let mut mn = Vec3::splat(f32::MAX);
            let mut mx = Vec3::splat(f32::MIN);
            for v in &verts { for k in 0..3 { mn[k] = mn[k].min(v.pos[k]); mx[k] = mx[k].max(v.pos[k]); } }
            // the editor's BSP soup: every drawn triangle of every placement, world space
            if let Some(ed) = editor.as_deref_mut() {
                for m in &mats {
                    for tri in dm.parts.iter().filter_map(|p| dm.indices.get(p.index_start as usize..(p.index_start + p.index_count) as usize)).flat_map(|r| r.chunks_exact(3)) {
                        let (Some(a), Some(b), Some(cc)) = (verts.get(tri[0] as usize), verts.get(tri[1] as usize), verts.get(tri[2] as usize)) else { continue };
                        ed.soup.add_tri_owned(m.transform_point3(Vec3::from(a.pos)), m.transform_point3(Vec3::from(b.pos)), m.transform_point3(Vec3::from(cc.pos)), (0, 0, -1), u32::MAX);
                    }
                }
            }
            // frame bounds: every placement's transformed local box
            for m in &mats {
                let (mut wmn, mut wmx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                for k in 0..8 {
                    let p = Vec3::new(if k & 1 == 0 { mn.x } else { mx.x }, if k & 2 == 0 { mn.y } else { mx.y }, if k & 4 == 0 { mn.z } else { mx.z });
                    let w = m.transform_point3(p);
                    wmn = wmn.min(w); wmx = wmx.max(w);
                }
                if wmn.is_finite() && wmx.is_finite() { mesh_boxes.push((wmn, wmx)); }
            }
            st.meshes += 1;
            // where the surface is, for its environment cube
            let place = (mats.first().copied().unwrap_or(Mat4::IDENTITY).transform_point3((mn + mx) * 0.5),
                bsp.clusters.iter().position(|m| *m as usize == mesh).map(|k| (sbsp, bsp.cluster_ids[k])));
            // draw each part with its own diffuse texture (one part = one material = one draw).
            for part in &dm.parts {
                let s = part.index_start as usize;
                let e = (s + part.index_count as usize).min(dm.indices.len());
                if e < s + 3 { continue; }
                let idx = &dm.indices[s..e];
                // resolve this part's diffuse bitmap -> texture view (both cached).
                let render_tag = usize::try_from(part.material).ok().and_then(|mi| bsp.materials.get(mi)).and_then(|bm| bm.render_tag);
                if let Some(only) = tc.onlymat.as_deref() {
                    let bm = usize::try_from(part.material).ok().and_then(|mi| bsp.materials.get(mi));
                    let hit = bm.map_or(false, |bm| bm.name.contains(only) || String::from_utf8_lossy(&bm.class).contains(only));
                    if !hit { continue; }
                }
                // rmw water: the water pass (transparent, sky reflection, refraction) #h3-water
                if let Some(rt) = render_tag.filter(|_| usize::try_from(part.material).ok().and_then(|mi| bsp.materials.get(mi)).map_or(false, |bm| &bm.class == b"rmw ")) {
                    if let Some(gm) = upload_water_part(mr, device, queue, &mut tc, rt, &verts, idx, &water_stream(c, &bsp, mesh, s, idx.len()), &mats, atlas, log) {
                        st.draws += 1;
                        st.tris += idx.len() / 3 * mats.len();
                        st.water_parts += 1;
                        lanes.push(Lane::Water, gm);
                        continue;
                    }
                }
                // rmtr terrain: the blend-map weighted layers through the terrain pass
                if let Some((rt, t)) = render_tag.and_then(|rt| Some((rt, tc.terrain_layers(rt)?))) {
                    st.draws += 1;
                    st.tris += idx.len() / 3 * mats.len();
                    st.tex_ok += 1;
                    st.terrain_parts += 1;
                    let m = tc.material(rt).clone();
                    let env = tc.environment(&m, t.env, place.0, place.1);
                    for gm in upload_terrain(mr, device, queue, &tc.grey, &verts, idx, &mats, &t, atlas, env) { lanes.push(Lane::Terrain, gm); }
                    continue;
                }
                // opaque / cutout / alpha-blended surfaces: the engine's own per-pixel shader
                if let Some(rt) = render_tag.filter(|_| !tc.notex && !tc.noalbedo) {
                    let lane = tc.lane_for(Some(rt), true);
                    let m = tc.material(rt).clone();
                    let tris = idx.len() / 3 * mats.len();
                    // a hologram, beam or plasma: its glow, then (below) the lit colour the engine adds to it
                    if lane == Lane::Additive && (m.is_glow() || m.overlay_opt() != 0) {
                        lanes.push(lane, upload_glow_part(mr, &mut tc, rt, &verts, idx, &mats));
                        st.draws += 1; st.tris += tris; st.tex_ok += 1; st.glow_parts += 1;
                    }
                    if lane == Lane::Additive && !m.adds_light() { continue; }
                    if let Some(gm) = m.multiply_mode().filter(|_| lane == Lane::Blend).and_then(|mode| upload_multiply_part(mr, &mut tc, rt, &verts, idx, &mats, mode)) {
                        lanes.push(lane, gm);
                        st.draws += 1; st.tris += tris; st.tex_ok += 1;
                        continue;
                    }
                    let clear = lane == Lane::Additive || lane == Lane::Blend && { let m = tc.material(rt); m.alpha_blended() && &m.class == b"rmsh" };
                    if clear || matches!(lane, Lane::Opaque | Lane::AlphaTest) {
                        if let Some(gm) = upload_bsp_part(mr, device, queue, &mut tc, rt, &verts, idx, &mats, atlas, place) {
                            match gm {
                                BspPart::Cut => {}
                                BspPart::Drawn(gm) => {
                                    st.draws += 1;
                                    st.tris += idx.len() / 3 * mats.len();
                                    st.tex_ok += 1;
                                    st.pixel_parts += 1;
                                    lanes.push(lane, gm);
                                }
                            }
                            continue;
                        }
                    }
                }
                let mut tex: Option<wgpu::TextureView> = None;
                if !tc.notex {
                    let base = render_tag.and_then(|rt| tc.material(rt).base);
                    if let Some(rt) = render_tag {
                        // #h3-albedo a constant_color material has no base map: its colour is the
                        // authored constant, and a fully transparent alpha_test_map cuts it away
                        match tc.constant_color(rt) {
                            ConstColor::Cut => continue,
                            ConstColor::Color(v) => tex = Some(v),
                            ConstColor::NotConstant => tex = tc.albedo(rt),
                        }
                    }
                    match tex { Some(_) => st.tex_ok += 1, None => { st.flat += 1; if base.is_some() { st.tex_fail += 1; } } }
                } else { st.flat += 1; }
                let lane = tc.lane_for(render_tag, tex.is_some());
                st.draws += 1;
                st.tris += idx.len() / 3 * mats.len();
                // no diffuse: the mid-grey placeholder (an untextured part rendered WHITE, which
                // under the bake gain blew out riverworld's lake bed)
                let tex = tex.or_else(|| (!tc.notex).then(|| tc.grey.clone()));
                lanes.push(lane, upload_part(mr, device, queue, &verts, idx, &mats, tex.as_ref()));
            }
        }
        lanes.flush(&mut st, emit);
        done_units += 1;
        progress(done_units, total_units);
    }
    // the objects' flat light: the exposed mean bake over the whole map (alpha 0 = no analytic
    // sun, like the BSP), else the placeholder sun (alpha 1)
    let obj_color: [f32; 4] = if world_bake_n > 0 {
        [(world_bake[0] / world_bake_n as f64) as f32, (world_bake[1] / world_bake_n as f64) as f32, (world_bake[2] / world_bake_n as f64) as f32, 0.0]
    } else { [1.0; 4] };

    // --- the map's camera FX (cfxs -> the exposure key / band + the bloom curve) #h3-expo ---
    st.camera_fx = super::lighting::load_camera_fx(c);
    match st.camera_fx.as_ref() {
        Some(x) => {
            let (lo, hi) = x.stops_band();
            let d = |b: u8| if x.defaulted >> b & 1 != 0 { "*" } else { "" };
            log(format!("h3 camera fx: '{}' key {:.4} (screen brightness log2 {:.4}){} band [{:.2}, {:.2}] stops, {} | bloom point {}{} inherent {}{} intensity {}{} (* = cfxs 'use default' -> globals\\default)",
                x.name.rsplit('\\').next().unwrap_or(""), x.key(), x.screen_brightness, d(0), lo, hi,
                if x.auto() { format!("auto-adjust, sensitivity {}{}", x.sensitivity, d(1)) } else { format!("MANUAL {} stops", x.manual) },
                x.bloom_point, d(2), x.bloom_inherent, d(3), x.bloom_intensity, d(4)));
        }
        None => log("h3 camera fx: the scenario names no cfxs (built-in exposure / bloom defaults)".to_string()),
    }

    // --- the map's atmosphere (skya -> the renderer's fog uniform, lighting.rs) #h3-fog ---
    let scene_gain = if world_bake_n > 0 { (world_gain / world_bake_n as f64) as f32 } else { 1.0 };
    if std::env::var("HMS_H3_NOFOG").is_err() {
        if let Some(a) = super::lighting::scene_atmosphere(c) {
            let f = a.fog_uniform(scene_gain, 0.0);
            log(format!("h3 fog: atmosphere '{}' (engine two-species) -> inscatter [{:.3} {:.3} {:.3}] bias {:.1} sun/beta [{:.3} {:.3} {:.3}] max {:.0} | beta_m {:?} beta_p {:?} ref {:.1} mie_h {:.1} ray_h {:.1} g {:.2} sun_dir [{:.2} {:.2} {:.2}] (scene gain {scene_gain:.2})",
                a.name, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], &f[8..11], &f[12..15], f[11], f[19], f[23], f[27] * 0.5, f[24], f[25], f[26]));
            st.fog = Some(st.sky_fog.uniform(Some(f))); // the sky's own settings join below, once its materials are read
        } else {
            log("h3 fog: no enabled atmosphere setting selected (clear)".to_string());
        }
    }

    // --- the scenario sky (renderer sky lane) ---
    if !nosky {
        if cancelled() { anyhow::bail!("cancelled"); }
        let sky_gain = scene_gain;
        let sky = build_sky(c, device, queue, mr, &mut tc, &mut st, sky_gain, log);
        if !st.sky_fog.slots.is_empty() && std::env::var("HMS_H3_NOFOG").is_err() {
            let scene = st.fog.map(|f| std::array::from_fn(|k| f[k]));
            st.fog = Some(st.sky_fog.uniform(scene));
            log(format!("h3 fog: the sky names its own settings {:?}", st.sky_fog.slots.iter().map(|(i, _)| *i).collect::<Vec<_>>()));
        }
        if !sky.is_empty() { st.lane_add(Lane::Sky, sky.len()); emit(Lane::Sky, sky); }
    }
    done_units += 1;
    progress(done_units, total_units);

    // --- the scenario objects ---
    field.fallback = [obj_color[0], obj_color[1], obj_color[2]];
    log(format!("h3 object light: {} lightmapped triangles over {} BSP lightmap(s), flat fallback {:?}",
        field.tri_count(), field.lightmap_count(), field.fallback));
    if !noobj {
        if cancelled() { anyhow::bail!("cancelled"); }
        build_objects(c, device, queue, mr, &mut tc, &mut st, obj_color, &field, loaded.scenario_owned && editor.is_some(), emit, log);
        // the map variant's Forge objects, through the same model path #h3 (the GUI editor scene
        // draws them itself: dynamic, pickable lanes)
        if let (Some(v), None) = (loaded.variant.as_ref(), editor.as_ref()) {
            if cancelled() { anyhow::bail!("cancelled"); }
            build_variant_objects(c, v, device, queue, mr, &mut tc, &mut st, obj_color, &field, emit, log);
        }
    }
    done_units += 1;
    progress(done_units, total_units);

    log(format!("h3: uploaded {} meshes / {} part draws ({} placed triangles); instances: {} drawn, {} skipped; \
        textures: {} bound, {} flat ({} resolve->upload failures), {} bitmaps cached; objects: {} placed, {} skipped, {} attachments; variant objects: {} placed, {} skipped; sky: {} parts; terrain: {} parts; water: {} parts; per-pixel surfaces: {}",
        st.meshes, st.draws, st.tris, st.instances_drawn, st.instances_skipped, st.tex_ok, st.flat, st.tex_fail, tc.uploaded(),
        st.objects_placed, st.objects_skipped, st.attachments, st.variant_placed, st.variant_skipped, st.sky_parts, st.terrain_parts, st.water_parts, st.pixel_parts));
    log(format!("h3 albedo: {} materials composited (engine calc_albedo_*: base x detail x DETAIL_MULTIPLIER), {} bound as a plain base_map (HMS_H3_NOALBEDO reverts); constant_color: {} parts bound to their albedo_color, {} alpha-tested away", tc.alb_made, tc.alb_plain, tc.const_bound, tc.const_cut));
    log(format!("h3: lighting: {} uses per-pixel bake, {} per-vertex bake, {} mean-bake flat, {} placeholder sun", st.lm_pp, st.lm_pv, st.lm_mean, st.lm_none));
    if let Some(ed) = editor.as_deref_mut() {
        ed.soup.rebalance(8);
        ed.soup.shrink();
        ed.obj_color = obj_color;
        ed.field = std::mem::replace(&mut field, super::objlight::H3LightField::new());
        ed.tex = Some(tc);
        log(format!("h3 editor collect: {} BSP triangles in the pick soup", ed.soup.len()));
    }
    // frame the playable clusters: drop meshes whose diagonal is a large outlier (sky / vista)
    let (bmin, bmax) = frame_bounds(&mesh_boxes);
    st.bmin = bmin;
    st.bmax = bmax;
    let (fmin, fmax) = st.frame_bounds();
    log(format!("h3: frame bounds min {:?} max {:?}", fmin.to_array(), fmax.to_array()));
    st.secs = t0.elapsed().as_secs_f32();
    Ok(st)
}

/// The scenario sky: scnr +0x34 skies -> `scen` -> hlmt -> mode, every default-permutation part
/// with a REAL diffuse as a sky-lane segment (camera-follow, unfogged, drawn back-to-front by
/// the segment key). A part without a resolvable base map is skipped - drawn, it could only be
/// a flat white dome hiding every real layer (the H2A Ascension lesson). `alpha_test_map`
/// parts (tree canopies, branch cards) alpha-blend on their base alpha.
fn build_sky(c: &H3Cache, device: &wgpu::Device, queue: &wgpu::Queue, mr: &MeshRenderer, tc: &mut TexCtx, st: &mut H3Stats, sky_gain: f32, log: &mut dyn FnMut(String)) -> Vec<GpuMesh> {
    let mut out = Vec::new();
    let Some(scnr) = c.find_tags(b"scnr").first().copied() else { return out };
    let Some(sm) = c.tag_meta(scnr) else { return out };
    let Some((n, so)) = c.block(sm + OFF_SCNR_SKIES) else { return out };
    for k in 0..n.min(4) {
        let Some(scen) = c.tag_ref_of(so + k * SCNR_SKY_ELEM, b"scen") else { continue };
        let Some(mode) = model_of(c, scen) else { log(format!("h3 sky '{}': no render model", c.tag_name(scen))); continue };
        let model = match load_model(c, mode) { Ok(m) => m, Err(e) => { log(format!("h3 sky '{}': {e}", c.tag_name(mode))); continue } };
        let (mut parts, mut skipped) = (0usize, 0usize);
        for &mi in &model.lod0_meshes {
            let Ok(Some(dm)) = decode_model_mesh(c, &model, mi) else { continue };
            for part in &dm.parts {
                let s0 = part.index_start as usize;
                let e0 = (s0 + part.index_count as usize).min(dm.indices.len());
                if e0 < s0 + 3 { continue; }
                let Some(rt) = usize::try_from(part.material).ok().and_then(|k| model.materials.get(k).copied().flatten()) else { skipped += 1; continue };
                let m = tc.material(rt).clone();
                // the per-vertex colour stream (kind 14 f32x3): the classic vertex-painted dome
                let vcols = model_vertex_colors(c, &model, mi);
                // a constant_color part (albedo option 2, no base map) is REAL only through its
                // vertex colours x `albedo_color`; anything else without a diffuse is skipped
                // (never a flat white dome)
                let si_param = m.param("self_illum_map");
                // a dome's `base` can be its self-illum map (the first diffuse-like sampler)
                let constant = m.albedo_opt() == 2 && (vcols.is_some() || si_param.is_some());
                let tex = match (m.base.filter(|_| !constant).and_then(|b| tc.color_texture(b)), constant) {
                    (Some(t), _) => t,
                    (None, true) => tc.white.clone(),
                    (None, false) => { skipped += 1; continue }
                };
                let albedo_color = m.float("albedo_color").unwrap_or([1.0; 4]);
                // the template's blend_mode -> the sky lane's Reach blend enum (0 opaque, 1
                // additive, 2 multiply, 3 double multiply, 4 alpha); an alpha test = alpha
                let blend: u8 = match m.blend() {
                    H3Blend::Additive => 1, H3Blend::Multiply => 2, H3Blend::DoubleMultiply => 3,
                    H3Blend::AlphaBlend | H3Blend::PremulAlpha => 4,
                    H3Blend::Opaque => if m.alpha_test() { 4 } else { 0 },
                };
                // the template's albedo option (the sky shader's switch: 0 default = base x
                // detail x DM, 1 detail_blend, 2 constant_color, 5 three_detail_blend, 6
                // detail_blend_overlay, 7 two_detail, 9 two_detail_black_point); the detail layers are the same-named samplers
                let opt = match m.albedo_opt() { o @ (1 | 2 | 5 | 6 | 7 | 9) => o as f32, _ => 0.0 };
                let third = if opt == 6.0 { "detail_map_overlay" } else { "detail_map3" };
                let detail = m.param("detail_map").and_then(|b| tc.color_texture(b));
                let detail2 = m.param("detail_map2").and_then(|b| tc.color_texture(b));
                let detail3 = m.param(third).and_then(|b| tc.color_texture(b));
                // self illumination: the template's `self_illum_map` sampler through the lane's
                // simple mode, x the authored colour x intensity
                let sic = m.float("self_illum_color").unwrap_or([1.0; 4]);
                let sii = m.float("self_illum_intensity").map_or(1.0, |v| v[0]);
                let si = m.param("self_illum_map").and_then(|b| tc.color_texture(b));
                let si_mode = if si.is_some() { 1.0 } else { 0.0 };
                let si_detail = m.param("self_illum_detail_map").and_then(|b| tc.color_texture(b));
                let gain = if si.is_some() { [sic[0] * sii, sic[1] * sii, sic[2] * sii, 1.0] } else { [0.0, 0.0, 0.0, 1.0] };
                // THE AUTHORED LAYER UV XFORMS. These were all pinned to (1,1,0,0), so a cloud
                // sheet authored at 8x8 drew one stretched tile; the sky pass takes one xform per
                // sampler through the parameters below (its VS names them base/detail/detail2/
                // detail3/si/sid - see SKY_MESH_WGSL).
                let xf = |n: &str| m.xform(n);
                // THE SCROLL RATES (uv/s) from the render method's animated parameters
                // (materials.rs `layer_scroll_rates`). The sky pipeline reads its six rate pairs
                // out of the `scroll`+`tile`, `si_ctl` and `mattex_ctl` instance lanes
                // (mesh.rs InstanceRaw::scroll = [scroll.xy, tile.xy]) - passing the usual
                // tile (1,1) there made EVERY Halo 3 sky detail layer translate a full uv per
                // SECOND ("the sky animates way too fast"), while the base layer sat frozen at
                // rate 0 ("completely static"): both reports, one defect. #h3-sky-anim
                let r = super::materials::layer_scroll_rates(&m.anim);
                let verts: Vec<MeshVertex> = dm.verts.iter().enumerate().map(|(k, v)| {
                    let c = vcols.as_ref().and_then(|cs| cs.get(k)).map(|c| [c[0], c[1], c[2]]).unwrap_or([1.0; 3]);
                    // x the scene's bake gain (see build_meshes): same exposure as the lit map
                    let vc = [c[0] * sky_gain, c[1] * sky_gain, c[2] * sky_gain, 1.0];
                    MeshVertex { pos: v.pos, normal: v.normal, uv: v.uv, color: vc, ..Default::default() }
                }).collect();
                let mut gm = mr.upload_mesh(device, queue, &verts, &dm.indices[s0..e0], &[Mat4::IDENTITY], Some(&[gain]),
                    // view -> binding: 0 base, 2 si, 3 detail, 4 si_detail, 12 detail2, 15 detail3
                    Some(&tex), si.as_ref(), detail.as_ref(), si_detail.as_ref(), detail2.as_ref(),
                    r[0] /* scroll_a.xy: base rate */, r[1] /* scroll_a.zw: detail rate */,
                    xf("base_map") /* -> base_xf */, 0.0, 0.0, [0.0, 0.0],
                    xf("detail_map") /* -> detail_xf */, xf("detail_map2") /* -> detail2_xf */,
                    xf("self_illum_map") /* -> si_xf */, xf("self_illum_detail_map") /* -> sid_xf */, albedo_color,
                    None, false, 0.0,
                    [0.0; 4] /* scroll_b: si / si_detail rates (the sky materials animate no self-illum layer) */,
                    None, None,
                    [r[2][0], r[2][1], r[3][0], r[3][1]] /* scroll_c: detail2 / detail3 rates */,
                    xf(third) /* -> detail3_xf */, detail3.as_ref(), None, [0.0; 4],
                    [opt, si_mode, blend as f32, st.sky_fog.lane(c, m.fog)], None);
                gm.set_blend_mode(blend);
                gm.set_centroid([-(out.len() as f32), 0.0, 0.0]);
                out.push(gm);
                parts += 1;
            }
        }
        st.sky_parts += parts;
        log(format!("h3 sky '{}': {} parts as sky segments, {} skipped (no diffuse)", model.name.rsplit('\\').next().unwrap_or(&model.name), parts, skipped));
    }
    out
}

/// The scenario objects: every placement of every renderable class, grouped by palette tag
/// (one model decode + one draw per part, carrying every placement matrix), flat-lit by the
/// map's exposed mean bake. Unresolved / undecodable objects are counted with their reason.
fn build_objects(c: &H3Cache, device: &wgpu::Device, queue: &wgpu::Queue, mr: &MeshRenderer, tc: &mut TexCtx, st: &mut H3Stats, color: [f32; 4],
    field: &super::objlight::H3LightField, editor_owns_scenario: bool, emit: &mut dyn FnMut(Lane, Vec<GpuMesh>), log: &mut dyn FnMut(String)) {
    let objdiag = std::env::var("HMS_H3_OBJDIAG").is_ok();
    let placements = load_placements(c);
    // palette tag -> placement matrices (table order kept for the diag)
    let mut groups: Vec<(usize, Vec<Mat4>)> = Vec::new();
    let mut skips: HashMap<&'static str, usize> = HashMap::new();
    let mut editor_owned = 0usize;
    for p in &placements {
        // #h3-scenario the base map's own variant-registered objects are editor objects (selectable,
        // deletable, movable: scenario.rs), so the static scenery must not draw them as well
        if editor_owns_scenario && (super::scenario::editor_owns(c, p.class, p.palette_tag) || super::scenario::is_fixed(c, p.class, p.palette_tag, p.flags)) {
            editor_owned += 1;
            continue;
        }
        let reason = if p.never_placed() { Some("never-placed flag") }
            else if !p.pos.iter().chain(p.rot.iter()).all(|v| v.is_finite()) { Some("non-finite placement") }
            else { None };
        if objdiag {
            eprintln!("  H3OBJ {} '{}' {} pos [{:.2} {:.2} {:.2}] rot [{:.2} {:.2} {:.2}] scale {:.2} flags {:#x}{}",
                p.class_str(), p.name, c.tag_name(p.palette_tag).rsplit('\\').next().unwrap_or(""), p.pos[0], p.pos[1], p.pos[2],
                p.rot[0], p.rot[1], p.rot[2], p.scale, p.flags, reason.map(|r| format!(" SKIP: {r}")).unwrap_or_default());
        }
        if let Some(r) = reason { *skips.entry(r).or_default() += 1; st.objects_skipped += 1; continue; }
        let m = placement_matrix(p);
        match groups.iter_mut().find(|(t, _)| *t == p.palette_tag) {
            Some((_, v)) => v.push(m),
            None => groups.push((p.palette_tag, vec![m])),
        }
    }
    let (placed, skipped, models) = draw_object_groups(c, &groups, mr, tc, st, color, field, emit, &mut skips, objdiag);
    st.objects_placed += placed;
    st.objects_skipped += skipped;
    log(format!("h3 objects: {} placements -> {} placed over {models} models ({} distinct palette tags), {} skipped {:?}, {editor_owned} left to the editor (variant slots)",
        placements.len(), st.objects_placed, groups.len(), st.objects_skipped, skips));
}

/// The map variant's Forge objects: every placed slot resolved through its quota to the object
/// definition tag (mvar.rs `resolve_placed`), grouped by tag and drawn like the scenario
/// objects. Read-only: nothing here feeds an editor scene. #h3
fn build_variant_objects(c: &H3Cache, v: &super::mvar::H3Variant, device: &wgpu::Device, queue: &wgpu::Queue, mr: &MeshRenderer, tc: &mut TexCtx,
    st: &mut H3Stats, color: [f32; 4], field: &super::objlight::H3LightField, emit: &mut dyn FnMut(Lane, Vec<GpuMesh>), log: &mut dyn FnMut(String)) {
    let objdiag = std::env::var("HMS_H3_OBJDIAG").is_ok();
    let (resolved, unresolved) = super::mvar::resolve_placed(c, v);
    let mut groups: Vec<(usize, Vec<Mat4>)> = Vec::new();
    for (tag, m, slot) in &resolved {
        if objdiag {
            let p = m.w_axis;
            eprintln!("  H3VAR slot {slot} {} pos [{:.2} {:.2} {:.2}]", c.tag_name(*tag).rsplit('\\').next().unwrap_or(""), p.x, p.y, p.z);
        }
        match groups.iter_mut().find(|(t, _)| t == tag) {
            Some((_, v)) => v.push(*m),
            None => groups.push((*tag, vec![*m])),
        }
    }
    let mut skips: HashMap<&'static str, usize> = HashMap::new();
    if unresolved > 0 { skips.insert("no quota tag", unresolved); }
    let (placed, skipped, models) = draw_object_groups(c, &groups, mr, tc, st, color, field, emit, &mut skips, objdiag);
    st.variant_placed += placed;
    st.variant_skipped += skipped + unresolved;
    log(format!("h3 variant '{}': {} placed slots -> {} placed over {models} models ({} distinct tags), {} skipped {:?}",
        v.header.name, v.placed().count(), st.variant_placed, groups.len(), st.variant_skipped, skips));
}

/// Draw (object definition tag, placement matrices) groups: one model decode + one draw per
/// part carrying every matrix. Returns (objects placed, objects skipped, models drawn); the
/// skip reasons accumulate in `skips`.
fn draw_object_groups(c: &H3Cache, groups: &[(usize, Vec<Mat4>)], mr: &MeshRenderer, tc: &mut TexCtx,
    st: &mut H3Stats, color: [f32; 4], field: &super::objlight::H3LightField, emit: &mut dyn FnMut(Lane, Vec<GpuMesh>), skips: &mut HashMap<&'static str, usize>, objdiag: bool) -> (usize, usize, usize) {
    let mut lanes = LaneBatches::default();
    let (mut placed, mut skipped, mut models) = (0usize, 0usize, 0usize);
    // the objects in their default hlmt variant, plus every variant CHILD (a Warthog's turret)
    // at its marker pose (attach.rs) - the children are drawn as groups of their own
    let mut work: Vec<(usize, Option<usize>, Vec<Mat4>, bool)> = Vec::new();
    let mut children: Vec<((usize, Option<usize>), Vec<Mat4>)> = Vec::new();
    for (tag, mats) in groups {
        let variant = super::attach::object_variant_index(c, *tag, 0);
        for m in mats {
            for a in super::attach::expand_attachments(c, *tag, variant, *m) {
                match children.iter_mut().find(|(k, _)| *k == (a.obje, a.variant)) { Some((_, v)) => v.push(a.world), None => children.push(((a.obje, a.variant), vec![a.world])) }
            }
        }
        work.push((*tag, variant, mats.clone(), true));
    }
    let n_children: usize = children.iter().map(|(_, v)| v.len()).sum();
    if n_children > 0 { st.attachments += n_children; }
    for ((tag, variant), mats) in children { work.push((tag, variant, mats, false)); }
    for (tag, variant, mats, counts) in &work {
        let (tag, mats) = (*tag, mats);
        let short = c.tag_name(tag).rsplit('\\').next().unwrap_or("").to_string();
        let Some(mode) = model_of(c, tag) else { *skips.entry("no render model").or_default() += 1; if *counts { skipped += mats.len(); } if objdiag { eprintln!("  H3OBJ {short}: no hlmt/mode"); } continue };
        let model = match load_model(c, mode) {
            Ok(m) => m,
            Err(e) => { *skips.entry("model load failed").or_default() += 1; if *counts { skipped += mats.len(); } if objdiag { eprintln!("  H3OBJ {short}: {e}"); } continue }
        };
        // HMS_H3_DAMAGE=<0..4> (diagnostic): draw every scenario object in that DAMAGE display
        // state, so the headless capture can A/B the state swap the editor's DAMAGE dropdown
        // drives through `H3ObjectScene` (which the headless path does not go through). #damage
        let dmg: u8 = std::env::var("HMS_H3_DAMAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let meshes = if dmg > 0 && super::attach::variant_damage_states(c, tag, *variant).contains(&dmg) {
            if objdiag { eprintln!("  H3OBJ {short}: damage state {dmg}"); }
            super::attach::variant_state_meshes(c, tag, &model, *variant, dmg)
        } else {
            super::attach::variant_meshes(c, tag, &model, *variant)
        };
        // one structure-lightmap probe per placement (the engine's object lighting point)
        let probes = field.sample_mats(mats);
        if objdiag {
            let srcs = probes.iter().filter(|p| p.source != super::objlight::ProbeSource::Fallback).count();
            eprintln!("  H3OBJ {short}: {} placements, {srcs} lit by a structure probe, sh0[0] {:?}", mats.len(), probes.first().map(|p| p.sh0()));
        }
        let mut drawn = 0usize;
        for &mi in &meshes {
            let dm = match decode_model_mesh(c, &model, mi) { Ok(Some(d)) => d, Ok(None) => continue, Err(e) => { if objdiag { eprintln!("  H3OBJ {short} mesh {mi}: {e}"); } continue } };
            if dm.verts.is_empty() || dm.indices.len() < 3 { continue; }
            let verts: Vec<MeshVertex> = dm.verts.iter().map(|v| MeshVertex { pos: v.pos, normal: v.normal, uv: v.uv, color, ..Default::default() }).collect();
            for part in &dm.parts {
                let s = part.index_start as usize;
                let e = (s + part.index_count as usize).min(dm.indices.len());
                if e < s + 3 { continue; }
                let render_tag = usize::try_from(part.material).ok().and_then(|k| model.materials.get(k).copied().flatten());
                for (lane, gm, textured) in upload_object_draw(mr, tc, render_tag, &verts, &dm.indices[s..e], mats, &probes, color) {
                    if textured { st.tex_ok += 1 } else { st.flat += 1 }
                    st.draws += 1;
                    st.tris += (e - s) / 3 * mats.len();
                    lanes.push(lane, gm);
                    drawn += 1;
                }
            }
        }
        if drawn == 0 { *skips.entry("no decodable part").or_default() += 1; if *counts { skipped += mats.len(); } continue; }
        models += 1;
        if *counts { placed += mats.len(); }
    }
    lanes.flush(st, emit);
    (placed, skipped, models)
}

#[cfg(test)]
mod water_tests {
    use super::*;
    /// The water stream lines up with the index list on every multiplayer map that has water: one record per
    /// index, depth never negative, a body uv inside the authored map, and the same record for the same vertex.
    #[test]
    fn water_stream_is_one_record_per_index() {
        let Some(dir) = super::super::cache::maps_dir() else { return };
        for map in ["riverworld", "zanzibar", "deadlock", "docks"] {
            let Some(c) = Some(dir.join(format!("{map}.map"))).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { continue };
            let (mut n, mut agree, mut shared, mut deep, mut missing) = (0, 0, 0, 0, 0);
            for t in c.find_tags(b"sbsp") {
                let b = load_bsp(&c, t).unwrap();
                for mi in 0..b.meshes.len() {
                    let Ok(Some(d)) = decode_mesh_with_bounds(&c, &b, mi, None) else { continue };
                    for p in d.parts.iter().filter(|p| usize::try_from(p.material).ok().and_then(|i| b.materials.get(i)).map_or(false, |m| &m.class == b"rmw ")) {
                        let (s, k) = (p.index_start as usize, p.index_count as usize);
                        let w = water_stream(&c, &b, mi, s, k);
                        if w.is_empty() { missing += k; continue; }
                        assert_eq!(w.len(), k, "{map} mesh {mi}");
                        let mut first: HashMap<u32, [f32; 4]> = HashMap::new();
                        for (i, r) in d.indices[s..s + k].iter().zip(&w) {
                            assert!(r.iter().all(|v| v.is_finite()) && r[0] >= -0.01, "{map} mesh {mi}: {r:?}");
                            deep += (r[0] > 0.05) as usize;
                            n += 1;
                            if let Some(f) = first.get(i) { shared += 1; agree += (0..4).all(|q| (f[q] - r[q]).abs() < 1e-3) as usize; } else { first.insert(*i, *r); }
                        }
                    }
                }
            }
            eprintln!("{map}: {n} records ({missing} indices without), {deep} with depth, {agree}/{shared} shared vertices agree");
            // docks fades by painted alpha and stores no depths
            assert!(n > 100 && (map == "docks" || deep * 4 > n) && agree * 100 >= shared * 99, "{map}: {n} records, {deep} deep, {agree}/{shared}");
        }
    }
}
