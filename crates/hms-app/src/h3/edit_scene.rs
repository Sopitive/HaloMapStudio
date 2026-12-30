//! `H3ObjectScene`: the `ObjectScene` surface (objscene.rs) over the pure-Rust Halo 3 reader, so
//! the editor verbs (select / gizmo / place / dup / delete / undo / box-select / wireframe) work on
//! a Halo 3 map exactly as on Reach / Halo 4. #h3-edit
//!
//! Models decode through scene.rs `decode_object_geom` (the static object path's decoder) into a
//! per-mode-tag cache; a rebuild groups the live objects by render model, uploads one draw per
//! part carrying every instance matrix through scene.rs `upload_model_parts` (same textures /
//! lanes / flat bake light as the static objects), and records a pick entry (world AABB +
//! transform) per object. Picking = AABB broad phase + triangle refine in model space;
//! `raycast_scene` runs over the BSP triangle soup the load collected (scene.rs
//! `H3EditorCollect`). A model-less object draws as the editor marker cube.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use eframe::wgpu;
use glam::{Mat4, Quat, Vec3};
use crate::objinfo::ObjectInfo;
use hms_render::{GpuMesh, MeshRenderer, MeshVertex};

use super::cache::H3Cache;
use crate::h4::cache::ByteRead;
use super::edit::{h3_tag_index, H3_MARKER_TAG};
use super::hulls;
use crate::h4::collision::HullGeom;
use super::mvar::H3Variant;
use super::scene::{decode_model_geom, upload_model_parts, H3EditorCollect, H3GeomMesh, H3ModelGeom, Lane, TexCtx};
use crate::objscene::{ObjectScene, RebuiltLanes};
use crate::scene::{object_matrix, ray_aabb, raycast_mesh_local, signature, transform_aabb};

const MARKER_HALF: f32 = 0.3;

/// What the load hands the editor scene.
pub struct H3EditorAssets {
    pub cache: Arc<H3Cache>,
    pub variant: Option<(std::path::PathBuf, H3Variant)>,
    /// With no variant open: the blank canvas to adopt (scenario.rs).
    pub canvas: Option<(std::path::PathBuf, H3Variant)>,
    /// The build left the base map's own variant slots out of the static scenery: the editor
    /// must supply them.
    pub scenario_owned: bool,
    pub collect: H3EditorCollect,
    pub world_bounds: (Vec3, Vec3),
}

#[derive(Clone)]
struct PickEntry {
    datum: u32,
    min: Vec3,
    max: Vec3,
    mode_tag: u32,
    xform: Mat4,
    /// #h3-attach an hlmt variant CHILD (child obje, child variant, damage state) drawn under
    /// the parent's datum. #damage
    att: Option<(usize, Option<usize>, u8)>,
    /// The physics hull shown for an object with nothing to see, in place of its model. #h3-phys
    hull: Option<Arc<H3ModelGeom>>,
}

pub struct H3ObjectScene {
    cache: Arc<H3Cache>,
    variant: Option<(std::path::PathBuf, H3Variant)>,
    models: HashMap<u32, Option<Arc<H3ModelGeom>>>,
    /// Child-object geometry by (child obje, child variant, damage state). #h3-attach #damage
    att_models: HashMap<(usize, Option<usize>, u8), Option<Arc<H3ModelGeom>>>,
    /// #damage Geometry of a PLACED object in a damage display state, keyed by
    /// (obje, mode, hlmt variant, state 1..4). State 0 lives in `models`.
    state_models: HashMap<(usize, usize, Option<usize>, u8), Option<Arc<H3ModelGeom>>>,
    /// #damage Per-datum displayed damage state (the DAMAGE pseudo-flag; only non-default).
    /// A DISPLAY option: stored in the project file, never written to the .mvar.
    obj_damage: HashMap<u32, u8>,
    /// #damage The authored damage states per (obje, hlmt variant). Answering LOADS and parses
    /// the whole render model, and the object panel asks for the selected object's list EVERY
    /// frame, so the answer is memoised behind a `RefCell` (the query takes `&self`).
    dmg_states: std::cell::RefCell<HashMap<(usize, Option<usize>), Vec<u8>>>,
    tex: TexCtx,
    obj_color: [f32; 4],
    field: super::objlight::H3LightField,
    picks: Vec<PickEntry>,
    /// #h3-phys Stand-in hull per obje, and [collision, physics] hulls for the selected-object overlays.
    stand_ins: HashMap<usize, Option<Arc<H3ModelGeom>>>,
    hulls: std::cell::RefCell<HashMap<usize, [Option<Arc<HullGeom>>; 2]>>,
    overlay: hulls::Overlay,
    soup: crate::decal_projector::TriSoup,
    obj_scales: HashMap<u32, f32>,
    casters: HashSet<u32>,
    last_signature: u64,
    rebuild_pending: bool,
    world_bounds: (Vec3, Vec3),
    failed: Vec<String>,
}

impl H3ObjectScene {
    pub fn new(assets: H3EditorAssets, device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let H3EditorAssets { cache, variant, collect, world_bounds, canvas: _, scenario_owned: _ } = assets;
        let tex = collect.tex.unwrap_or_else(|| TexCtx::new(cache.clone(), device, queue));
        let mut models: HashMap<u32, Option<Arc<H3ModelGeom>>> = HashMap::new();
        models.insert(H3_MARKER_TAG, Some(Arc::new(marker_geom())));
        H3ObjectScene { cache, variant, models, att_models: HashMap::new(), state_models: HashMap::new(), tex, obj_color: collect.obj_color, field: collect.field, picks: Vec::new(), stand_ins: HashMap::new(), hulls: Default::default(), overlay: Default::default(), soup: collect.soup,
            obj_scales: HashMap::new(), casters: HashSet::new(), obj_damage: HashMap::new(), dmg_states: std::cell::RefCell::new(HashMap::new()),
            last_signature: 0, rebuild_pending: false, world_bounds, failed: Vec::new() }
    }
    pub fn cache(&self) -> &Arc<H3Cache> { &self.cache }
    pub fn variant(&self) -> Option<&(std::path::PathBuf, H3Variant)> { self.variant.as_ref() }
    pub fn set_variant(&mut self, v: Option<(std::path::PathBuf, H3Variant)>) { self.variant = v; }
    pub fn bounds(&self) -> Option<[f32; 6]> { self.variant.as_ref().map(|(_, v)| v.bounds) }
    pub fn pick_count(&self) -> usize { self.picks.len() }
    pub fn soup_len(&self) -> usize { self.soup.len() }
    pub fn model_count(&self) -> usize { self.models.values().filter(|m| m.is_some()).count() }

    /// #damage The damage states a placement can be displayed in: those its hlmt variant
    /// authors a permutation for, plus its variant attachments' (each child follows its own
    /// hlmt). Ascending, without 0; empty = the object has only a default state.
    pub fn object_damage_states(&self, o: &ObjectInfo) -> Vec<u8> {
        let Some(ot) = h3_tag_index(o.primary_tag) else { return Vec::new() };
        let pv = super::attach::object_variant_index(&self.cache, ot, 0);
        let mut out = self.variant_damage_states(ot, pv);
        for a in super::attach::expand_attachments(&self.cache, ot, pv, Mat4::IDENTITY) {
            for st in self.variant_damage_states(a.obje, a.variant) {
                if !out.contains(&st) { out.push(st); }
            }
        }
        out.sort_unstable();
        out
    }

    /// #damage `attach::variant_damage_states` through the per-(obje, variant) memo.
    pub fn variant_damage_states(&self, obje: usize, variant: Option<usize>) -> Vec<u8> {
        if let Some(v) = self.dmg_states.borrow().get(&(obje, variant)) { return v.clone(); }
        let v = super::attach::variant_damage_states(&self.cache, obje, variant);
        self.dmg_states.borrow_mut().insert((obje, variant), v.clone());
        v
    }

    /// Decode the models the objects need that are not cached yet (8 ms per frame, at least one).
    fn decode_budgeted(&mut self, objects: &[ObjectInfo]) -> bool {
        let t0 = std::time::Instant::now();
        let mut remaining = false;
        for o in objects {
            if o.mode_tag == 0 || self.models.contains_key(&o.mode_tag) { continue; }
            if t0.elapsed().as_millis() > 8 && self.models.len() > 1 { remaining = true; break; }
            let Some(mode) = h3_tag_index(o.mode_tag) else { self.models.insert(o.mode_tag, None); continue };
            match decode_model_geom(&self.cache, mode) {
                Ok(g) if g.tri_count() > 0 => { self.models.insert(o.mode_tag, Some(Arc::new(g))); }
                Ok(g) => { self.failed.push(format!("{}: no triangles", g.name)); self.models.insert(o.mode_tag, None); }
                Err(e) => { self.failed.push(format!("mode {mode}: {e}")); self.models.insert(o.mode_tag, None); }
            }
        }
        remaining
    }

    /// The triangles a pick entry stands for.
    fn geom_of<'a>(&'a self, p: &'a PickEntry) -> Option<&'a Arc<H3ModelGeom>> {
        if p.hull.is_some() { return p.hull.as_ref(); }
        match &p.att { Some(k) => self.att_models.get(k), None => self.models.get(&p.mode_tag) }?.as_ref()
    }

    /// #h3-phys Edges of the object's collision (0) or physics (1) hull where it is placed.
    fn hull_edges(&self, o: &ObjectInfo, which: usize) -> Vec<([f32; 3], [f32; 3])> {
        let Some(obje) = h3_tag_index(o.primary_tag) else { return Vec::new() };
        let mut memo = self.hulls.borrow_mut();
        let h = memo.entry(obje).or_insert_with(|| [hulls::collision_hull(&self.cache, obje), hulls::physics_hull(&self.cache, obje)].map(|h| h.map(Arc::new)));
        h[which].as_ref().map(|h| h.world_edges(&self.placed_matrix(o))).unwrap_or_default()
    }

    fn placed_matrix(&self, o: &ObjectInfo) -> Mat4 {
        let s = self.obj_scales.get(&o.datum).copied().unwrap_or(1.0);
        if (s - 1.0).abs() > 1e-4 { object_matrix(o) * Mat4::from_scale(Vec3::splat(s)) } else { object_matrix(o) }
    }

    fn pick_refine(&self, p: &PickEntry, origin: Vec3, dir: Vec3) -> (Option<f32>, bool) {
        let inv = p.xform.inverse();
        let lo = inv.transform_point3(origin);
        let ld = inv.transform_vector3(dir);
        match self.geom_of(p) {
            Some(g) if g.tri_count() > 0 => {
                let mut best: Option<f32> = None;
                for m in &g.meshes {
                    if let Some(t) = raycast_mesh_local(&m.verts, &m.indices, lo, ld) {
                        if best.map_or(true, |b| t < b) { best = Some(t); }
                    }
                }
                (best, true)
            }
            _ => (None, false),
        }
    }

    fn nearest_hit(&self, origin: Vec3, dir: Vec3, exclude: &[u32], min_t: f32) -> Option<(f32, u32)> {
        let mut best: Option<(f32, u32)> = None;
        for p in &self.picks {
            if exclude.contains(&p.datum) { continue; }
            let Some(aabb_t) = ray_aabb(origin, dir, p.min, p.max) else { continue };
            let (tri_t, has_mesh) = self.pick_refine(p, origin, dir);
            let t = match tri_t { Some(t) => t, None => { if has_mesh { continue; } aabb_t } };
            if t > min_t && best.map_or(true, |(bt, _)| t < bt) { best = Some((t, p.datum)); }
        }
        best
    }

    /// The palette preview: one synthetic placement of `obj_tag` at `at` through the same
    /// rebuild path (the Halo 4 preview's contract: Err(true) = still decoding, Err(false) = nothing).
    pub fn build_preview_meshes(&mut self, obj_tag: u32, _variant_sid: u32, at: Vec3, mesh: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue)
        -> Result<(Vec<GpuMesh>, Vec<GpuMesh>, Vec<GpuMesh>, Vec<GpuMesh>, Vec<GpuMesh>, Vec3, Vec3), bool> {
        let Some(obje) = h3_tag_index(obj_tag) else { return Err(false) };
        let mode = super::objects::model_of(&self.cache, obje).map(super::edit::h3_tag).unwrap_or(H3_MARKER_TAG);
        const PREVIEW_DATUM: u32 = 0xF2F0_0000;
        let objects = [ObjectInfo { datum: PREVIEW_DATUM, type_sig: 0, sig0: 0, sig1: 0, pos: [at.x, at.y, at.z], health: 1.0, shield: 1.0,
            mode_tag: mode, fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], attached: [0; 8], primary_tag: obj_tag, variant_name_sid: 0 }];
        let colors: HashMap<u32, (u8, u8)> = HashMap::from([(PREVIEW_DATUM, (super::palette::TEAM_NEUTRAL, 0xFF))]);
        let saved_picks = std::mem::take(&mut self.picks);
        let saved_overlay = std::mem::take(&mut self.overlay);
        let saved_sig = self.last_signature;
        let saved_pending = self.rebuild_pending;
        self.rebuild_pending = true;
        let mut out = None;
        for _ in 0..8 {
            out = ObjectScene::maybe_rebuild(self, &objects, &colors, mesh, device, queue).or(out);
            if !self.rebuild_pending { break; }
        }
        let complete = !self.rebuild_pending;
        let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in &self.picks { mn = mn.min(p.min); mx = mx.max(p.max); }
        self.picks = saved_picks;
        let overlay = std::mem::replace(&mut self.overlay, saved_overlay);
        self.last_signature = saved_sig;
        self.rebuild_pending = saved_pending;
        if !complete { return Err(true); }
        let Some(mut l) = out else { return Err(false) };
        l.blend.extend(overlay.preview_mesh(mesh, device, queue));
        if mn.x > mx.x || (l.opaque.is_empty() && l.cutout.is_empty() && l.holo.is_empty() && l.holo_solid.is_empty() && l.blend.is_empty()) { return Err(false); }
        Ok((l.opaque, l.cutout, l.holo, l.holo_solid, l.blend, mn, mx))
    }
}

/// scnr +0x24C Player Starting Locations (0x18): position @0, facing yaw / pitch @0xC / @0x10
/// (radians as stored; the plugin's `degree2` displays them in degrees), bsp index i16 @0x14.
pub const OFF_SCNR_STARTING_LOCATIONS: usize = 0x24C;
pub const STARTING_LOCATION_ELEM: usize = 0x18;

/// The spawn-camera candidates of a Halo 3 map (spawn_camera.rs): the scenario's spawn
/// placements classified by tag path (facing = the placement's yaw), the loaded variant's
/// placed spawn objects (initial spawns first, with their team), and the scnr player starting
/// locations (stored yaw / pitch).
pub fn spawn_candidates(c: &H3Cache, variant: Option<&H3Variant>) -> Vec<crate::spawn_camera::Candidate> {
    use crate::spawn_camera::{classify_tag_path, Candidate, Kind};
    let mut out = Vec::new();
    for p in super::objects::load_placements(c) {
        if p.never_placed() { continue; }
        let Some(kind) = classify_tag_path(c.tag_name(p.palette_tag)) else { continue };
        let (fwd, _) = crate::h4::objects::euler_to_basis(p.rot);
        out.push(Candidate::new(kind, Vec3::from(p.pos), fwd));
    }
    if let Some(v) = variant {
        for o in v.placed() {
            let Some(tag) = v.quota_of(o).and_then(|q| super::mvar::quota_tag(c, q)) else { continue };
            let name = c.tag_name(tag).to_ascii_lowercase();
            let Some(base) = classify_tag_path(&name) else { continue };
            if !base.is_spawn() { continue; }
            let kind = if name.contains("initial") { Kind::VariantInitialSpawn } else { Kind::VariantSpawn };
            let team = if o.team < 8 { o.team as i8 } else { 8 };
            out.push(Candidate::new(kind, Vec3::from(o.pos), Vec3::from(o.fwd)).team(team));
        }
    }
    if let Some(sm) = c.find_tags(b"scnr").first().and_then(|&t| c.tag_meta(t)) {
        if let Some((n, o)) = c.block(sm + OFF_SCNR_STARTING_LOCATIONS) {
            let d = c.data();
            for i in 0..n.min(64) {
                let e = o + i * STARTING_LOCATION_ELEM;
                let pos = Vec3::new(d.f32_at(e), d.f32_at(e + 4), d.f32_at(e + 8));
                let (mut yaw, mut pitch) = (d.f32_at(e + 0xC), d.f32_at(e + 0x10));
                if yaw.abs() > 7.0 || pitch.abs() > 7.0 { yaw = yaw.to_radians(); pitch = pitch.to_radians(); }
                if !pos.is_finite() || !yaw.is_finite() || !pitch.is_finite() { continue; }
                out.push(Candidate::new(Kind::StartingLocation, pos, Vec3::new(yaw.cos(), yaw.sin(), 0.0)).pitch(pitch));
            }
        }
    }
    out
}

/// The spawn camera of a Halo 3 map through the shared rule (`spawn_camera::choose`).
pub fn spawn_camera_for(c: &H3Cache, variant: Option<&H3Variant>, playable: Option<(Vec3, Vec3)>, scene_bounds: Option<(Vec3, Vec3)>, raycast: Option<crate::spawn_camera::Raycast>) -> Option<crate::spawn_camera::Pose> {
    let cands = spawn_candidates(c, variant);
    let vols = crate::spawn_camera::Volumes { playable_bounds: playable, scene_bounds, ..Default::default() };
    crate::spawn_camera::choose(&cands, &vols, raycast)
}

impl H3ObjectScene {
    /// The spawn camera over this scene's candidates, stood off the BSP soup + the placed
    /// objects (`raycast_solid`). `playable` = the framed cluster bounds when the load has them.
    pub fn spawn_camera_framed(&self, playable: Option<(Vec3, Vec3)>) -> Option<crate::spawn_camera::Pose> {
        let variant = self.variant.as_ref().map(|(_, v)| v);
        let scene = self.scene_bounds().map(|(a, b)| (Vec3::from(a), Vec3::from(b)));
        let rc = |o: Vec3, d: Vec3, m: f32| ObjectScene::raycast_solid(self, o, d, m);
        let raycast: Option<crate::spawn_camera::Raycast> = if self.soup.len() > 0 { Some(&rc) } else { None };
        spawn_camera_for(&self.cache, variant, playable, scene, raycast)
    }
}

/// A model smaller than this (world units, longest side) is marked with the holo cube.
const MIN_VISIBLE_SIZE: f32 = 0.05;

/// The unit holo cube: a `MARKER_HALF` half-extent box standing on the object origin, one part
/// with no material (drawn on the blend lane).
fn marker_geom() -> H3ModelGeom {
    let h = MARKER_HALF;
    let (z0, z1) = (0.0, 2.0 * h);
    let corners = [[-h, -h, z0], [h, -h, z0], [h, h, z0], [-h, h, z0], [-h, -h, z1], [h, -h, z1], [h, h, z1], [-h, h, z1]];
    let faces: [([usize; 4], [f32; 3]); 6] = [
        ([0, 3, 2, 1], [0.0, 0.0, -1.0]), ([4, 5, 6, 7], [0.0, 0.0, 1.0]), ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
        ([2, 3, 7, 6], [0.0, 1.0, 0.0]), ([1, 2, 6, 5], [1.0, 0.0, 0.0]), ([3, 0, 4, 7], [-1.0, 0.0, 0.0]),
    ];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (f, n) in &faces {
        let base = verts.len() as u32;
        for (k, &ci) in f.iter().enumerate() {
            let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]][k];
            verts.push(MeshVertex { pos: corners[ci], normal: *n, uv, color: [1.0; 4], ..Default::default() });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    H3ModelGeom {
        name: "editor marker cube".into(),
        materials: vec![None],
        meshes: vec![H3GeomMesh { verts, indices, parts: vec![super::geometry::Part { material: 0, index_start: 0, index_count: 36, ..Default::default() }] }],
        min: Vec3::new(-h, -h, z0),
        max: Vec3::new(h, h, z1),
    }
}

impl ObjectScene for H3ObjectScene {
    fn has_cache(&self) -> bool { true }
    fn invalidate(&mut self) { self.last_signature = 0; }
    fn rebuild_pending(&self) -> bool { self.rebuild_pending }

    fn maybe_rebuild(&mut self, objects: &[ObjectInfo], colors: &HashMap<u32, (u8, u8)>, mr: &MeshRenderer, _device: &wgpu::Device, _queue: &wgpu::Queue) -> Option<RebuiltLanes> {
        let scale_sig = self.obj_scales.iter().fold(0u64, |acc, (d, s)| acc ^ (*d as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(s.to_bits() as u64));
        // #damage a displayed damage state swaps the object's permutations -> rebuild.
        let damage_sig = self.obj_damage.iter().fold(0u64, |acc, (d, s)| acc ^ ((*d as u64) << 3 | *s as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        let sig = signature(objects, colors) ^ scale_sig ^ damage_sig;
        if sig == self.last_signature && !self.rebuild_pending { return None; }
        self.last_signature = sig;
        let n_failed = self.failed.len();
        self.rebuild_pending = self.decode_budgeted(objects);
        for f in &self.failed[n_failed..] { log::warn!("h3 editor model: {f}"); }
        // group by (render model, damage display state), first-seen order. #damage state 0 draws
        // the mode tag's own geometry (`models`); a damaged state draws a (obje, mode, variant,
        // state) entry of `state_models`, so two placements of one vehicle in different states
        // are two draws.
        let mut by_mode: HashMap<(u32, u64), Vec<Mat4>> = HashMap::new();
        let mut order: Vec<(u32, u64)> = Vec::new();
        let mut geom_by_key: HashMap<(u32, u64), Arc<H3ModelGeom>> = HashMap::new();
        let mut att: HashMap<(usize, Option<usize>, u8), (Vec<Mat4>, u32)> = HashMap::new();
        let mut att_order: Vec<(usize, Option<usize>, u8)> = Vec::new();
        self.picks.clear();
        self.overlay = Default::default();
        for o in objects {
            if o.mode_tag == 0 || o.mode_tag == 0xFFFF_FFFF { continue; }
            // a model that decodes to nothing leaves the marker cube (or the hull below)
            let mode = if matches!(self.models.get(&o.mode_tag), Some(None)) { H3_MARKER_TAG } else { o.mode_tag };
            let Some(Some(geom)) = self.models.get(&mode).cloned() else { continue };
            let m = self.placed_matrix(o);
            let obje = h3_tag_index(o.primary_tag);
            let pv = obje.and_then(|ot| super::attach::object_variant_index(&self.cache, ot, 0));
            // #damage the DAMAGE pseudo-flag: when this object's hlmt variant authors the state,
            // draw its permutations from a model decoded in that state.
            let st = self.obj_damage.get(&o.datum).copied().unwrap_or(0);
            let mut sk = 0u64;
            let mut sgeom: Option<Arc<H3ModelGeom>> = None;
            if st > 0 {
                if let (Some(ot), Some(mi)) = (obje, h3_tag_index(o.mode_tag)) {
                    if self.variant_damage_states(ot, pv).contains(&st) {
                        let cache = &self.cache;
                        let failed = &mut self.failed;
                        let entry = self.state_models.entry((ot, mi, pv, st)).or_insert_with(|| {
                            match super::scene::decode_object_state_geom(cache, ot, pv, st) {
                                Ok(g) if g.tri_count() > 0 => Some(Arc::new(g)),
                                Ok(_) => None,
                                Err(e) => { failed.push(format!("{} (damage state {st}): {e}", cache.tag_name(mi))); None }
                            }
                        });
                        if let Some(g) = entry {
                            sgeom = Some(g.clone());
                            sk = (ot as u64) << 24 | (pv.map_or(0, |v| v as u64 + 1)) << 8 | st as u64;
                        }
                    }
                }
            }
            let key = (mode, sk);
            let g: &H3ModelGeom = sgeom.as_deref().unwrap_or(&geom);
            // #h3-phys a block that is solid but shows nothing (`box_*`, `wall_*`, blockers): its hull is
            // what gets picked, outlined and measured, and the hidden-block overlay draws it
            let hull = obje.and_then(|ot| {
                let c = &self.cache;
                self.stand_ins.entry(ot).or_insert_with(|| hulls::hidden_hull(c, ot).map(Arc::new)).clone()
            }).filter(|h| hulls::stands_in(&mut self.tex, (mode != H3_MARKER_TAG).then_some(g), h));
            if hull.is_none() || mode != H3_MARKER_TAG {
                by_mode.entry(key).or_insert_with(|| { order.push(key); Vec::new() }).push(m);
                if let Some(g) = &sgeom { geom_by_key.entry(key).or_insert_with(|| g.clone()); }
            }
            if let Some(h) = &hull {
                self.overlay.add(h, &m);
                let (mn, mx) = transform_aabb(h.min, h.max, &m);
                self.picks.push(PickEntry { datum: o.datum, min: mn, max: mx, mode_tag: mode, xform: m, att: None, hull });
            } else {
            let (mn, mx) = transform_aabb(g.min, g.max, &m);
            self.picks.push(PickEntry { datum: o.datum, min: mn, max: mx, mode_tag: mode, xform: m, att: None, hull: None });
            // #h3-glow nothing to see (a man cannon's model is one 3 cm card, its beam is an effect;
            // an invisible blocker cuts every part): the marker cube stands in, drawn and pickable
            if mode != H3_MARKER_TAG && ((g.max - g.min).max_element() < MIN_VISIBLE_SIZE || !super::scene::has_visible_part(&mut self.tex, g)) {
                let key = (H3_MARKER_TAG, 0u64);
                by_mode.entry(key).or_insert_with(|| { order.push(key); Vec::new() }).push(m);
                if let Some(Some(mk)) = self.models.get(&H3_MARKER_TAG) {
                    let (mn, mx) = transform_aabb(mk.min, mk.max, &m);
                    self.picks.push(PickEntry { datum: o.datum, min: mn, max: mx, mode_tag: H3_MARKER_TAG, xform: m, att: None, hull: None });
                }
            }
            }
            // #h3-attach the object's hlmt variant children at their markers, picked under the parent
            if let Some(obje) = obje {
                for a in super::attach::expand_attachments(&self.cache, obje, pv, m) {
                    // #damage a child follows the parent's state when its own hlmt authors one
                    let ast = if st > 0 && self.variant_damage_states(a.obje, a.variant).contains(&st) { st } else { 0 };
                    let key = (a.obje, a.variant, ast);
                    att.entry(key).or_insert_with(|| { att_order.push(key); (Vec::new(), o.datum) }).0.push(a.world);
                }
            }
        }
        // decode the children's geometry (cached by (obje, variant)), record their picks
        for key in &att_order {
            if !self.att_models.contains_key(key) {
                let g = super::scene::decode_object_state_geom(&self.cache, key.0, key.1, key.2).ok().filter(|g| g.tri_count() > 0).map(Arc::new);
                self.att_models.insert(*key, g);
            }
            let Some(Some(g)) = self.att_models.get(key) else { continue };
            let (mats, datum) = &att[key];
            for m in mats {
                let (mn, mx) = transform_aabb(g.min, g.max, m);
                self.picks.push(PickEntry { datum: *datum, min: mn, max: mx, mode_tag: 0, xform: *m, att: Some(*key), hull: None });
            }
        }
        let mut lanes = RebuiltLanes { opaque: Vec::new(), cutout: Vec::new(), holo: Vec::new(), holo_solid: Vec::new(), blend: Vec::new() };
        let color = self.obj_color;
        for key in order {
            let tag = key.0;
            // #damage a damaged placement draws the state's own decoded geometry
            let Some(geom) = geom_by_key.get(&key).cloned().or_else(|| self.models.get(&tag).cloned().flatten()) else { continue };
            let mats = &by_mode[&key];
            // the marker cube: a translucent placeholder (blend lane, half alpha)
            let color = if tag == H3_MARKER_TAG { [0.9, 0.9, 0.2, 0.5] } else { color };
            let mut out = |lane: Lane, gm: GpuMesh| match lane {
                Lane::Opaque | Lane::Water | Lane::Sky | Lane::Terrain => lanes.opaque.push(gm),
                Lane::AlphaTest => lanes.cutout.push(gm),
                Lane::Blend => lanes.blend.push(gm),
                Lane::Additive => lanes.holo.push(gm),
            };
            if tag == H3_MARKER_TAG {
                let (device, queue) = (_device, _queue);
                for m in &geom.meshes {
                    let verts: Vec<MeshVertex> = m.verts.iter().map(|v| MeshVertex { color, ..*v }).collect();
                    lanes.blend.push(super::scene::upload_part(mr, device, queue, &verts, &m.indices, mats, None));
                }
            } else {
                upload_model_parts(&mut self.tex, mr, &geom, mats, color, &self.field, &mut out);
            }
        }
        for key in att_order {
            let Some(Some(geom)) = self.att_models.get(&key).cloned() else { continue };
            let (mats, _) = &att[&key];
            let mut out = |lane: Lane, gm: GpuMesh| match lane {
                Lane::Opaque | Lane::Water | Lane::Sky | Lane::Terrain => lanes.opaque.push(gm),
                Lane::AlphaTest => lanes.cutout.push(gm),
                Lane::Blend => lanes.blend.push(gm),
                Lane::Additive => lanes.holo.push(gm),
            };
            upload_model_parts(&mut self.tex, mr, &geom, mats, color, &self.field, &mut out);
        }
        Some(lanes)
    }

    fn set_object_scales(&mut self, scales: HashMap<u32, f32>) { self.obj_scales = scales; }
    fn set_object_casters(&mut self, casters: HashSet<u32>) { self.casters = casters; }
    /// #damage The DAMAGE display option (project-file state; never written to the .mvar).
    fn set_object_damage(&mut self, states: HashMap<u32, u8>) { self.obj_damage = states; }
    fn damage_states_of(&self, o: &ObjectInfo) -> Vec<u8> { self.object_damage_states(o) }

    fn pick(&self, origin: Vec3, dir: Vec3) -> Option<u32> { self.nearest_hit(origin, dir, &[], f32::NEG_INFINITY).map(|(_, d)| d) }

    /// The union of every entry of the datum (the object + its attachments). #h3-attach
    fn aabb_of(&self, datum: u32) -> Option<([f32; 3], [f32; 3])> {
        let mut mn = Vec3::splat(f32::MAX);
        let mut mx = Vec3::splat(f32::MIN);
        let mut any = false;
        for p in self.picks.iter().filter(|p| p.datum == datum) {
            if !(p.min.is_finite() && p.max.is_finite()) { continue; }
            mn = mn.min(p.min); mx = mx.max(p.max); any = true;
        }
        any.then(|| (mn.into(), mx.into()))
    }

    fn object_obb(&self, datum: u32) -> Option<crate::construct::Obb> {
        let p = self.picks.iter().find(|p| p.datum == datum && p.att.is_none()).or_else(|| self.picks.iter().find(|p| p.datum == datum))?;
        let Some(g) = self.geom_of(p).filter(|_| p.att.is_none()) else { return Some(crate::construct::Obb::from_aabb(p.min, p.max)) };
        if g.tri_count() == 0 { return Some(crate::construct::Obb::from_aabb(p.min, p.max)); }
        let (mut lmn, mut lmx) = (g.min, g.max);
        // grow the local box by every attachment's world box (the turret is inside the gizmo box)
        let inv = p.xform.inverse();
        for a in self.picks.iter().filter(|q| q.datum == datum && q.att.is_some()) {
            if !(a.min.is_finite() && a.max.is_finite()) { continue; }
            for k in 0..8u32 {
                let cnr = Vec3::new(if k & 4 != 0 { a.max.x } else { a.min.x }, if k & 2 != 0 { a.max.y } else { a.min.y }, if k & 1 != 0 { a.max.z } else { a.min.z });
                let l = inv.transform_point3(cnr);
                if l.is_finite() { lmn = lmn.min(l); lmx = lmx.max(l); }
            }
        }
        Some(crate::construct::Obb::from_local(&p.xform, lmn, lmx))
    }

    /// Every entry of the datum: the model's triangle edges plus each attachment's (attachments
    /// first, half the budget reserved for them). #h3-attach
    fn selection_wireframe(&self, datum: u32) -> Option<Vec<[f32; 3]>> {
        const MAX_LINES: usize = 60_000;
        const ATT_LINES: usize = MAX_LINES / 2;
        let mut out: Vec<[f32; 3]> = Vec::new();
        let mut saw = false;
        let mut order: Vec<&PickEntry> = self.picks.iter().filter(|p| p.datum == datum).collect();
        order.sort_by_key(|p| p.att.is_none());
        for p in order {
            saw = true;
            let cap = if p.att.is_some() { ATT_LINES } else { MAX_LINES };
            let Some(g) = self.geom_of(p) else { continue };
            'meshes: for m in &g.meshes {
                for tri in m.indices.chunks_exact(3) {
                    if out.len() >= cap * 2 { break 'meshes; }
                    let (Some(va), Some(vb), Some(vc)) = (m.verts.get(tri[0] as usize), m.verts.get(tri[1] as usize), m.verts.get(tri[2] as usize)) else { continue };
                    let wa = p.xform.transform_point3(Vec3::from(va.pos)).to_array();
                    let wb = p.xform.transform_point3(Vec3::from(vb.pos)).to_array();
                    let wc = p.xform.transform_point3(Vec3::from(vc.pos)).to_array();
                    out.extend_from_slice(&[wa, wb, wb, wc, wc, wa]);
                }
            }
        }
        if !saw { return None; }
        (!out.is_empty()).then_some(out)
    }

    fn translate_pick(&mut self, datum: u32, delta: Vec3) {
        for p in self.picks.iter_mut().filter(|p| p.datum == datum) {
            p.min += delta;
            p.max += delta;
            p.xform = Mat4::from_translation(delta) * p.xform;
        }
    }

    fn rotate_pick(&mut self, datum: u32, q: Quat, pivot: Vec3) {
        let m = Mat4::from_translation(pivot) * Mat4::from_quat(q) * Mat4::from_translation(-pivot);
        for p in self.picks.iter_mut().filter(|p| p.datum == datum) { p.xform = m * p.xform; }
    }

    fn raycast_scene(&self, origin: Vec3, dir: Vec3) -> Option<Vec3> {
        let d = dir.normalize_or_zero();
        if d == Vec3::ZERO { return None; }
        self.soup.raycast(origin, d, 1.0e5).map(|(t, _)| origin + d * t)
    }

    fn raycast_scene_n(&self, origin: Vec3, dir: Vec3) -> Option<(Vec3, Vec3)> {
        let d = dir.normalize_or_zero();
        if d == Vec3::ZERO { return None; }
        self.soup.raycast(origin, d, 1.0e5).map(|(t, n)| (origin + d * t, n))
    }

    /// #play  Level geometry for the physics sampler and TEST MODE, out of the same BSP triangle
    /// soup the load already collected for raycasting and decals.
    ///
    /// **This was missing, and the trait's empty default hid it.** `static_tris_in_aabb` is what
    /// test mode collides the player's capsule against, so a scene that does not answer it is a
    /// frictionless void: walking a Halo 3 map would have dropped the player straight through the
    /// floor with nothing to say why. Reach and Halo 4 both override it; Halo 3 had the soup all
    /// along and simply never wired it up. The default has since been removed from the trait so
    /// the next game cannot make the same omission silently.
    fn static_tris_in_aabb(&self, mn: Vec3, mx: Vec3, out: &mut Vec<[Vec3; 3]>) {
        self.soup.tris_in_aabb(mn, mx, out);
    }

    fn raycast_objects_excluding(&self, origin: Vec3, dir: Vec3, exclude: &[u32]) -> Option<Vec3> {
        let d = dir.normalize_or_zero();
        if d == Vec3::ZERO { return None; }
        self.nearest_hit(origin, d, exclude, 1e-4).map(|(t, _)| origin + d * t)
    }

    fn scene_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let (a, b) = self.world_bounds;
        (a.x <= b.x).then(|| (a.into(), b.into()))
    }

    fn resolve_object_mode(&self, obj_tag: u32) -> u32 {
        h3_tag_index(obj_tag).and_then(|t| super::objects::model_of(&self.cache, t)).map(super::edit::h3_tag).unwrap_or(H3_MARKER_TAG)
    }

    fn tag_name_of(&self, tag: u32) -> String {
        if tag == H3_MARKER_TAG { return "editor marker cube".into(); }
        h3_tag_index(tag).map(|t| self.cache.tag_name(t).to_string()).unwrap_or_default()
    }

    fn raw_tag_class(&self, tag: u32) -> Option<String> {
        h3_tag_index(tag).and_then(|t| self.cache.tag_class(t)).map(|c| String::from_utf8_lossy(&c).into_owned())
    }

    fn blocker_overlay(&self) -> (&[([f32; 3], [f32; 4])], &[([f32; 3], [f32; 3], [f32; 3])]) { (&self.overlay.tris, &self.overlay.lines) }
    fn collision_world_edges(&self, o: &ObjectInfo) -> Vec<([f32; 3], [f32; 3])> { self.hull_edges(o, 0) }
    fn physics_world_edges(&self, o: &ObjectInfo) -> Vec<([f32; 3], [f32; 3])> { self.hull_edges(o, 1) }
    fn pick_entry_counts(&self, datum: u32) -> (usize, usize) {
        let all: Vec<&PickEntry> = self.picks.iter().filter(|p| p.datum == datum).collect();
        (all.len(), all.iter().filter(|p| p.att.is_some()).count())
    }

    fn bsp_flags_report(&self) -> String {
        match &self.variant {
            Some((p, v)) => format!("Halo 3 variant {}: bounds x [{:.1}, {:.1}] y [{:.1}, {:.1}] z [{:.1}, {:.1}], {} of 640 slots, {} quotas, budget {} / {}",
                p.file_name().unwrap_or_default().to_string_lossy(), v.bounds[0], v.bounds[1], v.bounds[2], v.bounds[3], v.bounds[4], v.bounds[5], v.num_variant_objects, v.quotas.len(), v.spent_budget, v.maximum_budget),
            None => "Halo 3 map: no variant open".into(),
        }
    }

    fn spawn_camera_pose(&self) -> Option<(Vec3, f32, f32)> { self.spawn_camera().map(|p| p.tuple()) }
    fn spawn_camera(&self) -> Option<crate::spawn_camera::Pose> { self.spawn_camera_framed(None) }
}

#[cfg(test)]
mod tests {
    use super::super::cache::maps_dir;
    use super::super::palette::palette;
    use super::*;

    /// The Ctrl magnet and the line duplicate on a real Halo 3 map: for every Forge structure of
    /// Sandbox, a second copy left 0.4 wu short of the first is pulled flush against it, a copy the
    /// scene has not built yet snaps through its original's faces, and a line of three stamped at
    /// the piece's own extent touches end to end. Runs on the software adapter (no GPU work).
    #[test]
    #[ignore]
    fn forge_pieces_snap_and_tile() {
        use crate::snap;
        let Some(c) = maps_dir().map(|d| d.join("sandbox.map")).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { return };
        let c = Arc::new(c);
        let instance = wgpu::Instance::default();
        let ad = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { force_fallback_adapter: true, ..Default::default() })).expect("no software adapter");
        assert_eq!(ad.get_info().device_type, wgpu::DeviceType::Cpu);
        let (device, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("h3-snap"),
            required_features: ad.features() & wgpu::Features::TEXTURE_COMPRESSION_BC, required_limits: ad.limits(), memory_hints: wgpu::MemoryHints::MemoryUsage }, None)).unwrap();
        let mr = hms_render::SceneRenderer::new(&device, &queue, (64, 64)).mesh_renderer_arc();
        let mut es = H3ObjectScene::new(H3EditorAssets { cache: c.clone(), variant: None, canvas: None, scenario_owned: false,
            collect: super::super::scene::H3EditorCollect::new(), world_bounds: (Vec3::ZERO, Vec3::ZERO) }, &device, &queue);
        let rows: Vec<_> = palette(&c).into_iter().filter(|it| it.block == 3 && it.mode_tag.is_some()).collect();
        assert!(rows.len() > 30, "{} structures", rows.len());
        let object = |datum: u32, it: &super::super::palette::H3PaletteItem, pos: Vec3| ObjectInfo { datum, type_sig: 0, sig0: 0, sig1: 0, pos: pos.into(), health: 1.0, shield: 1.0,
            mode_tag: super::super::edit::h3_tag(it.mode_tag.unwrap()), fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], attached: [0; 8], primary_tag: super::super::edit::h3_tag(it.tag), variant_name_sid: 0 };
        let build = |es: &mut H3ObjectScene, objs: &[ObjectInfo]| for _ in 0..50 { ObjectScene::maybe_rebuild(es, objs, &HashMap::new(), &mr, &device, &queue); if !es.rebuild_pending { break; } };
        let width = |es: &H3ObjectScene, d: u32| { let (a, b) = es.aabb_of(d).unwrap(); (a[0], b[0]) };
        let (a_, b_, n_) = (0xD800_0001u32, 0xD800_0011u32, 0xD800_0021u32);
        let (cfg, mut bad) = (snap::SnapCfg::default(), Vec::new());
        for it in &rows {
            build(&mut es, &[object(a_, it, Vec3::ZERO)]);
            let (x0, x1) = width(&es, a_);
            let ext = x1 - x0;
            let objs = [object(a_, it, Vec3::ZERO), object(b_, it, Vec3::new(ext + 0.4, 0.05, 0.0))];
            build(&mut es, &objs);
            let mut cache = snap::PlaneCache::default();
            let tag = objs[0].mode_tag;
            match snap::solve_scene(&es, &[b_], &[a_], &|_| tag, Some(Vec3::X), false, &mut cache, &cfg) {
                Some(r) => { es.translate_pick(b_, r.delta); let gap = width(&es, b_).0 - x1; /* the magnet mates real mesh faces, which may sit up to 3 cm inside the bounds measured here */ if !(-0.03..=0.01).contains(&gap) { bad.push(format!("{}: gap {gap:.3} after the snap", it.name)); } }
                None => bad.push(format!("{}: nothing to snap to", it.name)),
            }
            // Shift+D: the new copy has no shape yet, its original's faces stand in
            assert!(snap::source_faces(&es, &[n_], &|_| tag, &mut cache).is_empty());
            let f = snap::faces_for_copy(snap::source_faces(&es, &[a_], &|_| tag, &mut cache), &[n_]);
            assert!(f.len() >= 6 && f.iter().all(|f| f.datum == n_), "{}: {} faces", it.name, f.len());
            // the line duplicate's flush step
            build(&mut es, &[0u32, 1, 2].map(|k| object(a_ + k, it, Vec3::X * ext * k as f32)));
            for k in 0..2 { assert!((width(&es, a_ + k).1 - width(&es, a_ + k + 1).0).abs() < 0.01, "{}: line gap", it.name); }
        }
        eprintln!("SNAP {} structures, {} not flush: {bad:#?}", rows.len(), bad.len());
        assert!(bad.is_empty());
    }

    /// #h3-phys Every palette block that is solid but shows nothing is drawn as its hull, picked by a
    /// ray through that hull and measured by it, and the marker cube is gone. Software adapter.
    #[test]
    #[ignore]
    fn invisible_blocks_show_and_pick_their_hull() {
        let instance = wgpu::Instance::default();
        let Some(ad) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { force_fallback_adapter: true, ..Default::default() })) else { return };
        let (device, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("h3-hulls"),
            required_features: ad.features() & wgpu::Features::TEXTURE_COMPRESSION_BC, required_limits: ad.limits(), memory_hints: wgpu::MemoryHints::MemoryUsage }, None)).unwrap();
        let mr = hms_render::SceneRenderer::new(&device, &queue, (64, 64)).mesh_renderer_arc();
        let (mut shown, mut maps) = (std::collections::BTreeSet::new(), 0);
        for map in ["sandbox", "guardian", "zanzibar", "shrine"] {
            let Some(c) = maps_dir().map(|d| d.join(format!("{map}.map"))).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { continue };
            maps += 1;
            let c = Arc::new(c);
            let mut es = H3ObjectScene::new(H3EditorAssets { cache: c.clone(), variant: None, canvas: None, scenario_owned: false,
                collect: super::super::scene::H3EditorCollect::new(), world_bounds: (Vec3::ZERO, Vec3::ZERO) }, &device, &queue);
            for it in palette(&c) {
                let Some(h) = hulls::hidden_hull(&c, it.tag) else { continue };
                let drawn = it.mode_tag.and_then(|m| decode_model_geom(&c, m).ok()).map_or(0.0, |g| (g.max - g.min).max_element());
                if drawn > 0.2 { continue; }
                let o = ObjectInfo { datum: 7, type_sig: 0, sig0: 0, sig1: 0, pos: [5.0, -3.0, 2.0], health: 1.0, shield: 1.0, mode_tag: it.mode_tag.map_or(H3_MARKER_TAG, super::super::edit::h3_tag),
                    fwd: [0.0, 1.0, 0.0], up: [0.0, 0.0, 1.0], attached: [0; 8], primary_tag: super::super::edit::h3_tag(it.tag), variant_name_sid: 0 };
                for _ in 0..50 { ObjectScene::maybe_rebuild(&mut es, std::slice::from_ref(&o), &HashMap::new(), &mr, &device, &queue); if !es.rebuild_pending { break; } }
                if (h.max - h.min).max_element() <= 2.0 * drawn { continue; }
                assert_eq!(es.blocker_overlay().0.len(), h.tri_count() * 3, "{map} {}", it.name);
                let (a, b) = es.aabb_of(7).unwrap();
                let (wmn, wmx) = transform_aabb(h.min, h.max, &object_matrix(&o));
                assert!((Vec3::from(a) - wmn).length() < 0.6 && (Vec3::from(b) - wmx).length() < 0.6, "{map} {}: {a:?} {b:?}", it.name);
                assert!(!es.picks.iter().any(|p| p.mode_tag == H3_MARKER_TAG && p.hull.is_none()), "{map} {}: still a marker cube", it.name);
                let t = &es.blocker_overlay().0[..3];
                let mid = (Vec3::from(t[0].0) + Vec3::from(t[1].0) + Vec3::from(t[2].0)) / 3.0;
                assert_eq!(es.pick(mid + Vec3::new(0.3, 0.2, 40.0), Vec3::new(-0.3, -0.2, -40.0).normalize()), Some(7), "{map} {}", it.name);
                assert!(!es.physics_world_edges(&o).is_empty() || !es.collision_world_edges(&o).is_empty());
                shown.insert(it.name.clone());
            }
        }
        eprintln!("HULLS {} blocks on {maps} maps: {shown:?}", shown.len());
        assert!(maps == 0 || shown.iter().filter(|n| n.contains("box_") || n.contains("wall_")).count() > 3);
    }

    /// Every object outside the Forge palette, drawn ALONE through the editor's own object path
    /// (`build_preview_meshes` -> `maybe_rebuild`), changes the picture. HMS_H3_SHEET=<dir> also
    /// writes one contact sheet per map (rows in palette order, names on stderr).
    /// Needs a GPU adapter; ignored so a plain `cargo test` never touches the desktop's GPU.
    #[test]
    #[ignore]
    fn extra_objects_are_visible_in_the_editor() {
        let maps = std::env::var("HMS_H3_SHEET_MAPS").unwrap_or_else(|_| "guardian".into());
        let sheet = std::env::var("HMS_H3_SHEET").ok();
        let instance = wgpu::Instance::default();
        let Some(ad) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else { return };
        let (device, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("h3-extra-sheet"),
            required_features: ad.features() & wgpu::Features::TEXTURE_COMPRESSION_BC, required_limits: ad.limits(), memory_hints: wgpu::MemoryHints::MemoryUsage }, None)).unwrap();
        const W: u32 = 256;
        const H: u32 = 192;
        const COLS: usize = 7;
        let mut failed: Vec<String> = Vec::new();
        for map in maps.split(',') {
            let Some(c) = maps_dir().map(|d| d.join(format!("{map}.map"))).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { continue };
            let c = Arc::new(c);
            let rows: Vec<_> = palette(&c).into_iter().filter(|it| it.block >= 7).collect();
            let mut es = H3ObjectScene::new(H3EditorAssets { cache: c.clone(), variant: None, canvas: None, scenario_owned: false,
                collect: super::super::scene::H3EditorCollect::new(), world_bounds: (Vec3::ZERO, Vec3::ZERO) }, &device, &queue);
            let mut r = hms_render::SceneRenderer::new(&device, &queue, (W, H));
            r.show_grid = false;
            r.set_sun_dir(super::super::scene::placeholder_sun_dir());
            r.set_scene_tints([1.0; 3], [1.0; 3]);
            let mut fog = super::super::scene::default_fog();
            for v in fog.iter_mut() { *v = 0.0; }
            r.set_fog(&queue, &fog);
            r.set_fixed_exposure(&queue, super::super::scene::fixed_exposure());
            let mr = r.mesh_renderer_arc();
            let mut cam = hms_render::Camera::default();
            r.render(&device, &queue, &cam, 0.0);
            let empty = r.capture_rgba(&device, &queue).0;
            let nrows = rows.len().div_ceil(COLS);
            let (sw, sh) = (W as usize * COLS, H as usize * nrows);
            let mut out = vec![0u8; sw * sh * 4];
            let mut unseen = Vec::new();
            for (k, it) in rows.iter().enumerate() {
                let built = es.build_preview_meshes(super::super::edit::h3_tag(it.tag), 0, Vec3::ZERO, &mr, &device, &queue);
                let mut sky_sized = 0.0f32;
                let lanes = match built {
                    Ok((o, cu, h, hs, b, mn, mx)) => {
                        let ctr = (mn + mx) * 0.5;
                        let rad = ((mx - mn).length() * 0.5).max(0.05);
                        sky_sized = rad;
                        let dir = Vec3::new(0.55, 0.65, -0.52).normalize();
                        cam.pos = ctr - dir * (rad / (cam.fov_y * 0.5).tan() * 1.05);
                        cam.yaw = dir.y.atan2(dir.x);
                        cam.pitch = dir.z.asin();
                        cam.far = (rad * 20.0).max(100.0);
                        let n = [o.len(), cu.len(), h.len(), hs.len(), b.len()];
                        r.set_dynamic_meshes(o); r.set_dynamic_cutout_meshes(cu); r.set_dynamic_holo_meshes(h); r.set_dynamic_holo_solid_meshes(hs); r.set_dynamic_blend_meshes(b);
                        n
                    }
                    Err(e) => { eprintln!("CELL {map} {k} {} NOT BUILT (pending {e})", it.name); unseen.push(it.name.clone()); continue }
                };
                for _ in 0..2 { r.render(&device, &queue, &cam, 0.0); }
                let px = r.capture_rgba(&device, &queue).0;
                let diff = px.chunks_exact(4).zip(empty.chunks_exact(4)).filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 10)).count();
                eprintln!("CELL {map} {k} (row {} col {}) {} lanes [opaque, cutout, holo, holo_solid, blend] {lanes:?} pixels {diff}", k / COLS, k % COLS, it.name);
                // the sky domes / grids are kilometres of thin lines: framed whole they cover nothing
                if diff < 60 && sky_sized <= 50.0 { unseen.push(it.name.clone()); }
                for y in 0..H as usize {
                    let d = ((k / COLS * H as usize + y) * sw + k % COLS * W as usize) * 4;
                    out[d..d + W as usize * 4].copy_from_slice(&px[y * W as usize * 4..(y + 1) * W as usize * 4]);
                }
            }
            if let Some(dir) = &sheet { crate::headless::write_png(&format!("{dir}/sheet_{map}.png"), &out, sw as u32, sh as u32).unwrap(); }
            eprintln!("SHEET {map}: {} objects, {} not visible: {unseen:?}", rows.len(), unseen.len());
            failed.extend(unseen.into_iter().map(|n| format!("{map}: {n}")));
        }
        assert!(failed.is_empty(), "{failed:?} draw nothing in the editor");
    }
}
