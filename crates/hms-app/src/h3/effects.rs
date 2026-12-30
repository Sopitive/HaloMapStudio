//! Halo 3 effects drawn in the editor. #h3-effects
//!
//! An object's attachments name effects (`effe`); an effect's events carry particle systems, each with
//! emitters and a particle definition (`prt3`). Halo 3's particle system is Reach's with other offsets:
//! same state inputs, function blobs, emission shapes, render method options and shader categories. So
//! this file only READS the Halo 3 tags into the Reach structures and lets that simulator run them
//! (`SceneController::simulate_emitter` / `billboard_particle`). Offsets are the MCC cache's.
//! Light volumes (`ltvl`: grav lifts, man cannons, light shafts) are drawn by their own law, below, through
//! the same particle pass. Lens flares are in `flares.rs`. Not drawn: mesh particles, distortion, beams, contrails and decals.
use super::cache::H3Cache;
use super::edit::h3_tag_index;
use crate::h4::cache::ByteRead;
use crate::scene::{upload_particle_batch, EffectDef, EffectEventDef, EmitState, EventClock, MapFn, ParticleBatch, ParticleDef, ParticleEmitterDef, ParticleSystemDef, PropFn, SceneController};
use glam::{Mat4, Quat, Vec3};
use eframe::wgpu;
use hms_render::{GpuMesh, MeshRenderer, MeshVertex};
use std::collections::HashMap;
use std::sync::Arc;

pub(super) type Tex = Option<Arc<(wgpu::TextureView, wgpu::Texture)>>;

pub const OFF_PRT3_RENDER_METHOD: usize = 0x3C;
const EVENT: usize = 0x44;
const SYSTEM: usize = 0x5C;
const EMITTER: usize = 0x2F0;
const LOCATION: usize = 0xC;
const PART: usize = 0x60;

/// The bytes a `tag_data` field at `o` points to.
pub(super) fn blob(c: &H3Cache, o: usize) -> Option<&[u8]> {
    let d = c.data();
    let size = d.u32_at(o) as usize;
    if !(0xC..=0x400).contains(&size) { return None; }
    let at = c.meta_off(d.u32_at(o + 0xC))?;
    d.get(at..at + size)
}

pub(super) fn fin(v: f32) -> f32 { if v.is_finite() { v } else { 0.0 } }
fn v3(c: &H3Cache, o: usize) -> Vec3 { let d = c.data(); Vec3::new(fin(d.f32_at(o)), fin(d.f32_at(o + 4)), fin(d.f32_at(o + 8))) }

/// An editable property: input / range / modifier / modifier input bytes, the function, its constant.
fn prop(c: &H3Cache, o: usize) -> PropFn {
    let d = c.data();
    let rc = fin(d.f32_at(o + 0x18));
    let b = blob(c, o + 4);
    PropFn { input: d[o], range: d[o + 1], modifier: d[o + 2], mod_input: d[o + 3], f: b.and_then(MapFn::decode).unwrap_or(MapFn::Const(rc)), ramp: b.and_then(MapFn::decode_color_ramp), rc }
}

type Movements = Vec<(i16, Vec<(i32, MapFn, bool)>)>;
fn movements(c: &H3Cache, o: usize) -> Movements {
    let d = c.data();
    let Some((n, m)) = c.block(o) else { return Vec::new() };
    (0..n.min(8)).map(|i| m + i * 0x18).map(|e| {
        let params = c.block(e + 4).map_or(Vec::new(), |(n, q)| (0..n.min(16)).map(|i| q + i * 0x24).map(|q| {
            let b = blob(c, q + 8);
            (d.i32_at(q), b.and_then(MapFn::decode).unwrap_or(MapFn::Const(fin(d.f32_at(q + 0x1C)))), b.is_some())
        }).collect());
        (d.i16_at(e), params)
    }).collect()
}

/// Gravity and air friction: the movement template's, overridden by the emitter's own.
fn physics(c: &H3Cache, template: Option<usize>, own: &Movements) -> (f32, f32) {
    let t = template.and_then(|t| c.tag_meta(t)).map_or(Vec::new(), |m| movements(c, m + 0x14));
    let (mut g, mut k) = (0.0, 0.0);
    for (id, f, defined) in t.iter().chain(own).filter(|m| m.0 == 0).flat_map(|m| &m.1) {
        if !defined { continue; }
        match id { 0 => g = fin(f.eval(0.0)), 1 => k = fin(f.eval(0.0)).max(0.0), _ => {} }
    }
    (g, k)
}

/// The unit vector of a stored (yaw, pitch) pair, radians.
fn euler_dir(c: &H3Cache, o: usize) -> Vec3 {
    let (y, p) = (fin(c.data().f32_at(o)), fin(c.data().f32_at(o + 4)));
    Vec3::new(y.cos() * p.cos(), y.sin() * p.cos(), p.sin())
}

fn emitter(c: &H3Cache, b: usize) -> ParticleEmitterDef {
    let d = c.data();
    let p = |o: usize| prop(c, b + o);
    let own = movements(c, b + 0x17C);
    let template = c.tag_ref_of(b + 0x168, b"pmov");
    let (gravity, air_friction) = physics(c, template, &own);
    ParticleEmitterDef {
        name_sid: d.u32_at(b), flags: d[b + 5] as u16, shape: d[b + 4] as i16,
        // Halo 3 fades by the plain distance to the effect's location (halo3.dll
        // c_particle_location::calc_lod_amount); the simulator would take this radius off it, as Reach does
        bounding_radius: 0.0,
        axis_scale: Vec3::ZERO,
        uv_scroll: [fin(d.f32_at(b + 0x10)), fin(d.f32_at(b + 0x14))],
        offset: p(0x18), offset_a: v3(c, b + 0x38), offset_b: v3(c, b + 0x44),
        direction: p(0x50), dir_a: euler_dir(c, b + 0x74), dir_b: euler_dir(c, b + 0x80),
        radius: p(0x88), angle: p(0xA8), axis_angle: p(0xC8), starting_count: p(0xE8), max_count: p(0x108), rate: p(0x128), lifespan: p(0x148),
        movement_tag: template.unwrap_or(0) as u32, movement_flags: d.u16_at(b + 0x178), movements: own,
        self_accel: p(0x188), accel_a: v3(c, b + 0x1A8), accel_b: v3(c, b + 0x1B4),
        velocity: p(0x1C0), rotation: p(0x1E0), rotation_rate: p(0x200), size: p(0x220), scale: p(0x240), tint: p(0x260), alpha: p(0x280), black_point: p(0x2A0),
        gravity, air_friction,
    }
}

/// The effect's event schedule.
pub(super) fn effect_def(c: &H3Cache, effe: usize) -> Option<Arc<EffectDef>> {
    let (m, d) = (c.tag_meta(effe)?, c.data());
    let (n, eo) = c.block(m + 0x2C)?;
    let t = |o: usize| fin(d.f32_at(o)).max(0.0);
    let events = (0..n.min(32)).map(|i| (i, eo + i * EVENT)).map(|(index, e)| EffectEventDef {
        index, name_sid: d.u32_at(e), flags: d.u16_at(e + 4), skip: fin(d.f32_at(e + 0xC)), delay: [t(e + 0x10), t(e + 0x14)], duration: [t(e + 0x18), t(e + 0x1C)],
    }).collect();
    Some(Arc::new(EffectDef { flags: d.u32_at(m), fixed_seed: d.i32_at(m + 4), loop_start: d.i16_at(m + 0x18), events }))
}

/// The marker names of an effect's locations.
fn locations(c: &H3Cache, effe_meta: usize) -> Vec<u32> {
    c.block(effe_meta + 0x20).map_or(Vec::new(), |(n, o)| (0..n.min(64)).map(|i| c.data().u32_at(o + i * LOCATION)).collect())
}


/// Every particle system of an effect, with the event timing they share.
pub fn systems_of(c: &H3Cache, effe: usize) -> Vec<ParticleSystemDef> {
    let mut out = Vec::new();
    let (Some(m), Some(effect), d) = (c.tag_meta(effe), effect_def(c, effe), c.data()) else { return out };
    let locs = locations(c, m);
    let Some((_, eo)) = c.block(m + 0x2C) else { return out };
    let (n, loop_start) = (effect.events.len(), effect.loop_start);
    let t = |o: usize| fin(d.f32_at(o)).max(0.0);
    for e in 0..n {
        let eb = eo + e * EVENT;
        let Some((ns, so)) = c.block(eb + 0x38) else { continue };
        for s in (0..ns.min(32)).map(|i| so + i * SYSTEM) {
            let Some(prt3) = c.tag_ref_of(s + 4, b"prt3") else { continue };
            let location = d.i32_at(s + 0x14);
            let f = |o: usize| d.f32_at(s + o);
            // Halo 3 is gone AT the out distance (sub_180225298); the simulator fades beyond the one it is given
            let (out_at, out_over) = (fin(f(0x40)), fin(f(0x44)));
            out.push(ParticleSystemDef {
                prt3: prt3 as u32, location, loc_sid: usize::try_from(location).ok().and_then(|i| locs.get(i)).copied().unwrap_or(0),
                coord_sys: d.i16_at(s + 0x18), camera_mode: d.i16_at(s + 0x1E), flags: d.u16_at(s + 0x22) as u32,
                // stored as a distance; the shader takes the slope, and flag 11 alone picks the cutoff
                // (c_particle_emitter_gpu::set_shader_render_state)
                near_range: 1.0 / fin(f(0x28)).max(1e-4), near_cutoff: fin(f(if d.u16_at(s + 0x22) & 1 << 11 != 0 { 0x30 } else { 0x2C })), near_override: 0.0,
                lod_in: f(0x34), lod_feather_in: f(0x38), inv_feather_in: f(0x3C), lod_out: (out_at - out_over).max(1e-4), lod_feather_out: out_over, inv_feather_out: f(0x48),
                emitters: c.block(s + 0x4C).map_or(Vec::new(), |(n, o)| (0..n.min(16)).map(|i| emitter(c, o + i * EMITTER)).collect()),
                event_duration: t(eb + 0x1C).max(t(eb + 0x18)), looping: loop_start >= 0, event_index: e, effect: effect.clone(),
            });
        }
    }
    out
}

/// A particle definition. Its textures and constants come by NAME from the shader template.
pub fn particle_def(c: &H3Cache, prt3: usize) -> Option<ParticleDef> {
    let d = c.data();
    let m = c.tag_meta(prt3)?;
    let mat = super::materials::load_material_at(c, prt3, OFF_PRT3_RENDER_METHOD);
    let opt = |i: usize| mat.template_opts.get(i).copied().unwrap_or(0) as i32;
    let tex = |n: &str| mat.params.iter().position(|(p, _)| p == n);
    let tag = |n: &str| tex(n).map_or(0, |i| mat.params[i].1 as u32);
    let xform = |n: &str| tex(n).and_then(|i| mat.xforms.get(i)).copied().unwrap_or([1.0, 1.0, 0.0, 0.0]);
    let real = |n: &str| mat.floats.iter().find(|(p, _)| p == n).map(|(_, v)| v.map(fin));
    let pp = c.block(m + OFF_PRT3_RENDER_METHOD + super::materials::OFF_RM_POSTPROCESS).map(|(_, o)| o);
    let blend = pp.map_or(-1, |o| d.i32_at(o + 0x68));
    // Scrolling textures: the translation overlays, routed to a constant register. Same sign rule as the
    // Reach lane (decode_prt3).
    let (mut s1, mut s2) = ([0f32; 2], [0f32; 2]);
    if let Some(po) = pp {
        let routes: Vec<[u8; 4]> = c.block(po + 0x50).map_or(Vec::new(), |(n, o)| (0..n.min(32)).map(|i| [d[o + i * 4], d[o + i * 4 + 1], d[o + i * 4 + 2], d[o + i * 4 + 3]]).collect());
        let slot_of = |n: &str| mat.floats.iter().position(|(p, _)| p == &format!("{n}_xform"));
        if let Some((n, o)) = c.block(po + super::materials::PP_FUNCTIONS) {
            for i in 0..n.min(16) {
                let e = o + i * super::materials::PP_FUNC_ELEM;
                let (kind, period) = (d.i32_at(e), d.f32_at(e + 0xC));
                if !(kind == 5 || kind == 6) || !(period > 1e-3) || !period.is_finite() { continue; }
                let amp = blob(c, e + 0x10).and_then(MapFn::decode).map_or(1.0, |f| f.eval(1.0) - f.eval(0.0));
                let rate = -(if amp.is_finite() && amp.abs() > 1e-6 { amp } else { 1.0 }) / period;
                let slot = routes.iter().find(|r| r[2] as usize == i).and_then(|r| (r[0] as usize).checked_sub(1));
                let s = if slot.is_some() && slot == slot_of("base_map2") { &mut s2 } else { &mut s1 };
                s[(kind - 5) as usize] += rate;
            }
        }
    }
    let quad = |o: usize| [d.f32_at(o), d.f32_at(o + 4), d.f32_at(o + 8), d.f32_at(o + 12)];
    let corner = c.block(m + 0x17C).map_or([-1.0, -1.0, 2.0, 2.0], |(_, o)| quad(o));
    let mut frames: Vec<[f32; 4]> = c.block(m + 0x188).map_or(Vec::new(), |(n, o)| (1..n.min(257)).map(|i| quad(o + i * 16)).collect());
    if frames.is_empty() { frames.push([0.0, 0.0, 1.0, 1.0]); }
    let (albedo, fade) = (opt(0), opt(5));
    let (base_map, base_map2, palette_map, alpha_map) = (tag("base_map"), tag("base_map2"), tag("palette"), tag("alpha_map"));
    let why = if c.tag_ref_of(m + 0x160, b"pmdf").is_some() { "mesh particle" }
        else if opt(2) != 0 { "distortion" }
        else if base_map == 0 { "no base map" }
        else if !(0..=9).contains(&albedo) || albedo == 7 { "albedo option" }
        else if matches!(albedo, 2 | 3 | 5) && palette_map == 0 { "no palette" }
        else { "" };
    let p = |o: usize| prop(c, m + o);
    Some(ParticleDef {
        name: c.tag_name(prt3).to_string(), main_flags: d.u32_at(m), appearance: d.u32_at(m + 0x10) as u16, billboard: d.i16_at(m + 0x14),
        center: [d.f32_at(m + 0x1C), d.f32_at(m + 0x20)], angle_fade_range: d.f32_at(m + 0x28), angle_fade_cutoff: d.f32_at(m + 0x2C),
        template: mat.template_opts.iter().map(|&o| o as i16).collect(), textures: Vec::new(), floats: Vec::new(), overlays: Vec::new(), blend,
        aspect: p(0x7C), color: p(0x9C), intensity: p(0xBC), alpha: p(0xDC), anim_flags: d.u32_at(m + 0xFC), frame: p(0x100), anim_rate: p(0x120), palette: p(0x140),
        corner, frames, albedo, depth_fade_mode: fade, black_point_on: opt(6) != 0, fog_on: opt(7) != 0, frame_blend: opt(8) != 0,
        base_map, base_map2, palette_map, alpha_map, base_xform: xform("base_map"), base2_xform: xform("base_map2"),
        depth_fade_range: if fade != 0 { real("depth_fade_range").map_or(0.0, |v| v[0]) } else { 0.0 },
        palette_shift: if fade == 3 { real("palette_shift_amount").map_or(0.0, |v| v[0]) } else { 0.0 },
        alpha_mod: real("alpha_modulation_factor").map_or(0.0, |v| v[0]),
        scroll_base: s1, scroll_base2: s2,
        self_illum: if opt(9) == 1 { real("self_illum_color").map_or([0.0; 4], |v| [v[0], v[1], v[2], 1.0]) } else { [0.0; 4] },
        supported: why.is_empty(), skip_reason: why.to_string(),
    })
}

/// One element of a `ltvl` tag: a row of camera-facing glow cards along the marker's forward axis.
/// Law: halo3.dll's light volume update and the `light_volume_templates` shaders. #h3-ltvl
struct LightVolume {
    def: Arc<ParticleDef>,
    length: PropFn, offset: PropFn, density: PropFn, profile_length: PropFn, thickness: PropFn, color: PropFn, alpha: PropFn, intensity: PropFn,
    /// The colour property's function blob: its two to four colours.
    colors: Vec<u8>,
    /// Alpha looking down the axis / alpha from the side.
    end_on: f32,
}

/// Property states: what a function's input byte picks.
const VOLUME_ALONG: usize = 0;

fn light_volumes(c: &H3Cache, ltvl: usize) -> Vec<LightVolume> {
    let d = c.data();
    let Some((n, o)) = c.tag_meta(ltvl).and_then(|m| c.block(m)) else { return Vec::new() };
    (0..n.min(8)).map(|i| o + i * 0x17C).filter_map(|e| {
        let mat = super::materials::load_material_at(c, ltvl, e + 4 - c.tag_meta(ltvl)?);
        let base_map = mat.params.iter().find(|(p, _)| p == "base_map")?.1 as u32;
        let (_, pp) = c.block(e + 4 + super::materials::OFF_RM_POSTPROCESS)?;
        let p = |k: usize| prop(c, e + 0x4C + k * 0x20);
        let one = || PropFn { input: 0, range: 0, modifier: 0, mod_input: 0, f: MapFn::Const(1.0), ramp: None, rc: 1.0 };
        let id = [1.0, 1.0, 0.0, 0.0];
        let def = ParticleDef {
            name: c.tag_name(ltvl).to_string(), main_flags: 0, appearance: 0, billboard: 0, center: [0.0; 2], angle_fade_range: 0.0, angle_fade_cutoff: 0.0,
            template: Vec::new(), textures: Vec::new(), floats: Vec::new(), overlays: Vec::new(), blend: d.i32_at(pp + 0x68),
            aspect: one(), color: one(), intensity: one(), alpha: one(), anim_flags: 0, frame: one(), anim_rate: one(), palette: one(),
            corner: [-0.5, -0.5, 1.0, 1.0], frames: vec![[0.0, 0.0, 1.0, 1.0]], albedo: 0, depth_fade_mode: 0, black_point_on: false,
            fog_on: mat.template_opts.get(2).map_or(false, |&o| o != 0), frame_blend: false,
            base_map, base_map2: 0, palette_map: 0, alpha_map: 0, base_xform: id, base2_xform: id, depth_fade_range: 0.0, palette_shift: 0.0, alpha_mod: 0.0,
            scroll_base: [0.0; 2], scroll_base2: [0.0; 2], self_illum: [0.0; 4], supported: true, skip_reason: String::new(),
        };
        let ratio = fin(d.f32_at(e + 0x48));
        Some(LightVolume { def: Arc::new(def), length: p(0), offset: p(1), density: p(2), profile_length: p(3), thickness: p(4), color: p(5), alpha: p(6), intensity: p(7),
            colors: blob(c, e + 0x4C + 5 * 0x20 + 4).map(<[u8]>::to_vec).unwrap_or_default(), end_on: ratio })
    }).collect()
}

impl LightVolume {
    /// This frame's cards. `st` = the property states of the whole volume.
    fn cards(&self, origin: Vec3, axis: Vec3, st: &[f32; 28], eye: Vec3, verts: &mut Vec<MeshVertex>, indices: &mut Vec<u32>) {
        let (length, density) = (self.length.eval(st), self.density.eval(st));
        let steps = length * density;
        if !(density > 0.0) || !(steps >= 1.0) { return; }
        let offset = self.offset.eval(st);
        for i in 0..(steps as usize).min(256) {
            let mut s = *st;
            s[VOLUME_ALONG] = if steps > 1.0 { (i as f32 / (steps - 1.0)).min(1.0) } else { 0.0 };
            let at = origin + axis * (i as f32 / density + offset);
            let view = (at - eye).normalize_or_zero();
            let cross = axis.cross(view);
            // 0 looking down the axis, 1 from the side
            let side = cross.length();
            let across = cross.try_normalize().unwrap_or_else(|| view.any_orthonormal_vector());
            let along = view.cross(across);
            let (thick, long) = (self.thickness.eval(&s), self.profile_length.eval(&s));
            let run = thick + (long - thick) * side;
            // cards that overlap share the light: how many cover one point of the axis on screen
            let shared = (run / (side / density).max(1e-6)).min(steps).max(1e-6);
            let alpha = self.alpha.eval(&s) * self.intensity.eval(&s) * (self.end_on + (1.0 - self.end_on) * side) / shared;
            if !(alpha > 1e-5) || !(thick > 0.0) || !(run > 0.0) { continue; }
            let gain = self.intensity.eval(&s);
            let rgb = MapFn::decode_color_at(&self.colors, self.color.eval(&s)).unwrap_or([1.0; 3]).map(|v| v.clamp(0.0, 1.0) * gain);
            let base = verts.len() as u32;
            for uv in [[0.0f32, 0.0f32], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
                verts.push(MeshVertex {
                    pos: (at + along * ((uv[0] - 0.5) * run) + across * ((uv[1] - 0.5) * thick)).into(), normal: (-view).into(), uv, color: [rgb[0], rgb[1], rgb[2], alpha],
                    sway: [0.0; 3], uv2: uv, tangent: [uv[0], uv[1], 0.0, 0.0], bone: [0, 0],
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

/// A light volume an effect's event shows, and where it sits on the object.
struct Volume { event: usize, volumes: Vec<LightVolume>, place: (Vec3, Quat) }

/// An effect's parts of one tag class: (event, tag, location's marker).
pub(super) fn parts(c: &H3Cache, effe: usize, class: &[u8; 4]) -> Vec<(usize, usize, u32)> {
    let d = c.data();
    let Some(m) = c.tag_meta(effe) else { return Vec::new() };
    let locs = locations(c, m);
    let Some((n, eo)) = c.block(m + 0x2C) else { return Vec::new() };
    (0..n.min(32)).flat_map(|e| c.block(eo + e * EVENT + 0x20).map_or(Vec::new(), |(n, o)| (0..n.min(32)).map(|i| (e, o + i * PART)).collect())).filter_map(|(e, p)| {
        let tag = c.tag_ref_of(p + 0x10, class)?;
        Some((e, tag, usize::try_from(d.i16_at(p + 4)).ok().and_then(|i| locs.get(i)).copied().unwrap_or(0)))
    }).collect()
}

/// The effects an object plays by itself: (effect tag, marker string id). Halo 3 gives an effect that an
/// object function drives (a gun's muzzle flash, an engine at speed) a "primary scale" name; those only
/// show in use. Effect scenery exists to play its effect, so there every one counts.
pub fn effects_of(c: &H3Cache, obje: usize) -> Vec<(usize, u32)> {
    let d = c.data();
    let scenery = c.tag_class(obje) == Some(*b"efsc");
    let Some((n, o)) = c.tag_meta(obje).and_then(|m| c.block(m + super::attach::OFF_ATTACHMENTS)) else { return Vec::new() };
    (0..n.min(64)).map(|i| o + i * super::attach::ATTACHMENT_ELEM).filter_map(|a| {
        let e = c.tag_ref_of(a, b"effe")?;
        let loops = c.tag_meta(e).map_or(false, |m| d.i16_at(m + 0x18) >= 0);
        (scenery || (d.u32_at(a + 0x18) == 0 && loops)).then(|| (e, d.u32_at(a + 0x10)))
    }).collect()
}

/// One effect of one object definition: its systems and light volumes, and where each sits on the object.
pub(super) struct Fitted { pub effect: Arc<EffectDef>, systems: Arc<Vec<ParticleSystemDef>>, places: Vec<(Vec3, Quat)>, volumes: Vec<Volume>, pub flares: Vec<(usize, Arc<super::flares::Lens>, Vec<(Vec3, Quat)>)> }

fn fit(c: &H3Cache, obje: usize) -> Vec<Fitted> {
    let model = super::objects::model_of(c, obje);
    let frame = |sid: u32| model.and_then(|m| super::attach::marker_frame(c, m, sid)).map(|f| { let (_, r, t) = f.to_scale_rotation_translation(); (t, r) });
    effects_of(c, obje).into_iter().filter_map(|(e, marker)| {
        let place = |sid: u32| frame(sid).or_else(|| frame(marker)).unwrap_or((Vec3::ZERO, Quat::IDENTITY));
        let systems = systems_of(c, e);
        let places = systems.iter().map(|s| place(s.loc_sid)).collect();
        let volumes = parts(c, e, b"ltvl").into_iter().map(|(event, tag, sid)| Volume { event, volumes: light_volumes(c, tag), place: place(sid) }).collect();
        // a flare shows at every marker of its location's name
        let flares = super::flares::effect_flares(c, e, &|sid| { let all = super::flares::marker_places(c, obje, sid); if all.is_empty() { vec![place(sid)] } else { all } });
        Some(Fitted { effect: effect_def(c, e)?, systems: Arc::new(systems), places, volumes, flares })
    }).filter(|f| !f.systems.is_empty() || !f.volumes.is_empty() || !f.flares.is_empty()).collect()
}

/// Is this bitmap's curve gamma-encoded (needs pow 2.2)?
pub(super) fn encoded(c: &H3Cache, t: u32) -> bool { t != 0 && !super::bitmaps::bitmap_info(c, t as usize).map_or(false, |b| matches!(b.curve, 3 | 4)) }

/// Where an object plays its effects.
#[derive(Clone, Copy, Debug)]
pub struct Site { pub datum: u32, pub obje: usize, pub world: Mat4 }

impl Site {
    pub fn of(o: &crate::ObjectInfo) -> Option<Site> {
        let p = super::link::Pose::of(o);
        Some(Site { datum: o.datum, obje: h3_tag_index(o.primary_tag)?, world: Mat4::from_cols(p.fwd.extend(0.0), p.up.cross(p.fwd).extend(0.0), p.up.extend(0.0), p.pos.extend(1.0)) })
    }
}

/// The camera a frame's particles face.
#[derive(Clone, Copy)]
pub struct View { pub pos: Vec3, pub fwd: Vec3, pub right: Vec3, pub up: Vec3 }

impl View {
    pub fn of(c: &hms_render::Camera) -> View {
        let (fwd, right) = (c.forward(), c.right());
        View { pos: c.pos, fwd, right, up: right.cross(fwd).normalize() }
    }
}

/// Batch keys of light volumes; a particle batch is keyed by its definition's tag index.
const VOLUME_BATCH: u32 = 1 << 31;

/// The running effects of one viewport.
#[derive(Default)]
pub struct H3Effects {
    fitted: HashMap<usize, Arc<Vec<Fitted>>>,
    defs: HashMap<u32, Option<Arc<ParticleDef>>>,
    tex: HashMap<u32, Tex>,
    white: Tex,
    pub(super) clocks: HashMap<u64, EventClock>,
    emit: HashMap<u64, EmitState>,
    pub(super) flares: super::flares::Flares,
    /// Live particles drawn last frame.
    pub live: usize,
}

impl H3Effects {
    pub(super) fn fitted(&mut self, c: &H3Cache, obje: usize) -> Arc<Vec<Fitted>> { self.fitted.entry(obje).or_insert_with(|| Arc::new(fit(c, obje))).clone() }
    fn def(&mut self, c: &H3Cache, prt3: u32) -> Option<Arc<ParticleDef>> { self.defs.entry(prt3).or_insert_with(|| particle_def(c, prt3 as usize).filter(|d| d.supported).map(Arc::new)).clone() }

    /// Advance every site's effects to scene time `t` and billboard their particles, per definition.
    pub fn simulate(&mut self, c: &H3Cache, sites: &[Site], view: View, t: f32) -> std::collections::BTreeMap<u32, ParticleBatch> {
        let mut out = std::collections::BTreeMap::new();
        let mut stats = (0, 0);
        for s in sites {
            for (k, fx) in self.fitted(c, s.obje).iter().enumerate() {
                let seed = Self::seed(s, k);
                let effect = fx.effect.clone();
                let mut clock = self.clocks.remove(&seed).unwrap_or_else(|| Self::new_clock(&effect, seed));
                clock.advance(&effect, t);
                let axis = |v: Vec3| s.world.transform_vector3(v);
                for (si, sys) in fx.systems.iter().enumerate() {
                    if sys.flags & (1 << 7) != 0 || sys.camera_mode == 1 { continue; }
                    let Some(def) = self.def(c, sys.prt3) else { continue };
                    for (ei, e) in sys.emitters.iter().enumerate() {
                        let eseed = seed ^ (si as u64) << 48 ^ (ei as u64) << 40 ^ (sys.prt3 as u64) << 1;
                        let mut es = self.emit.remove(&eseed).unwrap_or_default();
                        let mut live = Vec::new();
                        SceneController::simulate_emitter(e, sys, &def, eseed, &s.world, fx.places[si], t, view.pos, view.fwd, &mut stats, &mut live, &mut es, Some(&clock), None, [1.0; 2]);
                        self.emit.insert(eseed, es);
                        if live.is_empty() { continue; }
                        let b: &mut ParticleBatch = out.entry(sys.prt3).or_insert_with(|| ParticleBatch { def: def.clone(), verts: Vec::new(), indices: Vec::new(), count: 0 });
                        for p in &live { SceneController::billboard_particle(p, &def, def.billboard, axis(Vec3::Z), axis(Vec3::X), axis(Vec3::Y), view.pos, view.right, view.up, e.uv_scroll, t, &mut b.verts, &mut b.indices); }
                        b.count += live.len();
                    }
                }
                for v in &fx.volumes {
                    let Some(w) = clock.windows.iter().rev().find(|w| w.event == v.event && w.start <= t && t < w.end) else { continue };
                    let mut st = [0f32; 28];
                    // game time, age, random, correlation 1 / 2, LOD, effect A / B scale
                    st[1] = t;
                    st[2] = if w.len.is_finite() && w.len > 0.0 { ((t - w.start) / w.len).clamp(0.0, 1.0) } else { 0.0 };
                    let roll = |k: u64| crate::scene::SplitMix64::new(seed ^ (w.iteration as u64) << 32 ^ k).unit();
                    (st[3], st[4], st[5]) = (roll(3), roll(4), roll(5));
                    (st[6], st[7], st[8]) = (1.0, 1.0, 1.0);
                    let origin = s.world.transform_point3(v.place.0);
                    let dir = axis(v.place.1 * Vec3::X).normalize_or_zero();
                    for l in &v.volumes {
                        let b = out.entry(VOLUME_BATCH | l.def.base_map << 1 | l.def.fog_on as u32).or_insert_with(|| ParticleBatch { def: l.def.clone(), verts: Vec::new(), indices: Vec::new(), count: 0 });
                        let before = b.verts.len();
                        l.cards(origin, dir, &st, view.pos, &mut b.verts, &mut b.indices);
                        b.count += (b.verts.len() - before) / 4;
                    }
                }
                self.clocks.insert(seed, clock);
            }
        }
        self.live = stats.0;
        out
    }

    /// An effect instance's clock seed.
    pub(super) fn seed(s: &Site, k: usize) -> u64 { (s.datum as u64) << 8 ^ (k as u64) << 56 ^ 0x4833 }
    pub(super) fn new_clock(effect: &EffectDef, seed: u64) -> EventClock { EventClock::new(if effect.fixed_seed != 0 { effect.fixed_seed as u32 as u64 } else { seed }) }

    pub(super) fn texture(&mut self, c: &H3Cache, tag: u32, device: &wgpu::Device, queue: &wgpu::Queue) -> Tex {
        if tag == 0 { return None; }
        self.tex.entry(tag).or_insert_with(|| super::albedo::decode_rgba(c, tag as usize).map(|mut i| {
            for p in i.px.chunks_exact_mut(4) { p.swap(0, 2); }
            Arc::new(hms_render::upload_texture_bgra(device, queue, &i.px, i.w, i.h))
        })).clone()
    }

    /// This frame's particles as meshes for the renderer's particle pass.
    #[allow(clippy::too_many_arguments)]
    pub fn build(&mut self, c: &H3Cache, sites: &[Site], view: View, t: f32, mesh: &MeshRenderer, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<GpuMesh> {
        let batches = self.simulate(c, sites, view, t);
        let white = self.white.get_or_insert_with(|| Arc::new(hms_render::upload_texture_bgra(device, queue, &[255; 4], 1, 1))).clone();
        let gamma = |t: u32| encoded(c, t);
        batches.into_values().filter(|b| !b.verts.is_empty()).filter_map(|b| {
            let d = b.def.clone();
            let t = [d.base_map, d.palette_map, d.base_map2, d.alpha_map].map(|t| self.texture(c, t, device, queue));
            t[0].as_ref()?;
            Some(upload_particle_batch(&b, [0, 1, 2, 3].map(|i| t[i].as_ref().map(|x| &x.0)), &white.0, [gamma(d.base_map), gamma(d.palette_map), gamma(d.base_map2)], 1.0, mesh, device, queue))
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every light volume the maps' own objects play draws cards: finite, no longer than the volume says,
    /// lined up along its axis, all facing the camera. #h3-ltvl
    #[test]
    fn light_volumes_draw_along_their_axis() {
        let mut maps = 0;
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            let mut seen = std::collections::HashSet::new();
            for pl in super::super::objects::load_placements(&c) {
                let world = super::super::objects::placement_matrix(&pl);
                for v in fit(&c, pl.palette_tag).iter().flat_map(|f| &f.volumes) {
                    assert!(!v.volumes.is_empty(), "{map}: {} has an empty light volume", c.tag_name(pl.palette_tag));
                    let (at, dir) = (world.transform_point3(v.place.0), world.transform_vector3(v.place.1 * Vec3::X).normalize());
                    for l in &v.volumes {
                        let mut st = [0f32; 28];
                        (st[3], st[4], st[5], st[6], st[7], st[8]) = (0.5, 0.5, 0.5, 1.0, 1.0, 1.0);
                        let eye = at + dir.any_orthonormal_vector() * 20.0;
                        let (mut vs, mut is) = (Vec::new(), Vec::new());
                        l.cards(at, dir, &st, eye, &mut vs, &mut is);
                        let (len, off) = (l.length.eval(&st), l.offset.eval(&st));
                        if seen.insert((pl.palette_tag, l.def.base_map)) { println!("LVP {map} {} at {at:.1} dir {dir:.2} length {len} cards {} thick {:.2} blend {} fog {}", c.tag_name(pl.palette_tag), vs.len() / 4, l.thickness.eval(&st), l.def.blend, l.def.fog_on); }
                        assert_eq!(l.def.blend, 9, "{map}: {}", l.def.name);
                        for q in vs.chunks_exact(4) {
                            let m = q.iter().fold(Vec3::ZERO, |a, v| a + Vec3::from(v.pos)) / 4.0;
                            let along = (m - at).dot(dir);
                            assert!(m.is_finite() && (m - at - dir * along).length() < 1e-2 && along > off - 1e-2 && along < off + len + 1e-2, "{map}: {} card at {m} (along {along} of {len})", l.def.name);
                            assert!(q.iter().all(|v| (Vec3::from(v.pos) - m).dot(m - eye).abs() < 1e-1 * (m - eye).length() && v.color.iter().all(|x| x.is_finite() && *x >= 0.0)));
                        }
                        maps += (!vs.is_empty()) as usize;
                    }
                }
            }
        }
        assert!(maps > 0 || super::super::cache::installed_caches().is_empty());
    }

    /// Every effect row of the palette on every installed map: its tags decode to sane numbers, and the
    /// simulator puts live, finite, plausibly sized particles near the object. Names what draws nothing.
    #[test]
    fn effect_rows_produce_particles() {
        let maps = super::super::cache::installed_caches();
        let (mut rows, mut drawn, mut none) = (0, 0, Vec::new());
        for p in &maps {
            let Ok(c) = H3Cache::open(p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            for it in super::super::palette::palette(&c).iter().filter(|i| i.block == super::super::palette::CATEGORY_EFFECTS) {
                rows += 1;
                let mut fx = H3Effects::default();
                let site = Site { datum: 7, obje: it.tag, world: Mat4::from_translation(Vec3::new(10.0, 20.0, 5.0)) };
                let view = View { pos: Vec3::new(6.0, 20.0, 5.5), fwd: Vec3::X, right: Vec3::NEG_Y, up: Vec3::Z };
                let mut most = 0;
                // a slow effect may be between bursts at any one moment
                for k in 0..20 {
                    for b in fx.simulate(&c, &[site], view, 5.0 + k as f32 * 0.5).values() {
                        assert_eq!(b.verts.len(), b.count.min(b.verts.len() / 4) * 4, "{map} {}", it.name);
                        for v in &b.verts { assert!(Vec3::from(v.pos).is_finite() && (Vec3::from(v.pos) - Vec3::new(10.0, 20.0, 5.0)).length() < 4000.0 && v.color.iter().all(|x| x.is_finite()), "{map} {}: vertex {:?}", it.name, v.pos); }
                        most = most.max(b.verts.len() / 4);
                    }
                }
                let skips: Vec<String> = fx.fitted.values().flat_map(|f| f.iter()).flat_map(|f| f.systems.iter()).filter_map(|s| particle_def(&c, s.prt3 as usize)).filter(|d| !d.supported).map(|d| d.skip_reason).collect();
                eprintln!("H3FX {map} {} effects {} systems {} most {most} skipped {skips:?}", it.name, effects_of(&c, it.tag).len(), fx.fitted.values().flat_map(|f| f.iter()).map(|f| f.systems.len()).sum::<usize>());
                if most > 0 { drawn += 1 } else { none.push(format!("{map} {}", it.name)); }
            }
        }
        if rows == 0 { return; }
        eprintln!("H3FX {drawn} of {rows} effects draw particles; not: {none:?}");
        assert!(drawn * 2 > rows, "only {drawn} of {rows} effects draw");
    }

    /// Draws each effect row of HMS_H3_SHEET_MAPS alone, framed on its own particles, and checks that
    /// what the simulator produced reaches the picture. HMS_H3_SHEET=<dir> writes a contact sheet per
    /// map. Needs a GPU (gpu_run.sh), so ignored.
    #[test]
    #[ignore]
    fn effects_reach_the_picture() {
        let maps = std::env::var("HMS_H3_SHEET_MAPS").unwrap_or_else(|_| "spacecamp".into());
        let instance = wgpu::Instance::default();
        let Some(ad) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else { return };
        let (device, queue) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("h3-effect-sheet"),
            required_features: ad.features() & wgpu::Features::TEXTURE_COMPRESSION_BC, required_limits: ad.limits(), memory_hints: wgpu::MemoryHints::MemoryUsage }, None)).unwrap();
        const W: usize = 256;
        const H: usize = 192;
        const COLS: usize = 6;
        let mut failed = Vec::new();
        for map in maps.split(',') {
            let Some(c) = super::super::cache::maps_dir().map(|d| d.join(format!("{map}.map"))).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { continue };
            let rows: Vec<_> = super::super::palette::palette(&c).into_iter().filter(|i| i.block == super::super::palette::CATEGORY_EFFECTS || (i.block < 7 && !effects_of(&c, i.tag).is_empty())).take(30).collect();
            let mut r = hms_render::SceneRenderer::new(&device, &queue, (W as u32, H as u32));
            r.show_grid = false;
            r.set_fog(&queue, &super::super::scene::default_fog().map(|_| 0.0));
            r.set_fixed_exposure(&queue, super::super::scene::fixed_exposure());
            let mr = r.mesh_renderer_arc();
            let mut cam = hms_render::Camera::default();
            r.render(&device, &queue, &cam, 0.0);
            let empty = r.capture_rgba(&device, &queue).0;
            let mut out = vec![0u8; W * COLS * H * rows.len().div_ceil(COLS) * 4];
            for (k, it) in rows.iter().enumerate() {
                let site = Site { datum: 1, obje: it.tag, world: Mat4::IDENTITY };
                let mut fx = H3Effects::default();
                let dir = Vec3::new(0.8, 0.5, -0.25).normalize();
                (cam.yaw, cam.pitch, cam.pos) = (dir.y.atan2(dir.x), dir.z.asin(), -dir * 6.0);
                // the busiest of a few moments, framed on where its particles are
                let near = View::of(&cam); // the picture is taken from further back than some effects fade out at
                let mut best = (0, 0.0, Vec3::ZERO, 1.0);
                for t in (0..24).map(|i| 4.0 + i as f32 * 0.25) {
                    let v: Vec<Vec3> = fx.simulate(&c, &[site], View::of(&cam), t).values().flat_map(|b| b.verts.iter().map(|v| Vec3::from(v.pos))).collect();
                    if v.len() > best.0 {
                        let m = v.iter().sum::<Vec3>() / v.len() as f32;
                        let mut d: Vec<f32> = v.iter().map(|p| (*p - m).length()).collect();
                        d.sort_by(f32::total_cmp);
                        best = (v.len(), t, m, d[d.len() * 9 / 10].clamp(0.3, 40.0));
                    }
                }
                cam.pos = best.2 - dir * best.3 * 3.0;
                let mut one = H3Effects::default();
                for i in 0..(best.1 * 4.0) as usize { one.simulate(&c, &[site], near, i as f32 * 0.25); }
                let m = one.build(&c, &[site], near, best.1, &mr, &device, &queue);
                let meshes = m.len();
                // drops a pixel wide from here, or near transparent, are allowed to vanish
                let mut again = H3Effects::default();
                for i in 0..(best.1 * 4.0) as usize { again.simulate(&c, &[site], near, i as f32 * 0.25); }
                let px_per = H as f32 / (best.3 * 3.0);
                let (mut widest, mut strongest, mut how) = (0f32, 0f32, String::new());
                for b in again.simulate(&c, &[site], near, best.1).values() {
                    let d = &b.def;
                    for q in b.verts.chunks_exact(4) {
                        let side = |i: usize, j: usize| (Vec3::from(q[i].pos) - Vec3::from(q[j].pos)).length() * px_per;
                        widest = widest.max(side(0, 1).min(side(1, 2)));
                        strongest = strongest.max(q[0].color[3]);
                    }
                    how += &format!(" [{} n {} col {:?} opts {:?} blend {} pass {:?} tex {:?} bp {:?}]", d.name.rsplit('\\').next().unwrap(), b.verts.len() / 4, b.verts[0].color, d.template, d.blend, d.pass_blend(), [d.base_map, d.palette_map, d.alpha_map].map(|t| if t == 0 { "-".into() } else { super::super::bitmaps::bitmap_info(&c, t as usize).map_or("?".into(), |b| format!("{}x{} f{:x} c{}", b.w, b.h, b.format, b.curve)) }), b.verts[0].tangent[2]);
                }
                for d in fx.defs.values().flatten() { for t in [d.base_map, d.palette_map, d.alpha_map] { if t != 0 && super::super::albedo::decode_rgba(&c, t as usize).is_none() { eprintln!("NOTEX {map} {} {} {:?}", it.name, c.tag_name(t as usize), super::super::bitmaps::bitmap_pixels_avail(&c, t as usize).map(|(i, b)| (i, b.len()))); } } }
                r.set_particle_meshes(m);
                for _ in 0..2 { r.render(&device, &queue, &cam, best.1); }
                let px = r.capture_rgba(&device, &queue).0;
                let diff = px.chunks_exact(4).zip(empty.chunks_exact(4)).filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 6)).count();
                eprintln!("CELL {map} row {} col {} {} particles {} meshes {meshes} radius {:.1} pixels {diff} widest {widest:.1} strongest {strongest:.2}{}", k / COLS, k % COLS, it.name, best.0 / 4, best.3, if diff < 40 { how } else { String::new() });
                // a few campaign bitmaps have no pixel page in any of the game's files
                let paged = fx.defs.values().flatten().any(|d| super::super::bitmaps::bitmap_pixels_avail(&c, d.base_map as usize).is_ok());
                if best.0 >= 40 && paged && (meshes == 0 || diff < 10 && widest > 6.0 && strongest > 0.3) { failed.push(format!("{map} {}", it.name)); }
                for y in 0..H { let d = ((k / COLS * H + y) * W * COLS + k % COLS * W) * 4; out[d..d + W * 4].copy_from_slice(&px[y * W * 4..(y + 1) * W * 4]); }
            }
            if let (Ok(dir), false) = (std::env::var("HMS_H3_SHEET"), rows.is_empty()) { crate::headless::write_png(&format!("{dir}/fx_{map}.png"), &out, (W * COLS) as u32, (H * rows.len().div_ceil(COLS)) as u32).unwrap(); }
        }
        assert!(failed.is_empty(), "{failed:?} simulate but do not show");
    }

    /// Probe (print-only): the emitter numbers of the effects whose name contains HMS_H3_FX.
    #[test]
    #[ignore]
    fn emitter_probe() {
        let want = std::env::var("HMS_H3_FX").unwrap_or_default();
        for map in std::env::var("HMS_H3_SHEET_MAPS").unwrap_or_default().split(',') {
            let Some(c) = super::super::cache::maps_dir().map(|d| d.join(format!("{map}.map"))).and_then(|p| H3Cache::open(&p).ok()) else { continue };
            for it in super::super::palette::palette(&c).iter().filter(|i| i.block == super::super::palette::CATEGORY_EFFECTS && want.split(',').any(|w| i.name.contains(w))) {
                for (e, _) in effects_of(&c, it.tag) { for s in systems_of(&c, e) {
                    let ev = &s.effect.events[s.event_index];
                    eprintln!("EM {map} {} flags {:#x} loop {} ev {} delay {:?} dur {:?} skip {} | sys flags {:#x} cam {} near {} {} {} lod in {} {} {} out {} {} {}", it.name, s.effect.flags, s.effect.loop_start, s.event_index, ev.delay, ev.duration, ev.skip, s.flags, s.camera_mode, s.near_range, s.near_cutoff, s.near_override, s.lod_in, s.lod_feather_in, s.inv_feather_in, s.lod_out, s.lod_feather_out, s.inv_feather_out);
                    for e in &s.emitters { eprintln!("   shape {} brad {} start {:?} max {:?} rate {:?} life {:?} size {:?} scale {:?} alpha {:?} radius {:?}", e.shape, e.bounding_radius, e.starting_count.f, e.max_count.f, e.rate.f, e.lifespan.f, e.size.f, e.scale.f, e.alpha.f, e.radius.f); }
                    if let Some(d) = particle_def(&c, s.prt3 as usize) { eprintln!("   prt3 {} opts {:?} blend {} intensity {:?} alpha {:?} billboard {} {}", d.name, d.template, d.blend, d.intensity.f, d.alpha.f, d.billboard, d.skip_reason); }
                } }
            }
        }
    }

    /// Probe (print-only): what the always-playing effects of the maps' objects have that is not drawn.
    #[test]
    #[ignore]
    fn undrawn_census() {
        let mut n: std::collections::BTreeMap<(String, String), std::collections::BTreeSet<String>> = Default::default();
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            if map.len() > 3 && map.as_bytes()[..3].iter().all(|b| b.is_ascii_digit()) { continue; }
            let mut objs: std::collections::BTreeSet<usize> = super::super::objects::load_placements(&c).iter().map(|p| p.palette_tag).collect();
            objs.extend(super::super::palette::palette(&c).iter().map(|i| i.tag));
            for o in objs { for (e, _) in effects_of(&c, o) {
                let name = c.tag_name(o).rsplit('\\').next().unwrap().to_string();
                let d = c.data();
                if let Some((k, eo)) = c.tag_meta(e).and_then(|m| c.block(m + 0x2C)) { for ev in 0..k.min(32) { if let Some((k, po)) = c.block(eo + ev * EVENT + 0x20) { for q in 0..k.min(32) {
                    let cl = d.u32_at(po + q * PART + 0x10).to_be_bytes();
                    n.entry((format!("part {}", String::from_utf8_lossy(&cl)), name.clone())).or_default().insert(map.clone());
                } } } }
                for s in systems_of(&c, e) { if let Some(d) = particle_def(&c, s.prt3 as usize).filter(|d| !d.supported) { n.entry((format!("prt3 {}", d.skip_reason), name.clone())).or_default().insert(map.clone()); } }
            } }
        }
        for ((k, o), m) in n { println!("CENSUS {k} | {o} | {}", m.into_iter().collect::<Vec<_>>().join(" ")); }
    }
}
