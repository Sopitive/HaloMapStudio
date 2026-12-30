//! Halo 3 lens flares (`lens`): lamp glares, blinking beacons, sun flares. #h3-lens
//!
//! An object attaches a flare directly, or one of its effects has one as an event part. This file reads
//! the tag and works out each frame's sizes, colours and brightness (halo3.dll
//! `lens_flare_evaluate_parameters`); `hms_render::lensfx` projects and draws them. A flare whose size
//! hangs on an object function (tail lights, a charging gun) shows only in use, so it is left out, as
//! such effects are. Not read: the corona rotation function and the clamp on how far a reflection may
//! wander, which no shipped flare in the game uses, and a dynamic light's own flare.
use super::cache::H3Cache;
use super::effects::{blob, encoded, fin, parts, H3Effects, Site};
use crate::h4::cache::ByteRead;
use crate::scene::MapFn;
use eframe::wgpu;
use glam::{Quat, Vec3};
use hms_render::{LensFlareDef, LensFlareInstance, LensFlareReflection, LensSprite};
use std::collections::HashMap;
use std::sync::Arc;

const REFLECTION: usize = 0x9C;
/// The marker name of an attachment that means the object's own origin.
const ROOT_MARKER: u32 = 0x1F7;

/// A function of time or of the effect's age that scales or turns the whole flare.
struct Drive { brightness: Option<MapFn>, rotation: Option<MapFn>, color: Option<(MapFn, Vec<u8>)> }

impl Drive {
    /// The blocks at `o` (brightness), `o + 0x18` (colour) and `o + 0x30` (rotation).
    fn read(c: &H3Cache, o: usize) -> Drive {
        let first = |o: usize, at: usize| c.block(o).filter(|b| b.0 > 0).and_then(|(_, e)| blob(c, e + at));
        Drive {
            brightness: first(o, 0).and_then(MapFn::decode),
            color: first(o + 0x18, 0x10).and_then(|b| Some((MapFn::decode(b)?, b.to_vec()))),
            rotation: first(o + 0x30, 0).and_then(MapFn::decode),
        }
    }
    fn tint(&self, x: f32) -> [f32; 3] { self.color.as_ref().and_then(|(f, b)| MapFn::decode_color_at(b, f.eval(x))).unwrap_or([1.0; 3]) }
}

/// A `lens` tag. `def` holds what never changes; `at` fills in the rest.
pub(super) struct Lens {
    def: LensFlareDef,
    /// Per reflection: radius, x scale, y scale, brightness, each over the flare's input.
    curves: Vec<[MapFn; 4]>,
    /// Per reflection: its own bitmap (0 = the flare's).
    bitmaps: Vec<u32>,
    time: Drive,
    age: Drive,
    /// An effect's flare dims with the effect's age.
    fades: bool,
}

/// The engine's transition curves (byte tables at 0x1808A0E70).
fn transition(f: u16, x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    match f { 1 => x.sqrt(), 2 => x.powf(0.25), 3 => x * x, 4 => x.powi(4), 5 => 0.5 - 0.5 * (x * std::f32::consts::PI).cos(), 6 => 1.0, 7 => 0.0, _ => x }
}

pub(super) fn lens(c: &H3Cache, tag: usize) -> Option<Lens> {
    let d = c.data();
    let m = c.tag_meta(tag)?;
    let f = |o: usize| fin(d.f32_at(m + o));
    let bitmap = c.tag_ref_of(m + 0x24, b"bitm").unwrap_or(0) as u32;
    let flags = d.u16_at(m + 0x34);
    if flags & 0xC == 4 { return None; } // first person only
    let (n, ro) = c.block(m + 0x44).filter(|b| b.0 > 0)?;
    let (mut reflections, mut curves, mut bitmaps) = (Vec::new(), Vec::new(), Vec::new());
    for r in (0..n.min(64)).map(|i| ro + i * REFLECTION) {
        let f = |o: usize| fin(d.f32_at(r + o));
        let curve = |o: usize| blob(c, r + o).and_then(MapFn::decode).unwrap_or(MapFn::Const(0.0));
        let fl = d.u16_at(r);
        let tint_power = f(0x98);
        reflections.push(LensFlareReflection {
            // the renderer keeps `ignore external colour` where Reach has it
            flags: (fl & 7) as u8 | ((fl & 8) << 1) as u8,
            bitmap_index: d.i16_at(r + 4), rotation_offset: f(0x18).to_radians(), axis_offset: f(0x1C),
            radius: 0.0, brightness: 0.0, scale: [1.0; 2],
            // the shader's highlight weight is what the tint does NOT take
            modulation: 1.0 - f(0x94), tint: [f(0x88), f(0x8C), f(0x90)], tint_power: if tint_power > 1e-4 { tint_power } else { 4.0 },
            legacy: fl & 1 << 12 != 0, sprite: None,
        });
        curves.push([0x38, 0x4C, 0x60, 0x74].map(curve));
        bitmaps.push(c.tag_ref_of(r + 8, b"bitm").unwrap_or(0) as u32);
    }
    let (falloff, cutoff) = (f(0), f(4));
    // no cone unless both angles are set
    let cone = if cutoff > falloff && falloff > 1e-4 { (falloff, cutoff) } else { (0.0, 0.0) };
    let size = super::bitmaps::bitmap_info(c, bitmap as usize).map_or((0, 0), |b| (b.w as u32, b.h as u32));
    Some(Lens {
        def: LensFlareDef {
            tag: tag as u32, falloff_angle: cone.0, cutoff_angle: cone.1,
            occl_offset: f(0xC), occl_dir: d.u16_at(m + 0x10), occl_inner: 0.5f32.powi(d.i16_at(m + 0x12).clamp(0, 16) as i32),
            near_fade_begin: f(0x14), near_fade_end: f(0x18), near_fade: f(0x1C), far_fade: f(0x20),
            flags, falloff_fn: d.u16_at(m + 0x40), bitmap, tex_w: size.0, tex_h: size.1, gamma: encoded(c, bitmap),
            corona: (d.i32_at(m + 8).max(0) as usize).min(reflections.len() - 1), reflections, h3: true,
        },
        curves, bitmaps, time: Drive::read(c, m + 0x54), age: Drive::read(c, m + 0x60), fades: flags & 0x80 == 0,
    })
}

impl Lens {
    /// The flare at game time `time`, effect age `age` (0..1) and input `input` (what scales it).
    fn at(&self, time: f32, age: f32, input: f32) -> Option<LensFlareDef> {
        let on = |f: &Option<MapFn>, x: f32| f.as_ref().map_or(1.0, |f| f.eval(x));
        let gain = on(&self.time.brightness, time) * on(&self.age.brightness, age);
        if !(gain > 0.0) { return None; }
        let turn = [(&self.time.rotation, time), (&self.age.rotation, age)].iter().filter_map(|(f, x)| Some(f.as_ref()?.eval(*x))).sum::<f32>() * std::f32::consts::PI;
        let (a, b) = (self.time.tint(time), self.age.tint(age));
        let mut def = self.def.clone();
        for (r, k) in def.reflections.iter_mut().zip(&self.curves) {
            let v = k.each_ref().map(|f| fin(f.eval(input)));
            (r.radius, r.scale, r.brightness) = (v[0], [v[1], v[2]], v[3] * gain);
            r.rotation_offset += turn;
            for i in 0..3 { r.tint[i] *= a[i] * b[i]; }
        }
        Some(def)
    }
}

type Places = Vec<(Vec3, Quat)>;

/// The flares of an effect's events: (event, flare, where on the object).
pub(super) fn effect_flares(c: &H3Cache, effe: usize, places: &dyn Fn(u32) -> Places) -> Vec<(usize, Arc<Lens>, Places)> {
    parts(c, effe, b"lens").into_iter().filter_map(|(event, tag, sid)| Some((event, Arc::new(lens(c, tag)?), places(sid)))).collect()
}

/// The flares attached to an object itself, always lit.
fn attached(c: &H3Cache, obje: usize) -> Vec<(Arc<Lens>, Places)> {
    let d = c.data();
    let Some((n, o)) = c.tag_meta(obje).and_then(|m| c.block(m + super::attach::OFF_ATTACHMENTS)) else { return Vec::new() };
    let set = |sid: u32| sid != 0 && sid != u32::MAX;
    (0..n.min(64)).map(|i| o + i * super::attach::ATTACHMENT_ELEM).filter_map(|a| {
        let tag = c.tag_ref_of(a, b"lens")?;
        if set(d.u32_at(a + 0x18)) || set(d.u32_at(a + 0x1C)) { return None; }
        let sid = d.u32_at(a + 0x10);
        let places = if sid == 0 || sid == ROOT_MARKER { vec![(Vec3::ZERO, Quat::IDENTITY)] } else { marker_places(c, obje, sid) };
        Some((Arc::new(lens(c, tag)?), places))
    }).collect()
}

/// Every marker of that name on the object's model.
pub(super) fn marker_places(c: &H3Cache, obje: usize, sid: u32) -> Places {
    super::objects::model_of(c, obje).map_or(Vec::new(), |m| super::attach::marker_frames(c, m, sid)).iter().map(|f| { let (_, r, t) = f.to_scale_rotation_translation(); (t, r) }).collect()
}

#[derive(Default)]
pub(super) struct Flares { attached: HashMap<usize, Arc<Vec<(Arc<Lens>, Places)>>> }

/// One lit flare: its tag, this frame's numbers, where it is and which way it faces.
pub(super) struct Lit { lens: Arc<Lens>, def: LensFlareDef, pos: Vec3, fwd: Vec3, color: [f32; 3] }

impl H3Effects {
    /// Every flare the sites show at scene time `t`.
    pub(super) fn lit(&mut self, c: &H3Cache, sites: &[Site], t: f32) -> Vec<Lit> {
        let mut out = Vec::new();
        for s in sites {
            let mut put = |l: &Arc<Lens>, places: &Places, salt: u64, age: f32, input: f32| {
                // each flare runs its time functions from its own moment
                let phase = crate::scene::SplitMix64::new(H3Effects::seed(s, 0) ^ salt << 40).unit() * 256.0;
                let Some(def) = l.at(t + phase, age, input) else { return };
                let c = if l.fades { 1.0 - age } else { 1.0 };
                for (p, r) in places {
                    out.push(Lit { lens: l.clone(), def: def.clone(), pos: s.world.transform_point3(*p), fwd: s.world.transform_vector3(*r * Vec3::X).normalize_or_zero(), color: [c; 3] });
                }
            };
            let own = self.flares.attached.entry(s.obje).or_insert_with(|| Arc::new(attached(c, s.obje))).clone();
            for (i, (l, places)) in own.iter().enumerate() { put(l, places, i as u64, 0.0, 1.0); }
            for (k, fx) in self.fitted(c, s.obje).iter().enumerate() {
                if fx.flares.is_empty() { continue; }
                let seed = Self::seed(s, k);
                let clock = self.clocks.entry(seed).or_insert_with(|| Self::new_clock(&fx.effect, seed));
                clock.advance(&fx.effect, t);
                for (i, (event, l, places)) in fx.flares.iter().enumerate() {
                    let Some(w) = clock.windows.iter().rev().find(|w| w.event == *event && w.start <= t && t < w.end) else { continue };
                    // whole game ticks, so a one-tick event that repeats holds still
                    let age = if w.len.is_finite() && w.len > 0.0 { (((t - w.start) * 60.0).floor() / 60.0 / w.len).clamp(0.0, 1.0) } else { 0.0 };
                    put(l, places, 0x100 * (k as u64 + 1) + i as u64, age, 1.0 - transition(l.def.falloff_fn, age));
                }
            }
        }
        out
    }

    /// This frame's flares for the renderer.
    pub fn flares(&mut self, c: &H3Cache, sites: &[Site], t: f32, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<LensFlareInstance> {
        self.lit(c, sites, t).into_iter().filter_map(|mut l| {
            for (r, &b) in l.def.reflections.iter_mut().zip(&l.lens.bitmaps) {
                if b == 0 { continue; }
                match self.texture(c, b, device, queue) {
                    Some(tex) => { let s = tex.1.size(); r.sprite = Some(LensSprite { tex, size: (s.width, s.height), gamma: encoded(c, b) }) }
                    None => r.brightness = 0.0,
                }
            }
            let tex = self.texture(c, l.def.bitmap, device, queue).or_else(|| l.def.reflections.iter().find_map(|r| r.sprite.as_ref().map(|s| s.tex.clone())))?;
            Some(LensFlareInstance { def: Arc::new(l.def), tex, pos: l.pos, fwd: l.fwd, scale: 1.0, color: l.color })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flares of every map's own objects: sane numbers, and the known ones where they belong. #h3-lens
    #[test]
    fn map_flares_light_up() {
        let mut seen: HashMap<String, usize> = HashMap::new();
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            let sites: Vec<Site> = super::super::objects::load_placements(&c).iter().enumerate().map(|(i, p)| Site { datum: i as u32, obje: p.palette_tag, world: super::super::objects::placement_matrix(p) }).collect();
            let mut fx = H3Effects::default();
            // each blinking light is lit at one of these moments
            let mut most: HashMap<(u32, [i32; 3]), (f32, f32)> = HashMap::new();
            for k in 0..8 {
                for l in fx.lit(&c, &sites, 3.0 + k as f32 * 0.37) {
                    assert!(l.pos.is_finite() && (l.fwd.length() - 1.0).abs() < 1e-3, "{map}: {}", c.tag_name(l.def.tag as usize));
                    for r in &l.def.reflections {
                        let vals = [r.radius, r.brightness, r.modulation, r.tint_power, r.scale[0], r.scale[1], r.axis_offset, r.rotation_offset];
                        assert!(vals.iter().chain(&r.tint).all(|v| v.is_finite()) && (0.0..=1000.0).contains(&r.radius) && (0.0..=100.0).contains(&r.brightness) && (0.0..=1.0).contains(&r.modulation), "{map}: {} {r:?}", c.tag_name(l.def.tag as usize));
                    }
                    let r = &l.def.reflections[l.def.corona];
                    let e = most.entry((l.def.tag, (l.pos * 10.0).as_ivec3().into())).or_default();
                    *e = (e.0.max(r.brightness * l.color[0]), e.1.max(r.radius));
                }
            }
            let mut by_tag: std::collections::BTreeMap<u32, Vec<_>> = Default::default();
            for ((tag, at), v) in &most { by_tag.entry(*tag).or_default().push((*at, *v)); }
            for (tag, v) in by_tag {
                let name = c.tag_name(tag as usize);
                println!("LENS {map} {name} x{} first {:?} lit {}", v.len(), v[0], v.iter().filter(|x| x.1.0 > 0.0).count());
                assert!(v.iter().any(|x| x.1.0 > 0.0 && x.1.1 > 0.0), "{map}: {name} never lights");
                seen.insert(format!("{map} {}", name.rsplit('\\').next().unwrap()), v.len());
            }
        }
        if seen.is_empty() { return; }
        for (want, n) in [("bunkerworld lights_red_blink", 4), ("bunkerworld lights_red_pulse", 1), ("s3d_edge sun_flare_01", 1), ("s3d_turf light_steady_yellow", 6), ("descent gate_beam_glow", 1)] {
            assert!(seen.get(want).copied().unwrap_or(0) >= n, "{want}: {:?}", seen.get(want));
        }
    }
}
