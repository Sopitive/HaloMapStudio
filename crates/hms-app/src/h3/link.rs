//! Attaching a map variant object to one of the MAP'S OWN objects (a Behemoth, a moving platform, a
//! wheel, a vehicle ...), so it starts out relative to it and, when held, travels with it. #h3-link
//!
//! What halo3.dll does (read out of the code; the shipped Sandtrap and Epitaph variants use it):
//!   * Slot flag 0x100: the record's position and axes are RELATIVE to the object named by the
//!     record's 64-bit parent identifier. The world position is `P - M * pos` and the axes `M * axis`,
//!     P / M being the parent's origin and root-node rotation (c_map_variant::
//!     handle_local_physics_attachment 0x1800B85F4; the Forge menu writes the inverse,
//!     `M^-1 * (P - child)`, in 0x180117B10). Note the sign: the stored vector points from the child
//!     to the parent.
//!   * Slot flag 0x200: the object is also attached to the parent's root node, so it moves with it.
//!     Forge sets it when the object's physics hold it in place, never for a loose one.
//!   * The identifier is the parent's scenario placement identity: unique id u32, origin bsp i16,
//!     type u8, source u8 (scnr placement +0x38..+0x40), read from the file as ONE 64-bit value
//!     (0x1800B97C8) and compared field by field (c_object_identifier::is_equal). Only objects the scenario
//!     placed have an identity a file can name; one placed in Forge gets a new one every match.
//!   * Files carried over from the Xbox 360 hold the same eight bytes in the console's order, which
//!     the PC build reads as a different object and so never finds. (The game ships a repaired copy
//!     of one such file, `h3_epitaph_epilogue_bruteshotFix`, whose only parent is in PC order.)
//!     Such a link is shown where it was meant to be, kept as read, and rewritten in PC order by any
//!     edit of it.

use glam::{Mat3, Quat, Vec3};

use super::cache::H3Cache;
use super::objects::{model_of, OFF_SCNR_OBJECT_NAMES, OBJECT_NAME_ELEM, PALETTE_ELEM, PLACEMENT_TABLES};
use super::scenario::{scenario_datum, ScenarioLayout, SCENARIO_CLASSES};
use crate::h4::cache::ByteRead;

/// Slot flag: the pose is relative to the parent.
pub const SLOT_RELATIVE: u16 = 0x100;
/// Slot flag: attached to the parent's root node (moves with it).
pub const SLOT_HELD: u16 = 0x200;

/// `obje` flags (u16 @2) bit 6, the tag editor's "Early Mover": it carries what stands on it.
const OBJE_EARLY_MOVER: u16 = 1 << 6;

/// Scenario placement flags that keep the match from creating the object by itself
/// (object_placement_create_global_objects 0x180378DC0 skips bit 0 and bit 7).
const NOT_CREATED: u32 = 0x81;

/// The identifier as the PC build compares it, and whether the file held it in the Xbox order.
/// None when neither order is a placement identity (type 0..=13, source 0..=5).
pub fn native_id(raw: u64) -> Option<(u64, bool)> {
    let ok = |v: u64| (v >> 56) as u8 <= 5 && (v >> 48) as u8 <= 13;
    if ok(raw) { return Some((raw, false)); }
    let x = xbox_order(raw);
    ok(x).then_some((x, true))
}

/// The eight bytes with the 360 struct's field order undone (u32 id, i16 bsp, u8 type, u8 source).
/// Not its own inverse: `raw` is Xbox order, the result PC order.
fn xbox_order(raw: u64) -> u64 {
    (raw & 0xFF) << 56 | (raw >> 8 & 0xFF) << 48 | (raw >> 16 & 0xFFFF) << 32 | raw >> 32
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose { pub pos: Vec3, pub fwd: Vec3, pub up: Vec3 }

impl Pose {
    pub fn of(o: &crate::objinfo::ObjectInfo) -> Pose { Pose { pos: o.pos.into(), fwd: o.fwd.into(), up: o.up.into() } }
    pub fn from_arrays((p, f, u): ([f32; 3], [f32; 3], [f32; 3])) -> Pose { Pose { pos: p.into(), fwd: f.into(), up: u.into() } }
    fn rot(&self) -> Mat3 {
        let (f, u) = (self.fwd.normalize_or(Vec3::X), self.up.normalize_or(Vec3::Z));
        Mat3::from_cols(f, u.cross(f), u)
    }
    pub fn near(&self, o: &Pose) -> bool {
        (self.pos - o.pos).length() < 1e-4 && (self.fwd - o.fwd).length() < 1e-4 && (self.up - o.up).length() < 1e-4
    }
}

/// A scenario object something can be attached to.
#[derive(Clone, Debug)]
pub struct Anchor {
    pub id: u64,
    pub name: String,
    pub class: [u8; 4],
    /// The match creates it. The game finds a parent among ALL live objects (find_object_index
    /// 0x18034B910), so anything the map places will do: scenery, crates, weapons, machines.
    pub offered: bool,
    /// What is held to it moves: a vehicle, or a machine whose root bone (the one the game holds things to)
    /// is its only one, so the one that turns. A fan turns inside a still cage. (Listed first when something is to ride along).
    pub moves: bool,
    /// The game carries loose objects standing on it.
    pub early_mover: bool,
    /// Always there and always still: scenery nothing can break, in every mode. #h3-exact-angle
    pub steady: bool,
    /// The scenario's own pose.
    pub rest: Pose,
    /// Its root node's default rotation (part of M).
    pub node: Quat,
    /// The editor object it is, when the variant manages it.
    pub datum: Option<u32>,
}

/// Bones of an object's render model.
fn bone_count(c: &H3Cache, tag: usize) -> usize {
    super::objects::model_of(c, tag).and_then(|m| c.tag_meta(m)).and_then(|m| c.block(m + 0x30)).map_or(0, |b| b.0)
}

impl Anchor {
    fn m(&self, at: &Pose) -> Mat3 { at.rot() * Mat3::from_quat(self.node) }
    /// World pose of a relative one, the parent standing at `at`.
    pub fn world(&self, at: &Pose, rel: &Pose) -> Pose {
        let m = self.m(at);
        Pose { pos: at.pos - m * rel.pos, fwd: m * rel.fwd, up: m * rel.up }
    }
    /// The relative pose the record stores for `world`.
    pub fn relative(&self, at: &Pose, world: &Pose) -> Pose {
        let mi = self.m(at).transpose();
        Pose { pos: mi * (at.pos - world.pos), fwd: mi * world.fwd, up: mi * world.up }
    }
}

/// Every scenario placement with an identity. `layout` maps the variant-managed ones to their datum.
pub fn anchors(c: &H3Cache, layout: &ScenarioLayout) -> Vec<Anchor> {
    let d = c.data();
    let mut out: Vec<Anchor> = Vec::new();
    let Some(sm) = c.find_tags(b"scnr").first().and_then(|&t| c.tag_meta(t)) else { return out };
    let names = c.block(sm + OFF_SCNR_OBJECT_NAMES);
    let mut nodes: std::collections::HashMap<usize, Quat> = Default::default();
    for t in PLACEMENT_TABLES.iter() {
        let (Some((n, o)), Some((np, po))) = (c.block(sm + t.placements), c.block(sm + t.palette)) else { continue };
        if n > 0x40000 { continue; }
        for i in 0..n {
            let e = o + i * t.stride;
            let pi = d.i16_at(e);
            if pi < 0 || pi as usize >= np { continue; }
            let Some((_, tag)) = c.tag_ref(po + pi as usize * PALETTE_ELEM) else { continue };
            let (uid, bsp, ty, src) = (d.u32_at(e + 0x38), d.u16_at(e + 0x3C), d.u8_at(e + 0x3E), d.u8_at(e + 0x3F));
            if ty > 13 || src > 5 { continue; }
            let flags = c.tag_meta(tag).map_or(0, |m| d.u16_at(m + 2));
            let node = *nodes.entry(tag).or_insert_with(|| model_of(c, tag).map_or(Quat::IDENTITY, |m| root_rotation(c, m)));
            let ni = d.i16_at(e + 2);
            let own = match names { Some((nn, no)) if ni >= 0 && (ni as usize) < nn => c.sid(d.u32_at(no + ni as usize * OBJECT_NAME_ELEM)), _ => String::new() };
            let leaf = c.tag_name(tag).rsplit('\\').next().unwrap_or("").to_string();
            let fixed = layout.fixed.iter().find(|f| f.class == t.class && f.index == i).map(|f| f.datum);
            let datum = fixed.or_else(|| SCENARIO_CLASSES.iter().any(|k| k.1 == t.class)
                .then(|| layout.slots.iter().find(|s| s.class == t.class && s.index == i && s.managed)).flatten().map(|s| scenario_datum(s.slot)));
            let early_mover = flags & OBJE_EARLY_MOVER != 0;
            let every_mode = layout.slots.iter().find(|s| s.class == t.class && s.index == i && s.managed).map_or(true, |s| {
                // 0 = no restriction, in the placement and in the definition; type 0 = no role in a mode (spawns, flags, hills ...)
                let all = |m: u16| m & 0x1FF == 0 || m & 0x1FF == 0x1FF;
                s.mp.symmetric == 0 && all(s.mp.engine_flags) && super::palette::mp_defaults(c, tag).map_or(true, |m| m.object_type == 0 && all(m.engine_flags))
            });
            let steady = (&t.class == b"scen" || &t.class == b"bloc" && immovable(c, tag)) && !early_mover && every_mode && d.u32_at(e + 4) & super::objects::PLACEMENT_NEVER_PLACED == 0 && !breakable(c, tag);
            out.push(Anchor {
                id: (src as u64) << 56 | (ty as u64) << 48 | (bsp as u64) << 32 | uid as u64,
                name: if own.is_empty() || own == leaf { leaf } else { format!("{leaf} \"{own}\"") },
                class: t.class, offered: d.u32_at(e + 4) & NOT_CREATED == 0, moves: early_mover || &t.class == b"vehi" || &t.class == b"mach" && bone_count(c, tag) == 1, early_mover, steady,
                rest: Pose::from_arrays({
                    let (f, u) = crate::h4::objects::euler_to_basis([d.f32_at(e + 0x14), d.f32_at(e + 0x18), d.f32_at(e + 0x1C)]);
                    ([d.f32_at(e + 8), d.f32_at(e + 12), d.f32_at(e + 16)], f.to_array(), u.to_array())
                }),
                node, datum,
            });
        }
    }
    // two of a kind are told apart by number
    let mut seen: std::collections::HashMap<String, usize> = Default::default();
    for a in out.iter() { *seen.entry(a.name.clone()).or_default() += 1; }
    let mut at: std::collections::HashMap<String, usize> = Default::default();
    for a in out.iter_mut().filter(|a| seen[&a.name] > 1) {
        let k = at.entry(a.name.clone()).or_default();
        *k += 1;
        a.name = format!("{} #{k}", a.name);
    }
    out
}

/// The variant with every attached placement's pose turned into world space, for readers that only want
/// to know where things stand (never for a save: the records' flags still say "relative"). None when
/// nothing is attached. A record whose parent is missing or deleted keeps its raw pose, as in game.
pub fn in_world(c: &H3Cache, v: &super::mvar::H3Variant) -> Option<super::mvar::H3Variant> {
    let linked = |o: &super::mvar::H3VariantObject| o.placed && o.flags & SLOT_RELATIVE != 0;
    if !v.objects.iter().any(linked) { return None; }
    let layout = super::scenario::scenario_layout(c);
    let all = anchors(c, &layout);
    let mut out = v.clone();
    // a parent can be attached itself, so its place is settled before its children's (three deep)
    for _ in 0..3 {
        let standing: std::collections::HashMap<u32, Pose> = out.objects.iter().filter(|r| r.placed).map(|r| (scenario_datum(r.slot), Pose::from_arrays((r.pos, r.fwd, r.up)))).collect();
        for (o, raw) in out.objects.iter_mut().zip(&v.objects).filter(|(_, raw)| linked(raw)) {
            let Some(a) = raw.parent.and_then(native_id).and_then(|(id, _)| all.iter().find(|a| a.id == id)) else { continue };
            if a.datum.map_or(false, |d| v.objects.iter().any(|r| scenario_datum(r.slot) == d && r.flags & 0x20 != 0)
                || v.extras.iter().any(|x| x.records.iter().any(|r| super::scenario::FIXED_DATUM_BASE | (x.object_type as u32) << 16 | r.slot as u32 == d && r.flags & 0x20 != 0))) { continue; }
            let at = a.datum.and_then(|d| standing.get(&d).copied()).unwrap_or(a.rest);
            let w = a.world(&at, &Pose::from_arrays((raw.pos, raw.fwd, raw.up)));
            (o.pos, o.fwd, o.up) = (w.pos.to_array(), w.fwd.to_array(), w.up.to_array());
        }
    }
    Some(out)
}

/// Default rotation of a render model's node 0.
fn root_rotation(c: &H3Cache, mode: usize) -> Quat {
    let d = c.data();
    let Some((n, o)) = c.tag_meta(mode).and_then(|m| c.block(m + super::attach::OFF_MODE_NODES)) else { return Quat::IDENTITY };
    if n == 0 { return Quat::IDENTITY; }
    let q = Quat::from_xyzw(d.f32_at(o + 0x18), d.f32_at(o + 0x1C), d.f32_at(o + 0x20), d.f32_at(o + 0x24));
    if q.is_finite() && q.length_squared() > 1e-8 { q.normalize() } else { Quat::IDENTITY }
}

/// An editor object's link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H3Link {
    /// PC-order identifier of the parent.
    pub id: u64,
    /// The file held it in Xbox order (the game does not follow it).
    pub xbox: bool,
    /// Moves with the parent (0x200); else it only starts out there.
    pub held: bool,
    pub rel: Pose,
    /// The parent's pose `rel` was last matched against.
    pub at: Pose,
    /// Changed since the load: the save writes it. Otherwise the record rides through as read.
    pub edited: bool,
}

impl H3Link {
    pub fn new(a: &Anchor, at: Pose, world: &Pose, held: bool) -> H3Link {
        H3Link { id: a.id, xbox: false, held, rel: a.relative(&at, world), at, edited: true }
    }
    pub fn flags(&self) -> u16 { SLOT_RELATIVE | if self.held { SLOT_HELD } else { 0 } }

    /// Settle the link against where the parent (`at`) and the object (`world`) now stand: a parent
    /// that moved takes along an object that did not; an object that moved gets a new relative pose.
    /// Returns the object's pose when the parent carried it.
    pub fn settle(&mut self, a: &Anchor, at: Pose, world: &Pose) -> Option<Pose> {
        let stayed = a.world(&self.at, &self.rel).near(world);
        if self.at.near(&at) {
            if !stayed { self.rel = a.relative(&at, world); self.edited = true; }
            return None;
        }
        self.at = at;
        if stayed { self.edited |= self.xbox; return Some(a.world(&at, &self.rel)); }
        self.rel = a.relative(&at, world);
        self.edited = true;
        None
    }
}

/// Does the variant's volume hold this relative position? (It is stored over the same bounds as a
/// world position, so on a map whose volume does not contain the origin it would be clamped.)
/// How far from its parent, per axis of the parent, a HELD object can be for every player: the network
/// sends its place at the moment of attachment in this range and clamps the rest (0x180056480 bit 11,
/// range table 0x180763EE0 entry 0). The host and split screen see the file's place. #h3-held-range
pub const HELD_RANGE: f32 = 3.0;
pub fn held_in_range(rel: &Pose) -> bool { rel.pos.abs().max_element() <= HELD_RANGE }
/// How far (degrees) from `world` an object stands as the file stores it: plainly, or relative to `parent`.
pub fn angle_error(world: &Pose, bounds: [f32; 6], parent: Option<(&Anchor, Pose)>) -> f32 {
    let want = parent.map_or(*world, |(a, at)| a.relative(&at, world));
    let mut o = super::scenario::blank_record(0);
    o.set_pose(want.pos.into(), want.fwd, want.up, bounds);
    let q = Pose { pos: o.pos.into(), fwd: o.fwd.into(), up: o.up.into() };
    let got = parent.map_or(q, |(a, at)| a.world(&at, &q));
    let ang = |a: Vec3, b: Vec3| a.cross(b).length().atan2(a.dot(b)).to_degrees();
    ang(got.fwd, world.fwd).max(ang(got.up, world.up))
}
/// Less than this nobody can see.
pub const EXACT_DEG: f32 = 0.05;

/// #h3-exact-angle The parent that stores `world` best: the angle byte has 254 steps, so 90 degrees falls between
/// two and is kept 0.7 off, but relative to scenery with another heading it falls on one. The nearest of those
/// that are exact, else the best. A parent missing in the match would leave the object at its raw offset, so only
/// `steady` ones. Confirmed in game 2026-12-29 (loose, Sandbox).
pub fn exact_parent<'a>(parents: impl Iterator<Item = (&'a Anchor, Pose)>, world: &Pose, bounds: [f32; 6]) -> Option<(&'a Anchor, f32)> {
    parents.filter(|(a, at)| a.steady && a.offered && fits(&a.relative(at, world), bounds))
        .map(|(a, at)| (a, angle_error(world, bounds, Some((a, at))), (at.pos - world.pos).length()))
        .min_by(|x, y| x.1.max(EXACT_DEG).total_cmp(&y.1.max(EXACT_DEG)).then(x.2.total_cmp(&y.2))).map(|(a, e, _)| (a, e))
}

/// Is every body of its physics keyframed or fixed (phmo +0x58 rigid bodies, motion type +0x1A = 4 / 5)?
fn immovable(c: &H3Cache, tag: usize) -> bool {
    let bodies = c.tag_meta(tag).and_then(|m| c.tag_ref_of(m + super::objects::OFF_OBJE_HLMT, b"hlmt")).and_then(|t| c.tag_meta(t))
        .and_then(|h| c.tag_ref_of(h + 0x30, b"phmo")).and_then(|t| c.tag_meta(t)).and_then(|m| c.block(m + 0x58));
    bodies.map_or(false, |(n, o)| n > 0 && (0..n).all(|i| matches!(c.data().u16_at(o + i * 0xC0 + 0x1A), 4 | 5)))
}

/// Has the object health (hlmt +0x88, body vitality +0xC of its first element: 0x180054ED4)?
fn breakable(c: &H3Cache, tag: usize) -> bool {
    let Some(h) = c.tag_meta(tag).and_then(|m| c.tag_ref_of(m + super::objects::OFF_OBJE_HLMT, b"hlmt")).and_then(|t| c.tag_meta(t)) else { return false };
    c.block(h + 0x88).map_or(false, |(n, o)| n > 0 && c.data().f32_at(o + 0xC) > 0.0)
}
pub fn fits(rel: &Pose, bounds: [f32; 6]) -> bool { (0..3).all(|k| rel.pos[k] >= bounds[2 * k] && rel.pos[k] <= bounds[2 * k + 1]) }

#[cfg(test)]
mod tests {
    use super::super::cache::{maps_dir, H3Cache};
    use super::super::edit::{build_h3_save_list, variant_to_editor, H3EditorSet, H3LiveMeta};
    use super::super::mvar::{blf_h3_mvar_chunk, parse_h3_payload, parse_h3_variant, rebuild_h3_file, shipped_variants, H3Variant, H3VariantObject};
    use super::*;
    use std::collections::HashMap;

    fn metas(set: &H3EditorSet) -> HashMap<u32, H3LiveMeta> {
        set.meta.iter().map(|(&d, m)| (d, super::super::app::live_meta_of(&super::super::app::obj_meta_from_h3(m, [0.0; 3]), m.team, None))).collect()
    }
    fn map(name: &str) -> Option<H3Cache> { maps_dir().map(|d| d.join(name)).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) }
    fn variant(name: &str) -> Option<(std::path::PathBuf, H3Variant)> {
        let p = shipped_variants().into_iter().find(|p| p.file_name().map_or(false, |n| n == name))?;
        Some((p.clone(), parse_h3_variant(&p).unwrap()))
    }
    /// Save through the real encoder and read the bytes back.
    fn disk(p: &std::path::Path, v: &H3Variant, list: &[H3VariantObject]) -> H3Variant {
        let bytes = rebuild_h3_file(&crate::mvar::read_expanded(p).unwrap(), v, list, None).unwrap();
        let (body, _, _) = blf_h3_mvar_chunk(&bytes).unwrap();
        parse_h3_payload(body).unwrap()
    }

    #[test]
    fn identifiers_read_in_both_byte_orders() {
        assert_eq!(native_id(0x010affff80ac005e), Some((0x010affff80ac005e, false)));
        assert_eq!(native_id(0x80ac005effff0a01), Some((0x010affff80ac005e, true)));
        assert_eq!(native_id(u64::MAX), None);
    }

    /// Every attached record the game ships names an object of its map, stands ON it (not at the world
    /// origin, where its stored numbers are), and saves back byte for byte when untouched.
    #[test]
    fn shipped_attachments_stand_on_their_parent() {
        let mut met = 0;
        for (m, vs) in [("shrine.map", &["ffa_sandtrap_012.mvar", "odst_sandtrap_012.mvar", "default_sandtrap_012.mvar"][..]), ("salvation.map", &["h3_epitaph_epilogue_bruteshotFix.mvar", "year2_epitaph_epilogue_012.mvar"][..])] {
            let Some(c) = map(m) else { continue };
            let items = super::super::palette::palette(&c);
            for n in vs {
                let Some((_, v)) = variant(n) else { continue };
                let set = variant_to_editor(&c, &items, &v);
                let want = v.objects.iter().filter(|o| o.flags & SLOT_RELATIVE != 0 && o.flags & 0x20 == 0).count();
                let got: Vec<_> = set.objects.iter().filter_map(|o| set.meta[&o.datum].link.map(|l| (o, l))).collect();
                assert_eq!(got.len(), want, "{n}: every attached record finds its parent");
                for (o, l) in &got {
                    let a = set.anchors.iter().find(|a| a.id == l.id).unwrap();
                    let d = (Vec3::from(o.pos) - l.at.pos).length();
                    assert!(d < 12.0, "{n}: {} is {d} wu from {}", set.meta[&o.datum].name, a.name);
                    if set.src[&o.datum].placed && set.src[&o.datum].object_type == 1 {
                        assert!(o.pos[2] > l.at.pos.z, "{n}: a weapon lies on top of {}, not under it", a.name);
                        met += 1;
                    }
                    assert_eq!(l.xbox, n != &"h3_epitaph_epilogue_bruteshotFix.mvar");
                }
                let (_, list, r) = build_h3_save_list(&v, &items, &set.src, &set.objects, &[], &set.kept, &set.scn, &metas(&set), false);
                assert_eq!(list, v.objects, "{n}: an untouched link rides through");
                // the read-only view agrees with the editor
                let w = in_world(&c, &v).unwrap();
                for (o, _) in got.iter().filter(|(o, _)| set.src[&o.datum].placed) {
                    let r = w.objects.iter().find(|r| r.slot == set.src[&o.datum].slot).unwrap();
                    assert!((Vec3::from(r.pos) - Vec3::from(o.pos)).length() < 1e-3, "{n}: slot {} {:?} vs {:?}", r.slot, r.pos, o.pos);
                }
                assert!(r.out_of_bounds.is_empty());
            }
        }
        assert!(met >= 4 || maps_dir().is_none(), "met only {met} attached weapons");
    }

    /// Attach, move, carry and detach on Sandtrap, through the file.
    #[test]
    fn attach_edit_and_detach_round_trip() {
        let (Some(c), Some((p, v))) = (map("shrine.map"), variant("ffa_sandtrap_012.mvar")) else { return };
        let items = super::super::palette::palette(&c);
        let mut set = variant_to_editor(&c, &items, &v);
        let a = set.anchors.iter().find(|a| a.offered && &a.class == b"vehi" && a.early_mover).expect("a Behemoth").clone();
        let pd = a.datum.expect("the variant manages it");
        let k = set.objects.iter().position(|o| !super::super::scenario::is_scenario_datum(o.datum) && set.meta[&o.datum].link.is_none()).unwrap();
        let d = set.objects[k].datum;
        let slot = set.src[&d].slot;
        // stand it beside the Behemoth, turned
        let at = Pose::of(set.objects.iter().find(|o| o.datum == pd).unwrap());
        let want = Pose { pos: at.pos + Vec3::new(1.5, -0.7, 3.0), fwd: Vec3::new(0.0, 1.0, 0.0), up: Vec3::Z };
        (set.objects[k].pos, set.objects[k].fwd, set.objects[k].up) = (want.pos.into(), want.fwd.into(), want.up.into());
        let l = H3Link::new(&a, at, &want, true);
        assert!(fits(&l.rel, v.bounds));
        set.meta.get_mut(&d).unwrap().link = Some(l);
        let save = |set: &H3EditorSet, m: &HashMap<u32, H3LiveMeta>| { let (v2, list, _) = build_h3_save_list(&v, &items, &set.src, &set.objects, &[], &set.kept, &set.scn, m, false); disk(&p, &v2, &list) };
        let back = save(&set, &metas(&set));
        let r = back.objects.iter().find(|o| o.slot == slot).unwrap();
        assert_eq!((r.flags & 0x300, r.parent), (0x300, Some(a.id)), "both bits and the PC-order parent");
        // what the game computes from the file: P - M * pos, M * axis
        let g = a.world(&at, &Pose::from_arrays((r.pos, r.fwd, r.up)));
        assert!((g.pos - want.pos).length() < 0.02 && (g.fwd - want.fwd).length() < 0.03, "{g:?} vs {want:?}");
        assert_eq!(back.objects.iter().filter(|o| !v.objects.contains(o)).count(), 1, "nothing else changed");
        // reopened, it stands in the same place and is attached
        let again = variant_to_editor(&c, &items, &back);
        let o2 = again.objects.iter().find(|o| again.src[&o.datum].slot == slot).unwrap();
        assert!((Vec3::from(o2.pos) - want.pos).length() < 0.02 && again.meta[&o2.datum].link.unwrap().held);
        // the parent turns and moves: the object keeps its place on it; then the object is moved
        let mut l2 = l;
        let at2 = Pose { pos: at.pos + Vec3::new(10.0, 0.0, 0.0), fwd: at.up.cross(at.fwd), up: at.up };
        let carried = l2.settle(&a, at2, &want).expect("carried");
        assert_eq!(l2.rel, l.rel);
        assert!((a.relative(&at2, &carried).pos - l.rel.pos).length() < 1e-3);
        let nudged = Pose { pos: carried.pos + Vec3::Z, ..carried };
        assert!(l2.settle(&a, at2, &nudged).is_none() && (a.world(&at2, &l2.rel).pos - nudged.pos).length() < 1e-3);
        // detached: absolute again, no parent
        set.meta.get_mut(&d).unwrap().link = None;
        set.src.insert(d, r.clone());
        let mut m = metas(&set);
        m.get_mut(&d).unwrap().link = Some(None);
        let r = save(&set, &m).objects.into_iter().find(|o| o.slot == slot).unwrap();
        assert_eq!((r.flags & 0x300, r.parent), (0, None));
        assert!((Vec3::from(r.pos) - want.pos).length() < 0.02);
    }

    /// A map object already attached by the file, moved in the editor, is written relative and in PC
    /// order (it used to be written with a world position and the "relative" bit still set).
    #[test]
    fn moving_an_attached_map_object_writes_a_relative_pose() {
        let (Some(c), Some((p, v))) = (map("shrine.map"), variant("default_sandtrap_012.mvar")) else { return };
        let items = super::super::palette::palette(&c);
        let mut set = variant_to_editor(&c, &items, &v);
        let k = set.objects.iter().position(|o| set.meta[&o.datum].link.is_some() && !set.src[&o.datum].placed).expect("an untouched attached map object");
        let d = set.objects[k].datum;
        set.objects[k].pos[2] += 0.5;
        let want = Pose::of(&set.objects[k]);
        let mut l = set.meta[&d].link.unwrap();
        let a = set.anchors.iter().find(|a| a.id == l.id).unwrap().clone();
        assert!(l.settle(&a, l.at, &want).is_none() && l.edited);
        set.meta.get_mut(&d).unwrap().link = Some(l);
        let (v2, list, _) = build_h3_save_list(&v, &items, &set.src, &set.objects, &[], &set.kept, &set.scn, &metas(&set), false);
        let back = disk(&p, &v2, &list);
        let r = back.objects.iter().find(|o| o.slot == set.src[&d].slot).unwrap();
        assert!(r.placed && r.flags & SLOT_RELATIVE != 0 && native_id(r.parent.unwrap()) == Some((a.id, false)));
        assert!((a.world(&l.at, &Pose::from_arrays((r.pos, r.fwd, r.up))).pos - want.pos).length() < 0.02);
    }

    /// Place attached objects, save, delete them, save again: they are gone from the file. After the
    /// first save each must still be its own record (an attached one is stored as an offset, so
    /// looking for it by position used to lose it and write it back for ever). One object is clamped
    /// at the edge of the bounds for the same reason. An undone delete saves again.
    #[test]
    fn attached_placements_can_be_deleted_after_a_save() {
        use super::super::edit::{build_h3_save, records_after_save};
        let (Some(c), Some((p, v))) = (map("shrine.map"), variant("ffa_sandtrap_012.mvar")) else { return };
        let items = super::super::palette::palette(&c);
        let set = variant_to_editor(&c, &items, &v);
        let a = set.anchors.iter().find(|a| a.offered && &a.class == b"vehi" && a.early_mover).unwrap().clone();
        let at = Pose::of(set.objects.iter().find(|o| Some(o.datum) == a.datum).unwrap());
        let row = items.iter().position(|it| it.block == 3).unwrap();
        let mut ms = metas(&set);
        let mut objects = set.objects.clone();
        let new: Vec<u32> = (0..4).map(|k| 0xD800_0000 + k).collect();
        for (k, &d) in new.iter().enumerate() {
            let mut w = Pose { pos: at.pos + Vec3::new(1.0 + k as f32, 0.0, 4.0), fwd: Vec3::X, up: Vec3::Z };
            if k == 3 { w.pos.x = v.bounds[1] + 50.0; }
            let mut o = objects[0].clone();
            (o.datum, o.pos, o.fwd, o.up) = (d, w.pos.into(), w.fwd.into(), w.up.into());
            objects.push(o);
            let mut m = super::super::app::live_meta_of(&super::super::app::obj_meta_from_h3(&super::super::edit::new_placement_meta(&items[row]), [0.0; 3]), 8, Some(row));
            if k < 3 { m.link = Some(Some(H3Link::new(&a, at, &w, true))); }
            ms.insert(d, m);
        }
        let scn_slots: std::collections::HashSet<usize> = set.scn.iter().map(|e| e.rec.slot).collect();
        let before = v.placed().count();
        let save = |v: &H3Variant, src: &HashMap<u32, H3VariantObject>, objs: &[crate::objinfo::ObjectInfo], kept: &[H3VariantObject]| {
            let (v2, list, _, slots) = build_h3_save(v, &items, src, objs, &[], kept, &set.scn, &ms, false, &Default::default());
            let back = disk(&p, &v2, &list);
            let (src, kept) = records_after_save(&back, &scn_slots, &slots, src);
            (back, src, kept)
        };
        let (v1, src1, kept1) = save(&v, &set.src, &objects, &set.kept);
        assert_eq!(v1.placed().count(), before + 4);
        assert_eq!(kept1.len(), set.kept.len(), "a placed object became an unreachable record");
        assert!(new.iter().all(|d| src1[d].placed));
        // saved again with nothing changed: no doubles
        let (again, ..) = save(&v1, &src1, &objects, &kept1);
        assert_eq!(again.objects, v1.objects);
        // deleted and saved: gone
        let (v3, src3, kept3) = save(&v1, &src1, &set.objects, &kept1);
        assert_eq!(v3.placed().count(), before, "deleted objects were written back");
        // the delete undone: written again
        let (v4, ..) = save(&v3, &src3, &objects, &kept3);
        assert_eq!(v4.placed().count(), before + 4);
    }

    /// Any object of the map can be a parent, not only what moves: an object attached to a crate of
    /// Guardian's (which has no vehicle or machine at all) stands where it was put when the file is
    /// opened again, also when that crate is attached to another map object itself.
    #[test]
    fn a_plain_map_object_can_be_a_parent() {
        let (Some(c), Some((p, v))) = (map("guardian.map"), shipped_variants().into_iter().find(|p| p.file_name().map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("h3_hardcoreGuardian.mvar"))).map(|p| { let v = parse_h3_variant(&p).unwrap(); (p, v) })) else { return };
        let items = super::super::palette::palette(&c);
        let mut set = variant_to_editor(&c, &items, &v);
        assert!(set.anchors.iter().all(|a| !a.moves), "Guardian has nothing that moves");
        let live = |set: &H3EditorSet, a: &Anchor| set.objects.iter().find(|o| Some(o.datum) == a.datum).map(Pose::of);
        let usable: Vec<Anchor> = set.anchors.iter().filter(|a| a.offered && live(&set, a).is_some()).cloned().collect();
        assert!(usable.len() > 100, "{}", usable.len());
        let child = set.objects.iter().find(|o| !super::super::scenario::is_scenario_datum(o.datum)).unwrap().datum;
        let crates: Vec<&Anchor> = usable.iter().filter(|a| &a.class == b"bloc" && set.scn.iter().any(|e| Some(e.datum) == a.datum && e.fixed.is_none())).collect();
        let (base, mid) = (crates[0], crates[1]);
        // child on `mid`, `mid` on `base`
        for (d, a) in [(mid.datum.unwrap(), base), (child, mid)] {
            let w = Pose::of(set.objects.iter().find(|o| o.datum == d).unwrap());
            let l = H3Link::new(a, live(&set, a).unwrap(), &w, true);
            assert!(fits(&l.rel, v.bounds));
            set.meta.get_mut(&d).unwrap().link = Some(l);
        }
        let want: Vec<(usize, Vec3)> = [child, mid.datum.unwrap()].iter().map(|d| (set.src[d].slot, set.objects.iter().find(|o| o.datum == *d).unwrap().pos.into())).collect();
        let (v2, list, _) = build_h3_save_list(&v, &items, &set.src, &set.objects, &[], &set.kept, &set.scn, &metas(&set), false);
        let back = disk(&p, &v2, &list);
        let again = variant_to_editor(&c, &items, &back);
        let world = in_world(&c, &back).unwrap();
        for (slot, w) in want {
            let o = again.objects.iter().find(|o| again.src[&o.datum].slot == slot).unwrap();
            assert!((Vec3::from(o.pos) - w).length() < 0.05, "editor: slot {slot} {:?} vs {w:?}", o.pos);
            assert!(again.meta[&o.datum].link.unwrap().held);
            let r = world.objects.iter().find(|o| o.slot == slot).unwrap();
            assert!((Vec3::from(r.pos) - w).length() < 0.05, "in_world: slot {slot} {:?} vs {w:?}", r.pos);
        }
    }

    /// An upright 90 degrees is stored 0.7 off, and exactly when attached to what `exact_parent` picks, through the
    /// file; a parent that breaks, moves or is missing from a mode is never picked.
    #[test]
    fn right_angles_can_be_stored_exactly() {
        let (Some(c), Some((p, v))) = (map("shrine.map"), variant("ffa_sandtrap_012.mvar")) else { return };
        let items = super::super::palette::palette(&c);
        let mut set = variant_to_editor(&c, &items, &v);
        let k = set.objects.iter().position(|o| !super::super::scenario::is_scenario_datum(o.datum) && set.meta[&o.datum].link.is_none()).unwrap();
        let d = set.objects[k].datum;
        let w = Pose { pos: set.objects[k].pos.into(), fwd: Vec3::Y, up: Vec3::Z };
        assert!((angle_error(&w, v.bounds, None) - 0.709).abs() < 0.01);
        let (a, e) = exact_parent(set.anchors.iter().map(|a| (a, a.rest)), &w, v.bounds).unwrap();
        assert!(e < EXACT_DEG && a.steady && !a.moves, "{} {e}", a.name);
        let l = H3Link::new(a, a.rest, &w, false);
        (set.objects[k].fwd, set.objects[k].up) = (w.fwd.into(), w.up.into());
        set.meta.get_mut(&d).unwrap().link = Some(l);
        let (v2, list, _) = build_h3_save_list(&v, &items, &set.src, &set.objects, &[], &set.kept, &set.scn, &metas(&set), false);
        let back = disk(&p, &v2, &list);
        let r = back.objects.iter().find(|o| o.slot == set.src[&d].slot).unwrap();
        assert_eq!(r.flags & 0x300, 0x100);
        let g = a.world(&a.rest, &Pose::from_arrays((r.pos, r.fwd, r.up)));
        assert!(g.fwd.cross(Vec3::Y).length().to_degrees() < EXACT_DEG && (g.pos - w.pos).length() < 0.02, "{g:?}");
    }

    #[test]
    #[ignore]
    fn steady_probe() {
        for m in ["sandbox.map", "warehouse.map", "guardian.map", "chill.map", "zanzibar.map"] {
            let Some(c) = map(m) else { continue };
            let layout = super::super::scenario::scenario_layout(&c);
            let mut by: std::collections::BTreeMap<String, usize> = Default::default();
            for s in &layout.slots {
                if !matches!(&s.class, b"scen" | b"bloc") { continue; }
                let Some(t) = s.palette_tag else { continue };
                *by.entry(format!("{} managed {} sym {} modes {:#x} breaks {} flags {:#x}", s.class_str(), s.managed, s.mp.symmetric, s.mp.engine_flags, breakable(&c, t), s.placement_flags)).or_default() += 1;
            }
            eprintln!("STEADY {m}"); for (k, n) in by { eprintln!("STEADY   {n:>4} {k}"); }
            let mut names: std::collections::BTreeMap<String, usize> = Default::default();
            for a in anchors(&c, &layout).iter().filter(|a| a.steady) { *names.entry(format!("{}:{}", String::from_utf8_lossy(&a.class), a.name.split(" #").next().unwrap())).or_default() += 1; }
            eprintln!("STEADY   names {names:?}");
        }
    }

    /// #h3-exact-angle What attaching buys an upright object turned 90 degrees (step 63.5 of the angle byte):
    /// over spots all over the map, the whole-orientation error stored plainly, and relative to the best parent
    /// whose offset the file can hold (loose: the host's view), and to one within the held range (everyone's).
    #[test]
    #[ignore]
    fn exact_angle_probe() {
        let Some(dir) = maps_dir() else { return };
        let vs: Vec<H3Variant> = shipped_variants().iter().filter_map(|p| parse_h3_variant(p).ok()).filter(|v| v.num_scenario_objects > 0).collect();
        let mut maps: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "map")).collect();
        maps.sort();
        let ang = |a: Vec3, b: Vec3| a.cross(b).length().atan2(a.dot(b)).to_degrees();
        for p in maps {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let layout = super::super::scenario::scenario_layout(&c);
            let Some(v) = vs.iter().find(|v| super::super::scenario::is_editable(v, &layout)) else { continue };
            let still: Vec<Anchor> = anchors(&c, &layout).into_iter().filter(|a| a.offered && a.steady).collect();
            let spots: Vec<Vec3> = layout.slots.iter().step_by((layout.slots.len() / 40).max(1)).map(|s| Vec3::from(s.pos) + Vec3::Z).collect();
            let stored = |p: &Pose, a: Option<&Anchor>| {
                let mut o = super::super::scenario::blank_record(0);
                o.set_pose(p.pos.into(), p.fwd, p.up, v.bounds);
                let q = Pose { pos: o.pos.into(), fwd: o.fwd.into(), up: o.up.into() };
                a.map_or(q, |a| a.world(&a.rest, &q))
            };
            let (mut plain, mut loose, mut near, mut n_fit) = (0.0f32, Vec::new(), Vec::new(), 0);
            for s in &spots {
                let w = Pose { pos: *s, fwd: Vec3::Y, up: Vec3::Z };
                let err = |g: Pose| ang(g.fwd, w.fwd).max(ang(g.up, w.up));
                plain = plain.max(err(stored(&w, None)));
                let e: Vec<(bool, f32)> = still.iter().map(|a| (a, a.relative(&a.rest, &w))).filter(|(_, r)| fits(r, v.bounds)).map(|(a, r)| (held_in_range(&r), err(stored(&r, Some(a))))).collect();
                n_fit += e.len();
                loose.push(e.iter().map(|x| x.1).fold(plain, f32::min));
                near.push(e.iter().filter(|x| x.0).map(|x| x.1).fold(plain, f32::min));
            }
            for l in [&mut loose, &mut near] { l.sort_by(f32::total_cmp); }
            let m = |l: &Vec<f32>| l[l.len() / 2];
            eprintln!("ANGLE90 {:<14} plain {plain:.3} | loose median {:.3} worst {:.3} | held median {:.3} best {:.3} | parents {} fitting {}", p.file_stem().unwrap().to_string_lossy(), m(&loose), loose.last().unwrap(), m(&near), near[0], still.len(), n_fit / spots.len());
        }
    }

    /// Per map: what could be a parent, by class, against what the attach list used to offer.
    #[test]
    #[ignore]
    fn parent_count_probe() {
        let Some(dir) = maps_dir() else { return };
        let mut maps: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "map")).collect();
        maps.sort();
        for p in maps {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let layout = super::super::scenario::scenario_layout(&c);
            let all = anchors(&c, &layout);
            if layout.slots.is_empty() { continue; }
            let mut by: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
            for a in &all { let e = by.entry(String::from_utf8_lossy(&a.class).into_owned()).or_default(); e.0 += 1; e.1 += a.datum.is_some() as usize; }
            let mut ids: Vec<u64> = all.iter().map(|a| a.id).collect(); ids.sort(); let n = ids.len(); ids.dedup();
            let none = all.iter().filter(|a| a.id as u32 == u32::MAX || a.id as u32 == 0).count();
            eprintln!("{:<18} all {:>4} offered {:>4} (was {:>3}) managed {:>4} doubled ids {} blank ids {}  {:?}", p.file_stem().unwrap().to_string_lossy(), all.len(),
                all.iter().filter(|a| a.offered).count(), all.iter().filter(|a| a.moves).count(), all.iter().filter(|a| a.datum.is_some()).count(), n - ids.len(), none, by);
        }
    }

    /// Writes the Sandtrap trial variant (HMS_H3_TRIAL_OUT=<new file>): objects riding the first
    /// Behemoth, from Forge and from beyond its palette. Reads it back before writing.
    #[test]
    #[ignore]
    fn write_sandtrap_trial_variant() {
        use super::super::palette::{CATEGORY_EFFECTS, CATEGORY_SOUNDS, TEAM_NEUTRAL};
        let out = std::path::PathBuf::from(std::env::var("HMS_H3_TRIAL_OUT").expect("HMS_H3_TRIAL_OUT"));
        assert!(!out.exists(), "refusing to overwrite {}", out.display());
        let (Some(c), Some((p, v))) = (map("shrine.map"), variant("default_sandtrap_012.mvar")) else { panic!("Sandtrap is not installed") };
        let items = super::super::palette::palette(&c);
        let set = variant_to_editor(&c, &items, &v);
        let a = set.anchors.iter().find(|a| &a.class == b"vehi" && a.early_mover).unwrap();
        let at = a.datum.and_then(|d| set.objects.iter().find(|o| o.datum == d)).map_or(a.rest, Pose::of);
        let side = at.up.cross(at.fwd);
        let find = |n: &str| items.iter().position(|i| i.name == n && i.block < 7);
        let first = |ns: &[&str]| ns.iter().find_map(|n| find(n)).unwrap_or_else(|| panic!("none of {ns:?}"));
        let of = |cat| items.iter().position(|i| i.block == cat);
        let mut want: Vec<(usize, bool, &str)> = vec![
            (first(&["fusion_coil", "crate_packing", "crate_packing_giant"]), true, "held"),
            (first(&["battle_rifle"]), true, "held"),
            (first(&["man_cannon", "gravity_lift_permanent", "man_cannon_forge", "teleporter_sender"]), true, "held"),
            (first(&["fusion_coil", "crate_packing", "crate_packing_giant"]), false, "loose"),
        ];
        want.extend(of(CATEGORY_EFFECTS).map(|i| (i, true, "held effect")));
        want.extend(of(CATEGORY_SOUNDS).map(|i| (i, true, "held sound")));
        let (mut live, mut meta) = (Vec::new(), metas(&set));
        for (k, &(row, held, how)) in want.iter().enumerate() {
            let pose = Pose { pos: at.pos + at.up * 4.0 + at.fwd * (k as f32 * 1.2 - 2.5) + side * if k % 2 == 0 { 0.5 } else { -0.5 }, ..at };
            let l = H3Link::new(a, at, &pose, held);
            assert!(fits(&l.rel, v.bounds), "{} does not fit", items[row].name);
            let d = 0xD800_0000 + k as u32;
            live.push(crate::ObjectInfo { datum: d, type_sig: 0, sig0: 0, sig1: 0, pos: pose.pos.into(), health: 1.0, shield: 1.0, mode_tag: 0, fwd: pose.fwd.into(), up: pose.up.into(), attached: [0; 8], primary_tag: super::super::edit::h3_tag(items[row].tag), variant_name_sid: 0 });
            meta.insert(d, H3LiveMeta { team: TEAM_NEUTRAL, spawn_time: 30, boundary_shape: 0, boundary_q: [0; 4], palette_item: Some(row), shared_storage: None, mp_bits: None, engine: None, link: Some(Some(l)) });
            eprintln!("TRIAL {} ({how}) at {:.1?}", items[row].name, pose.pos.to_array());
        }
        let (v2, list, r) = build_h3_save_list(&v, &items, &set.src, &set.objects, &live, &set.kept, &set.scn, &meta, false);
        assert_eq!((r.unsaveable, r.over_slot_cap, r.over_quota.len()), (0, 0, 0));
        let back = disk(&p, &v2, &list);
        assert_eq!(back.objects.iter().filter(|o| o.parent == Some(a.id) && o.flags & SLOT_RELATIVE != 0).count(), want.len());
        std::fs::write(&out, rebuild_h3_file(&crate::mvar::read_expanded(&p).unwrap(), &v2, &list, None).unwrap()).unwrap();
        eprintln!("TRIAL Behemoth {} at {:.1?}", a.name, at.pos.to_array());
    }
}
