//! The Halo 3 map variant's SCENARIO-OWNED slots: the base map's own vehicles, weapons, equipment,
//! scenery and crates (spawn points, Forge crates, ...) that a map variant carries as its first
//! `num_scenario_objects` object slots. #h3-scenario
//!
//! What halo3.dll does with them (all read out of the `c_map_variant` methods, sub_1800B85F4 ..
//! sub_1800BDDA0; the datum is the 0x54-byte `s_variant_object_datum`, `flags` its first u16):
//!   * Slot = `object_type_start_index[object type]` + the placement's index in the scnr block of
//!     its class. The types a variant registers are 1 vehicle, 2 weapon, 3 equipment, 6 scenery and
//!     10 crate (mask 0x44E in sub_1800BA6A4), in that order, so the start indices are the running
//!     totals of the scnr placement counts: the layout is a pure function of the scenario
//!     (`scenario_layout`), and `num_scenario_objects` is its length (checked on 327 of the 333
//!     shipped variants, all 27 maps; the other 6 are the game's empty `default_*` variants, which
//!     register no slots at all).
//!   * Only an object whose definition has a `Multiplayer Object` block gets a datum (sub_1800BD5AC
//!     returns at once without one): 6162 of 6178 placements across the shipped maps.
//!   * flags: 0x01 used, 0x02 EDITED (the slot carries its own placement: position, axes and the
//!     multiplayer properties; sub_1800B8E9C writes the placement bit for a scenario slot only when
//!     this is set, and always for a slot past the scenario block), 0x08 scenario-origin, 0x20
//!     DELETED (sub_1800BADF0 sets it when a scenario-origin object is deleted; a Forge object's
//!     delete zeroes the datum instead, which is the only way a slot goes absent), 0x40 inactive,
//!     0x80 a sandbox-managed object. 0x20 is cleared (with |0x09) when the gametype needs the object
//!     back (sub_1800BC9A8).
//!   * An ABSENT scenario slot is an object the engine never created (no multiplayer block), NOT a
//!     deleted one. A new Forge object takes the first free slot AT OR PAST `num_scenario_objects`
//!     (sub_1800BBBD0, sub_1800BAAF4): deleting a scenario object frees no Forge slot.
//!   * The quota of a scenario object is the quota whose object IS the placement's palette tag:
//!     the sandbox palette entry when the map's sandbox palette has the tag (kinds 1-7), else the
//!     scenario's own palette entry (kinds 8-12, index = the placement's palette index); -1 when
//!     the variant has none (alive scenery with quota -1 exists in 61 shipped records).
//!
//! The editor shows every managed scenario slot as an editor object (datum `scenario_datum`),
//! drawn from the scnr placement until a record places it elsewhere.

use glam::Vec3;

use super::cache::H3Cache;
use super::mvar::{H3Variant, H3VariantObject};
use super::objects::{PALETTE_ELEM, PLACEMENT_TABLES};
use super::palette::mp_defaults;
use crate::h4::cache::ByteRead;

/// Editor datum of scenario slot `s`: `SCENARIO_DATUM_BASE + s` (a Forge record's is 0xD000_0000 +
/// its record index, a fresh placement's 0xF000_0000 +).
pub const SCENARIO_DATUM_BASE: u32 = 0xD400_0000;
#[inline] pub fn scenario_datum(slot: usize) -> u32 { SCENARIO_DATUM_BASE + slot as u32 }
/// Editor datum of a machine / control / effect of the map: `| class << 16 | index`. #h3-fixed
pub const FIXED_DATUM_BASE: u32 = 0xD500_0000;
#[inline] pub fn is_scenario_datum(d: u32) -> bool { d & 0xFFFF_F000 == SCENARIO_DATUM_BASE || d & 0xFFF0_0000 == FIXED_DATUM_BASE }
#[inline] pub fn scenario_slot(d: u32) -> usize { (d & 0xFFF) as usize }

/// Slot flag bits of `s_variant_object_datum` (module doc).
pub const SLOT_USED: u16 = 0x01;
pub const SLOT_EDITED: u16 = 0x02;
pub const SLOT_SCENARIO: u16 = 0x08;
pub const SLOT_DELETED: u16 = 0x20;
/// `(flags & 0x60) != 0`: sub_1800BA3F0 does not count the scenario object toward its quota.
pub const SLOT_DEAD_MASK: u16 = 0x60;

/// (multiplayer object type, scnr placement class) in slot order.
pub const SCENARIO_CLASSES: [(u8, [u8; 4]); 5] = [(1, *b"vehi"), (2, *b"weap"), (3, *b"eqip"), (6, *b"scen"), (10, *b"bloc")];

/// Classes only a removal needs listed (mvar.rs `H3ExtraClass`): machines, controls, sounds, effect scenery.
/// The game asks the variant about every placement of all 14 classes (0x180378DC0, 0x18037915C).
pub const FIXED_CLASSES: [(u8, [u8; 4]); 4] = [(7, *b"mach"), (8, *b"ctrl"), (9, *b"ssce"), (13, *b"efsc")];
/// Placement flags the game does not create an object for (0x180378DC0, 0x18037915C).
pub const NOT_CREATED: u32 = 0x81;

/// One of the map's own objects a variant can remove but not move: Forge does not manage it, because
/// its definition has no multiplayer block or its class is not in the slot table. #h3-fixed
#[derive(Clone, Debug)]
pub struct FixedSlot {
    pub datum: u32,
    pub object_type: u8,
    pub class: [u8; 4],
    pub index: usize,
    /// Its slot, for the five registered classes; None = its class has to be added to the table.
    pub slot: Option<usize>,
    /// Placements of its class.
    pub count: usize,
    pub tag: usize,
    pub pos: [f32; 3],
    pub rot: [f32; 3],
    /// The size the map places it at (1 = its own).
    pub scale: f32,
}

/// The size stored in a placement element: 0 (or nonsense) = 1.
fn placement_scale(s: f32) -> f32 { if s > 0.0 && s.is_finite() { s } else { 1.0 } }

impl FixedSlot {
    pub fn pose(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let (f, u) = crate::h4::objects::euler_to_basis(self.rot);
        (self.pos, f.to_array(), u.to_array())
    }
}

/// Is a placement of this class with these flags and definition a `FixedSlot`?
pub fn is_fixed(c: &H3Cache, class: [u8; 4], tag: usize, flags: u32) -> bool {
    if flags & (NOT_CREATED | super::objects::PLACEMENT_NEVER_PLACED) != 0 { return false; }
    FIXED_CLASSES.iter().any(|k| k.1 == class) || SCENARIO_CLASSES.iter().any(|k| k.1 == class) && mp_defaults(c, tag).is_none()
}

/// The record that says "do not create this": what the game leaves for an object a variant deleted
/// (0x18037915C sets 0x29). Without the deleted flag it says nothing.
pub fn blank_record(slot: usize) -> H3VariantObject {
    H3VariantObject {
        slot, flags: SLOT_USED | SLOT_SCENARIO, quota: -1, parent: None, placed: false,
        pos: [0.0; 3], fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pos_q: [0; 3], up_is_global: true, up_q: 0, angle_q: 0, boundary_q: [0; 4],
        object_type: 0, mp_flags: 0, game_engine_flags: 0, shared_storage: 0, spawn_time: 0, team: 0, boundary_shape: 0, boundary: [0.0; 4],
    }
}

/// Offset of the `Multiplayer Data` block (its `Symmetric Placement` u32) in each class's scnr
/// placement element (Halo3MCC scnr.xml): u32 symmetric @0, u16 game engine flags @4, u16 team @6,
/// i8 spawn order @8, i16 spawn time @0xC.
fn mp_base(class: [u8; 4]) -> usize {
    match &class { b"scen" => 0x80, b"vehi" | b"weap" => 0x74, b"eqip" => 0x58, _ => 0x7C }
}

/// The scenario placement's own multiplayer data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlacementMp {
    /// 0 ignore, 1 symmetric, 2 asymmetric.
    pub symmetric: u32,
    pub engine_flags: u16,
    /// 0 red .. 7 pink, 8 neutral.
    pub team: u16,
    pub spawn_order: u8,
    pub spawn_time: i16,
}

/// One scnr placement of a variant-registered class.
#[derive(Clone, Debug)]
pub struct ScenarioSlot {
    pub slot: usize,
    pub class: [u8; 4],
    /// Index in its class's placement block.
    pub index: usize,
    pub palette_index: i16,
    /// The placement's object definition (obje) tag.
    pub palette_tag: Option<usize>,
    /// The object name from the scnr names block, or empty.
    pub name: String,
    pub pos: [f32; 3],
    /// yaw, pitch, roll radians as stored.
    pub rot: [f32; 3],
    pub scale: f32,
    pub placement_flags: u32,
    /// The definition has a `Multiplayer Object` block: the engine gives it a datum.
    pub managed: bool,
    pub mp: PlacementMp,
}

impl ScenarioSlot {
    pub fn class_str(&self) -> String { String::from_utf8_lossy(&self.class).into_owned() }

    /// The scenario's own pose of the object: position, forward, up.
    pub fn pose(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let (f, u) = crate::h4::objects::euler_to_basis(self.rot);
        (self.pos, f.to_array(), u.to_array())
    }

    /// The record this object would carry if the player placed it elsewhere (`base`: the slot's
    /// current record, which supplies flags / quota / parent): placed, flagged EDITED, with the
    /// multiplayer properties the engine initialises a datum with (sub_1800BD5AC) from the
    /// definition's multiplayer block and this placement's own multiplayer data. The pose is the
    /// scenario's, quantised against `bounds`. INFERRED where the runtime struct is not a copy of
    /// the tag: type, boundary shape and the symmetry bits are exact on every shipped moved record
    /// (`gate`), team / engine flags / spawn time agree on the share the module tests state.
    pub fn promoted(&self, c: &H3Cache, base: &H3VariantObject, bounds: [f32; 6]) -> H3VariantObject {
        let mp = self.palette_tag.and_then(|t| mp_defaults(c, t)).unwrap_or_default();
        let mut o = base.clone();
        o.placed = true;
        o.flags |= SLOT_EDITED;
        o.object_type = mp.object_type;
        // the placement's engine flags, else the definition's, else every engine (a zero is "unset"
        // at both levels: measured on 15 441 shipped moved records)
        o.game_engine_flags = if self.mp.engine_flags != 0 { self.mp.engine_flags } else if mp.engine_flags != 0 { mp.engine_flags } else { 0x3FF };
        // sub_1800BD5AC: both symmetry bits, minus the one the placement's symmetric placement excludes
        o.mp_flags = 0x0C & match self.mp.symmetric { 1 => !0x08u8, 2 => !0x04u8, _ => 0xFF };
        o.shared_storage = if o.object_type >= 12 { self.mp.spawn_order } else { 0 };
        let t = if self.mp.spawn_time != 0 { self.mp.spawn_time } else { mp.spawn_time };
        o.spawn_time = if (0..=0xFE).contains(&t) { t as u8 } else { 0 };
        o.team = self.mp.team.min(8) as u8;
        let (pos, fwd, up) = self.pose();
        o.set_pose(pos, Vec3::from(fwd), Vec3::from(up), bounds);
        o.set_boundary(mp.boundary_shape, mp.boundary);
        o
    }
}

/// Every scnr placement of the five registered classes, in slot order.
#[derive(Clone, Debug, Default)]
pub struct ScenarioLayout {
    pub slots: Vec<ScenarioSlot>,
    /// `object_type_start_index` this layout implies (-1 for a type that is not registered).
    pub type_start: [i16; super::mvar::H3_OBJECT_TYPES],
    pub fixed: Vec<FixedSlot>,
}

impl ScenarioLayout {
    pub fn len(&self) -> usize { self.slots.len() }
    pub fn get(&self, slot: usize) -> Option<&ScenarioSlot> { self.slots.get(slot) }
}

/// The scenario's slot layout (module doc). Empty when the cache has no scenario.
pub fn scenario_layout(c: &H3Cache) -> ScenarioLayout {
    let mut out = ScenarioLayout { slots: Vec::new(), type_start: [-1; super::mvar::H3_OBJECT_TYPES], fixed: Vec::new() };
    let Some(&scnr) = c.find_tags(b"scnr").first() else { return out };
    let Some(sm) = c.tag_meta(scnr) else { return out };
    let d = c.data();
    let names = c.block(sm + super::objects::OFF_SCNR_OBJECT_NAMES);
    for (otype, class) in SCENARIO_CLASSES {
        let Some(t) = PLACEMENT_TABLES.iter().find(|t| t.class == class) else { continue };
        let (np, po) = c.block(sm + t.placements).unwrap_or((0, 0));
        let pal = c.block(sm + t.palette);
        if np > 0x40000 { continue; }
        out.type_start[otype as usize] = out.slots.len() as i16;
        for i in 0..np {
            let e = po + i * t.stride;
            let pi = d.i16_at(e);
            let palette_tag = match pal {
                Some((npal, palo)) if pi >= 0 && (pi as usize) < npal => c.tag_ref(palo + pi as usize * PALETTE_ELEM).map(|(_, tag)| tag),
                _ => None,
            };
            let ni = d.i16_at(e + 2);
            let name = match names {
                Some((nn, no)) if ni >= 0 && (ni as usize) < nn => c.sid(d.u32_at(no + ni as usize * super::objects::OBJECT_NAME_ELEM)),
                _ => String::new(),
            };
            let m = e + mp_base(class);
            let mut scale = d.f32_at(e + 0x20);
            if !(scale > 0.0) || !scale.is_finite() { scale = 1.0; }
            out.slots.push(ScenarioSlot {
                slot: out.slots.len(), class, index: i, palette_index: pi, palette_tag, name,
                pos: [d.f32_at(e + 8), d.f32_at(e + 12), d.f32_at(e + 16)],
                rot: [d.f32_at(e + 0x14), d.f32_at(e + 0x18), d.f32_at(e + 0x1C)],
                scale, placement_flags: d.u32_at(e + 4),
                managed: palette_tag.map_or(false, |t| editor_owns(c, class, t)),
                mp: PlacementMp { symmetric: d.u32_at(m), engine_flags: d.u16_at(m + 4), team: d.u16_at(m + 6), spawn_order: d.u8_at(m + 8), spawn_time: d.i16_at(m + 0xC) },
            });
        }
        let first = out.type_start[otype as usize] as usize;
        for s in &out.slots[first..] {
            let Some(tag) = s.palette_tag.filter(|&t| !s.managed && is_fixed(c, class, t, s.placement_flags)) else { continue };
            out.fixed.push(FixedSlot { datum: scenario_datum(s.slot), object_type: otype, class, index: s.index, slot: Some(s.slot), count: np, tag, pos: s.pos, rot: s.rot, scale: placement_scale(d.f32_at(po + s.index * t.stride + 0x20)) });
        }
    }
    for (object_type, class) in FIXED_CLASSES {
        let Some(t) = PLACEMENT_TABLES.iter().find(|t| t.class == class) else { continue };
        let (Some((count, po)), Some((npal, palo))) = (c.block(sm + t.placements), c.block(sm + t.palette)) else { continue };
        if count > super::mvar::H3_SLOTS { continue; }
        for index in 0..count {
            let e = po + index * t.stride;
            let pi = d.i16_at(e);
            if pi < 0 || pi as usize >= npal { continue; }
            let Some((_, tag)) = c.tag_ref(palo + pi as usize * PALETTE_ELEM) else { continue };
            if !is_fixed(c, class, tag, d.u32_at(e + 4)) { continue; }
            out.fixed.push(FixedSlot { datum: FIXED_DATUM_BASE | (object_type as u32) << 16 | index as u32, object_type, class, index, slot: None, count, tag,
                pos: [d.f32_at(e + 8), d.f32_at(e + 12), d.f32_at(e + 16)], rot: [d.f32_at(e + 0x14), d.f32_at(e + 0x18), d.f32_at(e + 0x1C)], scale: placement_scale(d.f32_at(e + 0x20)) });
        }
    }
    out
}

/// Does the editor hold this scnr placement (so the static scenery must not draw it)? It is one of
/// the five registered classes and its definition has a multiplayer block (the same test
/// `scenario_layout` stamps `managed` with). The GUI build leaves exactly these out when the
/// variant's scenario slots are editable.
pub fn editor_owns(c: &H3Cache, class: [u8; 4], palette_tag: usize) -> bool {
    SCENARIO_CLASSES.iter().any(|&(_, cl)| cl == class) && mp_defaults(c, palette_tag).is_some()
}

/// Can the editor own this variant's scenario slots? The variant registers some, the scnr layout is
/// exactly that many, and the stored start indices are the layout's. False for a game `default_*`
/// variant (it registers none) and for any cache the reader does not understand: those keep their
/// objects as static scenery.
pub fn is_editable(v: &H3Variant, layout: &ScenarioLayout) -> bool {
    v.num_scenario_objects > 0
        && layout.len() == v.num_scenario_objects as usize
        && SCENARIO_CLASSES.iter().all(|&(t, _)| v.type_start[t as usize] == layout.type_start[t as usize])
}

/// A slot of the layout that is an editor object: it has a datum in the engine.
pub fn editor_slots<'a>(v: &'a H3Variant, layout: &'a ScenarioLayout) -> impl Iterator<Item = (&'a H3VariantObject, &'a ScenarioSlot)> + 'a {
    v.objects.iter().filter_map(move |r| layout.get(r.slot).filter(|s| s.managed).map(|s| (r, s)))
}

/// The record `rec` would be without its edits: not deleted, not edited (no placement of its own).
/// An untouched scenario record comes back unchanged.
pub fn pristine(rec: &H3VariantObject) -> H3VariantObject {
    if !rec.placed && rec.flags & SLOT_DELETED == 0 { return rec.clone(); }
    H3VariantObject {
        slot: rec.slot, flags: rec.flags & !(SLOT_EDITED | SLOT_DELETED), quota: rec.quota, parent: rec.parent, placed: false,
        pos: [0.0; 3], fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pos_q: [0; 3], up_is_global: true, up_q: 0, angle_q: 0, boundary_q: [0; 4],
        object_type: 0, mp_flags: 0, game_engine_flags: 0, shared_storage: 0, spawn_time: 0, team: 0, boundary_shape: 0, boundary: [0.0; 4],
    }
}

/// A blank canvas from `template`: the same variant with the scenario slots as the scenario made
/// them (nothing deleted, nothing moved) and none of the template author's own Forge objects.
pub fn canvas_of(template: &H3Variant) -> H3Variant {
    let nso = template.num_scenario_objects as usize;
    let mut v = template.clone();
    v.objects = template.objects.iter().filter(|o| o.slot < nso).map(pristine).collect();
    v.extras.clear();
    v
}

/// A shipped `.mvar` of map `map_id` to start from, searching the game's variant folders plus
/// `extra_dir`. A variant that registers the map's scenario slots (`num_scenario_objects > 0`) is
/// the canvas that lets the base map's objects be edited; the game's empty `default_*` variants
/// (an 880-byte file with no slots, the smallest of a map's variants) register none and are only a
/// fallback. Among equals the smallest file wins: any of them is the same canvas.
pub fn find_template(map_id: u32, extra_dir: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    let mut dirs = crate::mapcat::h3_variant_dirs();
    if let Some(d) = extra_dir { dirs.push(d.to_path_buf()); }
    let mut cands: Vec<(u64, std::path::PathBuf)> = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map_or(true, |x| !x.eq_ignore_ascii_case("mvar")) { continue; }
            // the cheap read: the content header alone says which map a variant targets
            if super::mvar::read_h3_map_id(&p) != Some(map_id) { continue; }
            cands.push((e.metadata().map(|m| m.len()).unwrap_or(u64::MAX), p));
        }
    }
    cands.sort();
    let mut fallback: Option<std::path::PathBuf> = None;
    for (_, p) in cands {
        let Ok(v) = super::mvar::parse_h3_variant(&p) else { continue };
        if v.num_scenario_objects > 0 { return Some(p); }
        fallback.get_or_insert(p);
    }
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::edit::{build_h3_save_list, counts_toward_quota, forge_cost, forge_slots_used, placement_refusal, variant_to_editor, H3LiveMeta, H3_MARKER_TAG};
    use super::super::mvar::{parse_h3_variant, read_h3_map_id, shipped_variants, H3_SLOTS};
    use super::super::palette::{palette, H3PaletteItem};
    use crate::objinfo::ObjectInfo;
    use std::collections::{BTreeMap, HashMap};

    /// Every installed Halo 3 map that has shipped variants: (map stem, cache, palette, variants).
    /// Returns how many maps it visited so a gate can say whether it ran at all.
    fn each_map(mut f: impl FnMut(&str, &H3Cache, &[H3PaletteItem], &[(std::path::PathBuf, H3Variant)])) -> usize {
        let cands: Vec<crate::mapcat::MapCandidate> = crate::mapcat::enumerate().into_iter().filter(|c| c.game == crate::mapcat::Game::Halo3).collect();
        let mut by_map: HashMap<u32, Vec<(std::path::PathBuf, H3Variant)>> = HashMap::new();
        for file in shipped_variants() {
            if let Some(id) = read_h3_map_id(&file) { if let Ok(v) = parse_h3_variant(&file) { by_map.entry(id).or_default().push((file, v)); } }
        }
        let mut seen = std::collections::HashSet::new();
        let mut n = 0;
        for c in &cands {
            let Some(id) = c.map_id else { continue };
            let Some(vs) = by_map.get(&id) else { continue };
            if !seen.insert(id) { continue; }
            let Ok(cache) = H3Cache::open(&c.path) else { continue };
            let items = palette(&cache);
            f(&c.stem, &cache, &items, vs);
            n += 1;
        }
        n
    }

    /// What the game asks before it creates placement `index` of class `t` (can_place_scenario_object
    /// 0x1800BA27C behind is_valid 0x1800B7D68), read from a file's bytes as stored.
    fn game_creates(c: &H3Cache, v: &H3Variant, t: usize, index: usize) -> bool {
        let sm = c.tag_meta(c.find_tags(b"scnr")[0]).unwrap();
        let mut total = 0;
        for (t, class) in [(1usize, b"vehi"), (2, b"weap"), (3, b"eqip"), (6, b"scen"), (7, b"mach"), (8, b"ctrl"), (9, b"ssce"), (10, b"bloc"), (13, b"efsc")] {
            let n = c.block(sm + PLACEMENT_TABLES.iter().find(|p| &p.class == class).unwrap().placements).map_or(0, |b| b.0);
            if n == 0 || v.type_start[t] < 0 { continue; }
            assert_eq!(v.type_start[t] as usize, total, "the game would refuse this variant");
            total += n;
        }
        assert_eq!(total, v.num_scenario_objects as usize, "the game would refuse this variant");
        if v.type_start[t] < 0 { return true; }
        v.objects.iter().find(|o| o.slot == v.type_start[t] as usize + index).map_or(true, |o| o.flags & 0x3FF == 0 || o.flags & 4 != 0 || o.flags & 0x20 == 0)
    }

    fn stored(file: &[u8]) -> H3Variant {
        let i = (0..file.len()).find(|&i| &file[i..i + 4] == b"mvar").unwrap();
        let n = u32::from_be_bytes(file[i + 4..i + 8].try_into().unwrap()) as usize;
        super::super::mvar::parse_h3_payload_as_stored(&file[i + 12..i + n]).unwrap()
    }

    /// Every part of the map Forge does not manage can be deleted, on every map: the game is told so for
    /// exactly those, nothing else in the file changes, and undoing the delete gives the old file back.
    #[test]
    fn deleting_fixed_map_objects_reaches_the_game_and_nothing_else() {
        let (mut plain, mut listed, mut refused) = (0usize, 0usize, 0usize);
        let n = each_map(|stem, c, items, vs| {
            let layout = scenario_layout(c);
            let sm = c.tag_meta(c.find_tags(b"scnr")[0]).unwrap();
            // the class numbers are the game's own: each placement's identifier holds its object type
            for f in &layout.fixed {
                let t = PLACEMENT_TABLES.iter().find(|t| t.class == f.class).unwrap();
                let e = c.block(sm + t.placements).unwrap().1 + f.index * t.stride;
                assert_eq!(c.data().u8_at(e + 0x3E), f.object_type, "{stem} {}", f.index);
            }
            let Some((path, v)) = vs.iter().filter(|(_, v)| is_editable(v, &layout)).min_by_key(|(_, v)| v.objects.len()) else { return };
            let data = crate::mvar::read_expanded(path).unwrap();
            let set = variant_to_editor(c, items, v);
            let metas = live_metas(&set);
            let is_fixed = |d: u32| layout.fixed.iter().any(|f| f.datum == d);
            assert_eq!(set.objects.iter().filter(|o| is_fixed(o.datum)).count(), layout.fixed.len(), "{stem}");
            let save = |v: &H3Variant, set: &super::super::edit::H3EditorSet, live: &[ObjectInfo]| {
                let (v2, list, r) = build_h3_save_list(v, items, &set.src, live, &[], &set.kept, &set.scn, &metas, false);
                (super::super::mvar::rebuild_h3_file(&data, &v2, &list, None).unwrap(), r)
            };
            let parse = |b: &[u8]| { let i = (0..b.len()).find(|&i| &b[i..i + 4] == b"mvar").unwrap(); let n = u32::from_be_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize; super::super::mvar::parse_h3_payload(&b[i + 12..i + n]).unwrap() };
            // each is drawn exactly where and as large as the map's own drawing had it
            let placements = super::super::objects::load_placements(c);
            for f in &layout.fixed {
                let o = set.objects.iter().find(|o| o.datum == f.datum).unwrap();
                let scale = set.scn.iter().find(|e| e.datum == f.datum).unwrap().fixed.unwrap().scale;
                let m = crate::scene::object_matrix(o) * glam::Mat4::from_scale(glam::Vec3::splat(scale));
                assert!(placements.iter().any(|p| p.palette_tag == f.tag && p.pos == f.pos && super::super::objects::placement_matrix(p).abs_diff_eq(m, 2e-3)), "{stem} {} {}", c.tag_name(f.tag), f.index);
            }
            // all at once, then every third
            for step in [1usize, 3] {
                let gone: Vec<u32> = layout.fixed.iter().step_by(step).map(|f| f.datum).collect();
                let live: Vec<ObjectInfo> = set.objects.iter().filter(|o| !gone.contains(&o.datum)).cloned().collect();
                let (file, r) = save(v, &set, &live);
                let raw = stored(&file);
                let left: Vec<_> = layout.fixed.iter().filter(|f| gone.contains(&f.datum) && game_creates(c, &raw, f.object_type as usize, f.index)).collect();
                assert_eq!(left.len(), r.not_removed, "{stem}");
                assert!(left.iter().all(|f| f.slot.is_none()));
                for f in layout.fixed.iter().filter(|f| !gone.contains(&f.datum)) { assert!(game_creates(c, &raw, f.object_type as usize, f.index), "{stem}: {} {} was not deleted", f.object_type, f.index); }
                let before = stored(&data);
                for s in layout.slots.iter().filter(|s| s.managed) {
                    let t = SCENARIO_CLASSES.iter().find(|k| k.1 == s.class).unwrap().0 as usize;
                    assert_eq!(game_creates(c, &raw, t, s.index), game_creates(c, &before, t, s.index), "{stem} slot {}", s.slot);
                }
                refused += left.len();
                if step == 1 && !left.is_empty() { eprintln!("FIXED {stem}: {} cannot be deleted together with the rest", left.len()); }
                plain += gone.iter().filter(|d| **d < FIXED_DATUM_BASE).count();
                listed += gone.len() - left.len() - gone.iter().filter(|d| **d < FIXED_DATUM_BASE).count();
                // Forge's own records ride through, and the reload shows the same objects
                let back = parse(&file);
                assert_eq!(back.placed().cloned().collect::<Vec<_>>(), v.placed().cloned().collect::<Vec<_>>(), "{stem}");
                let set2 = variant_to_editor(c, items, &back);
                assert_eq!(set2.objects.len(), live.len() + left.len(), "{stem}");
                assert_eq!(super::super::mvar::rebuild_h3_file(&file, &back, &back.objects, None).unwrap(), file, "{stem}: re-encode");
                // undo after the save
                // (a save keeps the editor's ids: only the map objects' records are read again)
                let resynced = super::super::edit::H3EditorSet { scn: set2.scn, src: set.src.clone(), kept: set.kept.clone(), ..Default::default() };
                let (undone, r) = save(&back, &resynced, &set.objects);
                assert_eq!(r.not_removed, 0);
                if undone != data {
                    let (a, b) = (stored(&data), stored(&undone));
                    let gone: Vec<_> = a.objects.iter().filter(|o| !b.objects.contains(o)).map(|o| (o.slot, o.flags, o.quota, o.placed)).collect();
                    let new: Vec<_> = b.objects.iter().filter(|o| !a.objects.contains(o)).map(|o| (o.slot, o.flags, o.quota, o.placed)).collect();
                    eprintln!("UNDO {stem} gone {gone:?} new {new:?} nvo {} {} quotas same {}", a.num_variant_objects, b.num_variant_objects, a.quotas == b.quotas);
                }
                assert!(undone == data, "{stem}: undoing the deletes does not give the old file back");
            }
        });
        eprintln!("FIXED {n} maps: {plain} in a slot of their own, {listed} by listing their class, {refused} refused for lack of room");
        if n > 0 { assert!(plain > 1000 && listed > 100); }
    }

    /// Which objects carry a restricted game mode mask on the shipped variants, by tag; how the mask and
    /// the symmetry pair combine; and how many of the map's fixed parts a palette row could place again.
    #[test]
    #[ignore]
    fn engine_mask_probe() {
        let mut by: std::collections::BTreeMap<(u16, String), usize> = Default::default();
        let mut sym: std::collections::BTreeMap<(u8, bool), usize> = Default::default();
        each_map(|stem, c, items, vs| {
            for (_, v) in vs {
                for o in v.placed() {
                    *sym.entry((o.mp_flags & 0x0C, o.game_engine_flags & 0x3FF == 0)).or_default() += 1;
                    let m = o.game_engine_flags;
                    if m & 0x3FF == 0x3FF || m.count_ones() > 3 { continue; }
                    let Some(t) = v.quota_of(o).and_then(|q| super::super::mvar::quota_tag(c, q)) else { continue };
                    *by.entry((m, c.tag_name(t).rsplit('\\').next().unwrap_or("").to_string())).or_default() += 1;
                }
            }
            let l = scenario_layout(c);
            let mut cls: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
            for f in &l.fixed { let e = cls.entry(String::from_utf8_lossy(&f.class).into_owned()).or_default(); e.0 += 1; e.1 += items.iter().any(|i| i.tag == f.tag) as usize; }
            eprintln!("MOVABLE {stem} {cls:?}");
        });
        for (k, n) in &by { if *n >= 3 { eprintln!("MASK {:#05x} {:<40} {n}", k.0, k.1); } }
        eprintln!("SYM {sym:?}");
    }

    /// A placement of palette row `row` at a pose, as the editor adds one.
    fn placement(items: &[super::super::palette::H3PaletteItem], row: usize, datum: u32, pose: ([f32; 3], [f32; 3], [f32; 3]), metas: &mut HashMap<u32, H3LiveMeta>, tune: impl Fn(&mut crate::ObjMeta)) -> ObjectInfo {
        let mut om = super::super::app::obj_meta_from_h3(&super::super::edit::new_placement_meta(&items[row]), pose.0);
        tune(&mut om);
        metas.insert(datum, super::super::app::live_meta_of(&om, om.team, Some(row)));
        ObjectInfo { datum, type_sig: 0, sig0: 0, sig1: 0, pos: pose.0, health: 1.0, shield: 1.0, mode_tag: 1, fwd: pose.1, up: pose.2, attached: [0; 8], primary_tag: super::super::edit::h3_tag(items[row].tag), variant_name_sid: 0 }
    }

    /// Moving a fixed part of the map: the game no longer makes the original and makes one of the same
    /// object where it was put. One of every kind on every map. #h3-fixed-move
    #[test]
    fn a_moved_fixed_part_is_removed_and_placed_again() {
        let mut kinds = 0;
        let n = each_map(|stem, c, items, vs| {
            let layout = scenario_layout(c);
            let Some((path, v)) = vs.iter().filter(|(_, v)| is_editable(v, &layout)).min_by_key(|(_, v)| v.objects.len()) else { return };
            let v = canvas_of(v);
            let set = variant_to_editor(c, items, &v);
            let mut metas = live_metas(&set);
            let mut seen = std::collections::HashSet::new();
            let moved: Vec<(&FixedSlot, usize)> = layout.fixed.iter().filter(|f| seen.insert(f.tag)).filter_map(|f| Some((f, items.iter().position(|i| i.tag == f.tag)?))).take(40).collect();
            let mut live: Vec<ObjectInfo> = set.objects.iter().filter(|o| !moved.iter().any(|m| m.0.datum == o.datum)).cloned().collect();
            for (k, (f, row)) in moved.iter().enumerate() {
                let (mut p, fwd, up) = f.pose();
                for a in 0..3 { p[a] = (p[a] + 1.0).clamp(v.bounds[2 * a], v.bounds[2 * a + 1]); }
                live.push(placement(items, *row, 0xD200_0000 + k as u32, (p, fwd, up), &mut metas, |_| {}));
            }
            let (v2, list, r) = build_h3_save_list(&v, items, &set.src, &live, &[], &set.kept, &set.scn, &metas, false);
            assert_eq!((r.unsaveable, r.over_slot_cap), (0, 0), "{stem}");
            let raw = stored(&super::super::mvar::rebuild_h3_file(&crate::mvar::read_expanded(path).unwrap(), &v2, &list, None).unwrap());
            let left = moved.iter().filter(|m| game_creates(c, &raw, m.0.object_type as usize, m.0.index)).count();
            assert_eq!(left, r.not_removed, "{stem}");
            for (f, _) in &moved {
                let near = raw.placed().filter(|o| raw.quota_of(o).and_then(|q| super::super::mvar::quota_tag(c, q)) == Some(f.tag))
                    .any(|o| (0..3).all(|a| (o.pos[a] - (f.pos[a] + 1.0).clamp(v.bounds[2 * a], v.bounds[2 * a + 1])).abs() < 0.05));
                assert!(near, "{stem}: no copy of {}", c.tag_name(f.tag));
            }
            kinds += moved.len();
        });
        eprintln!("FIXED moved {kinds} kinds on {n} maps");
        if n > 0 { assert!(kinds > 100); }
    }

    /// Writes the game mode trial for Last Resort (HMS_H3_TRIAL_OUT=<new file>).
    #[test]
    #[ignore]
    fn write_game_mode_trial() {
        let out = std::path::PathBuf::from(std::env::var("HMS_H3_TRIAL_OUT").expect("HMS_H3_TRIAL_OUT"));
        assert!(!out.exists(), "{} exists", out.display());
        each_map(|stem, c, items, _| {
            if stem != "zanzibar" { return; }
            let id = crate::mapcat::enumerate().into_iter().find(|m| m.stem == stem && m.game == crate::mapcat::Game::Halo3).unwrap().map_id.unwrap();
            let path = find_template(id, None).unwrap();
            let v = canvas_of(&parse_h3_variant(&path).unwrap());
            let set = variant_to_editor(c, items, &v);
            let mut metas = live_metas(&set);
            let short = |d: u32| set.meta.get(&d).map_or("", |m| m.name.rsplit('\\').next().unwrap_or(""));
            let mut spots: Vec<&ObjectInfo> = Vec::new();
            for o in set.objects.iter().filter(|o| matches!(short(o.datum), "slayer_initial_spawn_point" | "ctf_initial_spawn_point")) {
                if spots.iter().all(|s| (0..3).map(|k| (s.pos[k] - o.pos[k]).powi(2)).sum::<f32>() > 36.0) { spots.push(o); }
            }
            for w in ["wheel", "coil", "barrel", "crate", "cone", "gate"] { eprintln!("ROWS {w}: {:?}", items.iter().filter(|i| i.name.contains(w)).map(|i| &i.name).collect::<Vec<_>>()); }
            eprintln!("FIXEDNAMES {:?}", layout_names(c));
            assert!(!spots.is_empty(), "no initial spawns");
            let row = |n: &str| items.iter().position(|i| i.name == n || i.name.split(" [").next() == Some(n)).unwrap_or_else(|| panic!("no {n}"));
            let wheel = scenario_layout(c).fixed.into_iter().find(|f| c.tag_name(f.tag).ends_with("big_wheel")).expect("big_wheel");
            let anchor = set.anchors.iter().find(|a| a.datum == Some(wheel.datum)).expect("the wheel is a parent");
            assert!(anchor.moves);
            let mut live: Vec<ObjectInfo> = set.objects.clone();
            let mut next = 0xD200_0000u32;
            let mut add = |row: usize, pose, tune: &dyn Fn(&mut crate::ObjMeta), metas: &mut HashMap<u32, H3LiveMeta>| { live.push(placement(items, row, next, pose, metas, tune)); next += 1; next - 1 };
            // the axle is the thin side of the wheel
            let g = super::super::scene::decode_object_geom(c, wheel.tag, None).unwrap();
            let size = g.max - g.min;
            let at = super::super::link::Pose::of(set.objects.iter().find(|o| o.datum == wheel.datum).unwrap());
            let (axes, k) = ([at.fwd, at.up.cross(at.fwd), at.up], (0..3).min_by(|a, b| size[*a].total_cmp(&size[*b])).unwrap());
            let rim = axes[(k + 1) % 3] * size[(k + 1) % 3] * 0.5;
            eprintln!("WHEEL size {size:.2?} centre {:.2?} axle {:?} at {:.1?}", (g.max + g.min) * 0.5, axes[k], at.pos);
            for (what, off) in [("big_wheel", axes[k] * (size[k] + 0.6)), ("big_wheel", axes[k] * -(size[k] + 0.6)), ("fusion_coil", rim * 1.3), ("fusion_coil", rim * -1.3)] {
                let pose = super::super::link::Pose { pos: at.pos + off, ..at };
                let l = super::super::link::H3Link::new(anchor, at, &pose, true);
                assert!(super::super::link::fits(&l.rel, v.bounds));
                let d = add(row(what), (pose.pos.into(), pose.fwd.into(), pose.up.into()), &|_| {}, &mut metas);
                metas.get_mut(&d).unwrap().link = Some(Some(l));
            }
            for s in &spots {
                let (f, r) = (glam::Vec3::from(s.fwd), glam::Vec3::from(s.fwd).cross(glam::Vec3::Z));
                let at = |side: f32| ((glam::Vec3::from(s.pos) + f * 2.5 + r * side + glam::Vec3::Z * 0.5).to_array(), [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
                let fixed = super::super::edit::MP_FIXED;
                add(row("fusion_coil"), at(-1.0), &|m| { m.h3_engine = 2; m.placement |= fixed; }, &mut metas);
                add(row("warthog"), at(3.5), &|m| m.h3_engine = 1, &mut metas);
                add(row("rocket_launcher"), at(0.0), &|m| { m.placement = m.placement & !0x0C | fixed; }, &mut metas);
            }
            let (v2, list, r) = build_h3_save_list(&v, items, &set.src, &live, &[], &set.kept, &set.scn, &metas, false);
            assert_eq!((r.unsaveable, r.over_slot_cap, r.not_removed), (0, 0, 0));
            let ed = super::super::mvar::H3HeaderEdits { name: Some("Game Modes Test".into()), description: Some("Slayer: coils. CTF: Warthogs. Rockets only in Forge. Three wheels turning.".into()), author: Some("HMS".into()) };
            super::super::mvar::save_h3_variant(&path, &out, &v2, &list, Some(&ed)).unwrap();
            let back = parse_h3_variant(&out).unwrap();
            for o in back.placed().filter(|o| o.slot >= back.num_scenario_objects as usize) {
                eprintln!("TRIAL {} at {:.1?} modes {:#05x} symmetry {:#x}", c.tag_name(super::super::mvar::quota_tag(c, back.quota_of(o).unwrap()).unwrap()).rsplit('\\').next().unwrap(), o.pos, o.game_engine_flags, o.mp_flags & 0xC);
            }
        });
    }

    /// Writes the Sandbox trial (HMS_H3_TRIAL_OUT=<new file>): every built-in sound removed, and at three
    /// spawns two rows of one piece turned 90 degrees: as Forge stores it, and relative to a map object
    /// whose own heading makes the stored byte come out right (#h3-exact-angle: 90 degrees is step 63.5).
    #[test]
    #[ignore]
    fn write_sound_and_angle_trial() {
        use super::super::link::{held_in_range, fits, H3Link, Pose};
        let out = std::path::PathBuf::from(std::env::var("HMS_H3_TRIAL_OUT").expect("HMS_H3_TRIAL_OUT"));
        assert!(!out.exists(), "{} exists", out.display());
        each_map(|stem, c, items, _| {
            if stem != "sandbox" { return; }
            let id = crate::mapcat::enumerate().into_iter().find(|m| m.stem == stem && m.game == crate::mapcat::Game::Halo3).unwrap().map_id.unwrap();
            let path = find_template(id, None).unwrap();
            let v = canvas_of(&parse_h3_variant(&path).unwrap());
            let set = variant_to_editor(c, items, &v);
            let mut metas = live_metas(&set);
            let sounds: Vec<u32> = scenario_layout(c).fixed.iter().filter(|f| &f.class == b"ssce").map(|f| f.datum).collect();
            let mut live: Vec<ObjectInfo> = set.objects.iter().filter(|o| !sounds.contains(&o.datum)).cloned().collect();
            let row = ["sand_wallx2", "wall_double", "wall_xl", "block_double", "block_huge", "wall", "bridge_large", "bridge_small"].iter()
                .find_map(|n| items.iter().position(|i| i.name == *n && i.block < 7)).unwrap_or_else(|| panic!("{:?}", items.iter().filter(|i| i.block < 7).map(|i| &i.name).collect::<Vec<_>>()));
            let g = super::super::scene::decode_object_geom(c, items[row].tag, None).unwrap();
            let size = g.max - g.min;
            eprintln!("PIECE {} size {size:.2?}", items[row].name);
            // along the piece's longer level side
            let step = size.x.max(size.y);
            let world = Pose { pos: Vec3::ZERO, fwd: Vec3::Y, up: Vec3::Z };
            let line = if size.x >= size.y { Vec3::Y } else { Vec3::X };
            let side = if size.x >= size.y { Vec3::X } else { Vec3::Y };
            let deg = |p: &Pose| { let a = |a: Vec3, b: Vec3| a.cross(b).length().atan2(a.dot(b)).to_degrees(); a(p.fwd, Vec3::Y).max(a(p.up, Vec3::Z)) };
            let stored_pose = |p: &Pose| { let mut r = blank_record(0); r.set_pose(p.pos.into(), p.fwd, p.up, v.bounds); Pose { pos: r.pos.into(), fwd: r.fwd.into(), up: r.up.into() } };
            // anything the map placed and this file leaves alone; the game reads its live pose
            let still: Vec<_> = set.anchors.iter().filter(|a| a.offered && !a.moves && matches!(&a.class, b"scen" | b"bloc") && !a.datum.map_or(false, |d| metas.get(&d).map_or(false, |m| m.link.is_some()))).collect();
            let mut spots: Vec<Vec3> = Vec::new();
            for o in set.objects.iter().filter(|o| set.meta.get(&o.datum).map_or(false, |m| m.name.contains("initial_spawn"))) {
                let p = Vec3::from(o.pos);
                if spots.len() < 3 && spots.iter().all(|s| (*s - p).length() > 8.0) { spots.push(p); }
            }
            assert!(!spots.is_empty());
            let mut next = 0xD200_0000u32;
            for s in &spots {
                for (lane, exact) in [(0.0f32, false), (1.0, true)] {
                    for k in 0..4 {
                        let pos = *s + Vec3::Z * (1.6 + lane * (size.z + 0.5)) + side * 2.0 + line * step * (k as f32 - 1.5);
                        let want = Pose { pos, ..world };
                        let d = placement(items, row, next, (want.pos.into(), want.fwd.into(), want.up.into()), &mut metas, |m: &mut crate::ObjMeta| m.placement |= super::super::edit::MP_FIXED);
                        next += 1;
                        let got = if exact {
                            let (a, l) = still.iter().map(|a| (*a, H3Link::new(a, a.rest, &want, false))).filter(|(_, l)| fits(&l.rel, v.bounds))
                                .min_by(|x, y| { let e = |(a, l): &(&super::super::link::Anchor, H3Link)| deg(&a.world(&a.rest, &stored_pose(&l.rel))); e(x).total_cmp(&e(y)) }).unwrap();
                            metas.get_mut(&d.datum).unwrap().link = Some(Some(l));
                            let w = a.world(&a.rest, &stored_pose(&l.rel));
                            eprintln!("  on {} {:.0} wu away (held would reach everyone: {})", a.name, l.rel.pos.length(), held_in_range(&l.rel));
                            assert!(deg(&w) < 0.1, "{}", deg(&w));
                            w
                        } else { stored_pose(&want) };
                        eprintln!("  {} off by {:.3} deg, {:.4} wu at {:.1?}", if exact { "attached" } else { "plain   " }, deg(&got), (got.pos - pos).length(), pos.to_array());
                        live.push(d);
                    }
                }
            }
            let (v2, list, r) = build_h3_save_list(&v, items, &set.src, &live, &[], &set.kept, &set.scn, &metas, false);
            assert_eq!((r.unsaveable, r.over_slot_cap, r.not_removed, r.out_of_bounds.len()), (0, 0, 0, 0));
            let ed = super::super::mvar::H3HeaderEdits { name: Some("Sound And Angle Test".into()), description: Some("Map sounds removed. Lower row: normal 90 degrees. Upper row: exact 90 degrees.".into()), author: Some("HMS".into()) };
            super::super::mvar::save_h3_variant(&path, &out, &v2, &list, Some(&ed)).unwrap();
            let data = crate::mvar::read_expanded(&out).unwrap();
            let raw = super::super::mvar::parse_h3_payload_as_stored(super::super::mvar::blf_h3_mvar_chunk(&data).unwrap().0).unwrap();
            let count = scenario_layout(c).fixed.iter().filter(|f| &f.class == b"ssce" && game_creates(c, &raw, 9, f.index)).count();
            assert_eq!(count, 0);
            eprintln!("TRIAL {} sounds removed; {} attached records", sounds.len(), raw.objects.iter().filter(|o| o.slot >= raw.num_scenario_objects as usize && o.flags & 0x100 != 0).count());
        });
    }

    /// Machines per map (bones, kind, speed with and without power) and the placeable objects with an
    /// animation graph: what could move when a variant places it or holds something to it.
    #[test]
    #[ignore]
    fn moving_parts_probe() {
        each_map(|stem, c, items, _| {
            let d = c.data();
            let sm = c.tag_meta(c.find_tags(b"scnr")[0]).unwrap();
            let bones = |tag: usize| -> Vec<String> {
                let Some(m) = super::super::objects::model_of(c, tag).and_then(|m| c.tag_meta(m)) else { return Vec::new() };
                let Some((n, o)) = c.block(m + 0x30) else { return Vec::new() };
                (0..n.min(64)).map(|i| format!("{}<{}", c.sid(d.u32_at(o + i * 0x60)), d.i16_at(o + i * 0x60 + 4))).collect()
            };
            let hlmt = |tag: usize| c.tag_meta(tag).and_then(|m| c.tag_ref_of(m + 0x34, b"hlmt")).and_then(|h| c.tag_meta(h));
            let jmad = |tag: usize| hlmt(tag).and_then(|h| c.tag_ref_of(h + 0x20, b"jmad"));
            let mut tags: Vec<usize> = c.find_tags(b"mach").to_vec();
            tags.sort_by_key(|t| c.tag_name(*t).to_string());
            for t in tags {
                let m = c.tag_meta(t).unwrap();
                let table = PLACEMENT_TABLES.iter().find(|p| p.class == *b"mach").unwrap();
                let (np, po) = c.block(sm + table.placements).unwrap_or((0, 0));
                let (_, pal) = c.block(sm + table.palette).unwrap_or((0, 0));
                let placed: Vec<String> = (0..np).filter(|i| c.tag_ref(pal + d.i16_at(po + i * table.stride) as usize * PALETTE_ELEM).map(|r| r.1) == Some(t))
                    .map(|i| { let e = po + i * table.stride; format!("grp {}/{} dev {:#x} pos {:.1},{:.1},{:.1}", d.i16_at(e + 0x6C), d.i16_at(e + 0x6E), d.u32_at(e + 0x70), d.f32_at(e + 8), d.f32_at(e + 12), d.f32_at(e + 16)) }).collect();
                eprintln!("MACH {stem} {} type {} speed {:.3} unpowered {:.3} listed {} bones {:?} placed {placed:?}", c.tag_name(t).rsplit('\\').next().unwrap(), d.i16_at(m + 0x190), d.f32_at(m + 0x104), d.f32_at(m + 0x10C), items.iter().any(|i| i.tag == t), bones(t));
            }
            for i in items.iter() {
                let Some(j) = jmad(i.tag) else { continue };
                let cls = c.tag_class(i.tag).unwrap_or(*b"????");
                if cls == *b"mach" || cls == *b"weap" || cls == *b"vehi" || cls == *b"eqip" { continue; }
                let Some(jm) = c.tag_meta(j) else { continue };
                // the animation list: the block whose elements start with a string id that reads as a name
                let mut names = Vec::new();
                for off in (0..0x100).step_by(4) {
                    let Some((n, o)) = c.block(jm + off) else { continue };
                    if n == 0 || n > 200 { continue; }
                    let ns: Vec<String> = (0..n.min(6)).map(|k| c.sid(d.u32_at(o + k * 0x88))).collect();
                    if ns.iter().all(|s| s.len() > 2) { names.push(format!("{off:#x}x{n}:{ns:?}")); }
                }
                eprintln!("ANIM {stem} {} {} bones {} {names:?}", String::from_utf8_lossy(&cls), i.name, bones(i.tag).len());
            }
        });
    }

    fn layout_names(c: &H3Cache) -> std::collections::BTreeSet<String> { scenario_layout(c).fixed.iter().map(|f| c.tag_name(f.tag).rsplit('\\').next().unwrap_or("").to_string()).collect() }

    /// The Last Resort trial that worked in game was built by hand; the editor's delete stores the same.
    #[test]
    fn editor_delete_matches_the_file_proven_in_game() {
        each_map(|stem, c, items, _| {
            if stem != "zanzibar" { return; }
            let id = crate::mapcat::enumerate().into_iter().find(|m| m.stem == stem && m.game == crate::mapcat::Game::Halo3).unwrap().map_id.unwrap();
            let v = canvas_of(&parse_h3_variant(&find_template(id, None).unwrap()).unwrap());
            assert!(v.extras.is_empty() && v.objects.iter().all(|o| o.flags & SLOT_DELETED == 0));
            let set = variant_to_editor(c, items, &v);
            let live: Vec<ObjectInfo> = set.objects.iter().filter(|o| !["house_gate", "zan_barricade"].contains(&set.meta[&o.datum].name.as_str())).cloned().collect();
            assert_eq!(live.len() + 2, set.objects.len());
            let (v2, _, _) = build_h3_save_list(&v, items, &set.src, &live, &[], &set.kept, &set.scn, &live_metas(&set), false);
            let x = &v2.extras[..];
            assert_eq!((x.len(), x[0].object_type, x[0].count), (1, 7, 3));
            assert!(x[0].records.len() == 2 && x[0].records.iter().all(|r| r.flags == 0x29 && r.quota == -1 && !r.placed));
            let trial = std::path::PathBuf::from(std::env::var_os("HOME").unwrap()).join("hms-h3-test/zanzibar_builtin_removed.mvar");
            if trial.is_file() {
                let t = parse_h3_variant(&trial).unwrap();
                assert_eq!(t.extras, v2.extras);
                let data = crate::mvar::read_expanded(&trial).unwrap();
                assert!(super::super::mvar::rebuild_h3_file(&data, &t, &t.objects, None).unwrap() == data);
                eprintln!("FIXED matches the trial file");
            }
        });
    }

    /// Scan: built-in placements the variant normally cannot name (no multiplayer block, or a class
    /// the slot table leaves out), per map. The game asks `can_place_scenario_object` for every class.
    #[test]
    #[ignore]
    fn unlisted_builtin_probe() {
        let n = each_map(|stem, c, _, vs| {
            let sm = c.tag_meta(c.find_tags(b"scnr")[0]).unwrap();
            let d = c.data();
            let nso = vs.iter().map(|(_, v)| v.num_scenario_objects).max().unwrap_or(0);
            let layout = scenario_layout(c);
            let plain: Vec<String> = layout.slots.iter().filter(|s| !s.managed).map(|s| format!("{}#{} {}", s.class_str(), s.index, s.palette_tag.map(|t| c.tag_name(t).rsplit('\\').next().unwrap_or("").to_string()).unwrap_or_default())).collect();
            let scaled: Vec<String> = layout.fixed.iter().filter_map(|f| {
                let t = PLACEMENT_TABLES.iter().find(|t| t.class == f.class)?;
                let k = d.f32_at(c.block(sm + t.placements)?.1 + f.index * t.stride + 0x20);
                (k > 0.0 && (k - 1.0).abs() > 1e-3).then(|| format!("{} x{k:.2}", c.tag_name(f.tag).rsplit('\\').next().unwrap_or("")))
            }).collect();
            eprintln!("SCALED {stem} {} of {}: {scaled:?}", scaled.len(), layout.fixed.len());
            eprintln!("UNL {stem} nso {nso} no-mp-block {}: {plain:?}", plain.len());
            // ssce sits between ctrl and gint in the same block-pair run
            for (ot, class, pl, pa, stride) in [(7, "mach", 0x138usize, 0x144usize, 0x88usize), (8, "ctrl", 0x168, 0x174, 0x78), (9, "ssce", 0x180, 0x18C, 0), (12, "gint", 0x198, 0x1A4, 0x84), (13, "efsc", 0x1B0, 0x1BC, 0x54)] {
                let Some((np, po)) = c.block(sm + pl) else { continue };
                let mut names: BTreeMap<String, usize> = BTreeMap::new();
                if let (Some((npal, palo)), true) = (c.block(sm + pa), stride > 0) {
                    for i in 0..np {
                        let pi = d.i16_at(po + i * stride);
                        if pi >= 0 && (pi as usize) < npal { if let Some((_, t)) = c.tag_ref(palo + pi as usize * PALETTE_ELEM) { *names.entry(c.tag_name(t).rsplit('\\').next().unwrap_or("").to_string()).or_default() += 1; } }
                    }
                }
                if np > 0 { eprintln!("UNL   type {ot} {class} x{np} {names:?}"); }
            }
        });
        eprintln!("UNL {n} maps");
    }

    fn live_metas(set: &super::super::edit::H3EditorSet) -> HashMap<u32, H3LiveMeta> {
        set.meta.iter().map(|(&d, m)| {
            let pos = set.objects.iter().find(|o| o.datum == d).map(|o| o.pos).unwrap_or_default();
            let om = super::super::app::obj_meta_from_h3(m, pos);
            (d, super::super::app::live_meta_of(&om, m.team, None))
        }).collect()
    }

    /// Scenario slot = start index + placement index, proven on the data: on every shipped variant
    /// the layout's length is `num_scenario_objects`, its start indices are the stored ones, every
    /// present slot's quota names the very object the placement at that slot uses, presence is the
    /// multiplayer-block rule (but for the handful of exceptions), and the scenario flag 0x08 is
    /// set on exactly the slots below the scenario block.
    #[test]
    fn the_scenario_layout_is_the_slot_layout_of_every_shipped_variant() {
        let (mut records, mut checked_tag, mut tag_bad, mut present_managed, mut present_unmanaged, mut absent_managed, mut absent_unmanaged) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut flag_bad, mut editable_maps, mut static_maps) = (0usize, 0usize, 0usize);
        let mut kinds: BTreeMap<(String, u8), usize> = BTreeMap::new();
        let n = each_map(|stem, c, _, vs| {
            let layout = scenario_layout(c);
            for s in &layout.slots {
                if let Some(mp) = s.palette_tag.and_then(|t| mp_defaults(c, t)) { *kinds.entry((s.class_str(), mp.object_type)).or_default() += 1; }
            }
            for (file, v) in vs {
                let nso = v.num_scenario_objects as usize;
                if nso == 0 { static_maps += 1; assert!(!is_editable(v, &layout), "{stem}: a variant with no scenario slots must not be editable"); continue; }
                assert_eq!(layout.len(), nso, "{stem} {}: scnr placements vs num_scenario_objects", file.display());
                assert!(is_editable(v, &layout), "{stem}: type_start {:?} vs layout {:?}", v.type_start, layout.type_start);
                editable_maps += 1;
                let present: std::collections::HashSet<usize> = v.objects.iter().map(|o| o.slot).collect();
                for s in &layout.slots {
                    match (present.contains(&s.slot), s.managed) {
                        (true, true) => present_managed += 1, (true, false) => present_unmanaged += 1,
                        (false, true) => absent_managed += 1, (false, false) => absent_unmanaged += 1,
                    }
                }
                for o in &v.objects {
                    records += 1;
                    if (o.slot < nso) != (o.flags & SLOT_SCENARIO != 0) { flag_bad += 1; }
                    if o.slot >= nso { continue; }
                    let (Some(s), Some(q)) = (layout.get(o.slot), v.quota_of(o)) else { continue };
                    if let (Some(pt), Some(qt)) = (s.palette_tag, super::super::mvar::quota_tag(c, q)) {
                        checked_tag += 1;
                        if pt != qt { tag_bad += 1; }
                    }
                }
            }
        });
        eprintln!("SCENARIO LAYOUT: {n} maps ({editable_maps} editable variants, {static_maps} with none), {records} records, quota==placement tag on {checked_tag} ({tag_bad} bad); presence: managed present {present_managed} absent {absent_managed}, unmanaged present {present_unmanaged} absent {absent_unmanaged}; scenario-flag disagreements {flag_bad}");
        eprintln!("SCENARIO KINDS (class, multiplayer object type) -> placements over {n} maps: {kinds:?}");
        if n == 0 { return; }
        assert!(n >= 10 && checked_tag > 20_000, "the sweep ran on {n} maps / {checked_tag} quota checks: too thin to prove the slot layout");
        assert_eq!(tag_bad, 0, "a slot's quota names another object than its scnr placement: the slot layout is wrong");
        assert_eq!(flag_bad, 0, "the scenario-origin flag 0x08 does not follow the scenario block");
        // the presence rule (multiplayer block => a datum) holds but for midship-style outliers
        assert!(present_unmanaged + absent_managed <= (present_managed + absent_unmanaged) / 100, "presence rule: {present_unmanaged} unmanaged present, {absent_managed} managed absent");
        assert!(absent_unmanaged > 500 && present_managed > 5_000);
    }

    /// The editor holds the base map's own objects at the scenario's own poses: every managed
    /// scenario slot of every variant is an editor object whose pose is the scnr placement's (read
    /// by objects.rs `load_placements`, an independent loader) or its record's, and a deleted slot
    /// is a record only. Also the static scenery no longer draws what the editor owns: the set the
    /// build leaves out equals the set the editor holds.
    #[test]
    fn scenario_objects_are_editor_objects_at_their_scenario_poses() {
        let (mut live, mut at_scenario_pose, mut at_record_pose, mut deleted, mut hidden_ok) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let n = each_map(|stem, c, items, vs| {
            let placements = super::super::objects::load_placements(c);
            // what build_objects leaves to the editor: (class, tag, position)
            let hidden: Vec<(String, usize, [i64; 3])> = placements.iter()
                .filter(|p| editor_owns(c, p.class, p.palette_tag) || is_fixed(c, p.class, p.palette_tag, p.flags))
                .map(|p| (p.class_str(), p.palette_tag, p.pos.map(|x| (x * 100.0) as i64))).collect();
            for (_, v) in vs {
                let set = variant_to_editor(c, items, v);
                if v.num_scenario_objects == 0 { assert!(set.scn.is_empty() && set.objects.iter().all(|o| !is_scenario_datum(o.datum)), "{stem}"); continue; }
                let layout = scenario_layout(c);
                let own: Vec<&ObjectInfo> = set.objects.iter().filter(|o| is_scenario_datum(o.datum)).collect();
                live += own.len();
                let n_dead = set.scn.iter().filter(|e| e.rec.flags & SLOT_DELETED != 0).count();
                deleted += n_dead;
                assert_eq!(own.len() + n_dead, set.scn.len(), "{stem}: every scenario entry is live or deleted");
                for o in &own {
                    let e = set.scn.iter().find(|e| e.datum == o.datum).unwrap();
                    if e.fixed.is_some() { assert_eq!(o.pos, e.rest.0); continue; }
                    let s = layout.get(scenario_slot(o.datum)).unwrap();
                    if e.rec.placed && set.meta[&o.datum].link.is_some() {
                        assert_ne!(o.pos, e.rec.pos, "{stem}: an attached slot stands on its parent, not at its offset (link.rs tests where)");
                    } else if e.rec.placed {
                        assert_eq!(o.pos, e.rec.pos, "{stem}: a placed slot stands at its record");
                        at_record_pose += 1;
                    } else {
                        assert_eq!(o.pos, s.pose().0, "{stem} slot {}: an unplaced slot stands where the scenario put it", s.slot);
                        at_scenario_pose += 1;
                    }
                }
                // the build's hidden set (class, tag, pos) == the scenario slots of the layout, as a multiset
                let mut a: Vec<(String, usize, [i64; 3])> = layout.slots.iter().filter(|s| s.managed).map(|s| (s.class_str(), s.palette_tag.unwrap(), s.pos.map(|x| (x * 100.0) as i64)))
                    .chain(layout.fixed.iter().map(|f| (String::from_utf8_lossy(&f.class).into_owned(), f.tag, f.pos.map(|x| (x * 100.0) as i64)))).collect();
                let mut b = hidden.clone();
                a.sort(); b.sort();
                assert_eq!(a, b, "{stem}: the static scenery and the editor disagree about which objects the editor owns");
                hidden_ok += 1;
            }
        });
        eprintln!("SCENARIO EDITOR OBJECTS: {n} maps, {live} live ({at_scenario_pose} at the scenario's pose, {at_record_pose} at a record's), {deleted} deleted, hidden-set check on {hidden_ok} variants");
        if n == 0 { return; }
        assert!(live > 10_000 && at_scenario_pose > 5_000 && at_record_pose > 100 && deleted > 100 && hidden_ok > 100);
        let _ = H3_MARKER_TAG;
    }

    /// Untouched, the base map's own objects re-encode byte-identical (the whole-file sweep is the
    /// editor-path gate in edit.rs; this one adds that the scenario entries ARE in it).
    #[test]
    fn untouched_scenario_objects_are_part_of_the_byte_identical_save() {
        let (mut files, mut entries) = (0usize, 0usize);
        each_map(|stem, c, items, vs| {
            for (file, v) in vs {
                let set = variant_to_editor(c, items, v);
                entries += set.scn.len();
                let metas = live_metas(&set);
                let (v2, list, report) = build_h3_save_list(v, items, &set.src, &set.objects, &[], &set.kept, &set.scn, &metas, false);
                let data = crate::mvar::read_expanded(file).unwrap();
                let out = super::super::mvar::rebuild_h3_file(&data, &v2, &list, None).unwrap();
                assert!(list == v.objects && out == data, "{stem} {}: an untouched variant changed (scenario entries {}, report {report:?})", file.display(), set.scn.len());
                assert_eq!((report.scenario_deleted, report.scenario_moved), (set.scn.iter().filter(|e| e.rec.flags & SLOT_DELETED != 0).count(), 0), "{stem}: a no-edit save moved something");
                files += 1;
            }
        });
        eprintln!("UNTOUCHED: {files} variants byte-identical with {entries} scenario entries in the editor state");
        if files > 0 { assert!(entries > 20_000, "only {entries} scenario entries: the sweep did not carry the base map's objects"); }
    }

    /// Deleting a base-map object in the editor writes its record back flagged deleted: exactly
    /// that slot changes (flags |= 0x20), the slot stays present, its quota count falls by one when
    /// it counted, the budget and the Forge slot counter do not move.
    #[test]
    fn deleting_a_scenario_object_flags_its_record_and_changes_nothing_else() {
        let (mut tried, mut quota_counted) = (0usize, 0usize);
        each_map(|stem, c, items, vs| {
            // a few variants per map is enough (the sweep above is the whole-file gate)
            for (file, v) in vs.iter().take(3) {
                if v.num_scenario_objects == 0 { continue; }
                let set = variant_to_editor(c, items, v);
                // delete the first alive base-map object of each kind of record: unplaced, placed, with and without a quota
                let mut picks: Vec<u32> = Vec::new();
                for want in [(false, true), (false, false), (true, true)] {
                    if let Some(e) = set.scn.iter().find(|e| e.fixed.is_none() && e.rec.flags & SLOT_DELETED == 0 && e.rec.placed == want.0 && (e.rec.quota >= 0) == want.1) { picks.push(e.datum); }
                }
                for d in picks {
                    let live: Vec<ObjectInfo> = set.objects.iter().filter(|o| o.datum != d).cloned().collect();
                    let metas = live_metas(&set);
                    let (v2, list, report) = build_h3_save_list(v, items, &set.src, &live, &[], &set.kept, &set.scn, &metas, false);
                    let rec = &set.src[&d];
                    assert_eq!(report.scenario_deleted, set.scn.iter().filter(|e| e.rec.flags & SLOT_DELETED != 0).count() + 1, "{stem}");
                    // exactly the deleted slot differs, and only in its flags
                    let diff: Vec<(&H3VariantObject, &H3VariantObject)> = list.iter().zip(v.objects.iter()).filter(|(a, b)| a != b).collect();
                    assert_eq!(list.len(), v.objects.len(), "{stem}: the slot must stay present (absent means 'never created', not 'deleted')");
                    assert_eq!(diff.len(), 1, "{stem}: {} records changed", diff.len());
                    assert_eq!(diff[0].0.slot, rec.slot);
                    let mut want = rec.clone();
                    want.flags |= SLOT_DELETED;
                    assert_eq!(*diff[0].0, want, "{stem}: more than the flags changed");
                    // the file re-reads with the flag and the same slot count
                    let data = crate::mvar::read_expanded(file).unwrap();
                    let bytes = super::super::mvar::rebuild_h3_file(&data, &v2, &list, None).unwrap();
                    let (body, _, _) = super::super::mvar::blf_h3_mvar_chunk(&bytes).unwrap();
                    let back = super::super::mvar::parse_h3_payload(body).unwrap();
                    assert_eq!(back.objects.iter().find(|o| o.slot == rec.slot).map(|o| o.flags), Some(rec.flags | SLOT_DELETED));
                    assert_eq!(back.num_variant_objects, v.num_variant_objects);
                    // accounting: the quota loses one count (the engine does not count a deleted scenario slot), the budget stays
                    if rec.quota >= 0 {
                        let q = rec.quota as usize;
                        // exact whatever the file said: a match clamps the run-time limits of a wrong count
                        let count = |l: &[H3VariantObject]| l.iter().filter(|r| r.quota == rec.quota && counts_toward_quota(r)).count();
                        assert_eq!((v2.quotas[q].placed_on_map as usize, count(&list)), (count(&list), count(&v.objects) - 1), "{stem}: quota {q} count");
                        quota_counted += 1;
                    }
                    assert_eq!(v2.spent_budget, v.spent_budget, "{stem}: deleting a base-map object must not change the budget");
                    assert!(!counts_toward_quota(&want));
                    // and no Forge slot is freed
                    let before = forge_slots_used(v.num_scenario_objects as usize, set.objects.iter().map(|o| o.datum), &set.kept);
                    let after = forge_slots_used(v.num_scenario_objects as usize, live.iter().map(|o| o.datum), &set.kept);
                    assert_eq!(before, after, "{stem}: deleting a scenario object freed a Forge slot");
                    tried += 1;
                }
            }
        });
        eprintln!("DELETE: {tried} scenario deletions checked, {quota_counted} with a quota count");
        if tried > 0 { assert!(tried > 60 && quota_counted > 20); }
    }

    /// Moving a base-map object gives its slot a placement of its own (EDITED, the position
    /// quantised, the multiplayer properties of `promoted`), changes no other record, and the
    /// written file reads back at the new place. Moving a placed one only changes its pose.
    #[test]
    fn moving_a_scenario_object_gives_its_slot_a_placement_and_round_trips() {
        let (mut unplaced_moved, mut placed_moved, mut team_edit) = (0usize, 0usize, 0usize);
        each_map(|stem, c, items, vs| {
            for (file, v) in vs.iter().take(3) {
                if v.num_scenario_objects == 0 { continue; }
                let set = variant_to_editor(c, items, v);
                let metas = live_metas(&set);
                let data = crate::mvar::read_expanded(file).unwrap();
                for want_placed in [false, true] {
                    let Some(e) = set.scn.iter().find(|e| e.fixed.is_none() && e.rec.flags & SLOT_DELETED == 0 && e.rec.placed == want_placed
                        // an attached one stores an offset from its parent (link.rs tests the move)
                        && e.rec.flags & super::super::link::SLOT_RELATIVE == 0) else { continue };
                    let mid = [(v.bounds[0] + v.bounds[1]) * 0.5, (v.bounds[2] + v.bounds[3]) * 0.5, (v.bounds[4] + v.bounds[5]) * 0.5];
                    let target = [mid[0] + 3.0, mid[1] - 2.0, mid[2] + 1.0];
                    let live: Vec<ObjectInfo> = set.objects.iter().cloned().map(|mut o| { if o.datum == e.datum { o.pos = target; } o }).collect();
                    let (v2, list, report) = build_h3_save_list(v, items, &set.src, &live, &[], &set.kept, &set.scn, &metas, false);
                    assert!(report.out_of_bounds.is_empty() && report.unsaveable == 0, "{stem}: {report:?}");
                    let diff: Vec<usize> = list.iter().zip(v.objects.iter()).filter(|(a, b)| a != b).map(|(a, _)| a.slot).collect();
                    assert_eq!(diff, vec![e.rec.slot], "{stem}: a one-object move changed {diff:?}");
                    let r = list.iter().find(|r| r.slot == e.rec.slot).unwrap();
                    assert!(r.placed && r.flags & SLOT_EDITED != 0 && r.flags & SLOT_SCENARIO != 0, "{stem}: moved record {:#x} placed {}", r.flags, r.placed);
                    // the base map's own objects are free: giving one a placement spends nothing
                    assert_eq!(v2.spent_budget, v.spent_budget, "{stem}: moving a base-map object changed the budget");
                    // the position is stored in 16 bits over the variant bounds: within one quantum of the target
                    for k in 0..3 { let q = (v.bounds[2 * k + 1] - v.bounds[2 * k]) / 65535.0; assert!((r.pos[k] - target[k]).abs() <= q + 1e-4, "{stem}: axis {k} {} vs {} (quantum {q})", r.pos[k], target[k]); }
                    if !want_placed { assert_eq!((r.object_type, r.team, r.mp_flags, r.game_engine_flags), (e.promote.object_type, e.promote.team, e.promote.mp_flags, e.promote.game_engine_flags), "{stem}: promotion fields"); }
                    let bytes = super::super::mvar::rebuild_h3_file(&data, &v2, &list, None).unwrap();
                    let (body, _, _) = super::super::mvar::blf_h3_mvar_chunk(&bytes).unwrap();
                    let back = super::super::mvar::parse_h3_payload(body).unwrap();
                    let b = back.objects.iter().find(|o| o.slot == e.rec.slot).unwrap();
                    assert_eq!(b, r, "{stem}: the moved record did not survive the file");
                    if want_placed { placed_moved += 1 } else { unplaced_moved += 1 }
                    // no move, but a property edit (team): an unplaced slot still needs a placement to carry it
                    if !want_placed && placed_moved + unplaced_moved < 6 {
                        let mut m2 = metas.clone();
                        m2.get_mut(&e.datum).unwrap().team = if e.promote.team == 0 { 1 } else { 0 };
                        let (_, l2, rep2) = build_h3_save_list(v, items, &set.src, &set.objects, &[], &set.kept, &set.scn, &m2, false);
                        let r2 = l2.iter().find(|r| r.slot == e.rec.slot).unwrap();
                        assert!(r2.placed && r2.team != e.promote.team && rep2.scenario_moved == 1, "{stem}: a property edit did not reach the record");
                        team_edit += 1;
                    }
                }
            }
        });
        eprintln!("MOVE: {unplaced_moved} unplaced + {placed_moved} placed base-map objects moved, {team_edit} property edits");
        if unplaced_moved + placed_moved > 0 { assert!(unplaced_moved > 20 && placed_moved > 5 && team_edit > 0); }
    }

    /// How well `promoted` predicts the multiplayer properties of the base map's objects that
    /// shipped variants DID move: exact on type, near-exact on the symmetry bits and team, the
    /// rest printed. (The runtime struct the engine copies from is not the tag: INFERRED.)
    #[test]
    fn promotion_matches_the_shipped_moved_records() {
        let mut agree: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        let n = each_map(|_, c, items, vs| {
            let layout = scenario_layout(c);
            for (_, v) in vs {
                if !is_editable(v, &layout) { continue; }
                for o in v.objects.iter().filter(|o| o.placed && o.slot < v.num_scenario_objects as usize) {
                    let Some(s) = layout.get(o.slot).filter(|s| s.managed) else { continue };
                    let p = s.promoted(c, &pristine(o), v.bounds);
                    let _ = items;
                    for (k, ok) in [("object type", p.object_type == o.object_type), ("shape", p.boundary_shape == o.boundary_shape),
                        ("symmetry bits", p.mp_flags & 0x0C == o.mp_flags & 0x0C), ("team", p.team == o.team),
                        ("engine flags", p.game_engine_flags == o.game_engine_flags), ("spawn time", p.spawn_time == o.spawn_time)] {
                        let e = agree.entry(k).or_default();
                        e.1 += 1;
                        if ok { e.0 += 1; }
                    }
                }
            }
        });
        for (k, (a, t)) in &agree { eprintln!("PROMOTION {k}: {a}/{t} ({:.1}%)", *a as f64 * 100.0 / (*t).max(1) as f64); }
        if n == 0 { return; }
        let pct = |k: &str| { let (a, t) = agree[k]; a as f64 * 100.0 / t as f64 };
        assert!(agree["object type"].1 > 5_000);
        assert!(pct("object type") > 99.99, "the object type is the definition's: {}%", pct("object type"));
        assert!(pct("engine flags") > 99.0, "engine flags {}%", pct("engine flags"));
        assert!(pct("symmetry bits") > 95.0 && pct("team") > 90.0 && pct("shape") > 95.0, "sym {} team {} shape {}", pct("symmetry bits"), pct("team"), pct("shape"));
    }

    /// File > New variant / a map opened with no variant: the canvas is the base map as the
    /// scenario made it. Whatever the template's author deleted or moved is undone, none of its
    /// Forge objects come along, every managed slot is on screen, and the saved file holds exactly
    /// what is on screen (the map's objects alive and unplaced, nothing deleted).
    #[test]
    fn a_blank_canvas_shows_what_it_saves() {
        let mut maps = 0usize;
        let n = each_map(|stem, c, items, vs| {
            let (path, tpl) = vs.iter().filter(|(_, v)| v.num_scenario_objects > 0).min_by_key(|(p, _)| std::fs::metadata(p).map(|m| m.len()).unwrap_or(u64::MAX)).unwrap();
            let canvas = canvas_of(tpl);
            assert!(canvas.objects.iter().all(|o| !o.placed && o.flags & SLOT_DELETED == 0 && o.flags & SLOT_EDITED == 0 && o.slot < tpl.num_scenario_objects as usize), "{stem}");
            let set = variant_to_editor(c, items, &canvas);
            let layout = scenario_layout(c);
            let managed = canvas.objects.iter().filter(|o| layout.get(o.slot).map_or(false, |s| s.managed)).count();
            assert_eq!(set.objects.len(), managed + layout.fixed.len(), "{stem}: every managed slot of the canvas is an editor object");
            assert!(set.objects.iter().all(|o| is_scenario_datum(o.datum)));
            // saving it as it stands: only the map's own objects, all alive, none placed
            let metas = live_metas(&set);
            let (v2, list, report) = build_h3_save_list(tpl, items, &set.src, &set.objects, &[], &set.kept, &set.scn, &metas, true);
            assert_eq!((report.scenario_deleted, report.scenario_moved, report.unsaveable, report.over_slot_cap), (0, 0, 0, 0), "{stem}");
            // (a live record in a fixed object's slot says nothing: a template that deleted it leaves one)
            let real = |l: &[H3VariantObject]| l.iter().filter(|o| !layout.fixed.iter().any(|f| f.slot == Some(o.slot))).cloned().collect::<Vec<_>>();
            assert!(real(&list) == real(&canvas.objects), "{stem}: the saved records are the canvas's");
            let data = crate::mvar::read_expanded(path).unwrap();
            let bytes = super::super::mvar::rebuild_h3_file(&data, &v2, &list, None).unwrap();
            let (body, _, _) = super::super::mvar::blf_h3_mvar_chunk(&bytes).unwrap();
            let back = super::super::mvar::parse_h3_payload(body).unwrap();
            assert_eq!(back.placed().count(), 0, "{stem}");
            assert_eq!(back.objects.iter().filter(|o| o.flags & SLOT_DELETED == 0 && layout.get(o.slot).map_or(false, |s| s.managed)).count() + layout.fixed.len(), set.objects.len(), "{stem}: saved != shown");
            // the stored counts describe the canvas (every alive scenario object counted), not the template author's
            let alive_q: i64 = back.objects.iter().filter(|o| o.quota >= 0).count() as i64;
            let counted: i64 = back.quotas.iter().map(|q| q.placed_on_map as i64).sum();
            assert!(counted <= alive_q, "{stem}: counts {counted} > alive {alive_q}");
            assert_eq!(back.spent_budget, 0.0, "{stem}: a canvas with no Forge objects spends nothing");
            maps += 1;
        });
        eprintln!("CANVAS: {maps} of {n} maps start as the base map, shown == saved");
        if n > 0 { assert!(maps >= 10); }
    }

    /// Every map gets a canvas that registers the base map's objects. The smallest variant of six
    /// maps is the game's empty `default_*` variant (no slots at all): picking it left the map's
    /// objects as static scenery and 640 "free" slots, which is not the variant the game builds on.
    #[test]
    fn every_map_gets_an_editable_canvas() {
        let (mut picked, mut defaults_skipped) = (0usize, 0usize);
        let n = each_map(|stem, c, _, vs| {
            let id = vs[0].1.map_id;
            let t = find_template(id, None).unwrap_or_else(|| panic!("{stem}: no template"));
            let v = parse_h3_variant(&t).unwrap();
            assert!(v.num_scenario_objects > 0 && is_editable(&v, &scenario_layout(c)), "{stem}: template {} registers {} slots", t.display(), v.num_scenario_objects);
            if vs.iter().any(|(_, w)| w.num_scenario_objects == 0) { defaults_skipped += 1; }
            picked += 1;
        });
        eprintln!("TEMPLATES: {picked} of {n} maps start from a registering variant ({defaults_skipped} of them have an empty default variant that was passed over)");
        if n > 0 { assert!(picked == n && defaults_skipped >= 4, "{picked}/{n}, defaults skipped {defaults_skipped}"); }
    }

    /// The limits as Forge enforces them, per map, through the production refusal rule, with the
    /// owner's flow simulated: a blank canvas of the map, then palette rows placed one after the
    /// other until something refuses. Prints the table the report quotes. The slot limit is exactly
    /// 640 minus the map's own objects (a deleted one frees nothing); a row's own maximum refuses
    /// with its own message, and the base map's own objects count toward it (so the 100 player
    /// spawn points `respawn_point` allows are partly used up by the map's own spawns until the
    /// player deletes them).
    #[test]
    fn placement_limits_per_map() {
        let mut rows = 0usize;
        let n = each_map(|stem, c, items, vs| {
            let layout = scenario_layout(c);
            let (_, tpl) = vs.iter().find(|(_, v)| v.num_scenario_objects > 0).unwrap();
            let nso = tpl.num_scenario_objects as usize;
            let cap = H3_SLOTS - nso;
            let canvas = canvas_of(tpl);
            let editable = is_editable(tpl, &layout);
            let set = variant_to_editor(c, items, &canvas);
            let deleted_in_tpl = tpl.objects.iter().filter(|o| o.slot < nso && o.flags & SLOT_DELETED != 0).count();
            // alive base-map objects per palette row (the quota the engine counts them under)
            let scenario_of = |it: &H3PaletteItem| -> usize {
                set.objects.iter().filter(|o| is_scenario_datum(o.datum))
                    .filter(|o| set.src.get(&o.datum).and_then(|r| canvas.quota_of(r)).map_or(false, |q| q.definition == it.definition)).count()
            };
            // 1. the slot limit, reached with a row that allows enough (or the synthetic count: the engine's check is the count)
            let big = items.iter().max_by_key(|it| if it.max_allowed <= 0 { i32::MAX } else { it.max_allowed });
            let mut slot_msg = String::new();
            if let Some(it) = big {
                assert!(placement_refusal(it, nso, cap - 1, 0).is_none(), "{stem}: one slot left must place");
                slot_msg = placement_refusal(it, nso, cap, 0).expect("no slot left must refuse");
                assert!(slot_msg.starts_with("Object limit") && slot_msg.contains(&format!("{cap}")), "{stem}: {slot_msg}");
                if nso > 0 { assert!(slot_msg.contains(&format!("{nso} objects")), "{stem}: {slot_msg}"); }
            }
            // 2. the owner's flow: drop each row in turn, round robin, until every row refuses
            let mut placed_by_row = vec![0usize; items.len()];
            let (mut total, mut first_msg) = (0usize, String::new());
            loop {
                let mut any = false;
                for (i, it) in items.iter().enumerate() {
                    if placement_refusal(it, nso, total, scenario_of(it) + placed_by_row[i]).is_none() { placed_by_row[i] += 1; total += 1; any = true; }
                    else if first_msg.is_empty() { first_msg = placement_refusal(it, nso, total, scenario_of(it) + placed_by_row[i]).unwrap(); }
                }
                if !any || total > 640 { break; }
            }
            // 3. past the palette's own maximum, up to what a quota can hold
            let limited = items.iter().find(|it| it.max_allowed > 0 && it.max_allowed < 255);
            let spawn_note = limited.map(|it| {
                assert!(placement_refusal(it, nso, 0, 254).is_none());
                let m = placement_refusal(it, nso, 0, 255).expect("at 255");
                assert!(m.contains(&it.name) && m.contains("255"), "{m}");
                format!("{} (Forge max {}) goes to 255", it.name, it.max_allowed)
            }).unwrap_or_default();
            eprintln!("LIMITS {stem:<12} scenario {nso:>3} (editor objects {}, canvas editable {editable}, deleted by the template {deleted_in_tpl}) | Forge slots {cap:>3} | round-robin placement stops after {total:>3} | first refusal: \"{}\" | {spawn_note} | slot refusal: \"{slot_msg}\"", set.objects.len(), first_msg);
            rows += 1;
        });
        eprintln!("LIMITS: {rows} maps");
        if n > 0 { assert!(rows >= 10); }
        let _ = forge_cost;
    }


}
