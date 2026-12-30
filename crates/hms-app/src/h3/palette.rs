//! Halo 3 Forge (sandbox) palette: the scnr map-variant palette blocks -> placeable rows, and
//! the `obje` multiplayer-object defaults a NEW placement takes. #h3-edit
//!
//! Layout (Halo3MCC/scnr.xml, verified on every shipped map through mvar.rs's quota cross-check):
//!   * scnr `Map Variant {Vehicle, Weapon, Equipment, Scenery, Teleporter, Goal, Spawner}
//!     Palette` blocks at +0x1E0 .. +0x228 (mvar.rs `SANDBOX_PALETTES`, element 0x1C): object
//!     tagref @0, display name sid @0x10, maximum allowed i32 @0x14, price f32 @0x18.
//!   * obje (every object class) +0xE0 `Multiplayer Object` block (0xC4): game engine flags u16
//!     @0, type u8 @2, teleporter passability u8 @3, flags u16 @4, boundary shape u8 @6, spawn
//!     timer type u8 @7, default spawn time i16 @8, boundary width/radius f32 @0xC, box length
//!     @0x10, +height @0x14, -height @0x18.
//! A quota's `definition` is `(block + 1) << 16 | entry`, so a palette row IS its quota key;
//! placing a row into a variant whose quota table lacks that entry appends the quota (price /
//! maximum from the palette element, as the game's own table carries them).
//!
//! What Forge writes for a new placement (the shipped files' placed objects, every map):
//! slot flags 0x83 (38196 of 47086 new-slot placements; 0x03 the rest), multiplayer flags 0x0C,
//! game engine flags 0x3FF (every engine), team 8 (neutral); type / shape / spawn time from the
//! object's multiplayer block.

use super::cache::H3Cache;
use super::mvar::{palette_ref, scenario_palette, H3Quota, H3VariantObject, SANDBOX_ELEM, SANDBOX_OFF_MAX, SANDBOX_OFF_PRICE, SANDBOX_PALETTES};
use crate::h4::cache::ByteRead;

pub const OFF_OBJE_MULTIPLAYER: usize = 0xE0;
pub const MP_ELEM: usize = 0xC4;
/// Slot flags of a Forge-placed object (the dominant shipped value).
pub const PLACED_FLAGS: u16 = 0x83;
/// Multiplayer flags of a Forge-placed object.
pub const PLACED_MP_FLAGS: u8 = 0x0C;
/// Game engine flags: appears in every engine.
pub const ALL_ENGINES: u16 = 0x3FF;
/// The neutral team.
pub const TEAM_NEUTRAL: u8 = 8;

pub const CATEGORY_NAMES: [&str; 7] = ["Vehicles", "Weapons", "Equipment", "Scenery", "Teleporters", "Goal Objects", "Spawning"];

/// Rows the Forge menu does not offer. The category index follows the seven sandbox blocks.
pub const CATEGORY_MAP_OBJECTS: usize = 7;
pub const CATEGORY_BEYOND_PALETTE: usize = 8;
pub const CATEGORY_EFFECTS: usize = 9;
pub const CATEGORY_SOUNDS: usize = 10;
pub const EXTRA_CATEGORY_NAMES: [&str; 4] = ["Map objects (not in Forge)", "Beyond the palette (experimental)", "Effects (experimental)", "Sounds (experimental)"];
/// Price / maximum of a quota that names a scenario palette: what every shipped one carries.
pub const SCENARIO_QUOTA_PRICE: f32 = -1.0;
pub const SCENARIO_QUOTA_MAX: i32 = 255;
/// Object classes offered from outside the sandbox palette (projectiles are left out: they do
/// not stay where they are placed). `efsc` (effect scenery) and `ssce` (sound scenery) have no model.
const EXTRA_CLASSES: [&[u8; 4]; 12] = [b"efsc", b"ssce", b"scen", b"bloc", b"vehi", b"weap", b"eqip", b"mach", b"ctrl", b"bipd", b"gint", b"crea"];

/// An object's multiplayer-object block (what a fresh placement copies).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct H3MpDefaults {
    pub engine_flags: u16,
    pub object_type: u8,
    pub passability: u8,
    pub flags: u16,
    pub boundary_shape: u8,
    pub spawn_timer_type: u8,
    pub spawn_time: i16,
    /// width/radius, box length, +height, -height.
    pub boundary: [f32; 4],
}

/// The obje's multiplayer block, None when the tag has none (then it places as an ordinary
/// object with no boundary).
pub fn mp_defaults(c: &H3Cache, obje: usize) -> Option<H3MpDefaults> {
    let m = c.tag_meta(obje)?;
    let (_, o) = c.block(m + OFF_OBJE_MULTIPLAYER)?;
    let d = c.data();
    Some(H3MpDefaults {
        engine_flags: d.u16_at(o), object_type: d.u8_at(o + 2), passability: d.u8_at(o + 3), flags: d.u16_at(o + 4),
        boundary_shape: d.u8_at(o + 6), spawn_timer_type: d.u8_at(o + 7), spawn_time: d.i16_at(o + 8),
        boundary: [d.f32_at(o + 0xC), d.f32_at(o + 0x10), d.f32_at(o + 0x14), d.f32_at(o + 0x18)],
    })
}

/// One placeable palette row.
#[derive(Clone, Debug)]
pub struct H3PaletteItem {
    /// Row index (the `static_palette` position).
    pub index: usize,
    /// Category (0..7 = the sandbox block, then `CATEGORY_MAP_OBJECTS` / `CATEGORY_BEYOND_PALETTE`)
    /// and the entry index within the palette it is read from.
    pub block: usize,
    pub entry: usize,
    /// The quota `definition` of this row (`(block + 1) << 16 | entry`).
    pub definition: u32,
    /// The object tag (obje) and its render model when it has one.
    pub tag: usize,
    pub mode_tag: Option<usize>,
    /// Display name (the palette element's string id; the tag name's tail when empty).
    pub name: String,
    pub category: &'static str,
    pub price: f32,
    /// Maximum allowed (<= 0 = unlimited).
    pub max_allowed: i32,
    pub mp: Option<H3MpDefaults>,
}

impl H3PaletteItem {
    pub fn object_type(&self) -> u8 { self.mp.map(|m| m.object_type).unwrap_or(0) }
    /// The quota entry this row adds to a variant that lacks it.
    pub fn quota(&self) -> H3Quota {
        H3Quota { definition: self.definition, minimum: 0, maximum: 0, placed_on_map: 0, maximum_allowed: self.max_allowed.clamp(0, 255) as u8, price: self.price }
    }
}

/// Every row of the map's sandbox palette, block by block (a null object ref is skipped).
pub fn palette(c: &H3Cache) -> Vec<H3PaletteItem> {
    let mut out = Vec::new();
    let Some(&scnr) = c.find_tags(b"scnr").first() else { return out };
    let Some(sm) = c.tag_meta(scnr) else { return out };
    let d = c.data();
    for (block, &off) in SANDBOX_PALETTES.iter().enumerate() {
        let Some((n, o)) = c.block(sm + off) else { continue };
        for entry in 0..n.min(0xFFFF) {
            let e = o + entry * SANDBOX_ELEM;
            let Some((_, tag)) = c.tag_ref(e) else { continue };
            let sid = c.sid(d.u32_at(e + 0x10));
            let name = if sid.is_empty() { c.tag_name(tag).rsplit('\\').next().unwrap_or("").to_string() } else { sid };
            out.push(H3PaletteItem {
                index: out.len(), block, entry, definition: ((block as u32 + 1) << 16) | entry as u32, tag,
                mode_tag: super::objects::model_of(c, tag), name, category: CATEGORY_NAMES[block],
                price: d.f32_at(e + SANDBOX_OFF_PRICE), max_allowed: d.i32_at(e + SANDBOX_OFF_MAX), mp: mp_defaults(c, tag),
            });
        }
    }
    extra_rows(c, sm, &mut out);
    out
}

/// The placeable objects outside the sandbox palette, appended after its rows.
///
/// A quota of kind 8..=12 names an entry of one of the scenario's OWN object palettes, and the game
/// spawns those like any other (Foundry's crates are placed this way in shipped files). The lookup
/// (halo3.dll sub_1800B7598) is `palette base + (i16)index * 16` with NO comparison against the
/// palette's count, so an index outside the palette reads whatever tag reference lies there: every
/// aligned object reference within +-512 KiB of a scenario palette is reachable too. The seven Forge
/// palettes (kinds 1..=7) are read the same way at 0x1C a step, so they reach references the
/// 16-byte step never lands on: nearly every effect and sound. Each tag is
/// listed once, by the in-range entry when there is one, else by the nearest out-of-range index.
fn extra_rows(c: &H3Cache, sm: usize, out: &mut Vec<H3PaletteItem>) {
    use std::collections::{BTreeMap, HashSet};
    let mut seen: HashSet<usize> = out.iter().map(|it| it.tag).collect();
    let usable = |t: usize| c.tag_class(t).map_or(false, |k| EXTRA_CLASSES.iter().any(|e| **e == k)) && c.tag_meta(t).is_some();
    let push = |out: &mut Vec<H3PaletteItem>, category: usize, kind: u32, index: i16, tag: usize| {
        let class = c.tag_class(tag).unwrap_or_default();
        let leaf = c.tag_name(tag).rsplit('\\').next().unwrap_or("");
        out.push(H3PaletteItem {
            index: out.len(), block: category, entry: index as u16 as usize, definition: kind << 16 | index as u16 as u32, tag,
            mode_tag: super::objects::model_of(c, tag), name: format!("{leaf} [{}]", String::from_utf8_lossy(&class)),
            category: EXTRA_CATEGORY_NAMES[category - CATEGORY_MAP_OBJECTS],
            price: SCENARIO_QUOTA_PRICE, max_allowed: SCENARIO_QUOTA_MAX, mp: mp_defaults(c, tag),
        });
    };
    let mut bases: Vec<(u32, usize, usize)> = Vec::new();
    for kind in 8..=12u32 {
        let Some((n, base)) = scenario_palette(c, sm, kind) else { continue };
        bases.push((kind, base, super::objects::PALETTE_ELEM));
        for i in 0..n.min(i16::MAX as usize) {
            let Some((_, tag)) = c.tag_ref(base + i * super::objects::PALETTE_ELEM) else { continue };
            if usable(tag) && seen.insert(tag) { push(out, CATEGORY_MAP_OBJECTS, kind, i as i16, tag); }
        }
    }
    for (b, &off) in SANDBOX_PALETTES.iter().enumerate() {
        if let Some((_, base)) = c.block(sm + off) { bases.push((b as u32 + 1, base, SANDBOX_ELEM)); }
    }
    // tag -> (distance, kind, index) of its nearest out-of-range reference
    let mut beyond: BTreeMap<usize, (u16, u32, i16)> = BTreeMap::new();
    for &(kind, base, elem) in &bases {
        for i in i16::MIN..=i16::MAX {
            if i == -1 { continue; } // the game reads -1 as "no entry"
            let Some(tag) = palette_ref(c, base, elem, i) else { continue };
            if seen.contains(&tag) || !usable(tag) { continue; }
            let hit = (i.unsigned_abs(), kind, i);
            beyond.entry(tag).and_modify(|b| if hit < *b { *b = hit }).or_insert(hit);
        }
    }
    let mut beyond: Vec<_> = beyond.into_iter().collect();
    beyond.sort_by(|a, b| (c.tag_class(a.0), c.tag_name(a.0)).cmp(&(c.tag_class(b.0), c.tag_name(b.0))));
    for (tag, (_, kind, i)) in beyond {
        let category = match c.tag_class(tag).as_ref() { Some(b"efsc") => CATEGORY_EFFECTS, Some(b"ssce") => CATEGORY_SOUNDS, _ => CATEGORY_BEYOND_PALETTE };
        push(out, category, kind, i, tag);
    }
}

/// Row index of the quota a placed object came from (None when it names nothing placeable).
pub fn item_of_quota(items: &[H3PaletteItem], q: &H3Quota) -> Option<usize> {
    items.iter().position(|it| it.definition == q.definition)
}

/// A NEW placement of `item` at `pos` (world), facing +X, up +Z, quota `quota_index`, in slot
/// `slot`: the record a fresh Forge drop carries (module doc), pose quantised through
/// `set_pose` against `bounds`.
pub fn instantiate(item: &H3PaletteItem, quota_index: i32, slot: usize, pos: [f32; 3], bounds: [f32; 6]) -> H3VariantObject {
    let mp = item.mp.unwrap_or_default();
    let mut o = H3VariantObject {
        slot, flags: PLACED_FLAGS, quota: quota_index, parent: None, placed: true,
        pos, fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pos_q: [0; 3], up_is_global: true, up_q: 0, angle_q: 127, boundary_q: [0; 4],
        object_type: mp.object_type, mp_flags: PLACED_MP_FLAGS, game_engine_flags: ALL_ENGINES, shared_storage: 0,
        spawn_time: mp.spawn_time.clamp(0, 255) as u8, team: TEAM_NEUTRAL, boundary_shape: mp.boundary_shape, boundary: [0.0; 4],
    };
    o.set_pose(pos, glam::Vec3::X, glam::Vec3::Z, bounds);
    o.set_boundary(mp.boundary_shape, mp.boundary);
    o
}

#[cfg(test)]
mod tests {
    use super::super::cache::{maps_dir, H3Cache};
    use super::*;

    /// guardian's palette: the seven blocks come out in order with names, every row has an
    /// object tag, most resolve a render model, and the multiplayer defaults of the shipped
    /// placements agree with the tag's block (type / shape / spawn time) - the fresh-drop rule.
    #[test]
    fn guardian_palette_rows_and_mp_defaults() {
        let Some(c) = maps_dir().map(|d| d.join("guardian.map")).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { return };
        let items = palette(&c);
        assert!(items.len() >= 90, "{} rows", items.len());
        let cats: Vec<&str> = { let mut v = Vec::new(); for it in &items { if v.last() != Some(&it.category) { v.push(it.category); } } v };
        assert_eq!(cats[..7], CATEGORY_NAMES);
        assert!(cats[7..].iter().all(|k| EXTRA_CATEGORY_NAMES.contains(k)), "{cats:?}");
        assert!(items.iter().all(|it| !it.name.is_empty()));
        let with_model = items.iter().filter(|it| it.mode_tag.is_some()).count();
        eprintln!("guardian palette: {} rows, {with_model} with a model; first rows {:?}", items.len(), items.iter().take(6).map(|it| format!("{}:{} ${} max {} type {}", it.category, it.name, it.price, it.max_allowed, it.object_type())).collect::<Vec<_>>());
        assert!(with_model * 4 >= items.len() * 3, "{with_model} of {} rows resolve a model", items.len());
        // the shipped variant's placed objects vs their palette row's multiplayer block
        let Some(f) = super::super::mvar::shipped_variants().into_iter().find(|p| p.file_name().map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("h3_hardcoreGuardian.mvar"))) else { return };
        let v = super::super::mvar::parse_h3_variant(&f).unwrap();
        let (mut checked, mut type_ok, mut shape_ok, mut time_ok) = (0, 0, 0, 0);
        for o in v.placed() {
            let Some(q) = v.quota_of(o) else { continue };
            let Some(i) = item_of_quota(&items, q) else { continue };
            let Some(mp) = items[i].mp else { continue };
            checked += 1;
            if mp.object_type == o.object_type { type_ok += 1; }
            if mp.boundary_shape == o.boundary_shape { shape_ok += 1; }
            if mp.spawn_time.clamp(0, 255) as u8 == o.spawn_time { time_ok += 1; }
        }
        eprintln!("guardian MLG placed vs tag defaults: {checked} checked, type {type_ok}, shape {shape_ok}, spawn time {time_ok}");
        assert!(checked > 50 && type_ok == checked, "object type is the tag's on every placement");
    }

    /// Every extra row, on every installed map, resolves through the variant reader to the tag it
    /// was listed for, is not a Forge row, and never uses the reserved index -1.
    #[test]
    fn extra_rows_resolve_to_their_tag() {
        let (mut maps, mut own, mut beyond, mut fx, mut snd) = (0, 0, 0, 0, 0);
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let items = palette(&c);
            let forge: std::collections::HashSet<usize> = items.iter().filter(|it| it.block < 7).map(|it| it.tag).collect();
            let (mut a, mut b) = (0, 0);
            for it in items.iter().filter(|it| it.block >= 7) {
                assert_eq!(super::super::mvar::quota_tag(&c, &it.quota()), Some(it.tag), "{}: {}", p.display(), it.name);
                assert!(!forge.contains(&it.tag) && it.definition & 0xFFFF != 0xFFFF);
                assert_eq!(item_of_quota(&items, &it.quota()), Some(it.index));
                if it.block == CATEGORY_MAP_OBJECTS { a += 1 } else { b += 1 }
            }
            let classes = items.iter().filter(|it| it.block == CATEGORY_BEYOND_PALETTE).fold(std::collections::BTreeMap::<String, usize>::new(), |mut m, it| { *m.entry(String::from_utf8_lossy(&c.tag_class(it.tag).unwrap()).into()).or_default() += 1; m });
            eprintln!("EXTRA {:<22} forge {:>4}  map objects {a:>4}  beyond {b:>4} {classes:?}", p.file_name().unwrap().to_string_lossy(), forge.len());
            fx += items.iter().filter(|i| i.block == CATEGORY_EFFECTS).count(); snd += items.iter().filter(|i| i.block == CATEGORY_SOUNDS).count();
            maps += 1; own += a; beyond += b;
        }
        if maps == 0 { return; }
        assert!(own > 0, "no map offers its own objects");
        assert!(fx > 0 && snd > 0, "no map offers an effect or a sound");
        eprintln!("EXTRA {maps} maps: {own} map objects, {beyond} beyond the palette ({fx} effects, {snd} sounds)");
    }

    /// Probe (print-only, #[ignore]): the full records of the non-Forge objects in
    /// HMS_H3_PROBE_MVAR, next to a stock vehicle / weapon record, with their tag facts.
    #[test]
    #[ignore]
    fn extra_records_probe() {
        let p = std::env::var("HMS_H3_PROBE_MVAR").unwrap();
        let v = super::super::mvar::parse_h3_variant(std::path::Path::new(&p)).unwrap();
        let c = H3Cache::open(&maps_dir().unwrap().join("guardian.map")).unwrap();
        let items = palette(&c);
        eprintln!("bounds {:?}", v.bounds);
        for (k, o) in v.objects.iter().enumerate().filter(|(_, o)| o.placed) {
            let Some(q) = v.quota_of(o) else { eprintln!("REC {k} no quota {o:?}"); continue };
            let it = item_of_quota(&items, q).map(|i| &items[i]);
            let name = it.map_or("?".into(), |i| i.name.clone());
            if q.kind() < 8 && !["mongoose", "ghost", "warthog"].iter().any(|n| name.contains(n)) && k % 12 != 0 { continue; }
            eprintln!("REC {k} {name} quota {q:?}\n    {o:?}\n    mp {:?}", it.map(|i| i.mp));
        }
        for pl in super::super::objects::load_placements(&c).iter().filter(|p| &p.class == b"vehi" || &p.class == b"eqip") { eprintln!("SCN {} {} pos {:?} flags {:#x}", pl.class_str(), c.tag_name(pl.palette_tag), pl.pos, pl.flags); }
        for t in c.find_tags(b"vehi") { eprintln!("VEHI {t} {} meta {:?}", c.tag_name(t), c.tag_meta(t)); }
    }

    /// Probe (print-only, #[ignore]): which `zone` manifests list each palette row's tag as active.
    #[test]
    #[ignore]
    fn zone_probe() {
        use std::collections::BTreeMap;
        const CATS: [(usize, &str); 10] = [(0x70, "designer"), (0x7C, "global"), (0x88, "hs"), (0x94, "unattached"), (0xA0, "forbidden"), (0xAC, "streaming"), (0xB8, "bsp_default"), (0xC4, "bsp_static"), (0xD0, "bsp_dynamic"), (0xDC, "cinematic")];
        for p in super::super::cache::installed_caches() {
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            let Ok(c) = H3Cache::open(&p) else { continue };
            let items = palette(&c);
            if !items.iter().any(|i| i.block < 7) { continue }
            let zm = c.tag_meta(c.find_tags(b"zone")[0]).unwrap();
            let d = c.data();
            let inz = |tag: usize| -> String {
                let mut v = Vec::new();
                for (off, n) in CATS { if let Some((cnt, o)) = c.block(zm + off) { for i in 0..cnt {
                    for (w, l) in [(0x54, ""), (0x60, "(top)")] {
                        if let Some((nb, bo)) = c.block(o + i * 0x78 + w) { if tag / 32 < nb && d.u32_at(bo + tag / 32 * 4) >> (tag % 32) & 1 != 0 { v.push(format!("{n}{i}{l}")); } }
                    }
                } } }
                v.join(",")
            };
            let mut h: BTreeMap<(usize, String), Vec<String>> = BTreeMap::new();
            for it in &items { h.entry((it.block.max(6), inz(it.tag))).or_default().push(it.name.clone()); }
            for ((b, z), n) in h { eprintln!("ZONE {map} {} [{z}] x{} {:?}", ["", "", "", "", "", "", "forge", "map-objects", "beyond"][b], n.len(), n.iter().take(if map == "guardian" { 60 } else { 6 }).collect::<Vec<_>>()); }
        }
    }

    /// Probe (print-only, #[ignore]): the drawn floor under every placed object of
    /// HMS_H3_PROBE_MVAR, the kill volumes it is in, and its physics motion type.
    #[test]
    #[ignore]
    fn floor_probe() {
        use glam::Vec3;
        let p = std::env::var("HMS_H3_PROBE_MVAR").unwrap();
        let v = super::super::mvar::parse_h3_variant(std::path::Path::new(&p)).unwrap();
        let c = H3Cache::open(&maps_dir().unwrap().join("guardian.map")).unwrap();
        let d = c.data();
        let items = palette(&c);
        let mut soup = crate::decal_projector::TriSoup::new(4.0);
        for t in c.find_tags(b"sbsp") {
            let b = super::super::geometry::load_bsp(&c, t).unwrap();
            let mut add = |mi: usize, m: glam::Mat4, bo: Option<&super::super::geometry::Bounds>| {
                let r = if bo.is_some() { super::super::geometry::decode_mesh_with_bounds(&c, &b, mi, bo) } else { super::super::geometry::decode_mesh(&c, &b, mi) };
                let Ok(Some(dm)) = r else { return };
                for tr in dm.indices.chunks_exact(3) { let q: Vec<Vec3> = tr.iter().map(|&i| m.transform_point3(Vec3::from(dm.verts[i as usize].pos))).collect(); soup.add_tri_owned(q[0], q[1], q[2], (0, 0, -1), u32::MAX); }
            };
            for &mi in &b.clusters { if mi >= 0 { add(mi as usize, glam::Mat4::IDENTITY, None); } }
            for i in &b.instances { if i.mesh >= 0 && i.is_finite() && !i.not_for_render() { add(i.mesh as usize, b.instance_matrix(i), None); } }
        }
        soup.rebalance(8);
        eprintln!("FLOOR soup {}", soup.len());
        let sm = c.tag_meta(c.find_tags(b"scnr")[0]).unwrap();
        let mut vols = Vec::new();
        if let Some((n, o)) = c.block(sm + 0x258) { for i in 0..n { let e = o + i * 0x44; let f = |k: usize| d.f32_at(e + k);
            vols.push((format!("{:?}", c.sid(d.u32_at(e))), d.u16_at(e + 0x40) as i16, [f(0x24), f(0x28), f(0x2C)], [f(0x30), f(0x34), f(0x38)], [f(0xC), f(0x10), f(0x14)]));
            eprintln!("VOL {:?}", vols.last().unwrap()); } }
        for o in v.objects.iter().filter(|o| o.placed) {
            let Some(it) = v.quota_of(o).and_then(|q| item_of_quota(&items, q)).map(|i| &items[i]) else { continue };
            let mo = super::super::attach::hlmt_of(&c, it.tag).and_then(|h| c.tag_meta(h)).and_then(|h| c.tag_ref_of(h + 0x30, b"phmo")).and_then(|t| c.tag_meta(t)).and_then(|m| c.block(m + 0x58)).map(|(n, e)| (0..n).map(|i| d.u16_at(e + i * 0xC0 + 0x1A)).collect::<Vec<_>>());
            let h = |z: f32| soup.raycast(Vec3::from(o.pos) + Vec3::Z * z, -Vec3::Z, 1e4).map(|(t, _)| t - z);
            let r = |dir: Vec3| soup.raycast(Vec3::from(o.pos) + Vec3::Z * 0.3, dir, 50.0).map_or(-1.0, |x| x.0);
            eprintln!("FLOOR {:3} {:40} {:?} below {:?} up {:.1} sides {:.1} {:.1} {:.1} {:.1} motion {mo:?}", o.slot, it.name, o.pos, h(0.3), r(Vec3::Z), r(Vec3::X), r(-Vec3::X), r(Vec3::Y), r(-Vec3::Y));
        }
    }

    /// Probe (print-only, #[ignore]): is every tag a vehicle needs (model, collision, physics,
    /// bitmaps) active in the global zone, and are the resources they own in its bit lists?
    #[test]
    #[ignore]
    fn vehicle_zone_probe() {
        let c = H3Cache::open(&maps_dir().unwrap().join("guardian.map")).unwrap();
        let d = c.data();
        let zm = c.tag_meta(c.find_tags(b"zone")[0]).unwrap();
        let (_, g) = c.block(zm + 0x7C).unwrap();
        let bit = |off: usize, i: usize| c.block(g + off).map_or(false, |(n, o)| i / 32 < n && d.u32_at(o + i / 32 * 4) >> (i % 32) & 1 != 0);
        let (nr, ro) = c.block(zm + 0x64).unwrap();
        let mv = c.tag_meta(c.find_tags(b"mulg")[0]).unwrap();
        if let Some((_, u)) = c.block(mv) { if let Some((n, o)) = c.block(u + 0x84) { for i in 0..n { eprintln!("VSEL {i} {} -> {:?}", c.sid(d.u32_at(o + i * 0x14)), c.tag_ref_of(o + i * 0x14 + 4, b"vehi").map(|t| c.tag_name(t))); } }
            if let Some((n, o)) = c.block(u + 0xB4) { for i in 0..n { let e = o + i * 0x10; let subs = c.block(e + 4).map(|(k, so)| (0..k).map(|j| (c.sid(d.u32_at(so + j * 8)), c.sid(d.u32_at(so + j * 8 + 4)))).collect::<Vec<_>>()); eprintln!("VSET {i} {} {subs:?}", c.sid(d.u32_at(e))); } } }
        for t in c.find_tags(b"vehi") {
            let hl = super::super::attach::hlmt_of(&c, t);
            let hm = hl.and_then(|h| c.tag_meta(h));
            let sub = |o: usize, cl: &[u8; 4]| hm.and_then(|m| c.tag_ref_of(m + o, cl));
            for (n, x) in [("vehi", Some(t)), ("hlmt", hl), ("mode", sub(0, b"mode")), ("coll", sub(0x10, b"coll")), ("jmad", sub(0x20, b"jmad")), ("phmo", sub(0x30, b"phmo"))] {
                let Some(x) = x else { eprintln!("VZ {} {n} none", c.tag_name(t)); continue };
                let own: Vec<_> = (0..nr).filter(|&r| d.u32_at(ro + r * 0x40 + 0xC) as usize & 0xFFFF == x && d.u32_at(ro + r * 0x40 + 0xC) != u32::MAX && d.u32_at(ro + r * 0x40) != u32::MAX).map(|r| (r, [0usize, 0xC, 0x18, 0x24].map(|o| bit(o, r) as u8), d.u16_at(ro + r * 0x40 + 0x22) as i16)).collect();
                eprintln!("VZ {} {n} tag {x} active {} resources(req,def,opt,stream; segment) {own:?}", c.tag_name(t).rsplit('\\').next().unwrap(), bit(0x54, x));
            }
            let vm = c.tag_meta(t).unwrap();
            let ty: Vec<_> = (0..10).filter(|k| c.block(vm + 0x2C0 + k * 12).map_or(false, |b| b.0 > 0)).collect();
            eprintln!("VT {} type {ty:?} obje flags {:#x} vehi flags {:#x} radius {} default variant {:?} mp {:?}", c.tag_name(t), d.u16_at(vm + 2), d.u32_at(vm + 0x2BC), d.f32_at(vm + 4), c.sid(d.u32_at(vm + 0x30)), c.block(vm + 0xE0).map(|b| b.0));
        }
    }

    /// Probe (print-only, #[ignore]): every object tag ANY quota (kind 1..=12, signed 16-bit index)
    /// resolves to, by the game's own read (the datum at element +0xC), against today's palette.
    #[test]
    #[ignore]
    fn reach_probe() {
        use super::super::mvar::*;
        use std::collections::{BTreeMap, BTreeSet};
        for p in super::super::cache::installed_caches() {
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            if std::env::var("HMS_H3_REACH_MAPS").map_or(false, |m| !m.split(',').any(|x| x == map)) { continue }
            let Ok(c) = H3Cache::open(&p) else { continue };
            let items = palette(&c);
            if !items.iter().any(|i| i.block < 7) { continue }
            let have: BTreeSet<usize> = items.iter().map(|i| i.tag).collect();
            let d = c.data();
            let sm = c.tag_meta(c.find_tags(b"scnr")[0]).unwrap();
            let zm = c.tag_meta(c.find_tags(b"zone")[0]).unwrap();
            let (_, g) = c.block(zm + 0x7C).unwrap();
            let act = |i: usize| c.block(g + 0x54).map_or(false, |(n, o)| i / 32 < n && d.u32_at(o + i / 32 * 4) >> (i % 32) & 1 != 0);
            // the full datum of every tag that some genuine reference names
            let mut hit: BTreeMap<usize, Vec<(u32, i32, bool)>> = BTreeMap::new();
            for kind in 1u32..=12 {
                let (base, st) = if kind <= 7 { let Some((_, o)) = c.block(sm + SANDBOX_PALETTES[kind as usize - 1]) else { continue }; (o, 0x1Cusize) } else { let Some((_, o)) = scenario_palette(&c, sm, kind) else { continue }; (o, 0x10) };
                for i in i16::MIN..=i16::MAX {
                    if i == -1 { continue }
                    let Some(e) = base.checked_add_signed(i as isize * st as isize) else { continue };
                    if e + 16 > d.len() { continue }
                    let dat = d.u32_at(e + 0xC);
                    if dat == 0 || dat == u32::MAX || dat >> 16 == 0 { continue }
                    let Some((cl, t)) = c.tag_ref(e).or_else(|| c.tag_ref(e)) else { continue };
                    if c.tag_class(t).map_or(true, |k| !OBJECT_CLASSES.iter().any(|x| **x == k)) { continue }
                    hit.entry(t).or_default().push((kind, i as i32, c.tag_class(t) == Some(cl)));
                }
            }
            let all: Vec<usize> = OBJECT_CLASSES.iter().flat_map(|k| c.find_tags(k)).collect();
            let f = |t: usize| format!("{}[{}]{}", c.tag_name(t).rsplit('\\').next().unwrap(), String::from_utf8_lossy(&c.tag_class(t).unwrap()), if act(t) { "" } else { "!zone" });
            // every tag's true datum, off genuine class-matching references anywhere in the tag data
            let mut datum: BTreeMap<usize, BTreeMap<u32, usize>> = BTreeMap::new();
            for o in (0..d.len().saturating_sub(16)).step_by(4) { if d.u32_at(o + 4) == 0 && d.u32_at(o + 8) == 0 { if let Some((cl, t)) = c.tag_ref(o) { if c.tag_class(t) == Some(cl) { *datum.entry(t).or_default().entry(d.u32_at(o + 12)).or_default() += 1; } } } }
            let sim: BTreeSet<usize> = c.block(sm + 0x0).map(|(n, o)| (0..n).filter_map(|i| { let e = o + i * 0x10; if 0x10 >= 16 { c.tag_ref(e).map(|x| x.1) } else { Some(d.u32_at(e) as usize & 0xFFFF) } }).collect()).unwrap_or_default();
            let f = |t: usize| format!("{}{}", f(t), if sim.contains(&t) { "" } else { "!sim" });
            let sound = |t: &usize, v: &Vec<(u32, i32, bool)>| v.iter().any(|x| { let b = if x.0 <= 7 { c.block(sm + SANDBOX_PALETTES[x.0 as usize - 1]).unwrap().1 as isize + x.1 as isize * 0x1C } else { scenario_palette(&c, sm, x.0).unwrap().1 as isize + x.1 as isize * 16 }; datum.get(t).map_or(false, |m| m.contains_key(&d.u32_at(b as usize + 12))) });
            eprintln!("  SIM {map} {} entries; forge rows not in it: {}", sim.len(), items.iter().filter(|i| i.block < 7 && !sim.contains(&i.tag)).map(|i| i.name.clone()).collect::<Vec<_>>().join(" "));
            eprintln!("  EXTRA_ROWS {map} in sim: {} || not: {}", items.iter().filter(|i| i.block >= 7 && sim.contains(&i.tag)).map(|i| i.name.clone()).collect::<Vec<_>>().join(" "), items.iter().filter(|i| i.block >= 7 && !sim.contains(&i.tag)).map(|i| i.name.clone()).collect::<Vec<_>>().join(" "));
            let new: Vec<String> = hit.iter().filter(|(t, v)| !have.contains(t) && v.iter().any(|x| x.2)).map(|(t, _)| f(*t)).collect();
            let odd: Vec<String> = hit.iter().filter(|(t, v)| !have.contains(t) && !v.iter().any(|x| x.2) && sound(t, v)).map(|(t, _)| f(*t)).collect();
            let miss: Vec<String> = all.iter().filter(|t| !have.contains(t) && hit.get(t).map_or(true, |v| !sound(t, v))).map(|t| f(*t)).collect();
            eprintln!("REACH {map}: object tags {} palette {} reachable {} new {}", all.len(), have.len(), hit.len(), new.len());
            eprintln!("  NEW {map} {}", new.join(" "));
            eprintln!("  ODD {map} {}", odd.join(" "));
            eprintln!("  MISS {map} {}", miss.join(" "));
        }
    }

    /// Probe (print-only, #[ignore]): which record fields the shipped variants actually use.
    #[test]
    #[ignore]
    fn record_field_histogram() {
        use std::collections::BTreeMap;
        let mut h: BTreeMap<String, (usize, String)> = BTreeMap::new();
        let mut files = 0;
        for p in super::super::mvar::shipped_variants() {
            let Ok(v) = super::super::mvar::parse_h3_variant(&p) else { continue };
            files += 1;
            for o in &v.objects {
                let mut add = |k: String| { let e = h.entry(k).or_insert_with(|| (0, format!("{} slot {} q {:?} {o:?}", p.file_name().unwrap().to_string_lossy(), o.slot, v.quota_of(o).map(|q| q.definition)))); e.0 += 1; };
                add(format!("flags {:#05x} placed {}", o.flags, o.placed));
                if o.placed { add(format!("mpflags {:#04x}", o.mp_flags)); if o.object_type == 1 { add(format!("clips {:3}", o.shared_storage)); } }
                if let Some(id) = o.parent { add(format!("PARENT type {} source {}", id >> 48 & 0xFF, id >> 56)); add(format!("PARENTB low {:x}", id & 0xFF)); }
            }
        }
        eprintln!("HIST {files} files");
        for (k, (n, e)) in h { eprintln!("HIST {k}: {n}{}", if k.starts_with("PARENT ") || k.starts_with("flags 0x1") || k.starts_with("flags 0x3") { format!("  e.g. {e}") } else { String::new() }); }
    }

    /// Probe (print-only, #[ignore]): every shipped record with a parent, both identifier byte orders,
    /// and which scenario placement of the map each one names.
    #[test]
    #[ignore]
    fn parent_probe() {
        use std::collections::BTreeMap;
        let mut seen: BTreeMap<(u32, u64, u16), (usize, usize, String)> = BTreeMap::new();
        for p in super::super::mvar::shipped_variants() {
            let Ok(v) = super::super::mvar::parse_h3_variant(&p) else { continue };
            for o in &v.objects { if o.parent.is_some() || o.flags & 0x300 != 0 {
                let e = seen.entry((v.map_id, o.parent.unwrap_or(0), o.flags)).or_insert((0, 0, String::new()));
                e.0 += 1; if o.placed { e.1 += 1; } if e.2.len() < 420 { e.2 += &format!("[{} s{} ver{} t{} {:.2?}] ", p.file_stem().unwrap().to_string_lossy(), o.slot, v.version, o.object_type, o.pos); }
            } }
        }
        for ((m, id, fl), (n, pl, ex)) in &seen { eprintln!("PAR map {m} id {id:016x} flags {fl:#05x} n {n} placed {pl} {ex}"); }
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            let d = c.data();
            let Some(sm) = c.find_tags(b"scnr").first().and_then(|&t| c.tag_meta(t)) else { continue };
            for t in super::super::objects::PLACEMENT_TABLES.iter() {
                let Some((n, o)) = c.block(sm + t.placements) else { continue };
                let pal = c.block(sm + t.palette);
                for i in 0..n { let e = o + i * t.stride;
                    let (uid, bsp, ty, src) = (d.u32_at(e + 0x38), d.i16_at(e + 0x3C), d.u8_at(e + 0x3E), d.u8_at(e + 0x3F));
                    let le = (src as u64) << 56 | (ty as u64) << 48 | ((bsp as u16) as u64) << 32 | uid as u64;
                    let hit = seen.keys().any(|k| k.1 == le || ((k.1 & 0xFF) << 56 | (k.1 >> 8 & 0xFF) << 48 | (k.1 >> 16 & 0xFFFF) << 32 | k.1 >> 32) == le);
                    if hit {
                        let tag = pal.and_then(|(np, po)| (d.i16_at(e) >= 0 && (d.i16_at(e) as usize) < np).then(|| c.tag_ref(po + d.i16_at(e) as usize * 0x10)).flatten()).map(|x| c.tag_name(x.1).to_string()).unwrap_or_default();
                        eprintln!("SCN {map} {} #{i} id {le:016x} pos {:.2?} hit {hit} {tag}", String::from_utf8_lossy(&t.class), [d.f32_at(e + 8), d.f32_at(e + 12), d.f32_at(e + 16)]);
                    } }
            }
        }
    }

    /// Probe (print-only, #[ignore]): every placeable teleporter with what it carries. The game reads
    /// that from the object's tag (sub_1801404B8): bit 0 set = no players, 1 / 2 / 3 = the vehicle
    /// types 6 / 7 / 8, 4 = loose weapons and grenades.
    #[test]
    #[ignore]
    fn teleporter_probe() {
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            for it in palette(&c) {
                let Some(m) = it.mp.filter(|m| (9..=11).contains(&m.object_type)) else { continue };
                eprintln!("TELE {} type {} pass {:#04x} shape {} {:?} {} | {}", p.file_stem().unwrap().to_string_lossy(), m.object_type, m.passability, m.boundary_shape, m.boundary, it.category, c.tag_name(it.tag));
            }
        }
    }

    /// Probe (print-only, #[ignore]): every scenario object that can move something (early mover,
    /// vehicle, machine) with its identifier, its model's root-node rotation, and whether the map's
    /// variant bounds hold the small coordinates a relative position is stored as.
    #[test]
    #[ignore]
    fn mover_probe() {
        let mut bounds = std::collections::BTreeMap::new();
        for p in super::super::mvar::shipped_variants() { if let Ok(v) = super::super::mvar::parse_h3_variant(&p) { bounds.entry(v.map_id).or_insert(v.bounds); } }
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            let d = c.data();
            let Some(sm) = c.find_tags(b"scnr").first().and_then(|&t| c.tag_meta(t)) else { continue };
            let id = d.i32_at(sm + 0x8);
            let mut out = Vec::new();
            for t in super::super::objects::PLACEMENT_TABLES.iter() {
                let (Some((n, o)), Some((np, po))) = (c.block(sm + t.placements), c.block(sm + t.palette)) else { continue };
                for i in 0..n { let e = o + i * t.stride;
                    let pi = d.i16_at(e); if pi < 0 || pi as usize >= np { continue; }
                    let Some((_, tag)) = c.tag_ref(po + pi as usize * 0x10) else { continue };
                    let fl = d.u16_at(c.tag_meta(tag).unwrap() + 2);
                    if fl & 0xC0 == 0 && &t.class != b"mach" { continue; }
                    let rot = super::super::objects::model_of(&c, tag).and_then(|m| c.tag_meta(m)).and_then(|m| c.block(m + 0x30)).filter(|b| b.0 > 0).map(|(k, b)| (k, [d.f32_at(b + 0x18), d.f32_at(b + 0x1C), d.f32_at(b + 0x20), d.f32_at(b + 0x24)]));
                    out.push(format!("  {} #{i} fl {fl:#x} src {} ty {} uid {:08x} pf {:#x} pos {:.1?} node0 {rot:.2?} {}", String::from_utf8_lossy(&t.class), d.u8_at(e + 0x3F), d.u8_at(e + 0x3E), d.u32_at(e + 0x38), d.u32_at(e + 4), [d.f32_at(e + 8), d.f32_at(e + 12), d.f32_at(e + 16)], c.tag_name(tag)));
                }
            }
            eprintln!("MOV {map} id {id} bounds {:.0?}", bounds.get(&(id as u32)));
            for l in out { eprintln!("MOV {l}"); }
        }
    }

    /// Probe (print-only, #[ignore]): the game reads only the datum at +0xC of the element an index
    /// lands on. Per map and class: tags in the map, tags the full-reference rule finds, and tags any
    /// exact datum (salt included) finds. Bipeds and projectiles are named.
    #[test]
    #[ignore]
    fn datum_reach_probe() {
        use std::collections::{BTreeMap, HashMap, HashSet};
        let maps = super::super::cache::installed_caches();
        let maps: Vec<_> = maps.into_iter().filter(|p| !p.file_stem().unwrap().to_string_lossy().chars().next().unwrap().is_ascii_digit()).collect();
        let lines = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| for part in 0..6 { let (maps, lines) = (&maps, &lines); s.spawn(move || for p in maps.iter().skip(part).step_by(6) {
            let Ok(c) = H3Cache::open(p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            let d = c.data();
            let Some(sm) = c.find_tags(b"scnr").first().and_then(|&t| c.tag_meta(t)) else { continue };
            // datum -> tag, learned from the references the cache itself stores
            let mut by: HashMap<u32, usize> = HashMap::new();
            for t in 0..c.tag_count() { if let Some(k) = c.tag_class(t) { if c.tag_meta(t).is_some() && (EXTRA_CLASSES.iter().any(|e| **e == k) || &k == b"proj" || &k == b"term") { by.insert(c.tag_datum(t), t); } } }
            let listed: HashSet<usize> = palette(&c).iter().map(|i| i.tag).collect();
            let mut bases = Vec::new();
            for kind in 8..=12u32 { if let Some((_, b)) = scenario_palette(&c, sm, kind) { bases.push((kind, b, 16usize)); } }
            for (b, &off) in SANDBOX_PALETTES.iter().enumerate() { if let Some((_, base)) = c.block(sm + off) { bases.push((b as u32 + 1, base, SANDBOX_ELEM)); } }
            let mut hit: BTreeMap<usize, Vec<(u32, i16)>> = BTreeMap::new();
            for &(k, base, el) in &bases { for i in i16::MIN..=i16::MAX { if i == -1 { continue; }
                let o = base as i64 + i as i64 * el as i64 + 0xC; if o < 0 || o as usize + 4 > d.len() { continue; }
                if let Some(&t) = by.get(&d.u32_at(o as usize)) { hit.entry(t).or_default().push((k, i)); }
            } }
            let mut n: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
            for &t in by.values() { let e = n.entry(String::from_utf8_lossy(&c.tag_class(t).unwrap()).into()).or_default(); e.0 += 1; if listed.contains(&t) { e.1 += 1; } if hit.contains_key(&t) { e.2 += 1; } }
            let mut l = vec![format!("DAT {map} {}", n.iter().map(|(k, v)| format!("{k} {}/{}/{}", v.0, v.1, v.2)).collect::<Vec<_>>().join("  "))];
            for (t, h) in &hit { let k = c.tag_class(*t).unwrap(); if &k == b"bipd" || &k == b"proj" || !listed.contains(t) { l.push(format!("DATN {map} {} {} listed {} hits {:?}", String::from_utf8_lossy(&k), c.tag_name(*t), listed.contains(t), &h[..h.len().min(3)])); } }
            lines.lock().unwrap().extend(l);
        }); });
        let mut l = lines.into_inner().unwrap(); l.sort();
        for x in l { eprintln!("{x}"); }
    }

    /// Probe (print-only, #[ignore]): what each row outside the Forge palette has to draw - model,
    /// triangles per part, render-method class / template / blend and the texture bound as its base.
    /// HMS_H3_PROBE_MVAR=<file> limits it to the objects of that variant.
    #[test]
    #[ignore]
    fn extra_rows_render_probe() {
        let only = std::env::var("HMS_H3_PROBE_MVAR").ok().map(|p| super::super::mvar::parse_h3_variant(std::path::Path::new(&p)).unwrap());
        for p in super::super::cache::installed_caches() {
            let Ok(c) = H3Cache::open(&p) else { continue };
            let map = p.file_stem().unwrap().to_string_lossy().into_owned();
            if only.is_some() && map != "guardian" { continue; }
            let items = palette(&c);
            if items.iter().all(|it| it.block >= 7) { continue; }
            for it in items.iter().filter(|it| it.block >= 7) {
                let mut at = String::new();
                if let Some(v) = &only {
                    let here: Vec<String> = v.placed().filter(|o| v.quota_of(o).map_or(false, |q| q.definition == it.definition)).map(|o| format!("({:.1},{:.1},{:.1})", o.pos[0], o.pos[1], o.pos[2])).collect();
                    if here.is_empty() { continue; }
                    at = here.join(" ");
                }
                let Some(mode) = it.mode_tag else { eprintln!("ROW {map} {} NOMODEL {at}", it.name); continue };
                let g = match super::super::scene::decode_model_geom(&c, mode) { Ok(g) => g, Err(e) => { eprintln!("ROW {map} {} DECODEFAIL {e} {at}", it.name); continue } };
                eprintln!("ROW {map} {} tris {} box {:.2?}..{:.2?} {at}", it.name, g.tri_count(), g.min.to_array(), g.max.to_array());
                for m in &g.meshes { for part in &m.parts {
                    let Some(rt) = usize::try_from(part.material).ok().and_then(|k| g.materials.get(k).copied().flatten()) else { eprintln!("   PART {} NOMATERIAL", part.index_count / 3); continue };
                    let mm = super::super::materials::load_material(&c, rt);
                    eprintln!("   PART {} {} {} opts {:?} blend {:?} base {} params {:?} floats {:?} anim {:?}", part.index_count / 3, String::from_utf8_lossy(&mm.class), mm.name.rsplit('\\').next().unwrap_or(""), mm.template_opts, mm.blend(),
                        mm.base.map_or("NONE", |b| c.tag_name(b).rsplit('\\').next().unwrap_or("")),
                        mm.params.iter().map(|(n, b)| format!("{n}={}", c.tag_name(*b).rsplit('\\').next().unwrap_or(""))).collect::<Vec<_>>(),
                        mm.floats.iter().map(|(n, v)| format!("{n}={v:.2?}")).collect::<Vec<_>>(), mm.anim.iter().map(|a| (a.kind, a.period, a.fn_type, a.value)).collect::<Vec<_>>());
                } }
            }
        }
    }

    /// #h3-ammo Every palette model decodes inside its own compression bounds on the maps that ship
    /// the flag-less compressed buffers (dome light, the ammo pickups).
    #[test]
    fn palette_models_decode_inside_their_bounds() {
        let mut flagless = 0;
        for map in ["zanzibar", "s3d_turf", "guardian"] {
            let Some(c) = maps_dir().map(|d| d.join(format!("{map}.map"))).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok()) else { continue };
            for it in palette(&c) {
                let Some(m) = it.mode_tag.and_then(|t| super::super::objects::load_model(&c, t).ok()) else { continue };
                for &i in &m.lod0_meshes {
                    let (Some(b), Ok(Some(dm))) = (m.mesh_bounds(i), super::super::objects::decode_model_mesh(&c, &m, i)) else { continue };
                    if b.pos_max == b.pos_min { continue; }
                    if b.flags & 1 == 0 { flagless += 1; }
                    let ok = dm.verts.iter().all(|v| (0..3).all(|k| v.pos[k] >= b.pos_min[k] - 1e-2 && v.pos[k] <= b.pos_max[k] + 1e-2));
                    assert!(ok, "{map}: {} mesh {i} decodes outside its bounds (flags {})", it.name, b.flags);
                }
            }
        }
        eprintln!("{flagless} flag-less compressed meshes");
        assert!(flagless > 0 || maps_dir().is_none(), "the gate met none of the models it is for");
    }

    /// Probe (print-only, #[ignore]): palette row names against their multiplayer object type, to
    /// pin the type numbering the property labels depend on.
    #[test]
    #[ignore]
    fn palette_type_probe() {
        use std::collections::BTreeMap;
        let mut by_type: BTreeMap<u8, Vec<String>> = BTreeMap::new();
        for c in super::super::cache::installed_caches().into_iter().take(40) {
            let Ok(cache) = H3Cache::open(&c) else { continue };
            for it in palette(&cache) {
                let e = by_type.entry(it.object_type()).or_default();
                if e.len() < 7 && !e.contains(&it.name) { e.push(format!("{}:{}", it.category, it.name)); }
            }
        }
        for (t, names) in &by_type { eprintln!("PTYPE {t:>2}: {}", names.join(" | ")); }
    }
}
