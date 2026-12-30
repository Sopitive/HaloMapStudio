//! The run-time minimum and maximum of a Halo 3 palette item (its quota row), and what they do.
//!
//! In a match each placed weapon, vehicle, piece of equipment or crate has a spawner (halo3.dll
//! `c_candy_spawner`). Once its object is gone, or has been moved from its place, the spawner makes a new one if
//! * fewer of the item exist than the maximum (0 = no maximum), and
//! * its respawn timer ran out, or fewer exist than the minimum (`quotas_permit_spawn`).
//! The object then appears at the place of that item that has been waiting longest past its timer
//! (`try_to_spawn_new_object`), so with more places than the maximum the item moves from place to place.
//! A "unique" object is counted by itself (`get_active_object_count`): both numbers then hold for each place.
//! A respawn time of 0 removes the spawner, whatever the minimum.
//!
//! Forge keeps minimum <= placed <= maximum. A match does the same, but only for a row whose stored count
//! differs from what it counts (`recalculate_quota`), so a file with the right count may go outside that.

use std::collections::HashMap;

use super::scenario::is_scenario_datum;
use super::edit::{MP_NOT_AT_START, MP_UNIQUE};
use super::mvar::H3Quota;
use crate::objinfo::ObjectInfo;
use eframe::egui;

/// What the user set for an item; None = follow the number placed, as Forge does.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ItemLimits { pub min: Option<u8>, pub max: Option<u8> }

pub type LimitMap = HashMap<u32, ItemLimits>;

/// Asked for by the Properties panel, carried out after it is drawn.
#[derive(Clone, Copy, Debug)]
pub enum LimitEdit { Min(u8), Max(u8), Rotate(bool) }

/// The object classes the game respawns (`monitor_object`'s mask 0x40E).
pub fn respawns(class: [u8; 4]) -> bool { matches!(&class, b"vehi" | b"weap" | b"eqip" | b"bloc") }

/// Bring a quota row in line with `n` objects of it (`before` in the source file, whose row is `src`).
/// A row nobody touched stays as read.
pub fn settle(q: &mut H3Quota, src: Option<&H3Quota>, before: u32, n: u32, set: Option<&ItemLimits>, fresh: bool) {
    if set.is_none() && n == before && !fresh { return; }
    let count = n.min(255) as u8;
    // the file already goes outside Forge's range, and in game that holds: somebody meant it
    let exact = !fresh && src.map_or(false, |s| s.placed_on_map as u32 == before && before > 0);
    let (low_max, high_min) = (exact && q.maximum > 0 && (q.maximum as u32) < before, exact && q.minimum as u32 > before);
    if fresh { q.minimum = 0; q.maximum = 0; }
    if !low_max && (q.maximum as u32 <= n || q.maximum as u32 == before) { q.maximum = count; }
    if !high_min { q.minimum = q.minimum.min(count); }
    if let Some(s) = set {
        if let Some(m) = s.min { q.minimum = m; }
        if let Some(m) = s.max { q.maximum = m; }
    }
    // exact, or the match would clamp the two
    q.placed_on_map = count;
}

/// One plain line on what the numbers do for `n` placed objects.
pub fn explain(min: u8, max: u8, n: usize, respawn: u8, unique: bool) -> String {
    if respawn == 0 { return "Respawn time 0: this one never comes back.".into(); }
    if unique { return "Unique: both numbers count for each of these by itself.".into(); }
    let (lo, hi) = (min as usize, max as usize);
    let mut s = if max == 0 { "No maximum: a new one spawns even while the last is still being carried around.".to_string() }
        else if hi < n { format!("At most {hi} of the {n} once the match is running; the next one appears at the place that has waited longest.") }
        else if hi > n { format!("Up to {hi} can exist: {} more than placed, when some are carried off.", hi - n) }
        else { String::new() };
    let t = if lo == 0 { "Each comes back after its respawn time.".to_string() }
        else if lo > n { format!("Moving one spawns another at once, until there are {}.", if max == 0 { lo } else { lo.min(hi) }) }
        else if lo == n { "Each comes back at once.".to_string() }
        else { format!("Comes back at once while fewer than {lo} are left, else after its respawn time.") };
    if !s.is_empty() { s.push(' '); }
    s + &t
}

impl crate::App {
    /// The palette item (quota definition) an object is counted under.
    pub(crate) fn h3_definition_of(&self, datum: u32) -> Option<u32> {
        let (_, v) = self.h3_scene.as_ref()?.variant()?;
        match self.h3_edit.src.get(&datum) {
            Some(r) => usize::try_from(r.quota).ok().and_then(|q| v.quotas.get(q)).map(|q| q.definition),
            None => self.h3_edit.placed_rows.get(&datum).and_then(|&row| self.h3_edit.items.get(row)).map(|r| r.definition),
        }
    }

    pub(crate) fn h3_same_item(&self, def: u32) -> Vec<u32> {
        let of = |o: &&ObjectInfo| self.h3_definition_of(o.datum) == Some(def);
        self.mvar_objects.iter().chain(self.local_objects.iter()).filter(of).map(|o| o.datum).collect()
    }

    /// (minimum, maximum) a save would write for an item now.
    pub(crate) fn h3_item_limits(&self, def: u32) -> Option<(u8, u8)> {
        let (_, v) = self.h3_scene.as_ref()?.variant()?;
        let i = v.quotas.iter().position(|q| q.definition == def);
        let src = i.map(|i| &v.quotas[i]);
        let mut q = src.cloned().unwrap_or(H3Quota { definition: def, minimum: 0, maximum: 0, placed_on_map: 0, maximum_allowed: 0, price: 0.0 });
        let before = i.map_or(0, |i| v.objects.iter().filter(|r| r.quota == i as i32 && super::edit::counts_toward_quota(r)).count()) as u32;
        let fresh = self.current_variant_path.is_none() && self.new_variant_template.is_some();
        settle(&mut q, src, before, self.h3_same_item(def).len() as u32, self.h3_edit.limits.get(&def), fresh);
        Some((q.minimum, q.maximum))
    }

    /// The item of an object the game respawns, or why it has no run-time limits.
    fn h3_limited_item(&self, datum: u32) -> Result<u32, String> {
        let class = self.h3_tag_of(datum).zip(self.h3_scene.as_ref()).and_then(|(t, s)| s.cache().tag_class(t)).ok_or("no such Halo 3 object")?;
        if !respawns(class) { return Err("the game respawns only weapons, vehicles, equipment and crates".into()); }
        if is_scenario_datum(datum) && matches!(&class, b"vehi" | b"weap") { return Err("the map's own weapons and vehicles take these numbers from the map, not from the variant".into()); }
        self.h3_definition_of(datum).ok_or_else(|| "this object belongs to no palette item".into())
    }

    fn h3_rotates(&self, def: u32) -> bool {
        let all = self.h3_same_item(def);
        all.len() > 1 && self.h3_item_limits(def) == Some((1, 1)) && all.iter().all(|d| self.mvar_meta.get(d).map_or(false, |m| m.placement & (MP_NOT_AT_START | MP_UNIQUE) == MP_NOT_AT_START))
    }

    pub(crate) fn h3_limit(&mut self, datum: u32, e: LimitEdit) -> Result<String, String> {
        let def = self.h3_limited_item(datum)?;
        let all = self.h3_same_item(def);
        let n = all.len();
        let l = self.h3_edit.limits.entry(def).or_default();
        match e {
            LimitEdit::Min(v) => l.min = Some(v),
            // the number placed is what it follows anyway: placing one more then raises it
            LimitEdit::Max(v) => l.max = (v as usize != n).then_some(v),
            LimitEdit::Rotate(on) => {
                if on && n < 2 { return Err("place it in at least two spots first".into()); }
                if on && all.iter().any(|d| is_scenario_datum(*d)) { return Err("the map has some of these itself: delete those first".into()); }
                *l = if on { ItemLimits { min: Some(1), max: Some(1) } } else { ItemLimits { min: Some(0), max: None } };
                for d in all { if let Some(m) = self.mvar_meta.get_mut(&d) {
                    if on { m.placement = (m.placement | MP_NOT_AT_START) & !MP_UNIQUE; if m.respawn == 0 { m.respawn = 30; } } else { m.placement &= !MP_NOT_AT_START; }
                } }
            }
        }
        let (min, max) = self.h3_item_limits(def).unwrap_or_default();
        Ok(format!("run-time minimum {min}, maximum {max} for all {n} of this item"))
    }

    pub(crate) fn h3_run_limit_request(&mut self, datum: u32) {
        let Some(e) = self.h3_edit.limit_request.take() else { return };
        if self.prop_snapshotted_for != Some(datum) || matches!(e, LimitEdit::Rotate(_)) { self.push_edit_undo(); self.prop_snapshotted_for = Some(datum); }
        self.spawn_status = match self.h3_limit(datum, e) { Ok(s) | Err(s) => s };
    }

    /// `set <datum> runtime_min|runtime_max|rotate <value>`; None = not one of these fields.
    pub(crate) fn h3_set_limit(&mut self, datum: u32, field: &str, value: &str) -> Option<Result<String, String>> {
        let v = value.trim().to_lowercase();
        let num = || v.parse::<u8>().map_err(|_| format!("{field} needs a whole number (0..255)"));
        let e = match field {
            "runtime_min" | "runtime_minimum" => num().map(LimitEdit::Min),
            "runtime_max" | "runtime_maximum" => num().map(LimitEdit::Max),
            "rotate" => match v.as_str() { "on" | "true" | "1" => Ok(LimitEdit::Rotate(true)), "off" | "false" | "0" => Ok(LimitEdit::Rotate(false)), _ => Err("rotate needs on or off".into()) },
            _ => return None,
        };
        Some(e.and_then(|e| self.h3_limit(datum, e)))
    }

    /// Properties-panel rows: the item's run-time limits.
    pub(crate) fn h3_rows_limits(&self, ui: &mut egui::Ui, datum: u32, m: &crate::ObjMeta) {
        if m.placement & MP_NOT_AT_START != 0 && m.respawn == 0 {
            ui.label("");
            crate::h3::app::grid_note(ui, "Not placed at start and respawn time 0: it will never appear.");
            ui.end_row();
        }
        let Ok(def) = self.h3_limited_item(datum) else { return };
        let (Some((min, max)), n) = (self.h3_item_limits(def), self.h3_same_item(def).len()) else { return };
        let ask = |e| self.h3_edit.limit_request.set(Some(e));
        ui.label("run-time minimum").on_hover_text("For every object of this item. While fewer than this many exist, the next one skips its respawn time. It may be more than you placed.");
        let mut v = min;
        if ui.add(egui::DragValue::new(&mut v).range(0..=255).speed(0.1)).changed() { ask(LimitEdit::Min(v)); }
        ui.end_row();
        ui.label("run-time maximum").on_hover_text("For every object of this item. No more respawn while this many exist, carried ones included. 0 = no maximum. It follows the number you place until you change it, and may be less than that.");
        let mut v = max;
        if ui.add(egui::DragValue::new(&mut v).range(0..=255).speed(0.1)).changed() { ask(LimitEdit::Max(v)); }
        ui.end_row();
        ui.label("");
        ui.vertical(|ui| {
            ui.small(explain(min, max, n, m.respawn, m.placement & MP_UNIQUE != 0));
            let mut on = self.h3_rotates(def);
            if (n > 1 || on) && ui.checkbox(&mut on, format!("one at a time, moving between its {n} places")).on_hover_text("Only one exists in the match. When it is gone, the next appears at the place that has waited longest.").changed() { ask(LimitEdit::Rotate(on)); }
        });
        ui.end_row();
    }

    pub(crate) fn h3_limits_line(&self, datum: u32) -> String {
        let Ok(def) = self.h3_limited_item(datum) else { return String::new() };
        let Some((min, max)) = self.h3_item_limits(def) else { return String::new() };
        format!("  runtime_min={min} runtime_max={max} rotate={} ({} placed)\n", if self.h3_rotates(def) { "on" } else { "off" }, self.h3_same_item(def).len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{app::*, cache::*, edit::*, mvar::*, palette::*};

    fn q(min: u8, max: u8, placed: u8) -> H3Quota { H3Quota { definition: 1, minimum: min, maximum: max, placed_on_map: placed, maximum_allowed: 8, price: 1.0 } }

    #[test]
    fn limits_follow_the_count_unless_set() {
        let run = |src: H3Quota, before, n, set: Option<ItemLimits>| { let mut o = src.clone(); settle(&mut o, Some(&src), before, n, set.as_ref(), false); (o.minimum, o.maximum, o.placed_on_map) };
        assert_eq!(run(q(0, 0, 9), 2, 2, None), (0, 0, 9), "untouched rows stay as read");
        assert_eq!(run(q(0, 0, 0), 0, 3, None), (0, 3, 3), "a new item gets a maximum, else spares pile up");
        assert_eq!(run(q(1, 2, 2), 2, 4, None), (1, 4, 4));
        assert_eq!(run(q(3, 3, 3), 3, 1, None), (1, 1, 1));
        assert_eq!(run(q(0, 7, 2), 2, 4, None), (0, 7, 4), "room somebody left stays");
        assert_eq!(run(q(1, 1, 3), 3, 4, None), (1, 1, 4), "a rotation read from a file survives one more place");
        assert_eq!(run(q(0, 1, 0), 3, 4, None), (0, 4, 4), "a wrong stored count means the game would have clamped it");
        assert_eq!(run(q(0, 3, 3), 3, 3, Some(ItemLimits { min: Some(6), max: Some(8) })), (6, 8, 3));
    }

    /// Guardian with `rows` = (palette name, places, limits, placed at start), as a save writes it.
    fn with_items(rows: &[(&str, &[[f32; 3]], ItemLimits, bool)]) -> Option<(std::path::PathBuf, H3Variant, Vec<H3VariantObject>, Vec<H3PaletteItem>)> {
        let c = maps_dir().map(|d| d.join("guardian.map")).filter(|p| p.is_file()).and_then(|p| H3Cache::open(&p).ok())?;
        let f = shipped_variants().into_iter().find(|p| p.file_name().map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("h3_hardcoreGuardian.mvar")))?;
        let v = parse_h3_variant(&f).unwrap();
        let items = palette(&c);
        let set = variant_to_editor(&c, &items, &v);
        let (mut live, mut metas, mut limits) = (Vec::new(), HashMap::new(), LimitMap::new());
        for (name, places, l, start) in rows {
            let row = items.iter().position(|i| i.name == *name).unwrap_or_else(|| panic!("{name}: {:?}", items.iter().filter(|i| i.block < 7).map(|i| &i.name).collect::<Vec<_>>()));
            assert!(respawns(c.tag_class(items[row].tag).unwrap()));
            limits.insert(items[row].definition, *l);
            for at in places.iter() {
                let mut om = obj_meta_from_h3(&new_placement_meta(&items[row]), *at);
                om.respawn = 10;
                if !start { om.placement |= MP_NOT_AT_START; }
                let d = 0xD900_0000 + live.len() as u32;
                metas.insert(d, live_meta_of(&om, TEAM_NEUTRAL, Some(row)));
                live.push(ObjectInfo { datum: d, type_sig: 0, sig0: 0, sig1: 0, pos: *at, health: 1.0, shield: 1.0, mode_tag: 0, fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], attached: [0; 8], primary_tag: h3_tag(items[row].tag), variant_name_sid: 0 });
            }
        }
        let (v2, list, _) = build_h3_save_list_with(&v, &items, &set.src, &set.objects, &live, &set.kept, &set.scn, &metas, false, &limits);
        Some((f, v2, list, items))
    }

    #[test]
    fn limits_reach_the_file_with_an_exact_count() {
        let at = |k: f32| [1.0 + k, -10.0, 17.0];
        let Some((f, v2, list, items)) = with_items(&[("rocket_launcher", &[at(0.0), at(1.0), at(2.0)], ItemLimits { min: Some(1), max: Some(1) }, false)]) else { return };
        let out = std::env::temp_dir().join(format!("hms_limits_{}.mvar", std::process::id()));
        save_h3_variant(&f, &out, &v2, &list, None).unwrap();
        let back = parse_h3_variant(&out).unwrap();
        let _ = std::fs::remove_file(&out);
        let def = items.iter().find(|i| i.name == "rocket_launcher").unwrap().definition;
        let i = back.quotas.iter().position(|q| q.definition == def).unwrap();
        let n = back.objects.iter().filter(|o| o.quota == i as i32 && counts_toward_quota(o)).count();
        let q = &back.quotas[i];
        assert!(n >= 3 && (q.minimum, q.maximum, q.placed_on_map as usize) == (1, 1, n), "{q:?} for {n}");
        assert_eq!(back.objects.iter().filter(|o| o.quota == i as i32 && o.mp_flags & MP_NOT_AT_START != 0 && o.spawn_time == 10).count(), 3);
    }

    /// Writes the respawn trial variant for the game: HMS_H3_TRIAL_OUT=<new file>.
    #[test]
    #[ignore]
    fn write_respawn_trial_variant() {
        let out = std::path::PathBuf::from(std::env::var("HMS_H3_TRIAL_OUT").expect("HMS_H3_TRIAL_OUT"));
        assert!(!out.exists(), "{} exists", out.display());
        let c = maps_dir().map(|d| H3Cache::open(&d.join("guardian.map")).unwrap()).unwrap();
        let f = shipped_variants().into_iter().find(|p| p.file_name().map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("h3_hardcoreGuardian.mvar"))).unwrap();
        // where the map's own spawn points stand: open floor
        let v = parse_h3_variant(&f).unwrap();
        let set = variant_to_editor(&c, &palette(&c), &v);
        let mut spots: Vec<[f32; 3]> = Vec::new();
        for o in &set.objects {
            if set.meta.get(&o.datum).map_or(true, |m| m.object_type != 12) { continue; }
            if spots.iter().all(|s| (0..3).map(|k| (s[k] - o.pos[k]).powi(2)).sum::<f32>() > 16.0) { spots.push(o.pos); }
        }
        assert!(spots.len() >= 7, "{} spots", spots.len());
        let up = |s: &[f32; 3], dx: f32| [s[0] + dx, s[1], s[2] + 0.4];
        let rockets: Vec<_> = spots[..3].iter().map(|s| up(s, 0.0)).collect();
        let frags: Vec<_> = (0..3).map(|k| up(&spots[3], k as f32 * 0.8 - 0.8)).collect();
        let sword = [up(&spots[4], 0.0)];
        let (f, v2, list, _) = with_items(&[
            ("rocket_launcher", &rockets, ItemLimits { min: Some(1), max: Some(1) }, false),
            ("firebomb_grenade", &frags, ItemLimits { min: Some(3), max: None }, true),
            ("energy_blade", &sword, ItemLimits { min: Some(4), max: Some(4) }, true),
        ]).unwrap();
        for (what, want) in [("rocket_launcher", 3), ("firebomb_grenade", 3), ("energy_blade", 1)] {
            let def = palette(&c).iter().find(|i| i.name == what).unwrap().definition;
            let i = v2.quotas.iter().position(|q| q.definition == def).unwrap();
            assert_eq!(list.iter().filter(|r| r.quota == i as i32 && counts_toward_quota(r)).count(), want, "{what}: the canvas has its own");
        }
        let ed = H3HeaderEdits { name: Some("Respawn tricks".into()), description: Some("Rotating rockets, instant firebombs, multiplying sword".into()), author: Some("HMS".into()) };
        save_h3_variant(&f, &out, &v2, &list, Some(&ed)).unwrap();
        for (n, p) in [("rockets (one at a time)", &rockets[..]), ("firebombs (instant)", &frags[..]), ("sword (multiplies to 4)", &sword[..])] { eprintln!("TRIAL {n} at {p:.1?}"); }
    }
}
