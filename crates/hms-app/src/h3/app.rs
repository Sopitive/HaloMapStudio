//! The `App` side of the Halo 3 editor (the h4_app.rs counterpart, kept under h3/): the editor
//! scene install, the palette panel rows, the variant's objects as editor objects, placing a
//! palette row, the duplicate hook and File > Save / Save As. #h3-edit
//!
//! The shared editor state (`mvar_objects` / `local_objects` / `mvar_meta` / `mvar_colors` /
//! `static_palette*` / `current_variant_path`) is filled exactly like the Halo 4 path fills it,
//! so every verb, panel and undo step works unchanged; the Halo 3-only state is `H3EditState`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use eframe::egui;
use crate::objinfo::ObjectInfo;

use super::edit::{H3EditorSet, H3SaveReport, h3_tag, variant_to_editor, H3LiveMeta, ScnEntry, StorageRole, H3_MARKER_TAG, MP_EDIT_MASK, MP_SYMMETRY_MASK, MP_NOT_AT_START, MP_UNIQUE, MP_PHYSICS_MASK, MP_FIXED, MP_PHASED, NEW_SLOT};
use super::scenario::{is_scenario_datum, SLOT_SCENARIO};
use super::edit_scene::{H3EditorAssets, H3ObjectScene};
use super::mvar::{parse_h3_variant, save_h3_variant, H3HeaderEdits, H3Variant, H3VariantObject};
use super::palette::{item_of_quota, palette, H3PaletteItem};
use crate::{App, BspWarnAction, ObjMeta};

/// What `h3_build_save` hands back (see there).
pub(crate) struct H3Built {
    pub src: std::path::PathBuf,
    /// The source variant as read from disk.
    pub source: H3Variant,
    /// The variant to encode.
    pub v: H3Variant,
    pub list: Vec<H3VariantObject>,
    pub report: H3SaveReport,
    /// Slot per editor object.
    pub slots: HashMap<u32, usize>,
}

/// The save check's findings, shown by `h3_save_window_ui`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct H3SaveGate {
    /// Datums outside the variant bounds ("Save anyway" CLAMPS them).
    pub out_of_bounds: Vec<u32>,
    /// (palette name, objects placed, the quota's `maximum_allowed`).
    pub over_quota: Vec<(String, u32, u8)>,
    /// Objects past the 640 slots, and objects with no palette row: both dropped by the save.
    pub no_slot: usize,
    pub unsaveable: usize,
}

impl H3SaveGate {
    pub fn is_clean(&self) -> bool {
        self.out_of_bounds.is_empty() && self.over_quota.is_empty() && self.no_slot == 0 && self.unsaveable == 0
    }

    pub(crate) fn from_built(b: &H3Built, items: &[H3PaletteItem]) -> Self {
        let name_of = |qi: usize| -> String {
            b.v.quotas.get(qi).and_then(|q| item_of_quota(items, q)).and_then(|i| items.get(i)).map(|it| it.name.clone())
                .unwrap_or_else(|| format!("quota #{qi}"))
        };
        H3SaveGate {
            out_of_bounds: b.report.out_of_bounds.clone(),
            over_quota: b.report.over_quota.iter().map(|&(qi, n, allowed)| (name_of(qi), n, allowed)).collect(),
            no_slot: b.report.over_slot_cap,
            unsaveable: b.report.unsaveable,
        }
    }
}

/// The save-time fields an editor object contributes to its record: team (from the colour map),
/// spawn time, boundary, and the two role-dependent ones (`shared_storage` lives in whichever
/// panel field names its role for this object type; the symmetry bits in `placement`).
pub fn live_meta_of(om: &ObjMeta, team: u8, palette_item: Option<usize>) -> H3LiveMeta {
    let shared = match StorageRole::of(om.cached_type) {
        StorageRole::SpareClips => Some(om.weapon_clips),
        StorageRole::TeleporterChannel => Some(om.tele_channel),
        StorageRole::SpawnOrder => Some(om.spawn_seq.clamp(0, 255) as u8),
        StorageRole::None => None,
    };
    H3LiveMeta {
        team, spawn_time: om.respawn, boundary_shape: om.boundary_shape, boundary_q: om.boundary, palette_item,
        shared_storage: shared, mp_bits: Some(om.placement & MP_EDIT_MASK), engine: Some(om.h3_engine),
        // detached by the editor / attached; a parent the map lacks leaves the record alone
        link: match (om.h3_link, om.h3_unlinked) { (Some(l), _) => Some(Some(l)), (None, true) => Some(None), (None, false) => None },
    }
}

const HELD_TOO_FAR: &str = ". It is more than 3 units from the middle of it, so other players will see it in the wrong place";

/// What the attach row of the Properties panel asked for (carried out after the panel is drawn).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinkTo {
    Nothing,
    Object(u64),
    /// The parent it has: only "moves with it" changes.
    Same,
    /// Everything else selected, to the object the panel shows.
    Here,
    /// Whatever stores its angle exactly.
    Exact,
}

#[derive(Default)]
pub struct H3EditState {
    /// The sound being previewed, and what each object definition asked about so far plays. #h3-sound
    pub sound: super::sound::H3SoundPreview,
    pub sounds_of: HashMap<usize, Vec<super::sound::Layer>>,
    /// The effects running in the viewport and in the palette thumbnail (with where that object stands). #h3-effects
    pub effects: super::effects::H3Effects,
    pub preview_effects: super::effects::H3Effects,
    pub preview_at: glam::Vec3,
    /// The run-time minimum / maximum set per palette item (quota definition). #h3-limits
    pub limits: super::limits::LimitMap,
    pub limit_request: std::cell::Cell<Option<super::limits::LimitEdit>>,
    pub link_request: std::cell::Cell<Option<(LinkTo, bool)>>,
    /// What is typed in the attach list's search field.
    pub link_search: RefCell<String>,
    /// The palette rows, parallel to `App.static_palette`.
    pub items: Vec<H3PaletteItem>,
    /// datum -> the source `.mvar` record (loaded objects; a placed row gets one on its first save).
    pub src: HashMap<u32, H3VariantObject>,
    /// Records a save carries verbatim (scenario slots the editor does not own, unresolved placements).
    pub kept: Vec<H3VariantObject>,
    /// The base map's own objects (scenario.rs): every managed scenario slot, live or deleted.
    pub scn: Vec<ScnEntry>,
    /// The load left the base map's own variant slots out of the static scenery, so the editor
    /// must hold them (set by `h3_install_editor_scene`).
    pub scenario_owned: bool,
    /// The map's own objects a variant object can be attached to (link.rs). #h3-link
    pub anchors: Vec<super::link::Anchor>,
    /// Palette row of every NEW placement (datum -> row), until it is saved.
    pub placed_rows: HashMap<u32, usize>,
    pub last_save_note: RefCell<String>,
    /// The slot the last save gave each editor object (`h3_resync_after_save`).
    pub last_save_slots: RefCell<HashMap<u32, usize>>,
    /// The save check holding a Save / Save As until the window decides.
    pub save_pending: Option<(BspWarnAction, H3SaveGate)>,
    /// Set for the one re-entry "Save anyway" makes, so the gate lets it through.
    pub save_skip_once: bool,
}

/// `ObjMeta` of a Halo 3 record: the shared fields under their Reach names (folder = quota,
/// respawn = spawn time, cached_type = multiplayer object type, boundary = the raw 16-bit quanta).
pub fn obj_meta_from_h3(m: &super::edit::H3ObjMeta, pos: [f32; 3]) -> ObjMeta {
    let role = StorageRole::of(m.object_type);
    ObjMeta {
        name: m.name.clone(),
        folder: m.quota.clamp(0, 0xFFFE) as u16,
        item: 0,
        pos,
        team: m.team,
        color: -1,
        cached_type: m.object_type,
        spawn_seq: if role == StorageRole::SpawnOrder { m.shared_storage as i32 } else { 0 },
        respawn: m.spawn_time,
        label_idx: 0xFFFF,
        label: String::new(),
        placement: m.mp_flags,
        h3_engine: m.game_engine_flags,
        h3_link: m.link,
        h3_unlinked: false,
        boundary_shape: m.boundary_shape,
        boundary: m.boundary_q,
        // the record's shared byte lands in the field that names its role for this object type
        weapon_clips: if role == StorageRole::SpareClips { m.shared_storage } else { 0 },
        tele_channel: if role == StorageRole::TeleporterChannel { m.shared_storage } else { 0 },
        tele_passability: 0,
        location_name: 0xFFFF,
        spawn_rel: -1,
        slot: if m.slot == NEW_SLOT { 0xFFFF } else { m.slot.min(0xFFFE) as u16 },
        flags: Default::default(),
        h4: None,
    }
}

/// A sentence in a grid cell, wrapped to the panel: grid cells do not wrap by themselves, and one long line
/// would hold the whole panel open at its width.
pub(crate) fn grid_note(ui: &mut egui::Ui, text: &str) {
    ui.add(egui::Label::new(egui::RichText::new(text).small()).wrap());
}

impl App {
    /// The load worker's assets -> the editor scene + the palette panel + the variant's objects.
    /// Returns the placed count.
    pub(crate) fn h3_install_editor_scene(&mut self, assets: H3EditorAssets) -> usize {
        let (canvas, owned) = (assets.canvas.clone(), assets.scenario_owned);
        let es = H3ObjectScene::new(assets, &self.render_state.device, &self.render_state.queue);
        self.h3_scene = Some(Box::new(es));
        self.h3_edit = H3EditState { scenario_owned: owned, ..Default::default() };
        self.h3_fill_palette();
        self.local_objects.clear();
        self.mvar_objects.clear();
        self.mvar_colors.clear();
        self.mvar_meta.clear();
        self.mvar_unresolved.clear();
        self.mvar_labels.clear();
        self.next_local_datum = 0xF000_0000;
        let n = self.h3_render_variant_objects();
        if self.h3_scene.as_ref().and_then(|s| s.variant()).is_none() {
            self.current_variant_path = None;
            self.loaded_map_id = self.selected_map.and_then(|i| self.map_candidates.get(i)).and_then(|c| c.map_id)
                .or_else(|| crate::mapcat::read_map_id(Path::new(&self.map_path)));
            // #h3-scenario No variant open: start from a blank canvas, so the base map's own
            // objects are editor objects (selectable, deletable) and what is drawn is what a save
            // writes. Placing used to adopt a shipped variant silently while the scenery stayed a
            // static, unselectable backdrop.
            if let Some((tpl, v)) = canvas {
                if let Err(e) = self.h3_adopt_variant(&tpl, v, true) { self.spawn_status = format!("Blank canvas: {e}"); }
            }
        }
        n
    }

    /// The map's sandbox palette -> `static_palette*` rows ("Category · name") + `h3_edit.items`.
    pub(crate) fn h3_fill_palette(&mut self) {
        let Some(es) = self.h3_scene.as_ref() else { return };
        let items = palette(es.cache());
        let mut static_pal: Vec<(u32, String)> = Vec::with_capacity(items.len());
        let mut cat: Vec<u32> = Vec::with_capacity(items.len());
        let mut catname: Vec<String> = Vec::with_capacity(items.len());
        for it in &items {
            static_pal.push((h3_tag(it.tag), format!("{} \u{b7} {}", it.category, it.name)));
            cat.push(it.block as u32);
            catname.push(it.category.to_string());
        }
        log::info!("h3 palette: {} rows, {} of them outside the Forge palette", items.len(), items.iter().filter(|it| it.block >= super::palette::CATEGORY_MAP_OBJECTS).count());
        self.static_palette = static_pal;
        self.static_palette_cat = cat;
        self.static_palette_catname = catname;
        self.static_palette_variant = vec![0; items.len()];
        self.selected_static_pal = if items.is_empty() { None } else { Some(0) };
        self.h3_edit.items = items;
    }

    /// Palette row whose name contains `needle` (lower-case substring), for `place <name>`.
    pub(crate) fn h3_palette_index_by_raw(&self, needle: &str) -> Option<usize> {
        if !self.h3_active { return None; }
        self.h3_edit.items.iter().position(|it| it.name.to_lowercase().contains(needle))
    }

    /// A loaded set of records -> the shared editor state (`mvar_objects` / `mvar_colors` /
    /// `mvar_meta`) and the Halo 3 state beside it. Replaces whatever was there.
    fn h3_apply_set(&mut self, set: H3EditorSet) {
        let meta: HashMap<u32, ObjMeta> = set.meta.iter().map(|(&d, m)| {
            let pos = set.objects.iter().find(|o| o.datum == d).map(|o| o.pos).or_else(|| set.src.get(&d).map(|r| r.pos)).unwrap_or_default();
            (d, obj_meta_from_h3(m, pos))
        }).collect();
        self.mvar_objects = set.objects;
        self.mvar_colors = set.colors;
        self.mvar_meta = meta;
        self.mvar_unresolved.clear();
        self.h3_edit.src = set.src;
        self.h3_edit.kept = set.kept;
        self.h3_edit.scn = set.scn;
        self.h3_edit.anchors = set.anchors;
    }

    /// The open variant's records -> editor objects (the Halo 3 `render_variant_objects`).
    pub(crate) fn h3_render_variant_objects(&mut self) -> usize {
        let Some((path, v)) = self.h3_scene.as_ref().and_then(|s| s.variant()).map(|(p, v)| (p.clone(), v.clone())) else { return 0 };
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        self.variant_title = v.header.name.clone();
        self.variant_description = v.header.description.clone();
        self.variant_author = v.header.author.clone();
        self.variant_editor = String::new();
        self.variant_header_dirty = false;
        self.local_objects.clear();
        self.clear_selection_state();
        let t0 = std::time::Instant::now();
        let Some(es) = self.h3_scene.as_ref() else { return 0 };
        let set = variant_to_editor(es.cache(), &self.h3_edit.items, &v);
        let placed = set.objects.iter().filter(|o| !is_scenario_datum(o.datum)).count();
        let (marker_only, unresolved) = (set.marker_only, set.unresolved);
        let (own, deleted) = (set.objects.len() - placed, set.scn.len() - (set.objects.len() - placed));
        self.h3_apply_set(set);
        self.h3_edit.placed_rows.clear();
        self.h3_edit.limits.clear();
        self.apply_pending_obj_flags();
        self.current_variant_path = Some(path.clone());
        self.new_variant_template = None;
        self.loaded_map_id = Some(v.map_id);
        self.variant_retry = None;
        crate::mapcat::save_last_variant(&path.to_string_lossy());
        self.note_recent_variant(&path); // File ▸ Open recent (main.rs / recent.rs)
        let own_note = if self.h3_edit.scn.is_empty() { String::new() } else {
            format!(" plus the map's own {own} objects ({deleted} deleted by this variant), all editable")
        };
        self.spawn_status = format!("{name}: {placed} Halo 3 forge objects{own_note} ({marker_only} marker-only, {unresolved} unresolved - kept as read) in {} ms.",
            t0.elapsed().as_millis());
        log::info!("{}", self.spawn_status);
        if placed > 0 { self.rebuild_overlays(); }
        placed
    }

    /// Place palette row `i` at `pos`: an editor object now, its `.mvar` record (palette.rs
    /// `instantiate`, quota appended when the table lacks it) at save time.
    pub(crate) fn h3_place_palette_item(&mut self, i: usize, pos: glam::Vec3) -> Result<(u32, String), String> {
        let it = self.h3_edit.items.get(i).cloned().ok_or_else(|| format!("palette index {i} out of range (0..{})", self.h3_edit.items.len()))?;
        if self.h3_scene.is_none() { return Err("no Halo 3 map is active".into()); }
        // #h3-place A placement has to have a variant to SAVE into (the Halo 3 encoder writes
        // into a copy of a real file). Opening a Halo 3 MAP leaves none open, and this used to
        // refuse every placement outright - viewport click, Line / Fill and palette
        // drag-and-drop alike - so a Halo 3 map could not be built on at all unless one of its
        // variants was opened first, and a drag that was refused showed nothing but a status
        // line. Adopt one of the map's own variants as a blank canvas instead (what File > New
        // variant does), so the first drop just works.
        if self.current_variant_path.is_none() && self.new_variant_template.is_none() {
            let tpl = self.h3_find_template().ok_or(
                "no Halo 3 .mvar for this map was found to save into - open one of its variants (File > Open .mvar) first")?;
            self.h3_adopt_template(&tpl, false)?;
        }
        self.h3_placement_limits(&it)?;
        let row_name = self.static_palette.get(i).map(|(_, n)| n.clone()).unwrap_or_else(|| it.name.clone());
        let datum = self.next_dup_datum;
        self.next_dup_datum = self.next_dup_datum.wrapping_add(1);
        let mode_tag = it.mode_tag.map(h3_tag).unwrap_or(H3_MARKER_TAG);
        self.mvar_objects.push(ObjectInfo {
            datum, type_sig: 0, sig0: 0, sig1: 0, pos: pos.to_array(), health: 1.0, shield: 1.0,
            mode_tag, fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], attached: [0; 8], primary_tag: h3_tag(it.tag), variant_name_sid: 0,
        });
        let m = super::edit::new_placement_meta(&it);
        let om = obj_meta_from_h3(&m, pos.to_array());
        self.mvar_colors.insert(datum, (om.team, 0xFF));
        self.mvar_meta.insert(datum, om);
        self.h3_edit.placed_rows.insert(datum, i);
        // a piece placed while its kind is hidden would be invisible
        if self.sound_fx_hidden(h3_tag(it.tag)) { self.set_show_sound_fx(true); }
        if let Some(s) = self.objscene_mut() { s.invalidate(); }
        Ok((datum, row_name))
    }

    /// #h3-place A shipped `.mvar` of the LOADED map to start a new Halo 3 variant from. The
    /// Halo 3 encoder writes into a COPY of a real variant file, so a new variant needs one of
    /// this map's own variants as its canvas: it carries the Forge bounds, the budget and the
    /// scenario-owned slots. Candidates come from the halo3 `map_variants` /
    /// `hopper_map_variants` folders (plus the last-opened variant's folder); the smallest file
    /// wins, since any of them is the same canvas.
    pub(crate) fn h3_find_template(&self) -> Option<std::path::PathBuf> {
        let dir = self.current_variant_path.as_ref().and_then(|p| p.parent());
        super::scenario::find_template(self.loaded_map_id?, dir)
    }

    /// #h3-place Adopt `tpl` as the variant a save writes into: its bounds, budget and quota table
    /// become this session's canvas, while its Forge-PLACED objects are dropped (this is a blank
    /// canvas, not an open variant). `fresh` also clears whatever is in the editor, which is File >
    /// New variant; otherwise objects already placed stay put.
    pub(crate) fn h3_adopt_template(&mut self, tpl: &Path, fresh: bool) -> Result<(), String> {
        let v = parse_h3_variant(tpl).map_err(|e| format!("cannot read the template {}: {e}", tpl.display()))?;
        self.h3_adopt_variant(tpl, v, fresh)
    }

    /// `h3_adopt_template` over an already-parsed template. #h3-scenario The base map's own
    /// objects come with the canvas as EDITOR objects, as the scenario made them (nothing deleted
    /// and nothing moved, whatever the template's author did): selectable, deletable, movable, and
    /// written back by a save exactly as edited.
    pub(crate) fn h3_adopt_variant(&mut self, tpl: &Path, v: H3Variant, fresh: bool) -> Result<(), String> {
        if fresh {
            self.mvar_objects.clear();
            self.local_objects.clear();
            self.clear_selection_state();
            self.mvar_colors.clear();
            self.mvar_meta.clear();
            self.mvar_unresolved.clear();
            self.h3_edit.src.clear();
            self.h3_edit.placed_rows.clear();
            self.h3_edit.limits.clear();
            self.h3_edit.scn.clear();
        }
        // a new variant is NOT the canvas file: give it its own header, so a save cannot ship
        // under the canvas's name and author. (Adopting only ever happens with no variant open,
        // so there is no user-typed header here to overwrite.)
        self.variant_title = "New variant".into();
        self.variant_description = String::new();
        if self.variant_author.trim().is_empty() { self.variant_author = "HMS".into(); }
        self.variant_editor = self.variant_author.clone();
        self.variant_header_dirty = true;
        // the canvas's scenario-owned slots: editor objects when the load left them out of the
        // static scenery (and this map's variants register them), else they ride through a save
        // exactly as a loaded variant's do
        let canvas = super::scenario::canvas_of(&v);
        let own = match self.h3_scene.as_ref() {
            Some(es) if self.h3_edit.scenario_owned && self.h3_edit.scn.is_empty() => Some(variant_to_editor(es.cache(), &self.h3_edit.items, &canvas)),
            _ => None,
        };
        match own {
            Some(set) => {
                let (n, kept) = (set.objects.len(), set.kept.clone());
                let base = std::mem::take(&mut self.h3_edit.src);
                let (objs, colors, metas) = (std::mem::take(&mut self.mvar_objects), std::mem::take(&mut self.mvar_colors), std::mem::take(&mut self.mvar_meta));
                self.h3_apply_set(set);
                // objects the session already holds (a non-fresh adopt) stay beside the map's own
                self.mvar_objects.extend(objs);
                self.mvar_colors.extend(colors);
                self.mvar_meta.extend(metas);
                self.h3_edit.src.extend(base);
                self.h3_edit.kept = kept;
                log::info!("h3 canvas: {n} base-map objects are editor objects");
            }
            None if !self.h3_edit.scenario_owned || self.h3_edit.scn.is_empty() => {
                self.h3_edit.kept = v.objects.iter().filter(|o| !o.placed).cloned().collect();
            }
            None => {}
        }
        self.loaded_map_id = Some(v.map_id);
        self.current_variant_path = None;
        self.new_variant_template = Some(tpl.to_path_buf());
        // the scene's open variant supplies the bounds / budget / spawn camera the save gates
        // read (the Halo 4 `h4_new_variant` does the same)
        if let Some(s) = self.h3_scene.as_mut() { s.set_variant(Some((tpl.to_path_buf(), v))); }
        if let Some(s) = self.objscene_mut() { s.invalidate(); }
        self.rebuild_overlays();
        let (alive, deleted) = self.h3_scenario_counts();
        if alive + deleted > 0 {
            self.spawn_status = format!("Blank Halo 3 canvas: the map's own {alive} objects (vehicles, weapons, spawn points, scenery...) are in the editor - select, move or delete them like any other. {} Forge slots free.",
                self.h3_slot_budget().map_or(0, |(used, cap)| cap.saturating_sub(used)));
        }
        Ok(())
    }

    /// #h3-place File > New variant on a Halo 3 map: a blank canvas over one of the map's own
    /// shipped variants, ready to place into and Save As.
    pub(crate) fn h3_new_variant(&mut self) {
        let Some(tpl) = self.h3_find_template() else {
            self.spawn_status = match self.loaded_map_id {
                Some(id) => format!("New variant: no Halo 3 .mvar for map id {id} was found to use as a canvas (open any variant of this map once, or put one in halo3\\map_variants)."),
                None => "New variant: load a Halo 3 base map first.".into(),
            };
            return;
        };
        match self.h3_adopt_template(&tpl, true) {
            Ok(()) => self.spawn_status = format!("New Halo 3 variant (canvas {}): drag palette objects into the viewport, then File > Save As into halo3\\map_variants.",
                tpl.file_name().unwrap_or_default().to_string_lossy()),
            Err(e) => self.spawn_status = format!("New variant: {e}"),
        }
    }

    /// A duplicate's own record / row: a copy of its template's with a fresh slot (no-op unless
    /// a Halo 3 map is active). Called by the dispatch in `spawn_copy_of`. A copy of one of the
    /// base map's own objects is a NEW Forge object: it takes the placed form of the original (its
    /// scenario pose and multiplayer properties), Forge flags and a slot past the scenario block;
    /// a base-map object with no quota (scenery the palette cannot spawn) has nothing to be copied
    /// as, so its copy stays an unsaveable editor object and the save check says so.
    pub(crate) fn h3_copy_source_record(&mut self, from: u32, to: u32) {
        if !self.h3_active { return; }
        let from_scn = self.h3_edit.scn.iter().find(|e| e.datum == from).cloned();
        if let Some(e) = from_scn {
            if e.rec.quota < 0 {
                // one Forge does not manage: the copy is a new placement, when a palette row makes that object
                let tag = self.h3_tag_of(from);
                let Some((row, it)) = self.h3_edit.items.iter().enumerate().find(|(_, i)| Some(i.tag) == tag) else { return };
                let m = super::edit::new_placement_meta(it);
                let pos = self.mvar_meta.get(&to).map_or(e.rest.0, |m| m.pos);
                let om = obj_meta_from_h3(&m, pos);
                self.mvar_colors.insert(to, (om.team, 0xFF));
                self.mvar_meta.insert(to, om);
                self.h3_edit.placed_rows.insert(to, row);
                return;
            }
            let mut r = if e.rec.placed { e.rec.clone() } else { e.promote.clone() };
            r.slot = NEW_SLOT;
            r.parent = None;
            r.flags = if e.rec.flags & 0x80 != 0 { super::palette::PLACED_FLAGS } else { super::palette::PLACED_FLAGS & !0x80 };
            self.h3_edit.src.insert(to, r);
            if let Some(m) = self.mvar_meta.get_mut(&to) { m.slot = 0xFFFF; m.spawn_rel = -1; }
        } else if let Some(mut r) = self.h3_edit.src.get(&from).cloned() {
            r.slot = NEW_SLOT;
            // the copy's own link (its meta) is written fresh; without one it stands in the world #h3-link
            r.parent = None;
            r.flags &= !(super::link::SLOT_RELATIVE | super::link::SLOT_HELD);
            self.h3_edit.src.insert(to, r);
            if let Some(m) = self.mvar_meta.get_mut(&to) { m.slot = 0xFFFF; m.spawn_rel = -1; }
        } else if let Some(&row) = self.h3_edit.placed_rows.get(&from) {
            self.h3_edit.placed_rows.insert(to, row);
        }
    }

    /// Properties-panel rows for a Halo 3 object: its multiplayer object type (read-only; the
    /// palette row dictates it) and the one shared byte under the name its type gives it.
    pub(crate) fn h3_rows_type_spawn(&self, ui: &mut egui::Ui, m: &mut ObjMeta) {
        ui.label("object type");
        ui.label(format!("{} ({})", h3_type_name(m.cached_type), m.cached_type))
            .on_hover_text("Multiplayer object type - dictated by the palette row's object (read-only)");
        ui.end_row();
        let role = StorageRole::of(m.cached_type);
        if role == StorageRole::None { return; }
        ui.label(role.label());
        match role {
            StorageRole::SpareClips => {
                ui.add(egui::DragValue::new(&mut m.weapon_clips).range(0..=255))
                    .on_hover_text("The Forge menu's 'spare clips': how many spare magazines the weapon spawns with");
            }
            StorageRole::TeleporterChannel => {
                ui.add(egui::DragValue::new(&mut m.tele_channel).range(0..=255))
                    .on_hover_text("The Forge menu's 'teleporter channel': a sender / 2-way links to the receivers on the SAME channel");
            }
            StorageRole::SpawnOrder => {
                ui.add(egui::DragValue::new(&mut m.spawn_seq).range(0..=255))
                    .on_hover_text("The Forge menu's 'spawn order': hill / territory / flag-spawn sequence number (255 = none, as the stock maps store it for plain spawn points)");
            }
            StorageRole::None => {}
        }
        ui.end_row();
    }

    /// The Forge menu's placement properties for a Halo 3 object, in the menu's own words
    /// (halo3.dll .rdata keys `symmetry`, `on_map_at_start`, `unique_object`): which gametype symmetry the
    /// object is used in, whether it exists when the match starts, whether it is a unique object. The
    /// flags byte's other bits ride through a save as read (edit.rs `MP_EDIT_MASK`).
    pub(crate) fn h3_rows_placement(&self, ui: &mut egui::Ui, datum: u32, m: &mut ObjMeta) {
        ui.label("symmetry").on_hover_text("Symmetric and asymmetric: only in matches whose rules are the same for both teams, or are not (one-sided objectives, Juggernaut, Infection). 'Forge only' objects are there while editing and never in a match: notes, guides, spare parts.");
        // a machine runs on settings only the map's own placement has (device_new 0x180393348 leaves none)
        if self.h3_is_machine(datum) && !is_scenario_datum(datum) {
            ui.label("");
            crate::h3::app::grid_note(ui, "Placed machines do not run: they never turn or open. Attached to a turning one, they turn with it.");
            ui.end_row();
        }
        let own = is_scenario_datum(datum); // on the map's own objects the game reads "neither" as asymmetric
        let mut sym = m.placement & MP_SYMMETRY_MASK;
        let txt = match sym { 0x0C => "both", 0x04 => "symmetric", 0x08 => "asymmetric", _ if own => "asymmetric (not set)", _ => "Forge only" };
        egui::ComboBox::from_id_salt("h3-sym").selected_text(txt).show_ui(ui, |ui| {
            ui.selectable_value(&mut sym, 0x0Cu8, "both");
            ui.selectable_value(&mut sym, 0x04u8, "symmetric");
            ui.selectable_value(&mut sym, 0x08u8, "asymmetric");
            if !own { ui.selectable_value(&mut sym, 0u8, "Forge only"); }
        });
        m.placement = (m.placement & !MP_SYMMETRY_MASK) | sym;
        ui.end_row();
        ui.label("physics").on_hover_text("Fixed and phased both hold the object exactly where it is placed, in the air included; it no longer falls or gets knocked away. They differ only while a player moves it in Forge.");
        let mut ph = m.placement & MP_PHYSICS_MASK;
        egui::ComboBox::from_id_salt("h3-phys").selected_text(h3_physics_name(ph)).show_ui(ui, |ui| {
            for v in [0, MP_FIXED, MP_PHASED] { ui.selectable_value(&mut ph, v, h3_physics_name(v)); }
        });
        m.placement = (m.placement & !MP_PHYSICS_MASK) | ph;
        ui.end_row();
        ui.label("placement");
        ui.vertical(|ui| {
            // stored inverted: the bit is "not initially placed"
            let mut at_start = m.placement & MP_NOT_AT_START == 0;
            if ui.checkbox(&mut at_start, "placed at start").on_hover_text("The Forge menu's 'on map at start'. Off = the object is not on the map when a match begins (stored inverted, flag bit 0x02).").changed() {
                if at_start { m.placement &= !MP_NOT_AT_START; } else { m.placement |= MP_NOT_AT_START; }
            }
            let mut unique = m.placement & MP_UNIQUE != 0;
            if ui.checkbox(&mut unique, "unique").on_hover_text("The Forge menu's 'unique object' (flag bit 0x01). The run-time minimum and maximum then count for this object by itself instead of for all of its kind.").changed() {
                if unique { m.placement |= MP_UNIQUE; } else { m.placement &= !MP_UNIQUE; }
            }
            let rest = m.placement & !MP_EDIT_MASK;
            if rest != 0 {
                ui.small(egui::RichText::new(format!("other flag bits 0x{rest:02X} kept")).weak())
                    .on_hover_text("Bits 4-5 of the flags byte: the engine's load path never reads them, so they are saved exactly as found.");
            }
        });
        ui.end_row();
        Self::h3_rows_modes(ui, m);
    }

    pub(crate) fn h3_rows_modes(ui: &mut egui::Ui, m: &mut ObjMeta) {
        ui.label("game modes").on_hover_text("The object only exists in matches of the ticked modes, so one map can have a different layout for each. In Forge the game may hide an object that is not in every mode.");
        ui.vertical(|ui| {
            let mut mask = if m.h3_engine & 0x3FF == 0 { 0x3FF } else { m.h3_engine & 0x3FF };
            ui.horizontal_wrapped(|ui| {
                for (bit, (name, _)) in H3_MODES.iter().enumerate() {
                    let mut on = mask >> bit & 1 == 1;
                    if ui.checkbox(&mut on, *name).changed() { mask ^= 1 << bit; }
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("all").clicked() { mask = 0x3FF; }
                for (bit, (name, _)) in H3_MODES.iter().enumerate().take(2) { if ui.small_button(format!("only {name}")).clicked() { mask = 1 << bit; } }
            });
            if mask & 0x1FF == 0x1FF { mask = 0x3FF; } else { mask &= 0x1FF; }
            if mask != 0 && mask != m.h3_engine { m.h3_engine = mask; } // the last mode stays: none at all would read as every one
        });
        ui.end_row();
    }

    /// Where an anchor stands in the editor now: the live object when the variant manages it (None =
    /// this variant deleted it), else its scenario pose.
    fn h3_anchor_pose(&self, a: &super::link::Anchor) -> Option<super::link::Pose> {
        match a.datum {
            Some(d) if self.h3_edit.scenario_owned && !self.h3_edit.scn.is_empty() => self.mvar_objects.iter().find(|o| o.datum == d).map(super::link::Pose::of),
            _ => Some(a.rest),
        }
    }

    /// Every attached object's link settled against where it and its parent stand now, with the pose
    /// the parent carried it to (link.rs `settle`).
    fn h3_links_now(&self) -> Vec<(u32, super::link::H3Link, Option<super::link::Pose>)> {
        let mut out = Vec::new();
        for o in self.mvar_objects.iter().chain(self.local_objects.iter()) {
            let Some(mut l) = self.mvar_meta.get(&o.datum).and_then(|m| m.h3_link) else { continue };
            let Some(a) = self.h3_edit.anchors.iter().find(|a| a.id == l.id) else { continue };
            let Some(at) = self.h3_anchor_pose(a) else { continue };
            let before = l;
            let carried = l.settle(a, at, &super::link::Pose::of(o));
            if l != before || carried.is_some() { out.push((o.datum, l, carried)); }
        }
        out
    }

    /// Per frame: attached objects follow a parent that moved, and one the user moved keeps its new
    /// place relative to the parent. #h3-link
    fn h3_orphans(&self) -> Vec<u32> {
        // (one the file itself had deleted is left as it was read)
        let gone = |id: u64| self.h3_edit.anchors.iter().find(|a| a.id == id).map_or(false, |a| self.h3_anchor_pose(a).is_none()
            && !self.h3_edit.scn.iter().any(|e| Some(e.datum) == a.datum && e.rec.flags & super::scenario::SLOT_DELETED != 0));
        self.mvar_objects.iter().chain(self.local_objects.iter()).map(|o| o.datum)
            .filter(|d| self.mvar_meta.get(d).and_then(|m| m.h3_link).map_or(false, |l| gone(l.id))).collect()
    }

    pub(crate) fn h3_settle_links(&mut self) {
        if !self.h3_active { return; }
        self.h3_hold_fixed();
        // a parent deleted here lets go of its objects: without it the game would read their offsets as places
        for d in self.h3_orphans() {
            if let Some(m) = self.mvar_meta.get_mut(&d) { m.h3_link = None; m.h3_unlinked = true; }
        }
        let changed = self.h3_links_now();
        if changed.is_empty() { return; }
        let mut moved = false;
        for (d, l, carried) in changed {
            if let Some(m) = self.mvar_meta.get_mut(&d) {
                m.h3_link = Some(l);
                if let Some(p) = &carried { m.pos = p.pos.to_array(); }
            }
            if let Some(p) = carried {
                moved = true;
                if let Some(o) = self.mvar_objects.iter_mut().chain(self.local_objects.iter_mut()).find(|o| o.datum == d) {
                    (o.pos, o.fwd, o.up) = (p.pos.to_array(), p.fwd.to_array(), p.up.to_array());
                }
            }
        }
        if moved { self.highlight_dirty = true; self.overlays_dirty = true; }
    }

    /// Is this one of the map's own objects that can be removed but not moved or edited? #h3-fixed
    pub(crate) fn h3_is_fixed(&self, datum: u32) -> bool {
        self.h3_active && is_scenario_datum(datum) && self.h3_edit.scn.iter().any(|e| e.datum == datum && e.fixed.is_some())
    }

    pub(crate) fn h3_is_sound(&self, datum: u32) -> bool {
        self.h3_tag_of(datum).zip(self.h3_scene.as_ref()).map_or(false, |(t, s)| s.cache().tag_class(t) == Some(*b"ssce"))
    }

    pub(crate) fn h3_is_machine(&self, datum: u32) -> bool {
        self.h3_tag_of(datum).zip(self.h3_scene.as_ref()).map_or(false, |(t, s)| s.cache().tag_class(t) == Some(*b"mach"))
    }

    /// The sizes the map places its fixed objects at (only those that are not 1).
    pub(crate) fn h3_fixed_scales(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.h3_edit.scn.iter().filter(|_| self.h3_active).filter_map(|e| Some((e.datum, e.fixed?.scale))).filter(|s| (s.1 - 1.0).abs() > 1e-4)
    }

    /// Swap a fixed part of the map for a Forge placement of the same object at the same place, which can be
    /// moved, edited and attached; the save removes the original. Returns the new object. #h3-fixed-move
    pub(crate) fn h3_replace_fixed(&mut self, datum: u32) -> Result<u32, String> {
        let tag = self.h3_tag_of(datum);
        let it = self.h3_edit.items.iter().find(|i| Some(i.tag) == tag).cloned().ok_or("Halo 3 can only delete that part of the map, not move it.")?;
        self.h3_placement_limits(&it)?;
        let to = self.next_dup_datum;
        self.next_dup_datum = self.next_dup_datum.wrapping_add(1);
        let o = self.mvar_objects.iter_mut().chain(self.local_objects.iter_mut()).find(|o| o.datum == datum).ok_or("no such object")?;
        o.datum = to;
        let pos = o.pos;
        self.h3_copy_source_record(datum, to);
        if let Some(m) = self.mvar_meta.get_mut(&to) { m.pos = pos; }
        self.mvar_meta.remove(&datum);
        self.mvar_colors.remove(&datum);
        for d in self.selected_set.iter_mut().chain(self.selected_datum.as_mut()) { if *d == datum { *d = to; } }
        if let Some(s) = self.objscene_mut() { s.invalidate(); }
        self.highlight_dirty = true;
        self.overlays_dirty = true;
        Ok(to)
    }

    /// Per frame: a fixed part of the map that was moved becomes a placement (`h3_replace_fixed`), or goes
    /// back where the map has it when that cannot be. Waits for a drag to end: it holds the object's id.
    fn h3_hold_fixed(&mut self) {
        if self.xform.is_some() { return; }
        let rest: HashMap<u32, _> = self.h3_edit.scn.iter().filter_map(|e| Some((e.datum, (e.rest, e.fixed?.scale)))).collect();
        if rest.is_empty() { return; }
        let moved: Vec<u32> = self.mvar_objects.iter().chain(self.local_objects.iter())
            .filter(|o| rest.get(&o.datum).map_or(false, |r| (o.pos, o.fwd, o.up) != r.0)).map(|o| o.datum).collect();
        let (mut swapped, mut resized, mut why) = (0, 0, None);
        let machine = moved.iter().any(|d| self.h3_is_machine(*d));
        for d in moved {
            let ((pos, fwd, up), scale) = rest[&d];
            match self.h3_replace_fixed(d) {
                Ok(_) => { swapped += 1; resized += ((scale - 1.0).abs() > 0.01) as usize; }
                Err(e) => {
                    if let Some(o) = self.mvar_objects.iter_mut().chain(self.local_objects.iter_mut()).find(|o| o.datum == d) { (o.pos, o.fwd, o.up) = (pos, fwd, up); }
                    if let Some(m) = self.mvar_meta.get_mut(&d) { m.pos = pos; }
                    (self.highlight_dirty, self.overlays_dirty) = (true, true);
                    why = Some(e);
                }
            }
        }
        if swapped > 0 {
            self.spawn_status = format!("{swapped} part(s) of the map replaced by a copy you can move and edit.{}{}",
                if machine { " Machines stop running: a copy never turns or opens." } else { "" },
                if resized > 0 { " The map had it at another size; Halo 3 places copies at normal size." } else { "" });
        }
        if let Some(e) = why { self.spawn_status = e; }
    }

    /// Attach an object to one of the map's own (`Some(id)`) or detach it. It stays where it stands.
    pub(crate) fn h3_attach(&mut self, datum: u32, to: Option<u64>, held: bool) -> Result<String, String> {
        let world = self.mvar_objects.iter().chain(self.local_objects.iter()).find(|o| o.datum == datum).map(super::link::Pose::of)
            .ok_or_else(|| format!("no editable object 0x{datum:08X}"))?;
        if self.h3_is_fixed(datum) { return Err("move or replace that part of the map first".into()); }
        let Some(id) = to else {
            let m = self.mvar_meta.get_mut(&datum).ok_or("no properties")?;
            m.h3_link = None;
            m.h3_unlinked = true;
            return Ok("not attached to anything".into());
        };
        let a = self.h3_edit.anchors.iter().find(|a| a.id == id).ok_or("this map has no such object")?;
        if a.datum == Some(datum) { return Err("an object cannot be attached to itself".into()); }
        let at = self.h3_anchor_pose(a).ok_or_else(|| format!("this variant deletes {}", a.name))?;
        // two map objects attached to each other would carry one another round in circles
        if a.datum.and_then(|d| self.mvar_meta.get(&d)).map_or(false, |m| m.h3_link.is_some()) { return Err(format!("{} is attached to something itself", a.name)); }
        let l = super::link::H3Link::new(a, at, &world, held);
        if let Some(b) = self.h3_scene.as_ref().and_then(|s| s.bounds()) {
            if !super::link::fits(&l.rel, b) { return Err(format!("too far from {} for this map: its Forge volume cannot store that offset", a.name)); }
        }
        let name = a.name.clone();
        let m = self.mvar_meta.get_mut(&datum).ok_or("no properties")?;
        m.h3_link = Some(l);
        m.h3_unlinked = false;
        let far = held && !super::link::held_in_range(&l.rel);
        Ok(format!("attached to {name}{}{}", if held { ", moving with it" } else { ", loose" }, if far { HELD_TOO_FAR } else { "" }))
    }

    /// How far off its angle is stored (degrees); None without a variant's bounds. #h3-exact-angle
    fn h3_angle_error(&self, datum: u32) -> Option<f32> {
        let b = self.h3_scene.as_ref().and_then(|s| s.bounds())?;
        let w = super::link::Pose::of(self.mvar_objects.iter().chain(self.local_objects.iter()).find(|o| o.datum == datum)?);
        let parent = match self.mvar_meta.get(&datum).and_then(|m| m.h3_link) {
            Some(l) => { let a = self.h3_edit.anchors.iter().find(|a| a.id == l.id)?; Some((a, self.h3_anchor_pose(a)?)) }
            None => None,
        };
        Some(super::link::angle_error(&w, b, parent))
    }

    /// Attach it, loose, to the scenery that lets the file hold its angle (link.rs `exact_parent`).
    fn h3_make_exact(&mut self, datum: u32) -> Result<String, String> {
        if self.h3_is_fixed(datum) { return Err("move or replace that part of the map first".into()); }
        let before = self.h3_angle_error(datum).ok_or("no variant to store it in")?;
        if before < super::link::EXACT_DEG { return Ok("the angle is already exact".into()); }
        if let Some(l) = self.mvar_meta.get(&datum).and_then(|m| m.h3_link) {
            if l.held || self.h3_edit.anchors.iter().any(|a| a.id == l.id && !a.steady) { return Err("it is attached to something already".into()); }
        }
        let b = self.h3_scene.as_ref().and_then(|s| s.bounds()).ok_or("no variant to store it in")?;
        let w = self.mvar_objects.iter().chain(self.local_objects.iter()).find(|o| o.datum == datum).map(super::link::Pose::of).ok_or("no such object")?;
        // not one that hangs on something itself, nor one the variant keeps out of a mode (Forge-managed ones only)
        let free = self.h3_edit.anchors.iter().filter(|a| a.datum != Some(datum) && a.datum.filter(|d| !self.h3_is_fixed(*d)).and_then(|d| self.mvar_meta.get(&d))
                .map_or(true, |m| m.h3_link.is_none() && matches!(m.h3_engine & 0x1FF, 0 | 0x1FF) && m.placement & 0x0C == 0x0C))
            .filter_map(|a| Some((a, self.h3_anchor_pose(a)?)));
        let (id, after) = super::link::exact_parent(free, &w, b).map(|(a, e)| (a.id, e)).filter(|x| x.1 < before - 0.01)
            .ok_or("nothing on this map stores that angle better from here")?;
        self.h3_attach(datum, Some(id), false)?;
        Ok(format!("angle now stored {after:.2} degrees off instead of {before:.2}"))
    }

    /// Carry out what the Properties panel's attach row asked for, on the whole selection.
    pub(crate) fn h3_run_link_request(&mut self, datum: u32) {
        let Some((to, held)) = self.h3_edit.link_request.take() else { return };
        let mut set: Vec<u32> = self.selected_set.iter().copied().filter(|d| *d != datum && self.mvar_meta.contains_key(d)).collect();
        let to = if to == LinkTo::Here {
            let Some(id) = self.h3_edit.anchors.iter().find(|a| a.datum == Some(datum)).map(|a| a.id) else { return };
            LinkTo::Object(id)
        } else {
            set.push(datum);
            to
        };
        self.push_edit_undo();
        let (mut done, mut last, mut failed) = (0, String::new(), Vec::new());
        for d in set {
            if to == LinkTo::Exact {
                match self.h3_make_exact(d) { Ok(s) => { done += 1; last = s; } Err(e) => failed.push(e) }
                continue;
            }
            // "moves with it" on a selection only changes objects that are attached
            let to = match to { LinkTo::Same => match self.mvar_meta.get(&d).and_then(|m| m.h3_link) { Some(l) => Some(l.id), None => continue }, LinkTo::Object(id) => Some(id), LinkTo::Nothing | LinkTo::Here | LinkTo::Exact => None };
            match self.h3_attach(d, to, held) { Ok(s) => { done += 1; last = s; } Err(e) => failed.push(e) }
        }
        self.spawn_status = match failed.first() {
            None if done == 1 => last,
            None => format!("{done} objects: {last}"),
            Some(e) => format!("{} of {} not changed: {e}", failed.len(), failed.len() + done),
        };
    }

    /// The object `set <datum> parent <value>` names: `none`, a scenario object's datum, or its number
    /// or name in the attach list.
    pub(crate) fn h3_set_parent(&mut self, datum: u32, value: &str) -> Result<String, String> {
        let v = value.trim();
        if v.eq_ignore_ascii_case("none") { return self.h3_attach(datum, None, false); }
        if v.eq_ignore_ascii_case("exact") { return self.h3_make_exact(datum); }
        let (v, held) = match v.strip_suffix(" loose") { Some(r) => (r.trim(), false), None => (v, true) };
        let d = v.strip_prefix("0x").and_then(|h| u32::from_str_radix(h, 16).ok());
        let hit = self.h3_edit.anchors.iter().find(|a| (d.is_some() && a.datum == d) || a.name.eq_ignore_ascii_case(v)).map(|a| a.id);
        let id = hit.ok_or_else(|| {
            let pos = self.mvar_meta.get(&datum).map_or([0.0; 3], |m| m.pos);
            let mut near = self.h3_parents_near(datum, pos, v);
            if near.is_empty() { near = self.h3_parents_near(datum, pos, ""); }
            format!("no map object '{v}'. The nearest it can be attached to: {}", near.iter().take(20).map(|(a, _)| a.name.as_str()).collect::<Vec<_>>().join(", "))
        })?;
        self.h3_attach(datum, Some(id), held)
    }

    /// This frame's effect particles and lens flares for the viewport. #h3-effects #h3-lens
    pub(crate) fn h3_draw_effects(&mut self, t: f32, particles: bool, flares: bool) {
        let Some(c) = self.h3_scene.as_ref().map(|s| s.cache().clone()) else { return };
        let sites: Vec<_> = self.last_objects.iter().filter(|o| !self.sound_fx_hidden(o.primary_tag)).filter_map(super::effects::Site::of).collect();
        if flares {
            let f = self.h3_edit.effects.flares(&c, &sites, t, &self.render_state.device, &self.render_state.queue);
            self.renderer.set_lens_flare_instances(f);
        }
        if !particles { return; }
        let view = super::effects::View::of(&self.camera);
        let m = self.h3_edit.effects.build(&c, &sites, view, t, self.renderer.mesh_renderer(), &self.render_state.device, &self.render_state.queue);
        self.renderer.set_particle_meshes(m);
    }

    /// Is this palette tag effect scenery (nothing but its effect to look at)?
    pub(crate) fn h3_effect_only(&self, obj_tag: u32) -> bool {
        super::edit::h3_tag_index(obj_tag).and_then(|t| self.h3_scene.as_ref()?.cache().tag_class(t)) == Some(*b"efsc")
    }

    /// The palette thumbnail's effect particles.
    pub(crate) fn h3_preview_effects(&mut self, obj_tag: u32, cam: &hms_render::Camera, t: f32) {
        let (Some(c), Some(obje)) = (self.h3_scene.as_ref().map(|s| s.cache().clone()), super::edit::h3_tag_index(obj_tag)) else { return };
        let site = super::effects::Site { datum: 1, obje, world: glam::Mat4::from_translation(self.h3_edit.preview_at) };
        let m = self.h3_edit.preview_effects.build(&c, &[site], super::effects::View::of(cam), t, self.renderer.mesh_renderer(), &self.render_state.device, &self.render_state.queue);
        self.preview_renderer.set_particle_meshes(m);
        let f = self.h3_edit.preview_effects.flares(&c, &[site], t, &self.render_state.device, &self.render_state.queue);
        self.preview_renderer.set_lens_flare_instances(f);
    }

    /// What an object definition plays (read once per map).
    pub(crate) fn h3_sounds_of(&mut self, tag: usize) -> Vec<super::sound::Layer> {
        let Some(es) = self.h3_scene.as_ref() else { return Vec::new() };
        self.h3_edit.sounds_of.entry(tag).or_insert_with(|| super::sound::sounds_of(es.cache(), tag)).clone()
    }

    /// Start (or, when it is the one playing, stop) an object definition's sound.
    pub(crate) fn h3_toggle_sound(&mut self, tag: usize) {
        if self.h3_edit.sound.playing() == Some(tag) { self.h3_edit.sound.stop(); return; }
        let layers = self.h3_sounds_of(tag);
        let Some(map) = self.h3_scene.as_ref().map(|s| s.cache().path.clone()) else { return };
        self.h3_edit.sound.play(&map, tag, layers);
    }

    /// Play / stop button for what an object sounds like in game; nothing for a silent one.
    pub(crate) fn h3_sound_button(&mut self, ui: &mut egui::Ui, tag: usize) {
        let layers = self.h3_sounds_of(tag);
        if layers.is_empty() { return; }
        let on = self.h3_edit.sound.playing() == Some(tag);
        let text = if !on { "\u{25b6} Play sound" } else if self.h3_edit.sound.loading() { "Loading..." } else { "\u{25a0} Stop sound" };
        if ui.button(text).on_hover_text(layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>().join("\n")).clicked() { self.h3_toggle_sound(tag); }
        if let Some(e) = self.h3_edit.sound.error.as_ref() { ui.small(format!("No sound: {e}")); }
    }

    /// The palette's selected row, as an object definition tag.
    pub(crate) fn h3_selected_item_tag(&self) -> Option<usize> {
        if !self.h3_active { return None; }
        self.selected_static_pal.and_then(|i| self.h3_edit.items.get(i)).map(|it| it.tag)
    }

    /// Object definition tag of an object in the editor.
    pub(crate) fn h3_tag_of(&self, datum: u32) -> Option<usize> {
        if !self.h3_active { return None; }
        self.mvar_objects.iter().chain(self.local_objects.iter()).find(|o| o.datum == datum).and_then(|o| super::edit::h3_tag_index(o.primary_tag))
    }

    /// The map objects `datum` can be attached to whose name holds every word of `find`, nearest
    /// first. One this variant deleted, or that is attached to something itself, is left out.
    fn h3_parents_near(&self, datum: u32, pos: [f32; 3], find: &str) -> Vec<(&super::link::Anchor, f32)> {
        let words: Vec<String> = find.split_whitespace().map(|w| w.to_lowercase()).collect();
        let mut out: Vec<(&super::link::Anchor, f32)> = self.h3_edit.anchors.iter()
            .filter(|a| a.offered && a.datum != Some(datum))
            .filter(|a| { let n = a.name.to_lowercase(); words.iter().all(|w| n.contains(w)) })
            .filter(|a| a.datum.and_then(|d| self.mvar_meta.get(&d)).map_or(true, |m| m.h3_link.is_none()))
            .filter_map(|a| Some((a, (self.h3_anchor_pose(a)?.pos - glam::Vec3::from(pos)).length()))).collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1));
        out
    }

    /// Properties-panel row: which of the map's own objects this one is attached to. #h3-link
    pub(crate) fn h3_rows_link(&self, ui: &mut egui::Ui, datum: u32, m: &ObjMeta) {
        if self.h3_edit.anchors.is_empty() && m.h3_link.is_none() { return; }
        if let Some(e) = self.h3_angle_error(datum) {
            ui.label("saved angle").on_hover_text("Halo 3 stores angles in steps of 1.4 degrees, and 90 degrees falls between two of them.");
            ui.horizontal(|ui| {
                if e < super::link::EXACT_DEG { ui.label("exact"); } else {
                    ui.label(format!("{e:.2}\u{b0} off"));
                    if ui.button("Make exact").on_hover_text("Stores the angle relative to a piece of the map's scenery, where it comes out right. The object stays where it is. In online games only the host sees the exact angle. Turn the object again and you have to press this again.").clicked() {
                        self.h3_edit.link_request.set(Some((LinkTo::Exact, false)));
                    }
                }
            });
            ui.end_row();
        }
        ui.label("attached to").on_hover_text("One of the map's own objects: it starts out in this place relative to it, wherever that object is. Any object the map itself placed can be used, scenery and crates included, and you can move that object first. One you placed yourself cannot: it has no fixed identity to refer to.");
        let name = |id: u64| self.h3_edit.anchors.iter().find(|a| a.id == id).map_or("an object this map lacks".to_string(), |a| a.name.clone());
        ui.vertical(|ui| {
            egui::ComboBox::from_id_salt("h3-link").width(220.0).height(320.0).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .selected_text(m.h3_link.map_or("nothing".into(), |l| name(l.id))).show_ui(ui, |ui| {
                let mut find = self.h3_edit.link_search.borrow_mut();
                ui.add(egui::TextEdit::singleline(&mut *find).hint_text("Search the map's objects").desired_width(260.0));
                if ui.selectable_label(m.h3_link.is_none(), "nothing").clicked() {
                    if m.h3_link.is_some() { self.h3_edit.link_request.set(Some((LinkTo::Nothing, false))); }
                    ui.memory_mut(|q| q.close_popup());
                }
                for (a, dist) in self.h3_parents_near(datum, m.pos, &find) {
                    if ui.selectable_label(m.h3_link.map_or(false, |l| l.id == a.id), format!("{}   {dist:.1} wu", a.name)).clicked() {
                        self.h3_edit.link_request.set(Some((LinkTo::Object(a.id), m.h3_link.map_or(true, |l| l.held))));
                        ui.memory_mut(|q| q.close_popup());
                    }
                }
            });
            let others = self.selected_set.iter().filter(|d| **d != datum && self.mvar_meta.contains_key(d)).count();
            if others > 0 && self.h3_edit.anchors.iter().any(|a| a.offered && a.datum == Some(datum)) {
                let text = if others == 1 { "Attach the other selected object to this".to_string() } else { format!("Attach the other {others} selected to this") };
                if ui.button(text).clicked() { self.h3_edit.link_request.set(Some((LinkTo::Here, true))); }
            }
            if let Some(l) = m.h3_link {
                let mut held = l.held;
                if ui.checkbox(&mut held, "moves with it").on_hover_text("Held to the object and carried along. Off: it only starts out there, loose, and is carried only by objects built to carry things (Sandtrap's Behemoths).").changed() {
                    self.h3_edit.link_request.set(Some((LinkTo::Same, held)));
                }
                if l.held && !super::link::held_in_range(&l.rel) {
                    ui.colored_label(egui::Color32::from_rgb(255, 170, 60), "More than 3 units from it: other players see this in the wrong place.")
                        .on_hover_text("Halo 3 sends a held object's place to the other players only within 3 units of the middle of what holds it, on each axis. The host still sees it here.");
                }
                if l.held && self.h3_edit.anchors.iter().any(|a| a.id == l.id && !a.moves && &a.class == b"mach") {
                    ui.small("Only inner parts of that machine move, so this stays still.");
                }
                if l.xbox && !l.edited {
                    ui.small("This link is stored in the Xbox 360 byte order, which the PC game does not follow.");
                    if ui.button("Repair link").clicked() { self.h3_edit.link_request.set(Some((LinkTo::Same, l.held))); }
                }
            }
        });
        ui.end_row();
    }

    /// Boundary rows for a Halo 3 object: the shape and its sizes in world units (the record keeps
    /// 16-bit quanta over [0, 60] wu, so a size snaps to the nearest 0.001 wu).
    pub(crate) fn h3_rows_shape(ui: &mut egui::Ui, m: &mut ObjMeta) {
        ui.label("boundary");
        let shapes = ["none", "sphere", "cylinder", "box"];
        egui::ComboBox::from_id_salt("h3-shape").selected_text(shapes[(m.boundary_shape as usize).min(3)]).show_ui(ui, |ui| {
            for (i, s) in shapes.iter().enumerate() { ui.selectable_value(&mut m.boundary_shape, i as u8, *s); }
        });
        ui.end_row();
        let names: &[&str] = match m.boundary_shape { 1 => &["radius"], 2 => &["radius", "top", "bottom"], 3 => &["width", "length", "top", "bottom"], _ => &[] };
        if names.is_empty() { return; }
        ui.label("size (wu)");
        ui.horizontal_wrapped(|ui| {
            for (k, n) in names.iter().enumerate() {
                let mut wu = super::edit::boundary_wu(m.boundary[k]);
                if ui.add(egui::DragValue::new(&mut wu).range(0.0..=60.0).speed(0.05).max_decimals(3).prefix(format!("{n} "))).changed() {
                    m.boundary[k] = super::edit::boundary_q_of(wu);
                }
            }
        });
        ui.end_row();
    }

    /// (spent, maximum) of the open Halo 3 variant as the editor stands: the price of every Forge
    /// object (loaded ones by their record's quota, new placements by their palette row) plus the
    /// kept placed records, against the variant's maximum budget. The same rule as the save check.
    /// The base map's own objects are free.
    pub(crate) fn h3_live_budget(&self) -> Option<(f32, f32)> {
        if !self.h3_active { return None; }
        let (_, v) = self.h3_scene.as_ref()?.variant()?;
        let price = |q: i32| usize::try_from(q).ok().and_then(|i| v.quotas.get(i)).map_or(0.0, |q| q.price);
        let mut spent = 0.0f32;
        for o in self.mvar_objects.iter().chain(self.local_objects.iter()).filter(|o| !is_scenario_datum(o.datum)) {
            spent += match self.h3_edit.src.get(&o.datum) {
                Some(r) => price(r.quota),
                None => self.h3_edit.placed_rows.get(&o.datum).and_then(|&row| self.h3_edit.items.get(row)).map_or(0.0, |it| it.price),
            };
        }
        spent += self.h3_edit.kept.iter().filter(|r| r.placed && r.flags & SLOT_SCENARIO == 0).map(|r| price(r.quota)).sum::<f32>();
        Some((spent, v.maximum_budget))
    }

    /// (used, capacity) of the slots a Forge placement can take on this Halo 3 map: the variant
    /// holds 640 and the scenario's own objects own the first `num_scenario_objects` of them (0 to
    /// 511; 191 to 511 on the maps that have any), so the Forge-placeable capacity is what is
    /// left. A new object takes the first free slot AT OR PAST that block (halo3.dll
    /// sub_1800BBBD0), so deleting a base-map object frees none. `used` counts the editor's Forge
    /// objects plus the kept records that sit past the scenario block (placed records HMS could not
    /// resolve still occupy a slot); the base map's own objects are not in it.
    pub(crate) fn h3_slot_budget(&self) -> Option<(usize, usize)> {
        if !self.h3_active { return None; }
        let scenario = self.h3_scene.as_ref().and_then(|s| s.variant()).map(|(_, v)| v.num_scenario_objects as usize)?;
        Some(super::edit::forge_slots_used(scenario, self.mvar_objects.iter().chain(self.local_objects.iter()).map(|o| o.datum), &self.h3_edit.kept))
    }

    /// (alive, deleted) base-map objects the editor holds: alive ones are editor objects, a deleted
    /// one is only a record the save writes back flagged.
    pub(crate) fn h3_scenario_counts(&self) -> (usize, usize) {
        let alive = self.mvar_objects.iter().chain(self.local_objects.iter()).filter(|o| is_scenario_datum(o.datum)).count();
        (alive, self.h3_edit.scn.len().saturating_sub(alive))
    }

    /// Whether a placement would fit the file (edit.rs `placement_refusal`); the message names the limit.
    pub(crate) fn h3_placement_limits(&self, it: &H3PaletteItem) -> Result<(), String> {
        let (_, v) = self.h3_scene.as_ref().and_then(|s| s.variant()).ok_or("no Halo 3 variant is open")?;
        let (used, _) = self.h3_slot_budget().ok_or("no Halo 3 variant is open")?;
        match super::edit::placement_refusal(it, v.num_scenario_objects as usize, used, self.h3_same_item(it.definition).len()) {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }

    /// Everything a Halo 3 save writes, built WITHOUT touching the disk: the source file, the
    /// variant to encode (quota table grown, the quota counts and budget re-accounted), the record
    /// list and what the save could not write. The save gate and the save itself both read it.
    pub(crate) fn h3_build_save(&self) -> Result<H3Built, String> {
        let src = self.current_variant_path.clone().or_else(|| self.new_variant_template.clone()).ok_or("no Halo 3 variant is open")?;
        if !super::mvar::is_h3_variant(&src) { return Err(format!("{} is not a Halo 3 variant", src.display())); }
        let v = parse_h3_variant(&src).map_err(|e| format!("cannot re-read the source variant: {e}"))?;
        let settled: HashMap<u32, super::link::H3Link> = self.h3_links_now().into_iter().map(|(d, l, _)| (d, l)).collect();
        let meta: HashMap<u32, H3LiveMeta> = self.mvar_objects.iter().chain(self.local_objects.iter()).filter_map(|o| {
            let m = self.mvar_meta.get(&o.datum)?;
            let team = self.mvar_colors.get(&o.datum).map(|(t, _)| *t).unwrap_or(m.team);
            let mut lm = live_meta_of(m, team, self.h3_edit.placed_rows.get(&o.datum).copied());
            if let Some(l) = settled.get(&o.datum) { lm.link = Some(Some(*l)); }
            Some((o.datum, lm))
        }).collect();
        // a blank canvas: the template's Forge objects were dropped, so its stored counts and
        // budget describe objects that are gone and are recounted rather than adjusted
        let fresh = self.current_variant_path.is_none() && self.new_variant_template.is_some();
        let (v2, list, report, slots) = super::edit::build_h3_save(&v, &self.h3_edit.items, &self.h3_edit.src, &self.mvar_objects, &self.local_objects, &self.h3_edit.kept, &self.h3_edit.scn, &meta, fresh, &self.h3_edit.limits);
        Ok(H3Built { src, source: v, v: v2, list, report, slots })
    }

    /// File > Save / Save As for a Halo 3 variant: the record list from the editor state
    /// (edit.rs `build_h3_save_list`) -> mvar.rs `save_h3_variant` into a copy of the source file,
    /// the header strings from the Variant Info panel when edited. Returns (written, not written).
    pub(crate) fn h3_save_variant_to(&self, dst: &Path) -> Result<(usize, usize), String> {
        let H3Built { src, source: v, v: v2, list, report, slots } = self.h3_build_save()?;
        let edits = H3HeaderEdits {
            name: (self.variant_title != v.header.name).then(|| self.variant_title.clone()),
            description: (self.variant_description != v.header.description).then(|| self.variant_description.clone()),
            author: (self.variant_author != v.header.author).then(|| self.variant_author.clone()),
        };
        let edited = edits.name.is_some() || edits.description.is_some() || edits.author.is_some();
        save_h3_variant(&src, dst, &v2, &list, edited.then_some(&edits)).map_err(|e| e.to_string())?;
        let mut note = String::new();
        if !report.out_of_bounds.is_empty() { note.push_str(&format!(" {} object(s) sat outside the variant bounds and were CLAMPED to the edge.", report.out_of_bounds.len())); }
        if report.over_slot_cap > 0 { note.push_str(&format!(" {} object(s) had no free slot (room for {} Forge objects) and were NOT written.", report.over_slot_cap, super::mvar::H3_SLOTS - v.num_scenario_objects as usize)); }
        if report.unsaveable > 0 { note.push_str(&format!(" {} object(s) had no palette row and were NOT written.", report.unsaveable)); }
        if report.quotas_added > 0 { note.push_str(&format!(" {} quota(s) added to the table.", report.quotas_added)); }
        if report.scenario_deleted > 0 { note.push_str(&format!(" {} of the map's own object(s) deleted.", report.scenario_deleted)); }
        if report.not_removed > 0 { note.push_str(&format!(" {} machine(s) or effect(s) of the map could NOT be deleted: there is no room left in the variant, or one of the map's crates is attached to something.", report.not_removed)); }
        if report.scenario_moved > 0 { note.push_str(&format!(" {} of the map's own object(s) moved or edited.", report.scenario_moved)); }
        if report.limits_raised > 0 { note.push_str(&format!(" Raised the limit of {} item(s) so every one placed appears in game.", report.limits_raised)); }
        if !report.over_quota.is_empty() { note.push_str(&format!(" {} quota(s) are over their maximum.", report.over_quota.len())); }
        if dst.parent().and_then(|d| d.file_name()).map_or(false, |n| n.to_string_lossy().eq_ignore_ascii_case("hopper_map_variants")) {
            note.push_str(" Saved into hopper_map_variants: MCC's Custom Games list reads map_variants, so it will not appear there.");
        }
        *self.h3_edit.last_save_note.borrow_mut() = note.clone();
        *self.h3_edit.last_save_slots.borrow_mut() = slots;
        let written = list.iter().filter(|r| r.placed).count();
        log::info!("h3 mvar: saved {written} placed objects ({} records) -> {}{}{}", list.len(), dst.display(), if edited { " (header edited)" } else { "" }, note);
        Ok((written, report.over_slot_cap + report.unsaveable))
    }

    /// The Halo 3 save check: what a save is about to do that the user should hear about FIRST
    /// (objects past the bounds get clamped, past the slot cap or without a palette row get
    /// dropped, a quota over its maximum). `true` = the save is held and the
    /// window decides. Mirrors `h4_save_gate`.
    pub(crate) fn h3_save_gate(&mut self, action: BspWarnAction) -> bool {
        if !self.h3_active { return false; }
        if self.h3_edit.save_skip_once {
            self.h3_edit.save_skip_once = false;
            return false;
        }
        match self.h3_build_save() {
            Ok(b) => {
                let gate = H3SaveGate::from_built(&b, &self.h3_edit.items);
                if gate.is_clean() { false } else { self.h3_edit.save_pending = Some((action, gate)); true }
            }
            Err(e) => { self.spawn_status = format!("Save: {e}"); true }
        }
    }

    /// The Halo 3 save-check window: double-click an out-of-bounds row to select the object and fly
    /// to it; "Save anyway" proceeds (clamping / dropping as listed), "Cancel" drops the save.
    pub(crate) fn h3_save_window_ui(&mut self, ctx: &egui::Context) {
        let Some((action, gate)) = self.h3_edit.save_pending.clone() else { return };
        let bounds = self.h3_scene.as_ref().and_then(|s| s.variant()).map(|(_, v)| v.bounds);
        // rows follow the live positions: an object moved back inside drops off the list
        let oob: Vec<u32> = gate.out_of_bounds.iter().copied().filter(|d| {
            match (bounds, self.mvar_objects.iter().chain(self.local_objects.iter()).find(|o| o.datum == *d)) {
                (Some(b), Some(o)) => o.pos[0] < b[0] || o.pos[0] > b[1] || o.pos[1] < b[2] || o.pos[1] > b[3] || o.pos[2] < b[4] || o.pos[2] > b[5],
                _ => false,
            }
        }).collect();
        let (mut save_anyway, mut cancel, mut win_open) = (false, false, true);
        let cap = self.h3_slot_budget().map_or(super::mvar::H3_SLOTS, |(_, cap)| cap);
        let mut goto: Option<u32> = None;
        let orange = egui::Color32::from_rgb(255, 160, 60);
        let red = egui::Color32::from_rgb(255, 90, 70);
        egui::Window::new("Halo 3 save check")
            .open(&mut win_open)
            .default_size([560.0, 320.0])
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.screen_rect().center())
            .collapsible(false)
            .resizable(true)
            .show(ctx, |ui| {
                ui.separator();
                if !oob.is_empty() {
                    ui.label(egui::RichText::new(format!("{} object(s) are outside the variant bounds.", oob.len())).color(orange).strong());
                    if let Some(b) = bounds {
                        ui.small(format!("Bounds x [{:.1}, {:.1}]  y [{:.1}, {:.1}]  z [{:.1}, {:.1}]. A position outside them cannot be encoded: saving CLAMPS these to the nearest edge. Double-click a row to select the object and fly to it.", b[0], b[1], b[2], b[3], b[4], b[5]));
                    }
                    let row_h = ui.spacing().interact_size.y;
                    egui::ScrollArea::vertical().id_salt("h3-oob").max_height(150.0).auto_shrink([false, false]).show_rows(ui, row_h, oob.len(), |ui, range| {
                        for k in range {
                            let d = oob[k];
                            let name = self.mvar_meta.get(&d).map(|m| m.name.clone()).unwrap_or_default();
                            let pos = self.mvar_objects.iter().chain(self.local_objects.iter()).find(|o| o.datum == d).map(|o| o.pos).unwrap_or_default();
                            let text = format!("{}  ({:.1}, {:.1}, {:.1})", crate::prettify_stringid(&name), pos[0], pos[1], pos[2]);
                            let r = ui.add_sized([ui.available_width(), row_h], egui::SelectableLabel::new(self.selected_set.contains(&d), text));
                            if r.double_clicked() { goto = Some(d); }
                        }
                    });
                }
                for (name, n, allowed) in &gate.over_quota {
                    ui.label(egui::RichText::new(format!("{name}: {n} placed, the palette allows {allowed}.")).color(orange))
                        .on_hover_text("The game does not create objects past this limit: the extra ones will be missing in the match.");
                }
                if gate.no_slot > 0 {
                    ui.label(egui::RichText::new(format!("{} object(s) have no free slot and will NOT be written: this map variant has room for {} Forge objects ({} slots minus the map's own {}).", gate.no_slot, cap, super::mvar::H3_SLOTS, super::mvar::H3_SLOTS - cap)).color(red));
                }
                if gate.unsaveable > 0 {
                    ui.label(egui::RichText::new(format!("{} object(s) have no palette row and will NOT be written.", gate.unsaveable)).color(red));
                }
                ui.separator();
                ui.horizontal(|ui| {
                    let verb = match action { BspWarnAction::Save => "Save anyway", BspWarnAction::SaveAs => "Save As anyway" };
                    if ui.button(verb).clicked() { save_anyway = true; }
                    if ui.button("Cancel").clicked() { cancel = true; }
                });
            });
        if let Some(d) = goto {
            self.selected_set = vec![d];
            self.selected_datum = Some(d);
            self.obj_list_anchor = Some(d);
            self.obj_list_last_sel = Some(d);
            self.apply_selection_highlight();
            self.frame_selected();
            self.h3_edit.save_pending = None;
            return;
        }
        if save_anyway {
            self.h3_edit.save_pending = None;
            self.h3_edit.save_skip_once = true;
            match action {
                BspWarnAction::Save => self.save_current_variant(),
                BspWarnAction::SaveAs => self.save_variant_as(),
            }
            self.h3_edit.save_skip_once = false;
            return;
        }
        if cancel || !win_open {
            self.h3_edit.save_pending = None;
            self.status = "Save cancelled.".into();
        }
    }

    /// After a save the placed rows have records on disk: re-read the file so the editor's
    /// source records (slots included) match it, keeping the live objects' datums.
    pub(crate) fn h3_resync_after_save(&mut self, path: &Path) {
        let Ok(v) = parse_h3_variant(path) else { return };
        let Some(es) = self.h3_scene.as_mut() else { return };
        es.set_variant(Some((path.to_path_buf(), v.clone())));
        // every object's record is the one the save wrote for it; the base map's own objects follow
        // their slot (the file's record, deleted ones included, is theirs now)
        let scn_slots: std::collections::HashSet<usize> = self.h3_edit.scn.iter().map(|e| e.rec.slot).collect();
        for e in self.h3_edit.scn.iter_mut().filter(|e| e.fixed.is_none()) {
            if let Some(r) = v.objects.iter().find(|o| o.slot == e.rec.slot) { e.rec = r.clone(); }
        }
        let slots = std::mem::take(&mut *self.h3_edit.last_save_slots.borrow_mut());
        let (src, kept) = super::edit::records_after_save(&v, &scn_slots, &slots, &self.h3_edit.src);
        for d in slots.keys() {
            let Some(r) = src.get(d) else { continue };
            if let Some(m) = self.mvar_meta.get_mut(d) {
                m.slot = r.slot.min(0xFFFE) as u16;
                if !is_scenario_datum(*d) { m.folder = r.quota.clamp(0, 0xFFFE) as u16; }
            }
            self.h3_edit.placed_rows.remove(d);
        }
        self.h3_edit.src = src;
        self.h3_edit.kept = kept;
    }
}

/// The multiplayer object type's name (the tag enum; confirmed against the palette names).
/// The `get <datum>` lines of a Halo 3 object: every property its record stores, by the names `set` takes.
pub fn h3_physics_name(placement: u8) -> &'static str {
    if placement & MP_PHASED != 0 { "phased" } else if placement & MP_FIXED != 0 { "fixed" } else { "normal" }
}

pub fn h3_dump_lines(m: &ObjMeta) -> String {
    let shapes = ["none", "sphere", "cylinder", "box"];
    let role = StorageRole::of(m.cached_type);
    let sym = match m.placement & MP_SYMMETRY_MASK { 0x0C => "both", 0x04 => "symmetric", 0x08 => "asymmetric", _ => "forge" };
    let mut s = format!("  name={}\n  object type={} ({})  team={}  respawn={}\n  physics={} symmetry={sym} unique={} placed_at_start={} flags=0x{:02X}\n  engine=0x{:03X}\n  quota={}\n",
        m.name, m.cached_type, h3_type_name(m.cached_type), crate::forge_team_name(m.team as i32), m.respawn, h3_physics_name(m.placement),
        if m.placement & MP_UNIQUE != 0 { "on" } else { "off" }, if m.placement & MP_NOT_AT_START == 0 { "on" } else { "off" },
        m.placement, m.h3_engine, m.folder);
    match role {
        StorageRole::SpareClips => s.push_str(&format!("  spare_clips={}\n", m.weapon_clips)),
        StorageRole::TeleporterChannel => s.push_str(&format!("  teleporter_channel={}\n", m.tele_channel)),
        StorageRole::SpawnOrder => s.push_str(&format!("  spawn_order={}\n", m.spawn_seq)),
        StorageRole::None => {}
    }
    let sh = (m.boundary_shape as usize).min(3);
    if let Some(l) = &m.h3_link { s.push_str(&format!("  attached_to={:016x} moves_with_it={} offset={:.3?}{}\n", l.id, l.held, l.rel.pos.to_array(), if l.xbox && !l.edited { " (Xbox byte order: the PC game does not follow it)" } else { "" })); }
    let names: &[&str] = match sh { 1 => &["radius"], 2 => &["radius", "top", "bottom"], 3 => &["width", "length", "top", "bottom"], _ => &[] };
    s.push_str(&format!("  shape={}", shapes[sh]));
    for (k, n) in names.iter().enumerate() { s.push_str(&format!(" {n}={:.3}wu(q{})", super::edit::boundary_wu(m.boundary[k]), m.boundary[k])); }
    s.push('\n');
    s
}

/// The per-object properties the Halo 3 panel exposes, with the `set <datum> <field>` name that edits each one.
/// Reach / Halo 4 rows that are absent here are absent from the Halo 3 panel on purpose (see
/// `H3_HIDDEN_REACH_PROPERTIES`). The script-verb test below drives every entry, so a property added to the
/// panel without a verb (or the reverse) is caught.
pub const H3_PANEL_PROPERTIES: &[(&str, &str)] = &[
    ("team", "team"), ("spawn time (respawn rate)", "respawn"), ("spare clips (weapons, grenades)", "clips"),
    ("teleporter channel (teleporters)", "channel"), ("spawn order (spawns, objectives)", "spawn_order"),
    ("symmetry", "symmetry"), ("unique", "unique"), ("placed at start", "atstart"), ("game types (engine mask)", "engine"),
    ("boundary shape", "shape"), ("boundary size (radius / width / length / top / bottom)", "radius"),
];
/// Reach / Halo 4 properties a Halo 3 record has no field for (hidden from the panel, refused by `set`).
pub const H3_HIDDEN_REACH_PROPERTIES: &[&str] = &["color", "label", "scale", "scaled", "cached_type", "tele_passability"];

/// Slot of a named boundary size in a Halo 3 record's four quanta, by shape (mvar.rs: sphere radius; cylinder
/// radius / top / bottom; box width / length / top / bottom).
pub fn h3_boundary_slot(shape: u8, name: &str) -> Option<usize> {
    match (shape, name) {
        (1, "radius") | (2, "radius") | (3, "width") => Some(0),
        (2, "top") | (3, "length") => Some(1),
        (2, "bottom") | (3, "top") => Some(2),
        (3, "bottom") => Some(3),
        _ => None,
    }
}

fn h3_flag_value(value: &str) -> Result<bool, String> {
    match value.trim().to_lowercase().as_str() {
        "on" | "true" | "yes" | "1" => Ok(true),
        "off" | "false" | "no" | "0" => Ok(false),
        v => Err(format!("expected on|off, got '{v}'")),
    }
}

/// `set <datum> <field> <value>` for a Halo 3 object: the properties the Halo 3 record stores, under the Forge
/// menu's names (and the Reach script's names where the property is the same one). Returns Ok(true) when the
/// field was handled, Ok(false) to let the shared pseudo-flag fields (shadow, damage) fall through, and Err
/// with the reason for a Reach-only field.
pub fn h3_set_field(m: &mut ObjMeta, field: &str, value: &str) -> Result<bool, String> {
    let int = |lo: i64, hi: i64| -> Result<i64, String> {
        let v: i64 = value.trim().parse().map_err(|_| format!("{field} needs a whole number ({lo}..{hi})"))?;
        if v < lo || v > hi { return Err(format!("{field} must be {lo}..{hi}, got {v}")); }
        Ok(v)
    };
    let role = StorageRole::of(m.cached_type);
    let need = |want: StorageRole| -> Result<(), String> {
        if role == want { Ok(()) } else { Err(format!("{field}: a {} (type {}) has no '{}' in Halo 3{}", h3_type_name(m.cached_type), m.cached_type, want.label(),
            if role == StorageRole::None { String::new() } else { format!(" (it has '{}')", role.label()) })) }
    };
    match field {
        "team" => {
            let t = crate::script::parse_team(value)?;
            if t == 0xFF { return Err("a Halo 3 object has no 'none' team: use red..pink (0..7) or neutral (8)".into()); }
            m.team = t;
        }
        "respawn" | "spawntime" | "spawn_time" | "respawn_rate" => m.respawn = int(0, 255)? as u8,
        "spawnseq" | "spawn_seq" | "spawnsequence" | "spawn_sequence" | "spawnorder" | "spawn_order" => { need(StorageRole::SpawnOrder)?; m.spawn_seq = int(0, 255)? as i32; }
        "clips" | "spare_clips" | "weapon_clips" => { need(StorageRole::SpareClips)?; m.weapon_clips = int(0, 255)? as u8; }
        "channel" | "tele_channel" | "teleporter_channel" => { need(StorageRole::TeleporterChannel)?; m.tele_channel = int(0, 255)? as u8; }
        "symmetry" => {
            let sym = match value.trim().to_lowercase().as_str() {
                "both" => 0x0C, "symmetric" => 0x04, "asymmetric" => 0x08,
                "forge" | "never" => 0,
                v => return Err(format!("symmetry must be both|symmetric|asymmetric|forge, got '{v}'")),
            };
            m.placement = (m.placement & !MP_SYMMETRY_MASK) | sym;
        }
        "physics" => {
            let ph = match value.trim().to_lowercase().as_str() {
                "normal" => 0, "fixed" => MP_FIXED, "phased" => MP_PHASED,
                v => return Err(format!("physics must be normal|fixed|phased, got '{v}'")),
            };
            m.placement = (m.placement & !MP_PHYSICS_MASK) | ph;
        }
        "unique" | "unique_object" => { if h3_flag_value(value)? { m.placement |= MP_UNIQUE } else { m.placement &= !MP_UNIQUE } }
        "atstart" | "at_start" | "placed_at_start" | "on_map_at_start" => { if h3_flag_value(value)? { m.placement &= !MP_NOT_AT_START } else { m.placement |= MP_NOT_AT_START } }
        "engine" | "engines" | "gametypes" | "engine_flags" => {
            m.h3_engine = h3_mode_mask(value).ok_or("engine takes all, mode names (slayer,ctf,koth...) or a mask 1..0x3FF")?;
        }
        "shape" | "boundary" => {
            m.boundary_shape = match value.trim().to_lowercase().as_str() { "none" => 0, "sphere" => 1, "cylinder" => 2, "box" => 3, _ => return Err("shape must be none/sphere/cylinder/box".into()) };
        }
        "radius" | "width" | "length" | "top" | "bottom" => {
            let wu: f32 = value.trim().parse().map_err(|_| format!("{field} needs a number in world units (0..{})", super::mvar::H3_BOUNDARY_MAX))?;
            let k = h3_boundary_slot(m.boundary_shape, field).ok_or_else(|| format!("a {} boundary has no '{field}'", ["empty", "sphere", "cylinder", "box"][(m.boundary_shape as usize).min(3)]))?;
            m.boundary[k] = super::edit::boundary_q_of(wu);
        }
        "b0" | "b1" | "b2" | "b3" => { let k = (field.as_bytes()[1] - b'0') as usize; m.boundary[k] = int(0, 65535)? as u16; }
        "color" | "colour" | "label" | "scale" | "scaled" | "cached_type" | "cachedtype" | "tele_passability" | "passability" => {
            return Err(format!("'{field}' is a Reach / Halo 4 property: a Halo 3 record has no such field"));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The game modes of the 10-bit mask, in bit order (halo3.dll sub_1800DE108: game engine -> bit; every shipped
/// objective object carries exactly its own mode's bit, scenario.rs `engine_mask_probe`). Bit 9 has no mode.
pub const H3_MODES: [(&str, &str); 9] = [("CTF", "ctf"), ("Slayer", "slayer"), ("Oddball", "oddball"), ("King of the Hill", "koth"), ("Juggernaut", "juggernaut"),
    ("Territories", "territories"), ("Assault", "assault"), ("VIP", "vip"), ("Infection", "infection")];

/// The mask a `set engine` value names: `all`, a number, or mode names (`slayer,ctf`).
fn h3_mode_mask(v: &str) -> Option<u16> {
    let v = v.trim().to_lowercase();
    if v == "all" { return Some(0x3FF); }
    let n = match v.strip_prefix("0x") { Some(h) => u16::from_str_radix(h, 16).ok(), None => v.parse().ok() };
    let m = n.or_else(|| v.split([',', '+']).try_fold(0u16, |m, w| H3_MODES.iter().position(|k| k.1 == w.trim()).map(|b| m | 1 << b)))?;
    (1..=0x3FF).contains(&m).then_some(m)
}

pub fn h3_type_name(t: u8) -> &'static str {
    const N: [&str; 24] = ["ordinary", "weapon", "grenade", "projectile", "powerup", "equipment", "light land vehicle", "heavy land vehicle",
        "flying vehicle", "teleporter (2-way)", "teleporter sender", "teleporter receiver", "player spawn", "respawn zone", "oddball spawn",
        "flag / bomb spawn", "hold destination", "flag return / goal area", "hill", "infection haven", "territory", "VIP boundary",
        "VIP destination", "juggernaut destination"];
    N.get(t as usize).copied().unwrap_or("unknown")
}

/// Halo 3 records carry NO size field (`shared_storage` is spare clips / a channel / a spawn order,
/// nothing else), so scaling a selection can move its objects but never resize them. The note the
/// scale commit appends on a Halo 3 map instead of the Reach / Halo 4 "sizes land within" report.
pub fn scale_unsupported_note(h3_active: bool) -> Option<&'static str> {
    h3_active.then_some(" -- Halo 3 has no per-object size, so the objects were moved and not resized")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Object panel is pinned to the right, so its left edge is the only way to change its width: dragging
    /// it has to work with every Halo 3 row in it, both ways.
    #[test]
    fn the_object_panel_can_be_narrowed_and_widened() {
        for shape in 0..4u8 {
            let ctx = egui::Context::default();
            let mut m = ObjMeta { boundary_shape: shape, boundary: [30000; 4], h3_engine: 0x3FF, ..Default::default() };
            let mut frame = |events: Vec<egui::Event>| {
                let mut r = egui::Rect::NOTHING;
                let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0))), events, ..Default::default() };
                let _ = ctx.run(input, |ctx| {
                    r = crate::object_panel_window(ctx).show(ctx, |ui| {
                        egui::Grid::new("mvar-edit").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                            crate::App::h3_rows_modes(ui, &mut m);
                            crate::App::h3_rows_shape(ui, &mut m);
                            ui.label("run-time minimum");
                            grid_note(ui, "Placed machines do not run: they never turn or open. Attached to a turning one, they turn with it.");
                            ui.end_row();
                        });
                    }).unwrap().response.rect;
                });
                r
            };
            let mut drag = |to: f32| {
                let mut r = egui::Rect::NOTHING;
                for _ in 0..4 { r = frame(vec![]); }
                let (a, b) = (r.left_center(), egui::pos2(to, r.center().y));
                let press = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
                frame(vec![egui::Event::PointerMoved(a)]);
                frame(vec![press(a, true)]);
                for k in 1..=10 { frame(vec![egui::Event::PointerMoved(a + (b - a) * (k as f32 / 10.0))]); }
                for _ in 0..4 { frame(vec![]); } // the grid's columns follow a frame late
                frame(vec![press(b, false)]);
                for _ in 0..4 { r = frame(vec![]); }
                r
            };
            let first = drag(1592.0 - 300.0);
            let wide = drag(1592.0 - 600.0);
            let narrow = drag(1592.0 - 300.0);
            println!("PANEL shape {shape}: {:.0} -> {:.0} -> {:.0}", first.width(), wide.width(), narrow.width());
            assert!((wide.width() - 600.0).abs() < 12.0, "shape {shape}: asked for 600, got {}", wide.width());
            assert!((narrow.width() - 300.0).abs() < 12.0, "shape {shape}: asked for 300, got {}", narrow.width());
        }
    }
    use crate::h3::mvar::H3Quota;

    /// Each object type sends the panel field its role names to the record's shared byte, and a
    /// type with no role sends nothing (its byte rides through as read).
    #[test]
    fn each_object_type_edits_the_field_its_role_names() {
        for t in 0u8..24 {
            let om = ObjMeta { cached_type: t, weapon_clips: 11, tele_channel: 22, spawn_seq: 33, placement: 0x0C, ..Default::default() };
            let live = live_meta_of(&om, 8, None);
            let want = match t { 1 | 2 => Some(11), 9..=11 => Some(22), 12..=23 => Some(33), _ => None };
            assert_eq!(live.shared_storage, want, "object type {t}");
            assert_eq!(live.mp_bits, Some(0x0C), "object type {t}");
        }
        // the panel's spawn order is a signed int: out of byte range clamps instead of wrapping
        let big = ObjMeta { cached_type: 18, spawn_seq: 300, placement: 0x04, ..Default::default() };
        assert_eq!(live_meta_of(&big, 8, None).shared_storage, Some(255));
        let neg = ObjMeta { cached_type: 18, spawn_seq: -4, placement: 0x04, ..Default::default() };
        assert_eq!(live_meta_of(&neg, 8, None).shared_storage, Some(0));
        // only the bits the engine reads leave the placement byte
        let sym = ObjMeta { cached_type: 0, placement: 0xFF, ..Default::default() };
        assert_eq!(live_meta_of(&sym, 8, None).mp_bits, Some(0xCF));
    }

    /// The record's bytes land in the same fields `live_meta_of` reads them back from: load ->
    /// panel -> save is the identity for every type, so an untouched object is never rewritten.
    #[test]
    fn loading_then_saving_a_record_is_the_identity_for_every_role() {
        for t in [0u8, 1, 2, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 17, 18, 20, 22, 23] {
            let m = crate::h3::edit::H3ObjMeta { name: "x".into(), quota: 3, team: 8, object_type: t, spawn_time: 30, boundary_shape: 2,
                boundary_q: [1, 2, 3, 4], slot: 5, shared_storage: 7, mp_flags: 0x8C, game_engine_flags: 0x0A2, link: None };
            let om = obj_meta_from_h3(&m, [0.0; 3]);
            let live = live_meta_of(&om, m.team, None);
            match StorageRole::of(t) {
                StorageRole::None => assert_eq!(live.shared_storage, None, "type {t}"),
                _ => assert_eq!(live.shared_storage, Some(7), "type {t}: the shared byte did not survive load -> save"),
            }
            assert_eq!(live.mp_bits, Some(0x8C & MP_EDIT_MASK));
            assert_eq!(live.engine, Some(0x0A2));
            assert_eq!((live.boundary_shape, live.boundary_q, live.spawn_time), (2, [1, 2, 3, 4], 30));
        }
    }

    /// Every panel property has a `set` verb that reaches the ObjMeta field the save reads, and a Reach-only
    /// property is refused with a reason instead of being written to a record that cannot store it.
    #[test]
    fn every_panel_property_has_a_script_verb_that_reaches_the_save() {
        let mk = |t: u8| ObjMeta { cached_type: t, placement: 0x0C, h3_engine: 0x3FF, boundary_shape: 3, team: 8, ..Default::default() };
        let live = |m: &ObjMeta| live_meta_of(m, m.team, None);
        let mut m = mk(12); // a player spawn: spawn order
        assert_eq!(h3_set_field(&mut m, "team", "red"), Ok(true)); assert_eq!(m.team, 0);
        assert_eq!(h3_set_field(&mut m, "team", "7"), Ok(true)); assert_eq!(m.team, 7);
        assert!(h3_set_field(&mut m, "team", "none").is_err() && h3_set_field(&mut m, "team", "9").is_err(), "H3 has no 'none' team and no team past 8");
        assert_eq!(h3_set_field(&mut m, "respawn", "255"), Ok(true)); assert_eq!(live(&m).spawn_time, 255);
        assert!(h3_set_field(&mut m, "respawn", "256").is_err());
        assert_eq!(h3_set_field(&mut m, "spawn_order", "3"), Ok(true)); assert_eq!(live(&m).shared_storage, Some(3));
        assert!(h3_set_field(&mut m, "clips", "1").is_err() && h3_set_field(&mut m, "channel", "1").is_err(), "a spawn has neither clips nor a channel");
        for (v, bits) in [("both", 0x0C), ("symmetric", 0x04), ("asymmetric", 0x08)] {
            assert_eq!(h3_set_field(&mut m, "symmetry", v), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_SYMMETRY_MASK, bits);
        }
        assert_eq!(h3_set_field(&mut m, "symmetry", "forge"), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_SYMMETRY_MASK, 0);
        for (v, mask) in [("slayer", 2), ("ctf, koth", 9), ("0x10", 16), ("all", 0x3FF)] { assert_eq!(h3_set_field(&mut m, "engine", v), Ok(true)); assert_eq!(m.h3_engine, mask); }
        assert!(h3_set_field(&mut m, "engine", "ctf,golf").is_err());
        for (v, bits) in [("fixed", MP_FIXED), ("phased", MP_PHASED), ("normal", 0)] {
            assert_eq!(h3_set_field(&mut m, "physics", v), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_PHYSICS_MASK, bits);
        }
        assert_eq!(h3_set_field(&mut m, "unique", "on"), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_UNIQUE, MP_UNIQUE);
        assert_eq!(h3_set_field(&mut m, "unique", "off"), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_UNIQUE, 0);
        assert_eq!(h3_set_field(&mut m, "atstart", "off"), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_NOT_AT_START, MP_NOT_AT_START);
        assert_eq!(h3_set_field(&mut m, "atstart", "on"), Ok(true)); assert_eq!(live(&m).mp_bits.unwrap() & MP_NOT_AT_START, 0);
        assert!(h3_set_field(&mut m, "atstart", "maybe").is_err());
        assert_eq!(h3_set_field(&mut m, "engine", "0x021"), Ok(true)); assert_eq!(live(&m).engine, Some(0x021));
        assert_eq!(h3_set_field(&mut m, "engine", "all"), Ok(true)); assert_eq!(live(&m).engine, Some(0x3FF));
        assert!(h3_set_field(&mut m, "engine", "0").is_err() && h3_set_field(&mut m, "engine", "0x400").is_err());
        // the box: width / length / top / bottom land in quanta 0..3 in world units, clamped to the 60 wu range
        assert_eq!(h3_set_field(&mut m, "shape", "box"), Ok(true));
        for (f, k) in [("width", 0), ("length", 1), ("top", 2), ("bottom", 3)] {
            assert_eq!(h3_set_field(&mut m, f, "12.5"), Ok(true));
            assert!((super::super::edit::boundary_wu(live(&m).boundary_q[k]) - 12.5).abs() < 0.001, "{f}");
        }
        assert_eq!(h3_set_field(&mut m, "width", "90"), Ok(true)); assert_eq!(live(&m).boundary_q[0], 65535, "sizes clamp at 60 wu");
        assert!(h3_set_field(&mut m, "radius", "1").is_err(), "a box has no radius");
        assert_eq!(h3_set_field(&mut m, "shape", "cylinder"), Ok(true));
        for (f, k) in [("radius", 0), ("top", 1), ("bottom", 2)] { assert_eq!(h3_set_field(&mut m, f, "3"), Ok(true)); assert!((super::super::edit::boundary_wu(live(&m).boundary_q[k]) - 3.0).abs() < 0.001, "{f}"); }
        assert!(h3_set_field(&mut m, "width", "1").is_err());
        assert_eq!(h3_set_field(&mut m, "b3", "65535"), Ok(true)); assert_eq!(live(&m).boundary_q[3], 65535);
        assert!(h3_set_field(&mut m, "b0", "65536").is_err());
        // the storage roles
        let mut w = mk(1); assert_eq!(h3_set_field(&mut w, "clips", "4"), Ok(true)); assert_eq!(live(&w).shared_storage, Some(4));
        assert!(h3_set_field(&mut w, "spawn_order", "1").is_err());
        let mut t = mk(9); assert_eq!(h3_set_field(&mut t, "channel", "25"), Ok(true)); assert_eq!(live(&t).shared_storage, Some(25));
        // every Reach-only name is refused, and every panel property's verb exists
        for f in H3_HIDDEN_REACH_PROPERTIES { assert!(h3_set_field(&mut mk(0), f, "1").is_err(), "{f} must be refused on Halo 3"); }
        assert_eq!(h3_set_field(&mut mk(0), "shadow", "on"), Ok(false), "the display pseudo-flags fall through to the shared handler");
        for (name, verb) in H3_PANEL_PROPERTIES {
            let ok = ["team", "respawn", "clips", "channel", "spawn_order", "symmetry", "unique", "atstart", "engine", "shape", "radius"].contains(verb);
            assert!(ok, "{name}: verb '{verb}' is not one the test drives");
        }
    }

    /// The object dump names every stored property, and only those.
    #[test]
    fn the_object_dump_lists_the_halo_3_properties() {
        let m = ObjMeta { name: "weapons\\br".into(), cached_type: 1, weapon_clips: 4, respawn: 30, team: 8, placement: 0x0E, h3_engine: 0x3FF, boundary_shape: 1, boundary: [32768, 0, 0, 0], ..Default::default() };
        let d = h3_dump_lines(&m);
        for want in ["spare_clips=4", "symmetry=both", "placed_at_start=off", "unique=off", "engine=0x3FF", "shape=sphere radius=30.0"] { assert!(d.contains(want), "{want} missing from:\n{d}"); }
        assert!(!d.contains("color") && !d.contains("label"), "{d}");
    }

    /// Scaling a selection cannot resize anything on Halo 3 (the record has no size field) and
    /// says so; on every other game the Reach / Halo 4 report runs as before.
    #[test]
    fn scaling_on_halo_3_says_it_only_moves_things() {
        let n = scale_unsupported_note(true).expect("Halo 3 must explain itself");
        assert!(n.contains("moved") && n.contains("not resized"), "{n}");
        assert_eq!(scale_unsupported_note(false), None);
    }

    /// The save check lists the palette NAME of an over-limit quota (and "quota #n" for one with no
    /// palette row), and is clean exactly when nothing is wrong.
    #[test]
    fn the_save_gate_names_its_findings() {
        let item = H3PaletteItem { index: 0, block: 1, entry: 4, definition: (1 + 1) << 16 | 4, tag: 0, mode_tag: None, name: "battle_rifle".into(),
            category: "Weapons", price: 10.0, max_allowed: 8, mp: None };
        let mut v = H3Variant::default();
        v.quotas = vec![H3Quota { definition: item.definition, maximum_allowed: 8, ..Default::default() }, H3Quota { definition: 0x0009_0001, ..Default::default() }];
        let mk = |report: H3SaveReport| H3Built { src: std::path::PathBuf::new(), source: H3Variant::default(), v: v.clone(), slots: HashMap::new(), list: vec![], report };
        assert!(H3SaveGate::from_built(&mk(H3SaveReport::default()), &[item.clone()]).is_clean());
        let g = H3SaveGate::from_built(&mk(H3SaveReport { over_quota: vec![(0, 9, 8), (1, 3, 2)], ..Default::default() }), &[item.clone()]);
        assert_eq!(g.over_quota, vec![("battle_rifle".to_string(), 9, 8), ("quota #1".to_string(), 3, 2)]);
        assert!(!g.is_clean());
        assert!(H3SaveGate::from_built(&mk(H3SaveReport { over_budget: Some((9.0, 5.0)), ..Default::default() }), &[item.clone()]).is_clean(), "a match does not read the budget");
        for r in [
            H3SaveReport { out_of_bounds: vec![1], ..Default::default() },
            H3SaveReport { over_slot_cap: 1, ..Default::default() },
            H3SaveReport { unsaveable: 1, ..Default::default() },
        ] {
            assert!(!H3SaveGate::from_built(&mk(r.clone()), &[item.clone()]).is_clean(), "{r:?} must hold the save");
        }
    }
}
