//! Every Reach map and map variant on this computer: does the editor see every object?
//! Print-only (`--ignored --nocapture`): `RA` lines per map, `RV` per variant that loses something.
use crate::mapcat::{self, Game};
use std::collections::{BTreeMap, HashMap};

fn native() -> Option<hms_native::NativeDll> {
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).take(3).map(|d| d.join(crate::PAYLOAD_DLL)).find(|p| p.is_file()).and_then(|p| hms_native::NativeDll::load(&p).ok())
}

/// The palette as the scenario authors it: variants per entry, category by category.
fn raw_palette(n: &hms_native::NativeDll, c: hms_native::CacheHandle, scnr: u32) -> Option<Vec<Vec<u32>>> {
    let u = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let head = n.tag_meta(c, scnr, 0x228, 12)?;
    let cats = u(&head, 0);
    if cats == 0 || cats > 4096 { return Some(vec![]); }
    let b = n.tag_ptr_bytes(c, u(&head, 4), cats * 0x14)?;
    (0..cats as usize).map(|i| {
        let (k, p) = (u(&b, i * 0x14 + 8), u(&b, i * 0x14 + 12));
        if k == 0 { return Some(vec![]); }
        let e = n.tag_ptr_bytes(c, p, k * 0x1C)?;
        Some((0..k as usize).map(|j| u(&e, j * 0x1C + 4)).collect())
    }).collect()
}

#[test]
#[ignore]
fn audit_reach_variants() {
    let n = native().expect("native library");
    let cands = mapcat::enumerate();
    let mut files: Vec<std::path::PathBuf> = vec![];
    let mut dirs: Vec<std::path::PathBuf> = mapcat::variant_dirs();
    if let Some(d) = std::env::var_os("RA_DIRS") { dirs.extend(std::env::split_paths(&d)); }
    for d in dirs {
        files.extend(walk(&d, 6));
    }
    files.sort();
    files.dedup();
    let mut by_map: BTreeMap<usize, Vec<(std::path::PathBuf, crate::mvar::Variant)>> = BTreeMap::new();
    let (mut other, mut bad, mut nomap) = (0, 0, 0);
    for f in files {
        if crate::h4::mvar::is_h4_variant(&f) || crate::h3::mvar::is_h3_variant(&f) { other += 1; continue; }
        let Some(v) = crate::mvar::parse_variant(&f) else { bad += 1; println!("RX unreadable {}", f.display()); continue };
        match mapcat::find_map_for_variant(&cands, v.map_id, v.mcc_map_id) {
            Some(i) => by_map.entry(i).or_default().push((f, v)),
            None => { nomap += 1; println!("RX no map: id {} {}", v.map_id, f.display()); }
        }
    }
    println!("RX other games {other}, unreadable {bad}, no map {nomap}");
    for (i, m) in cands.iter().enumerate().filter(|(_, m)| m.game == Game::Reach) {
        if let Some(d) = m.path.parent() { n.set_shared_cache_dirs(&[d.to_path_buf()]); }
        let Ok(c) = n.open_cache(&m.path.to_string_lossy()) else { println!("RA cannot open {}", m.path.display()); continue };
        let Some(scnr) = n.find_scenario(c) else { continue };
        let pal = n.scnr_forge_palette_full(c, scnr);
        let raw = raw_palette(&n, c, scnr).unwrap_or_default();
        let entries: usize = raw.iter().map(|x| x.len()).sum();
        let rows: u32 = raw.iter().flatten().map(|&v| v.max(1)).sum();
        let most = raw.iter().flatten().copied().max().unwrap_or(0);
        let mut types: Vec<(u32, u32)> = vec![];
        for e in &pal { let k = (e.palette_index, e.entry_within); if !types.contains(&k) { types.push(k); } }
        let vs = by_map.remove(&i).unwrap_or_default();
        println!("RA {} cats {} entries {entries} rows {rows} most-variants {most} | hms rows {} types {} | variants {}{}", m.path.display(), raw.len(), pal.len(), types.len(), vs.len(),
            if types.len() != entries || (pal.len() as u32) < rows { "  <<< SHORT" } else { "" });
        let mut mode: HashMap<u32, u32> = HashMap::new();
        for (f, v) in vs {
            // the file's own count of each item against what was read
            let mut placed = [0u32; 256];
            for o in &v.objects { placed[o.folder as usize & 255] += 1; }
            let wrong = v.globals.quotas.iter().zip(placed).filter(|(q, n)| q.2 as u32 != (*n).min(255)).count();
            println!("RQ {wrong} of {} item counts differ, {} named locations: {}", v.num_quotas, v.objects.iter().filter(|o| o.cached_type == 19).count(), f.display());
            let (mut past, mut empty, mut fallback, mut par, mut oob) = (0, 0, 0, 0, 0);
            let mut nomode: BTreeMap<String, u32> = BTreeMap::new();
            for o in &v.objects {
                if o.spawn_rel >= 0 { par += 1; }
                if !o.in_bounds { oob += 1; }
                let Some(&(p, e)) = types.get(o.folder as usize) else { past += 1; continue };
                let exact = pal.iter().find(|x| (x.palette_index, x.entry_within, x.variant_within) == (p, e, o.item as u32));
                if exact.is_none() { fallback += 1; }
                let Some(r) = exact.or_else(|| pal.iter().find(|x| (x.palette_index, x.entry_within) == (p, e))) else { continue };
                if r.tag_short == 0 { empty += 1; continue; }
                let md = *mode.entry(r.tag_short).or_insert_with(|| n.resolve_mode(c, r.tag_short));
                if md == 0 || md == u32::MAX { *nomode.entry(format!("{}/{} {}", r.name, r.variant_name, n.tag_name(c, r.tag_short).unwrap_or_default())).or_default() += 1; }
            }
            if past + empty + fallback + par + oob > 0 || !nomode.is_empty() || v.num_quotas as usize != types.len() {
                println!("RV {} objs {} quotas {} past-palette {past} empty-slot {empty} fallback {fallback} no-model {nomode:?} parented {par} outside {oob}", f.display(), v.objects.len(), v.num_quotas);
            }
        }
        n.close_cache(c);
    }
}

/// `RM` lines: palette objects whose render model decodes to nothing, per installed Reach map.
#[test]
#[ignore]
fn audit_palette_models() {
    let only = std::env::var("RA_MAP").unwrap_or_default();
    for m in mapcat::enumerate().iter().filter(|m| m.game == Game::Reach && !m.path.starts_with("/mnt/win") && !m.file_name.contains("Copy") && m.file_name.contains(&only)) {
        let mut s = crate::scene::SceneController::new(native().expect("native library"));
        if s.open_cache(&m.path.to_string_lossy()).is_err() { println!("RM cannot open {}", m.path.display()); continue; }
        let tags = s.forge_palette_model_tags();
        if tags.is_empty() { continue; }
        s.predecode_tags(&tags);
        let bad: Vec<String> = tags.iter().filter(|&&t| s.count_failed_models(&[t]) > 0).map(|&t| s.tag_name_of(t)).collect();
        println!("RM {} models {} empty {}: {bad:?}", m.file_name, tags.len(), bad.len());
    }
}

fn walk(d: &std::path::Path, depth: u32) -> Vec<std::path::PathBuf> {
    let Ok(rd) = std::fs::read_dir(d) else { return vec![] };
    rd.flatten().map(|e| e.path()).flat_map(|p| {
        if p.is_dir() { if depth > 0 { walk(&p, depth - 1) } else { vec![] } }
        else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("mvar")) { vec![p] } else { vec![] }
    }).collect()
}
