//! #geom-pack (P4, item 4)  Optimisation passes over the packer's intermediate `Mesh`: vertex-cache triangle reordering
//! (a Forsyth-class greedy scorer, written fresh from the published scoring idea), first-use vertex reordering, vertex
//! weld with tolerance, triangle-strip generation (size only; the engine format enum permits type 5 = triangle strip)
//! and the ACMR measure. Every pass preserves the ORIENTED triangle set, the part (material) ranges and the UV2 pairing;
//! the tests prove it by canonical-triangle multiset comparison, never by eye.

use crate::geompack::{Mesh, PartDef, Vertex};
use serde::Serialize;
use std::collections::HashMap;

// ------------------------------------------------------------------------------------------------
// ACMR (average cache miss ratio) with a FIFO post-transform cache
// ------------------------------------------------------------------------------------------------

/// misses per triangle for a FIFO cache of `size` entries
pub fn acmr_fifo(indices: &[u32], size: usize) -> f64 {
    if indices.len() < 3 { return 0.0; }
    let mut cache: std::collections::VecDeque<u32> = std::collections::VecDeque::with_capacity(size + 1);
    let mut misses = 0u64;
    for &i in indices {
        if !cache.contains(&i) { misses += 1; cache.push_back(i); if cache.len() > size { cache.pop_front(); } }
    }
    misses as f64 / (indices.len() as f64 / 3.0)
}
/// ACMR over the parts of a mesh (a part is a draw call: the cache is cold at each part start)
pub fn acmr_parts(m: &Mesh, size: usize) -> (u64, u64) {
    let (mut misses, mut tris) = (0f64, 0u64);
    for p in &m.parts {
        let s = &m.indices[p.index_start as usize..(p.index_start + p.index_count) as usize];
        let t = s.len() as u64 / 3;
        misses += acmr_fifo(s, size) * t as f64;
        tris += t;
    }
    (misses.round() as u64, tris)
}

// ------------------------------------------------------------------------------------------------
// vertex-cache triangle reordering
// ------------------------------------------------------------------------------------------------

const CACHE: usize = 32;
const DECAY: f32 = 1.5;
const LAST_TRI: f32 = 0.75;
const BOOST_SCALE: f32 = 2.0;
const BOOST_POW: f32 = 0.5;

fn vscore(cache_pos: i32, valence: u32) -> f32 {
    if valence == 0 { return -1.0; }
    let mut s = if cache_pos < 0 { 0.0 } else if cache_pos < 3 { LAST_TRI } else { (1.0 - (cache_pos - 3) as f32 / (CACHE as f32 - 3.0)).powf(DECAY) };
    s += BOOST_SCALE * (valence as f32).powf(-BOOST_POW);
    s
}

/// Reorder the triangles of `idx` (a list) for post-transform cache locality. Same triangles, same orientation.
pub fn vertex_cache_order(idx: &[u32], vcount: usize) -> Vec<u32> {
    let nt = idx.len() / 3;
    if nt < 3 { return idx.to_vec(); }
    // adjacency: vertex -> triangles
    let mut valence = vec![0u32; vcount];
    for &i in idx { valence[i as usize] += 1; }
    let mut start = vec![0usize; vcount + 1];
    for v in 0..vcount { start[v + 1] = start[v] + valence[v] as usize; }
    let mut fill = start.clone();
    let mut adj = vec![0u32; idx.len()];
    for t in 0..nt { for k in 0..3 { let v = idx[3 * t + k] as usize; adj[fill[v]] = t as u32; fill[v] += 1; } }
    let mut cache_pos = vec![-1i32; vcount];
    let mut vs: Vec<f32> = (0..vcount).map(|v| vscore(-1, valence[v])).collect();
    let mut ts: Vec<f32> = (0..nt).map(|t| (0..3).map(|k| vs[idx[3 * t + k] as usize]).sum()).collect();
    let mut done = vec![false; nt];
    let mut out = Vec::with_capacity(idx.len());
    let mut cache: Vec<u32> = Vec::with_capacity(CACHE + 4);
    let mut best = (0..nt).max_by(|&a, &b| ts[a].partial_cmp(&ts[b]).unwrap()).unwrap();
    let mut scan_from = 0usize;
    for _ in 0..nt {
        done[best] = true;
        let tri = [idx[3 * best], idx[3 * best + 1], idx[3 * best + 2]];
        out.extend_from_slice(&tri);
        for &v in &tri { valence[v as usize] -= 1; }
        // move the triangle's vertices to the front of the cache (in order), push the rest back
        let mut newc: Vec<u32> = Vec::with_capacity(CACHE + 3);
        for &v in tri.iter().rev() { if !newc.contains(&v) { newc.push(v); } }
        for &v in &cache { if !newc.contains(&v) { newc.push(v); } }
        let dropped: Vec<u32> = if newc.len() > CACHE { newc.split_off(CACHE) } else { vec![] };
        let old_cache = std::mem::replace(&mut cache, newc);
        for &v in dropped.iter().chain(old_cache.iter()) { if !cache.contains(&v) { cache_pos[v as usize] = -1; } }
        for (p, &v) in cache.iter().enumerate() { cache_pos[v as usize] = p as i32; }
        // rescore affected vertices and their triangles
        let mut cand: Vec<u32> = Vec::new();
        for &v in cache.iter().chain(dropped.iter()) {
            let vi = v as usize;
            vs[vi] = vscore(cache_pos[vi], valence[vi]);
        }
        for &v in cache.iter().chain(dropped.iter()) {
            let vi = v as usize;
            for &t in &adj[start[vi]..start[vi + 1]] {
                let t = t as usize;
                if done[t] { continue; }
                ts[t] = (0..3).map(|k| vs[idx[3 * t + k] as usize]).sum();
                cand.push(t as u32);
            }
        }
        let mut nb: Option<usize> = None;
        for &t in &cand { let t = t as usize; if !done[t] && nb.map_or(true, |b| ts[t] > ts[b]) { nb = Some(t); } }
        best = match nb {
            Some(b) => b,
            None => { // cache exhausted: next best unfinished triangle globally
                while scan_from < nt && done[scan_from] { scan_from += 1; }
                if scan_from >= nt { break; }
                let mut b = scan_from;
                for t in scan_from..nt { if !done[t] && ts[t] > ts[b] { b = t; } }
                b
            }
        };
    }
    out
}

// ------------------------------------------------------------------------------------------------
// first-use vertex order
// ------------------------------------------------------------------------------------------------

/// `perm[new] = old` for vertices in order of first use over the (already reordered) indices; unreferenced vertices keep
/// their relative order at the end. Returns (perm, old->new).
pub fn first_use_perm(indices: &[u32], vcount: usize) -> (Vec<u32>, Vec<u32>) {
    let mut remap = vec![u32::MAX; vcount];
    let mut perm = Vec::with_capacity(vcount);
    for &i in indices { if remap[i as usize] == u32::MAX { remap[i as usize] = perm.len() as u32; perm.push(i); } }
    for v in 0..vcount { if remap[v] == u32::MAX { remap[v] = perm.len() as u32; perm.push(v as u32); } }
    (perm, remap)
}

// ------------------------------------------------------------------------------------------------
// full per-mesh pass: cache order per part, then first-use vertex order (UV2 follows)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct CacheOptStats { pub meshes: usize, pub triangles: u64, pub acmr16_before: f64, pub acmr16_after: f64, pub acmr32_before: f64, pub acmr32_after: f64, pub secs: f64 }

pub fn optimise_cache(m: &Mesh) -> Mesh {
    let mut idx = m.indices.clone();
    for p in &m.parts {
        let (a, b) = (p.index_start as usize, (p.index_start + p.index_count) as usize);
        let o = vertex_cache_order(&m.indices[a..b], m.verts.len());
        idx[a..b].copy_from_slice(&o);
    }
    let (perm, remap) = first_use_perm(&idx, m.verts.len());
    let verts: Vec<Vertex> = perm.iter().map(|&o| m.verts[o as usize]).collect();
    let uv2 = m.uv2.as_ref().map(|u| perm.iter().map(|&o| u[o as usize]).collect());
    let indices = idx.iter().map(|&i| remap[i as usize]).collect();
    Mesh { format: m.format, verts, uv2, indices, parts: m.parts.clone(), bounds: m.bounds }
}

/// Canonical oriented-triangle multiset of a mesh *by value* (position, normal, uv, uv2 bits) so reordering/remapping/welding
/// can be compared without caring about vertex numbering. Rotations of a triangle are the same oriented triangle.
pub fn canon_tris(m: &Mesh, part: Option<usize>) -> Vec<[[u32; 10]; 3]> {
    let key = |i: u32| -> [u32; 10] {
        let v = &m.verts[i as usize];
        let u2 = m.uv2.as_ref().map(|u| u[i as usize]).unwrap_or([0.0, 0.0]);
        [v.pos[0].to_bits(), v.pos[1].to_bits(), v.pos[2].to_bits(), v.normal[0].to_bits(), v.normal[1].to_bits(), v.normal[2].to_bits(), v.uv[0].to_bits(), v.uv[1].to_bits(), u2[0].to_bits(), u2[1].to_bits()]
    };
    let mut out = Vec::new();
    let ranges: Vec<(usize, usize)> = match part { Some(p) => vec![(m.parts[p].index_start as usize, (m.parts[p].index_start + m.parts[p].index_count) as usize)], None => vec![(0, m.indices.len())] };
    for (a, b) in ranges {
        for t in m.indices[a..b].chunks_exact(3) {
            let k = [key(t[0]), key(t[1]), key(t[2])];
            // rotate so the smallest key is first (keeps orientation)
            let r = (0..3).min_by_key(|&i| k[i]).unwrap();
            out.push([k[r], k[(r + 1) % 3], k[(r + 2) % 3]]);
        }
    }
    out.sort();
    out
}

// ------------------------------------------------------------------------------------------------
// vertex weld with tolerance
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize)]
pub struct WeldParams { pub pos_eps: f32, pub normal_cos: f32, pub uv_eps: f32, pub uv2_eps: f32 }
impl WeldParams {
    pub const EXACT: WeldParams = WeldParams { pos_eps: 0.0, normal_cos: 1.0, uv_eps: 0.0, uv2_eps: 0.0 };
    /// below the engine's own quantisation: half-float UV step near 1.0 is ~1e-3, u16 UV2 step 1.5e-5, int16 normal step 3e-5
    pub const FINE: WeldParams = WeldParams { pos_eps: 1e-4, normal_cos: 0.99999, uv_eps: 1e-4, uv2_eps: 2e-5 };
    pub const LOOSE: WeldParams = WeldParams { pos_eps: 1e-3, normal_cos: 0.9998, uv_eps: 1e-3, uv2_eps: 1e-4 };
}
#[derive(Debug, Clone, Default, Serialize)]
pub struct WeldStats { pub vertices_before: usize, pub vertices_after: usize, pub triangles_before: usize, pub triangles_after: usize, pub degenerate_removed: usize }

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

/// Merge vertices that are equal within the tolerances, rewrite indices, drop triangles that collapse, keep part ranges.
pub fn weld(m: &Mesh, w: &WeldParams) -> (Mesh, WeldStats) {
    let cell = w.pos_eps.max(1e-6);
    let key = |p: [f32; 3]| (((p[0] / cell).floor() as i64), ((p[1] / cell).floor() as i64), ((p[2] / cell).floor() as i64));
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    let mut remap = vec![0u32; m.verts.len()];
    let mut kept: Vec<u32> = Vec::new();
    for (i, v) in m.verts.iter().enumerate() {
        let u2 = m.uv2.as_ref().map(|u| u[i]);
        let (kx, ky, kz) = key(v.pos);
        let mut found: Option<u32> = None;
        'outer: for dx in -1..=1 { for dy in -1..=1 { for dz in -1..=1 {
            if let Some(list) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                for &k in list {
                    let o = &m.verts[kept[k as usize] as usize];
                    let ou2 = m.uv2.as_ref().map(|u| u[kept[k as usize] as usize]);
                    let pos_ok = (0..3).all(|a| (o.pos[a] - v.pos[a]).abs() <= w.pos_eps);
                    let uv_ok = (0..2).all(|a| (o.uv[a] - v.uv[a]).abs() <= w.uv_eps);
                    let n_ok = dot3(o.normal, v.normal) >= w.normal_cos && dot3(o.tangent, v.tangent) >= w.normal_cos;
                    let u2_ok = match (ou2, u2) { (Some(a), Some(b)) => (0..2).all(|ax| (a[ax] - b[ax]).abs() <= w.uv2_eps), (None, None) => true, _ => false };
                    if pos_ok && uv_ok && n_ok && u2_ok && o.pos_w.to_bits() == v.pos_w.to_bits() && o.nw == v.nw && o.tw == v.tw { found = Some(k); break 'outer; }
                }
            }
        } } }
        match found {
            Some(k) => remap[i] = k,
            None => { let k = kept.len() as u32; kept.push(i as u32); grid.entry((kx, ky, kz)).or_default().push(k); remap[i] = k; }
        }
    }
    let verts: Vec<Vertex> = kept.iter().map(|&o| m.verts[o as usize]).collect();
    let uv2 = m.uv2.as_ref().map(|u| kept.iter().map(|&o| u[o as usize]).collect());
    let mut indices = Vec::with_capacity(m.indices.len());
    let mut parts: Vec<PartDef> = Vec::new();
    let mut removed = 0;
    for p in &m.parts {
        let start = indices.len() as u32;
        for t in m.indices[p.index_start as usize..(p.index_start + p.index_count) as usize].chunks_exact(3) {
            let (a, b, c) = (remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]);
            if a == b || b == c || a == c { removed += 1; continue; }
            indices.extend_from_slice(&[a, b, c]);
        }
        let mut np = *p; np.index_start = start; np.index_count = indices.len() as u32 - start; parts.push(np);
    }
    let st = WeldStats { vertices_before: m.verts.len(), vertices_after: verts.len(), triangles_before: m.indices.len() / 3, triangles_after: indices.len() / 3, degenerate_removed: removed };
    (Mesh { format: m.format, verts, uv2, indices, parts, bounds: m.bounds }, st)
}

// ------------------------------------------------------------------------------------------------
// triangle strips (size measurement + decode for the oracle). Restart marker = all-ones of the index width.
// ------------------------------------------------------------------------------------------------

/// Greedy stripifier over a triangle list; returns a strip index stream with `restart` between strips. Orientation preserved.
pub fn stripify(list: &[u32], restart: u32) -> Vec<u32> {
    let nt = list.len() / 3;
    let mut edge: HashMap<(u32, u32), u32> = HashMap::with_capacity(nt * 3);
    for t in 0..nt { for k in 0..3 { edge.insert((list[3 * t + k], list[3 * t + (k + 1) % 3]), t as u32); } }
    let mut used = vec![false; nt];
    let mut out = Vec::with_capacity(list.len() / 2 + 8);
    let tri = |t: usize| (list[3 * t], list[3 * t + 1], list[3 * t + 2]);
    let neighbours = |t: usize, used: &[bool]| -> usize {
        let (a, b, c) = tri(t);
        [(b, a), (c, b), (a, c)].iter().filter(|e| edge.get(e).map_or(false, |&n| !used[n as usize])).count()
    };
    // start triangles in order of fewest free neighbours (strip ends first)
    let mut order: Vec<usize> = (0..nt).collect();
    order.sort_by_key(|&t| neighbours(t, &used));
    for &s in &order {
        if used[s] { continue; }
        let mut best: Vec<u32> = Vec::new();
        let mut best_used: Vec<usize> = Vec::new();
        for rot in 0..3 {
            let (a, b, c) = tri(s);
            let r = [a, b, c];
            let (v0, v1, v2) = (r[rot], r[(rot + 1) % 3], r[(rot + 2) % 3]);
            let mut strip = vec![v0, v1, v2];
            let mut tris = vec![s];
            let mut local: std::collections::HashSet<usize> = std::collections::HashSet::new();
            local.insert(s);
            loop {
                let i = strip.len() - 3; // index of the last triangle
                let (x, y, z) = (strip[i], strip[i + 1], strip[i + 2]);
                // oriented triple of the last triangle
                let (oa, ob, oc) = if i % 2 == 0 { (x, y, z) } else { (y, x, z) };
                // required directed edge of the neighbour
                let need = if i % 2 == 0 { (oc, ob) } else { (oa, oc) };
                let Some(&n) = edge.get(&need) else { break };
                let n = n as usize;
                if used[n] || local.contains(&n) { break; }
                let (na, nb, nc) = tri(n);
                let nr = [na, nb, nc];
                let third = (0..3).map(|k| nr[k]).find(|&v| v != need.0 && v != need.1).unwrap();
                strip.push(third);
                local.insert(n);
                tris.push(n);
            }
            if strip.len() > best.len() { best = strip; best_used = tris; }
        }
        for t in best_used { used[t] = true; }
        if !out.is_empty() { out.push(restart); }
        out.extend_from_slice(&best);
    }
    out
}

/// expand a restart-delimited strip stream back to an ORIENTED triangle list (same rule as the production decoder's StripToList)
pub fn unstrip(strip: &[u32], restart: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for s in strip.split(|&i| i == restart) {
        for i in 0..s.len().saturating_sub(2) {
            let (a, b, c) = (s[i], s[i + 1], s[i + 2]);
            if a == b || b == c || a == c { continue; }
            if i % 2 == 0 { out.extend_from_slice(&[a, b, c]); } else { out.extend_from_slice(&[b, a, c]); }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geompack::{Vertex, VFMT_WORLD};

    /// a w x h grid of quads, vertices numbered in a deliberately cache-hostile (hashed) order
    fn grid(w: usize, h: usize) -> Mesh {
        let n = (w + 1) * (h + 1);
        let mut perm: Vec<usize> = (0..n).collect();
        let mut s = 7u64;
        for i in (1..n).rev() { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); perm.swap(i, (s >> 33) as usize % (i + 1)); }
        let mut verts = vec![Vertex::new([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0; 2]); n];
        for y in 0..=h { for x in 0..=w { let i = perm[y * (w + 1) + x]; verts[i].pos = [x as f32, y as f32, 0.0]; verts[i].uv = [x as f32 / w as f32, y as f32 / h as f32]; } }
        let mut indices = Vec::new();
        for y in 0..h { for x in 0..w {
            let (a, b, c, d) = (perm[y * (w + 1) + x] as u32, perm[y * (w + 1) + x + 1] as u32, perm[(y + 1) * (w + 1) + x] as u32, perm[(y + 1) * (w + 1) + x + 1] as u32);
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        } }
        let n_idx = indices.len() as u32;
        Mesh { format: VFMT_WORLD, verts, uv2: None, indices, parts: vec![PartDef { shader: 0, sort: -1, index_start: 0, index_count: n_idx, part_type: 2, flags: 8, vertex_count: n as u32 }], bounds: None }
    }

    #[test]
    fn cache_order_improves_acmr_and_preserves_triangles() {
        let m = grid(40, 40);
        let o = optimise_cache(&m);
        let before = acmr_parts(&m, 16); let after = acmr_parts(&o, 16);
        let (b, a) = (before.0 as f64 / before.1 as f64, after.0 as f64 / after.1 as f64);
        eprintln!("grid 40x40 ACMR16 {b:.3} -> {a:.3}");
        assert!(a < b * 0.7, "optimiser must cut ACMR substantially on a hostile order ({b} -> {a})");
        assert!(a < 0.75, "a grid should reach ~0.5-0.7 ACMR, got {a}");
        assert_eq!(canon_tris(&m, None), canon_tris(&o, None), "oriented triangle multiset must be unchanged");
    }

    #[test]
    fn weld_exact_merges_duplicates_and_keeps_triangles() {
        let m = grid(10, 10);
        // duplicate every vertex and re-point half of the indices to the copies
        let mut d = m.clone();
        let n = d.verts.len();
        for i in 0..n { let v = d.verts[i]; d.verts.push(v); }
        for (k, ix) in d.indices.iter_mut().enumerate() { if k % 2 == 0 { *ix += n as u32; } }
        let (w, st) = weld(&d, &WeldParams::EXACT);
        assert_eq!(st.vertices_after, n, "every duplicate must merge");
        assert_eq!(st.degenerate_removed, 0);
        assert_eq!(canon_tris(&d, None), canon_tris(&w, None));
        // a perturbation inside FINE merges, outside does not
        let mut p = m.clone(); let v0 = p.verts[0]; let mut v1 = v0; v1.pos[0] += 5e-5; p.verts.push(v1);
        p.indices.extend_from_slice(&[0, 1, (p.verts.len() - 1) as u32]); p.parts[0].index_count += 3;
        let (_, s_fine) = weld(&p, &WeldParams::FINE); let (_, s_exact) = weld(&p, &WeldParams::EXACT);
        assert_eq!(s_fine.vertices_after, m.verts.len()); assert_eq!(s_exact.vertices_after, m.verts.len() + 1);
    }

    #[test]
    fn strips_decode_to_the_same_oriented_triangles() {
        let m = grid(30, 30);
        let o = optimise_cache(&m);
        let s = stripify(&o.indices, 0xFFFF);
        let back = unstrip(&s, 0xFFFF);
        let mk = |idx: Vec<u32>| Mesh { indices: idx, parts: vec![], ..o.clone() };
        assert_eq!(canon_tris(&mk(o.indices.clone()), None), canon_tris(&mk(back), None), "strip round-trip must preserve oriented triangles");
        assert!(s.len() < o.indices.len(), "a regular grid must strip smaller than the list ({} vs {})", s.len(), o.indices.len());
        eprintln!("grid 30x30 list {} idx -> strip {} idx", o.indices.len(), s.len());
    }
}
