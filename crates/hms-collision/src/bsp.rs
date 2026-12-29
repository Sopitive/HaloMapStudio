//! Collision BSP builder + serialiser + reference queries.
//!
//! Output = the engine's `global_collision_bsp` (9 blocks: bsp3d nodes, kd super nodes, planes,
//! leaves, bsp2d references, bsp2d nodes, surfaces, edges, vertices) in the SMALL or LARGE
//! element format, laid out exactly as the cache resource stores it (research note 05 s.2.3).
//!
//! Build algorithm (what is PROVEN from the Tool and what is this crate's own choice):
//! * PROVEN (Tool `new_build_bsp3d.cpp`, decompiled `sub_1401BE480 / BDBF0 / C0D70`): the tree is
//!   built by recursive splitting with candidate planes taken from the polygon planes; a candidate
//!   scores `2.5 * (2T + |B-A| + (T-B-A)) + 0.15 * T'` where T = number of polygon-plane groups,
//!   B / A = groups (fractionally, per polygon) completely below / above, T' = T minus the
//!   coplanar group; polygons are never split in the output (only their leaf references change);
//!   planes within 2^-12 (0.000244140625) are coplanar; depth limit 128 (the engine plane stack).
//! * OWN CHOICE (not the Tool's): surface-plane-only splitters (so leaf classification is exact
//!   without the Tool's connected-cell flood fill), no volume term in the cost, sampled candidate
//!   set for large inputs, no kd super nodes (the engine starts at node 0 when the count is 0).
//!
//! Semantics (PROVEN by the engine-faithful reader in `hms-app::collision_bsp`, 156/158 stock BSPs
//! agree with brute force): child 0 = back, child 1 = front; `NONE` child = solid; a leaf holds
//! references `(plane, flip)` to the faces of its cell; `flip` = the ray crosses the plane from its
//! back side; a reference is `(bsp2d root | direct surface)`.

use std::collections::HashMap;

pub type V3 = [f64; 3];

pub const EPS: f64 = 0.000244140625; // 2^-12, the Tool's bsp epsilon
/// A polygon joins an existing table plane when all its vertices lie within this distance (4 x EPS):
/// huge walls (+-5000 wu) whose normals differ by 1e-7 rad are the same plane for every purpose, and
/// two nearly-identical node planes make f32 ray walks cross them in the wrong order.
pub const MERGE_TOL: f64 = 4.0 * EPS;
pub const MAX_DEPTH: usize = 120; // engine plane stack is 128 deep (one slot reserved per kd marker)
pub const NONE: u32 = u32::MAX;
pub const LEAF_BIT: u32 = 0x8000_0000;

/// Surface flag bits (u8). 0x10 `invalid` is PROVEN (surfaces with it stay in the surface/edge tables but are
/// NOT in the BSP: the stock leaf references never contain them, verified by the query oracle); the rest follow
/// the source tag's list order.
pub mod flag {
    pub const TWO_SIDED: u8 = 0x01;
    pub const INVISIBLE: u8 = 0x02;
    pub const CLIMBABLE: u8 = 0x04;
    pub const INVALID: u8 = 0x10;
    /// The surface faces opposite to its table plane's normal (PROVEN on the forge_halo island:
    /// 846 of 60 685 surfaces, ring normal opposes the plane normal, all carry 0x80, none carries plane bit 15).
    pub const PLANE_NEGATED: u8 = 0x80;
}

/// Input polygon: a ring of vertex indices (counter-clockwise seen from the FRONT, i.e. the side
/// the surface collides from), the collision-materials index (-1 = none) and the surface flags.
#[derive(Clone, Debug)]
pub struct InPoly {
    pub ring: Vec<u32>,
    pub material: i16,
    pub flags: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub verts: Vec<[f32; 3]>,
    pub polys: Vec<InPoly>,
}

impl Mesh {
    /// Triangle soup constructor: `tris` index `verts`, `material[i]` / `flags[i]` per triangle.
    pub fn from_triangles(verts: Vec<[f32; 3]>, tris: &[[u32; 3]], material: &[i16], flags: &[u8]) -> Mesh {
        let polys = tris.iter().enumerate().map(|(i, t)| InPoly { ring: t.to_vec(), material: material.get(i).copied().unwrap_or(-1), flags: flags.get(i).copied().unwrap_or(0) }).collect();
        Mesh { verts, polys }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Vertices closer than this are welded (Tool: "welding points"). 0 = exact duplicates only.
    pub weld_tolerance: f32,
    /// Accept edges used by one surface only (default: error, as the Tool).
    pub allow_open_edges: bool,
    /// Give an edge that is traversed twice in the same direction (or shared by 3+ surfaces) its own open edge
    /// record per surface instead of failing (needed to rebuild stock data that contains such seams).
    pub lenient_edges: bool,
    /// `None` = automatic (small unless a limit is exceeded).
    pub large: Option<bool>,
    /// Candidate planes evaluated per node (the Tool evaluates all; this bounds build time).
    pub candidates: usize,
    /// Build subtrees on up to this many threads.
    pub threads: usize,
    /// Merge adjacent coplanar triangles into convex polygons first (fewer surfaces/edges).
    pub merge_coplanar: bool,
    /// Axis-aligned (kd) splitters for large sets; see [`KdMode`].
    pub kd: KdMode,
}

/// Whether sets with >= 75 polygon-plane groups (the Tool's threshold) also try axis-aligned splitters.
/// `Always` takes a kd plane whenever the threshold is met (for testing the path). `Auto` builds with surface planes only (exact classification, shallow trees on level geometry) and
/// retries with kd splitters only when that is too deep (terrain-like soups: every triangle its own plane).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KdMode {
    Auto,
    Always,
    Never,
}
impl Default for Options {
    fn default() -> Self {
        Options { weld_tolerance: 0.0, allow_open_edges: false, lenient_edges: false, large: None, candidates: 48, threads: 1, merge_coplanar: false, kd: KdMode::Auto }
    }
}

#[derive(Debug, Clone)]
pub enum BuildError {
    Empty,
    BadRing { poly: usize, why: String },
    OpenEdges { count: usize, sample: Vec<(u32, u32)> },
    InconsistentWinding { count: usize, sample: Vec<(u32, u32)> },
    NonManifold { count: usize, sample: Vec<(u32, u32)> },
    TooDeep { depth: usize },
    TooLarge(String),
}
impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildError::Empty => write!(f, "no usable surfaces (every polygon was degenerate)"),
            BuildError::BadRing { poly, why } => write!(f, "polygon {poly}: {why}"),
            BuildError::OpenEdges { count, sample } => write!(f, "there are {count} open edges (an edge used by one surface only; the mesh must be closed, e.g. a thick slab instead of a plane); first: {sample:?}"),
            BuildError::InconsistentWinding { count, sample } => write!(f, "{count} edges are traversed twice in the same direction (inconsistent windings); first: {sample:?}"),
            BuildError::NonManifold { count, sample } => write!(f, "{count} edges are shared by more than two surfaces; first: {sample:?}"),
            BuildError::TooDeep { depth } => write!(f, "bsp is too deep ({depth} > {MAX_DEPTH}); split the structure"),
            BuildError::TooLarge(s) => write!(f, "collision bsp too large: {s}"),
        }
    }
}
impl std::error::Error for BuildError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    /// Index into `planes`.
    pub plane: u32,
    /// The surface faces opposite to the table plane's normal.
    pub negated: bool,
    pub first_edge: u32,
    pub material: i16,
    pub flags: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub start: u32,
    pub end: u32,
    pub forward: u32,
    pub reverse: u32,
    /// Surface that traverses start->end (None = open edge).
    pub left: u32,
    pub right: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub first_edge: u32,
    pub sink: i32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub plane: u32,
    /// `NONE` (solid), `LEAF_BIT | leaf`, or a node index.
    pub back: u32,
    pub front: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaf {
    pub flags: u8,
    pub count: i32,
    pub first: i32,
}

/// A leaf reference: plane + flip + either a direct surface or a bsp2d root.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafRef {
    pub plane: u32,
    pub flip: bool,
    /// bsp2d child encoding: >= 0 node index, -1 none, <= -2 surface `-(v + 2)`.
    pub node: i64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct B2 {
    pub a: f32,
    pub b: f32,
    pub d: f32,
    /// Same child encoding as `LeafRef::node`.
    pub left: i64,
    pub right: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub input_polys: usize,
    pub dropped_degenerate: usize,
    pub welded_vertices: usize,
    pub merged_polys: usize,
    pub surfaces: usize,
    pub planes: usize,
    pub nodes: usize,
    pub leaves: usize,
    pub solid_children: usize,
    pub refs: usize,
    pub direct_refs: usize,
    pub bsp2d_nodes: usize,
    pub max_depth: usize,
    pub fragment_splits: usize,
    /// axis-aligned (non-surface) splitters used
    pub kd_splits: usize,
    /// leaves with neither a touching piece nor a class from their parent split (expected 0)
    pub unclassified_leaves: usize,
    pub max_plane_vertex_error: f64,
    /// seams given their own open edge record in lenient mode (stock data has a few)
    pub lenient_edges: usize,
    pub build_ms: u128,
}

#[derive(Clone, Debug, Default)]
pub struct Built {
    pub planes: Vec<[f32; 4]>,
    pub nodes: Vec<Node>,
    pub leaves: Vec<Leaf>,
    pub refs: Vec<LeafRef>,
    pub bsp2d: Vec<B2>,
    pub surfaces: Vec<Surface>,
    pub edges: Vec<Edge>,
    pub verts: Vec<Vertex>,
    pub stats: Stats,
}

// ---- vector helpers ---------------------------------------------------------------------------
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn f64v(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

/// Newell normal (unnormalised) of a ring.
fn newell(pts: &[V3]) -> V3 {
    let mut n = [0.0; 3];
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    n
}

// ================================ preparation ==================================================

struct Prep {
    verts: Vec<[f32; 3]>,
    polys: Vec<InPoly>,
    stats: Stats,
}

fn weld_and_clean(mesh: &Mesh, opts: &Options) -> Result<Prep, BuildError> {
    let mut stats = Stats { input_polys: mesh.polys.len(), ..Default::default() };
    // weld
    let tol = opts.weld_tolerance.max(0.0);
    let mut map: Vec<u32> = vec![0; mesh.verts.len()];
    let mut verts: Vec<[f32; 3]> = Vec::new();
    if tol > 0.0 {
        let cell = |p: [f32; 3]| -> (i64, i64, i64) { ((p[0] / tol).floor() as i64, (p[1] / tol).floor() as i64, (p[2] / tol).floor() as i64) };
        let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        for (i, &p) in mesh.verts.iter().enumerate() {
            let c = cell(p);
            let mut found = None;
            'o: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(l) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                            for &j in l {
                                let q = verts[j as usize];
                                if (q[0] - p[0]).abs() <= tol && (q[1] - p[1]).abs() <= tol && (q[2] - p[2]).abs() <= tol {
                                    found = Some(j);
                                    break 'o;
                                }
                            }
                        }
                    }
                }
            }
            map[i] = found.unwrap_or_else(|| {
                verts.push(p);
                grid.entry(c).or_default().push((verts.len() - 1) as u32);
                (verts.len() - 1) as u32
            });
        }
    } else {
        let mut ex: HashMap<[u32; 3], u32> = HashMap::new();
        for (i, &p) in mesh.verts.iter().enumerate() {
            let k = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
            map[i] = *ex.entry(k).or_insert_with(|| {
                verts.push(p);
                (verts.len() - 1) as u32
            });
        }
    }
    stats.welded_vertices = mesh.verts.len() - verts.len();
    let mut polys = Vec::with_capacity(mesh.polys.len());
    for (pi, p) in mesh.polys.iter().enumerate() {
        let mut ring: Vec<u32> = Vec::with_capacity(p.ring.len());
        for &v in &p.ring {
            let m = *map.get(v as usize).ok_or_else(|| BuildError::BadRing { poly: pi, why: format!("vertex index {v} out of range") })?;
            if ring.last() != Some(&m) {
                ring.push(m);
            }
        }
        while ring.len() > 1 && ring.first() == ring.last() {
            ring.pop();
        }
        let distinct: std::collections::HashSet<u32> = ring.iter().copied().collect();
        if ring.len() < 3 || distinct.len() != ring.len() {
            stats.dropped_degenerate += 1;
            continue;
        }
        let pts: Vec<V3> = ring.iter().map(|&v| f64v(verts[v as usize])).collect();
        let n = newell(&pts);
        if dot(n, n).sqrt() < 1e-9 {
            stats.dropped_degenerate += 1;
            continue;
        }
        polys.push(InPoly { ring, material: p.material, flags: p.flags & !flag::PLANE_NEGATED });
    }
    if polys.is_empty() {
        return Err(BuildError::Empty);
    }
    Ok(Prep { verts, polys, stats })
}

/// Greedy merge of adjacent coplanar convex polygons sharing exactly one edge (and the same
/// material/flags) into one convex polygon, to a fixed point.
fn merge_coplanar(prep: &mut Prep) {
    let before = prep.polys.len();
    let verts = &prep.verts;
    let pos = |v: u32| f64v(verts[v as usize]);
    loop {
        let n = prep.polys.len();
        // edge -> polys
        let mut emap: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (i, p) in prep.polys.iter().enumerate() {
            for k in 0..p.ring.len() {
                let (a, b) = (p.ring[k], p.ring[(k + 1) % p.ring.len()]);
                emap.entry((a, b)).or_default().push(i);
            }
        }
        let normals: Vec<V3> = prep
            .polys
            .iter()
            .map(|p| {
                let pts: Vec<V3> = p.ring.iter().map(|&v| pos(v)).collect();
                let n = newell(&pts);
                let l = dot(n, n).sqrt();
                [n[0] / l, n[1] / l, n[2] / l]
            })
            .collect();
        let mut dead = vec![false; n];
        let mut merged_any = false;
        let mut new_polys: Vec<InPoly> = Vec::new();
        for i in 0..n {
            if dead[i] {
                continue;
            }
            let mut cur = prep.polys[i].clone();
            let mut grown = true;
            while grown {
                grown = false;
                'search: for k in 0..cur.ring.len() {
                    let (a, b) = (cur.ring[k], cur.ring[(k + 1) % cur.ring.len()]);
                    let Some(others) = emap.get(&(b, a)) else { continue };
                    for &j in others {
                        // earlier polygons are already finalised in `new_polys`; only merge unprocessed ones
                        if j <= i || dead[j] {
                            continue;
                        }
                        let q = &prep.polys[j];
                        if q.material != cur.material || q.flags != cur.flags || dot(normals[i], normals[j]) < 1.0 - 1e-9 {
                            continue;
                        }
                        // shared edge must be the ONLY shared boundary
                        let shared = cur.ring.iter().filter(|v| q.ring.contains(v)).count();
                        if shared != 2 {
                            continue;
                        }
                        // splice q (minus the shared edge) into cur
                        let kq = q.ring.iter().position(|&v| v == b).unwrap();
                        if q.ring[(kq + 1) % q.ring.len()] != a {
                            continue;
                        }
                        let mut ring: Vec<u32> = Vec::new();
                        for t in 0..=cur.ring.len() - 1 {
                            ring.push(cur.ring[(k + 1 + t) % cur.ring.len()]);
                        } // starts at b ... ends at a
                        // ring now: b, ..., a  (cur without edge a->b); append q's path a -> ... -> b exclusive
                        let mut extra: Vec<u32> = Vec::new();
                        let mut t = (kq + 2) % q.ring.len();
                        while q.ring[t] != b {
                            extra.push(q.ring[t]);
                            t = (t + 1) % q.ring.len();
                        }
                        ring.extend(extra);
                        // convexity + collinearity cleanup
                        let pts: Vec<V3> = ring.iter().map(|&v| pos(v)).collect();
                        let nn = newell(&pts);
                        let ln = dot(nn, nn).sqrt();
                        if ln < 1e-9 {
                            continue;
                        }
                        let nrm = [nn[0] / ln, nn[1] / ln, nn[2] / ln];
                        let m = ring.len();
                        let mut convex = true;
                        let mut keep: Vec<u32> = Vec::new();
                        for t in 0..m {
                            let (p0, p1, p2) = (pts[(t + m - 1) % m], pts[t], pts[(t + 1) % m]);
                            let c = dot(cross(sub(p1, p0), sub(p2, p1)), nrm);
                            if c < -1e-9 {
                                convex = false;
                                break;
                            }
                            // collinear vertices are KEPT: a neighbour across that boundary may still have an
                            // edge ending there, and dropping the vertex would leave a T-junction
                            keep.push(ring[t]);
                        }
                        if !convex || keep.len() < 3 {
                            continue;
                        }
                        dead[j] = true;
                        cur.ring = keep;
                        grown = true;
                        merged_any = true;
                        break 'search;
                    }
                }
            }
            new_polys.push(cur);
        }
        prep.polys = new_polys;
        if !merged_any {
            break;
        }
        // restart with fresh edge map (rings changed)
    }
    prep.stats.merged_polys = before - prep.polys.len();
}

// ================================ planes + surfaces + edges ====================================

struct Geometry {
    planes: Vec<[f32; 4]>,
    surfaces: Vec<Surface>,
    edges: Vec<Edge>,
    verts: Vec<Vertex>,
    rings: Vec<Vec<u32>>,
    max_err: f64,
    lenient_edges: usize,
}

fn plane_for(pts: &[V3]) -> (V3, f64) {
    let n = newell(pts);
    let l = dot(n, n).sqrt();
    let n = [n[0] / l, n[1] / l, n[2] / l];
    let c = pts.iter().fold([0.0; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
    let c = [c[0] / pts.len() as f64, c[1] / pts.len() as f64, c[2] / pts.len() as f64];
    (n, dot(n, c))
}

fn build_geometry(prep: &Prep, allow_open: bool, lenient: bool) -> Result<Geometry, BuildError> {
    let mut planes: Vec<[f32; 4]> = Vec::new();
    let mut by_key: HashMap<[i64; 4], u32> = HashMap::new();
    let mut surfaces = Vec::with_capacity(prep.polys.len());
    let mut max_err = 0.0f64;
    let mut fit: Vec<(V3, f64, f64)> = Vec::new();
    let key = |n: V3, d: f64| -> [i64; 4] { [(n[0] * 32768.0).round() as i64, (n[1] * 32768.0).round() as i64, (n[2] * 32768.0).round() as i64, (d * 2048.0).round() as i64] };
    let plane_err = |pl: &[f32; 4], pts: &[V3]| -> f64 { pts.iter().map(|p| (pl[0] as f64 * p[0] + pl[1] as f64 * p[1] + pl[2] as f64 * p[2] - pl[3] as f64).abs()).fold(0.0, f64::max) };
    for p in &prep.polys {
        let pts: Vec<V3> = p.ring.iter().map(|&v| f64v(prep.verts[v as usize])).collect();
        let (n, d) = plane_for(&pts);
        // try the exact key, the key's neighbours in d, then the flipped plane
        let mut found: Option<(u32, bool)> = None;
        for (nn, dd, neg) in [(n, d, false), ([-n[0], -n[1], -n[2]], -d, true)] {
            let k = key(nn, dd);
            // neighbouring quantisation cells in every component: a normal sitting on a rounding
            // boundary (e.g. 0.70710678 -> n * 32768 = 23170.5) must still find its twin
            'cells: for dx in [0i64, -1, 1] {
                for dy in [0i64, -1, 1] {
                    for dz in [0i64, -1, 1] {
                        for dk in [0i64, -1, 1] {
                            if let Some(&idx) = by_key.get(&[k[0] + dx, k[1] + dy, k[2] + dz, k[3] + dk]) {
                                let pl = planes[idx as usize];
                                // the table plane (or its negation) must hold all of this polygon's vertices
                                if plane_err(&pl, &pts) <= MERGE_TOL {
                                    found = Some((idx, neg));
                                    break 'cells;
                                }
                            }
                        }
                    }
                }
            }
            if found.is_some() {
                break;
            }
        }
        let (idx, neg) = found.unwrap_or_else(|| {
            let pl = [n[0] as f32, n[1] as f32, n[2] as f32, d as f32];
            planes.push(pl);
            let idx = (planes.len() - 1) as u32;
            by_key.insert(key(n, d), idx);
            (idx, false)
        });
        // accumulate (area-weighted, in the table plane's orientation) for the refit below
        let w = area2(&pts);
        let sg = if neg { -1.0 } else { 1.0 };
        if fit.len() <= idx as usize {
            fit.resize(idx as usize + 1, ([0.0; 3], 0.0, 0.0));
        }
        let f = &mut fit[idx as usize];
        f.0 = [f.0[0] + sg * n[0] * w, f.0[1] + sg * n[1] * w, f.0[2] + sg * n[2] * w];
        f.1 += sg * d * w;
        f.2 += w;
        surfaces.push(Surface { plane: idx, negated: neg, first_edge: 0, material: p.material, flags: p.flags });
    }
    // refit every table plane to its members (area-weighted mean of their planes): halves the worst vertex error
    // of a merged plane, which matters at grazing incidence where a 1e-3 plane shift moves a hit by 5e-2
    for (i, f) in fit.iter().enumerate() {
        let l = dot(f.0, f.0).sqrt();
        if f.2 > 0.0 && l > 1e-12 {
            planes[i] = [(f.0[0] / l) as f32, (f.0[1] / l) as f32, (f.0[2] / l) as f32, (f.1 / l) as f32];
        }
    }
    for (s, p) in prep.polys.iter().enumerate() {
        let pts: Vec<V3> = p.ring.iter().map(|&v| f64v(prep.verts[v as usize])).collect();
        max_err = max_err.max(plane_err(&planes[surfaces[s].plane as usize], &pts));
    }
    // edges
    let mut edges: Vec<Edge> = Vec::new();
    let mut emap: HashMap<(u32, u32), u32> = HashMap::new();
    let mut ring_edges: Vec<Vec<u32>> = Vec::with_capacity(prep.polys.len());
    let (mut bad_dir, mut nonman) = (Vec::new(), Vec::new());
    for (s, p) in prep.polys.iter().enumerate() {
        let mut re = Vec::with_capacity(p.ring.len());
        for k in 0..p.ring.len() {
            let (a, b) = (p.ring[k], p.ring[(k + 1) % p.ring.len()]);
            let own_edge = |edges: &mut Vec<Edge>| {
                edges.push(Edge { start: a, end: b, forward: NONE, reverse: NONE, left: s as u32, right: NONE });
                (edges.len() - 1) as u32
            };
            let e = if let Some(&e) = emap.get(&(b, a)) {
                // the opposite direction was seen first: this surface is the right one
                if edges[e as usize].right != NONE {
                    nonman.push((a, b));
                    if lenient { own_edge(&mut edges) } else { e }
                } else {
                    edges[e as usize].right = s as u32;
                    e
                }
            } else if emap.contains_key(&(a, b)) {
                bad_dir.push((a, b));
                if lenient { own_edge(&mut edges) } else { emap[&(a, b)] }
            } else {
                let e = own_edge(&mut edges);
                emap.insert((a, b), e);
                e
            };
            re.push(e);
        }
        ring_edges.push(re);
    }
    let lenient_count = bad_dir.len() + nonman.len();
    if !lenient && !bad_dir.is_empty() {
        return Err(BuildError::InconsistentWinding { count: bad_dir.len(), sample: bad_dir.into_iter().take(5).collect() });
    }
    if !lenient && !nonman.is_empty() {
        return Err(BuildError::NonManifold { count: nonman.len(), sample: nonman.into_iter().take(5).collect() });
    }
    let open: Vec<(u32, u32)> = edges.iter().filter(|e| e.right == NONE).map(|e| (e.start, e.end)).collect();
    if !open.is_empty() && !allow_open {
        return Err(BuildError::OpenEdges { count: open.len(), sample: open.into_iter().take(5).collect() });
    }
    // forward / reverse links and surface first edges
    let mut verts: Vec<Vertex> = prep.verts.iter().map(|&p| Vertex { pos: p, first_edge: NONE, sink: 0 }).collect();
    for (s, re) in ring_edges.iter().enumerate() {
        surfaces[s].first_edge = re[0];
        for k in 0..re.len() {
            let (e, nx) = (re[k] as usize, re[(k + 1) % re.len()]);
            if edges[e].left == s as u32 {
                edges[e].forward = nx;
            } else {
                edges[e].reverse = nx;
            }
        }
    }
    for (i, e) in edges.iter().enumerate() {
        for v in [e.start, e.end] {
            if verts[v as usize].first_edge == NONE {
                verts[v as usize].first_edge = i as u32;
            }
        }
    }
    // an open edge has no right ring: point its reverse at itself so the walker terminates
    for (i, e) in edges.iter_mut().enumerate() {
        if e.reverse == NONE {
            e.reverse = i as u32;
        }
    }
    Ok(Geometry { planes, surfaces, edges, verts, rings: prep.polys.iter().map(|p| p.ring.clone()).collect(), max_err, lenient_edges: lenient_count })
}

// ================================ BSP tree =====================================================

#[derive(Clone)]
struct Frag {
    surf: u32,
    pts: Vec<V3>,
}
#[derive(Clone)]
struct Piece {
    surf: u32,
    plane: u32,
    flip: bool,
    visible: bool,
    pts: Vec<V3>,
}
#[derive(Clone)]
enum PlaneRef {
    Table(u32),
    /// An axis-aligned (kd) splitter that is not a surface plane; interned into the plane table when flattened.
    Kd([f32; 4]),
}
enum Tree {
    Solid,
    Leaf(Vec<Piece>),
    Node { plane: PlaneRef, back: Box<Tree>, front: Box<Tree> },
}

struct Ctx<'a> {
    planes: &'a [[f32; 4]],
    surfaces: &'a [Surface],
    candidates: usize,
    kd_threshold: std::sync::atomic::AtomicUsize,
    kd_force: bool,
    splits: std::sync::atomic::AtomicUsize,
    max_depth: std::sync::atomic::AtomicUsize,
    abort: std::sync::atomic::AtomicBool,
    kd_splits: std::sync::atomic::AtomicUsize,
    unclassified: std::sync::atomic::AtomicUsize,
}

#[derive(PartialEq, Clone, Copy)]
enum Side {
    Front,
    Back,
    On,
    Span,
}

fn classify(pl: &[f32; 4], pts: &[V3]) -> Side {
    let (mut mn, mut mx) = (f64::MAX, f64::MIN);
    for p in pts {
        let d = pl[0] as f64 * p[0] + pl[1] as f64 * p[1] + pl[2] as f64 * p[2] - pl[3] as f64;
        mn = mn.min(d);
        mx = mx.max(d);
    }
    if mn >= -EPS && mx <= EPS {
        Side::On
    } else if mn >= -EPS {
        Side::Front
    } else if mx <= EPS {
        Side::Back
    } else {
        Side::Span
    }
}

/// Split a convex polygon by a plane into (front, back) parts (either may be empty).
fn clip(pl: &[f32; 4], pts: &[V3]) -> (Vec<V3>, Vec<V3>) {
    let dist = |p: &V3| pl[0] as f64 * p[0] + pl[1] as f64 * p[1] + pl[2] as f64 * p[2] - pl[3] as f64;
    let (mut f, mut b) = (Vec::new(), Vec::new());
    let n = pts.len();
    for i in 0..n {
        let (a, c) = (pts[i], pts[(i + 1) % n]);
        let (da, dc) = (dist(&a), dist(&c));
        if da >= 0.0 {
            f.push(a);
        }
        if da <= 0.0 {
            b.push(a);
        }
        if (da > 0.0 && dc < 0.0) || (da < 0.0 && dc > 0.0) {
            let t = da / (da - dc);
            let m = [a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t, a[2] + (c[2] - a[2]) * t];
            f.push(m);
            b.push(m);
        }
    }
    if f.len() < 3 {
        f.clear()
    }
    if b.len() < 3 {
        b.clear()
    }
    (f, b)
}

fn area2(pts: &[V3]) -> f64 {
    let n = newell(pts);
    dot(n, n).sqrt()
}

/// Cost of splitting `frags` by plane `pl` (the Tool's formula). `h` = the table index when `pl` is a
/// surface plane (its own group is coplanar). Returns (cost, strictly front, strictly back, spanning).
fn cost_plane(frags: &[Frag], groups: &[(u32, Vec<usize>)], pl: &[f32; 4], h: Option<u32>) -> (f64, usize, usize, usize) {
    let (mut below, mut above) = (0.0f64, 0.0f64);
    let mut coplanar = false;
    let (mut nfront, mut nback, mut nspan) = (0usize, 0usize, 0usize);
    for (g, idx) in groups {
        if Some(*g) == h {
            coplanar = true;
            continue;
        }
        let (mut nb, mut na) = (0usize, 0usize);
        for &i in idx {
            match classify(pl, &frags[i].pts) {
                Side::Back => nb += 1,
                Side::Front => na += 1,
                Side::Span => nspan += 1,
                Side::On => {}
            }
        }
        nfront += na;
        nback += nb;
        below += nb as f64 / idx.len() as f64;
        above += na as f64 / idx.len() as f64;
    }
    let t = groups.len() as f64;
    let tp = if coplanar { t - 1.0 } else { t };
    ((2.0 * t + (below - above).abs() + (t - below - above)) * 2.5 + 0.15 * tp, nfront, nback, nspan)
}

enum Choice {
    Table(u32),
    Kd([f32; 4]),
}

fn choose_split(ctx: &Ctx, frags: &[Frag]) -> Choice {
    let mut groups: Vec<(u32, Vec<usize>)> = Vec::new();
    let mut pos: HashMap<u32, usize> = HashMap::new();
    for (i, f) in frags.iter().enumerate() {
        let pl = ctx.surfaces[f.surf as usize].plane;
        let k = *pos.entry(pl).or_insert_with(|| {
            groups.push((pl, Vec::new()));
            groups.len() - 1
        });
        groups[k].1.push(i);
    }
    // candidate planes: all groups when few, else the largest-area ones plus a deterministic stride
    let mut cand: Vec<u32> = groups.iter().map(|g| g.0).collect();
    if cand.len() > ctx.candidates {
        let mut area: Vec<(f64, u32)> = groups.iter().map(|(g, idx)| (idx.iter().map(|&i| area2(&frags[i].pts)).sum::<f64>(), *g)).collect();
        area.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let half = ctx.candidates / 2;
        let mut pick: Vec<u32> = area.iter().take(half).map(|x| x.1).collect();
        let rest = &area[half..];
        let stride = (rest.len() / (ctx.candidates - half)).max(1);
        pick.extend(rest.iter().step_by(stride).take(ctx.candidates - half).map(|x| x.1));
        cand = pick;
    }
    let mut best = (f64::MAX, cand[0]);
    for &h in &cand {
        let (c, ..) = cost_plane(frags, &groups, &ctx.planes[h as usize], Some(h));
        if c < best.0 - 1e-12 || ((c - best.0).abs() <= 1e-12 && h < best.1) {
            best = (c, h);
        }
    }
    // large sets: the Tool also tries axis-aligned planes (here at the median fragment centre); a kd plane
    // wins when it scores better, and always makes progress (both sides get fragments)
    let kd_t = ctx.kd_threshold.load(std::sync::atomic::Ordering::Relaxed);
    if groups.len() >= kd_t && frags.len() >= kd_t {
        let mut kbest: Option<(f64, [f32; 4])> = None;
        for axis in 0..3 {
            let mut centres: Vec<f64> = frags
                .iter()
                .map(|f| {
                    let (mut l, mut h) = (f64::MAX, f64::MIN);
                    for p in &f.pts {
                        l = l.min(p[axis]);
                        h = h.max(p[axis]);
                    }
                    0.5 * (l + h)
                })
                .collect();
            let mid = centres.len() / 2;
            centres.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
            let mut m = centres[mid];
            // never coincide with a surface plane: nudge off any coplanar fragment
            for nudge in [0.0, 4.0 * EPS, -4.0 * EPS, 16.0 * EPS, -16.0 * EPS, 64.0 * EPS, -64.0 * EPS] {
                let mut pl = [0.0f32; 4];
                pl[axis] = 1.0;
                pl[3] = (m + nudge) as f32;
                if frags.iter().any(|f| classify(&pl, &f.pts) == Side::On) {
                    continue;
                }
                m += nudge;
                break;
            }
            let mut pl = [0.0f32; 4];
            pl[axis] = 1.0;
            pl[3] = m as f32;
            if frags.iter().any(|f| classify(&pl, &f.pts) == Side::On) {
                continue;
            }
            let (c, nf, nb, ns) = cost_plane(frags, &groups, &pl, None);
            let progress = (nf + ns > 0) && (nb + ns > 0) && !(ns == 0 && (nf == 0 || nb == 0));
            if progress && kbest.map_or(true, |b| c < b.0) {
                kbest = Some((c, pl));
            }
        }
        if let Some((c, pl)) = kbest {
            if c < best.0 || ctx.kd_force {
                return Choice::Kd(pl);
            }
        }
    }
    Choice::Table(best.1)
}

/// Is a leaf cell empty space? Pieces on its boundary decide first (a face looking at it -> empty); then the
/// class established by the surface split that created it. Every leaf has one of the two: a kd split only
/// happens when both children receive fragments, so an empty-fragment child always comes from a surface split.
/// (The fallback, counted in `Stats::unclassified_leaves`, treats the cell as solid.)
fn leaf_empty(ctx: &Ctx, pieces: &[Piece], hint: Option<bool>) -> bool {
    if pieces.iter().any(|p| p.visible) {
        return true;
    }
    if let Some(h) = hint {
        return h;
    }
    if pieces.is_empty() {
        ctx.unclassified.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    false
}

fn make_leaf(ctx: &Ctx, pieces: Vec<Piece>, hint: Option<bool>) -> Tree {
    let empty = leaf_empty(ctx, &pieces, hint);
    let keep: Vec<Piece> = pieces.into_iter().filter(|p| p.visible || ctx.surfaces[p.surf as usize].flags & flag::TWO_SIDED != 0).collect();
    if keep.is_empty() && !empty {
        Tree::Solid
    } else {
        Tree::Leaf(keep)
    }
}

fn build_tree(ctx: &Ctx, frags: Vec<Frag>, bnd: Vec<Piece>, hint: Option<bool>, depth: usize, threads: usize) -> Result<Tree, BuildError> {
    ctx.max_depth.fetch_max(depth, std::sync::atomic::Ordering::Relaxed);
    if frags.is_empty() {
        return Ok(make_leaf(ctx, bnd, hint));
    }
    if depth >= MAX_DEPTH || ctx.abort.load(std::sync::atomic::Ordering::Relaxed) {
        ctx.abort.store(true, std::sync::atomic::Ordering::Relaxed);
        return Err(BuildError::TooDeep { depth });
    }
    let choice = choose_split(ctx, &frags);
    let (h, hp) = match &choice {
        Choice::Table(h) => (Some(*h), ctx.planes[*h as usize]),
        Choice::Kd(pl) => {
            ctx.kd_splits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (None, *pl)
        }
    };
    let (mut ff, mut bf) = (Vec::new(), Vec::new());
    let (mut fb, mut bb) = (Vec::new(), Vec::new());
    let (mut face_front, mut face_back) = (false, false);
    let hn = [hp[0] as f64, hp[1] as f64, hp[2] as f64];
    let mut splits = 0;
    for f in frags {
        // a fragment of a surface that IS on this table plane is coplanar by identity
        let side = if h.map_or(false, |h| ctx.surfaces[f.surf as usize].plane == h) { Side::On } else { classify(&hp, &f.pts) };
        match side {
            Side::Front => ff.push(f),
            Side::Back => bf.push(f),
            Side::On => {
                let h = h.expect("a kd plane never has coplanar fragments");
                let s = &ctx.surfaces[f.surf as usize];
                let sp = &ctx.planes[s.plane as usize];
                let mut sg = dot([sp[0] as f64, sp[1] as f64, sp[2] as f64], hn);
                if s.negated {
                    sg = -sg;
                }
                let front_facing = sg > 0.0;
                if s.flags & flag::TWO_SIDED != 0 {
                    // a two-sided sheet has empty space on BOTH sides
                    face_front = true;
                    face_back = true;
                } else if front_facing {
                    face_front = true
                } else {
                    face_back = true
                }
                fb.push(Piece { surf: f.surf, plane: h, flip: false, visible: front_facing, pts: f.pts.clone() });
                bb.push(Piece { surf: f.surf, plane: h, flip: true, visible: !front_facing, pts: f.pts });
            }
            Side::Span => {
                splits += 1;
                let (a, b) = clip(&hp, &f.pts);
                if !a.is_empty() {
                    ff.push(Frag { surf: f.surf, pts: a })
                }
                if !b.is_empty() {
                    bf.push(Frag { surf: f.surf, pts: b })
                }
            }
        }
    }
    ctx.splits.fetch_add(splits, std::sync::atomic::Ordering::Relaxed);
    for p in bnd {
        match classify(&hp, &p.pts) {
            Side::Front | Side::On => fb.push(p),
            Side::Back => bb.push(p),
            Side::Span => {
                let (a, b) = clip(&hp, &p.pts);
                if !a.is_empty() {
                    fb.push(Piece { pts: a, ..p.clone() })
                }
                if !b.is_empty() {
                    bb.push(Piece { pts: b, ..p })
                }
            }
        }
    }
    // only a surface split establishes the class of its children; a kd split passes nothing down
    let (hint_f, hint_b) = if h.is_some() { (Some(face_front), Some(face_back)) } else { (None, None) };
    let (front, back) = if threads > 1 && ff.len() + bf.len() > 2000 {
        let (t1, t2) = (threads / 2, threads - threads / 2);
        std::thread::scope(|sc| {
            let hf = sc.spawn(|| build_tree(ctx, ff, fb, hint_f, depth + 1, t1));
            let b = build_tree(ctx, bf, bb, hint_b, depth + 1, t2);
            (hf.join().unwrap(), b)
        })
    } else {
        (build_tree(ctx, ff, fb, hint_f, depth + 1, 1), build_tree(ctx, bf, bb, hint_b, depth + 1, 1))
    };
    let plane = match choice {
        Choice::Table(h) => PlaneRef::Table(h),
        Choice::Kd(pl) => PlaneRef::Kd(pl),
    };
    Ok(Tree::Node { plane, back: Box::new(back?), front: Box::new(front?) })
}

// ================================ bsp2d ========================================================

/// Engine projection of a face: (dominant axis, (ia, ib)) for table plane `n` and `flip`.
pub fn project_axes(n: [f32; 3], flip: bool) -> (usize, usize, usize) {
    const AXES: [(usize, usize); 6] = [(2, 1), (1, 2), (0, 2), (2, 0), (1, 0), (0, 1)];
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    let ax_i = if ax >= ay && ax >= az {
        0
    } else if ay >= az {
        1
    } else {
        2
    };
    let flag = (n[ax_i] > 0.0) ^ flip;
    let (ia, ib) = AXES[ax_i * 2 + flag as usize];
    (ax_i, ia, ib)
}

struct Frag2 {
    surf: u32,
    pts: Vec<[f64; 2]>,
}

fn clip2(a: f64, b: f64, d: f64, pts: &[[f64; 2]]) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let dist = |p: &[f64; 2]| a * p[0] + b * p[1] - d;
    let (mut f, mut bk) = (Vec::new(), Vec::new());
    let n = pts.len();
    for i in 0..n {
        let (p, q) = (pts[i], pts[(i + 1) % n]);
        let (dp, dq) = (dist(&p), dist(&q));
        if dp >= 0.0 {
            f.push(p)
        }
        if dp <= 0.0 {
            bk.push(p)
        }
        if (dp > 0.0 && dq < 0.0) || (dp < 0.0 && dq > 0.0) {
            let t = dp / (dp - dq);
            let m = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
            f.push(m);
            bk.push(m);
        }
    }
    if f.len() < 3 {
        f.clear()
    }
    if bk.len() < 3 {
        bk.clear()
    }
    (f, bk)
}

fn bsp2d_build(frags: Vec<Frag2>, out: &mut Vec<B2>, depth: usize) -> i64 {
    if frags.is_empty() {
        return -1;
    }
    let first = frags[0].surf;
    if frags.iter().all(|f| f.surf == first) || depth > 200 {
        return -(first as i64) - 2;
    }
    // candidate lines: every edge of a bounded sample of fragments
    let mut best: Option<(f64, f64, f64, f64)> = None; // cost, a, b, d
    let step = (frags.len() / 12).max(1);
    for f in frags.iter().step_by(step) {
        let n = f.pts.len();
        for k in 0..n {
            let (p, q) = (f.pts[k], f.pts[(k + 1) % n]);
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            let l = (dx * dx + dy * dy).sqrt();
            if l < 1e-9 {
                continue;
            }
            let (a, b) = (-dy / l, dx / l);
            let d = a * p[0] + b * p[1];
            let (mut nf, mut nb, mut ns) = (0usize, 0usize, 0usize);
            for g in &frags {
                let (mut mn, mut mx) = (f64::MAX, f64::MIN);
                for r in &g.pts {
                    let v = a * r[0] + b * r[1] - d;
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                if mn >= -1e-7 {
                    nf += 1
                } else if mx <= 1e-7 {
                    nb += 1
                } else {
                    ns += 1
                }
            }
            if (nf + ns == frags.len() && nb == 0) || (nb + ns == frags.len() && nf == 0) {
                continue; // no progress
            }
            let c = ns as f64 * 4.0 + (nf as f64 - nb as f64).abs();
            if best.map_or(true, |b| c < b.0) {
                best = Some((c, a, b, d));
            }
        }
    }
    let Some((_, a, b, d)) = best else {
        return -(first as i64) - 2; // coincident overlapping surfaces: first wins (documented)
    };
    let (mut fr, mut bk) = (Vec::new(), Vec::new());
    for g in frags {
        let (mut mn, mut mx) = (f64::MAX, f64::MIN);
        for r in &g.pts {
            let v = a * r[0] + b * r[1] - d;
            mn = mn.min(v);
            mx = mx.max(v);
        }
        if mn >= -1e-7 {
            fr.push(g)
        } else if mx <= 1e-7 {
            bk.push(g)
        } else {
            let (p, q) = clip2(a, b, d, &g.pts);
            if !p.is_empty() {
                fr.push(Frag2 { surf: g.surf, pts: p })
            }
            if !q.is_empty() {
                bk.push(Frag2 { surf: g.surf, pts: q })
            }
        }
    }
    let idx = out.len();
    out.push(B2 { a: a as f32, b: b as f32, d: d as f32, left: -1, right: -1 });
    // lookup: a*u + b*v - d >= 0 -> right child
    let r = bsp2d_build(fr, out, depth + 1);
    let l = bsp2d_build(bk, out, depth + 1);
    out[idx].left = l;
    out[idx].right = r;
    idx as i64
}

// ================================ flatten ======================================================

struct Flat<'a> {
    b: &'a mut Built,
    surfaces: Vec<Surface>,
}

fn flatten(f: &mut Flat, t: Tree) -> u32 {
    match t {
        Tree::Solid => {
            f.b.stats.solid_children += 1;
            NONE
        }
        Tree::Leaf(pieces) => {
            let li = f.b.leaves.len() as u32;
            f.b.leaves.push(Leaf { flags: 0, count: 0, first: -1 });
            // group by (plane, flip) preserving first appearance
            let mut order: Vec<(u32, bool)> = Vec::new();
            let mut groups: HashMap<(u32, bool), Vec<Piece>> = HashMap::new();
            let mut two_sided = false;
            for p in pieces {
                if f.surfaces[p.surf as usize].flags & flag::TWO_SIDED != 0 {
                    two_sided = true
                }
                let k = (p.plane, p.flip);
                if !groups.contains_key(&k) {
                    order.push(k);
                }
                groups.entry(k).or_default().push(p);
            }
            let first = f.b.refs.len() as i32;
            for k in &order {
                let ps = &groups[k];
                let s0 = ps[0].surf;
                let node = if ps.iter().all(|p| p.surf == s0) {
                    f.b.stats.direct_refs += 1;
                    -(s0 as i64) - 2
                } else {
                    let n = f.b.planes[k.0 as usize];
                    let (_, ia, ib) = project_axes([n[0], n[1], n[2]], k.1);
                    let fr2: Vec<Frag2> = ps.iter().map(|p| Frag2 { surf: p.surf, pts: p.pts.iter().map(|q| [q[ia], q[ib]]).collect() }).collect();
                    bsp2d_build(fr2, &mut f.b.bsp2d, 0)
                };
                f.b.refs.push(LeafRef { plane: k.0, flip: k.1, node });
            }
            let cnt = order.len() as i32;
            f.b.leaves[li as usize] = Leaf { flags: two_sided as u8, count: cnt, first: if cnt > 0 { first } else { -1 } };
            LEAF_BIT | li
        }
        Tree::Node { plane, back, front } => {
            let plane = match plane {
                PlaneRef::Table(h) => h,
                PlaneRef::Kd(pl) => {
                    f.b.planes.push(pl);
                    (f.b.planes.len() - 1) as u32
                }
            };
            let ni = f.b.nodes.len() as u32;
            f.b.nodes.push(Node { plane, back: NONE, front: NONE });
            let bc = flatten(f, *back);
            let fc = flatten(f, *front);
            f.b.nodes[ni as usize].back = bc;
            f.b.nodes[ni as usize].front = fc;
            ni
        }
    }
}

// ================================ public build =================================================

/// Build the collision BSP of `mesh`.
pub fn build(mesh: &Mesh, opts: &Options) -> Result<Built, BuildError> {
    let t0 = std::time::Instant::now();
    let mut prep = weld_and_clean(mesh, opts)?;
    if opts.merge_coplanar {
        merge_coplanar(&mut prep);
    }
    let geo = build_geometry(&prep, opts.allow_open_edges, opts.lenient_edges)?;
    let mut stats = prep.stats.clone();
    stats.surfaces = geo.surfaces.len();
    stats.planes = geo.planes.len();
    stats.max_plane_vertex_error = geo.max_err;
    stats.lenient_edges = geo.lenient_edges;
    let ctx = Ctx {
        planes: &geo.planes,
        surfaces: &geo.surfaces,
        candidates: opts.candidates.max(1),
        kd_threshold: std::sync::atomic::AtomicUsize::new(match opts.kd { KdMode::Always => 75, _ => usize::MAX }),
        kd_force: opts.kd == KdMode::Always,
        splits: 0.into(),
        max_depth: 0.into(),
        abort: false.into(),
        kd_splits: 0.into(),
        unclassified: 0.into(),
    };
    let frags: Vec<Frag> = geo.rings.iter().enumerate().filter(|(s, _)| geo.surfaces[*s].flags & flag::INVALID == 0).map(|(s, r)| Frag { surf: s as u32, pts: r.iter().map(|&v| f64v(prep.verts[v as usize])).collect() }).collect();
    // the root cell is "solid" until a surface says otherwise
    let tree = match opts.kd {
        KdMode::Never | KdMode::Always => build_tree(&ctx, frags, Vec::new(), None, 0, opts.threads.max(1))?,
        KdMode::Auto => match build_tree(&ctx, frags.clone(), Vec::new(), None, 0, opts.threads.max(1)) {
            Err(BuildError::TooDeep { .. }) => {
                ctx.kd_threshold.store(75, std::sync::atomic::Ordering::Relaxed);
                ctx.splits.store(0, std::sync::atomic::Ordering::Relaxed);
                ctx.max_depth.store(0, std::sync::atomic::Ordering::Relaxed);
                ctx.abort.store(false, std::sync::atomic::Ordering::Relaxed);
                build_tree(&ctx, frags, Vec::new(), None, 0, opts.threads.max(1))?
            }
            other => other?,
        },
    };
    stats.fragment_splits = ctx.splits.load(std::sync::atomic::Ordering::Relaxed);
    stats.max_depth = ctx.max_depth.load(std::sync::atomic::Ordering::Relaxed);
    stats.kd_splits = ctx.kd_splits.load(std::sync::atomic::Ordering::Relaxed);
    stats.unclassified_leaves = ctx.unclassified.load(std::sync::atomic::Ordering::Relaxed);
    let surfaces = geo.surfaces.clone();
    let mut b = Built { planes: geo.planes, surfaces: geo.surfaces, edges: geo.edges, verts: geo.verts, ..Default::default() };
    {
        let mut f = Flat { b: &mut b, surfaces };
        let root = flatten(&mut f, tree);
        debug_assert_eq!(root, 0, "a non-empty fragment set always roots at node 0");
    }
    b.stats = stats;
    b.stats.nodes = b.nodes.len();
    b.stats.leaves = b.leaves.len();
    b.stats.refs = b.refs.len();
    b.stats.bsp2d_nodes = b.bsp2d.len();
    b.stats.build_ms = t0.elapsed().as_millis();
    Ok(b)
}

// ================================ queries (reference) ==========================================

impl Built {
    /// Surface ring as the engine walks it (edge left/right/forward/reverse).
    pub fn polygon(&self, s: usize) -> Option<Vec<V3>> {
        let e0 = self.surfaces.get(s)?.first_edge as usize;
        let (mut e, mut out, mut n) = (e0, Vec::new(), 0);
        loop {
            let ed = self.edges.get(e)?;
            if ed.left == s as u32 {
                out.push(f64v(self.verts.get(ed.start as usize)?.pos));
                e = ed.forward as usize;
            } else if ed.right == s as u32 {
                out.push(f64v(self.verts.get(ed.end as usize)?.pos));
                e = ed.reverse as usize;
            } else {
                return None;
            }
            n += 1;
            if e == e0 || n > 4096 {
                break;
            }
        }
        (out.len() >= 3).then_some(out)
    }

    fn bsp2d_lookup(&self, mut c: i64, a: f64, b: f64) -> Option<usize> {
        for _ in 0..4096 {
            if c == -1 {
                return None;
            }
            if c <= -2 {
                return Some((-(c + 2)) as usize);
            }
            let n = self.bsp2d.get(c as usize)?;
            c = if n.a as f64 * a + n.b as f64 * b - n.d as f64 >= 0.0 { n.right } else { n.left };
        }
        None
    }

    /// First hit of the segment p0->p1 by the engine's algorithm (plane stack, bsp2d, polygon
    /// containment): `(t, surface)`.
    pub fn ray(&self, p0: V3, p1: V3) -> Option<(f64, usize)> {
        let d = sub(p1, p0);
        let mut best = (2.0f64, usize::MAX);
        let mut stack: Vec<(u32, bool)> = Vec::new();
        if !self.nodes.is_empty() {
            self.walk(0, 0.0, 1.0, p0, d, &mut stack, &mut best);
        }
        (best.1 != usize::MAX).then_some(best)
    }

    fn walk(&self, c: u32, a: f64, bt: f64, p0: V3, d: V3, st: &mut Vec<(u32, bool)>, best: &mut (f64, usize)) {
        if c == NONE {
            return;
        }
        if c & LEAF_BIT != 0 {
            self.leaf((c & !LEAF_BIT) as usize, p0, d, st, best);
            return;
        }
        let nd = self.nodes[c as usize];
        let pl = self.planes[nd.plane as usize];
        let n3 = [pl[0] as f64, pl[1] as f64, pl[2] as f64];
        let at = |t: f64| dot(n3, [p0[0] + d[0] * t, p0[1] + d[1] * t, p0[2] + d[2] * t]) - pl[3] as f64;
        let (da, db) = (at(a), at(bt));
        if da >= 0.0 && db >= 0.0 {
            self.walk(nd.front, a, bt, p0, d, st, best);
        } else if da < 0.0 && db < 0.0 {
            self.walk(nd.back, a, bt, p0, d, st, best);
        } else {
            let tm = a + (bt - a) * da / (da - db);
            st.push((nd.plane, dot(n3, d) > 0.0));
            let (near, far) = if da >= 0.0 { (nd.front, nd.back) } else { (nd.back, nd.front) };
            self.walk(near, a, tm, p0, d, st, best);
            st.pop();
            self.walk(far, tm, bt, p0, d, st, best);
        }
    }

    fn leaf(&self, li: usize, p0: V3, d: V3, st: &[(u32, bool)], best: &mut (f64, usize)) {
        let lf = self.leaves[li];
        for k in 0..lf.count.max(0) as usize {
            let r = self.refs[lf.first as usize + k];
            if !st.contains(&(r.plane, r.flip)) {
                continue;
            }
            let pl = self.planes[r.plane as usize];
            let n3 = [pl[0] as f64, pl[1] as f64, pl[2] as f64];
            let den = dot(n3, d);
            if den == 0.0 {
                continue;
            }
            let t = -(dot(n3, p0) - pl[3] as f64) / den;
            if !(0.0..=1.0).contains(&t) || t >= best.0 {
                continue;
            }
            let pt = [p0[0] + d[0] * t, p0[1] + d[1] * t, p0[2] + d[2] * t];
            let (ax, ia, ib) = project_axes([pl[0], pl[1], pl[2]], r.flip);
            let Some(s) = self.bsp2d_lookup(r.node, pt[ia], pt[ib]) else { continue };
            if self.contains(s, pt, ax) {
                *best = (t, s);
            }
        }
    }

    /// Point in the (convex) surface polygon, boundary inclusive (1e-7).
    fn contains(&self, s: usize, pt: V3, ax: usize) -> bool {
        let Some(poly) = self.polygon(s) else { return false };
        let (ia, ib) = [(1, 2), (2, 0), (0, 1)][ax];
        let m = poly.len();
        let area: f64 = (0..m).map(|i| poly[i][ia] * poly[(i + 1) % m][ib] - poly[(i + 1) % m][ia] * poly[i][ib]).sum();
        let sg = if area >= 0.0 { 1.0 } else { -1.0 };
        (0..m).all(|i| {
            let (p, q) = (poly[i], poly[(i + 1) % m]);
            let c = (q[ia] - p[ia]) * (pt[ib] - p[ib]) - (q[ib] - p[ib]) * (pt[ia] - p[ia]);
            let l = ((q[ia] - p[ia]).powi(2) + (q[ib] - p[ib]).powi(2)).sqrt().max(1e-12);
            sg * c / l >= -1e-7
        })
    }

    /// Is the point in solid space (reaches a `NONE` child)?
    pub fn point_solid(&self, p: V3) -> bool {
        let mut c = 0u32;
        loop {
            if c == NONE {
                return true;
            }
            if c & LEAF_BIT != 0 {
                return false;
            }
            let Some(nd) = self.nodes.get(c as usize) else { return false };
            let pl = self.planes[nd.plane as usize];
            let d = pl[0] as f64 * p[0] + pl[1] as f64 * p[1] + pl[2] as f64 * p[2] - pl[3] as f64;
            c = if d >= 0.0 { nd.front } else { nd.back };
        }
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in &self.verts {
            for k in 0..3 {
                mn[k] = mn[k].min(v.pos[k]);
                mx[k] = mx[k].max(v.pos[k]);
            }
        }
        (mn, mx)
    }
}

// ================================ serialisation ================================================

/// A collision-bsp resource as the cache stores it: the 108-byte struct (+ the 36-byte tail of
/// the three resource block headers) in `definition`, one payload offset per NON-EMPTY block in
/// `fixups`, and the arrays (each 16-byte aligned) in `payload`.
#[derive(Clone, Debug)]
pub struct Resource {
    pub large: bool,
    pub definition: Vec<u8>,
    pub fixups: Vec<u32>,
    pub payload: Vec<u8>,
}

pub const SMALL_LIMITS: [usize; 9] = [8_388_607, 0, 65_535, 8_388_607, 196_608, 32_767, 32_767, 65_535, 131_072];
// order: nodes, super nodes, planes, leaves, refs, bsp2d nodes, surfaces, edges, vertices

impl Built {
    /// True if every count fits the small format's limits (research note 05 s.2.3).
    pub fn fits_small(&self) -> bool {
        self.nodes.len() < 0x7F_FFFF
            && self.leaves.len() < 0x7F_FFFF
            && self.refs.len() <= 196_608
            && self.bsp2d.len() <= 32_767
            && self.surfaces.len() <= 32_767
            && self.edges.len() <= 65_535
            && self.verts.len() <= 131_072
            && self.planes.len() <= 32_767
    }

    pub fn serialize(&self, large: Option<bool>) -> Result<Resource, BuildError> {
        let large = large.unwrap_or(!self.fits_small());
        if !large && !self.fits_small() {
            return Err(BuildError::TooLarge(format!("{} surfaces / {} edges / {} vertices do not fit the small format", self.surfaces.len(), self.edges.len(), self.verts.len())));
        }
        let mut blocks: Vec<(usize, Vec<u8>)> = Vec::new(); // (count, bytes) in resource order
        // nodes
        let mut b = Vec::new();
        for n in &self.nodes {
            if large {
                b.extend((n.plane).to_le_bytes());
                b.extend(n.back.to_le_bytes());
                b.extend(n.front.to_le_bytes());
            } else {
                b.extend((n.plane as u16).to_le_bytes());
                for c in [n.back, n.front] {
                    let v: u32 = if c == NONE { 0xFF_FFFF } else if c & LEAF_BIT != 0 { 0x80_0000 | (c & !LEAF_BIT) } else { c };
                    b.extend(&v.to_le_bytes()[..3]);
                }
            }
        }
        blocks.push((self.nodes.len(), b));
        blocks.push((0, Vec::new())); // kd super nodes: none (the engine starts at node 0)
        let mut b = Vec::new();
        for p in &self.planes {
            for v in p {
                b.extend(v.to_le_bytes());
            }
        }
        blocks.push((self.planes.len(), b));
        let mut b = Vec::new();
        for l in &self.leaves {
            if large {
                b.extend((l.flags as u16).to_le_bytes());
            } else {
                b.extend([l.flags, 0]);
            }
            b.extend((l.count as i16).to_le_bytes());
            b.extend(l.first.to_le_bytes());
        }
        blocks.push((self.leaves.len(), b));
        let mut b = Vec::new();
        for r in &self.refs {
            let direct = r.node <= -2;
            if large {
                let pl = r.plane | if r.flip { 0x8000_0000 } else { 0 };
                let nd: u32 = if direct { 0x8000_0000 | (-(r.node + 2)) as u32 } else { r.node as u32 };
                b.extend(pl.to_le_bytes());
                b.extend(nd.to_le_bytes());
            } else {
                let pl = r.plane as u16 | if r.flip { 0x8000 } else { 0 };
                let nd: u16 = if direct { 0x8000 | (-(r.node + 2)) as u16 } else { r.node as u16 };
                b.extend(pl.to_le_bytes());
                b.extend(nd.to_le_bytes());
            }
        }
        blocks.push((self.refs.len(), b));
        let child2d = |c: i64| -> i64 {
            if c <= -2 {
                if large { 0x8000_0000i64 | (-(c + 2)) } else { 0x8000 | (-(c + 2)) }
            } else if c == -1 {
                -1
            } else {
                c
            }
        };
        let mut b = Vec::new();
        for n in &self.bsp2d {
            b.extend(n.a.to_le_bytes());
            b.extend(n.b.to_le_bytes());
            b.extend(n.d.to_le_bytes());
            if large {
                b.extend((child2d(n.left) as u32).to_le_bytes());
                b.extend((child2d(n.right) as u32).to_le_bytes());
            } else {
                b.extend((child2d(n.left) as u16).to_le_bytes());
                b.extend((child2d(n.right) as u16).to_le_bytes());
            }
        }
        blocks.push((self.bsp2d.len(), b));
        let mut b = Vec::new();
        for s in &self.surfaces {
            if large {
                b.extend(s.plane.to_le_bytes());
                b.extend(s.first_edge.to_le_bytes());
                b.extend(s.material.to_le_bytes());
                b.extend((-1i16).to_le_bytes());
                b.extend((-1i16).to_le_bytes());
                b.push(s.flags | if s.negated { flag::PLANE_NEGATED } else { 0 });
                b.push(0);
            } else {
                b.extend((s.plane as u16).to_le_bytes());
                b.extend((s.first_edge as u16).to_le_bytes());
                b.extend(s.material.to_le_bytes());
                b.extend((-1i16).to_le_bytes());
                b.extend((-1i16).to_le_bytes());
                b.push(s.flags | if s.negated { flag::PLANE_NEGATED } else { 0 });
                b.push(0);
            }
        }
        blocks.push((self.surfaces.len(), b));
        let mut b = Vec::new();
        for e in &self.edges {
            let none = |v: u32| if v == NONE { 0xFFFF_FFFFu32 } else { v };
            let vals = [e.start, e.end, e.forward, e.reverse, none(e.left), none(e.right)];
            for v in vals {
                if large {
                    b.extend(v.to_le_bytes());
                } else {
                    b.extend((v as u16).to_le_bytes());
                }
            }
        }
        blocks.push((self.edges.len(), b));
        let mut b = Vec::new();
        for v in &self.verts {
            for c in v.pos {
                b.extend(c.to_le_bytes());
            }
            if large {
                b.extend(v.first_edge.to_le_bytes());
                b.extend(v.sink.to_le_bytes());
            } else {
                b.extend((v.first_edge as u16).to_le_bytes());
                b.extend((v.sink as i16).to_le_bytes());
            }
        }
        blocks.push((self.verts.len(), b));
        // placeholder ids (pointer-slot ids; small vs large differ for the array blocks)
        const SMALL_IDS: [u32; 9] = [0xF09C_A552, 0xF09C_A548, 0xF09C_A566, 0xF09C_A570, 0xF09C_A590, 0xF09C_A5A4, 0xF09C_A5B8, 0xF09C_A5D8, 0xF09C_A5EC];
        const LARGE_IDS: [u32; 9] = [0xF09C_A55C, 0xF09C_A548, 0xF09C_A566, 0xF09C_A57A, 0xF09C_A59A, 0xF09C_A5AE, 0xF09C_A5C2, 0xF09C_A5E2, 0xF09C_A5F6];
        let ids = if large { LARGE_IDS } else { SMALL_IDS };
        let mut definition = Vec::with_capacity(108 + 36);
        let mut fixups = Vec::new();
        let mut payload = Vec::new();
        for (i, (count, bytes)) in blocks.iter().enumerate() {
            definition.extend((*count as u32).to_le_bytes());
            definition.extend(0u32.to_le_bytes());
            definition.extend(ids[i].to_le_bytes());
            if *count > 0 {
                while payload.len() % 16 != 0 {
                    payload.push(0);
                }
                fixups.push(payload.len() as u32);
                payload.extend(bytes);
            }
        }
        while payload.len() % 16 != 0 {
            payload.push(0);
        }
        definition.extend([0u8; 36]);
        Ok(Resource { large, definition, fixups, payload })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed axis-aligned box (12 triangles), normals pointing OUT unless `inward`.
    fn cuboid(lo: [f32; 3], hi: [f32; 3], inward: bool, base: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let v = vec![
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ];
        // outward-facing CCW quads
        let quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]];
        let mut t = Vec::new();
        for q in quads {
            let (a, b, c, d) = (q[0] + base, q[1] + base, q[2] + base, q[3] + base);
            if inward {
                t.push([a, c, b]);
                t.push([a, d, c]);
            } else {
                t.push([a, b, c]);
                t.push([a, c, d]);
            }
        }
        (v, t)
    }

    fn mesh_of(parts: &[(Vec<[f32; 3]>, Vec<[u32; 3]>)]) -> Mesh {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for (v, t) in parts {
            let off = verts.len() as u32;
            verts.extend(v.iter().copied());
            for tr in t {
                tris.push([tr[0] + off, tr[1] + off, tr[2] + off]);
            }
        }
        Mesh::from_triangles(verts, &tris, &[], &[])
    }

    #[test]
    fn a_single_room_is_one_empty_leaf_and_solid_outside() {
        let (v, t) = cuboid([0.0; 3], [10.0, 8.0, 6.0], true, 0);
        let b = build(&mesh_of(&[(v, t)]), &Options::default()).unwrap();
        assert!(!b.point_solid([5.0, 4.0, 3.0]), "room interior must be empty");
        assert!(b.point_solid([-1.0, 4.0, 3.0]) && b.point_solid([5.0, 4.0, 7.0]), "outside is solid");
        // ray from inside to outside hits the wall at x = 10 at t = 0.5
        let h = b.ray([5.0, 4.0, 3.0], [15.0, 4.0, 3.0]).expect("hit");
        assert!((h.0 - 0.5).abs() < 1e-9, "t={}", h.0);
        // from outside to inside: no hit (solid behind the faces, single sided)
        assert!(b.ray([15.0, 4.0, 3.0], [5.0, 4.0, 3.0]).is_none());
    }

    #[test]
    fn an_outward_box_is_solid_inside_and_hit_from_outside() {
        let (v, t) = cuboid([0.0; 3], [10.0, 8.0, 6.0], false, 0);
        let b = build(&mesh_of(&[(v, t)]), &Options::default()).unwrap();
        assert!(b.point_solid([5.0, 4.0, 3.0]));
        assert!(!b.point_solid([-1.0, 4.0, 3.0]));
        let h = b.ray([-5.0, 4.0, 3.0], [5.0, 4.0, 3.0]).expect("hit");
        assert!((h.0 - 0.5).abs() < 1e-9);
    }

    #[test]
    fn open_mesh_is_a_structured_error() {
        let v = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let e = build(&Mesh::from_triangles(v, &[[0, 1, 2]], &[], &[]), &Options::default()).unwrap_err();
        assert!(matches!(e, BuildError::OpenEdges { count: 3, .. }), "{e}");
        let ok = build(&Mesh::from_triangles(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[[0, 1, 2]], &[], &[]), &Options { allow_open_edges: true, ..Default::default() });
        assert!(ok.is_ok());
    }

    #[test]
    fn flipped_winding_is_detected() {
        let (v, mut t) = cuboid([0.0; 3], [1.0; 3], true, 0);
        t[3].swap(1, 2);
        let e = build(&Mesh::from_triangles(v, &t, &[], &[]), &Options::default()).unwrap_err();
        assert!(matches!(e, BuildError::InconsistentWinding { .. } | BuildError::NonManifold { .. } | BuildError::OpenEdges { .. }), "{e}");
    }

    /// Two rooms joined by nothing plus pillars: random rays agree with brute force over the
    /// source triangles, with a liveness floor on hits.
    #[test]
    fn rays_agree_with_brute_force_on_a_cluttered_room() {
        let mut parts = vec![cuboid([0.0, 0.0, 0.0], [40.0, 40.0, 12.0], true, 0)];
        // pillars (outward boxes) inside the room
        for (i, (x, y)) in [(8.0f32, 8.0f32), (20.0, 12.0), (30.0, 30.0), (12.0, 28.0), (25.0, 22.0)].iter().enumerate() {
            parts.push(cuboid([*x, *y, 0.0], [*x + 3.0 + i as f32, *y + 2.0, 9.0 - i as f32], false, 0));
        }
        // a slanted box
        let (mut v, t) = cuboid([30.0, 5.0, 0.0], [36.0, 11.0, 4.0], false, 0);
        for p in &mut v {
            p[0] += p[2] * 0.4;
        }
        parts.push((v, t));
        let mesh = mesh_of(&parts);
        let tri_list: Vec<[V3; 3]> = {
            let mut verts = Vec::new();
            let mut out = Vec::new();
            for (v, t) in &parts {
                let off = verts.len();
                verts.extend(v.iter().copied());
                for tr in t {
                    out.push([f64v(verts[tr[0] as usize + off]), f64v(verts[tr[1] as usize + off]), f64v(verts[tr[2] as usize + off])]);
                }
            }
            out
        };
        for merge in [false, true] {
            let b = build(&mesh, &Options { merge_coplanar: merge, ..Default::default() }).unwrap();
            let mut s = 0x1234_5678u64;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64
            };
            let (mut hits, mut bad) = (0, 0);
            for _ in 0..20000 {
                let p0 = [rnd() * 40.0, rnd() * 40.0, rnd() * 12.0];
                let p1 = [rnd() * 40.0, rnd() * 40.0, rnd() * 12.0];
                let d = sub(p1, p0);
                let mut brute = f64::MAX;
                for t in &tri_list {
                    if let Some(x) = seg_tri(p0, d, t) {
                        brute = brute.min(x);
                    }
                }
                match (b.ray(p0, p1), brute < f64::MAX) {
                    (Some((t, _)), true) => {
                        hits += 1;
                        if (t - brute).abs() > 1e-6 {
                            bad += 1
                        }
                    }
                    (None, false) => {}
                    _ => bad += 1,
                }
            }
            assert!(hits > 3000, "liveness {hits}");
            assert_eq!(bad, 0, "merge={merge}: {bad} of 20000 disagree");
        }
    }

    fn seg_tri(p0: V3, d: V3, t: &[V3; 3]) -> Option<f64> {
        let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
        if dot(cross(e1, e2), d) >= 0.0 {
            return None;
        }
        let h = cross(d, e2);
        let a = dot(e1, h);
        if a.abs() < 1e-12 {
            return None;
        }
        let f = 1.0 / a;
        let s = sub(p0, t[0]);
        let u = f * dot(s, h);
        if !(-1e-9..=1.0 + 1e-9).contains(&u) {
            return None;
        }
        let q = cross(s, e1);
        let v = f * dot(d, q);
        if v < -1e-9 || u + v > 1.0 + 1e-9 {
            return None;
        }
        let tt = f * dot(e2, q);
        (0.0..=1.0).contains(&tt).then_some(tt)
    }

    #[test]
    fn serialisation_has_the_resource_layout() {
        let (v, t) = cuboid([0.0; 3], [10.0, 8.0, 6.0], true, 0);
        let b = build(&mesh_of(&[(v, t)]), &Options::default()).unwrap();
        for large in [false, true] {
            let r = b.serialize(Some(large)).unwrap();
            assert_eq!(r.definition.len(), 144);
            let nz = (0..9).filter(|&i| u32::from_le_bytes(r.definition[12 * i..12 * i + 4].try_into().unwrap()) > 0).count();
            assert_eq!(nz, r.fixups.len(), "one fixup per non-empty block");
            assert!(r.fixups.iter().all(|f| f % 16 == 0));
            assert_eq!(r.payload.len() % 16, 0);
        }
    }

    /// Closed terrain slab: heightfield top (2 triangles per cell) + flat bottom + 4 walls, normals
    /// pointing OUT of the solid. `n` x `n` cells.
    pub fn terrain_slab(n: usize, seed: u64) -> Mesh {
        let mut s = seed | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32
        };
        let h = |x: usize, y: usize| -> f32 {
            let (fx, fy) = (x as f32 * 0.07, y as f32 * 0.05);
            6.0 * (fx.sin() + fy.cos() + (fx * 0.5 + fy * 0.9).sin()) + 20.0
        };
        let mut verts = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let vi = |x: usize, y: usize| (y * (n + 1) + x) as u32;
        for y in 0..=n {
            for x in 0..=n {
                verts.push([x as f32 * 2.0, y as f32 * 2.0, h(x, y) + rnd() * 0.05]);
            }
        }
        for y in 0..n {
            for x in 0..n {
                let (a, b, c, d) = (vi(x, y), vi(x + 1, y), vi(x + 1, y + 1), vi(x, y + 1));
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        // bottom at z = 0 (outward = down) and walls from the heightfield border down to it
        let base = verts.len() as u32;
        for y in 0..=n {
            for x in 0..=n {
                verts.push([x as f32 * 2.0, y as f32 * 2.0, 0.0]);
            }
        }
        let bi = |x: usize, y: usize| base + (y * (n + 1) + x) as u32;
        for y in 0..n {
            for x in 0..n {
                // one big bottom would be a single polygon; keep it as cells so the soup is uniform
                tris.push([bi(x, y), bi(x, y + 1), bi(x + 1, y + 1)]);
                tris.push([bi(x, y), bi(x + 1, y + 1), bi(x + 1, y)]);
            }
        }
        for x in 0..n {
            tris.push([vi(x, 0), bi(x, 0), bi(x + 1, 0)]);
            tris.push([vi(x, 0), bi(x + 1, 0), vi(x + 1, 0)]);
            tris.push([vi(x + 1, n), bi(x + 1, n), bi(x, n)]);
            tris.push([vi(x + 1, n), bi(x, n), vi(x, n)]);
        }
        for y in 0..n {
            tris.push([vi(0, y + 1), bi(0, y + 1), bi(0, y)]);
            tris.push([vi(0, y + 1), bi(0, y), vi(0, y)]);
            tris.push([vi(n, y), bi(n, y), bi(n, y + 1)]);
            tris.push([vi(n, y), bi(n, y + 1), vi(n, y + 1)]);
        }
        Mesh::from_triangles(verts, &tris, &[], &[])
    }

    #[test]
    fn terrain_slab_is_solid_below_and_hit_from_above() {
        let m = terrain_slab(24, 3);
        let b = build(&m, &Options { merge_coplanar: true, ..Default::default() }).unwrap();
        assert!(b.point_solid([20.0, 20.0, 5.0]));
        assert!(!b.point_solid([20.0, 20.0, 60.0]));
        let h = b.ray([20.0, 20.0, 60.0], [20.0, 20.0, -5.0]).expect("hit the terrain from above");
        assert!(h.0 > 0.3 && h.0 < 0.95, "t={}", h.0);
    }

    /// The kd + nearest-surface-point classification path (terrain-like soups) against brute force:
    /// rays vs triangles, and point classes vs a ray cast in a DIFFERENT direction (+x).
    #[test]
    fn kd_path_agrees_with_brute_force_on_terrain() {
        let mesh = terrain_slab(40, 5);
        let tris: Vec<[V3; 3]> = mesh.polys.iter().map(|p| [f64v(mesh.verts[p.ring[0] as usize]), f64v(mesh.verts[p.ring[1] as usize]), f64v(mesh.verts[p.ring[2] as usize])]).collect();
        let b = build(&mesh, &Options { kd: KdMode::Always, threads: 4, ..Default::default() }).unwrap();
        assert!(b.stats.kd_splits > 50, "kd liveness {}", b.stats.kd_splits);
        assert_eq!(b.stats.unclassified_leaves, 0);
        let mut s = 0xABCDu64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut hits, mut bad) = (0, 0);
        for _ in 0..20000 {
            let p0 = [rnd() * 80.0, rnd() * 80.0, rnd() * 50.0];
            let p1 = [rnd() * 80.0, rnd() * 80.0, rnd() * 50.0];
            let d = sub(p1, p0);
            let brute = tris.iter().filter_map(|t| seg_tri(p0, d, t)).fold(f64::MAX, f64::min);
            match (b.ray(p0, p1), brute < f64::MAX) {
                (Some((t, _)), true) => {
                    hits += 1;
                    bad += ((t - brute).abs() > 1e-5) as usize
                }
                (None, false) => {}
                _ => bad += 1,
            }
        }
        assert!(hits > 4000, "liveness {hits}");
        assert!(bad <= 4, "{bad} of 20000 rays disagree");
        let (mut solid, mut pbad) = (0, 0);
        for _ in 0..20000 {
            let p = [rnd() * 80.0 + 0.013, rnd() * 80.0 + 0.007, rnd() * 50.0 + 0.011];
            // truth: first surface along +x; facing the point (front) <=> empty; none <=> outside the slab = empty (outward normals)
            let far = [p[0] + 400.0, p[1], p[2]];
            let d = sub(far, p);
            let mut best = (f64::MAX, true);
            for t in &tris {
                // front-facing hit
                if let Some(x) = seg_tri(p, d, t) {
                    if x < best.0 {
                        best = (x, true)
                    }
                } else {
                    // back-facing: flip the triangle to reuse the front-only routine
                    let r = [t[0], t[2], t[1]];
                    if let Some(x) = seg_tri(p, d, &r) {
                        if x < best.0 {
                            best = (x, false)
                        }
                    }
                }
            }
            let truth_solid = best.0 < f64::MAX && !best.1;
            solid += truth_solid as usize;
            pbad += (b.point_solid(p) != truth_solid) as usize;
        }
        assert!(solid > 3000 && solid < 17000, "point liveness {solid}");
        assert!(pbad <= 10, "{pbad} of 20000 points misclassified");
    }

    /// Scattered closed boxes (outward normals) under forced kd splitting: wide free space between the
    /// boxes. Truth for points: a vertical brute-force ray cast.
    #[test]
    fn kd_path_classifies_a_box_field() {
        let mut parts = Vec::new();
        let mut s = 77u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32
        };
        // one slightly sheared box per 20 x 20 x 15 grid cell: closed solids that never overlap
        for ix in 0..5 {
            for iy in 0..5 {
                for iz in 0..3 {
                    let lo = [ix as f32 * 20.0 + rnd() * 6.0, iy as f32 * 20.0 + rnd() * 6.0, iz as f32 * 15.0 + rnd() * 3.0];
                    let (mut v, t) = cuboid(lo, [lo[0] + 3.0 + rnd() * 6.0, lo[1] + 3.0 + rnd() * 6.0, lo[2] + 3.0 + rnd() * 6.0], false, 0);
                    for p in &mut v {
                        p[0] += (p[2] - lo[2]) * 0.1;
                        p[1] += (p[0] - lo[0]) * 0.05;
                    }
                    parts.push((v, t));
                }
            }
        }
        let mesh = mesh_of(&parts);
        let tris: Vec<[V3; 3]> = mesh.polys.iter().map(|p| [f64v(mesh.verts[p.ring[0] as usize]), f64v(mesh.verts[p.ring[1] as usize]), f64v(mesh.verts[p.ring[2] as usize])]).collect();
        let b0 = build(&mesh, &Options { kd: KdMode::Never, ..Default::default() }).unwrap();
        let b = build(&mesh, &Options { kd: KdMode::Always, ..Default::default() }).unwrap();
        assert!(b.stats.kd_splits > 5, "kd liveness {}", b.stats.kd_splits);
        assert_eq!(b.stats.unclassified_leaves, 0);
        let mut s2 = 99u64;
        let mut rnd2 = move || {
            s2 ^= s2 << 13;
            s2 ^= s2 >> 7;
            s2 ^= s2 << 17;
            (s2 >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut solid, mut bad, mut bad0) = (0, 0, 0);
        for _ in 0..20000 {
            let p = [rnd2() * 100.0 + 0.01, rnd2() * 100.0 + 0.02, rnd2() * 50.0 + 0.03];
            let d = [0.0, 0.0, 300.0];
            let mut best = (f64::MAX, true);
            for t in &tris {
                if let Some(x) = seg_tri(p, d, t) {
                    if x < best.0 {
                        best = (x, true)
                    }
                } else if let Some(x) = seg_tri(p, d, &[t[0], t[2], t[1]]) {
                    if x < best.0 {
                        best = (x, false)
                    }
                }
            }
            let truth_solid = best.0 < f64::MAX && !best.1;
            solid += truth_solid as usize;
            bad += (b.point_solid(p) != truth_solid) as usize;
            bad0 += (b0.point_solid(p) != truth_solid) as usize;
        }
        println!("surface-only vs truth: {bad0} bad; kd vs truth: {bad} bad");
        assert!(solid > 50, "solid liveness {solid}");
        assert!(bad <= 8 && bad0 <= 8, "{bad} (kd) / {bad0} (surface-only) of 20000 points misclassified");
    }

    /// Build-time scaling (printed): `cargo test --profile quick -p hms-collision build_scaling -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing"]
    fn build_scaling() {
        for (n, threads) in [(50usize, 1usize), (100, 1), (100, 8), (200, 1), (200, 8), (400, 8), (700, 8)] {
            let m = terrain_slab(n, 9);
            let tris = m.polys.len();
            let t0 = std::time::Instant::now();
            let b = build(&m, &Options { threads, merge_coplanar: false, ..Default::default() }).unwrap();
            let ms = t0.elapsed().as_millis();
            let r = b.serialize(None).unwrap();
            println!("{tris:8} triangles, {threads} threads: {ms:6} ms ({:.1} s per million) nodes {} leaves {} depth {} splits {} payload {} B", ms as f64 / 1000.0 / (tris as f64 / 1e6), b.stats.nodes, b.stats.leaves, b.stats.max_depth, b.stats.fragment_splits, r.payload.len());
        }
    }
}
