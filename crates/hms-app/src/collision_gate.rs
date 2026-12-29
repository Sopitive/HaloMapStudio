//! #coll  P3 collision: the query-oracle gates and the headless `--coll` verbs.
//!
//! The encoder lives in the `hms-collision` crate (std only). This module is the consumer side:
//! it takes STOCK structure collision out of a Reach cache with [`crate::collision_bsp`], rebuilds
//! it from its own triangles with `hms_collision::bsp`, and compares engine-faithful queries
//! (ray, point) between stock and rebuilt; it runs the stock MOPP and the encoded MOPP through
//! the ported runtime VMs (AABB, sphere) against exact triangle truth.
//!
//! Evidence labels live in `research/new-maps/13-collision-mopp-encoder.md`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use glam::Vec3;
use hms_collision::{bsp, mopp};
use hms_native::{CacheHandle, NativeDll};
use serde_json::{json, Value};

use crate::collision_bsp::{triangulate, CollisionBsp};

pub const USAGE: &str = "\
hms-app --coll <verb> ...   (headless; library-first; new output paths only; add --json for machine output)
  verify <map> [--bsp N] [--queries N] [--no-mopp] [--threads N] [--merge]
        Rebuild the STOCK structure collision of <map> (stem or .map path) from its own triangles and
        compare ray + point queries (and the MOPP VMs) against the stock BSP. Exit 0 = agrees.
  build <mesh.obj> --out <new-dir> [--large] [--merge] [--threads N] [--weld TOL]
        Triangle mesh (Wavefront .obj, counter-clockwise from the colliding side) -> collision-bsp
        resource (definition.bin, fixups.bin, payload.bin) + MOPP (mopp.bin, mopp.json) + report.json.
  query <mesh.obj> --ray x0 y0 z0 x1 y1 z1 | --point x y z
        Build in memory and answer one engine-style query.
  mopp-stock <map> [--bsp N] [--queries N]
        Walk + query-check the stock environment MOPP of one BSP.
";

// ------------------------------------------------------------------------------------------------
// map access
// ------------------------------------------------------------------------------------------------

static NATIVE: OnceLock<Option<Arc<NativeDll>>> = OnceLock::new();
static CACHES: Mutex<Option<HashMap<String, CacheHandle>>> = Mutex::new(None);
static PATHS: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

fn native() -> Result<Arc<NativeDll>, String> {
    NATIVE
        .get_or_init(|| {
            let mut roots: Vec<std::path::PathBuf> = Vec::new();
            if let Ok(exe) = std::env::current_exe() {
                let mut d = exe.parent().map(|p| p.to_path_buf());
                for _ in 0..3 {
                    if let Some(p) = &d {
                        roots.push(p.clone());
                        d = p.parent().map(|q| q.to_path_buf());
                    }
                }
            }
            roots.push("target/release".into());
            roots.push("../../target/release".into());
            let dll = roots.iter().map(|r| r.join(crate::PAYLOAD_DLL)).find(|p| p.is_file())?;
            NativeDll::load(&dll).ok().map(Arc::new)
        })
        .clone()
        .ok_or_else(|| format!("{} not found next to the executable or under target/release", crate::PAYLOAD_DLL))
}

/// Open a Reach cache by stem (`forge_halo`) or by path. Handles are cached per process.
pub fn open_map(stem_or_path: &str) -> Result<(Arc<NativeDll>, CacheHandle), String> {
    let n = native()?;
    let path = if std::path::Path::new(stem_or_path).is_file() {
        std::path::PathBuf::from(stem_or_path)
    } else {
        let cands = crate::mapcat::enumerate();
        cands
            .iter()
            .find(|c| c.game == crate::mapcat::Game::Reach && c.path.file_stem().map_or(false, |s| s.to_string_lossy().eq_ignore_ascii_case(stem_or_path)))
            .map(|c| c.path.clone())
            .ok_or_else(|| format!("no Reach map '{stem_or_path}' among {} detected maps (pass a .map path)", cands.len()))?
    };
    let key = path.to_string_lossy().to_string();
    let mut g = CACHES.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(&c) = m.get(&key) {
        return Ok((n, c));
    }
    if let Some(dir) = path.parent() {
        n.set_shared_cache_dirs(&[dir.to_path_buf()]);
    }
    let c = n.open_cache(&key).map_err(|e| format!("open_cache({key}): {e:#}"))?;
    PATHS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(c.0, key.clone());
    m.insert(key, c);
    Ok((n, c))
}

/// The environment MOPP of an sbsp (`structure_physics.mopp_code`, sbsp+0x40C) and the physics bounds.
pub struct StockMopp {
    pub mopp: mopp::Mopp,
    pub bounds: ([f32; 3], [f32; 3]),
    pub build_type: u8,
    pub refcount: u16,
}

/// `tag_ptr_bytes` is linear only for the first MiB of a block; beyond that locate the first bytes in
/// the (memory-mapped, read-only) map file and take the rest from there.
fn read_big(n: &NativeDll, c: CacheHandle, ptr: u32, len: u32) -> Option<Vec<u8>> {
    if let Some(v) = n.tag_ptr_bytes(c, ptr, len) {
        return Some(v);
    }
    let path = PATHS.lock().ok()?.as_ref()?.get(&c.0)?.clone();
    let head = n.tag_ptr_bytes(c, ptr, 4096.min(len))?;
    let f = std::fs::File::open(&path).ok()?;
    let mm = unsafe { memmap2::Mmap::map(&f).ok()? };
    let find = |from: usize| mm[from..].windows(head.len()).position(|w| w == &head[..]).map(|i| i + from);
    let i = find(0)?;
    if find(i + 1).is_some() {
        return None; // ambiguous head
    }
    mm.get(i..i + len as usize).map(|s| s.to_vec())
}

pub fn stock_mopp(n: &NativeDll, c: CacheHandle, sbsp: u32) -> Option<StockMopp> {
    let m = n.tag_meta(c, sbsp, 0x40C, 64)?;
    let f = |o: usize| f32::from_le_bytes(m[o..o + 4].try_into().unwrap());
    let (cnt, ptr) = (u32::from_le_bytes(m[0..4].try_into().unwrap()), u32::from_le_bytes(m[4..8].try_into().unwrap()));
    if cnt == 0 {
        return None;
    }
    let d = n.tag_ptr_bytes(c, ptr, 96)?;
    let df = |o: usize| f32::from_le_bytes(d[o..o + 4].try_into().unwrap());
    let (sz, p) = (u32::from_le_bytes(d[0x50..0x54].try_into().unwrap()), u32::from_le_bytes(d[0x54..0x58].try_into().unwrap()));
    let code = read_big(n, c, p, sz)?;
    Some(StockMopp {
        mopp: mopp::Mopp { info: mopp::Info { offset: [df(0x20), df(0x24), df(0x28)], scale: df(0x2C) }, code },
        bounds: ([f(0x10), f(0x14), f(0x18)], [f(0x1C), f(0x20), f(0x24)]),
        build_type: d[0x40],
        refcount: u16::from_le_bytes(d[0x0A..0x0C].try_into().unwrap()),
    })
}

/// Definition + payload bytes of the stock collision resource of an sbsp (includes the instance
/// definitions that share the resource, so it overstates the main BSP slightly).
pub fn stock_resource_bytes(n: &NativeDll, c: CacheHandle, sbsp: u32) -> usize {
    let Some(id) = n.tag_meta(c, sbsp, crate::collision_bsp::SBSP_RESOURCE_ID, 4) else { return 0 };
    n.read_resource(c, u32::from_le_bytes(id[..4].try_into().unwrap()) as i32).map_or(0, |(d, _, p)| d.len() + p.len())
}

/// The scenario's trigger-volume MOPP (`scnr+0x4E0`: `{u32 checksum, block mopp_code}`) and the
/// checksum recomputed from the trigger volumes (`scnr+0x280`, 0x7C-byte elements).
pub struct TrigInfo {
    pub stored_checksum: u32,
    pub computed_checksum: u32,
    pub volumes: usize,
    pub mopp: Option<mopp::Mopp>,
}

pub fn stock_trigger_info(n: &NativeDll, c: CacheHandle, scnr: u32) -> Option<TrigInfo> {
    let rd = |o: u32, l: u32| n.tag_meta(c, scnr, o, l);
    let u = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let vb = rd(0x280, 12)?;
    let (vcnt, vptr) = (u(&vb, 0) as usize, u(&vb, 4));
    let mut owned: Vec<(String, Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
    if vcnt > 0 {
        let all = n.tag_ptr_bytes(c, vptr, (vcnt * 0x7C) as u32)?;
        for i in 0..vcnt {
            let e = all[i * 0x7C..(i + 1) * 0x7C].to_vec();
            let name = n.string_id(c, u(&e, 0)).unwrap_or_default();
            let sub = |off: usize, sz: usize| -> Vec<u8> {
                let (k, p) = (u(&e, off) as usize, u(&e, off + 4));
                if k == 0 { Vec::new() } else { n.tag_ptr_bytes(c, p, (k * sz) as u32).unwrap_or_default() }
            };
            let (s14, s70) = (sub(0x44, 0x14), sub(0x50, 0x70));
            owned.push((name, e, s14, s70));
        }
    }
    let vols: Vec<hms_collision::physics::TrigVolume> = owned.iter().map(|(nm, e, a, b)| hms_collision::physics::TrigVolume { name: nm, elem: e, sub14: a, sub70: b }).collect();
    let computed = hms_collision::physics::trigger_volume_checksum(&vols);
    let mb = rd(0x4E0, 12)?;
    if u(&mb, 0) == 0 {
        return Some(TrigInfo { stored_checksum: 0, computed_checksum: computed, volumes: vcnt, mopp: None });
    }
    let el = n.tag_ptr_bytes(c, u(&mb, 4), 16)?;
    let (cnt, cptr) = (u(&el, 4), u(&el, 8));
    let mut m = None;
    if cnt > 0 {
        let d = n.tag_ptr_bytes(c, cptr, 96)?;
        let df = |o: usize| f32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        let (sz, p) = (u(&d, 0x50), u(&d, 0x54));
        m = Some(mopp::Mopp { info: mopp::Info { offset: [df(0x20), df(0x24), df(0x28)], scale: df(0x2C) }, code: n.tag_ptr_bytes(c, p, sz)? });
    }
    Some(TrigInfo { stored_checksum: u(&el, 0), computed_checksum: computed, volumes: vcnt, mopp: m })
}

// ------------------------------------------------------------------------------------------------
// stock BSP -> mesh
// ------------------------------------------------------------------------------------------------

fn is_convex(poly: &[Vec3]) -> bool {
    let n = poly.len();
    if n == 3 {
        return true;
    }
    let mut nrm = Vec3::ZERO;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        nrm += Vec3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
    }
    if nrm.length_squared() < 1e-18 {
        return false;
    }
    (0..n).all(|i| (poly[(i + 1) % n] - poly[i]).cross(poly[(i + 2) % n] - poly[(i + 1) % n]).dot(nrm) >= -1e-9 * nrm.length())
}

/// Stock surfaces -> `Mesh` (convex rings kept whole, concave ones ear-clipped), with the stock
/// material index and flags carried. Returns the mesh and the stock surface of every polygon.
pub fn stock_mesh(b: &CollisionBsp) -> (bsp::Mesh, Vec<u32>) {
    let mut mesh = bsp::Mesh::default();
    let mut src = Vec::new();
    // surfaces no leaf can reach cannot be returned by a stock query (the Tool leaves some out of the
    // BSP: m10_020 has 310 of 5 100); they are not part of what the oracle compares
    let referenced = b.referenced_surfaces();
    for s in 0..b.surface_count() {
        if !referenced[s] {
            continue;
        }
        let Some(poly) = b.polygon(s) else { continue };
        let st = b.surfaces()[s];
        let rings: Vec<Vec<Vec3>> = if is_convex(&poly) { vec![poly] } else { triangulate(&poly).into_iter().map(|t| t.to_vec()).collect() };
        for r in rings {
            let base = mesh.verts.len() as u32;
            mesh.verts.extend(r.iter().map(|v| [v.x, v.y, v.z]));
            mesh.polys.push(bsp::InPoly { ring: (0..r.len() as u32).map(|i| base + i).collect(), material: st.material, flags: st.flags });
            src.push(s as u32);
        }
    }
    (mesh, src)
}

// ------------------------------------------------------------------------------------------------
// random queries
// ------------------------------------------------------------------------------------------------

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / 16_777_216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    pub fn pick(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

type Tri = [Vec3; 3];

fn bounds_of(tris: &[Tri]) -> (Vec3, Vec3) {
    let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for t in tris {
        for v in t {
            mn = mn.min(*v);
            mx = mx.max(*v);
        }
    }
    (mn, mx)
}

/// Three kinds of segment: short ones from random points, ones AIMED through a random surface from
/// 0.5..8 wu away (so every piece is hit), and long ones across the bounds.
pub fn gen_segments(tris: &[Tri], n: usize, seed: u64) -> Vec<(Vec3, Vec3)> {
    let (mn, mx) = bounds_of(tris);
    let mut r = Rng(seed | 1);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let rp = |r: &mut Rng| Vec3::new(r.range(mn.x, mx.x), r.range(mn.y, mx.y), r.range(mn.z, mx.z));
        let dir = |r: &mut Rng| Vec3::new(r.f() - 0.5, r.f() - 0.5, r.f() - 0.5).normalize_or_zero();
        match i % 3 {
            0 => {
                let p0 = rp(&mut r);
                out.push((p0, p0 + dir(&mut r) * r.range(2.0, 60.0)));
            }
            1 => {
                let t = &tris[r.pick(tris.len())];
                let (a, b) = (r.f(), r.f());
                let (a, b) = if a + b > 1.0 { (1.0 - a, 1.0 - b) } else { (a, b) };
                let c = t[0] + (t[1] - t[0]) * a + (t[2] - t[0]) * b;
                let off = dir(&mut r) * r.range(0.5, 8.0);
                out.push((c + off, c - off * r.range(0.3, 1.5)));
            }
            _ => out.push((rp(&mut r), rp(&mut r))),
        }
    }
    out
}

fn seg_tri(p0: Vec3, d: Vec3, t: &Tri, two_sided: bool) -> Option<f32> {
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    let nrm = e1.cross(e2);
    if !two_sided && nrm.dot(d) >= 0.0 {
        return None;
    }
    let h = d.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = p0 - t[0];
    let u = f * s.dot(h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * d.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let tt = f * e2.dot(q);
    (0.0..=1.0).contains(&tt).then_some(tt)
}

struct Brute {
    tris: Vec<(Tri, bool, Vec3, Vec3)>, // tri, two_sided, aabb min, max
}
impl Brute {
    fn new(b: &CollisionBsp) -> Brute {
        let mut tris = Vec::new();
        let referenced = b.referenced_surfaces();
        for s in 0..b.surface_count() {
            let Some(poly) = b.polygon(s) else { continue };
            if !referenced[s] {
                continue; // no leaf reaches it: the stock BSP cannot return it
            }
            let two = b.surfaces()[s].flags & 1 != 0;
            for t in triangulate(&poly) {
                tris.push((t, two, t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2])));
            }
        }
        Brute { tris }
    }
    /// First hit and the hit's distance to the nearest triangle edge.
    fn first(&self, p0: Vec3, p1: Vec3) -> Option<(f32, f32, f32)> {
        let d = p1 - p0;
        let (smn, smx) = (p0.min(p1) - Vec3::splat(1e-3), p0.max(p1) + Vec3::splat(1e-3));
        let mut best: Option<(f32, usize)> = None;
        for (i, (t, two, mn, mx)) in self.tris.iter().enumerate() {
            if mx.cmplt(smn).any() || mn.cmpgt(smx).any() {
                continue;
            }
            if let Some(x) = seg_tri(p0, d, t, *two) {
                if best.map_or(true, |b| x < b.0) {
                    best = Some((x, i));
                }
            }
        }
        best.map(|(t, i)| {
            let pt = p0 + d * t;
            let tr = &self.tris[i].0;
            let ed = (0..3)
                .map(|k| {
                    let (a, b) = (tr[k], tr[(k + 1) % 3]);
                    let ab = b - a;
                    let u = ((pt - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
                    (pt - (a + ab * u)).length()
                })
                .fold(f32::MAX, f32::min);
            let nrm = (tr[1] - tr[0]).cross(tr[2] - tr[0]).normalize_or_zero();
            (t, ed, nrm.dot(d.normalize_or_zero()).abs())
        })
    }
}

// ------------------------------------------------------------------------------------------------
// BSP rebuild gate
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sabotage {
    None,
    /// move the most-referenced plane by 0.5 wu
    PerturbRootPlane,
    /// drop the five largest polygons before building (open edges allowed)
    DropSurface,
    /// swap back/front children of node 0
    SwapRootChildren,
    /// flip the `flip` bit of every reference on the most-referenced plane
    FlipLeafRefs,
}

#[derive(Default, Clone, Debug)]
pub struct PieceReport {
    pub label: String,
    pub stock_surfaces: usize,
    pub stock_large: bool,
    pub stock_bytes_est: usize,
    pub rebuilt_surfaces: usize,
    pub rebuilt_large: bool,
    pub rebuilt_bytes: usize,
    pub build_ms: u128,
    pub stats: String,
    pub queries: usize,
    pub stock_visits: u64,
    pub rebuilt_visits: u64,
    pub stock_hits: usize,
    pub rebuilt_hits: usize,
    pub both_hit: usize,
    pub t_mismatch: usize,
    pub stock_only: usize,
    pub rebuilt_only: usize,
    pub material_mismatch: usize,
    pub self_consistency_bad: usize,
    pub brute_checked: usize,
    pub brute_hits: usize,
    pub rebuilt_vs_brute_bad: usize,
    pub stock_vs_brute_bad: usize,
    /// disagreements between stock and rebuilt where brute force (the truth) sided with stock / rebuilt / neither
    pub dis_truth_stock: usize,
    pub dis_truth_rebuilt: usize,
    pub dis_truth_neither: usize,
    /// disagreements whose brute-force hit lies within 2e-3 wu of a triangle edge
    pub dis_edge: usize,
    /// ... whose brute-force hit is grazing (|cos| < 0.02)
    pub dis_grazing: usize,
    /// ... neither edge nor grazing (the number that must be driven to 0)
    pub dis_other: usize,
    pub points: usize,
    pub points_solid: usize,
    pub point_disagree: usize,
    pub point_disagree_self: usize,
    pub sample: Vec<String>,
}

impl PieceReport {
    pub fn disagreements(&self) -> usize {
        self.t_mismatch + self.stock_only + self.rebuilt_only
    }
    pub fn json(&self) -> Value {
        json!({
            "label": self.label, "stock": {"surfaces": self.stock_surfaces, "large": self.stock_large, "bytes_est": self.stock_bytes_est},
            "rebuilt": {"surfaces": self.rebuilt_surfaces, "large": self.rebuilt_large, "bytes": self.rebuilt_bytes, "build_ms": self.build_ms, "stats": self.stats},
            "queries": self.queries, "avg_nodes_visited": {"stock": self.stock_visits as f64 / self.queries.max(1) as f64, "rebuilt": self.rebuilt_visits as f64 / self.queries.max(1) as f64}, "stock_hits": self.stock_hits, "rebuilt_hits": self.rebuilt_hits, "both_hit": self.both_hit,
            "t_mismatch": self.t_mismatch, "stock_only": self.stock_only, "rebuilt_only": self.rebuilt_only, "material_mismatch": self.material_mismatch,
            "disagreements": self.disagreements(), "disagree_truth": {"stock": self.dis_truth_stock, "rebuilt": self.dis_truth_rebuilt, "neither": self.dis_truth_neither, "edge_within_2e-3": self.dis_edge, "grazing": self.dis_grazing, "other": self.dis_other},
            "self_consistency_bad": self.self_consistency_bad,
            "brute": {"checked": self.brute_checked, "hits": self.brute_hits, "rebuilt_bad": self.rebuilt_vs_brute_bad, "stock_bad": self.stock_vs_brute_bad},
            "points": {"checked": self.points, "solid": self.points_solid, "disagree_stock_vs_rebuilt": self.point_disagree, "disagree_inmem_vs_serialized": self.point_disagree_self},
            "sample": self.sample,
        })
    }
}

fn apply_sabotage(built: &mut bsp::Built, sab: Sabotage) {
    match sab {
        Sabotage::PerturbRootPlane => {
            // the plane most leaf references use (a big floor/wall), moved by half a world unit
            let mut cnt: HashMap<u32, usize> = HashMap::new();
            for r in &built.refs {
                *cnt.entry(r.plane).or_default() += 1;
            }
            let p = cnt.into_iter().max_by_key(|x| (x.1, x.0)).map(|x| x.0).unwrap_or(0) as usize;
            built.planes[p][3] += 0.5;
        }
        Sabotage::SwapRootChildren => {
            let n = &mut built.nodes[0];
            std::mem::swap(&mut n.back, &mut n.front);
        }
        Sabotage::FlipLeafRefs => {
            // flip the `flip` bit of every reference on the most-referenced plane
            let mut cnt: HashMap<u32, usize> = HashMap::new();
            for r in &built.refs {
                *cnt.entry(r.plane).or_default() += 1;
            }
            let p = cnt.into_iter().max_by_key(|x| (x.1, x.0)).map(|x| x.0).unwrap_or(0);
            for r in built.refs.iter_mut().filter(|r| r.plane == p) {
                r.flip = !r.flip;
            }
        }
        _ => {}
    }
}

/// Rebuild one stock collision BSP from its own triangles and compare queries.
pub fn verify_piece(stock: &CollisionBsp, label: &str, opts: &bsp::Options, nq: usize, brute_n: usize, sab: Sabotage, seed: u64) -> Result<PieceReport, String> {
    let opts = &bsp::Options { lenient_edges: true, allow_open_edges: true, ..opts.clone() };
    verify_piece_with(stock, stock_mesh(stock).0, label, opts, nq, brute_n, sab, seed)
}

/// Every polygon fanned into triangles: what a triangle-soup importer would hand the builder.
pub fn triangulate_mesh(m: &bsp::Mesh) -> bsp::Mesh {
    let mut out = bsp::Mesh { verts: m.verts.clone(), polys: Vec::new() };
    for p in &m.polys {
        for k in 1..p.ring.len() - 1 {
            out.polys.push(bsp::InPoly { ring: vec![p.ring[0], p.ring[k], p.ring[k + 1]], material: p.material, flags: p.flags });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn verify_piece_with(stock: &CollisionBsp, mut mesh: bsp::Mesh, label: &str, opts: &bsp::Options, nq: usize, brute_n: usize, sab: Sabotage, seed: u64) -> Result<PieceReport, String> {
    let mut opts = opts.clone();
    if sab == Sabotage::DropSurface {
        // remove the five polygons with the most area
        let area = |p: &bsp::InPoly| -> f32 {
            let pts: Vec<Vec3> = p.ring.iter().map(|&i| Vec3::from(mesh.verts[i as usize])).collect();
            (1..pts.len() - 1).map(|k| (pts[k] - pts[0]).cross(pts[k + 1] - pts[0]).length()).sum()
        };
        let mut order: Vec<usize> = (0..mesh.polys.len()).collect();
        order.sort_by(|&a, &b| area(&mesh.polys[b]).partial_cmp(&area(&mesh.polys[a])).unwrap());
        let mut drop: Vec<usize> = order.into_iter().take(5).collect();
        drop.sort_unstable_by(|a, b| b.cmp(a));
        for k in drop {
            mesh.polys.remove(k);
        }
        opts.allow_open_edges = true;
    }
    let mut built = bsp::build(&mesh, &opts).map_err(|e| format!("{label}: build failed: {e}"))?;
    apply_sabotage(&mut built, sab);
    let res = built.serialize(opts.large).map_err(|e| format!("{label}: serialise failed: {e}"))?;
    let reb = CollisionBsp::parse(&res.definition, &res.fixups, &res.payload).ok_or_else(|| format!("{label}: the stock reader cannot parse the serialised resource"))?;
    if reb.large != res.large {
        return Err(format!("{label}: reader detected {} format, serialised {}", if reb.large { "large" } else { "small" }, if res.large { "large" } else { "small" }));
    }
    let mut rep = PieceReport {
        label: label.to_string(),
        stock_surfaces: stock.surface_count(),
        stock_large: stock.large,
        rebuilt_surfaces: reb.surface_count(),
        rebuilt_large: res.large,
        rebuilt_bytes: res.payload.len() + res.definition.len(),
        build_ms: built.stats.build_ms,
        stats: format!("{:?}", built.stats),
        ..Default::default()
    };
    let tris: Vec<Tri> = stock.solid_triangles().into_iter().map(|(t, _)| t).collect();
    if tris.is_empty() {
        return Err(format!("{label}: stock BSP has no solid triangles"));
    }
    let brute = Brute::new(stock);
    let segs = gen_segments(&tris, nq, seed);
    rep.queries = segs.len();
    for (qi, &(p0, p1)) in segs.iter().enumerate() {
        let len = (p1 - p0).length().max(1e-6);
        let (s, sv) = stock.ray_counted(p0, p1);
        let (r, rv) = reb.ray_counted(p0, p1);
        rep.stock_visits += sv as u64;
        rep.rebuilt_visits += rv as u64;
        // the in-memory reference walker vs the serialised bytes read back by the stock reader
        if qi % 4 == 0 {
            let m = built.ray([p0.x as f64, p0.y as f64, p0.z as f64], [p1.x as f64, p1.y as f64, p1.z as f64]);
            let same = match (m, r) {
                (Some((t, _)), Some((t2, _))) => ((t as f32 - t2).abs() * len) < 5e-3,
                (None, None) => true,
                _ => false,
            };
            if !same && sab == Sabotage::None {
                rep.self_consistency_bad += 1;
            }
        }
        rep.stock_hits += s.is_some() as usize;
        rep.rebuilt_hits += r.is_some() as usize;
        let mut disagree = false;
        match (s, r) {
            (Some((ts, ss)), Some((tr, sr))) => {
                rep.both_hit += 1;
                if (ts - tr).abs() * len > 2e-3 {
                    rep.t_mismatch += 1;
                    disagree = true;
                } else if stock.surfaces()[ss].material != reb.surfaces()[sr].material {
                    rep.material_mismatch += 1;
                }
            }
            (Some(_), None) => {
                rep.stock_only += 1;
                disagree = true;
            }
            (None, Some(_)) => {
                rep.rebuilt_only += 1;
                disagree = true;
            }
            _ => {}
        }
        let bf = (qi < brute_n || disagree).then(|| brute.first(p0, p1));
        if let Some(bres) = bf {
            if qi < brute_n {
                rep.brute_checked += 1;
                rep.brute_hits += bres.is_some() as usize;
                let cmp = |x: Option<(f32, usize)>| match (x, bres) {
                    (Some((t, _)), Some((bt, _, _))) => (t - bt).abs() * len > 2e-3,
                    (None, None) => false,
                    _ => true,
                };
                rep.rebuilt_vs_brute_bad += cmp(r) as usize;
                rep.stock_vs_brute_bad += cmp(s) as usize;
            }
            if disagree {
                let close = |x: Option<(f32, usize)>| match (x, bres) {
                    (Some((t, _)), Some((bt, _, _))) => (t - bt).abs() * len <= 2e-3,
                    (None, None) => true,
                    _ => false,
                };
                match (close(s), close(r)) {
                    (true, false) => rep.dis_truth_stock += 1,
                    (false, true) => rep.dis_truth_rebuilt += 1,
                    _ => rep.dis_truth_neither += 1,
                }
                match bres {
                    Some((_, ed, _)) if ed <= 2e-3 => rep.dis_edge += 1,
                    Some((_, _, cs)) if cs < 0.02 => rep.dis_grazing += 1,
                    _ => rep.dis_other += 1,
                }
                if rep.sample.len() < 6 {
                    rep.sample.push(format!("{:?}->{:?} stock={:?} rebuilt={:?} brute={:?}", p0, p1, s, r, bres));
                }
            }
        }
    }
    // points
    let (mn, mx) = bounds_of(&tris);
    let mut rg = Rng(seed ^ 0x5151_5151);
    for i in 0..nq {
        let p = if i % 2 == 0 {
            Vec3::new(rg.range(mn.x, mx.x), rg.range(mn.y, mx.y), rg.range(mn.z, mx.z))
        } else {
            // near a surface (0..3 wu off a random triangle's centroid)
            let t = &tris[rg.pick(tris.len())];
            (t[0] + t[1] + t[2]) / 3.0 + Vec3::new(rg.f() - 0.5, rg.f() - 0.5, rg.f() - 0.5) * 6.0
        };
        let Some(sc) = stock.point_class(p) else { continue };
        let rc = reb.point_class(p);
        let mc = built.point_solid([p.x as f64, p.y as f64, p.z as f64]);
        rep.points += 1;
        rep.points_solid += sc as usize;
        if rc != Some(sc) {
            rep.point_disagree += 1;
        }
        if rc != Some(mc) && sab == Sabotage::None {
            rep.point_disagree_self += 1;
        }
    }
    Ok(rep)
}

// ------------------------------------------------------------------------------------------------
// MOPP gate
// ------------------------------------------------------------------------------------------------

#[derive(Default, Clone, Debug)]
pub struct MoppReport {
    pub label: String,
    pub surfaces: usize,
    pub stock_bytes: usize,
    pub stock_walk_covered: bool,
    pub stock_terminals: usize,
    pub stock_non_surface_keys: usize,
    pub enc_bytes: usize,
    pub enc_walk_covered: bool,
    pub enc_ms: u128,
    pub queries: usize,
    pub truth_pairs_aabb: usize,
    pub truth_pairs_sphere: usize,
    pub stock_missed_aabb: usize,
    pub stock_missed_sphere: usize,
    pub enc_missed_aabb: usize,
    pub enc_missed_sphere: usize,
    pub stock_extra: usize,
    pub enc_extra: usize,
    pub stock_steps_aabb: u64,
    pub enc_steps_aabb: u64,
    pub stock_steps_sphere: u64,
    pub enc_steps_sphere: u64,
    /// (name, bytes, avg steps aabb, extra keys, missed) for alternative encoder settings
    pub variants: Vec<(String, usize, f64, usize, usize)>,
}
impl MoppReport {
    pub fn json(&self) -> Value {
        let q = self.queries.max(1) as f64;
        json!({
            "label": self.label, "surfaces": self.surfaces, "queries": self.queries,
            "stock": {"bytes": self.stock_bytes, "walk_full_coverage": self.stock_walk_covered, "terminals": self.stock_terminals, "non_surface_keys": self.stock_non_surface_keys,
                      "missed_aabb": self.stock_missed_aabb, "missed_sphere": self.stock_missed_sphere, "extra_keys": self.stock_extra,
                      "avg_steps_aabb": self.stock_steps_aabb as f64 / q, "avg_steps_sphere": self.stock_steps_sphere as f64 / q},
            "encoded": {"bytes": self.enc_bytes, "walk_full_coverage": self.enc_walk_covered, "encode_ms": self.enc_ms,
                        "missed_aabb": self.enc_missed_aabb, "missed_sphere": self.enc_missed_sphere, "extra_keys": self.enc_extra,
                        "avg_steps_aabb": self.enc_steps_aabb as f64 / q, "avg_steps_sphere": self.enc_steps_sphere as f64 / q},
            "variants": self.variants.iter().map(|v| json!({"name": v.0, "bytes": v.1, "avg_steps_aabb": v.2, "extra_keys": v.3, "missed": v.4})).collect::<Vec<_>>(),
            "truth_pairs": {"aabb": self.truth_pairs_aabb, "sphere": self.truth_pairs_sphere},
        })
    }
}

/// Uniform grid over surface AABBs for the exact-truth queries (huge surfaces go to a side list).
struct Truth {
    tris: Vec<Vec<[[f64; 3]; 3]>>, // per surface
    lo: Vec<[f32; 3]>,
    hi: Vec<[f32; 3]>,
    cell: f32,
    origin: Vec3,
    grid: HashMap<(i32, i32, i32), Vec<u32>>,
    big: Vec<u32>,
}
impl Truth {
    fn new(b: &CollisionBsp) -> Truth {
        let n = b.surface_count();
        let mut t = Truth { tris: vec![Vec::new(); n], lo: vec![[0.0; 3]; n], hi: vec![[0.0; 3]; n], cell: 16.0, origin: Vec3::ZERO, grid: HashMap::new(), big: Vec::new() };
        let mut mn = Vec3::splat(f32::MAX);
        for s in 0..n {
            let Some(poly) = b.polygon(s) else { continue };
            let (mut l, mut h) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for v in &poly {
                l = l.min(*v);
                h = h.max(*v);
            }
            mn = mn.min(l);
            t.lo[s] = l.to_array();
            t.hi[s] = h.to_array();
            t.tris[s] = triangulate(&poly).into_iter().map(|tr| [tr[0], tr[1], tr[2]].map(|v| [v.x as f64, v.y as f64, v.z as f64])).collect();
        }
        t.origin = mn;
        for s in 0..n {
            if t.tris[s].is_empty() {
                continue;
            }
            let (l, h) = (Vec3::from(t.lo[s]), Vec3::from(t.hi[s]));
            let (cl, ch) = (t.cellof(l), t.cellof(h));
            let cnt = (ch.0 - cl.0 + 1) as i64 * (ch.1 - cl.1 + 1) as i64 * (ch.2 - cl.2 + 1) as i64;
            if cnt > 64 {
                t.big.push(s as u32);
                continue;
            }
            for x in cl.0..=ch.0 {
                for y in cl.1..=ch.1 {
                    for z in cl.2..=ch.2 {
                        t.grid.entry((x, y, z)).or_default().push(s as u32);
                    }
                }
            }
        }
        t
    }
    fn cellof(&self, p: Vec3) -> (i32, i32, i32) {
        let q = (p - self.origin) / self.cell;
        (q.x.floor() as i32, q.y.floor() as i32, q.z.floor() as i32)
    }
    fn candidates(&self, lo: Vec3, hi: Vec3) -> Vec<u32> {
        let (cl, ch) = (self.cellof(lo), self.cellof(hi));
        let mut out: Vec<u32> = self.big.clone();
        for x in cl.0..=ch.0 {
            for y in cl.1..=ch.1 {
                for z in cl.2..=ch.2 {
                    if let Some(l) = self.grid.get(&(x, y, z)) {
                        out.extend(l);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out.into_iter().filter(|&s| !(Vec3::from(self.hi[s as usize]).cmplt(lo).any() || Vec3::from(self.lo[s as usize]).cmpgt(hi).any())).collect()
    }
    fn box_truth(&self, c: Vec3, h: Vec3) -> Vec<u32> {
        let (cd, hd) = ([c.x as f64, c.y as f64, c.z as f64], [h.x as f64, h.y as f64, h.z as f64]);
        self.candidates(c - h, c + h).into_iter().filter(|&s| self.tris[s as usize].iter().any(|t| mopp::tri_box(t, cd, hd))).collect()
    }
    fn sphere_truth(&self, c: Vec3, r: f32) -> Vec<u32> {
        let cd = [c.x as f64, c.y as f64, c.z as f64];
        self.candidates(c - Vec3::splat(r), c + Vec3::splat(r)).into_iter().filter(|&s| self.tris[s as usize].iter().any(|t| mopp::tri_sphere(t, cd, r as f64))).collect()
    }
}

/// Run stock + encoded MOPP against exact truth for one BSP. `sbsp_mopp` = None skips the stock side.
pub fn verify_mopp(stock_bsp: &CollisionBsp, stock: Option<&StockMopp>, label: &str, nq: usize, seed: u64) -> Result<MoppReport, String> {
    let truth = Truth::new(stock_bsp);
    let valid: Vec<u32> = (0..stock_bsp.surface_count() as u32).filter(|&s| !truth.tris[s as usize].is_empty() && stock_bsp.surfaces()[s as usize].flags & 0x10 == 0).collect();
    let prims: Vec<mopp::Prim> = valid.iter().map(|&s| mopp::Prim { key: mopp::surface_key(s, 5), lo: truth.lo[s as usize], hi: truth.hi[s as usize] }).collect();
    let mut rep = MoppReport { label: label.to_string(), surfaces: valid.len(), queries: nq, ..Default::default() };
    let t0 = std::time::Instant::now();
    let enc = mopp::encode(&prims, mopp::EncodeOptions::default()).map_err(|e| format!("{label}: {e}"))?;
    rep.enc_ms = t0.elapsed().as_millis();
    let vopts = [("median+bounds", mopp::EncodeOptions { split: mopp::Split::Median, ..Default::default() }), ("sah-nobounds", mopp::EncodeOptions { tight_leaves: false, ..Default::default() }), ("median-nobounds", mopp::EncodeOptions { tight_leaves: false, split: mopp::Split::Median, ..Default::default() })];
    let venc: Vec<mopp::Mopp> = vopts.iter().map(|v| mopp::encode(&prims, v.1)).collect::<Result<_, _>>().map_err(|e| format!("{label}: {e}"))?;
    let mut vagg: Vec<(u64, usize, usize)> = vec![(0, 0, 0); venc.len()];
    rep.enc_bytes = enc.code.len();
    let w = mopp::walk(&enc.code).map_err(|e| format!("{label}: encoded code does not walk: {e}"))?;
    rep.enc_walk_covered = w.covered == enc.code.len() && w.terminals.len() == prims.len();
    if let Some(sm) = stock {
        let w = mopp::walk(&sm.mopp.code).map_err(|e| format!("{label}: stock code does not walk: {e}"))?;
        rep.stock_bytes = sm.mopp.code.len();
        rep.stock_walk_covered = w.covered == sm.mopp.code.len();
        rep.stock_terminals = w.terminals.len();
        rep.stock_non_surface_keys = w.terminals.iter().filter(|t| t.1 >> 29 != 1).count();
    }
    let mut r = Rng(seed | 1);
    let verts: Vec<Vec3> = valid.iter().map(|&s| Vec3::from(truth.lo[s as usize])).collect();
    let mut buf = Vec::new();
    for _ in 0..nq {
        let c0 = verts[r.pick(verts.len())] + Vec3::new(r.range(-30.0, 30.0), r.range(-30.0, 30.0), r.range(-30.0, 30.0));
        let h = Vec3::new(r.range(0.5, 12.0), r.range(0.5, 12.0), r.range(0.5, 12.0));
        let rad = r.range(0.3, 10.0);
        let tb: Vec<u32> = truth.box_truth(c0, h).into_iter().filter(|s| valid.binary_search(s).is_ok()).collect();
        let ts: Vec<u32> = truth.sphere_truth(c0, rad).into_iter().filter(|s| valid.binary_search(s).is_ok()).collect();
        rep.truth_pairs_aabb += tb.len();
        rep.truth_pairs_sphere += ts.len();
        let surf = |k: u32| (k >> 29 == 1).then_some(k & 0x3FF_FFFF);
        let mut run = |m: &mopp::Mopp, box_q: bool, steps: &mut u64| -> std::collections::HashSet<u32> {
            buf.clear();
            let mut st = mopp::VmStats::default();
            if box_q {
                mopp::query_aabb(m, (c0 - h).to_array(), (c0 + h).to_array(), &mut buf, &mut st);
            } else {
                mopp::query_sphere(m, c0.to_array(), rad, &mut buf, &mut st);
            }
            *steps += st.steps;
            buf.iter().filter_map(|&k| surf(k)).collect()
        };
        let (mut sa, mut ss, mut ea, mut es, mut na) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let g = run(&enc, true, &mut ea);
        rep.enc_missed_aabb += tb.iter().filter(|s| !g.contains(s)).count();
        rep.enc_extra += g.len().saturating_sub(tb.len());
        let g = run(&enc, false, &mut es);
        rep.enc_missed_sphere += ts.iter().filter(|s| !g.contains(s)).count();
        for (vi, ve) in venc.iter().enumerate() {
            let g = run(ve, true, &mut na);
            vagg[vi].0 += na;
            vagg[vi].1 += g.len().saturating_sub(tb.len());
            vagg[vi].2 += tb.iter().filter(|s| !g.contains(s)).count();
            na = 0;
        }
        if let Some(sm) = stock {
            let g = run(&sm.mopp, true, &mut sa);
            rep.stock_missed_aabb += tb.iter().filter(|s| !g.contains(s)).count();
            rep.stock_extra += g.len().saturating_sub(tb.len());
            let g = run(&sm.mopp, false, &mut ss);
            rep.stock_missed_sphere += ts.iter().filter(|s| !g.contains(s)).count();
        }
        rep.stock_steps_aabb += sa;
        rep.stock_steps_sphere += ss;
        rep.enc_steps_aabb += ea;
        rep.enc_steps_sphere += es;
    }
    for (vi, v) in vopts.iter().enumerate() {
        rep.variants.push((v.0.to_string(), venc[vi].code.len(), vagg[vi].0 as f64 / nq.max(1) as f64, vagg[vi].1, vagg[vi].2));
    }
    Ok(rep)
}

// ------------------------------------------------------------------------------------------------
// OBJ input + CLI
// ------------------------------------------------------------------------------------------------

pub fn read_obj(path: &std::path::Path) -> Result<bsp::Mesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut mesh = bsp::Mesh::default();
    for (ln, line) in text.lines().enumerate() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.take(3).map(|x| x.parse::<f32>()).collect::<Result<_, _>>().map_err(|e| format!("{}:{}: {e}", path.display(), ln + 1))?;
                if c.len() != 3 {
                    return Err(format!("{}:{}: vertex needs 3 coordinates", path.display(), ln + 1));
                }
                mesh.verts.push([c[0], c[1], c[2]]);
            }
            Some("f") => {
                let idx: Vec<u32> = it
                    .map(|tok| {
                        let i: i64 = tok.split('/').next().unwrap_or("").parse().map_err(|e| format!("{}:{}: {e}", path.display(), ln + 1))?;
                        Ok(if i < 0 { (mesh.verts.len() as i64 + i) as u32 } else { (i - 1) as u32 })
                    })
                    .collect::<Result<_, String>>()?;
                if idx.len() < 3 {
                    return Err(format!("{}:{}: face needs 3+ vertices", path.display(), ln + 1));
                }
                for k in 1..idx.len() - 1 {
                    mesh.polys.push(bsp::InPoly { ring: vec![idx[0], idx[k], idx[k + 1]], material: -1, flags: 0 });
                }
            }
            _ => {}
        }
    }
    if mesh.polys.is_empty() {
        return Err(format!("{}: no faces", path.display()));
    }
    Ok(mesh)
}

fn flag_val(args: &[String], f: &str) -> Option<String> {
    args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned()
}

fn opts_from(args: &[String]) -> bsp::Options {
    let mut o = bsp::Options::default();
    o.merge_coplanar = args.iter().any(|a| a == "--merge");
    o.threads = flag_val(args, "--threads").and_then(|v| v.parse().ok()).unwrap_or(1);
    o.weld_tolerance = flag_val(args, "--weld").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    if args.iter().any(|a| a == "--large") {
        o.large = Some(true);
    }
    o
}

pub fn cli(args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    let fail = |msg: String| -> i32 {
        if json {
            println!("{}", json!({"error": msg}));
        } else {
            eprintln!("error: {msg}");
        }
        2
    };
    let pos: Vec<&String> = {
        let mut out = Vec::new();
        let mut i = 1;
        while i < args.len() {
            if matches!(args[i].as_str(), "--bsp" | "--queries" | "--out" | "--threads" | "--weld") {
                i += 2;
            } else if args[i] == "--ray" {
                i += 7;
            } else if args[i] == "--point" {
                i += 4;
            } else if args[i].starts_with("--") {
                i += 1;
            } else {
                out.push(&args[i]);
                i += 1;
            }
        }
        out
    };
    match args.first().map(|s| s.as_str()).unwrap_or("") {
        "verify" | "mopp-stock" => {
            let mopp_only = args[0] == "mopp-stock";
            let Some(map) = pos.first() else { eprintln!("{USAGE}"); return 2 };
            let (n, c) = match open_map(map) {
                Ok(x) => x,
                Err(e) => return fail(e),
            };
            let nq: usize = flag_val(args, "--queries").and_then(|v| v.parse().ok()).unwrap_or(100_000);
            let only: Option<usize> = flag_val(args, "--bsp").and_then(|v| v.parse().ok());
            let opts = opts_from(args);
            let (mut bad, mut out) = (0, Vec::new());
            for (i, &t) in n.tags_by_group(c, "sbsp").iter().enumerate() {
                if only.map_or(false, |o| o != i) {
                    continue;
                }
                let name = format!("{}#{i}", n.tag_name(c, t).unwrap_or_default());
                let Some(b) = CollisionBsp::for_sbsp(&n, c, t) else {
                    out.push(json!({"label": name, "skipped": "no collision resource"}));
                    continue;
                };
                if !mopp_only {
                    match verify_piece(&b, &name, &opts, nq, nq.min(3000), Sabotage::None, 0xC011 + i as u64) {
                        Ok(mut r) => {
                            r.stock_bytes_est = stock_resource_bytes(&n, c, t);
                            let ok = r.self_consistency_bad * 1000 <= r.queries.max(1) && r.rebuilt_vs_brute_bad * 100 <= r.brute_checked.max(1) && r.disagreements() * 1000 <= r.queries.max(1);
                            bad += !ok as i32;
                            if !json {
                                println!("{name}: {} surfaces, stock {} B -> rebuilt {} B ({} build ms), {} queries, {} hits, disagree {} (edge {}, grazing {}, other {}; brute-force sides with stock {} / rebuilt {} / neither {}), points {}/{} bad, {}", r.stock_surfaces, r.stock_bytes_est, r.rebuilt_bytes, r.build_ms, r.queries, r.stock_hits, r.disagreements(), r.dis_edge, r.dis_grazing, r.dis_other, r.dis_truth_stock, r.dis_truth_rebuilt, r.dis_truth_neither, r.point_disagree, r.points, if ok { "OK" } else { "RED" });
                            }
                            out.push(r.json());
                        }
                        Err(e) => {
                            bad += 1;
                            out.push(json!({"label": name, "error": e}));
                            if !json {
                                eprintln!("{e}");
                            }
                        }
                    }
                }
                if !args.iter().any(|a| a == "--no-mopp") {
                    let sm = stock_mopp(&n, c, t);
                    match verify_mopp(&b, sm.as_ref(), &name, nq.min(20_000), 0x30FF + i as u64) {
                        Ok(r) => {
                            bad += (r.enc_missed_aabb + r.enc_missed_sphere + r.stock_missed_aabb + r.stock_missed_sphere > 0 || !r.enc_walk_covered) as i32;
                            if !json {
                                println!("  mopp: stock {} B enc {} B, enc missed {}/{}, stock missed {}/{}", r.stock_bytes, r.enc_bytes, r.enc_missed_aabb, r.enc_missed_sphere, r.stock_missed_aabb, r.stock_missed_sphere);
                            }
                            out.push(r.json());
                        }
                        Err(e) => {
                            bad += 1;
                            out.push(json!({"label": name, "mopp_error": e}));
                        }
                    }
                }
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&json!({"map": map, "pieces": out, "red": bad})).unwrap());
            }
            (bad != 0) as i32
        }
        "build" => {
            let (Some(inp), Some(outdir)) = (pos.first(), flag_val(args, "--out")) else { eprintln!("{USAGE}"); return 2 };
            let od = std::path::Path::new(&outdir);
            if od.exists() {
                return fail(format!("{outdir} already exists (new output paths only)"));
            }
            let mesh = match read_obj(std::path::Path::new(inp.as_str())) {
                Ok(m) => m,
                Err(e) => return fail(e),
            };
            let built = match bsp::build(&mesh, &opts_from(args)) {
                Ok(b) => b,
                Err(e) => return fail(e.to_string()),
            };
            let res = match built.serialize(opts_from(args).large) {
                Ok(r) => r,
                Err(e) => return fail(e.to_string()),
            };
            let valid: Vec<usize> = (0..built.surfaces.len()).filter(|&s| built.surfaces[s].flags & bsp::flag::INVALID == 0).collect();
            let prims: Vec<mopp::Prim> = valid
                .iter()
                .filter_map(|&s| {
                    let poly = built.polygon(s)?;
                    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                    for p in &poly {
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k] as f32);
                            hi[k] = hi[k].max(p[k] as f32);
                        }
                    }
                    Some(mopp::Prim { key: mopp::surface_key(s as u32, 5), lo, hi })
                })
                .collect();
            let code = match mopp::encode(&prims, mopp::EncodeOptions::default()) {
                Ok(c) => c,
                Err(e) => return fail(e.to_string()),
            };
            if let Err(e) = std::fs::create_dir_all(od) {
                return fail(format!("{outdir}: {e}"));
            }
            let (mn, mx) = built.bounds();
            let report = json!({
                "input": inp, "format": if res.large {"large"} else {"small"}, "stats": format!("{:?}", built.stats),
                "definition_bytes": res.definition.len(), "payload_bytes": res.payload.len(), "fixups": res.fixups,
                "mopp": {"bytes": code.code.len(), "offset": code.info.offset, "scale": code.info.scale, "keys": "0x34000000 | surface (id 1, sub 5)"},
                "mopp_bounds_min": mn.map(|x| x - 0.1), "mopp_bounds_max": mx.map(|x| x + 0.1),
            });
            let w = |n: &str, b: &[u8]| std::fs::write(od.join(n), b);
            let r = w("definition.bin", &res.definition)
                .and_then(|_| w("fixups.bin", &res.fixups.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()))
                .and_then(|_| w("payload.bin", &res.payload))
                .and_then(|_| w("mopp.bin", &code.code))
                .and_then(|_| w("mopp.json", json!({"offset": code.info.offset, "scale": code.info.scale}).to_string().as_bytes()))
                .and_then(|_| w("report.json", serde_json::to_string_pretty(&report).unwrap().as_bytes()));
            if let Err(e) = r {
                return fail(format!("{outdir}: {e}"));
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            } else {
                println!("built {} surfaces, {} nodes, {} leaves -> {outdir} ({} format, {} B payload, mopp {} B)", built.stats.surfaces, built.stats.nodes, built.stats.leaves, if res.large { "large" } else { "small" }, res.payload.len(), code.code.len());
            }
            0
        }
        "query" => {
            let Some(inp) = pos.first() else { eprintln!("{USAGE}"); return 2 };
            let mesh = match read_obj(std::path::Path::new(inp.as_str())) {
                Ok(m) => m,
                Err(e) => return fail(e),
            };
            let built = match bsp::build(&mesh, &opts_from(args)) {
                Ok(b) => b,
                Err(e) => return fail(e.to_string()),
            };
            let nums = |flag: &str, n: usize| -> Option<Vec<f64>> {
                let i = args.iter().position(|a| a == flag)?;
                let v: Vec<f64> = args.get(i + 1..i + 1 + n)?.iter().filter_map(|x| x.parse().ok()).collect();
                (v.len() == n).then_some(v)
            };
            if let Some(v) = nums("--ray", 6) {
                let r = built.ray([v[0], v[1], v[2]], [v[3], v[4], v[5]]);
                if json {
                    println!("{}", json!({"hit": r.is_some(), "t": r.map(|x| x.0), "surface": r.map(|x| x.1)}));
                } else {
                    println!("{r:?}");
                }
                0
            } else if let Some(v) = nums("--point", 3) {
                let s = built.point_solid([v[0], v[1], v[2]]);
                if json {
                    println!("{}", json!({"solid": s}));
                } else {
                    println!("{}", if s { "solid" } else { "empty" });
                }
                0
            } else {
                eprintln!("{USAGE}");
                2
            }
        }
        _ => {
            eprintln!("{USAGE}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thresholds(r: &PieceReport) {
        println!("{}", serde_json::to_string(&r.json()).unwrap());
        assert!(r.stock_hits >= r.queries / 6, "{}: liveness: only {} of {} stock queries hit a surface", r.label, r.stock_hits, r.queries);
        assert!(r.both_hit * 10 >= r.stock_hits * 9, "{}: rebuilt BSP loses stock hits ({} of {})", r.label, r.both_hit, r.stock_hits);
        assert!(r.brute_hits >= 200, "{}: brute-force liveness {}", r.label, r.brute_hits);
        assert!(r.self_consistency_bad * 1000 <= r.queries, "{}: in-memory walker and the stock reader on the serialised bytes disagree", r.label);
    }

    /// Pieces for the gate: each sbsp with a usable collision BSP, smallest first, bounded size.
    fn pieces(stem: &str, max_surfaces: usize) -> Vec<(String, CollisionBsp, u32)> {
        let (n, c) = open_map(stem).expect("map");
        let mut v = Vec::new();
        for (i, &t) in n.tags_by_group(c, "sbsp").iter().enumerate() {
            let Some(b) = CollisionBsp::for_sbsp(&n, c, t) else { continue };
            if b.surface_count() >= 20 && b.surface_count() <= max_surfaces {
                v.push((format!("{stem}#{i}:{}", n.tag_name(c, t).unwrap_or_default()), b, t));
            }
        }
        v
    }

    /// #coll  **THE REBUILT COLLISION BSP ANSWERS LIKE THE STOCK ONE.**
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn rebuilt_bsp_agrees_with_stock_forge_halo() {
        let ps = pieces("forge_halo", 20_000);
        assert!(!ps.is_empty());
        for (label, b, _) in &ps {
            let r = verify_piece(b, label, &bsp::Options { threads: 8, ..Default::default() }, 100_000, 3000, Sabotage::None, 0xC0FFEE).unwrap();
            thresholds(&r);
            assert!(r.disagreements() * 1000 <= r.queries, "{label}: {} of {} rays disagree", r.disagreements(), r.queries);
            assert_eq!(r.rebuilt_vs_brute_bad * 100 <= r.brute_checked, true, "{label}: rebuilt vs brute {}/{}", r.rebuilt_vs_brute_bad, r.brute_checked);
        }
    }

    /// #coll  ACROSS MAPS: every collision BSP of several shipped maps (campaign + multiplayer, 40+ pieces),
    /// 30 000 rays + points each. Bounds are aggregate and deliberately looser than the forge_halo gate
    /// (stock data has free-standing sheets and BSP quirks; see research note 13 s.4).
    #[test]
    #[ignore = "opens the native library + game maps; run alone with --ignored --test-threads=1"]
    fn rebuilt_bsp_agrees_with_stock_across_maps() {
        let (mut pieces_n, mut rays, mut rebuilt_wrong, mut disagree, mut pts, mut pts_bad, mut hits) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for stem in ["forge_halo", "20_sword_slayer", "m50", "ff60_icecave", "35_island", "70_boneyard"] {
            for (label, b, _) in pieces(stem, 40_000) {
                let r = verify_piece(&b, &label, &bsp::Options { threads: 8, ..Default::default() }, 30_000, 1000, Sabotage::None, 0xBEEF).unwrap();
                println!("{label}: {} rays, {} hit, disagree {} (rebuilt wrong {}), points {}/{}", r.queries, r.stock_hits, r.disagreements(), r.dis_truth_stock, r.point_disagree, r.points);
                // coincident overlapping stock surfaces with different materials (z-fighting twins) can swap
                assert!(r.material_mismatch * 1000 <= r.both_hit.max(1), "{label}: {} of {} common hits differ in material", r.material_mismatch, r.both_hit);
                pieces_n += 1;
                rays += r.queries;
                rebuilt_wrong += r.dis_truth_stock;
                disagree += r.disagreements();
                pts += r.points;
                pts_bad += r.point_disagree;
                hits += r.both_hit;
            }
        }
        println!("{pieces_n} pieces, {rays} rays ({hits} hit by both), {disagree} disagree, {rebuilt_wrong} of them with the rebuilt BSP wrong vs brute force; points {pts_bad}/{pts}");
        assert!(pieces_n >= 20 && hits >= 200_000, "liveness: {pieces_n} pieces, {hits} common hits");
        assert!(rebuilt_wrong * 500 <= rays, "rebuilt BSP deviates from brute force on {rebuilt_wrong} of {rays} rays");
        assert!(disagree * 100 <= rays, "{disagree} of {rays} rays disagree with stock");
        assert!(pts_bad * 50 <= pts, "{pts_bad} of {pts} points classify differently");
    }

    /// #coll  SABOTEURS: each break must turn the oracle red on the same piece.
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn bsp_saboteurs_turn_the_oracle_red() {
        let ps = pieces("forge_halo", 5_000);
        let (label, b, _) = ps.iter().max_by_key(|p| p.1.surface_count()).unwrap();
        let opts = bsp::Options::default();
        let metric = |r: &PieceReport| r.dis_other + r.point_disagree + r.rebuilt_vs_brute_bad;
        let base = verify_piece(b, label, &opts, 20_000, 500, Sabotage::None, 7).unwrap();
        assert!(base.disagreements() * 500 <= base.queries, "baseline already red: {}", base.disagreements());
        for sab in [Sabotage::PerturbRootPlane, Sabotage::DropSurface, Sabotage::SwapRootChildren, Sabotage::FlipLeafRefs] {
            let r = verify_piece(b, label, &opts, 20_000, 500, sab, 7).unwrap();
            println!("{sab:?}: non-edge/non-grazing disagreements {} + points {} + brute {} = {} (baseline {})", r.dis_other, r.point_disagree, r.rebuilt_vs_brute_bad, metric(&r), metric(&base));
            assert!(metric(&r) > 2 * metric(&base) + 10, "{sab:?} survived the oracle ({})", metric(&r));
        }
        // flipped winding: the build itself must refuse (structured error), never emit a BSP
        let (mut mesh, _) = stock_mesh(b);
        mesh.polys[3].ring.reverse();
        assert!(bsp::build(&mesh, &bsp::Options::default()).is_err(), "a flipped winding must be rejected");
    }

    /// #coll  OPTIMISATION SWEEP (measured, printed; asserts only that every variant stays correct).
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn optimisation_sweep() {
        for (label, b, t) in pieces("forge_halo", 70_000) {
            let _ = t;
            println!("== {label}: {} stock surfaces", b.surface_count());
            let cfgs: Vec<(&str, bsp::Options)> = vec![
                ("candidates=4", bsp::Options { candidates: 4, threads: 8, ..Default::default() }),
                ("candidates=16", bsp::Options { candidates: 16, threads: 8, ..Default::default() }),
                ("candidates=48 (default)", bsp::Options { threads: 8, ..Default::default() }),
                ("candidates=192", bsp::Options { candidates: 192, threads: 8, ..Default::default() }),
                ("candidates=48 + merge", bsp::Options { merge_coplanar: true, threads: 8, ..Default::default() }),
                ("candidates=192 + merge", bsp::Options { candidates: 192, merge_coplanar: true, threads: 8, ..Default::default() }),
            ];
            // triangle-soup input (what an importer provides): without and with the coplanar merge
            let soup = triangulate_mesh(&stock_mesh(&b).0);
            println!("  [soup input: {} triangles from {} stock surfaces]", soup.polys.len(), b.surface_count());
            for (name, merge) in [("soup, no merge", false), ("soup + merge", true)] {
                let o = bsp::Options { merge_coplanar: merge, threads: 8, lenient_edges: true, allow_open_edges: true, ..Default::default() };
                let r = verify_piece_with(&b, soup.clone(), &label, &o, 20_000, 500, Sabotage::None, 99).unwrap_or_else(|e| panic!("{name}: {e}"));
                println!("  {name:26} surfaces {:6} bytes {:8} build {:5} ms | nodes/ray stock {:6.1} rebuilt {:6.1} | disagree other {} points {}", r.rebuilt_surfaces, r.rebuilt_bytes, r.build_ms, r.stock_visits as f64 / r.queries as f64, r.rebuilt_visits as f64 / r.queries as f64, r.dis_other, r.point_disagree);
                assert!(r.dis_other * 100 <= r.queries && r.point_disagree * 100 <= r.points.max(1), "{name} {label}");
            }
            for (name, o) in cfgs {
                let r = verify_piece(&b, &label, &o, 20_000, 500, Sabotage::None, 99).unwrap_or_else(|e| panic!("{name}: {e}"));
                println!("  {name:26} surfaces {:6} bytes {:8} build {:5} ms | nodes/ray stock {:6.1} rebuilt {:6.1} | disagree other {} points {} | {}", r.rebuilt_surfaces, r.rebuilt_bytes, r.build_ms, r.stock_visits as f64 / r.queries as f64, r.rebuilt_visits as f64 / r.queries as f64, r.dis_other, r.point_disagree, r.stats.split("nodes:").nth(1).unwrap_or("").split(", build_ms").next().unwrap_or(""));
                // candidates=4 diverges from the Tool's choices and, on a source mesh that is not one consistent closed solid
                // (forge_halo_shared has overlapping solids), classifies ~0.6 % of near-surface points differently: printed, not asserted
                assert!(r.dis_other * 100 <= r.queries, "{name} {label}");
                if !name.starts_with("candidates=4") {
                    assert!(r.point_disagree * 100 <= r.points.max(1), "{name} {label}: points");
                }
            }
        }
    }

    /// #coll  DEBUG (dev only; reads HMS_COLL_DEBUG="<map>:<sbsp index>"): where do point classes differ?
    #[test]
    #[ignore = "debug"]
    fn debug_points() {
        let spec = std::env::var("HMS_COLL_DEBUG").unwrap_or_else(|_| "m10:7".into());
        let (stem, idx) = spec.split_once(':').unwrap();
        let (n, c) = open_map(stem).unwrap();
        let t = n.tags_by_group(c, "sbsp")[idx.parse::<usize>().unwrap()];
        let b = CollisionBsp::for_sbsp(&n, c, t).unwrap();
        let (mesh, _) = stock_mesh(&b);
        let built = bsp::build(&mesh, &bsp::Options { allow_open_edges: true, lenient_edges: true, ..Default::default() }).unwrap();
        let res = built.serialize(None).unwrap();
        let reb = CollisionBsp::parse(&res.definition, &res.fixups, &res.payload).unwrap();
        let tris: Vec<Tri> = b.solid_triangles().into_iter().map(|(t, _)| t).collect();
        let (mn, mx) = bounds_of(&tris);
        println!("{spec}: {} surfaces, {} solid tris, bounds {mn:?}..{mx:?}, large={}", b.surface_count(), tris.len(), b.large);
        if b.surface_count() <= 30 {
            for s in 0..b.surface_count() {
                println!("  surf {s}: {:?} {:?}", b.surfaces()[s], b.polygon(s));
            }
        }
        let mut rg = Rng(5);
        let (mut ss, mut se, mut none) = (0, 0, 0);
        let mut combos = [[0usize; 2]; 2];
        for _ in 0..30000 {
            let p = Vec3::new(rg.range(mn.x - 20.0, mx.x + 20.0), rg.range(mn.y - 20.0, mx.y + 20.0), rg.range(mn.z - 20.0, mx.z + 20.0));
            let Some(sc) = b.point_class(p) else { none += 1; continue };
            let rc = reb.point_class(p).unwrap();
            combos[sc as usize][rc as usize] += 1;
            if sc && !rc { ss += 1 } else if !sc && rc { se += 1 }
        }
        println!("stock-solid/rebuilt-empty {ss}, stock-empty/rebuilt-solid {se}, undetermined {none}; matrix [stock][rebuilt] solid=1: {combos:?}");
    }

    /// #coll  DEBUG (dev only; HMS_COLL_DEBUG="<map>:<sbsp index>"): which stock surfaces does the stock BSP skip?
    #[test]
    #[ignore = "debug"]
    fn debug_rebuilt_misses() {
        let spec = std::env::var("HMS_COLL_DEBUG").unwrap_or_else(|_| "m50:7".into());
        let (stem, idx) = spec.split_once(':').unwrap();
        let (n, c) = open_map(stem).unwrap();
        let t = n.tags_by_group(c, "sbsp")[idx.parse::<usize>().unwrap()];
        let b = CollisionBsp::for_sbsp(&n, c, t).unwrap();
        let referenced = b.referenced_surfaces();
        let (mesh, src) = stock_mesh(&b);
        let built = bsp::build(&mesh, &bsp::Options { allow_open_edges: true, lenient_edges: true, ..Default::default() }).unwrap();
        let res = built.serialize(None).unwrap();
        let reb = CollisionBsp::parse(&res.definition, &res.fixups, &res.payload).unwrap();
        println!("{spec}: stock {} surfaces ({} referenced), rebuilt {} surfaces from {} polys; lenient edges {}, max plane err {}", b.surface_count(), referenced.iter().filter(|x| **x).count(), built.surfaces.len(), mesh.polys.len(), built.stats.lenient_edges, built.stats.max_plane_vertex_error);
        let tris_s: Vec<(Tri, u32)> = b.solid_triangles().into_iter().filter(|x| referenced[x.1 as usize]).collect();
        let tris: Vec<Tri> = tris_s.iter().map(|x| x.0).collect();
        let segs = gen_segments(&tris, 20000, 3);
        let mut hist: std::collections::BTreeMap<(u8, bool), usize> = Default::default();
        let (mut nbad, mut shown) = (0, 0);
        for (p0, p1) in segs {
            let d = p1 - p0;
            let mut best: Option<(f32, u32)> = None;
            for (tr, s) in &tris_s {
                let two = b.surfaces()[*s as usize].flags & 1 != 0;
                if let Some(x) = seg_tri(p0, d, tr, two) { if best.map_or(true, |bb| x < bb.0) { best = Some((x, *s)); } }
            }
            let r = reb.ray(p0, p1);
            let len = d.length().max(1e-6);
            let ok = match (r, best) { (Some((t, _)), Some((bt, _))) => (t - bt).abs() * len <= 2e-3, (None, None) => true, _ => false };
            if !ok {
                nbad += 1;
                let flags = best.map(|x| b.surfaces()[x.1 as usize].flags).unwrap_or(255);
                *hist.entry((flags, r.is_some())).or_default() += 1;
                if shown < 5 {
                    shown += 1;
                    println!("  p0={p0:?} p1={p1:?} rebuilt={r:?} brute={best:?} stock={:?}", b.ray(p0, p1));
                    if let Some((_, s)) = best {
                        println!("    brute surface {s} {:?} poly {:?}", b.surfaces()[s as usize], b.polygon(s as usize));
                    }
                }
            }
        }
        let _ = src;
        println!("rebuilt vs brute: {nbad} of 20000 differ; (flags of brute-nearest, rebuilt-hit?) -> {hist:?}");
    }

    #[test]
    #[ignore = "debug"]
    fn debug_stock_misses() {
        let spec = std::env::var("HMS_COLL_DEBUG").unwrap_or_else(|_| "m10:1".into());
        let (stem, idx) = spec.split_once(':').unwrap();
        let (n, c) = open_map(stem).unwrap();
        let t = n.tags_by_group(c, "sbsp")[idx.parse::<usize>().unwrap()];
        let b = CollisionBsp::for_sbsp(&n, c, t).unwrap();
        let tris_s = b.solid_triangles();
        let tris: Vec<Tri> = tris_s.iter().map(|x| x.0).collect();
        let segs = gen_segments(&tris, 30000, 3);
        let mut hist: std::collections::BTreeMap<(u8, i16), usize> = Default::default();
        let (mut tot, mut nearest_flag2, mut flag2_reported) = (0, 0, 0);
        let mut flagall: std::collections::BTreeMap<u8, usize> = Default::default();
        for s in b.surfaces() { *flagall.entry(s.flags).or_default() += 1; }
        println!("surface flag histogram: {flagall:?}");
        let refd = b.referenced_surfaces();
        let mut refhist: std::collections::BTreeMap<(u8, bool), usize> = Default::default();
        for (i, s) in b.surfaces().iter().enumerate() { *refhist.entry((s.flags, refd[i])).or_default() += 1; }
        println!("(flags, referenced by any leaf) -> count: {refhist:?}");
        for (p0, p1) in segs {
            let d = p1 - p0;
            let mut best: Option<(f32, u32)> = None;
            for (tr, s) in &tris_s {
                let two = b.surfaces()[*s as usize].flags & 1 != 0;
                if let Some(x) = seg_tri(p0, d, tr, two) {
                    if best.map_or(true, |bb| x < bb.0) { best = Some((x, *s)); }
                }
            }
            let sh = b.ray(p0, p1);
            if let Some((_, bs)) = best {
                if b.surfaces()[bs as usize].flags & 2 != 0 {
                    nearest_flag2 += 1;
                    // did the stock BSP report THAT surface?
                    if sh.map_or(false, |(_, ss)| ss == bs as usize) { flag2_reported += 1; }
                }
            }
            if let Some((bt, bs)) = best {
                if sh.map_or(true, |(st, _)| st > bt + 2e-3 / d.length().max(1e-6)) {
                    tot += 1;
                    let sf = b.surfaces()[bs as usize];
                    let tr = tris_s.iter().find(|x| x.1 == bs).unwrap().0;
                    let front = (tr[1] - tr[0]).cross(tr[2] - tr[0]).dot(d) < 0.0;
                    *hist.entry((sf.flags, front as i16)).or_default() += 1;
                }
            }
        }
        println!("rays whose nearest brute-force surface has flag 0x02: {nearest_flag2}; the stock BSP reported exactly that surface on {flag2_reported}");
        println!("{spec}: stock BSP misses a nearer surface on {tot} of 30000 rays; (flags, hit-from-front) of the missed surface: {hist:?}");
    }

    /// #coll  TRIGGER VOLUMES: the stored MOPP checksum is reproduced from the volumes by the
    /// decompiled hash, and the stock MOPP walks 100 % covered.
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn trigger_volume_checksum_and_mopp() {
        let (n, c) = open_map("forge_halo").unwrap();
        let scnr = n.tags_by_group(c, "scnr")[0];
        let t = stock_trigger_info(&n, c, scnr).expect("scnr trigger info");
        println!("volumes {} stored {:#010x} computed {:#010x} mopp {:?}", t.volumes, t.stored_checksum, t.computed_checksum, t.mopp.as_ref().map(|m| m.code.len()));
        assert!(t.volumes >= 10);
        assert_eq!(t.stored_checksum, t.computed_checksum, "the decompiled checksum must reproduce the stored value");
        let m = t.mopp.expect("a trigger-volume mopp");
        let w = mopp::walk(&m.code).unwrap();
        println!("trigger mopp {} B, covered {}, terminals {}, ops {:?}", m.code.len(), w.covered, w.terminals.len(), w.hist);
        assert_eq!(w.covered, m.code.len());
        let mut keys: Vec<u32> = w.terminals.iter().map(|t| t.1).collect();
        keys.sort_unstable();
        println!("trigger mopp keys (sorted, first 12 / distinct high-3-bit ids): {:08x?} / {:?}", &keys[..12], keys.iter().map(|k| k >> 29).collect::<std::collections::BTreeSet<_>>());
        // the VM runs on it: a box over most of the code cube returns keys
        let mut out = Vec::new();
        let mut st = mopp::VmStats::default();
        mopp::query_aabb(&m, [m.info.offset[0] + 1.0, m.info.offset[1] + 1.0, m.info.offset[2] + 1.0], [m.info.offset[0] + 2000.0, m.info.offset[1] + 2000.0, m.info.offset[2] + 2000.0], &mut out, &mut st);
        println!("trigger mopp: a big box returns {} of {} keys", out.len(), keys.len());
        assert!(!out.is_empty());
    }

    /// #coll  STRUCTURE PHYSICS: the derived fields of every stock sbsp equal what `physics.rs` derives.
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn structure_physics_fields_are_derivable() {
        let (n, c) = open_map("forge_halo").unwrap();
        let mut checked = 0;
        for &t in &n.tags_by_group(c, "sbsp") {
            let (Some(b), Some(sm)) = (CollisionBsp::for_sbsp(&n, c, t), stock_mopp(&n, c, t)) else { continue };
            let tris = b.solid_triangles();
            let (mn, mx) = bounds_of(&tris.iter().map(|x| x.0).collect::<Vec<_>>());
            let want = hms_collision::physics::structure_physics(mn.to_array(), mx.to_array());
            let f = |o: usize| f32::from_le_bytes(want[o..o + 4].try_into().unwrap());
            println!("{}: mopp bounds stock {:?}..{:?} derived {:?}..{:?} refcount {:#x} build_type {}", n.tag_name(c, t).unwrap_or_default(), sm.bounds.0, sm.bounds.1, [f(0x10), f(0x14), f(0x18)], [f(0x1C), f(0x20), f(0x24)], sm.refcount, sm.build_type);
            assert_eq!(sm.refcount, hms_collision::physics::MOPP_REFCOUNT);
            assert_eq!(sm.build_type, 0);
            for k in 0..3 {
                assert!((sm.bounds.0[k] - f(0x10 + 4 * k)).abs() < 0.5 && (sm.bounds.1[k] - f(0x1C + 4 * k)).abs() < 0.5, "bounds axis {k}");
            }
            checked += 1;
        }
        assert!(checked >= 2);
    }

    /// #coll  PROBE: does the stock plane/surface orientation use bit 15 of the surface plane or a flag?
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn probe_surface_plane_sign_and_leaf_ref_flips() {
        let (n, c) = open_map("forge_halo").unwrap();
        for (label, _b, t) in pieces("forge_halo", 70_000) {
            let id = u32::from_le_bytes(n.tag_meta(c, t, 0x518, 4).unwrap().try_into().unwrap());
            let (def, fx, pay) = n.read_resource(c, id as i32).unwrap();
            let b = CollisionBsp::parse(&def, &fx, &pay).unwrap();
            let sz = if b.large { 16 } else { 12 };
            let cnt = |i: usize| u32::from_le_bytes(def[12 * i..12 * i + 4].try_into().unwrap()) as usize;
            let nz: Vec<usize> = (0..9).filter(|&i| cnt(i) > 0).collect();
            let off = |i: usize| fx[nz.iter().position(|&j| j == i).unwrap()] as usize & 0x0FFF_FFFF;
            let mut tally = std::collections::BTreeMap::new();
            for s in 0..b.surface_count() {
                let Some(poly) = b.polygon(s) else { continue };
                let rn = {
                    let mut nn = Vec3::ZERO;
                    for i in 0..poly.len() {
                        let (a, bb) = (poly[i], poly[(i + 1) % poly.len()]);
                        nn += Vec3::new((a.y - bb.y) * (a.z + bb.z), (a.z - bb.z) * (a.x + bb.x), (a.x - bb.x) * (a.y + bb.y));
                    }
                    nn
                };
                let st = b.surfaces()[s];
                let raw = if b.large { (u32::from_le_bytes(pay[off(6) + s * sz..off(6) + s * sz + 4].try_into().unwrap()) >> 16) as u16 } else { u16::from_le_bytes(pay[off(6) + s * sz..off(6) + s * sz + 2].try_into().unwrap()) };
                let pl = b.planes_for_probe()[st.plane as usize];
                let same = rn.dot(Vec3::new(pl[0], pl[1], pl[2])) > 0.0;
                *tally.entry((same, raw & 0x8000 != 0, st.flags & 0x80 != 0, st.flags & 0x40 != 0, st.flags & 0x08 != 0)).or_insert(0usize) += 1;
            }
            println!("{label}: (ring normal agrees with plane, plane bit15, flag 0x80, flag 0x40, flag 0x08) -> count: {tally:?}");
        }
    }

    /// #coll  **MOPP**: stock code walks 100 %, stock + encoded code are sound under both VMs.
    #[test]
    #[ignore = "opens the native library + a game map; run alone with --ignored --test-threads=1"]
    fn mopp_vms_and_encoder_on_forge_halo() {
        let (n, c) = open_map("forge_halo").unwrap();
        let mut done = 0;
        for (label, b, t) in pieces("forge_halo", 70_000) {
            let sm = stock_mopp(&n, c, t);
            let r = verify_mopp(&b, sm.as_ref(), &label, 100_000, 0xAB).unwrap();
            println!("{}", serde_json::to_string(&r.json()).unwrap());
            assert!(r.truth_pairs_aabb >= 1000 && r.truth_pairs_sphere >= 500, "{label}: liveness {}/{}", r.truth_pairs_aabb, r.truth_pairs_sphere);
            assert!(r.enc_walk_covered, "{label}");
            assert_eq!((r.enc_missed_aabb, r.enc_missed_sphere), (0, 0), "{label}: encoded MOPP misses keys");
            if sm.is_some() {
                assert!(r.stock_walk_covered, "{label}: stock walk");
                assert_eq!((r.stock_missed_aabb, r.stock_missed_sphere), (0, 0), "{label}: the ported VM misses keys on STOCK code");
            }
            done += 1;
        }
        assert!(done >= 2);
    }

    /// A closed OBJ room goes through `--coll build` and `--coll query` (no game data needed).
    #[test]
    fn cli_build_and_query_a_room() {
        let dir = std::env::temp_dir().join(format!("hms_coll_cli_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let obj = dir.join("room.obj");
        // inward-facing 10 x 8 x 6 room
        let v = [(0, 0, 0), (10, 0, 0), (10, 8, 0), (0, 8, 0), (0, 0, 6), (10, 0, 6), (10, 8, 6), (0, 8, 6)];
        let mut t = String::new();
        for p in v {
            t += &format!("v {} {} {}\n", p.0, p.1, p.2);
        }
        for q in [[1, 2, 3, 4], [5, 8, 7, 6], [1, 5, 6, 2], [3, 7, 8, 4], [2, 6, 7, 3], [4, 8, 5, 1]] {
            t += &format!("f {} {} {} {}\n", q[0], q[1], q[2], q[3]);
        }
        std::fs::write(&obj, t).unwrap();
        let out = dir.join("out");
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(cli(&args(&["build", obj.to_str().unwrap(), "--out", out.to_str().unwrap(), "--json"])), 0);
        for f in ["definition.bin", "fixups.bin", "payload.bin", "mopp.bin", "mopp.json", "report.json"] {
            assert!(out.join(f).is_file(), "{f}");
        }
        // new output paths only
        assert_eq!(cli(&args(&["build", obj.to_str().unwrap(), "--out", out.to_str().unwrap()])), 2);
        // the resource it wrote parses with the stock reader and the mopp walks
        let def = std::fs::read(out.join("definition.bin")).unwrap();
        let fx: Vec<u32> = std::fs::read(out.join("fixups.bin")).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let pay = std::fs::read(out.join("payload.bin")).unwrap();
        let b = CollisionBsp::parse(&def, &fx, &pay).expect("stock reader parses the written resource");
        assert_eq!(b.point_class(Vec3::new(5.0, 4.0, 3.0)), Some(false));
        assert_eq!(b.point_class(Vec3::new(-2.0, 4.0, 3.0)), Some(true));
        let h = b.ray(Vec3::new(5.0, 4.0, 3.0), Vec3::new(15.0, 4.0, 3.0)).expect("hit");
        assert!((h.0 - 0.5).abs() < 1e-4);
        assert!(mopp::walk(&std::fs::read(out.join("mopp.bin")).unwrap()).unwrap().terminals.len() == 12);
        assert_eq!(cli(&args(&["query", obj.to_str().unwrap(), "--ray", "5", "4", "3", "15", "4", "3", "--json"])), 0);
        // an open mesh is a structured error, never a file
        std::fs::write(dir.join("open.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        assert_eq!(cli(&args(&["build", dir.join("open.obj").to_str().unwrap(), "--out", dir.join("out2").to_str().unwrap(), "--json"])), 2);
        assert!(!dir.join("out2").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
