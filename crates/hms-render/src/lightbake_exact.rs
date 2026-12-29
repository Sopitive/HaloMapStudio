//! Exact lightmap bake: the Tool's (`faux`) lightmapper expected value, reproduced on the CPU with the
//! radiometric conventions of `research/new-maps/07-tool-lightmapper-re.md` (C1-C15), plus the engine
//! atlas codec and the per-texel comparison metrics of `04-lightmap-bake.md` s4.3.
//!
//! ACCURACY FIRST: every stage here is the closed-form / unbiased version of what the Tool computes;
//! nothing is tuned to a map. The map-independent unknowns of 07 s11 are explicit fields of [`Conv`]
//! (`indirect_gain`, `vis_curve`) and are *measured* by `fit_indirect` / the vis comparison, never assumed.
//!
//! Pipeline (07 s7): G-buffer ([`rasterize`]) -> direct ([`direct_pass`]: sky list SH, analytic sun
//! visibility, bounce source `D`) -> optional indirect ([`indirect_pass`]) -> SH -> dual-vMF fit
//! ([`crate::engine_gi::fit_sh_to_dualvmf`]) -> quantise ([`quantize`]) -> the same decode the engine runs
//! ([`decode_atlas`]) -> [`compare`].
//!
//! Every convention is a field of [`Conv`], so a gate can flip it (a "saboteur") and must go red.

use crate::engine_gi::{self, basis, fit_sh_to_dualvmf, DualVmf, SkyLights, SkyRecord};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

type V3 = [f32; 3];

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn norm(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 1e-20 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 0.0, 1.0] }
}

// ---------------------------------------------------------------------------------------------
// Scene, materials, BVH
// ---------------------------------------------------------------------------------------------

/// One surface material as the lightmapper sees it.
#[derive(Clone, Debug)]
pub struct LmMaterial {
    pub name: String,
    /// Diffuse albedo used for the bounce (C14; the first-bounce exit radiance is `albedo * D`).
    pub albedo: V3,
    /// `Some(T)` = transmissive (glass): shadow rays pass through, multiplied by `T`. `None` = opaque.
    pub transmit: Option<V3>,
    /// "analytical light absorb" / "normal light absorb" (C7 `m`; 9999 in the tag = the globals' 1.0).
    pub absorb_analytic: f32,
    pub absorb_normal: f32,
    /// Emissive surface light (stli material info): radiance colour * power (None = not emissive).
    pub emissive: Option<V3>,
    /// `bounce ratio` of the emissive material (C7 `ctl` for surface lights).
    pub bounce_ratio: f32,
    /// This material's triangles are parameterised into the atlas (glass / per-vertex parts are not).
    pub in_atlas: bool,
}

impl Default for LmMaterial {
    fn default() -> Self {
        LmMaterial { name: String::new(), albedo: [0.5; 3], transmit: None, absorb_analytic: 1.0, absorb_normal: 1.0, emissive: None, bounce_ratio: 1.0, in_atlas: true }
    }
}

/// The lightmapper geometry: positions, normals and the second (lightmap) UV set, triangle lists.
#[derive(Clone, Debug, Default)]
pub struct LmScene {
    pub pos: Vec<V3>,
    pub nrm: Vec<V3>,
    pub uv: Vec<[f32; 2]>,
    pub tris: Vec<[u32; 3]>,
    pub tri_mat: Vec<u16>,
    pub mats: Vec<LmMaterial>,
}

#[derive(Clone, Copy)]
struct Node {
    lo: V3,
    hi: V3,
    /// leaf: first tri slot; inner: left child (right = left + 1)
    a: u32,
    /// 0 = inner, >0 = leaf tri count
    n: u32,
}

/// A median-split BVH over the scene triangles (f32 Moller-Trumbore).
pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
    v0: Vec<V3>,
    e1: Vec<V3>,
    e2: Vec<V3>,
    /// #relight-proto opt-in occlusion rules (defaults reproduce the original behaviour exactly):
    /// `cull_back` ignores hits on the back side of a triangle (front = the side its vertex normals face);
    /// `min_t` ignores hits closer than this distance.
    pub cull_back: bool,
    pub min_t: f32,
    front: Vec<V3>,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub tri: u32,
    pub u: f32,
    pub v: f32,
}

impl Bvh {
    pub fn build(sc: &LmScene) -> Bvh {
        let n = sc.tris.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let cen: Vec<V3> = sc
            .tris
            .iter()
            .map(|t| {
                let (a, b, c) = (sc.pos[t[0] as usize], sc.pos[t[1] as usize], sc.pos[t[2] as usize]);
                [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
            })
            .collect();
        let mut nodes: Vec<Node> = Vec::with_capacity(2 * n / 2 + 2);
        let bounds = |ord: &[u32]| -> (V3, V3) {
            let mut lo = [f32::MAX; 3];
            let mut hi = [f32::MIN; 3];
            for &i in ord {
                for &vi in &sc.tris[i as usize] {
                    let p = sc.pos[vi as usize];
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            (lo, hi)
        };
        // iterative build with an explicit stack: (node index, range)
        nodes.push(Node { lo: [0.0; 3], hi: [0.0; 3], a: 0, n: 0 });
        let mut stack = vec![(0usize, 0usize, n)];
        while let Some((ni, s, e)) = stack.pop() {
            let (lo, hi) = bounds(&order[s..e]);
            nodes[ni].lo = lo;
            nodes[ni].hi = hi;
            if e - s <= 4 {
                nodes[ni].a = s as u32;
                nodes[ni].n = (e - s) as u32;
                continue;
            }
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let ax = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
            order[s..e].sort_unstable_by(|&p, &q| cen[p as usize][ax].partial_cmp(&cen[q as usize][ax]).unwrap());
            let m = (s + e) / 2;
            let l = nodes.len();
            nodes.push(Node { lo: [0.0; 3], hi: [0.0; 3], a: 0, n: 0 });
            nodes.push(Node { lo: [0.0; 3], hi: [0.0; 3], a: 0, n: 0 });
            nodes[ni].a = l as u32;
            nodes[ni].n = 0;
            stack.push((l, s, m));
            stack.push((l + 1, m, e));
        }
        let mut v0 = Vec::with_capacity(n);
        let mut e1 = Vec::with_capacity(n);
        let mut e2 = Vec::with_capacity(n);
        let mut front = Vec::with_capacity(n);
        for &i in &order {
            let t = sc.tris[i as usize];
            let (a, b, c) = (sc.pos[t[0] as usize], sc.pos[t[1] as usize], sc.pos[t[2] as usize]);
            v0.push(a);
            e1.push(sub(b, a));
            e2.push(sub(c, a));
            let g = cross(sub(b, a), sub(c, a));
            let vn = if sc.nrm.len() == sc.pos.len() {
                let (na, nb, nc) = (sc.nrm[t[0] as usize], sc.nrm[t[1] as usize], sc.nrm[t[2] as usize]);
                [na[0] + nb[0] + nc[0], na[1] + nb[1] + nc[1], na[2] + nb[2] + nc[2]]
            } else { g };
            front.push(if dot(g, vn) < 0.0 { [-g[0], -g[1], -g[2]] } else { g });
        }
        Bvh { nodes, order, v0, e1, e2, cull_back: false, min_t: 1e-5, front }
    }

    #[inline]
    fn box_hit(n: &Node, o: V3, inv: V3, tmax: f32) -> bool {
        let mut t0 = 0.0f32;
        let mut t1 = tmax;
        for k in 0..3 {
            let a = (n.lo[k] - o[k]) * inv[k];
            let b = (n.hi[k] - o[k]) * inv[k];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            if t0 > t1 {
                return false;
            }
        }
        true
    }

    /// Closest hit along `o + t d`, `t in (0, tmax)`; `skip` = a triangle the ray must ignore (its origin surface).
    pub fn closest(&self, o: V3, d: V3, tmax: f32, mut skip: impl FnMut(u32) -> bool) -> Option<Hit> {
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut best: Option<Hit> = None;
        let mut tm = tmax;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !Self::box_hit(node, o, inv, tm) {
                continue;
            }
            if node.n == 0 {
                stack[sp] = node.a;
                stack[sp + 1] = node.a + 1;
                sp += 2;
            } else {
                for s in node.a..node.a + node.n {
                    let s = s as usize;
                    let p = cross(d, self.e2[s]);
                    let det = dot(self.e1[s], p);
                    if det.abs() < 1e-14 {
                        continue;
                    }
                    let id = 1.0 / det;
                    let tv = sub(o, self.v0[s]);
                    let u = dot(tv, p) * id;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = cross(tv, self.e1[s]);
                    let v = dot(d, q) * id;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = dot(self.e2[s], q) * id;
                    if self.cull_back && dot(d, self.front[s]) > 0.0 {
                        continue;
                    }
                    if t > self.min_t && t < tm && !skip(self.order[s]) {
                        tm = t;
                        best = Some(Hit { t, tri: self.order[s], u, v });
                    }
                }
            }
        }
        best
    }

    /// Transmittance of a shadow ray (1 = open). Opaque triangles block; transmissive materials multiply by `T`.
    pub fn transmittance(&self, sc: &LmScene, o: V3, d: V3, tmax: f32, origin_tri: u32) -> V3 {
        let mut t = [1.0f32; 3];
        let mut o = o;
        let mut left = tmax;
        for _ in 0..8 {
            match self.closest(o, d, left, |i| i == origin_tri) {
                None => return t,
                Some(h) => {
                    let m = &sc.mats[sc.tri_mat[h.tri as usize] as usize];
                    match m.transmit {
                        None => return [0.0; 3],
                        Some(tt) => {
                            for k in 0..3 {
                                t[k] *= tt[k];
                            }
                            o = [o[0] + d[0] * (h.t + 1e-4), o[1] + d[1] * (h.t + 1e-4), o[2] + d[2] * (h.t + 1e-4)];
                            left -= h.t + 1e-4;
                            if left <= 0.0 {
                                return t;
                            }
                        }
                    }
                }
            }
        }
        t
    }
}

// ---------------------------------------------------------------------------------------------
// Conventions, options
// ---------------------------------------------------------------------------------------------

/// How the stored sun-visibility byte `DM.g` relates to the geometric unoccluded fraction `f` (07 s4.3 [U]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VisCurve {
    Linear,
    Sqrt,
}

/// How `K` (`Lbsp+0x18`) is derived from the baked colours (04 s1.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KMode {
    /// `min(64, max texel max(|dom|, |fill|))`, Euclidean RGB norm (PROVEN structure).
    Euclid,
    /// saboteur: max channel instead of the Euclidean norm.
    MaxChannel,
}

/// Every radiometric convention of 07 s3 as a switch. `Conv::tool()` is the Tool; each other value is a saboteur.
#[derive(Clone, Debug)]
pub struct Conv {
    /// C4: the sun is analytic (excluded from the texel SH). `false` puts it back (a non-`analytical` farm).
    pub sun_analytic: bool,
    /// C3: a record contributes only if `N.L > 0`.
    pub hemisphere_clip: bool,
    /// C5: no cosine in the SH. `true` = saboteur (multiplies `N.L` in).
    pub sh_cosine: bool,
    /// C7/C8: override of the 1st-bounce scalers (None = the sky's own).
    pub sun_1st: Option<f32>,
    pub sky_1st: Option<f32>,
    /// C9: photon-transport albedo clamp (max channel).
    pub albedo_clamp: f32,
    /// C13: ambient floor (`hacky ambient min luminance`).
    pub ambient_floor: f32,
    /// photon-chain gain `g` (07 s5, s11 [U]): `L_exit = rho D + g * L_photon`.
    pub indirect_gain: f32,
    /// number of bounces in the photon chain (<= 8, C9).
    pub bounces: u32,
    pub vis_curve: VisCurve,
    pub k_mode: KMode,
}

impl Conv {
    pub fn tool() -> Conv {
        Conv {
            sun_analytic: true,
            hemisphere_clip: true,
            sh_cosine: false,
            sun_1st: None,
            sky_1st: None,
            albedo_clamp: 0.8,
            ambient_floor: 0.0,
            indirect_gain: 1.0 / std::f32::consts::PI,
            bounces: 8,
            vis_curve: VisCurve::Linear, // PROVEN on the shipped box (10-lightmap-parity.md s3): the byte IS the linear unoccluded fraction
            k_mode: KMode::Euclid,
        }
    }
}

/// Quality knobs (the Tool's presets are `Quality::preset`; anything above them is allowed and reported as "beyond the Tool").
#[derive(Clone, Debug)]
pub struct Quality {
    /// per-axis super-sampling of a texel (`LMgS +0x34`): n x n fragments.
    pub ss: usize,
    /// sun rays per fragment = clamp(ceil(omega * sun_rays_per_sr), sun_min, sun_max)
    pub sun_rays_per_sr: f32,
    pub sun_min: usize,
    pub sun_max: usize,
    /// hemisphere gather rays per fragment for the indirect pass (0 = no indirect).
    pub gather_rays: usize,
}

impl Quality {
    /// 07 s3.1: direct_only / low / medium / high (sky rays are record-deterministic, see C2).
    pub fn preset(name: &str) -> Option<Quality> {
        Some(match name {
            "direct_only" => Quality { ss: 1, sun_rays_per_sr: 100.0, sun_min: 4, sun_max: 16, gather_rays: 0 },
            "draft" => Quality { ss: 1, sun_rays_per_sr: 100.0, sun_min: 4, sun_max: 8, gather_rays: 126 },
            "low" => Quality { ss: 1, sun_rays_per_sr: 100.0, sun_min: 4, sun_max: 16, gather_rays: 126 },
            "medium" => Quality { ss: 2, sun_rays_per_sr: 400.0, sun_min: 8, sun_max: 32, gather_rays: 256 },
            "high" => Quality { ss: 3, sun_rays_per_sr: 16000.0, sun_min: 32, sun_max: 512, gather_rays: 512 },
            _ => return None,
        })
    }
    pub fn sun_ray_count(&self, omega: f32) -> usize {
        ((omega * self.sun_rays_per_sr).ceil() as usize).clamp(self.sun_min, self.sun_max).max(1)
    }
}

// ---------------------------------------------------------------------------------------------
// G-buffer
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Frag {
    pub pos: V3,
    pub n: V3,
    pub tri: u32,
}

/// Fragments per atlas texel. `start[t]..start[t+1]` index `frags`.
pub struct Gbuf {
    pub w: usize,
    pub ss: usize,
    pub start: Vec<u32>,
    pub frags: Vec<Frag>,
}

impl Gbuf {
    pub fn texel_frags(&self, t: usize) -> &[Frag] { &self.frags[self.start[t] as usize..self.start[t + 1] as usize] }
    pub fn covered(&self, t: usize) -> bool { self.start[t + 1] > self.start[t] }
    pub fn covered_count(&self) -> usize { (0..self.w * self.w).filter(|&t| self.covered(t)).count() }
}

/// Rasterise the lightmap UV set into a `w x w` atlas with `ss x ss` fragments per texel. A fragment is a
/// sub-sample centre inside a triangle's UV footprint; texels with no fragment are uncovered.
/// `flip_v`: image row = (1 - v) * w instead of v * w.
pub fn rasterize(sc: &LmScene, w: usize, ss: usize, flip_v: bool) -> Gbuf {
    let sw = w * ss;
    let mut cell: Vec<Option<Frag>> = vec![None; sw * sw];
    for (ti, t) in sc.tris.iter().enumerate() {
        if !sc.mats[sc.tri_mat[ti] as usize].in_atlas {
            continue;
        }
        let pu = |i: usize| -> (f64, f64) {
            let uv = sc.uv[t[i] as usize];
            let v = if flip_v { 1.0 - uv[1] as f64 } else { uv[1] as f64 };
            (uv[0] as f64 * sw as f64, v * sw as f64)
        };
        let (a, b, c) = (pu(0), pu(1), pu(2));
        let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if area.abs() < 1e-12 {
            continue;
        }
        let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
        let x1 = (a.0.max(b.0).max(c.0).ceil() as usize).min(sw);
        let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
        let y1 = (a.1.max(b.1).max(c.1).ceil() as usize).min(sw);
        let (pa, pb, pc) = (sc.pos[t[0] as usize], sc.pos[t[1] as usize], sc.pos[t[2] as usize]);
        let (na, nb, nc) = (sc.nrm[t[0] as usize], sc.nrm[t[1] as usize], sc.nrm[t[2] as usize]);
        let eps = -1e-7;
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
                let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < eps || w1 < eps || w2 < eps {
                    continue;
                }
                let cl = &mut cell[y * sw + x];
                if cl.is_some() {
                    continue;
                }
                let (f0, f1, f2) = (w0 as f32, w1 as f32, w2 as f32);
                let pos = [pa[0] * f0 + pb[0] * f1 + pc[0] * f2, pa[1] * f0 + pb[1] * f1 + pc[1] * f2, pa[2] * f0 + pb[2] * f1 + pc[2] * f2];
                let n = norm([na[0] * f0 + nb[0] * f1 + nc[0] * f2, na[1] * f0 + nb[1] * f1 + nc[1] * f2, na[2] * f0 + nb[2] * f1 + nc[2] * f2]);
                *cl = Some(Frag { pos, n, tri: ti as u32 });
            }
        }
    }
    let mut start = Vec::with_capacity(w * w + 1);
    let mut frags = Vec::new();
    for ty in 0..w {
        for tx in 0..w {
            start.push(frags.len() as u32);
            for sy in 0..ss {
                for sx in 0..ss {
                    if let Some(f) = cell[(ty * ss + sy) * sw + tx * ss + sx] {
                        frags.push(f);
                    }
                }
            }
        }
    }
    start.push(frags.len() as u32);
    Gbuf { w, ss, start, frags }
}

// ---------------------------------------------------------------------------------------------
// Deterministic RNG + parallel helper
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng { Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03) }
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = self.0;
        let xs = (((x >> 18) ^ x) >> 27) as u32;
        xs.rotate_right((x >> 59) as u32)
    }
    pub fn f(&mut self) -> f32 { (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32 }
}

/// Run `f(i)` for `i in 0..n` on all cores, in chunks; results land in `out[i]`.
pub fn par_map<T: Send + Default + Clone>(n: usize, chunk: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); n];
    let next = AtomicUsize::new(0);
    let nt = std::thread::available_parallelism().map_or(4, |x| x.get()).min(32);
    let ptr = SendPtr(out.as_mut_ptr());
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| {
                let p = &ptr;
                loop {
                    let a = next.fetch_add(chunk, Ordering::Relaxed);
                    if a >= n {
                        break;
                    }
                    for i in a..(a + chunk).min(n) {
                        // SAFETY: every index is written by exactly one thread (disjoint chunks).
                        unsafe { *p.0.add(i) = f(i) };
                    }
                }
            });
        }
    });
    out
}
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

// ---------------------------------------------------------------------------------------------
// Generic (stli) lights: `faux_light_max` (07 s3 C5/C7, 10-lightmap-parity.md s5)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    Omni,
    Spot,
    Directional,
}

/// One baked generic light instance, already resolved through its definition. Colour is the Tool's
/// `rgb^2.2 * intensity` (`sub_14018E600`: `sub_140ADDDD0` gamma, `intensity` = def +0x14).
#[derive(Clone, Debug)]
pub struct LmLight {
    pub name: String,
    pub kind: LightKind,
    pub pos: V3,
    pub forward: V3,
    pub up: V3,
    /// radiance rgb = colour^2.2 * intensity
    pub rgb: V3,
    /// `invere squared falloff` flag (def flags bit 2): radiance * 1/max(d,0.0202)^2
    pub inv_sq: bool,
    /// `use near attenuation` (flags bit 0) and its lower bound (the Tool copies bounds[0] into BOTH near slots)
    pub near_on: bool,
    pub near: f32,
    pub far_start: f32,
    pub far_end: f32,
    /// instance `bounce light control` (C7 `ctl`)
    pub bounce_ctl: f32,
    /// instance `bungie light type`: 0 = default lightmap light (baked into the SH); 1 = uber (analytic iff the farm is analytical);
    /// 2,3,4 = analytic always (excluded from the SH, only their bounce is baked).
    pub light_type: u8,
    pub enabled: bool,
}

impl LmLight {
    /// Distance attenuation `a(d)` of `sub_14018E950` for an omni light: 0 below 1e-4; (with near) 0 below `near`,
    /// linear ramp up to the second near slot (equal to the first, so a step); quadratic far fade `(1 - (d-f0)/(f1-f0))^2`
    /// between `far_start` and `far_end`, 0 beyond.
    pub fn atten(&self, d: f32) -> f32 {
        if d < 1e-4 || (self.near_on && self.near > d) || d > self.far_end {
            return 0.0;
        }
        let mut a = 1.0;
        if d > self.far_start {
            let t = 1.0 - (d - self.far_start) / (self.far_end - self.far_start);
            a = t * t;
        }
        a
    }
    /// The Tool bakes this light into the texel SH (C4 analogue for lights).
    pub fn baked_in_sh(&self, farm_analytical: bool) -> bool {
        match self.light_type {
            0 => true,
            1 => !farm_analytical,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Direct pass
// ---------------------------------------------------------------------------------------------

/// Per-texel result of the direct pass (averaged over the texel's fragments, C6).
#[derive(Clone, Copy, Debug, Default)]
pub struct DirectTexel {
    /// SH of the non-analytic light, Tool basis, RGB x 9.
    pub sh: [[f32; 9]; 3],
    /// first-bounce source `D` (RGB), C7.
    pub d: V3,
    /// geometric sun-unoccluded fraction `f` (not yet through the vis curve).
    pub sun_vis: f32,
    /// solid-angle-weighted unoccluded fraction of the hemisphere-clipped sky records (1 = open sky).
    pub sky_open: f32,
    /// bit i = generic light i reaches this texel (hemisphere + attenuation + unoccluded) from at least one fragment
    pub light_mask: u32,
    pub covered: bool,
}

/// Stratified directions in the cone of half-angle `acos(1 - omega/(2 pi))` around `axis`; `n` samples.
fn sun_cone_dirs(axis: V3, omega: f32, n: usize, rng: &mut Rng) -> Vec<V3> {
    let cosmax = 1.0 - omega / (2.0 * std::f32::consts::PI);
    let up = if axis[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t = norm(cross(up, axis));
    let b = cross(axis, t);
    // concentric strata over the disc (area-uniform in the cone): rings x spokes via a golden-angle spiral + jitter
    let j = rng.f();
    (0..n)
        .map(|i| {
            let u = (i as f32 + 0.5 + (j - 0.5) * 0.0) / n as f32;
            let cz = 1.0 - u * (1.0 - cosmax);
            let r = (1.0 - cz * cz).max(0.0).sqrt();
            let ph = i as f32 * 2.3999632 + j * 6.2831853;
            let (s, c) = ph.sin_cos();
            [
                axis[0] * cz + (t[0] * c + b[0] * s) * r,
                axis[1] * cz + (t[1] * c + b[1] * s) * r,
                axis[2] * cz + (t[2] * c + b[2] * s) * r,
            ]
        })
        .collect()
}

const RAY_EPS: f32 = 2e-3;
const FAR: f32 = 1.0e5;

/// The Tool's direct illumination (`faux_task_direct_illumination`, 07 s7 pass 1) for every covered texel.
pub fn direct_pass(sc: &LmScene, bvh: &Bvh, gb: &Gbuf, lights: &SkyLights, glights: &[LmLight], conv: &Conv, q: &Quality) -> Vec<DirectTexel> {
    let sun_1st = conv.sun_1st.unwrap_or(lights.sun_1st);
    let sky_1st = conv.sky_1st.unwrap_or(lights.sky_1st);
    let sun_n = lights.sun.map(|s| q.sun_ray_count(s.omega)).unwrap_or(0);
    par_map(gb.w * gb.w, 64, |t| {
        let frags = gb.texel_frags(t);
        if frags.is_empty() {
            return DirectTexel::default();
        }
        let mut sh = [[0.0f64; 9]; 3];
        let mut d = [0.0f64; 3];
        let mut vis = 0.0f64;
        let mut light_mask = 0u32;
        let (mut open_num, mut open_den) = (0.0f64, 0.0f64);
        let mut rng = Rng::new(t as u64 + 1);
        for fr in frags {
            let m = &sc.mats[sc.tri_mat[fr.tri as usize] as usize];
            let o = [fr.pos[0] + fr.n[0] * RAY_EPS, fr.pos[1] + fr.n[1] * RAY_EPS, fr.pos[2] + fr.n[2] * RAY_EPS];
            // sky records: one deterministic ray per record (C2)
            for r in &lights.sky {
                let c = dot(fr.n, r.dir);
                if conv.hemisphere_clip && c <= 0.0 {
                    continue;
                }
                let tr = bvh.transmittance(sc, o, r.dir, FAR, fr.tri);
                open_den += r.omega as f64;
                open_num += r.omega as f64 * tr[0].max(tr[1]).max(tr[2]).min(1.0) as f64;
                if tr[0] + tr[1] + tr[2] <= 0.0 {
                    continue;
                }
                let y = basis([r.dir[0] as f64, r.dir[1] as f64, r.dir[2] as f64]);
                let cw = if conv.sh_cosine { c.max(0.0) as f64 } else { 1.0 };
                for ch in 0..3 {
                    let wgt = r.rgb[ch] as f64 * r.omega as f64 * tr[ch] as f64 * cw;
                    for k in 0..9 {
                        sh[ch][k] += wgt * y[k];
                    }
                }
                let wb = (m.absorb_normal as f64 * c.max(0.0) as f64 * r.omega as f64).clamp(0.0, 1.0);
                for ch in 0..3 {
                    d[ch] += wb * sky_1st as f64 * r.rgb[ch] as f64 * tr[ch] as f64;
                }
            }
            // sun: N cone rays, analytic visibility (C4)
            if let Some(s) = lights.sun {
                let c = dot(fr.n, s.dir);
                if !conv.hemisphere_clip || c > 0.0 {
                    let dirs = sun_cone_dirs(s.dir, s.omega, sun_n, &mut rng);
                    let mut vsum = 0.0f64;
                    let mut tsum = [0.0f64; 3];
                    for dd in &dirs {
                        let tr = bvh.transmittance(sc, o, *dd, FAR, fr.tri);
                        vsum += tr[0].max(tr[1]).max(tr[2]).min(1.0) as f64;
                        for ch in 0..3 {
                            tsum[ch] += tr[ch] as f64;
                        }
                        if !conv.sun_analytic {
                            let y = basis([dd[0] as f64, dd[1] as f64, dd[2] as f64]);
                            let cw = if conv.sh_cosine { dot(fr.n, *dd).max(0.0) as f64 } else { 1.0 };
                            for ch in 0..3 {
                                let wgt = s.rgb[ch] as f64 * (s.omega as f64 / sun_n as f64) * tr[ch] as f64 * cw;
                                for k in 0..9 {
                                    sh[ch][k] += wgt * y[k];
                                }
                            }
                        }
                    }
                    vis += vsum / sun_n as f64;
                    let wb = (m.absorb_analytic as f64 * c.max(0.0) as f64 * s.omega as f64).clamp(0.0, 1.0);
                    for ch in 0..3 {
                        d[ch] += wb * sun_1st as f64 * s.rgb[ch] as f64 * tsum[ch] / sun_n as f64;
                    }
                }
            }
            // generic lights (faux_light_max): radiance * a * T * Y(dir), hemisphere-clipped, no cosine; D gets the bounce
            for (li, l) in glights.iter().enumerate().filter(|(_, l)| l.enabled && l.kind == LightKind::Omni) {
                let lv = sub(l.pos, fr.pos);
                let dist = dot(lv, lv).sqrt();
                if dist < 1e-4 {
                    continue;
                }
                let dir = [lv[0] / dist, lv[1] / dist, lv[2] / dist];
                let c = dot(fr.n, dir);
                if conv.hemisphere_clip && c <= 0.0 {
                    continue;
                }
                let a = l.atten(dist);
                if a <= 0.0 {
                    continue;
                }
                let tr = bvh.transmittance(sc, o, dir, (dist - RAY_EPS).max(0.0), fr.tri);
                if tr[0] + tr[1] + tr[2] <= 0.0 {
                    continue;
                }
                light_mask |= 1u32 << (li as u32 & 31);
                let fall = if l.inv_sq { 1.0 / (dist.max(0.0202) * dist.max(0.0202)) } else { 1.0 };
                let y = basis([dir[0] as f64, dir[1] as f64, dir[2] as f64]);
                let in_sh = l.baked_in_sh(conv.sun_analytic);
                for ch in 0..3 {
                    let rad = l.rgb[ch] as f64 * fall as f64 * a as f64 * tr[ch] as f64;
                    if in_sh {
                        for k in 0..9 {
                            sh[ch][k] += rad * y[k];
                        }
                    }
                    let wb = (m.absorb_normal as f64 * a as f64 * c.max(0.0) as f64).clamp(0.0, 1.0);
                    d[ch] += wb * l.bounce_ctl as f64 * l.rgb[ch] as f64 * fall as f64 * tr[ch] as f64;
                }
            }
        }
        let nf = frags.len() as f64;
        let mut out = DirectTexel { covered: true, ..Default::default() };
        let mut dd = [d[0] / (PI * nf), d[1] / (PI * nf), d[2] / (PI * nf)];
        // C13 ambient floor: a white light from the surface normal with weight (floor - lum)
        let lum = engine_gi::TOOL_LUMA[0] * dd[0] + engine_gi::TOOL_LUMA[1] * dd[1] + engine_gi::TOOL_LUMA[2] * dd[2];
        if (lum as f32) < conv.ambient_floor {
            let w = conv.ambient_floor as f64 - lum;
            let n = frags[0].n;
            let y = basis([n[0] as f64, n[1] as f64, n[2] as f64]);
            for ch in 0..3 {
                for k in 0..9 {
                    sh[ch][k] += w * nf * y[k];
                }
                dd[ch] += w / PI;
            }
        }
        for ch in 0..3 {
            for k in 0..9 {
                out.sh[ch][k] = (sh[ch][k] / nf) as f32;
            }
            out.d[ch] = dd[ch] as f32;
        }
        out.sun_vis = (vis / nf) as f32;
        out.light_mask = light_mask;
        out.sky_open = if open_den > 0.0 { (open_num / open_den) as f32 } else { 0.0 };
        out
    })
}

// ---------------------------------------------------------------------------------------------
// Indirect pass (the expected value of photon map + radiance estimate + final gather)
// ---------------------------------------------------------------------------------------------

/// Components of the gathered indirect SH, kept separate so the unresolved scalars can be fitted (07 rung C).
#[derive(Clone, Debug, Default)]
pub struct IndirectTexel {
    /// SH of the gather of the FIRST bounce exit radiance `rho * D` (C11, scaled by the 1st-bounce scalers via D).
    pub g1: [[f32; 9]; 3],
    /// SH of the gather of the photon chain (bounces >= 2 as seen from the texel), WITHOUT the gain `g`.
    pub g2: [[f32; 9]; 3],
}

/// Stratified uniform-hemisphere directions in the frame of `n`: equal-area (z = v), M = nu x nv strata.
fn hemi_dirs(n: V3, m: usize, rng: &mut Rng) -> Vec<V3> {
    let nu = ((m as f32 * 2.0).sqrt().round() as usize).max(1);
    let nv = (m / nu).max(1);
    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let tx = norm(cross(up, n));
    let ty = cross(n, tx);
    let mut out = Vec::with_capacity(nu * nv);
    for iv in 0..nv {
        for iu in 0..nu {
            let z = (iv as f32 + rng.f()) / nv as f32;
            let ph = (iu as f32 + rng.f()) / nu as f32 * 2.0 * std::f32::consts::PI;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let (s, c) = ph.sin_cos();
            out.push([
                tx[0] * r * c + ty[0] * r * s + n[0] * z,
                tx[1] * r * c + ty[1] * r * s + n[1] * z,
                tx[2] * r * c + ty[2] * r * s + n[2] * z,
            ]);
        }
    }
    out
}

/// `engine_gi::photon_albedo` with the clamp as a parameter (C9: 0.8).
pub fn photon_albedo_with(rho: V3, clamp: f32) -> V3 {
    let m = rho[0].max(rho[1]).max(rho[2]);
    if m <= clamp { rho } else { [rho[0] * clamp / m, rho[1] * clamp / m, rho[2] * clamp / m] }
}

fn tri_uv_texel(sc: &LmScene, h: &Hit, w: usize, flip_v: bool) -> usize {
    let t = sc.tris[h.tri as usize];
    let (a, b, c) = (sc.uv[t[0] as usize], sc.uv[t[1] as usize], sc.uv[t[2] as usize]);
    let w0 = 1.0 - h.u - h.v;
    let u = a[0] * w0 + b[0] * h.u + c[0] * h.v;
    let mut v = a[1] * w0 + b[1] * h.u + c[1] * h.v;
    if flip_v {
        v = 1.0 - v;
    }
    let x = ((u * w as f32) as isize).clamp(0, w as isize - 1) as usize;
    let y = ((v * w as f32) as isize).clamp(0, w as isize - 1) as usize;
    y * w + x
}

/// Indirect illumination: hemisphere gather of the first-bounce exit radiance (`g1`) and of the multi-bounce
/// photon chain (`g2`), both as SH of incident radiance (C12, 07 s5). Rays that leave the scene contribute 0
/// (the sky is in the direct SH). Uniform stratified hemisphere, `q.gather_rays` rays per fragment.
///
/// The photon chain is solved on the texel grid: `X_0 = rho * D`; `X_{k+1}(q) = rho'(q) * B[X_k](q)` with
/// `B[X](q) = (2/M) sum X(hit_i) cos_i` (uniform-hemisphere estimate of the cosine integral / pi) and `rho'` the
/// albedo clamped to `conv.albedo_clamp` (C9); `L_photon = sum_{k>=1} X_k` (up to `conv.bounces`).
pub fn indirect_pass(sc: &LmScene, bvh: &Bvh, gb: &Gbuf, direct: &[DirectTexel], conv: &Conv, q: &Quality, flip_v: bool) -> Vec<IndirectTexel> {
    let w = gb.w;
    let nt = w * w;
    let m = q.gather_rays;
    if m == 0 {
        return vec![IndirectTexel::default(); nt];
    }
    // 1. trace once: per fragment, M rays -> (hit texel or u32::MAX, cos at the origin, direction index)
    struct Rays {
        hit: Vec<u32>,
        cosv: Vec<f32>,
    }
    let nfrag = gb.frags.len();
    let per = {
        // the stratified count is nu*nv which can differ from m; use the generator's own count
        let probe = hemi_dirs([0.0, 0.0, 1.0], m, &mut Rng::new(1));
        probe.len()
    };
    let frag_texel: Vec<u32> = {
        let mut v = vec![0u32; nfrag];
        for t in 0..nt {
            for i in gb.start[t]..gb.start[t + 1] {
                v[i as usize] = t as u32;
            }
        }
        v
    };
    let rays_per_frag: Vec<(Vec<u32>, Vec<f32>)> = par_map(nfrag, 16, |fi| {
        let fr = &gb.frags[fi];
        let mut rng = Rng::new(fi as u64 * 7919 + 13);
        let dirs = hemi_dirs(fr.n, m, &mut rng);
        let o = [fr.pos[0] + fr.n[0] * RAY_EPS, fr.pos[1] + fr.n[1] * RAY_EPS, fr.pos[2] + fr.n[2] * RAY_EPS];
        let mut hit = Vec::with_capacity(dirs.len());
        let mut cs = Vec::with_capacity(dirs.len());
        for d in &dirs {
            cs.push(dot(fr.n, *d));
            match bvh.closest(o, *d, FAR, |i| i == fr.tri) {
                None => hit.push(u32::MAX),
                Some(h) => {
                    let mat = &sc.mats[sc.tri_mat[h.tri as usize] as usize];
                    if mat.transmit.is_some() || !mat.in_atlas {
                        hit.push(u32::MAX); // glass / per-vertex parts carry no atlas exit radiance
                    } else {
                        hit.push(tri_uv_texel(sc, &h, w, flip_v) as u32);
                    }
                }
            }
        }
        (hit, cs)
    });
    let _ = per;
    let rays = Rays {
        hit: rays_per_frag.iter().flat_map(|r| r.0.iter().copied()).collect(),
        cosv: rays_per_frag.iter().flat_map(|r| r.1.iter().copied()).collect(),
    };
    let lens: Vec<usize> = rays_per_frag.iter().map(|r| r.0.len()).collect();
    let mut off = vec![0usize; nfrag + 1];
    for i in 0..nfrag {
        off[i + 1] = off[i] + lens[i];
    }
    drop(rays_per_frag);
    // per-texel albedo (from the first fragment's material) and clamped albedo
    let albedo: Vec<V3> = (0..nt)
        .map(|t| {
            if gb.covered(t) {
                sc.mats[sc.tri_mat[gb.texel_frags(t)[0].tri as usize] as usize].albedo
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let rho_c: Vec<V3> = albedo.iter().map(|a| photon_albedo_with(*a, conv.albedo_clamp)).collect();
    // 2. transport iteration on the texel grid
    // X0 = rho * D  (first bounce exit radiance); X_{k+1} = rho' * B[X_k]
    let x0: Vec<V3> = (0..nt).map(|t| [albedo[t][0] * direct[t].d[0], albedo[t][1] * direct[t].d[1], albedo[t][2] * direct[t].d[2]]).collect();
    // emissive materials add their own exit radiance (stli bounce handled by caller through D); keep X0 as is.
    let gather = |x: &Vec<V3>, fi: usize| -> V3 {
        // B[X](frag) = (2/M) sum X(hit) cos
        let mut a = [0.0f64; 3];
        for j in off[fi]..off[fi + 1] {
            let h = rays.hit[j];
            if h != u32::MAX {
                let c = rays.cosv[j] as f64;
                for ch in 0..3 {
                    a[ch] += x[h as usize][ch] as f64 * c;
                }
            }
        }
        let k = 2.0 / (off[fi + 1] - off[fi]) as f64;
        [(a[0] * k) as f32, (a[1] * k) as f32, (a[2] * k) as f32]
    };
    let mut xs: Vec<Vec<V3>> = vec![x0.clone()];
    for _ in 1..=conv.bounces.min(8) {
        let prev = xs.last().unwrap();
        let tex_b: Vec<V3> = par_map(nt, 64, |t| {
            if !gb.covered(t) {
                return [0.0; 3];
            }
            let mut acc = [0.0f32; 3];
            let n = (gb.start[t + 1] - gb.start[t]) as f32;
            for fi in gb.start[t]..gb.start[t + 1] {
                let b = gather(prev, fi as usize);
                for ch in 0..3 {
                    acc[ch] += b[ch] / n;
                }
            }
            [rho_c[t][0] * acc[0], rho_c[t][1] * acc[1], rho_c[t][2] * acc[2]]
        });
        xs.push(tex_b);
    }
    // L_photon = sum_{k>=1} X_k
    let lp: Vec<V3> = (0..nt)
        .map(|t| {
            let mut s = [0.0f32; 3];
            for x in xs.iter().skip(1) {
                for ch in 0..3 {
                    s[ch] += x[t][ch];
                }
            }
            s
        })
        .collect();
    // 3. final gather SH: SH[lm] = (2 pi / M) sum L(hit) Y(w)
    par_map(nt, 64, |t| {
        if !gb.covered(t) {
            return IndirectTexel::default();
        }
        let mut g1 = [[0.0f64; 9]; 3];
        let mut g2 = [[0.0f64; 9]; 3];
        let nf = (gb.start[t + 1] - gb.start[t]) as f64;
        for fi in gb.start[t] as usize..gb.start[t + 1] as usize {
            let fr = &gb.frags[fi];
            let mut rng = Rng::new(fi as u64 * 7919 + 13);
            let dirs = hemi_dirs(fr.n, m, &mut rng);
            let k = 2.0 * PI / dirs.len() as f64;
            for (i, d) in dirs.iter().enumerate() {
                let h = rays.hit[off[fi] + i];
                if h == u32::MAX {
                    continue;
                }
                let y = basis([d[0] as f64, d[1] as f64, d[2] as f64]);
                for ch in 0..3 {
                    let a1 = x0[h as usize][ch] as f64 * k;
                    let a2 = lp[h as usize][ch] as f64 * k;
                    for j in 0..9 {
                        g1[ch][j] += a1 * y[j];
                        g2[ch][j] += a2 * y[j];
                    }
                }
            }
        }
        let mut o = IndirectTexel::default();
        for ch in 0..3 {
            for j in 0..9 {
                o.g1[ch][j] = (g1[ch][j] / nf) as f32;
                o.g2[ch][j] = (g2[ch][j] / nf) as f32;
            }
        }
        let _ = frag_texel.len();
        o
    })
}

// ---------------------------------------------------------------------------------------------
// SH -> atlas texel, quantise, decode
// ---------------------------------------------------------------------------------------------

/// One decoded atlas texel (what the engine's `DecompressVMF` returns).
#[derive(Clone, Copy, Debug, Default)]
pub struct AtlasTexel {
    pub covered: bool,
    pub dom: [f32; 3],
    pub fill: [f32; 3],
    pub dir: [f32; 3],
    pub t: f32,
    /// stored sun visibility byte (DM.g) as 0..1
    pub vis: f32,
    pub code: f32,
}

pub fn total_sh(direct: &DirectTexel, ind: Option<&IndirectTexel>, conv: &Conv) -> [[f64; 9]; 3] {
    let mut sh = [[0.0f64; 9]; 3];
    for c in 0..3 {
        for k in 0..9 {
            sh[c][k] = direct.sh[c][k] as f64;
            if let Some(i) = ind {
                sh[c][k] += i.g1[c][k] as f64 + conv.indirect_gain as f64 * i.g2[c][k] as f64;
            }
        }
    }
    sh
}

pub fn stored_vis(f: f32, curve: VisCurve) -> f32 {
    match curve {
        VisCurve::Linear => f,
        VisCurve::Sqrt => f.max(0.0).sqrt(),
    }
}

/// Fit every covered texel. Returns the unquantised dual-vMF and the stored vis.
pub fn fit_texels(direct: &[DirectTexel], ind: Option<&[IndirectTexel]>, conv: &Conv) -> Vec<Option<(DualVmf, f32)>> {
    par_map(direct.len(), 256, |t| {
        if !direct[t].covered {
            return None;
        }
        let sh = total_sh(&direct[t], ind.map(|i| &i[t]), conv);
        Some((fit_sh_to_dualvmf(&sh), stored_vis(direct[t].sun_vis, conv.vis_curve)))
    })
}

/// `K` of the BSP (04 s1.5).
pub fn compute_k(fits: &[Option<(DualVmf, f32)>], mode: KMode) -> f32 {
    let mut mx = 0.0f64;
    for (f, _) in fits.iter().flatten() {
        let n = |c: [f64; 3]| match mode {
            KMode::Euclid => (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt(),
            KMode::MaxChannel => c[0].max(c[1]).max(c[2]),
        };
        mx = mx.max(n(f.dom)).max(n(f.fill));
    }
    (mx as f32).min(64.0).max(1e-15)
}

/// Quantise to the engine's byte format and decode again (the BC block step is not applied: 8-bit endpoints only).
/// Inverse of `DecompressVMF`: `code = -ln(norm/K)/6.238325`; `s0 = dom/(K f)` (with `s1 = 0.5`: `dom = (s0 + 2 s1 - 1) K f = s0 K f`);
/// `s2 = fill/(K f)`; `s_k.a = (d_k t)/2 + 1/2`.
pub fn quantize(fits: &[Option<(DualVmf, f32)>], k: f32) -> Vec<AtlasTexel> {
    fits.iter()
        .map(|o| {
            let Some((f, vis)) = o else { return AtlasTexel::default() };
            let nrm = |c: [f64; 3]| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            let mx = nrm(f.dom).max(nrm(f.fill)).max(1e-30);
            let code_f = (-(mx / k as f64).ln() / 6.238325).clamp(0.0, 1.0);
            let code = (code_f * 255.0).round() / 255.0;
            let sc = k as f64 * (-6.238325 * code).exp();
            let q8 = |x: f64| (x.clamp(0.0, 1.0) * 255.0).round() / 255.0;
            let mut dom = [0f32; 3];
            let mut fill = [0f32; 3];
            for c in 0..3 {
                dom[c] = (q8(f.dom[c] / sc) * sc) as f32;
                fill[c] = (q8(f.fill[c] / sc) * sc) as f32;
            }
            // direction * bandwidth through three 8-bit alpha channels
            let mut v = [0f64; 3];
            for c in 0..3 {
                v[c] = q8(f.dir[c] * f.t * 0.5 + 0.5) * 2.0 - 1.0;
            }
            let t = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let d = if t > 1e-6 { [v[0] / t, v[1] / t, v[2] / t] } else { [0.0, 0.0, 1.0] };
            AtlasTexel {
                covered: true,
                dom,
                fill,
                dir: [d[0] as f32, d[1] as f32, d[2] as f32],
                t: t.min(1.0) as f32,
                vis: (*vis * 255.0).round() / 255.0,
                code: code as f32,
            }
        })
        .collect()
}

/// Radiance integral `P` (luminance) of a decoded texel.
pub fn p_lum(t: &AtlasTexel) -> f64 {
    let l = engine_gi::TOOL_LUMA;
    (0..3).map(|c| l[c] * (t.dom[c] + t.fill[c]) as f64).sum()
}
pub fn p_rgb(t: &AtlasTexel) -> [f64; 3] {
    [(t.dom[0] + t.fill[0]) as f64, (t.dom[1] + t.fill[1]) as f64, (t.dom[2] + t.fill[2]) as f64]
}
pub fn share_lum(t: &AtlasTexel) -> f64 {
    let l = engine_gi::TOOL_LUMA;
    let dom: f64 = (0..3).map(|c| l[c] * t.dom[c] as f64).sum();
    dom / p_lum(t).max(1e-12)
}

// ---------------------------------------------------------------------------------------------
// Shipped atlas decoder (BC4 / BC1-in-DXT5 blocks)
// ---------------------------------------------------------------------------------------------

fn bc4(b: &[u8]) -> [f32; 16] {
    let (a0, a1) = (b[0] as f32, b[1] as f32);
    let mut pal = [0f32; 8];
    pal[0] = a0;
    pal[1] = a1;
    if a0 > a1 {
        for k in 1..7 {
            pal[1 + k] = ((7 - k) as f32 * a0 + k as f32 * a1) / 7.0;
        }
    } else {
        for k in 1..5 {
            pal[1 + k] = ((5 - k) as f32 * a0 + k as f32 * a1) / 5.0;
        }
        pal[6] = 0.0;
        pal[7] = 255.0;
    }
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= (b[2 + i] as u64) << (8 * i);
    }
    let mut out = [0f32; 16];
    for i in 0..16 {
        out[i] = pal[((bits >> (3 * i)) & 7) as usize] / 255.0;
    }
    out
}

fn bc1(b: &[u8]) -> [[f32; 3]; 16] {
    let c0 = b[0] as u32 | (b[1] as u32) << 8;
    let c1 = b[2] as u32 | (b[3] as u32) << 8;
    let rgb = |c: u32| [((c >> 11) & 31) as f32 * 255.0 / 31.0, ((c >> 5) & 63) as f32 * 255.0 / 63.0, (c & 31) as f32 * 255.0 / 31.0];
    let (p0, p1) = (rgb(c0), rgb(c1));
    let mut pal = [p0, p1, [0.0; 3], [0.0; 3]];
    for k in 0..3 {
        pal[2][k] = (2.0 * p0[k] + p1[k]) / 3.0;
        pal[3][k] = (p0[k] + 2.0 * p1[k]) / 3.0;
    }
    let bits = b[4] as u32 | (b[5] as u32) << 8 | (b[6] as u32) << 16 | (b[7] as u32) << 24;
    let mut out = [[0.0; 3]; 16];
    for i in 0..16 {
        let p = pal[((bits >> (2 * i)) & 3) as usize];
        out[i] = [p[0] / 255.0, p[1] / 255.0, p[2] / 255.0];
    }
    out
}

/// Mean of `f(rgb)` over mip 0 of a DXT1 (BC1) image, including the 3-colour mode (`c0 <= c1`). Used for the mean albedo of a texture.
pub fn dxt1_mean(data: &[u8], w: usize, h: usize, f: impl Fn(f32) -> f32) -> [f32; 3] {
    let mut acc = [0.0f64; 3];
    let n = (w / 4) * (h / 4);
    for b in data.chunks_exact(8).take(n) {
        let c0 = b[0] as u32 | (b[1] as u32) << 8;
        let c1 = b[2] as u32 | (b[3] as u32) << 8;
        let rgb = |c: u32| [((c >> 11) & 31) as f32 / 31.0, ((c >> 5) & 63) as f32 / 63.0, (c & 31) as f32 / 31.0];
        let (p0, p1) = (rgb(c0), rgb(c1));
        let mut pal = [p0, p1, [0.0; 3], [0.0; 3]];
        for k in 0..3 {
            if c0 > c1 {
                pal[2][k] = (2.0 * p0[k] + p1[k]) / 3.0;
                pal[3][k] = (p0[k] + 2.0 * p1[k]) / 3.0;
            } else {
                pal[2][k] = (p0[k] + p1[k]) / 2.0;
                pal[3][k] = 0.0;
            }
        }
        let bits = b[4] as u32 | (b[5] as u32) << 8 | (b[6] as u32) << 16 | (b[7] as u32) << 24;
        for i in 0..16 {
            let p = pal[((bits >> (2 * i)) & 3) as usize];
            for k in 0..3 {
                acc[k] += f(p[k]) as f64;
            }
        }
    }
    let cnt = (n * 16) as f64;
    [(acc[0] / cnt) as f32, (acc[1] / cnt) as f32, (acc[2] / cnt) as f32]
}

/// Decode the shipped dual-vMF atlas: `dm` = DXN (R = code, G = sun vis), `sdm` = 3 stacked DXT5 slices.
/// Engine law `DecompressVMF` (04 s1.4): `dom = (s0 + 2 s1 - 1) K 2^(-9c)`, `fill = s2 K 2^(-9c)`, `v = (s.a)*2-1`.
pub fn decode_atlas(dm: &[u8], sdm: &[u8], k: f32, w: usize) -> Vec<AtlasTexel> {
    let nb = w / 4;
    let mut code = vec![0f32; w * w];
    let mut vis = vec![0f32; w * w];
    for by in 0..nb {
        for bx in 0..nb {
            let blk = &dm[(by * nb + bx) * 16..][..16];
            let (r, g) = (bc4(&blk[..8]), bc4(&blk[8..]));
            for i in 0..16 {
                let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                code[y * w + x] = r[i];
                vis[y * w + x] = g[i];
            }
        }
    }
    let mut rgb = vec![vec![[0f32; 3]; w * w]; 3];
    let mut al = vec![vec![0f32; w * w]; 3];
    for s in 0..3 {
        let sl = &sdm[s * w * w..(s + 1) * w * w];
        for by in 0..nb {
            for bx in 0..nb {
                let blk = &sl[(by * nb + bx) * 16..][..16];
                let (a, c) = (bc4(&blk[..8]), bc1(&blk[8..]));
                for i in 0..16 {
                    let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                    rgb[s][y * w + x] = c[i];
                    al[s][y * w + x] = a[i];
                }
            }
        }
    }
    (0..w * w)
        .map(|i| {
            let v = [al[0][i] * 2.0 - 1.0, al[1][i] * 2.0 - 1.0, al[2][i] * 2.0 - 1.0];
            let t = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let d = if t > 1e-6 { [v[0] / t, v[1] / t, v[2] / t] } else { [0.0, 0.0, 1.0] };
            let f = (-9.0 * code[i]).exp2() * k;
            let mut dom = [0f32; 3];
            let mut fill = [0f32; 3];
            for c in 0..3 {
                dom[c] = (rgb[0][i][c] + 2.0 * rgb[1][i][c] - 1.0) * f;
                fill[c] = rgb[2][i][c] * f;
            }
            AtlasTexel { covered: code[i] < 0.97, dom, fill, dir: d, t: t.min(1.0), vis: vis[i], code: code[i] }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Comparison metrics (04 s4.3)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct Pct {
    pub p01: f64,
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
}

pub fn pct(v: &mut Vec<f64>) -> Pct {
    if v.is_empty() {
        return Pct::default();
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| v[(((v.len() - 1) as f64) * p).round() as usize];
    Pct { p01: q(0.01), p10: q(0.10), p50: q(0.5), p90: q(0.9), p99: q(0.99) }
}

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub n: usize,
    /// M1: log2(P_ours / P_ship) luminance
    pub m1_median: f64,
    pub m1_p10: f64,
    pub m1_p90: f64,
    pub m1_rms: f64,
    pub m1_median_abs: f64,
    /// M2: share within +-25 % / +-10 % / +-5 %
    pub m2_25: f64,
    pub m2_10: f64,
    pub m2_5: f64,
    /// per channel median of P_ours / P_ship
    pub p_ratio_rgb: [f64; 3],
    /// M3 dominant share |diff|
    pub share_diff_median: f64,
    pub share_diff_p90: f64,
    /// M4 log2(kappa ratio) median / p90 abs; bandwidth |dt| median/p90
    pub kappa_log2_median: f64,
    pub kappa_log2_p90abs: f64,
    pub dt_median: f64,
    pub dt_p90: f64,
    /// M5 direction: luminance-weighted mean dot, median dot, share > 0.995, > 0.9
    pub dir_dot_weighted: f64,
    pub dir_dot_median: f64,
    pub dir_dot_995: f64,
    pub dir_dot_90: f64,
    /// M6 vis: L1, and the share of texels with |dvis| < 0.03
    pub vis_l1: f64,
    pub vis_p90: f64,
    /// chroma angle deg median / p90
    pub chroma_deg_median: f64,
    pub chroma_deg_p90: f64,
    pub p_ours: Pct,
    pub p_ship: Pct,
    pub t_ours: Pct,
    pub t_ship: Pct,
    pub share_ours: Pct,
    pub share_ship: Pct,
}

/// Compare `ours` against `ship` over the texels selected by `mask`.
pub fn compare(ours: &[AtlasTexel], ship: &[AtlasTexel], mask: &[bool]) -> Metrics {
    let mut r = Vec::new();
    let mut sd = Vec::new();
    let mut kl = Vec::new();
    let mut dtv = Vec::new();
    let mut dd = Vec::new();
    let mut visd = Vec::new();
    let mut chroma = Vec::new();
    let mut pr: [Vec<f64>; 3] = Default::default();
    let (mut po, mut ps, mut to, mut ts, mut so, mut ss_) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut wsum, mut dsum) = (0.0f64, 0.0f64);
    let eps = 1e-4;
    for i in 0..ours.len() {
        if !mask[i] || !ours[i].covered || !ship[i].covered {
            continue;
        }
        let (a, b) = (&ours[i], &ship[i]);
        let (pa, pb) = (p_lum(a), p_lum(b));
        r.push(((pa + eps) / (pb + eps)).log2());
        let (ra, rb) = (p_rgb(a), p_rgb(b));
        for c in 0..3 {
            pr[c].push((ra[c] + eps) / (rb[c] + eps));
        }
        sd.push((share_lum(a) - share_lum(b)).abs());
        let (ka, kb) = (engine_gi::kappa_of_t(a.t as f64), engine_gi::kappa_of_t(b.t as f64));
        kl.push((ka / kb).log2());
        dtv.push((a.t - b.t).abs() as f64);
        let dt = (0..3).map(|c| (a.dir[c] * b.dir[c]) as f64).sum::<f64>();
        dd.push(dt);
        wsum += pb;
        dsum += dt * pb;
        visd.push((a.vis - b.vis).abs() as f64);
        let na = (ra[0] * ra[0] + ra[1] * ra[1] + ra[2] * ra[2]).sqrt();
        let nb = (rb[0] * rb[0] + rb[1] * rb[1] + rb[2] * rb[2]).sqrt();
        let cs = ((ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2]) / (na * nb).max(1e-12)).clamp(-1.0, 1.0);
        chroma.push(cs.acos().to_degrees());
        po.push(pa);
        ps.push(pb);
        to.push(a.t as f64);
        ts.push(b.t as f64);
        so.push(share_lum(a));
        ss_.push(share_lum(b));
    }
    let n = r.len();
    if n == 0 {
        return Metrics::default();
    }
    let rms = (r.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    let frac = |v: &Vec<f64>, f: &dyn Fn(f64) -> bool| v.iter().filter(|x| f(**x)).count() as f64 / n as f64;
    let ln = |x: f64| (x * std::f64::consts::LN_2).abs();
    let m2 = |tol: f64| r.iter().filter(|x| ln(**x) < (1.0 + tol).ln()).count() as f64 / n as f64;
    let mut rabs: Vec<f64> = r.iter().map(|x| x.abs()).collect();
    let mut kabs: Vec<f64> = kl.iter().map(|x| x.abs()).collect();
    let mut r2 = r.clone();
    let rp = pct(&mut r2);
    let mut prm = [0.0; 3];
    for c in 0..3 {
        prm[c] = pct(&mut pr[c]).p50;
    }
    Metrics {
        n,
        m1_median: rp.p50,
        m1_p10: rp.p10,
        m1_p90: rp.p90,
        m1_rms: rms,
        m1_median_abs: pct(&mut rabs).p50,
        m2_25: m2(0.25),
        m2_10: m2(0.10),
        m2_5: m2(0.05),
        p_ratio_rgb: prm,
        share_diff_median: pct(&mut sd.clone()).p50,
        share_diff_p90: pct(&mut sd).p90,
        kappa_log2_median: pct(&mut kl.clone()).p50,
        kappa_log2_p90abs: pct(&mut kabs).p90,
        dt_median: pct(&mut dtv.clone()).p50,
        dt_p90: pct(&mut dtv).p90,
        dir_dot_weighted: dsum / wsum.max(1e-12),
        dir_dot_median: pct(&mut dd.clone()).p50,
        dir_dot_995: frac(&dd, &|x| x > 0.995),
        dir_dot_90: frac(&dd, &|x| x > 0.9),
        vis_l1: visd.iter().sum::<f64>() / n as f64,
        vis_p90: pct(&mut visd).p90,
        chroma_deg_median: pct(&mut chroma.clone()).p50,
        chroma_deg_p90: pct(&mut chroma).p90,
        p_ours: pct(&mut po),
        p_ship: pct(&mut ps),
        t_ours: pct(&mut to),
        t_ship: pct(&mut ts),
        share_ours: pct(&mut so),
        share_ship: pct(&mut ss_),
    }
}

/// The Rung A tolerance (07 s9): bandwidth within 0.01, direction dot > 0.995, share within 0.03, `P` within 6 % per channel, vis L1 < 0.03.
/// Applied to MEDIANS over the compared population (the population is chosen by the caller). Returns the list of violated criteria.
pub fn rung_a_violations(m: &Metrics) -> Vec<String> {
    let mut v = Vec::new();
    if m.n == 0 {
        v.push("no texels compared".into());
        return v;
    }
    if m.dt_median > 0.01 {
        v.push(format!("median |dt| {:.4} > 0.01", m.dt_median));
    }
    if m.dir_dot_median < 0.995 {
        v.push(format!("median dir dot {:.4} < 0.995", m.dir_dot_median));
    }
    if m.share_diff_median > 0.03 {
        v.push(format!("median |dshare| {:.4} > 0.03", m.share_diff_median));
    }
    for c in 0..3 {
        if (m.p_ratio_rgb[c] - 1.0).abs() > 0.06 {
            v.push(format!("median P ratio ch{c} {:.4} off by > 6 %", m.p_ratio_rgb[c]));
        }
    }
    if m.vis_l1 > 0.03 {
        v.push(format!("vis L1 {:.4} > 0.03", m.vis_l1));
    }
    v
}

/// Helper: build [`SkyLights`] from raw records (the Tool takes the LAST record as the sun, C1).
pub fn sky_lights(records: Vec<SkyRecord>, sun_1st: f32, sky_1st: f32) -> SkyLights {
    SkyLights::from_records(records, true, sun_1st, sky_1st)
}
