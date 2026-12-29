//! #relight-proto  Reach BSP RELIGHT prototype, phase (a): export one stock map's lightmapped BSP from the
//! cache, re-bake its lightmap atlas OFFLINE on the CPU with the Tool-convention baker
//! (`hms_render::lightbake_exact`: sky light list SH, analytic sun visibility, hemisphere gather + texel-grid
//! multi-bounce, the engine's dual-vMF fit, 8-bit quantise) at the SHIPPED resolution (parity check) and at a
//! HIGHER resolution / quality, then render the same views three ways (shipped | ours at the shipped
//! resolution | ours high-res) with the engine's own atlas decode (`dual_vmf_diffuse` + analytic sun x vis^2).
//!
//! Research only: no GPU (Mesa llvmpipe only for the decoder seam), no window, nothing written outside
//! HMS_RELIGHT_OUT (default ~/.cache/reach-relight). Child module of `scene` (declared at the end of
//! scene.rs under cfg(test)) so it can reuse the loader's private mesh decode.
//!
//!   HMS_MCC_DIRS=<maps dir copy> HMS_RELIGHT_MAP=<stem> \
//!   cargo test --profile quick -p hms-app relight_proto -- --ignored --nocapture --test-threads=1
//!
//! Knobs: HMS_RELIGHT_SCALE (2), HMS_RELIGHT_W (explicit hi-res width), HMS_RELIGHT_SS (hi-res supersampling, 1),
//! HMS_RELIGHT_GATHER (hi-res gather rays, 256), HMS_RELIGHT_SUNMAX (hi-res sun rays max, 128),
//! HMS_RELIGHT_OCC=all|atlas (occluders: every BSP mesh or only the atlas-lit ones), HMS_RELIGHT_CAMS
//! ("x,y,z,yawDeg,pitchDeg;..."), HMS_RELIGHT_IMG ("WxH" per panel, 800x450), HMS_RELIGHT_SKIP_NATIVE=1.

use super::*;
use hms_render::engine_gi::SkyLights;
use hms_render::lightbake_exact as lx;
use std::path::PathBuf;
use std::time::Instant;

fn envs(k: &str, d: &str) -> String { std::env::var(k).unwrap_or_else(|_| d.to_string()) }
fn envn<T: std::str::FromStr>(k: &str, d: T) -> T { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

struct PMesh {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    uv2: Vec<[f32; 2]>,
    idx: Vec<u32>,
    atlas: bool,
    dm: (u32, u32),
    sdm: (u32, u32),
    w: u32,
    h: u32,
    hdr: f32,
    k: f32,
    albedo: [f32; 3],
    transmit: bool,
    sky: bool,
    name: String,
    emissive: Option<[f32; 3]>,
    blend: u32,
    glass: bool,
    shader: String,
    sbsp: u32,
    mat_index: i32,
}

/// Decoded atlas texel in the units the shader uses (dom/fill already x hdr*K*fIntensity).
#[derive(Clone, Copy, Default)]
struct Tx {
    ok: bool,
    dom: [f32; 3],
    fill: [f32; 3],
    /// direction * bandwidth (what the three alpha channels store)
    dt: [f32; 3],
    vis: f32,
}

fn from_atlas(a: &lx::AtlasTexel) -> Tx {
    Tx { ok: a.covered, dom: a.dom, fill: a.fill, dt: [a.dir[0] * a.t, a.dir[1] * a.t, a.dir[2] * a.t], vis: a.vis }
}

/// Dilate covered texels into uncovered neighbours (the Tool's atlas has gutters filled the same way), so bilinear
/// filtering at chart edges does not pull in black.
fn dilate(g: &mut Vec<Tx>, w: usize, iters: usize) {
    for _ in 0..iters {
        let src = g.clone();
        for y in 0..w {
            for x in 0..w {
                if src[y * w + x].ok { continue; }
                let mut acc = Tx::default();
                let mut n = 0.0f32;
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                    if xx < 0 || yy < 0 || xx >= w as i32 || yy >= w as i32 { continue; }
                    let s = &src[yy as usize * w + xx as usize];
                    if !s.ok { continue; }
                    for c in 0..3 { acc.dom[c] += s.dom[c]; acc.fill[c] += s.fill[c]; acc.dt[c] += s.dt[c]; }
                    acc.vis += s.vis;
                    n += 1.0;
                }
                if n > 0.0 {
                    for c in 0..3 { acc.dom[c] /= n; acc.fill[c] /= n; acc.dt[c] /= n; }
                    acc.vis /= n;
                    acc.ok = true;
                    g[y * w + x] = acc;
                }
            }
        }
    }
}

/// Edge-aware a-trous filter on the baked lobes (dom, fill, dir*t) of covered texels: 5x5 B3 kernel at steps 1, 2, 4,
/// weights cut by the texel normal (dot^16, 0 under 0.85) and by relative luminance. Sun visibility is left alone.
fn denoise(g: &mut Vec<Tx>, nrm: &[[f32; 3]], w: usize, sigma: f32) {
    let k = [1.0f32 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
    for step in [1i32, 2, 4] {
        let src = g.clone();
        let out: Vec<Tx> = lx::par_map(w * w, 1024, |t| {
            let c = src[t];
            if !c.ok { return c; }
            let (x, y) = ((t % w) as i32, (t / w) as i32);
            let nc = Vec3::from(nrm[t]);
            let lc = lum(c.dom) + lum(c.fill);
            let mut acc = Tx::default();
            let mut ws = 0.0f32;
            for j in 0..5 {
                for i in 0..5 {
                    let (xx, yy) = (x + (i as i32 - 2) * step, y + (j as i32 - 2) * step);
                    if xx < 0 || yy < 0 || xx >= w as i32 || yy >= w as i32 { continue; }
                    let u = yy as usize * w + xx as usize;
                    let s = &src[u];
                    if !s.ok { continue; }
                    let d = nc.dot(Vec3::from(nrm[u]));
                    if d < 0.85 { continue; }
                    let ls = lum(s.dom) + lum(s.fill);
                    let wl = (-(ls - lc).abs() / (sigma * (lc + ls) * 0.5 + 1e-4)).exp();
                    let wt = k[i] * k[j] * d.powi(16) * wl;
                    for q in 0..3 { acc.dom[q] += s.dom[q] * wt; acc.fill[q] += s.fill[q] * wt; acc.dt[q] += s.dt[q] * wt; }
                    ws += wt;
                }
            }
            if ws <= 1e-8 { return c; }
            for q in 0..3 { acc.dom[q] /= ws; acc.fill[q] /= ws; acc.dt[q] /= ws; }
            acc.vis = c.vis;
            acc.ok = true;
            acc
        });
        *g = out;
    }
}

/// Dead-texel fixup (the Tool's faux_farm_fixup_dead_pixel analogue): a covered texel far darker than its lit neighbours
/// (buried / degenerate fragment) takes their average; 3 passes close thin seams. Returns the number of texels replaced.
fn dead_fixup(src: &mut Vec<Tx>, w0: usize) -> usize {
    let pl = |t: &Tx| lum(t.dom) + 0.25 * lum(t.fill);
    let mut fixed = 0usize;
    for _ in 0..3 {
        let prev = src.clone();
        for y in 0..w0 { for x in 0..w0 {
            let t = y * w0 + x;
            let c = &prev[t];
            if !c.ok { continue; }
            let (mut acc, mut n, mut psum) = (Tx::default(), 0.0f32, 0.0f32);
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                if xx < 0 || yy < 0 || xx >= w0 as i32 || yy >= w0 as i32 { continue; }
                let q = &prev[yy as usize * w0 + xx as usize];
                if !q.ok || pl(q) <= 0.0 { continue; }
                for k in 0..3 { acc.dom[k] += q.dom[k]; acc.fill[k] += q.fill[k]; acc.dt[k] += q.dt[k]; }
                acc.vis += q.vis; n += 1.0; psum += pl(q);
            }
            if n < 3.0 || pl(c) >= 0.05 * psum / n { continue; }
            for k in 0..3 { acc.dom[k] /= n; acc.fill[k] /= n; acc.dt[k] /= n; }
            acc.vis /= n; acc.ok = true;
            src[t] = acc; fixed += 1;
        }}
    }
    fixed
}

/// Bilinear sample of a decoded atlas (the GPU filters the atlas textures bilinearly).
fn sample(g: &[Tx], w: usize, uv: [f32; 2]) -> Option<Tx> {
    let fx = uv[0] * w as f32 - 0.5;
    let fy = uv[1] * w as f32 - 0.5;
    let (x0, y0) = (fx.floor(), fy.floor());
    let (ax, ay) = (fx - x0, fy - y0);
    let mut acc = Tx::default();
    let mut ws = 0.0f32;
    for (dx, dy, wt) in [(0, 0, (1.0 - ax) * (1.0 - ay)), (1, 0, ax * (1.0 - ay)), (0, 1, (1.0 - ax) * ay), (1, 1, ax * ay)] {
        let x = (x0 as i32 + dx).clamp(0, w as i32 - 1) as usize;
        let y = (y0 as i32 + dy).clamp(0, w as i32 - 1) as usize;
        let s = &g[y * w + x];
        if !s.ok || wt <= 0.0 { continue; }
        for c in 0..3 { acc.dom[c] += s.dom[c] * wt; acc.fill[c] += s.fill[c] * wt; acc.dt[c] += s.dt[c] * wt; }
        acc.vis += s.vis * wt;
        ws += wt;
    }
    if ws <= 1e-6 { return None; }
    for c in 0..3 { acc.dom[c] /= ws; acc.fill[c] /= ws; acc.dt[c] /= ws; }
    acc.vis /= ws;
    acc.ok = true;
    Some(acc)
}

/// Lighting (radiance for albedo 1) the engine would compute for normal `n` from one decoded texel:
/// dual_vmf_diffuse (already / pi) + analytic sun * vis^2 * N.L / pi.
fn shade(t: &Tx, n: Vec3, sky: &SkyLights) -> [f32; 3] {
    let v = Vec3::from(t.dt);
    let bw = v.length();
    let dir = if bw > 1e-4 { v / bw } else { Vec3::Z };
    let mut e = crate::lightprobe::dual_vmf_diffuse(n, dir, t.dom, t.fill, bw.clamp(1e-3, 1.0));
    if let Some(s) = sky.sun {
        let es = sky.sun_irradiance();
        let ndl = n.dot(Vec3::from(s.dir)).max(0.0);
        let g = t.vis.clamp(0.0, 1.0);
        for c in 0..3 { e[c] += es[c] * ndl * g * g / std::f32::consts::PI; }
    }
    e
}

fn lum(c: [f32; 3]) -> f32 { 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] }

fn write_png(path: &std::path::Path, w: usize, h: usize, rgb: &[u8]) {
    let f = std::fs::File::create(path).expect("create png");
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(rgb).unwrap();
    eprintln!("wrote {}", path.display());
}

/// Engine PC tonemap: saturate(sqrt(x * exposure)).
fn tm(c: [f32; 3], expo: f32) -> [u8; 3] {
    let f = |v: f32| ((v * expo).max(0.0).sqrt().min(1.0) * 255.0 + 0.5) as u8;
    [f(c[0]), f(c[1]), f(c[2])]
}

struct Cam { eye: Vec3, fwd: Vec3, right: Vec3, up: Vec3, tan_half: f32 }
fn cam(eye: Vec3, yaw_deg: f32, pitch_deg: f32, hfov_deg: f32) -> Cam {
    let (y, p) = (yaw_deg.to_radians(), pitch_deg.to_radians());
    let fwd = Vec3::new(p.cos() * y.cos(), p.cos() * y.sin(), p.sin()).normalize();
    let right = fwd.cross(Vec3::Z).normalize_or_zero();
    let up = right.cross(fwd);
    Cam { eye, fwd, right, up, tan_half: (hfov_deg.to_radians() * 0.5).tan() }
}

struct Baked { w: usize, tex: Vec<Tx>, gb_n: Vec<[f32; 3]>, gb_tri: Vec<u32>, k: f32, secs: f64, covered: usize }


// ------------------------------------------------------------------------------------------------
// Tool-exact generic (stli) lights and emissive SURFACE lights (re-notes/hrek_re/19 s5-s7 + this session's decompile
// of tool.exe sub_140192420 / sub_140152A30 / sub_140192B30). Added into the same per-texel SH / bounce source D that
// lx::direct_pass produces (fragment-averaged; D / pi), so the gather, fit and quantise downstream are unchanged.
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GLight { kind: u16, circ: bool, pos: Vec3, ax: Vec3, ay: Vec3, az: Vec3, rgb: [f32; 3], inv_sq: bool, near_on: bool, near_start: f32,
    far_start: f32, far_end: f32, hot: f32, cut: f32, falloff_speed: f32, aspect: f32, ctl: f32 }

#[derive(Clone, Debug)]
struct SLight { tris: Vec<([Vec3; 3], Vec3)>, cdf: Vec<f32>, centroid: Vec3, radius: f32, rgb: [f32; 3], falloff: f32, cutoff: f32, focus: f32, ctl: f32, area: f32 }

#[derive(Default)]
struct Extra { g: Vec<GLight>, s: Vec<SLight>, surf_rate: f32, max_samples: usize }

fn glight_atten(l: &GLight, p: Vec3) -> f32 {
    let v = p - l.pos;
    let pl = Vec3::new(v.dot(l.ax), v.dot(l.ay), v.dot(l.az));
    let d = v.length();
    let axial = if l.kind == 0 { d } else { -pl.z };
    let radial = if l.kind == 2 { -pl.z } else { d };
    if radial < 1e-4 || (l.near_on && l.near_start > axial) || radial > l.far_end { return 0.0; }
    let mut a = 1.0f32;
    if radial > l.far_start { let t = (radial - l.far_start) / (l.far_end - l.far_start).max(1e-6); a = (1.0 - t) * (1.0 - t); }
    if a <= 0.0 { return 0.0; }
    let boxf = |x: f32, y: f32, hx: f32, cx: f32, hy: f32, cy: f32| -> f32 {
        if x > cx || y > cy { return 0.0; }
        let mut f = 1.0;
        if x > hx { f = 1.0 - (x - hx) / (cx - hx).max(1e-6); }
        if y > hy { f *= 1.0 - (y - hy) / (cy - hy).max(1e-6); }
        f
    };
    match (l.kind, l.circ) {
        (0, _) => a,
        (1, true) => {
            let th = (pl.normalize_or_zero().dot(Vec3::NEG_Z)).clamp(-1.0, 1.0).acos();
            if th < l.hot { a } else if th > l.cut { 0.0 } else {
                let t = 1.0 - (th.cos() - l.hot.cos()) / (l.cut.cos() - l.hot.cos());
                a * t.max(0.0).powf(l.falloff_speed.max(1e-3))
            }
        }
        (1, false) => {
            if pl.z >= -1e-4 { return 0.0; }
            let (tx, ty) = ((pl.x / pl.z).abs(), (pl.y / pl.z).abs());
            let (sx, sy) = (l.aspect.max(1e-4).sqrt(), (1.0 / l.aspect.max(1e-4)).sqrt());
            a * boxf(tx, ty, sx * l.hot.tan(), sx * l.cut.tan(), sy * l.hot.tan(), sy * l.cut.tan())
        }
        (2, true) => { let r = (pl.x * pl.x + pl.y * pl.y).sqrt(); if r > l.cut { 0.0 } else if r > l.hot { a * (1.0 - (r - l.hot) / (l.cut - l.hot).max(1e-6)) } else { a } }
        (2, false) => a * boxf(pl.x.abs(), pl.y.abs(), l.hot, l.cut, l.hot / l.aspect.max(1e-4), l.cut / l.aspect.max(1e-4)),
        _ => 0.0,
    }
}

/// Per texel (sh, d) to ADD to lx's DirectTexel.
static SDIAG: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
fn sd(i: usize) { SDIAG[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
fn extra_direct(scn: &lx::LmScene, bvh: &lx::Bvh, gb: &lx::Gbuf, ex: &Extra) -> Vec<([[f32; 9]; 3], [f32; 3])> {
    use hms_render::engine_gi::basis;
    const EPS: f32 = 2e-3;
    lx::par_map(gb.w * gb.w, 64, |t| {
        let frags = gb.texel_frags(t);
        let mut sh = [[0.0f64; 9]; 3];
        let mut d = [0.0f64; 3];
        if frags.is_empty() || (ex.g.is_empty() && ex.s.is_empty()) { return ([[0.0; 9]; 3], [0.0; 3]); }
        let mut rng = lx::Rng::new(t as u64 * 31 + 7);
        let mut add = |dir: Vec3, rad: [f32; 3], aw: f32, ndl: f32, ctl: f32, sh: &mut [[f64; 9]; 3], d: &mut [f64; 3]| {
            let y = basis([dir.x as f64, dir.y as f64, dir.z as f64]);
            let wb = (aw * ndl).clamp(0.0, 1.0) as f64;
            for c in 0..3 {
                let r = rad[c] as f64;
                for k in 0..9 { sh[c][k] += r * aw as f64 * y[k]; }
                d[c] += wb * ctl as f64 * r;
            }
        };
        for fr in frags {
            let p = Vec3::from(fr.pos);
            let n = Vec3::from(fr.n);
            let o = p + n * EPS;
            for l in &ex.g {
                // direction to the light: omni/spot -> the origin; directional -> its axis (+z, the light shines along -z)
                let (dir, dist) = if l.kind == 2 {
                    let dd = -(o - l.pos).dot(l.az);
                    (l.az, dd.max(0.0))
                } else { let v = l.pos - o; let dd = v.length(); (v / dd.max(1e-6), dd) };
                let ndl = n.dot(dir);
                if ndl <= 0.0 { continue; }
                let a = glight_atten(l, p);
                if a <= 0.0 { continue; }
                let tr = bvh.transmittance(scn, o.into(), dir.into(), (dist - EPS).max(0.0), fr.tri);
                if tr[0] + tr[1] + tr[2] <= 0.0 { continue; }
                let fall = if l.inv_sq { let x = if l.kind == 2 { 1.0 } else { dist.max(0.0202) }; 1.0 / (x * x) } else { 1.0 };
                add(dir, [l.rgb[0] * fall * tr[0], l.rgb[1] * fall * tr[1], l.rgb[2] * fall * tr[2]], a, ndl, l.ctl, &mut sh, &mut d);
            }
            for l in &ex.s {
                if l.cutoff <= (o - l.centroid).length() - l.radius { continue; }
                sd(0);
                let dc = (l.centroid - o).length().max(0.05);
                let omega = (l.area / (dc * dc)).min(2.0 * std::f32::consts::PI);
                let m = ((ex.surf_rate * omega).ceil() as usize).clamp(4, ex.max_samples.max(4));
                for _ in 0..m {
                    let r = rng.f() * l.cdf.last().copied().unwrap_or(1.0);
                    let ti = l.cdf.partition_point(|c| *c < r).min(l.tris.len() - 1);
                    let (tv, ne) = l.tris[ti];
                    let (mut u, mut v) = (rng.f(), rng.f());
                    if u + v > 1.0 { u = 1.0 - u; v = 1.0 - v; }
                    let q = tv[0] + (tv[1] - tv[0]) * u + (tv[2] - tv[0]) * v;
                    let vq = q - o;
                    let dist = vq.length();
                    if dist < 1e-4 { continue; }
                    let dir = vq / dist;
                    sd(1);
                    let ndl = n.dot(dir);
                    if ndl <= 0.0 { sd(2); continue; }
                    let cos_e = -dir.dot(ne);
                    if cos_e <= 0.0 { sd(3); continue; }
                    let a = if dist > l.cutoff { 0.0 } else if dist >= l.falloff { let x = (dist - l.cutoff) / (l.falloff - l.cutoff); x * x } else { 1.0 };
                    if a <= 0.0 { sd(4); continue; }
                    let f = if l.focus == 0.0 { 1.0 } else {
                        let tt = (cos_e.clamp(-1.0, 1.0).acos() / std::f32::consts::FRAC_PI_2).clamp(0.0, 1.0);
                        if l.focus < 0.5 { l.focus * -2.0 * tt + 2.0 * l.focus } else { let e = l.focus - 0.5; (1.0 - tt).max(0.0).powf(e * 6.0 + 1.0) * (e * 3.0 + 1.0) }
                    };
                    let tr = bvh.transmittance(scn, o.into(), dir.into(), (dist - 4e-3).max(0.0), fr.tri);
                    if tr[0] + tr[1] + tr[2] <= 0.0 { sd(5); continue; }
                    sd(6);
                    let w = cos_e / m as f32;
                    add(dir, [l.rgb[0] * f * tr[0], l.rgb[1] * f * tr[1], l.rgb[2] * f * tr[2]], a * w, ndl, l.ctl, &mut sh, &mut d);
                }
            }
        }
        let nf = frags.len() as f64;
        let mut o = ([[0.0f32; 9]; 3], [0.0f32; 3]);
        for c in 0..3 { for k in 0..9 { o.0[c][k] = (sh[c][k] / nf) as f32; } o.1[c] = (d[c] / (std::f64::consts::PI * nf)) as f32; }
        o
    })
}


// ------------------------------------------------------------------------------------------------
// Bounce from NON-atlas geometry (per-vertex / probe-lit instances): the Tool emits photons from every lit
// triangle; lx's texel-grid gather credits 0 to those hits. Vertex light cache: lx::direct_pass + extra lights on a
// synthetic G-buffer whose "texels" are the non-atlas vertices, then X0 = albedo * D interpolated at the hit.
// ------------------------------------------------------------------------------------------------

struct VCache { x0: Vec<[f32; 3]> } // per scene vertex (0 for atlas vertices)

fn vertex_cache(scn: &lx::LmScene, bvh: &lx::Bvh, sky: &SkyLights, ex: &Extra, conv: &lx::Conv, q: &lx::Quality) -> VCache {
    let t0 = Instant::now();
    let nv = scn.pos.len();
    let mut want = vec![u32::MAX; nv]; // vertex -> a triangle using it (non-atlas, opaque)
    for (ti, t) in scn.tris.iter().enumerate() {
        let m = &scn.mats[scn.tri_mat[ti] as usize];
        if m.in_atlas || m.transmit.is_some() { continue; }
        for &v in t { if want[v as usize] == u32::MAX { want[v as usize] = ti as u32; } }
    }
    let verts: Vec<usize> = (0..nv).filter(|&v| want[v] != u32::MAX).collect();
    let w = ((verts.len() as f64).sqrt().ceil() as usize).max(1);
    let mut start = Vec::with_capacity(w * w + 1);
    let mut frags = Vec::with_capacity(verts.len());
    for i in 0..w * w {
        start.push(frags.len() as u32);
        if let Some(&v) = verts.get(i) {
            let n = scn.nrm[v];
            frags.push(lx::Frag { pos: scn.pos[v], n, tri: want[v] });
        }
    }
    start.push(frags.len() as u32);
    let gb = lx::Gbuf { w, ss: 1, start, frags };
    let mut dir = lx::direct_pass(scn, bvh, &gb, sky, &[], conv, q);
    let xd = extra_direct(scn, bvh, &gb, ex);
    let mut x0 = vec![[0.0f32; 3]; nv];
    for (i, &v) in verts.iter().enumerate() {
        for c in 0..3 { dir[i].d[c] += xd[i].1[c]; }
        let al = scn.mats[scn.tri_mat[want[v] as usize] as usize].albedo;
        x0[v] = [al[0] * dir[i].d[0], al[1] * dir[i].d[1], al[2] * dir[i].d[2]];
    }
    eprintln!("vertex light cache: {} non-atlas vertices in {:.1} s", verts.len(), t0.elapsed().as_secs_f64());
    VCache { x0 }
}

fn hemi_dirs(n: Vec3, m: usize, rng: &mut lx::Rng) -> Vec<Vec3> {
    let nu = ((m as f32 * 2.0).sqrt().round() as usize).max(1);
    let nv = (m / nu).max(1);
    let up = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let tx = up.cross(n).normalize();
    let ty = n.cross(tx);
    let mut out = Vec::with_capacity(nu * nv);
    for iv in 0..nv { for iu in 0..nu {
        let z = (iv as f32 + rng.f()) / nv as f32;
        let ph = (iu as f32 + rng.f()) / nu as f32 * 2.0 * std::f32::consts::PI;
        let r = (1.0 - z * z).max(0.0).sqrt();
        out.push(tx * r * ph.cos() + ty * r * ph.sin() + n * z);
    }}
    out
}

/// lx::indirect_pass with non-atlas hits credited through the vertex cache (first bounce; they also feed the chain's
/// first gather). Same estimator otherwise: X0 = rho*D, X_{k+1} = rho' * (2/M) sum X_k cos, SH = (2pi/M) sum L Y.
fn my_indirect(scn: &lx::LmScene, tr: &Tracer, gb: &lx::Gbuf, direct: &[lx::DirectTexel], conv: &lx::Conv, m: usize, vc: Option<&VCache>) -> Vec<lx::IndirectTexel> {
    use hms_render::engine_gi::basis;
    const EPS: f32 = 2e-3;
    let w = gb.w; let nt = w * w;
    if m == 0 { return vec![lx::IndirectTexel::default(); nt]; }
    // per ray: hit texel (u32::MAX = none / non-atlas), the non-atlas exit radiance (rgb), cos at origin. Flat, chunked.
    let per = hemi_dirs(Vec3::Z, m, &mut lx::Rng::new(1)).len();
    let nfr = gb.frags.len();
    let mut hit = vec![u32::MAX; nfr * per];
    let mut cosv = vec![0.0f32; nfr * per];
    let mut ext = vec![[0.0f32; 3]; nfr * per];
    let off: Vec<usize> = (0..=nfr).map(|i| i * per).collect();
    let fchunk = (4usize << 20) / per.max(1);
    let mut f0 = 0usize;
    while f0 < nfr {
        let f1 = (f0 + fchunk).min(nfr);
        let rays: Vec<GRay> = lx::par_map(f1 - f0, 64, |k| {
            let fi = f0 + k; let fr = &gb.frags[fi];
            let mut rng = lx::Rng::new(fi as u64 * 7919 + 13);
            let n = Vec3::from(fr.n);
            let o = Vec3::from(fr.pos) + n * EPS;
            hemi_dirs(n, m, &mut rng).into_iter().map(|d| GRay { o: o.into(), tmax: 1.0e5, d: d.into(), skip: fr.tri }).collect::<Vec<_>>()
        }).into_iter().flatten().collect();
        let hits = tr.closest(&rays);
        let base = f0 * per;
        let res: Vec<(u32, f32, [f32; 3])> = lx::par_map(rays.len(), 4096, |j| {
            let fr = &gb.frags[f0 + j / per];
            let n = Vec3::from(fr.n);
            let d = Vec3::from(rays[j].d);
            let mut e = [0.0f32; 3]; let mut h_tex = u32::MAX;
            if let Some((_t, tri, hu, hv)) = hits[j] {
                let mat = &scn.mats[scn.tri_mat[tri as usize] as usize];
                let t = scn.tris[tri as usize];
                let w0b = 1.0 - hu - hv;
                if mat.transmit.is_none() && mat.in_atlas {
                    let (a, b, c) = (scn.uv[t[0] as usize], scn.uv[t[1] as usize], scn.uv[t[2] as usize]);
                    let u = a[0] * w0b + b[0] * hu + c[0] * hv; let v = a[1] * w0b + b[1] * hu + c[1] * hv;
                    let x = ((u * w as f32) as isize).clamp(0, w as isize - 1) as usize; let y = ((v * w as f32) as isize).clamp(0, w as isize - 1) as usize;
                    h_tex = (y * w + x) as u32;
                } else if mat.transmit.is_none() {
                    if let Some(vc) = vc { let (xa, xb, xc) = (vc.x0[t[0] as usize], vc.x0[t[1] as usize], vc.x0[t[2] as usize]);
                        for k in 0..3 { e[k] = xa[k] * w0b + xb[k] * hu + xc[k] * hv; } }
                }
            }
            (h_tex, n.dot(d), e)
        });
        for (j, (h, c, e)) in res.into_iter().enumerate() { hit[base + j] = h; cosv[base + j] = c; ext[base + j] = e; }
        f0 = f1;
    }
    let albedo: Vec<[f32; 3]> = (0..nt).map(|t| if gb.covered(t) { scn.mats[scn.tri_mat[gb.texel_frags(t)[0].tri as usize] as usize].albedo } else { [0.0; 3] }).collect();
    let rho_c: Vec<[f32; 3]> = albedo.iter().map(|a| lx::photon_albedo_with(*a, conv.albedo_clamp)).collect();
    let x0: Vec<[f32; 3]> = (0..nt).map(|t| [albedo[t][0] * direct[t].d[0], albedo[t][1] * direct[t].d[1], albedo[t][2] * direct[t].d[2]]).collect();
    // chain: B[X](frag) = (2/M) sum X(hit) cos ; non-atlas hits contribute their X0 to the FIRST chain step only
    let gather = |x: &Vec<[f32; 3]>, fi: usize, with_ext: bool| -> [f32; 3] {
        let mut a = [0.0f64; 3];
        for j in off[fi]..off[fi + 1] {
            let c = cosv[j] as f64;
            if hit[j] != u32::MAX { for k in 0..3 { a[k] += x[hit[j] as usize][k] as f64 * c; } }
            else if with_ext { for k in 0..3 { a[k] += ext[j][k] as f64 * c; } }
        }
        let kk = 2.0 / (off[fi + 1] - off[fi]).max(1) as f64;
        [(a[0] * kk) as f32, (a[1] * kk) as f32, (a[2] * kk) as f32]
    };
    let mut xs: Vec<Vec<[f32; 3]>> = vec![x0.clone()];
    for k in 1..=conv.bounces.min(8) {
        let prev = xs.last().unwrap();
        let tb: Vec<[f32; 3]> = lx::par_map(nt, 64, |t| {
            if !gb.covered(t) { return [0.0; 3]; }
            let mut acc = [0.0f32; 3];
            let n = (gb.start[t + 1] - gb.start[t]) as f32;
            for fi in gb.start[t]..gb.start[t + 1] { let b = gather(prev, fi as usize, k == 1); for c in 0..3 { acc[c] += b[c] / n; } }
            [rho_c[t][0] * acc[0], rho_c[t][1] * acc[1], rho_c[t][2] * acc[2]]
        });
        xs.push(tb);
    }
    let lp: Vec<[f32; 3]> = (0..nt).map(|t| { let mut s = [0.0f32; 3]; for x in xs.iter().skip(1) { for c in 0..3 { s[c] += x[t][c]; } } s }).collect();
    lx::par_map(nt, 64, |t| {
        if !gb.covered(t) { return lx::IndirectTexel::default(); }
        let mut g1 = [[0.0f64; 9]; 3]; let mut g2 = [[0.0f64; 9]; 3];
        let nf = (gb.start[t + 1] - gb.start[t]) as f64;
        for fi in gb.start[t] as usize..gb.start[t + 1] as usize {
            let fr = &gb.frags[fi];
            let mut rng = lx::Rng::new(fi as u64 * 7919 + 13);
            let dirs = hemi_dirs(Vec3::from(fr.n), m, &mut rng);
            let k = 2.0 * std::f64::consts::PI / dirs.len() as f64;
            for (i, d) in dirs.iter().enumerate() {
                let j = off[fi] + i;
                let (a1, a2): ([f64; 3], [f64; 3]) = if hit[j] != u32::MAX {
                    let h = hit[j] as usize;
                    ([x0[h][0] as f64, x0[h][1] as f64, x0[h][2] as f64], [lp[h][0] as f64, lp[h][1] as f64, lp[h][2] as f64])
                } else { ([ext[j][0] as f64, ext[j][1] as f64, ext[j][2] as f64], [0.0; 3]) };
                if a1 == [0.0; 3] && a2 == [0.0; 3] { continue; }
                let y = basis([d.x as f64, d.y as f64, d.z as f64]);
                for c in 0..3 { for q in 0..9 { g1[c][q] += a1[c] * k * y[q]; g2[c][q] += a2[c] * k * y[q]; } }
            }
        }
        let mut o = lx::IndirectTexel::default();
        for c in 0..3 { for q in 0..9 { o.g1[c][q] = (g1[c][q] / nf) as f32; o.g2[c][q] = (g2[c][q] / nf) as f32; } }
        o
    })
}


// ------------------------------------------------------------------------------------------------
// GPU ray service (wgpu compute; Vulkan on the 4090, or Mesa llvmpipe for CPU-side validation). Same occlusion rules
// as lx::Bvh (+ cull_back / min_t): closest hit, and any-hit visibility through transmissive triangles. Bounded loops (4096 node visits):
// 48-entry stack, at most 1<<16 node visits per ray; dispatches of <= 1M rays, each waited on.
// ------------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GRay { pub o: [f32; 3], pub tmax: f32, pub d: [f32; 3], pub skip: u32 }

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GTri { a: [f32; 3], flags: u32, b: [f32; 3], _pb: f32, c: [f32; 3], _pc: f32 }

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GParams { mode: u32, count: u32, cull_back: u32, min_t_bits: u32 }

const RAY_WGSL: &str = r#"
struct Node { lo: vec3<f32>, lf: u32, hi: vec3<f32>, count: u32 };
struct Tri { a: vec3<f32>, flags: u32, b: vec3<f32>, _pb: f32, c: vec3<f32>, _pc: f32 };
struct Ray { o: vec3<f32>, tmax: f32, d: vec3<f32>, skip: u32 };
struct P { mode: u32, count: u32, cull_back: u32, min_t_bits: u32 };
@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> rays: array<Ray>;
@group(0) @binding(3) var<storage, read_write> outb: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;

fn box_t(o: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, tmax: f32) -> bool {
    let t0 = (lo - o) * inv; let t1 = (hi - o) * inv;
    let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
    let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), tmax));
    return tn <= tf;
}
// (t, u, v) or t < 0
fn hit(o: vec3<f32>, d: vec3<f32>, i: u32, tmax: f32, min_t: f32) -> vec3<f32> {
    let tr = tris[i];
    let e1 = tr.b - tr.a; let e2 = tr.c - tr.a;
    let pv = cross(d, e2); let det = dot(e1, pv);
    if (abs(det) < 1e-14) { return vec3<f32>(-1.0, 0.0, 0.0); }
    let id = 1.0 / det; let tv = o - tr.a;
    let u = dot(tv, pv) * id;
    if (u < 0.0 || u > 1.0) { return vec3<f32>(-1.0, 0.0, 0.0); }
    let q = cross(tv, e1); let v = dot(d, q) * id;
    if (v < 0.0 || u + v > 1.0) { return vec3<f32>(-1.0, 0.0, 0.0); }
    let t = dot(e2, q) * id;
    if (p.cull_back != 0u) {
        var g = cross(e1, e2);
        if ((tr.flags & 2u) != 0u) { g = -g; }
        if (dot(d, g) > 0.0) { return vec3<f32>(-1.0, 0.0, 0.0); }
    }
    if (t > min_t && t < tmax) { return vec3<f32>(t, u, v); }
    return vec3<f32>(-1.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ri = gid.x;
    if (ri >= p.count) { return; }
    let r = rays[ri];
    let min_t = bitcast<f32>(p.min_t_bits);
    let inv = 1.0 / r.d;
    var stack: array<u32, 48>;
    var sp = 1; stack[0] = 0u;
    var best = r.tmax; var found = 0xffffffffu; var bu = 0.0; var bv = 0.0;
    var vis = 1.0;
    var visits = 0u;
    loop {
        if (sp == 0 || visits > 4096u) { break; }
        visits = visits + 1u;
        sp = sp - 1;
        let node = nodes[stack[sp]];
        if (!box_t(r.o, inv, node.lo, node.hi, best)) { continue; }
        if (node.count > 0u) {
            for (var k = 0u; k < node.count; k = k + 1u) {
                let ti = node.lf + k;
                if (ti == r.skip) { continue; }
                let h = hit(r.o, r.d, ti, best, min_t);
                if (h.x < 0.0) { continue; }
                if (p.mode == 0u) { best = h.x; found = ti; bu = h.y; bv = h.z; }
                else if ((tris[ti].flags & 1u) == 0u) { vis = 0.0; sp = 0; break; }
            }
        } else if (sp < 46) {
            stack[sp] = node.lf; sp = sp + 1;
            stack[sp] = node.lf + 1u; sp = sp + 1;
        }
    }
    if (p.mode == 0u) { outb[ri] = vec4<f32>(select(-1.0, best, found != 0xffffffffu), bitcast<f32>(found), bu, bv); }
    else { outb[ri] = vec4<f32>(vis, 0.0, 0.0, 0.0); }
}
"#;

pub(crate) struct RayGpu {
    device: wgpu::Device, queue: wgpu::Queue, pipeline: wgpu::ComputePipeline,
    nodes: wgpu::Buffer, tris: wgpu::Buffer,
    /// sorted triangle slot -> scene triangle, and back
    order: Vec<u32>, slot_of: Vec<u32>,
    pub cull_back: bool, pub min_t: f32, pub rays_traced: std::sync::atomic::AtomicU64, pub gpu_secs: std::sync::Mutex<f64>,
}

impl RayGpu {
    pub(crate) fn new(device: wgpu::Device, queue: wgpu::Queue, scn: &lx::LmScene, cull_back: bool, min_t: f32) -> RayGpu {
        let tris3: Vec<[Vec3; 3]> = scn.tris.iter().map(|t| [Vec3::from(scn.pos[t[0] as usize]), Vec3::from(scn.pos[t[1] as usize]), Vec3::from(scn.pos[t[2] as usize])]).collect();
        let bvh = crate::lightbake::GpuBvh::build(&tris3);
        let gt: Vec<GTri> = bvh.order.iter().map(|&oi| {
            let t = scn.tris[oi as usize];
            let (a, b, c) = (Vec3::from(scn.pos[t[0] as usize]), Vec3::from(scn.pos[t[1] as usize]), Vec3::from(scn.pos[t[2] as usize]));
            let g = (b - a).cross(c - a);
            let vn = Vec3::from(scn.nrm[t[0] as usize]) + Vec3::from(scn.nrm[t[1] as usize]) + Vec3::from(scn.nrm[t[2] as usize]);
            let m = &scn.mats[scn.tri_mat[oi as usize] as usize];
            let flags = (m.transmit.is_some() as u32) | (((g.dot(vn) < 0.0) as u32) << 1);
            GTri { a: a.into(), flags, b: b.into(), _pb: 0.0, c: c.into(), _pc: 0.0 }
        }).collect();
        use wgpu::util::DeviceExt;
        let nodes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rp-nodes"), contents: bytemuck::cast_slice(&bvh.nodes), usage: wgpu::BufferUsages::STORAGE });
        let tris = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rp-tris"), contents: bytemuck::cast_slice(&gt), usage: wgpu::BufferUsages::STORAGE });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rp-rays"), source: wgpu::ShaderSource::Wgsl(RAY_WGSL.into()) });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("rp-rays"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let mut slot_of = vec![0u32; bvh.order.len()];
        for (s, &o) in bvh.order.iter().enumerate() { slot_of[o as usize] = s as u32; }
        RayGpu { device, queue, pipeline, nodes, tris, order: bvh.order, slot_of, cull_back, min_t, rays_traced: Default::default(), gpu_secs: Default::default() }
    }

    fn run(&self, rays: &[GRay], mode: u32) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(rays.len());
        for chunk in rays.chunks(1 << 18) {
            let mut rr: Vec<GRay> = chunk.to_vec();
            for r in &mut rr { if r.skip != u32::MAX { r.skip = self.slot_of[r.skip as usize]; } }
            let rb = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rp-in"), contents: bytemuck::cast_slice(&rr), usage: wgpu::BufferUsages::STORAGE });
            let size = (rr.len() * 16) as u64;
            let ob = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("rp-out"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let pr = GParams { mode, count: rr.len() as u32, cull_back: self.cull_back as u32, min_t_bits: self.min_t.to_bits() };
            let pb = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rp-p"), contents: bytemuck::bytes_of(&pr), usage: wgpu::BufferUsages::UNIFORM });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pipeline.get_bind_group_layout(0), entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.nodes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.tris.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: rb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ob.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pb.as_entire_binding() },
            ] });
            let read = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("rp-read"), size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            let mut enc = self.device.create_command_encoder(&Default::default());
            { let mut cp = enc.begin_compute_pass(&Default::default()); cp.set_pipeline(&self.pipeline); cp.set_bind_group(0, &bg, &[]); cp.dispatch_workgroups(((rr.len() + 63) / 64) as u32, 1, 1); }
            enc.copy_buffer_to_buffer(&ob, 0, &read, 0, size);
            self.queue.submit(Some(enc.finish()));
            let slice = read.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            rx.recv().expect("map").expect("map ok");
            out.extend_from_slice(bytemuck::cast_slice::<u8, [f32; 4]>(&slice.get_mapped_range()));
            read.unmap();
        }
        self.rays_traced.fetch_add(rays.len() as u64, std::sync::atomic::Ordering::Relaxed);
        *self.gpu_secs.lock().unwrap() += t0.elapsed().as_secs_f64();
        out
    }
}

/// The two queries the passes need, on the CPU (lx::Bvh, the reference) or the GPU.
pub(crate) enum Tracer<'a> { Cpu(&'a lx::Bvh, &'a lx::LmScene), Gpu(&'a RayGpu) }
impl<'a> Tracer<'a> {
    /// closest hit (t, scene tri, u, v)
    fn closest(&self, rays: &[GRay]) -> Vec<Option<(f32, u32, f32, f32)>> {
        match self {
            Tracer::Cpu(b, _) => lx::par_map(rays.len(), 4096, |i| { let r = rays[i]; b.closest(r.o, r.d, r.tmax, |t| t == r.skip).map(|h| (h.t, h.tri, h.u, h.v)) }),
            Tracer::Gpu(g) => g.run(rays, 0).into_iter().map(|o| if o[0] < 0.0 { None } else { Some((o[0], g.order[o[1].to_bits() as usize], o[2], o[3])) }).collect(),
        }
    }
    /// visibility 0/1 (transmissive triangles pass; all tints in this scene are 1)
    fn visible(&self, rays: &[GRay]) -> Vec<f32> {
        match self {
            Tracer::Cpu(b, s) => lx::par_map(rays.len(), 4096, |i| { let r = rays[i]; let t = b.transmittance(s, r.o, r.d, r.tmax, r.skip); t[0].max(t[1]).max(t[2]).min(1.0) }),
            Tracer::Gpu(g) => g.run(rays, 1).into_iter().map(|o| o[0]).collect(),
        }
    }
}


fn sun_cone(axis: Vec3, omega: f32, n: usize, rng: &mut lx::Rng) -> Vec<Vec3> {
    let cosmax = 1.0 - omega / (2.0 * std::f32::consts::PI);
    let up = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t = up.cross(axis).normalize();
    let b = axis.cross(t);
    let j = rng.f();
    (0..n).map(|i| {
        let u = (i as f32 + 0.5) / n as f32;
        let cz = 1.0 - u * (1.0 - cosmax);
        let r = (1.0 - cz * cz).max(0.0).sqrt();
        let ph = i as f32 * 2.3999632 + j * 6.2831853;
        axis * cz + (t * ph.cos() + b * ph.sin()) * r
    }).collect()
}

/// lx::direct_pass (sky records + analytic sun + D), batched through a Tracer. Generic/surface lights: extra_direct.
fn my_direct(scn: &lx::LmScene, tr: &Tracer, gb: &lx::Gbuf, sky: &SkyLights, conv: &lx::Conv, q: &lx::Quality, portals: Option<&lx::Bvh>, sky_k: usize) -> Vec<lx::DirectTexel> {
    use hms_render::engine_gi::basis;
    const EPS: f32 = 2e-3;
    let sun_1st = conv.sun_1st.unwrap_or(sky.sun_1st) as f64;
    let sky_1st = conv.sky_1st.unwrap_or(sky.sky_1st) as f64;
    let sun_n = sky.sun.map(|s| q.sun_ray_count(s.omega)).unwrap_or(0);
    let sky_tmax: f32 = envn("HMS_RELIGHT_SKY_TMAX", 1.0e5f32);
    let ys: Vec<[f64; 9]> = sky.sky.iter().map(|r| basis([r.dir[0] as f64, r.dir[1] as f64, r.dir[2] as f64])).collect();
    let nt = gb.w * gb.w;
    let mut out = vec![lx::DirectTexel::default(); nt];
    let chunk = 16384usize;
    let mut t0 = 0usize;
    while t0 < nt {
        let t1 = (t0 + chunk).min(nt);
        // per texel: rays (sky records then sun cone per fragment) and the sun cone dirs
        let gen: Vec<(Vec<GRay>, Vec<u16>)> = lx::par_map(t1 - t0, 64, |k| {
            let t = t0 + k;
            let frags = gb.texel_frags(t);
            let mut rays = Vec::new(); let mut tag = Vec::new(); // tag: record index, or 0xFFFF = sun
            let mut rng = lx::Rng::new(t as u64 + 1);
            let mut srng = lx::Rng::new(t as u64 * 2654435761 + 5);
            for fr in frags {
                let n = Vec3::from(fr.n);
                let o = Vec3::from(fr.pos) + n * EPS;
                for (ri, r) in sky.sky.iter().enumerate() {
                    if conv.hemisphere_clip && n.dot(Vec3::from(r.dir)) <= 0.0 { continue; }
                    if sky_k <= 1 { rays.push(GRay { o: o.into(), tmax: sky_tmax, d: r.dir, skip: fr.tri }); tag.push(ri as u16); continue; }
                    // beyond the Tool: K stratified rays over the record's own cone (solid angle omega), each weighted 1/K
                    for d in sun_cone(Vec3::from(r.dir), r.omega, sky_k, &mut srng) {
                        let d = if n.dot(d) > 0.0 { d } else { Vec3::from(r.dir) };
                        rays.push(GRay { o: o.into(), tmax: sky_tmax, d: d.into(), skip: fr.tri }); tag.push(ri as u16);
                    }
                }
                if let Some(sn) = sky.sun {
                    let c = n.dot(Vec3::from(sn.dir));
                    if !conv.hemisphere_clip || c > 0.0 {
                        for d in sun_cone(Vec3::from(sn.dir), sn.omega, sun_n, &mut rng) { rays.push(GRay { o: o.into(), tmax: 1.0e5, d: d.into(), skip: fr.tri }); tag.push(0xFFFF); }
                    }
                }
                tag.push(0xFFFE); rays.push(GRay { o: o.into(), tmax: 0.0, d: [0.0, 0.0, 1.0], skip: u32::MAX }); // fragment separator (tmax 0: never hits)
            }
            (rays, tag)
        });
        let mut off = vec![0usize; gen.len() + 1];
        for i in 0..gen.len() { off[i + 1] = off[i] + gen[i].0.len(); }
        let mut all: Vec<GRay> = gen.iter().flat_map(|g| g.0.iter().copied()).collect();
        // sky portal rule: the ray must reach a +sky face; the occlusion test then only runs up to that face
        let mut dead = vec![false; all.len()];
        if let Some(pb) = portals {
            let tags: Vec<u16> = gen.iter().flat_map(|g| g.1.iter().copied()).collect();
            let hits: Vec<Option<f32>> = lx::par_map(all.len(), 4096, |i| if tags[i] == 0xFFFE { None } else { let r = all[i]; pb.closest(r.o, r.d, 1.0e5, |_| false).map(|h| h.t) });
            for i in 0..all.len() { if tags[i] == 0xFFFE { continue; } match hits[i] { Some(t) => all[i].tmax = all[i].tmax.min(t), None => dead[i] = true } }
        }
        let mut vis = tr.visible(&all);
        for i in 0..vis.len() { if dead[i] { vis[i] = 0.0; } }
        let res: Vec<lx::DirectTexel> = lx::par_map(t1 - t0, 64, |k| {
            let t = t0 + k;
            let frags = gb.texel_frags(t);
            if frags.is_empty() { return lx::DirectTexel::default(); }
            let (_, tags) = &gen[k];
            let mut sh = [[0.0f64; 9]; 3]; let mut d = [0.0f64; 3]; let mut sv = 0.0f64; let (mut on, mut od) = (0.0f64, 0.0f64);
            let mut fi = 0usize; let mut sun_vsum = 0.0f64; let mut sun_cnt = 0usize;
            for (j, &tg) in tags.iter().enumerate() {
                let v = vis[off[k] + j] as f64;
                let fr = &frags[fi.min(frags.len() - 1)];
                let n = Vec3::from(fr.n);
                let m = &scn.mats[scn.tri_mat[fr.tri as usize] as usize];
                match tg {
                    0xFFFE => {
                        if sun_cnt > 0 { if let Some(sn) = sky.sun { let c = n.dot(Vec3::from(sn.dir)).max(0.0) as f64;
                            sv += sun_vsum / sun_n as f64;
                            let wb = (m.absorb_analytic as f64 * c * sn.omega as f64).clamp(0.0, 1.0);
                            for ch in 0..3 { d[ch] += wb * sun_1st * sn.rgb[ch] as f64 * sun_vsum / sun_n as f64; } } }
                        sun_vsum = 0.0; sun_cnt = 0; fi += 1;
                    }
                    0xFFFF => { sun_vsum += v; sun_cnt += 1; }
                    ri => {
                        let r = &sky.sky[ri as usize];
                        let v = v / sky_k.max(1) as f64;
                        let c = n.dot(Vec3::from(r.dir)).max(0.0) as f64;
                        od += r.omega as f64; on += r.omega as f64 * v;
                        if v <= 0.0 { continue; }
                        let cw = if conv.sh_cosine { c } else { 1.0 };
                        for ch in 0..3 { let wgt = r.rgb[ch] as f64 * r.omega as f64 * v * cw; for q9 in 0..9 { sh[ch][q9] += wgt * ys[ri as usize][q9]; } }
                        let wb = (m.absorb_normal as f64 * c * r.omega as f64).clamp(0.0, 1.0);
                        for ch in 0..3 { d[ch] += wb * sky_1st * r.rgb[ch] as f64 * v; }
                    }
                }
            }
            let nf = frags.len() as f64;
            let mut o = lx::DirectTexel { covered: true, ..Default::default() };
            for ch in 0..3 { for q9 in 0..9 { o.sh[ch][q9] = (sh[ch][q9] / nf) as f32; } o.d[ch] = (d[ch] / (std::f64::consts::PI * nf)) as f32; }
            o.sun_vis = (sv / nf) as f32;
            o.sky_open = if od > 0.0 { (on / od) as f32 } else { 0.0 };
            o
        });
        out[t0..t1].clone_from_slice(&res);
        t0 = t1;
    }
    out
}

fn bake(name: &str, scn: &lx::LmScene, bvh: &lx::Bvh, tr: &Tracer, portals: Option<&lx::Bvh>, sky: &SkyLights, gl: &[lx::LmLight], ex: &Extra, vc: Option<&VCache>, w: usize, q: &lx::Quality, conv: &lx::Conv) -> Baked {
    let t0 = Instant::now();
    let gb = lx::rasterize(scn, w, q.ss, false);
    let covered = gb.covered_count();
    eprintln!("[{name}] raster {w}x{w} ss={} -> {} covered texels, {} fragments ({:.1} s)", q.ss, covered, gb.frags.len(), t0.elapsed().as_secs_f64());
    // indirect_pass keeps (hit u32, cos f32) per gather ray and briefly holds two copies: ~16 B/ray at peak
    let ray_gb = gb.frags.len() as f64 * q.gather_rays as f64 * 16.0 / 1.0e9;
    let dense_gb = (w * w) as f64 * 480.0 / 1.0e9;
    let limit: f64 = envn("HMS_RELIGHT_MAX_GB", 8.0f64);
    eprintln!("[{name}] memory estimate: gather rays {ray_gb:.1} GB + dense per-texel arrays {dense_gb:.1} GB (limit {limit} GB)");
    assert!(ray_gb + dense_gb <= limit, "[{name}] would need ~{:.1} GB: lower HMS_RELIGHT_GATHER / SS / scale or set HMS_RELIGHT_ROI", ray_gb + dense_gb);
    let t1 = Instant::now();
    let mut direct = if std::env::var("HMS_RELIGHT_LX_DIRECT").is_ok() { lx::direct_pass(scn, bvh, &gb, sky, gl, conv, q) } else { my_direct(scn, tr, &gb, sky, conv, q, portals, if name == "relit" { envn("HMS_RELIGHT_SKY_JITTER", 1usize) } else { 1 }) };
    let t1b = Instant::now();
    let xd = extra_direct(scn, bvh, &gb, ex);
    for (dt, (xs, xdd)) in direct.iter_mut().zip(xd.iter()) {
        if !dt.covered { continue; }
        for c in 0..3 { for k in 0..9 { dt.sh[c][k] += xs[c][k]; } dt.d[c] += xdd[c]; }
    }
    eprintln!("[{name}] extra lights pass ({} generic, {} surface) {:.1} s; surface sampler: in range {} samples {} | rejected N.L {} cos_e {} atten {} occluded {} | accepted {}", ex.g.len(), ex.s.len(), t1b.elapsed().as_secs_f64(),
        SDIAG[0].load(std::sync::atomic::Ordering::Relaxed), SDIAG[1].load(std::sync::atomic::Ordering::Relaxed), SDIAG[2].load(std::sync::atomic::Ordering::Relaxed), SDIAG[3].load(std::sync::atomic::Ordering::Relaxed), SDIAG[4].load(std::sync::atomic::Ordering::Relaxed), SDIAG[5].load(std::sync::atomic::Ordering::Relaxed), SDIAG[6].load(std::sync::atomic::Ordering::Relaxed));
    for l in ex.s.iter().take(0) { let _ = l; }
    eprintln!("[{name}] direct pass {:.1} s", t1.elapsed().as_secs_f64());
    let t2 = Instant::now();
    let ind = if q.gather_rays == 0 { None } else if std::env::var("HMS_RELIGHT_LX_INDIRECT").is_ok() { Some(lx::indirect_pass(scn, bvh, &gb, &direct, conv, q, false)) } else { Some(my_indirect(scn, tr, &gb, &direct, conv, q.gather_rays, vc)) };
    eprintln!("[{name}] indirect pass ({} gather rays, {} bounces) {:.1} s", q.gather_rays, conv.bounces, t2.elapsed().as_secs_f64());
    let t3 = Instant::now();
    let fits = lx::fit_texels(&direct, ind.as_deref(), conv);
    drop(ind);
    let k = lx::compute_k(&fits, conv.k_mode);
    let at = lx::quantize(&fits, k);
    eprintln!("[{name}] dual-vMF fit + quantise {:.1} s, K = {k:.3}", t3.elapsed().as_secs_f64());
    let gb_n: Vec<[f32; 3]> = (0..w * w).map(|t| if gb.covered(t) { gb.texel_frags(t)[0].n } else { [0.0; 3] }).collect();
    let gb_tri: Vec<u32> = (0..w * w).map(|t| if gb.covered(t) { gb.texel_frags(t)[0].tri } else { u32::MAX }).collect();
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("[{name}] TOTAL {secs:.1} s");
    if let Tracer::Gpu(g) = tr { eprintln!("[{name}] GPU ray service so far: {} rays, {:.1} s in dispatch+readback", g.rays_traced.load(std::sync::atomic::Ordering::Relaxed), *g.gpu_secs.lock().unwrap()); }
    Baked { w, tex: at.iter().map(from_atlas).collect(), gb_n, gb_tri, k, secs, covered }
}

#[test]
#[ignore = "reads a Reach map + minutes of CPU"]
fn relight_proto() {
    let stem = envs("HMS_RELIGHT_MAP", "cex_hangemhigh");
    let out = PathBuf::from(envs("HMS_RELIGHT_OUT", &format!("{}/.cache/reach-relight", std::env::var("HOME").unwrap_or_default())));
    std::fs::create_dir_all(&out).unwrap();
    let mut rep = String::new();
    macro_rules! say { ($($a:tt)*) => {{ let s = format!($($a)*); eprintln!("{s}"); rep.push_str(&s); rep.push('\n'); }} }
    let Some((_g, native, cache)) = crate::reach_actor::tests::open_reach_for(&stem) else { panic!("no Reach map {stem}") };
    let (device, queue) = crate::rtgi_engine_gates::test_device();
    let mut sc = SceneController::new_shared(native.clone());
    sc.attach_cache(cache);
    sc.scnr = native.find_scenario(cache).unwrap_or(0xFFFF_FFFF);
    let t_load = Instant::now();
    let sbsps = native.enumerate_sbsps(cache, sc.scnr, 64);
    for &sbsp in &sbsps {
        let b = native.bsp_brightness(cache, sbsp);
        sc.bsp_brightness.insert(sbsp, b);
        if b != 1.0 && sc.brightness == 1.0 { sc.brightness = b; }
    }
    // ---- 1. export: every BSP mesh (atlas-lit, per-vertex-lit, probe-lit), world space ----
    let atlas = std::sync::Mutex::new(std::collections::HashMap::new());
    let pvl = std::sync::Mutex::new(std::collections::HashMap::new());
    let cov = std::sync::Mutex::new(std::collections::HashMap::new());
    let mut meshes: Vec<PMesh> = Vec::new();
    let (mut n_water, mut n_dec) = (0usize, 0usize);
    for &sb in &sbsps {
        let Ok(b) = native.open_bsp(cache, sb) else { continue };
        let bright = sc.bsp_brightness.get(&sb).copied().filter(|v| v.is_finite() && *v > 0.001 && (*v - 1.0).abs() > 1e-4).unwrap_or(sc.brightness);
        for i in 0..native.bsp_mesh_count(b) {
            let Some(mut dec) = decode_bsp_mesh(&native, cache, b, sb, i, bright, &atlas, &pvl, None, &cov, &sc.probe, &device, &queue) else { continue };
            n_dec += 1;
            if dec.is_water { n_water += 1; continue; }
            let (w, h) = if dec.lm_gpu { native.find_bitmap(cache, dec.lm_dm_tag, dec.lm_dm_sub).map(|b| (b.width, b.height)).unwrap_or((0, 0)) } else { (0, 0) };
            let albedo_color = if dec.terrain.is_some() { [1.0; 3] } else {
                native.bsp_material_shader_constants(b, dec.material_index).and_then(|c| c.real("albedo_color"))
                    .filter(|v| v.iter().all(|x| x.is_finite())).map(|c| [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)]).unwrap_or([1.0; 3])
            };
            let shader_tag = native.bsp_material_shader_tag(b, dec.material_index).unwrap_or(0xFFFF_FFFF);
            let lsm = SceneController::lm_sample_mesh_for(&mut dec, albedo_color, shader_tag);
            let al = sc.material_albedo(&lsm);
            let asc: f32 = envn("HMS_RELIGHT_ALBEDO_SCALE", 1.0f32);
            let al = [al[0] * asc, al[1] * asc, al[2] * asc];
            let albedo = if al.iter().all(|v| v.is_finite()) && lum(al) > 1e-4 { [al[0].clamp(0.0, 1.0), al[1].clamp(0.0, 1.0), al[2].clamp(0.0, 1.0)] } else { [0.5; 3] };
            let name = native.tag_name(cache, dec.diffuse_tag).unwrap_or_default().to_ascii_lowercase().replace('/', "\\");
            let sky = name.contains("\\sky\\") || name.contains("\\sky_") || name.contains("skies\\") || name.contains("\\skybox");
            meshes.push(PMesh {
                pos: dec.verts.iter().map(|v| v.pos).collect(),
                nrm: dec.verts.iter().map(|v| v.normal).collect(),
                uv2: dec.verts.iter().map(|v| v.uv2).collect(),
                idx: dec.indices.clone(),
                atlas: dec.lm_gpu && w > 0 && w == h,
                dm: (dec.lm_dm_tag, dec.lm_dm_sub), sdm: (dec.lm_sdm_tag, dec.lm_sdm_sub), w, h,
                hdr: dec.lm_hdr, k: dec.lm_k, albedo,
                transmit: dec.is_glass_shader || matches!(dec.blend, 1 | 2 | 3 | 4 | 6),
                sky, name, emissive: dec.emissive_avg, sbsp: sb, mat_index: dec.material_index, blend: dec.blend, glass: dec.is_glass_shader, shader: native.tag_name(cache, shader_tag).unwrap_or_default().to_ascii_lowercase(),
            });
        }
        native.close_bsp(b);
    }
    let ntri = |m: &PMesh| m.idx.len() / 3;
    say!("map {stem}: {} BSP(s), {n_dec} meshes decoded ({n_water} water skipped) in {:.1} s", sbsps.len(), t_load.elapsed().as_secs_f64());
    say!("  atlas-lit meshes {} ({} tris) | other (per-vertex / probe / unlit) {} ({} tris) | sky-shell {} | transmissive {}",
        meshes.iter().filter(|m| m.atlas).count(), meshes.iter().filter(|m| m.atlas).map(ntri).sum::<usize>(),
        meshes.iter().filter(|m| !m.atlas).count(), meshes.iter().filter(|m| !m.atlas).map(ntri).sum::<usize>(),
        meshes.iter().filter(|m| m.sky).count(), meshes.iter().filter(|m| m.transmit).count());
    // HMS_RELIGHT_RTBSP=<file>: write the occluder soup for Cortex Infinity's real-time RT proof of concept
    // (mcc-music-mic notes/reach-realtime-rt.md) and stop. World units, world space, exactly what the loader
    // decoded: every non-sky, non-transmissive, non-water BSP mesh (clusters AND instances). Layout (LE):
    // "RTBSP1\0\0" | u32 version 1 | u32 flags (bit0 sun present) | f32 sun_dir[3] (TOWARD the sun) | f32 sun_cos_half_angle
    // | u32 nverts | u32 ntris | [u8; 32] map stem | f32 pos[nverts*3] | u32 idx[ntris*3]
    if let Ok(path) = std::env::var("HMS_RELIGHT_RTBSP") {
        let sky = sc.engine_sky_lights();
        let sun = sky.as_ref().and_then(|s| s.sun);
        let (mut pos, mut idx): (Vec<f32>, Vec<u32>) = (Vec::new(), Vec::new());
        for m in meshes.iter().filter(|m| !m.sky && !m.transmit) {
            let base = (pos.len() / 3) as u32;
            for p in &m.pos { pos.extend_from_slice(p); }
            for t in m.idx.chunks_exact(3) {
                if t.iter().any(|&i| i as usize >= m.pos.len()) { continue; }
                idx.extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }
        let mut b: Vec<u8> = Vec::with_capacity(64 + pos.len() * 4 + idx.len() * 4);
        b.extend_from_slice(b"RTBSP1\0\0");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(sun.is_some() as u32).to_le_bytes());
        let d = sun.map(|s| { let l = (s.dir[0] * s.dir[0] + s.dir[1] * s.dir[1] + s.dir[2] * s.dir[2]).sqrt().max(1e-6); [s.dir[0] / l, s.dir[1] / l, s.dir[2] / l] }).unwrap_or([0.0, 0.0, 1.0]);
        for v in d { b.extend_from_slice(&v.to_le_bytes()); }
        // solid angle Omega -> cone half angle: cos = 1 - Omega / 2pi
        let cos_half = sun.map(|s| 1.0 - s.omega / (2.0 * std::f32::consts::PI)).unwrap_or(1.0);
        b.extend_from_slice(&cos_half.to_le_bytes());
        b.extend_from_slice(&((pos.len() / 3) as u32).to_le_bytes());
        b.extend_from_slice(&((idx.len() / 3) as u32).to_le_bytes());
        let mut name = [0u8; 32];
        for (i, c) in stem.bytes().take(31).enumerate() { name[i] = c; }
        b.extend_from_slice(&name);
        for v in &pos { b.extend_from_slice(&v.to_le_bytes()); }
        for v in &idx { b.extend_from_slice(&v.to_le_bytes()); }
        std::fs::write(&path, &b).unwrap();
        say!("rtbsp: {} verts, {} tris, sun dir {:?} cos_half {:.6} -> {path} ({:.1} MB)", pos.len() / 3, idx.len() / 3, d, cos_half, b.len() as f64 / 1e6);
        std::fs::write(out.join(format!("{stem}_rtbsp.txt")), &rep).unwrap();
        return;
    }
    // atlases (one per BSP)
    let mut dms: Vec<((u32, u32), usize, u32, f32, f32)> = Vec::new();
    for m in meshes.iter().filter(|m| m.atlas) {
        match dms.iter_mut().find(|d| d.0 == m.dm) { Some(d) => d.1 += ntri(m), None => dms.push((m.dm, ntri(m), m.w, m.hdr, m.k)) }
    }
    dms.sort_by(|a, b| b.1.cmp(&a.1));
    for d in &dms { say!("  atlas DM {:#010x}/{}: {}x{} K={:.3} hdr={:.3}, {} tris", d.0 .0, d.0 .1, d.2, d.2, d.4, d.3, d.1); }
    let target = dms.first().expect("no atlas-lit geometry").clone();
    let (tdm, w0) = (target.0, target.2 as usize);
    let hk: Vec<(f32, f32)> = meshes.iter().filter(|m| m.atlas && m.dm == tdm).map(|m| (m.hdr, m.k)).collect();
    let (hdr0, k0) = hk[0];
    if hk.iter().any(|(h, k)| (h - hdr0).abs() > 1e-4 || (k - k0).abs() > 1e-4) { say!("  NOTE: hdr/K differ between meshes of the target atlas (first used)"); }
    let sdm0 = meshes.iter().find(|m| m.atlas && m.dm == tdm).unwrap().sdm;
    {
        let mut h: std::collections::BTreeMap<(u32, bool, bool), (usize, usize, f64)> = Default::default();
        for m in &meshes {
            let mut uva = 0.0f64;
            for t in m.idx.chunks_exact(3) { if t.iter().any(|&i| i as usize >= m.uv2.len()) { continue; }
                let (a, b, c) = (m.uv2[t[0] as usize], m.uv2[t[1] as usize], m.uv2[t[2] as usize]);
                uva += 0.5 * (((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) as f64).abs(); }
            let e = h.entry((m.blend, m.glass, m.atlas && m.dm == tdm)).or_default();
            e.0 += 1; e.1 += m.idx.len() / 3; if m.atlas && m.dm == tdm { e.2 += uva; }
        }
        for ((b, g, t), (n, tr, a)) in &h { say!("  blend {b} glass {g} target-atlas {t}: {n} meshes, {tr} tris, atlas share {:.1}%", 100.0 * a); }
    }
    {
        let mut by: std::collections::HashMap<String, (usize, [f32; 3])> = Default::default();
        for m in meshes.iter().filter(|m| m.atlas && m.dm == tdm) { let e = by.entry(m.name.rsplit('\\').next().unwrap_or("").to_string()).or_insert((0, m.albedo)); e.0 += m.idx.len() / 3; }
        let mut v: Vec<_> = by.into_iter().collect(); v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for (k, (n, a)) in v.iter().take(10) { say!("  albedo {k}: {n} tris, linear albedo ({:.3},{:.3},{:.3})", a[0], a[1], a[2]); }
    }
    if std::env::var("HMS_RELIGHT_SURVEY").is_ok() {
        let sky = sc.engine_sky_lights();
        say!("sky list: {:?} records, sun {:?}, scalers {:?}", sky.as_ref().map(|s| s.sky.len()), sky.as_ref().and_then(|s| s.sun.map(|r| r.dir)), sky.as_ref().map(|s| (s.sun_1st, s.sky_1st)));
        let st = sc.stli_lights();
        say!("stli lights: {} (omni bungie0/1: {}, spot/dir bungie0/1: {}, runtime-only: {})", st.len(),
            st.iter().filter(|l| l.bungie_type <= 1 && l.light_type == 0).count(), st.iter().filter(|l| l.bungie_type <= 1 && l.light_type != 0).count(), st.iter().filter(|l| l.bungie_type > 1).count());
        std::fs::write(out.join(format!("{stem}_survey.txt")), &rep).unwrap();
        return;
    }

    // ---- 2. the light list the Tool used ----
    let sky = sc.engine_sky_lights().expect("sky light list");
    say!("sky: {} sky records + sun {:?} (sun irradiance {:?}); 1st-bounce scalers sun {:.2} sky {:.2}",
        sky.sky.len(), sky.sun.map(|s| s.dir), sky.sun_irradiance(), sky.sun_1st, sky.sky_1st);
    let stli = sc.stli_lights();
    let mut gl: Vec<lx::LmLight> = Vec::new();
    let (mut n_spot, mut n_rt) = (0usize, 0usize);
    for (i, l) in stli.iter().enumerate() {
        if l.bungie_type > 1 { n_rt += 1; continue; }
        if l.light_type != 0 { n_spot += 1; continue; }
        gl.push(lx::LmLight {
            name: format!("stli{i}"), kind: lx::LightKind::Omni, pos: l.pos, forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0],
            rgb: l.color, inv_sq: l.flags & 4 != 0, near_on: l.flags & 1 != 0, near: l.near[0], far_start: l.far[0], far_end: l.far[1],
            bounce_ctl: l.bounce_control, light_type: l.bungie_type as u8, enabled: true,
        });
    }
    say!("stli lights: {} total, {} baked omni used, {} spot/directional NOT baked by this prototype, {} runtime-only (bungie type 2-4)", stli.len(), gl.len(), n_spot, n_rt);
    // ---- Tool-exact light list (replaces the omni-only lx path unless HMS_RELIGHT_LEGACY_STLI) ----
    let mut ex = Extra { surf_rate: envn("HMS_RELIGHT_SURF_RATE", 400.0f32), max_samples: envn("HMS_RELIGHT_SURF_MAX", 32usize), ..Default::default() };
    if std::env::var("HMS_RELIGHT_LEGACY_STLI").is_err() {
        gl.clear();
        let rd32 = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let rd16 = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let rdf = |b: &[u8], o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let gamma: f32 = envn("HMS_RELIGHT_LIGHT_GAMMA", 2.2f32);
        let rscale: f32 = envn("HMS_RELIGHT_LIGHT_RANGE_SCALE", 1.0f32);
        let mut kinds = [0usize; 3];
        for (_t, _name, hdr) in sc.stli_headers() {
            let (dc, dp, ic, ip) = (rd32(&hdr, 4), rd32(&hdr, 8), rd32(&hdr, 0x10), rd32(&hdr, 0x14));
            if dc == 0 || dc > 4096 || ic == 0 || ic > 16384 { continue; }
            let defs: Vec<Option<Vec<u8>>> = (0..dc).map(|i| sc.block_elem(dp, i, 80)).collect();
            for i in 0..ic {
                let Some(e) = sc.block_elem(ip, i, 132) else { continue };
                let bt = rd16(&e, 0x2c);
                if bt > 1 { continue; } // 2/3/4 analytic: direct not baked (bounce-only lights are rare; skipped)
                let Some(Some(d)) = defs.get(rd32(&e, 0) as usize) else { continue };
                let ty = rd16(d, 0);
                let flags = rd16(d, 2);
                let col = [rdf(d, 8), rdf(d, 0xc), rdf(d, 0x10)];
                let inten = rdf(d, 0x14);
                if !(inten > 0.0) { continue; }
                let half = if ty == 1 { 0.5 } else { 1.0 };
                let up = Vec3::new(rdf(&e, 0x20), rdf(&e, 0x24), rdf(&e, 0x28)).normalize_or_zero();
                let fwd = Vec3::new(rdf(&e, 0x14), rdf(&e, 0x18), rdf(&e, 0x1c)).normalize_or_zero();
                let az = up;
                let ax = (fwd - az * fwd.dot(az)).normalize_or_zero();
                let ay = az.cross(ax);
                kinds[(ty as usize).min(2)] += 1;
                ex.g.push(GLight {
                    kind: ty, circ: rd16(d, 4) != 0, pos: Vec3::new(rdf(&e, 8), rdf(&e, 0xc), rdf(&e, 0x10)), ax, ay, az,
                    rgb: [col[0].max(0.0).powf(gamma) * inten, col[1].max(0.0).powf(gamma) * inten, col[2].max(0.0).powf(gamma) * inten],
                    inv_sq: flags & 4 != 0, near_on: flags & 1 != 0, near_start: rdf(d, 0x24),
                    far_start: rdf(d, 0x2c) * rscale, far_end: rdf(d, 0x30) * rscale, hot: rdf(d, 0x18) * half, cut: rdf(d, 0x1c) * half,
                    falloff_speed: rdf(d, 0x20), aspect: rdf(d, 0x34), ctl: rdf(&e, 0x30),
                });
            }
        }
        // surface lights: sbsp geometry_material (44 B, block @ sbsp+0x144) +0x10 imported material index -> stli material info
        let minfo = sc.stli_material_info();
        let mut imported: std::collections::HashMap<(u32, i32), i32> = Default::default();
        let mut by_mat: std::collections::HashMap<i32, Vec<[Vec3; 3]>> = Default::default();
        for m in meshes.iter().filter(|m| !m.sky && m.mat_index >= 0) {
            let imp = *imported.entry((m.sbsp, m.mat_index)).or_insert_with(|| {
                let Some(h) = native.tag_meta(cache, m.sbsp, 0x144, 8) else { return -1 };
                let (cnt, ptr) = (rd32(&h, 0), rd32(&h, 4));
                if m.mat_index as u32 >= cnt { return -1; }
                sc.block_elem(ptr, m.mat_index as u32, 44).map(|b| rd32(&b, 0x10) as i32).unwrap_or(-1)
            });
            let Some(mi) = usize::try_from(imp).ok().and_then(|k| minfo.get(k)) else { continue };
            if !(mi.emissive_power > 0.0) || mi.emissive_color.iter().all(|c| *c <= 0.0) { continue; }
            let v = by_mat.entry(imp).or_default();
            for t in m.idx.chunks_exact(3) {
                if t.iter().any(|&i| i as usize >= m.pos.len()) { continue; }
                let (a, b, c) = (Vec3::from(m.pos[t[0] as usize]), Vec3::from(m.pos[t[1] as usize]), Vec3::from(m.pos[t[2] as usize]));
                // orient by the vertex normals (the emitting side), not by the index winding
                let vn = Vec3::from(m.nrm[t[0] as usize]) + Vec3::from(m.nrm[t[1] as usize]) + Vec3::from(m.nrm[t[2] as usize]);
                if (b - a).cross(c - a).dot(vn) < 0.0 { v.push([a, c, b]); } else { v.push([a, b, c]); }
            }
        }
        if std::env::var("HMS_RELIGHT_EMIT_DIAG").is_ok() {
            let mut seen: std::collections::BTreeMap<(String, i32, i32), (usize, f32)> = Default::default();
            for m in meshes.iter().filter(|m| m.mat_index >= 0) {
                let nm = m.shader.clone();
                if !(nm.contains("light") || nm.contains("glow") || nm.contains("illum") || m.emissive.is_some()) { continue; }
                let imp = imported.get(&(m.sbsp, m.mat_index)).copied().unwrap_or(-99);
                let e = seen.entry((nm.rsplit('\\').next().unwrap_or("").to_string(), m.mat_index, imp)).or_default();
                e.0 += m.idx.len() / 3;
                let mut a = 0.0f32; for t in m.idx.chunks_exact(3) { if t.iter().any(|&i| i as usize >= m.pos.len()) { continue; } let (p0, p1, p2) = (Vec3::from(m.pos[t[0] as usize]), Vec3::from(m.pos[t[1] as usize]), Vec3::from(m.pos[t[2] as usize])); a += 0.5 * (p1 - p0).cross(p2 - p0).length(); }
                e.1 += a;
            }
            for ((nm, mi, imp), (tris, area)) in &seen { let info = usize::try_from(*imp).ok().and_then(|k| minfo.get(k)).map(|x| format!("power {:.2} flags {:#x} col ({:.2},{:.2},{:.2}) cutoff {:.1}", x.emissive_power, x.flags, x.emissive_color[0], x.emissive_color[1], x.emissive_color[2], x.attenuation_cutoff)).unwrap_or("-".into());
                say!("    emissive candidate {nm}: sbsp material {mi} -> imported {imp}: {tris} tris, area {area:.2} | stli info: {info}"); }
        }
        if std::env::var("HMS_RELIGHT_EMIT_DIAG").is_ok() {
            for &sb in &sbsps {
                let Some(h) = native.tag_meta(cache, sb, 0x144, 8) else { continue };
                let (cnt, ptr) = (rd32(&h, 0), rd32(&h, 4));
                say!("  sbsp {sb:#x} geometry materials: {cnt}");
                for mi in [2u32, 7, 15, 19, 27, 38, 126, 203] { if mi < cnt { if let Some(b) = sc.block_elem(ptr, mi, 44) { say!("    geom mat {mi}: {:02x?}", b); } } }
            }
        }
        // flood-fill connected triangles (vertices welded at 1e-3 wu) of one material into one surface light
        let mut n_tris = 0usize;
        for (imp, tris) in by_mat {
            let mi = &minfo[imp as usize];
            let key = |p: Vec3| ((p.x * 1000.0).round() as i64, (p.y * 1000.0).round() as i64, (p.z * 1000.0).round() as i64);
            let mut vid: std::collections::HashMap<(i64, i64, i64), usize> = Default::default();
            let mut parent: Vec<usize> = Vec::new();
            fn find(p: &mut Vec<usize>, x: usize) -> usize { let mut r = x; while p[r] != r { r = p[r]; } let mut y = x; while p[y] != r { let nx = p[y]; p[y] = r; y = nx; } r }
            let tv: Vec<[usize; 3]> = tris.iter().map(|t| { let mut o = [0usize; 3]; for k in 0..3 { let n = vid.len(); let id = *vid.entry(key(t[k])).or_insert(n); if id == parent.len() { parent.push(id); } o[k] = id; } o }).collect();
            for t in &tv { let a = find(&mut parent, t[0]); for k in 1..3 { let b = find(&mut parent, t[k]); if a != b { parent[b] = a; } } }
            let mut comps: std::collections::HashMap<usize, Vec<usize>> = Default::default();
            for (i, t) in tv.iter().enumerate() { let r = find(&mut parent, t[0]); comps.entry(r).or_default().push(i); }
            for (_, ids) in comps {
                let mut lt: Vec<([Vec3; 3], Vec3)> = Vec::new();
                let mut cdf: Vec<f32> = Vec::new();
                let (mut area, mut cen) = (0.0f32, Vec3::ZERO);
                for i in ids {
                    let t = tris[i];
                    let cr = (t[1] - t[0]).cross(t[2] - t[0]);
                    let a = 0.5 * cr.length();
                    if a < 1e-8 { continue; }
                    area += a; cen += (t[0] + t[1] + t[2]) / 3.0 * a;
                    lt.push((t, cr / (2.0 * a))); cdf.push(area);
                }
                if lt.is_empty() { continue; }
                cen /= area;
                let radius = lt.iter().flat_map(|(t, _)| t.iter()).map(|p| p.distance(cen)).fold(0.0f32, f32::max);
                let power = if mi.flags & 2 != 0 { mi.emissive_power * area / 0.01 } else { mi.emissive_power };
                n_tris += lt.len();
                ex.s.push(SLight { tris: lt, cdf, centroid: cen, radius, rgb: [mi.emissive_color[0] * power, mi.emissive_color[1] * power, mi.emissive_color[2] * power],
                    falloff: mi.attenuation_falloff, cutoff: mi.attenuation_cutoff.max(mi.attenuation_falloff + 0.001), focus: mi.emissive_focus, ctl: mi.bounce_ratio, area });
            }
        }
        let pw: f32 = ex.s.iter().map(|l| lum(l.rgb)).sum();
        { let mut v: Vec<&SLight> = ex.s.iter().collect(); v.sort_by(|a, b| lum(b.rgb).partial_cmp(&lum(a.rgb)).unwrap());
          for l in v.iter().take(6) { say!("    surface light: power-lum {:.2} area {:.3} tris {} centroid ({:.1},{:.1},{:.1}) radius {:.2} falloff {:.2} cutoff {:.2} focus {:.2}", lum(l.rgb), l.area, l.tris.len(), l.centroid.x, l.centroid.y, l.centroid.z, l.radius, l.falloff, l.cutoff, l.focus); } }
        say!("Tool-exact lights: {} generic (omni {}, spot {}, directional {}; colour^{gamma}), {} surface lights over {n_tris} emissive triangles (sum power-lum {pw:.1}), surface rate {} rays/sr, max {} samples",
            ex.g.len(), kinds[0], kinds[1], kinds[2], ex.s.len(), ex.surf_rate, ex.max_samples);
    }
    let ex_hi = Extra { g: ex.g.clone(), s: ex.s.clone(), surf_rate: envn("HMS_RELIGHT_SURF_RATE_HI", ex.surf_rate * 2.0), max_samples: envn("HMS_RELIGHT_SURF_MAX_HI", ex.max_samples * 2) };
    // self-illum surfaces as baked area lights (approximation of the Tool's emissive photons): each emissive mesh is
    // cut into 3 wu cells; a cell = an omni light of intensity L*A at its area centroid, pushed 0.05 wu off the surface so
    // the surface itself shadows the back hemisphere; range where L*A/d^2 falls under 0.002 (inverse square)
    if std::env::var("HMS_RELIGHT_SELFILLUM_APPROX").is_ok() {
        let gain: f32 = envn("HMS_RELIGHT_EMISSIVE_GAIN", 1.0f32);
        let (mut n_mesh, mut tot) = (0usize, 0.0f64);
        let n0 = gl.len();
        for m in meshes.iter().filter(|m| !m.sky) {
            let Some(l) = m.emissive else { continue };
            n_mesh += 1;
            let mut cells: std::collections::HashMap<(i32, i32, i32), (Vec3, Vec3, f32)> = Default::default();
            for t in m.idx.chunks_exact(3) {
                if t.iter().any(|&i| i as usize >= m.pos.len()) { continue; }
                let (a, b, c) = (Vec3::from(m.pos[t[0] as usize]), Vec3::from(m.pos[t[1] as usize]), Vec3::from(m.pos[t[2] as usize]));
                let cr = (b - a).cross(c - a);
                let area = 0.5 * cr.length();
                if area < 1e-6 { continue; }
                let cen = (a + b + c) / 3.0;
                let key = ((cen.x / 3.0).floor() as i32, (cen.y / 3.0).floor() as i32, (cen.z / 3.0).floor() as i32);
                let e = cells.entry(key).or_insert((Vec3::ZERO, Vec3::ZERO, 0.0));
                e.0 += cen * area; e.1 += cr; e.2 += area;
            }
            for (_, (pc, nc, area)) in cells {
                let cen = pc / area;
                let n = nc.normalize_or_zero();
                let rgb = [l[0] * area * gain, l[1] * area * gain, l[2] * area * gain];
                let li = lum(rgb);
                if !(li > 1e-5) { continue; }
                tot += li as f64;
                let range = (li / 0.002).sqrt().clamp(0.5, 200.0);
                let pos = cen + n * 0.05;
                gl.push(lx::LmLight {
                    name: format!("emis:{}", m.name.rsplit('\\').next().unwrap_or("")), kind: lx::LightKind::Omni, pos: pos.into(), forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0],
                    rgb, inv_sq: true, near_on: false, near: 0.0, far_start: range, far_end: range * 1.0001, bounce_ctl: 1.0, light_type: 0, enabled: true,
                });
            }
        }
        say!("emissive: {n_mesh} self-illum meshes -> {} area-light cells (total L*A lum {tot:.2}, gain {gain})", gl.len() - n0);
    }

    // ---- 3. the lightmapper scene ----
    let occ_mode = envs("HMS_RELIGHT_OCC", "all");
    let build_scene = |excl: &std::collections::HashSet<usize>| -> (lx::LmScene, Vec<usize>, Vec<u32>) {
        let mut scn = lx::LmScene::default();
        let mut mesh_of_tri: Vec<u32> = Vec::new();
        let mut mat_mesh: Vec<usize> = Vec::new();
        for (mi, m) in meshes.iter().enumerate() {
            if m.sky || excl.contains(&mi) { continue; }
            let target_mesh = m.atlas && m.dm == tdm;
            if occ_mode == "atlas" && !m.atlas { continue; }
            if !m.atlas {
                let maxs: f32 = envn("HMS_RELIGHT_OCC_MAXSIZE", f32::MAX);
                if maxs < f32::MAX {
                    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                    for q in &m.pos { lo = lo.min(Vec3::from(*q)); hi = hi.max(Vec3::from(*q)); }
                    if (hi - lo).length() > maxs { continue; }
                }
            }
            let base = scn.pos.len() as u32;
            scn.pos.extend_from_slice(&m.pos);
            scn.nrm.extend_from_slice(&m.nrm);
            scn.uv.extend_from_slice(&m.uv2);
            let mat = scn.mats.len() as u16;
            mat_mesh.push(mi);
            scn.mats.push(lx::LmMaterial { name: m.name.clone(), albedo: m.albedo, transmit: if m.transmit { Some([1.0; 3]) } else { None }, in_atlas: target_mesh && !m.transmit, ..Default::default() });
            for t in m.idx.chunks_exact(3) {
                if t.iter().any(|&i| i as usize >= m.pos.len()) { continue; }
                scn.tris.push([base + t[0], base + t[1], base + t[2]]);
                scn.tri_mat.push(mat);
                mesh_of_tri.push(mi as u32);
            }
        }
        (scn, mat_mesh, mesh_of_tri)
    };
    let (scn, mat_mesh, mesh_of_tri) = build_scene(&Default::default());
    let t_bvh = Instant::now();
    let mut bvh = lx::Bvh::build(&scn);
    bvh.cull_back = std::env::var("HMS_RELIGHT_CULL_BACK").is_ok();
    bvh.min_t = envn("HMS_RELIGHT_MIN_T", 1e-5f32);
    say!("occlusion rules: cull back faces {}, min hit distance {}", bvh.cull_back, bvh.min_t);
    say!("lightmapper scene: {} tris ({} materials, occluders = {occ_mode}), BVH {:.1} s", scn.tris.len(), scn.mats.len(), t_bvh.elapsed().as_secs_f64());

    // ---- 4. shipped atlas, decoded per texel (engine DecompressVMF) ----
    let imgs = sc.shipped_lm_images(tdm, sdm0).expect("shipped atlas images");
    let mut ship: Vec<Tx> = (0..w0 * w0).map(|t| {
        let (x, y) = (t % w0, t / w0);
        let st = shipped_lm_texel(&imgs, hdr0, k0, [(x as f32 + 0.5) / w0 as f32, (y as f32 + 0.5) / w0 as f32]);
        let dt = [st.dom_dir[0] * st.bandwidth, st.dom_dir[1] * st.bandwidth, st.dom_dir[2] * st.bandwidth];
        Tx { ok: true, dom: st.dom_rgb, fill: st.fill_rgb, dt, vis: st.vis }
    }).collect();

    // ---- occluder ORACLE: the shipped sun visibility (DM.g) says which non-atlas meshes the Tool treated as occluders ----
    let (scn, mat_mesh, mesh_of_tri, bvh) = if std::env::var("HMS_RELIGHT_OCC_ORACLE").is_ok() {
        let sd = Vec3::from(sky.sun.expect("sun").dir);
        let gb = lx::rasterize(&scn, w0, 1, false);
        let mut votes: std::collections::HashMap<usize, (usize, usize)> = Default::default(); // mesh -> (blocks a shipped-SUNLIT texel, explains a shipped-SHADOWED texel)
        let res: Vec<Option<(usize, bool)>> = lx::par_map(w0 * w0, 256, |t| {
            if !gb.covered(t) { return None; }
            let v = ship[t].vis;
            if v > 0.1 && v < 0.9 { return None; }
            let fr = gb.texel_frags(t)[0];
            let n = Vec3::from(fr.n);
            if n.dot(sd) < 0.2 { return None; }
            let mut o = Vec3::from(fr.pos) + n * 2e-3;
            let mut skip = fr.tri;
            for _ in 0..8 {
                let h = bvh.closest(o.into(), sd.into(), 1.0e5, |i| i == skip)?;
                let mi = mat_mesh[scn.tri_mat[h.tri as usize] as usize];
                if meshes[mi].transmit { o += sd * (h.t + 1e-3); skip = h.tri; continue; }
                return if meshes[mi].atlas { None } else { Some((mi, v >= 0.9)) };
            }
            None
        });
        for r in res.into_iter().flatten() { let e = votes.entry(r.0).or_default(); if r.1 { e.0 += 1 } else { e.1 += 1 } }
        let ratio: f64 = envn("HMS_RELIGHT_ORACLE_RATIO", 1.0f64);
        let excl: std::collections::HashSet<usize> = votes.iter().filter(|(_, (f, t))| *f >= 20 && (*f as f64) > ratio * (*t as f64)).map(|(m, _)| *m).collect();
        let (fv, tv): (usize, usize) = votes.values().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        say!("OCCLUDER ORACLE: {} non-atlas meshes cast sun rays from shipped-classified texels ({fv} 'blocks a sunlit texel', {tv} 'explains a shadowed texel'); excluded {} meshes ({} tris) with false > {ratio} x true", votes.len(), excl.len(), excl.iter().map(|m| meshes[*m].idx.len() / 3).sum::<usize>());
        let mut top: Vec<_> = votes.iter().collect(); top.sort_by(|a, b| (b.1 .0 + b.1 .1).cmp(&(a.1 .0 + a.1 .1)));
        for (m, (f, t)) in top.iter().take(8) { say!("    mesh#{m} {} {:?}: false {f} true {t} -> {}", meshes[**m].name.rsplit('\\').next().unwrap_or(""), { let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); for q in &meshes[**m].pos { lo = lo.min(Vec3::from(*q)); hi = hi.max(Vec3::from(*q)); } ((hi - lo).length() as i32) }, if excl.contains(m) { "EXCLUDED" } else { "kept" }); }
        let (scn2, mm2, mt2) = build_scene(&excl);
        let mut b2 = lx::Bvh::build(&scn2);
        b2.cull_back = bvh.cull_back; b2.min_t = bvh.min_t;
        (scn2, mm2, mt2, b2)
    } else { (scn, mat_mesh, mesh_of_tri, bvh) };
    let _ = &mesh_of_tri;
    // ---- +sky faces of the collision BSP: the Tool's sky rays only count when they HIT one (tool.exe sub_1401904E0) ----
    let sky_faces: Vec<[Vec3; 3]> = {
        let mut out = Vec::new();
        for &sb in &sbsps {
            let Some(cb) = crate::collision_bsp::CollisionBsp::for_sbsp(&native, cache, sb) else { continue };
            let cm = crate::reach_actor::tag_block(&native, cache, sb, 0x58, 24, 1024);
            let names: Vec<String> = cm.chunks_exact(24).map(|e| {
                let d = u32::from_le_bytes([e[0xC], e[0xD], e[0xE], e[0xF]]);
                native.tag_name(cache, d).or_else(|| native.tag_name(cache, d & 0xFFFF)).unwrap_or_default().to_ascii_lowercase()
            }).collect();
            let sky_pat = envs("HMS_RELIGHT_SKY_CMAT", "sky");
            let inv_mode = sky_pat == "@invisible";
            let neg_mode = sky_pat == "@nomat";
            let is_sky_s = |sf: &crate::collision_bsp::Surface| if inv_mode { sf.flags & 0x02 != 0 } else if neg_mode { sf.material < 0 } else { sf.material >= 0 && names.get(sf.material as usize).map_or(false, |n| n.contains(sky_pat.as_str())) };
            let is_sky = |m: i16| m >= 0 && names.get(m as usize).map_or(false, |n| n.contains(sky_pat.as_str()));
            let mut per: std::collections::BTreeMap<String, usize> = Default::default();
            for (i, sf) in cb.surfaces().iter().enumerate() {
                if !is_sky_s(sf) { continue; }
                *per.entry(if sf.material >= 0 { names[sf.material as usize].clone() } else { "<none>".into() }).or_default() += 1;
                if let Some(poly) = cb.polygon(i) { for k in 1..poly.len().saturating_sub(1) { out.push([poly[0], poly[k], poly[k + 1]]); } }
            }
            say!("collision materials of sbsp {sb:#x}: {} ({} sky-shader materials: {:?})", names.len(), per.len(), per);
            {
                let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); let (mut area, mut up, mut down, mut side) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut flags: std::collections::BTreeMap<u8, usize> = Default::default();
                for (i, sf) in cb.surfaces().iter().enumerate() { if !is_sky_s(sf) { continue; } *flags.entry(sf.flags).or_default() += 1;
                    if let Some(poly) = cb.polygon(i) { for k in 1..poly.len().saturating_sub(1) { let c = (poly[k] - poly[0]).cross(poly[k + 1] - poly[0]); let a = 0.5 * c.length(); area += a; let nz = c.normalize_or_zero().z; if nz > 0.5 { up += a } else if nz < -0.5 { down += a } else { side += a } for p in [poly[0], poly[k], poly[k + 1]] { lo = lo.min(p); hi = hi.max(p); } } } }
                say!("  sky-candidate surfaces: area {area:.0} wu^2 (normal up {up:.0} / down {down:.0} / side {side:.0}), bounds ({:.0},{:.0},{:.0})-({:.0},{:.0},{:.0}), flags {:?}", lo.x, lo.y, lo.z, hi.x, hi.y, hi.z, flags);
            }
            if std::env::var("HMS_RELIGHT_LIST_CMAT").is_ok() { for (i, e) in cm.chunks_exact(24).enumerate().take(6) { say!("    cmat raw {i}: {:02x?}", e); } for (i, n) in names.iter().enumerate() { say!("    cmat {i}: {n}"); } }
        }
        out
    };
    let sky_bvh: Option<(lx::LmScene, lx::Bvh)> = if !sky_faces.is_empty() && std::env::var("HMS_RELIGHT_SKY_PORTALS").is_ok() {
        let mut ss = lx::LmScene::default();
        for t in &sky_faces { let b = ss.pos.len() as u32; for v in t { ss.pos.push((*v).into()); ss.nrm.push([0.0, 0.0, 1.0]); ss.uv.push([0.0; 2]); } ss.tris.push([b, b + 1, b + 2]); ss.tri_mat.push(0); }
        ss.mats.push(lx::LmMaterial { in_atlas: false, ..Default::default() });
        let b = lx::Bvh::build(&ss);
        say!("SKY PORTALS ON: {} sky-face triangles; a sky/sun ray counts only if it reaches one before any opaque surface", sky_faces.len());
        Some((ss, b))
    } else { say!("sky faces found: {} triangles (portal rule {})", sky_faces.len(), if std::env::var("HMS_RELIGHT_SKY_PORTALS").is_ok() { "ON but no faces" } else { "off" }); None };
    let mut conv = lx::Conv::tool();
    if std::env::var("HMS_RELIGHT_SUN_IN_SH").is_ok() { conv.sun_analytic = false; }
    conv.indirect_gain = envn("HMS_RELIGHT_G", conv.indirect_gain);
    conv.bounces = envn("HMS_RELIGHT_BOUNCES", conv.bounces);
    conv.sky_1st = std::env::var("HMS_RELIGHT_SKY1ST").ok().and_then(|v| v.parse().ok());
    conv.sun_1st = std::env::var("HMS_RELIGHT_SUN1ST").ok().and_then(|v| v.parse().ok());
    say!("conventions: sun analytic {}, indirect gain g {:.4}, bounces {}, scalers override sun {:?} sky {:?}", conv.sun_analytic, conv.indirect_gain, conv.bounces, conv.sun_1st, conv.sky_1st);
    {
        // is the sun inside the shipped lobes? shipped sunlit, sun-facing texels: dominant dir vs sun dir
        if let Some(sd) = sky.sun.map(|s| Vec3::from(s.dir)) {
            let (mut n, mut acc, mut near) = (0usize, 0.0f64, 0usize);
            for t in (0..w0 * w0).step_by(5) {
                let b = ship[t];
                if b.vis < 0.95 { continue; }
                let d = Vec3::from(b.dt).normalize_or_zero();
                if d == Vec3::ZERO { continue; }
                n += 1; let c = d.dot(sd) as f64; acc += c; if c > 0.95 { near += 1; }
            }
            say!("shipped sunlit texels: mean dot(dominant dir, sun dir) {:+.3}, {:.1}% within 18 deg of the sun ({} texels)", acc / n.max(1) as f64, 100.0 * near as f64 / n.max(1) as f64, n);
        }
    }
    // ---- 5a. bake at the SHIPPED resolution with the Tool's medium preset: the parity rung ----
    let vc = if std::env::var("HMS_RELIGHT_NO_VCACHE").is_err() { Some(vertex_cache(&scn, &bvh, &sky, &ex, &conv, &lx::Quality::preset("medium").unwrap())) } else { None };
    // ---- tracer: CPU reference (lx::Bvh) or the GPU ray service ----
    let gpu_mode = envs("HMS_RELIGHT_GPU", "");
    let gpu: Option<RayGpu> = match gpu_mode.as_str() {
        "llvmpipe" => Some(RayGpu::new(device.clone(), queue.clone(), &scn, bvh.cull_back, bvh.min_t)),
        "hw" => {
            // hardware Vulkan adapter: only ever run under ~/repos/strata/tools/gpu_run.sh (game check, timeout, Xid check)
            let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
            let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: None, force_fallback_adapter: false })).expect("vulkan adapter");
            say!("GPU adapter: {:?}", ad.get_info().name);
            let (dv, qu) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: Some("relight"), required_features: wgpu::Features::empty(), required_limits: ad.limits(), memory_hints: wgpu::MemoryHints::MemoryUsage }, None)).expect("device");
            Some(RayGpu::new(dv, qu, &scn, bvh.cull_back, bvh.min_t))
        }
        _ => None,
    };
    let tracer = match &gpu { Some(g) => Tracer::Gpu(g), None => Tracer::Cpu(&bvh, &scn) };
    if let Some(g) = &gpu {
        // GATE: the GPU answers the same queries as the CPU reference (random rays from atlas fragments)
        let gb = lx::rasterize(&scn, 256, 1, false);
        let mut rng = lx::Rng::new(99);
        let rays: Vec<GRay> = gb.frags.iter().take(20000).map(|f| {
            let n = Vec3::from(f.n);
            let d = hemi_dirs(n, 4, &mut rng)[0];
            GRay { o: (Vec3::from(f.pos) + n * 2e-3).into(), tmax: 1.0e5, d: d.into(), skip: f.tri }
        }).collect();
        let cpu = Tracer::Cpu(&bvh, &scn);
        let (hc, hg) = (cpu.closest(&rays), tracer.closest(&rays));
        let (vc_, vg) = (cpu.visible(&rays), tracer.visible(&rays));
        let same_hit = hc.iter().zip(&hg).filter(|(a, b)| match (a, b) { (None, None) => true, (Some(x), Some(y)) => x.1 == y.1 || (x.0 - y.0).abs() < 1e-3, _ => false }).count();
        let same_vis = vc_.iter().zip(&vg).filter(|(a, b)| (**a - **b).abs() < 1e-3).count();
        say!("GPU GATE ({gpu_mode}): closest-hit agreement {}/{} | visibility agreement {}/{}", same_hit, rays.len(), same_vis, rays.len());
        assert!(same_hit as f64 >= 0.995 * rays.len() as f64 && same_vis as f64 >= 0.995 * rays.len() as f64, "GPU ray service disagrees with the CPU reference");
        let _ = g;
    }
    let skip_native = std::env::var("HMS_RELIGHT_SKIP_NATIVE").is_ok();
    let native_bake = if skip_native { None } else {
        // the Tool's medium preset, with supersampling / gather rays from HMS_RELIGHT_NQ="ss,gather" (default 1,128: memory)
        let mut q = lx::Quality::preset("medium").unwrap();
        let nq: Vec<usize> = envs("HMS_RELIGHT_NQ", "1,128").split(',').filter_map(|x| x.parse().ok()).collect();
        if nq.len() == 2 { q.ss = nq[0]; q.gather_rays = nq[1]; }
        say!("native bake quality: ss {} sun rays {}..{} gather {}", q.ss, q.sun_min, q.sun_max, q.gather_rays);
        Some(bake("native", &scn, &bvh, &tracer, sky_bvh.as_ref().map(|x| &x.1), &sky, &gl, &ex, vc.as_ref(), w0, &q, &conv))
    };
    let mut native_bake = native_bake;
    if let (Some(nb), true) = (native_bake.as_mut(), std::env::var("HMS_RELIGHT_PARITY_DENOISE").is_ok()) { let nrm = nb.gb_n.clone(); denoise(&mut nb.tex, &nrm, w0, 1.0); say!("parity measured on the DENOISED native bake"); }
    if let Some(nb) = &native_bake {
        // parity vs shipped: irradiance along the texel's own normal, texels both bakes cover
        let mut lr: Vec<f64> = Vec::new();
        let mut vis_l1 = 0.0f64;
        let (mut s_ours, mut s_ship) = (0.0f64, 0.0f64);
        for t in 0..w0 * w0 {
            if !nb.tex[t].ok { continue; }
            let n = Vec3::from(nb.gb_n[t]);
            let mut a = nb.tex[t];
            let mut b = ship[t];
            a.vis = 0.0; b.vis = 0.0; // lightmap term only (the sun is compared through vis below)
            let (ea, eb) = (lum(shade(&a, n, &sky)) as f64, lum(shade(&b, n, &sky)) as f64);
            vis_l1 += (nb.tex[t].vis - ship[t].vis).abs() as f64;
            if ea > 1e-5 && eb > 1e-5 { lr.push((ea / eb).log2()); s_ours += ea.ln(); s_ship += eb.ln(); }
        }
        let n = lr.len().max(1);
        let mut v = lr.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pc = |f: f64| v.get(((v.len().max(1) - 1) as f64 * f) as usize).copied().unwrap_or(0.0);
        let within = |r: f64| 100.0 * lr.iter().filter(|x| x.abs() <= r.log2()).count() as f64 / n as f64;
        say!("PARITY (ours@{w0} medium vs shipped, lightmap irradiance at the texel normal, {} texels): median log2 ratio {:+.3}, p10 {:+.3}, p90 {:+.3}, within +-25% {:.1}%, within x/2 {:.1}%, best-fit scale {:.3}; sun-vis L1 {:.3}; K ours {:.3} vs shipped {:.3}",
            lr.len(), pc(0.5), pc(0.1), pc(0.9), within(1.25), within(2.0), ((s_ship - s_ours) / n as f64).exp(), vis_l1 / nb.covered.max(1) as f64, nb.k, k0);
        {
            // interior texels only (all 8 neighbours covered by our raster): excludes chart borders / gutters
            let cov = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w0 && (y as usize) < w0 && nb.tex[y as usize * w0 + x as usize].ok;
            let mut v: Vec<f64> = Vec::new();
            for t in 0..w0 * w0 {
                if !nb.tex[t].ok { continue; }
                let (x, y) = ((t % w0) as i64, (t / w0) as i64);
                if !(-1..=1).all(|dy| (-1..=1).all(|dx| cov(x + dx, y + dy))) { continue; }
                let nn = Vec3::from(nb.gb_n[t]);
                let (mut a, mut b) = (nb.tex[t], ship[t]); a.vis = 0.0; b.vis = 0.0;
                let (ea, eb) = (lum(shade(&a, nn, &sky)) as f64, lum(shade(&b, nn, &sky)) as f64);
                if ea > 1e-5 && eb > 1e-5 { v.push((ea / eb).log2()); }
            }
            let nn_ = v.len().max(1);
            let w25 = 100.0 * v.iter().filter(|x| x.abs() <= 1.25f64.log2()).count() as f64 / nn_ as f64;
            let w2 = 100.0 * v.iter().filter(|x| x.abs() <= 1.0).count() as f64 / nn_ as f64;
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            say!("PARITY interior texels (no chart border): n {} median {:+.3} p10 {:+.3} p90 {:+.3} within+-25% {w25:.1}% within x2 {w2:.1}%", v.len(), v[v.len() / 2], v[v.len() / 10], v[v.len() * 9 / 10]);
        }
        {
            // 4x4 BLOCK parity: mean irradiance over each BC block's covered texels (both sides), blocks fully covered by ours
            let bw = w0 / 4;
            let mut v: Vec<f64> = Vec::new();
            for by in 0..bw { for bx in 0..bw {
                let (mut sa, mut sb, mut n) = (0.0f64, 0.0f64, 0usize);
                for y in by * 4..by * 4 + 4 { for x in bx * 4..bx * 4 + 4 {
                    let t = y * w0 + x;
                    if !nb.tex[t].ok { continue; }
                    let nn = Vec3::from(nb.gb_n[t]);
                    let (mut a, mut b) = (nb.tex[t], ship[t]); a.vis = 0.0; b.vis = 0.0;
                    sa += lum(shade(&a, nn, &sky)) as f64; sb += lum(shade(&b, nn, &sky)) as f64; n += 1;
                }}
                if n == 16 && sa > 1e-4 && sb > 1e-4 { v.push((sa / sb).log2()); }
            }}
            let nn_ = v.len().max(1);
            let w25 = 100.0 * v.iter().filter(|x| x.abs() <= 1.25f64.log2()).count() as f64 / nn_ as f64;
            let w2 = 100.0 * v.iter().filter(|x| x.abs() <= 1.0).count() as f64 / nn_ as f64;
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if !v.is_empty() { say!("PARITY 4x4 blocks (fully covered): n {} median {:+.3} p10 {:+.3} p90 {:+.3} within+-25% {w25:.1}% within x2 {w2:.1}%", v.len(), v[v.len() / 2], v[v.len() / 10], v[v.len() * 9 / 10]); }
        }
        // where is the error: by shipped sun visibility, by shipped brightness, and which materials hold the outliers
        let mut rows: Vec<(f64, f64, f32, u32)> = Vec::new(); // (log2 ratio, shipped E, shipped vis, tri)
        for t in 0..w0 * w0 {
            if !nb.tex[t].ok { continue; }
            let nn = Vec3::from(nb.gb_n[t]);
            let (mut a, mut b) = (nb.tex[t], ship[t]);
            a.vis = 0.0; b.vis = 0.0;
            let (ea, eb) = (lum(shade(&a, nn, &sky)) as f64, lum(shade(&b, nn, &sky)) as f64);
            if ea > 1e-5 && eb > 1e-5 { rows.push(((ea / eb).log2(), eb, ship[t].vis, nb.gb_tri[t])); }
        }
        let stat = |label: &str, f: &dyn Fn(&(f64, f64, f32, u32)) -> bool| -> String {
            let mut v: Vec<f64> = rows.iter().filter(|r| f(r)).map(|r| r.0).collect();
            if v.is_empty() { return format!("{label}: none"); }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let w25 = 100.0 * v.iter().filter(|x| x.abs() <= 1.25f64.log2()).count() as f64 / v.len() as f64;
            format!("{label}: n {} median {:+.2} p10 {:+.2} p90 {:+.2} within+-25% {:.0}%", v.len(), v[v.len() / 2], v[v.len() / 10], v[v.len() * 9 / 10], w25)
        };
        say!("  {}", stat("shipped sun-vis > 0.9 (sunlit)", &|r| r.2 > 0.9));
        say!("  {}", stat("shipped sun-vis < 0.1 (sun shadow)", &|r| r.2 < 0.1));
        let mut eb: Vec<f64> = rows.iter().map(|r| r.1).collect();
        eb.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for q in 0..5 {
            let (lo_e, hi_e) = (eb[eb.len() * q / 5], eb[((eb.len() * (q + 1)) / 5).min(eb.len() - 1)]);
            say!("  {}", stat(&format!("shipped brightness quintile {q} [{lo_e:.4},{hi_e:.4}]"), &|r| r.1 >= lo_e && r.1 <= hi_e));
        }
        for (label, sel) in [("ours >4x DARKER", -2.0f64), ("ours >4x BRIGHTER", 2.0f64)] {
            let mut by: std::collections::HashMap<String, usize> = Default::default();
            let mut tot = 0usize;
            for r in rows.iter().filter(|r| if sel < 0.0 { r.0 < sel } else { r.0 > sel }) {
                let m = &scn.mats[scn.tri_mat[r.3 as usize] as usize];
                *by.entry(m.name.rsplit('\\').next().unwrap_or("").to_string()).or_default() += 1;
                tot += 1;
            }
            let mut v: Vec<(String, usize)> = by.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            say!("  {label}: {tot} texels ({:.0}%); top materials {:?}", 100.0 * tot as f64 / rows.len().max(1) as f64, &v[..v.len().min(8)]);
        }
    }
    if let Some(nb) = &native_bake {
        // normal-orientation test: shipped dominant direction vs our texel normal, by outcome class
        let mut cls = [(0usize, 0usize, 0.0f64); 3]; // (n, dot<-0.2, sum dot) for darker / ok / brighter
        let mut flip_better = 0usize; let mut flip_n = 0usize;
        let mut img = vec![0u8; w0 * w0 * 3];
        for t in 0..w0 * w0 {
            if !nb.tex[t].ok { continue; }
            let nn = Vec3::from(nb.gb_n[t]);
            let (mut a, mut b) = (nb.tex[t], ship[t]);
            a.vis = 0.0; b.vis = 0.0;
            let (ea, eb) = (lum(shade(&a, nn, &sky)), lum(shade(&b, nn, &sky)));
            if !(ea > 1e-5 && eb > 1e-5) { continue; }
            let r = (ea / eb).log2();
            let sd = Vec3::from(b.dt).normalize_or_zero();
            let dd = sd.dot(nn) as f64;
            let k = if r < -2.0 { 0 } else if r > 2.0 { 2 } else { 1 };
            cls[k].0 += 1; if dd < -0.2 { cls[k].1 += 1; } cls[k].2 += dd;
            if k == 0 { flip_n += 1; if (lum(shade(&b, -nn, &sky)) / ea.max(1e-9)).log2().abs() < 1.0 || (lum(shade(&b, -nn, &sky)) < eb * 0.5) { flip_better += 1; } }
            let tt = ((r.clamp(-4.0, 4.0) + 4.0) / 8.0) as f32;
            img[t * 3..t * 3 + 3].copy_from_slice(&[(255.0 * tt) as u8, (255.0 * (1.0 - (2.0 * tt - 1.0).abs())) as u8, (255.0 * (1.0 - tt)) as u8]);
        }
        for (k, lab) in ["ours >4x darker", "within 4x", "ours >4x brighter"].iter().enumerate() {
            say!("  orientation [{lab}]: n {} | shipped dominant dir . our normal < -0.2: {:.1}% | mean dot {:+.2}", cls[k].0, 100.0 * cls[k].1 as f64 / cls[k].0.max(1) as f64, cls[k].2 / cls[k].0.max(1) as f64);
        }
        say!("  darker texels where the shipped lobe evaluated on the FLIPPED normal is much darker (normal is the issue): {:.1}%", 100.0 * flip_better as f64 / flip_n.max(1) as f64);
        write_png(&out.join(format!("{stem}_parity_ratio_atlas.png")), w0, w0, &img);
    }
    if let (Some(nb), true) = (&native_bake, std::env::var("HMS_RELIGHT_BLOCKERS").is_ok()) {
        let mut tally: std::collections::HashMap<String, (usize, f32)> = Default::default();
        let (mut n, mut open) = (0usize, 0usize);
        for t in (0..w0 * w0).step_by(7) {
            if !nb.tex[t].ok { continue; }
            let nn = Vec3::from(nb.gb_n[t]);
            let (mut a, mut b) = (nb.tex[t], ship[t]); a.vis = 0.0; b.vis = 0.0;
            let (ea, eb) = (lum(shade(&a, nn, &sky)), lum(shade(&b, nn, &sky)));
            if !(ea > 1e-5 && eb > 1e-5) || (ea / eb).log2() > -2.0 { continue; }
            let d = Vec3::from(b.dt).normalize_or_zero();
            if d.dot(nn) <= 0.05 { continue; }
            n += 1;
            let tri = nb.gb_tri[t];
            let tv = scn.tris[tri as usize];
            let p = (Vec3::from(scn.pos[tv[0] as usize]) + Vec3::from(scn.pos[tv[1] as usize]) + Vec3::from(scn.pos[tv[2] as usize])) / 3.0 + nn * 0.01;
            match bvh.closest(p.into(), d.into(), 1.0e5, |i| i == tri || scn.mats[scn.tri_mat[i as usize] as usize].transmit.is_some()) {
                None => open += 1,
                Some(h) => {
                    let mi = mat_mesh[scn.tri_mat[h.tri as usize] as usize];
                    let m = &meshes[mi];
                    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
                    for q in &m.pos { lo = lo.min(Vec3::from(*q)); hi = hi.max(Vec3::from(*q)); }
                    let key = format!("{} | {} | atlas={} blend={} mesh#{mi} size {:.0}", m.name.rsplit('\\').next().unwrap_or(""), if m.atlas { "A" } else { "nonA" }, m.atlas, m.blend, (hi - lo).length());
                    let e = tally.entry(key).or_default(); e.0 += 1; e.1 += h.t;
                }
            }
        }
        let mut v: Vec<_> = tally.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        say!("BLOCKERS along the shipped lobe from {n} too-dark texels: {open} reach the sky; top blockers:");
        for (k, (c, dsum)) in v.iter().take(15) { say!("    {c:6}  mean dist {:.1}  {k}", dsum / *c as f32); }
    }
    if std::env::var("HMS_RELIGHT_OVERLAP").is_ok() {
        // UV overlap: how many target-atlas meshes claim each texel (centre sampling)
        let mut owner: Vec<u32> = vec![u32::MAX; w0 * w0];
        let mut multi = vec![false; w0 * w0];
        let mut per_mesh: Vec<(usize, usize, usize)> = Vec::new(); // (mesh, texels, overlapped texels)
        for (mi, m) in meshes.iter().enumerate().filter(|(_, m)| m.atlas && m.dm == tdm) {
            let mut mine = std::collections::HashSet::new();
            for t in m.idx.chunks_exact(3) {
                if t.iter().any(|&i| i as usize >= m.uv2.len()) { continue; }
                let p = |i: u32| (m.uv2[i as usize][0] as f64 * w0 as f64, m.uv2[i as usize][1] as f64 * w0 as f64);
                let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
                let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if area.abs() < 1e-12 { continue; }
                let x0 = a.0.min(b.0).min(c.0).floor().max(0.0) as usize; let x1 = (a.0.max(b.0).max(c.0).ceil() as usize).min(w0);
                let y0 = a.1.min(b.1).min(c.1).floor().max(0.0) as usize; let y1 = (a.1.max(b.1).max(c.1).ceil() as usize).min(w0);
                for y in y0..y1 { for x in x0..x1 {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    let w0b = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
                    let w1b = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
                    if w0b < -1e-7 || w1b < -1e-7 || 1.0 - w0b - w1b < -1e-7 { continue; }
                    mine.insert(y * w0 + x);
                }}
            }
            let mut ov = 0usize;
            for &tx in &mine { if owner[tx] == u32::MAX { owner[tx] = mi as u32; } else { multi[tx] = true; ov += 1; } }
            per_mesh.push((mi, mine.len(), ov));
        }
        let cov = owner.iter().filter(|o| **o != u32::MAX).count();
        let nm = multi.iter().filter(|x| **x).count();
        say!("UV OVERLAP: {cov} texels covered by target meshes, {nm} ({:.1}%) claimed by 2+ meshes; meshes with >50% of their texels overlapped: {}", 100.0 * nm as f64 / cov.max(1) as f64,
            per_mesh.iter().filter(|m| m.1 > 0 && m.2 * 2 > m.1).count());
        if let Some(nb) = &native_bake {
            let (mut n_ov, mut bad_ov, mut n_cl, mut bad_cl) = (0usize, 0usize, 0usize, 0usize);
            for t in 0..w0 * w0 {
                if !nb.tex[t].ok || owner[t] == u32::MAX { continue; }
                let nn = Vec3::from(nb.gb_n[t]);
                let (mut a, mut b) = (nb.tex[t], ship[t]); a.vis = 0.0; b.vis = 0.0;
                let (ea, eb) = (lum(shade(&a, nn, &sky)), lum(shade(&b, nn, &sky)));
                if !(ea > 1e-5 && eb > 1e-5) { continue; }
                let bad = (ea / eb).log2().abs() > 2.0;
                if multi[t] { n_ov += 1; if bad { bad_ov += 1; } } else { n_cl += 1; if bad { bad_cl += 1; } }
            }
            say!("  >4x-off texels: overlapped {:.1}% of {n_ov} | single-owner {:.1}% of {n_cl}", 100.0 * bad_ov as f64 / n_ov.max(1) as f64, 100.0 * bad_cl as f64 / n_cl.max(1) as f64);
        }
    }
    if std::env::var("HMS_RELIGHT_NATIVE_ONLY").is_ok() { std::fs::write(out.join(format!("{stem}_parity.txt")), &rep).unwrap(); return; }

    // ---- 5b. the relight: higher resolution + more rays ----
    let scale: usize = envn("HMS_RELIGHT_SCALE", 2usize);
    let w1: usize = envn("HMS_RELIGHT_W", w0 * scale);
    let q1 = lx::Quality {
        ss: envn("HMS_RELIGHT_SS", 1usize),
        sun_rays_per_sr: 16000.0,
        sun_min: 32,
        sun_max: envn("HMS_RELIGHT_SUNMAX", 128usize),
        gather_rays: envn("HMS_RELIGHT_GATHER", 256usize),
    };
    // HMS_RELIGHT_ROI="x,y,z,r": only target-atlas meshes whose bounds touch that sphere are re-baked at high resolution
    // (every mesh still occludes / bounces nothing outside); the rest of the high-res atlas stays empty.
    let (mut blo, mut bhi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for m in meshes.iter().filter(|m| m.atlas && m.dm == tdm) { for p in &m.pos { blo = blo.min(Vec3::from(*p)); bhi = bhi.max(Vec3::from(*p)); } }
    say!("target BSP bounds ({:.1},{:.1},{:.1})-({:.1},{:.1},{:.1})", blo.x, blo.y, blo.z, bhi.x, bhi.y, bhi.z);
    let roi: Option<(Vec3, f32)> = std::env::var("HMS_RELIGHT_ROI").ok().and_then(|v| {
        if v == "auto" { let e = bhi - blo; return Some(((blo + bhi) * 0.5, 0.25 * e.x.max(e.y))); }
        let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if f.len() == 4 { Some((Vec3::new(f[0], f[1], f[2]), f[3])) } else { None }
    });
    let mut scn_hi = scn.clone();
    if let Some((c, r)) = roi {
        let mut kept = 0usize;
        for (i, m) in scn_hi.mats.iter_mut().enumerate() {
            if !m.in_atlas { continue; }
            let pm = &meshes[mat_mesh[i]];
            let (mut a, mut b) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in &pm.pos { a = a.min(Vec3::from(*p)); b = b.max(Vec3::from(*p)); }
            let q = c.clamp(a, b);
            if q.distance(c) > r { m.in_atlas = false; } else { kept += 1; }
        }
        say!("ROI ({:.1},{:.1},{:.1}) r {r}: {kept} target meshes re-baked at high resolution", c.x, c.y, c.z);
    }
    let tracer_hi = match &gpu { Some(g) => Tracer::Gpu(g), None => Tracer::Cpu(&bvh, &scn_hi) };
    let hi = bake("relit", &scn_hi, &bvh, &tracer_hi, sky_bvh.as_ref().map(|x| &x.1), &sky, &gl, &ex_hi, vc.as_ref(), w1, &q1, &conv);
    say!("RELIGHT bake: {w1}x{w1} (x{:.2} texel density vs shipped {w0}), ss {} (fragments/texel {}), sun rays 32..{}, gather {} rays, {} bounces: {:.1} s, {} covered texels",
        w1 as f32 / w0 as f32, q1.ss, q1.ss * q1.ss, q1.sun_max, q1.gather_rays, conv.bounces, hi.secs, hi.covered);
    if let Some(nb) = &native_bake { say!("native-resolution bake: {:.1} s, {} covered texels", nb.secs, nb.covered); }

    // dilate all three atlases the same way
    let dn: f32 = envn("HMS_RELIGHT_DENOISE", 1.0f32); // 0 = off; else the luminance sigma
    let mut hi_t = hi.tex.clone();
    let fx_hi = dead_fixup(&mut hi_t, w1);
    if dn > 0.0 { denoise(&mut hi_t, &hi.gb_n, w1, dn); }
    dilate(&mut hi_t, w1, 4);
    let mut fx_nat = 0usize;
    let mut nat_t = native_bake.as_ref().map(|b| { let mut t = b.tex.clone(); fx_nat = dead_fixup(&mut t, w0); if dn > 0.0 { denoise(&mut t, &b.gb_n, w0, dn); } dilate(&mut t, w0, 4); t });
    say!("dead-texel fixup: native {fx_nat}, relit {fx_hi} texels");
    say!("both of our bakes: edge-aware a-trous denoise (sigma {dn}), then 4-texel dilation; the shipped atlas is used as stored");
    // ---- phase (b) export: encode one bake into the shipped atlas layout (dims must stay the Tool's) ----
    if let Ok(which) = std::env::var("HMS_RELIGHT_EXPORT") {
        let mut src: Vec<Tx> = match which.as_str() {
            "hi" => (0..w0 * w0).map(|t| { let (x, y) = (t % w0, t / w0);
                sample(&hi_t, w1, [(x as f32 + 0.5) / w0 as f32, (y as f32 + 0.5) / w0 as f32])
                    .or_else(|| nat_t.as_ref().map(|g| g[t]).filter(|g| g.ok)).unwrap_or_default() }).collect(),
            _ => nat_t.clone().expect("native bake required"),
        };
        let fixed = dead_fixup(&mut src, w0);
        dilate(&mut src, w0, 8); // gutters + thin charts the centre-sampled raster missed (the shipped atlas covers them)
        say!("export: dead-texel fixup replaced {fixed} texels");
        let nrm3 = |c: [f32; 3]| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        let k = src.iter().filter(|t| t.ok).map(|t| nrm3(t.dom).max(nrm3(t.fill))).fold(0.0f32, f32::max).clamp(1e-6, 64.0);
        let q8 = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        let (mut dm, mut sd) = (vec![0u8; w0 * w0 * 4], vec![0u8; 3 * w0 * w0 * 4]);
        for (t, x) in src.iter().enumerate() {
            // (dom bytes, vis, fill bytes, alpha bytes, intensity code)
            let (s0, vis, s2, al, code): ([u8; 3], f32, [u8; 3], [u8; 3], u8) = if x.ok {
                let mx = nrm3(x.dom).max(nrm3(x.fill)).max(1e-12);
                let code = q8(-(mx / k).ln() / 6.238325);
                let sc = k * (-6.238325 * code as f32 / 255.0).exp();
                ([0, 1, 2].map(|c| q8(x.dom[c] / sc)), x.vis, [0, 1, 2].map(|c| q8(x.fill[c] / sc)), [0, 1, 2].map(|c| q8(x.dt[c] * 0.5 + 0.5)), code)
            } else { ([0u8; 3], 0.0, [0u8; 3], [128u8; 3], 255u8) };
            dm[t * 4..t * 4 + 4].copy_from_slice(&[code, q8(vis), 0, 255]);
            let o0 = t * 4; let o1 = (w0 * w0 + t) * 4; let o2 = (2 * w0 * w0 + t) * 4;
            sd[o0..o0 + 4].copy_from_slice(&[s0[0], s0[1], s0[2], al[0]]);
            sd[o1..o1 + 4].copy_from_slice(&[128, 128, 128, al[1]]);
            sd[o2..o2 + 4].copy_from_slice(&[s2[0], s2[1], s2[2], al[2]]);
        }
        let base = out.join(format!("{stem}_inject_{which}"));
        std::fs::write(base.with_extension("dm.u8"), &dm).unwrap();
        std::fs::write(base.with_extension("sdm.u8"), &sd).unwrap();
        std::fs::write(base.with_extension("json"), format!("{{\"w\": {w0}, \"h\": {w0}, \"K\": {k}, \"which\": \"{which}\", \"dm_tag\": {}, \"shipped_K\": {k0}}}", tdm.0)).unwrap();
        let mut raw: Vec<u8> = Vec::with_capacity(w0 * w0 * 40);
        for t in &src { for v in t.dom.iter().chain(t.fill.iter()).chain(t.dt.iter()).chain(std::iter::once(&t.vis)) { raw.extend_from_slice(&v.to_le_bytes()); } }
        std::fs::write(base.with_extension("f32x10"), &raw).unwrap();
        say!("EXPORT ({which}) -> {}.{{dm.u8,sdm.u8,json,f32x10}}: {w0}x{w0}, K {k:.4} (shipped {k0:.4})", base.display());
    }
    // the shipped atlas is already dilated by the Tool; mark everything as valid (point decode above)
    let _ = &mut ship;

    // ---- 6. atlas-space images (lighting only, at each texel's own normal) ----
    let atlas_img = |g: &[Tx], w: usize, norms: &dyn Fn(usize) -> Option<[f32; 3]>, expo: f32| -> Vec<u8> {
        let mut px = vec![0u8; w * w * 3];
        for t in 0..w * w {
            let Some(n) = norms(t) else { continue };
            if !g[t].ok { continue; }
            let c = tm(shade(&g[t], Vec3::from(n), &sky), expo);
            px[t * 3..t * 3 + 3].copy_from_slice(&c);
        }
        px
    };
    // ---- 7. views ----
    let (iw, ih) = { let s = envs("HMS_RELIGHT_IMG", "800x450"); let v: Vec<usize> = s.split('x').filter_map(|x| x.parse().ok()).collect(); (v[0], v[1]) };
    let (mut lo, mut hi_b) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for m in meshes.iter().filter(|m| m.atlas && m.dm == tdm) { for p in &m.pos { lo = lo.min(Vec3::from(*p)); hi_b = hi_b.max(Vec3::from(*p)); } }
    let ctr = (lo + hi_b) * 0.5;
    let ext = hi_b - lo;
    let mut cams: Vec<(String, Cam)> = Vec::new();
    if let Ok(v) = std::env::var("HMS_RELIGHT_CAMS") {
        for (i, c) in v.split(';').enumerate() {
            let f: Vec<f32> = c.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if f.len() == 5 { cams.push((format!("view{i}"), cam(Vec3::new(f[0], f[1], f[2]), f[3], f[4], 75.0))); }
        }
    }
    if cams.is_empty() {
        // overview from a corner, looking at the centre
        let (oc, oe) = match roi { Some((c, r)) => (c, Vec3::splat(2.0 * r)), None => (ctr, ext) };
        let eye = oc + Vec3::new(-0.42 * oe.x, -0.42 * oe.y, 0.30 * oe.x.max(oe.y));
        let d = (oc - eye).normalize();
        cams.push(("overview".into(), cam(eye, d.y.atan2(d.x).to_degrees(), d.z.asin().to_degrees(), 70.0)));
        // eye-level views: candidate floor points (up-facing atlas triangles), each scored per yaw by how many of a
        // fan of rays hit the TARGET atlas between 2 and 45 wu; keep the 3 best, at least 10 wu apart
        let mut floor: Vec<Vec3> = Vec::new();
        for m in meshes.iter().filter(|m| m.atlas && m.dm == tdm && !m.transmit) {
            for t in m.idx.chunks_exact(3) {
                let (a, b, c) = (Vec3::from(m.pos[t[0] as usize]), Vec3::from(m.pos[t[1] as usize]), Vec3::from(m.pos[t[2] as usize]));
                let nn = (b - a).cross(c - a);
                if nn.length() > 0.5 && nn.normalize().z > 0.95 { floor.push((a + b + c) / 3.0); }
            }
        }
        if let Some((c, r)) = roi { floor.retain(|p| p.distance(c) < r * 0.7); }
        let stride = (floor.len() / 400).max(1);
        let cands: Vec<Vec3> = floor.iter().step_by(stride).copied().collect();
        let scored: Vec<(f32, Vec3, f32)> = lx::par_map(cands.len(), 4, |i| {
            let eye = cands[i] + Vec3::Z * 0.65;
            // must have headroom (not under a low ceiling)
            if bvh.closest(eye.into(), [0.0, 0.0, 1.0], 2.5, |_| false).is_some() { return (0.0, eye, 0.0); }
            let mut best = (0.0f32, 0.0f32);
            for k in 0..12 {
                let yaw = k as f32 * 30.0;
                let mut sc_ = 0.0f32;
                for j in 0..24 {
                    let a = (yaw + (j % 8) as f32 * 9.0 - 31.5).to_radians();
                    let pch = (-14.0 + (j / 8) as f32 * 8.0f32).to_radians();
                    let d = [pch.cos() * a.cos(), pch.cos() * a.sin(), pch.sin()];
                    if let Some(h) = bvh.closest(eye.into(), d, 45.0, |_| false) {
                        if h.t > 5.0 && scn.mats[scn.tri_mat[h.tri as usize] as usize].in_atlas { sc_ += 1.0; }
                    }
                }
                if sc_ > best.0 { best = (sc_, yaw); }
            }
            (best.0, eye, best.1)
        });
        let mut order: Vec<usize> = (0..scored.len()).collect();
        order.sort_by(|a, b| scored[*b].0.partial_cmp(&scored[*a].0).unwrap());
        let mut picked: Vec<Vec3> = Vec::new();
        for i in order {
            let (sc_, eye, yaw) = scored[i];
            if sc_ <= 0.0 || picked.iter().any(|p| p.distance(eye) < 10.0) { continue; }
            picked.push(eye);
            cams.push((format!("eye{}", picked.len() - 1), cam(eye, yaw, -4.0, 75.0)));
            if picked.len() == 3 { break; }
        }
    }
    // a uniform ambient for surfaces that are NOT in the target atlas (identical in every panel)
    let mut e_up = [0.0f32; 3];
    for r in &sky.sky { for c in 0..3 { e_up[c] += r.rgb[c] * r.omega * r.dir[2].max(0.0); } }
    let other_shade = |n: Vec3| -> [f32; 3] {
        let k = (0.5 + 0.5 * n.z) / std::f32::consts::PI;
        let mut e = [e_up[0] * k, e_up[1] * k, e_up[2] * k];
        if let Some(s) = sky.sun { let es = sky.sun_irradiance(); let ndl = n.dot(Vec3::from(s.dir)).max(0.0); for c in 0..3 { e[c] += es[c] * ndl / std::f32::consts::PI; } }
        e
    };
    let mut views_rep: Vec<String> = Vec::new();
    let mut expo_ref: Option<f32> = None;
    for (label, c) in &cams {
        // primary rays: hit, normal, uv2, albedo, in-target-atlas
        let hits: Vec<Option<(Vec3, [f32; 2], [f32; 3], bool)>> = lx::par_map(iw * ih, 256, |i| {
            let (x, y) = (i % iw, i / iw);
            let sx = ((x as f32 + 0.5) / iw as f32 * 2.0 - 1.0) * c.tan_half;
            let sy = (1.0 - (y as f32 + 0.5) / ih as f32 * 2.0) * c.tan_half * ih as f32 / iw as f32;
            let d = (c.fwd + c.right * sx + c.up * sy).normalize();
            let h = bvh.closest(c.eye.into(), d.into(), 1.0e5, |t| scn.mats[scn.tri_mat[t as usize] as usize].transmit.is_some())?;
            let t = scn.tris[h.tri as usize];
            let w0b = 1.0 - h.u - h.v;
            let ip = |a: [f32; 3], b: [f32; 3], cc: [f32; 3]| Vec3::from(a) * w0b + Vec3::from(b) * h.u + Vec3::from(cc) * h.v;
            let mut n = ip(scn.nrm[t[0] as usize], scn.nrm[t[1] as usize], scn.nrm[t[2] as usize]).normalize_or_zero();
            if n.dot(d) > 0.0 { n = -n; }
            let (ua, ub, uc) = (scn.uv[t[0] as usize], scn.uv[t[1] as usize], scn.uv[t[2] as usize]);
            let uv = [ua[0] * w0b + ub[0] * h.u + uc[0] * h.v, ua[1] * w0b + ub[1] * h.u + uc[1] * h.v];
            let m = &scn.mats[scn.tri_mat[h.tri as usize] as usize];
            Some((n, uv, m.albedo, m.in_atlas))
        });
        let n_hit = hits.iter().filter(|h| h.is_some()).count();
        let n_in = hits.iter().filter(|h| h.map_or(false, |h| h.3)).count();
        // per-pixel lighting for each panel
        let light = |which: usize| -> Vec<Option<([f32; 3], [f32; 3])>> {
            hits.iter().map(|h| {
                let (n, uv, al, inat) = (*h)?;
                let e = if inat {
                    let t = match which {
                        0 => sample(&ship, w0, uv),
                        1 => nat_t.as_ref().and_then(|g| sample(g, w0, uv)),
                        _ => sample(&hi_t, w1, uv).or_else(|| sample(&ship, w0, uv)),
                    };
                    match t { Some(t) => shade(&t, n, &sky), None => [0.0; 3] }
                } else { other_shade(n) };
                Some((e, [e[0] * al[0], e[1] * al[1], e[2] * al[2]]))
            }).collect()
        };
        let panels: Vec<Vec<Option<([f32; 3], [f32; 3])>>> = (0..3).map(light).collect();
        // exposure from the SHIPPED panel's lit pixels (log-average luminance -> key 0.18), shared by all panels and views
        let expo = *expo_ref.get_or_insert_with(|| {
            // the shipped panel's 90th-percentile luminance lands at 0.8 after the engine's sqrt tonemap
            let mut v: Vec<f32> = panels[0].iter().flatten().map(|p| lum(p.1)).filter(|l| *l > 1e-6).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p90 = v.get(v.len() * 9 / 10).copied().unwrap_or(1.0);
            0.64 / p90.max(1e-6)
        });
        for (kind, sel) in [("albedo", 1usize), ("lighting", 0usize)] {
            let e2 = if sel == 0 { expo * 0.5 } else { expo };
            let gap = 6;
            let tw = iw * 3 + gap * 2;
            let mut img = vec![40u8; tw * ih * 3];
            for (pi, p) in panels.iter().enumerate() {
                for (i, v) in p.iter().enumerate() {
                    let (x, y) = (i % iw, i / iw);
                    let c = match v { Some(v) => tm(if sel == 1 { v.1 } else { v.0 }, e2), None => [96, 112, 140] };
                    let o = (y * tw + pi * (iw + gap) + x) * 3;
                    img[o..o + 3].copy_from_slice(&c);
                }
            }
            write_png(&out.join(format!("{stem}_{label}_{kind}.png")), tw, ih, &img);
        }
        // ratio heatmap relit / shipped (lighting), log2 in [-2,2]: blue = darker, red = brighter
        let mut hm = vec![0u8; iw * ih * 3];
        let mut lrs: Vec<f32> = Vec::new();
        for i in 0..iw * ih {
            let (Some(a), Some(b)) = (panels[0][i], panels[2][i]) else { continue };
            if !hits[i].map_or(false, |h| h.3) { hm[i * 3..i * 3 + 3].copy_from_slice(&[60, 60, 60]); continue; }
            let (la, lb) = (lum(a.0), lum(b.0));
            if la <= 1e-6 || lb <= 1e-6 { continue; }
            let r = (lb / la).log2().clamp(-2.0, 2.0);
            lrs.push(r);
            let t = (r + 2.0) / 4.0;
            hm[i * 3..i * 3 + 3].copy_from_slice(&[(255.0 * t) as u8, (255.0 * (1.0 - (2.0 * t - 1.0).abs())) as u8, (255.0 * (1.0 - t)) as u8]);
        }
        write_png(&out.join(format!("{stem}_{label}_ratio.png")), iw, ih, &hm);
        lrs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pc = |f: f32| lrs.get(((lrs.len().max(1) - 1) as f32 * f) as usize).copied().unwrap_or(0.0);
        views_rep.push(format!("view {label}: eye ({:.1},{:.1},{:.1}) fwd ({:.2},{:.2},{:.2}); {:.0}% pixels hit, {:.0}% in the relit atlas; relit/shipped log2 lighting p10 {:+.2} median {:+.2} p90 {:+.2}",
            c.eye.x, c.eye.y, c.eye.z, c.fwd.x, c.fwd.y, c.fwd.z, 100.0 * n_hit as f32 / (iw * ih) as f32, 100.0 * n_in as f32 / (iw * ih) as f32, pc(0.1), pc(0.5), pc(0.9)));
    }
    for v in &views_rep { say!("{v}"); }
    // atlas-space comparison (lighting at the texel normal): shipped@w0, ours@w0, ours@w1 (upsampled shipped for the side-by-side)
    if let Some(expo) = expo_ref {
        let nat_norm = native_bake.as_ref().map(|b| b.gb_n.clone());
        let hi_norm = hi.gb_n.clone();
        let n_hi = |t: usize| -> Option<[f32; 3]> { let n = hi_norm[t]; if n == [0.0; 3] { None } else { Some(n) } };
        let img_hi = atlas_img(&hi_t, w1, &n_hi, expo * 0.5);
        write_png(&out.join(format!("{stem}_atlas_relit_{w1}.png")), w1, w1, &img_hi);
        // shipped at w0 using the hi-res texel normals (nearest) so uncovered gutters match
        let n_ship = |t: usize| -> Option<[f32; 3]> {
            let (x, y) = (t % w0, t / w0);
            if let Some(nn) = &nat_norm { let n = nn[t]; if n != [0.0; 3] { return Some(n); } }
            let (hx, hy) = (x * w1 / w0, y * w1 / w0);
            n_hi(hy * w1 + hx)
        };
        let img_ship = atlas_img(&ship, w0, &n_ship, expo * 0.5);
        write_png(&out.join(format!("{stem}_atlas_shipped_{w0}.png")), w0, w0, &img_ship);
        if let Some(g) = &nat_t { let img = atlas_img(g, w0, &n_ship, expo * 0.5); write_png(&out.join(format!("{stem}_atlas_ours_{w0}.png")), w0, w0, &img); }
        say!("exposure (shared): {expo:.4} (albedo panels), {:.4} (lighting panels)", expo * 0.5);
    }
    // raw relit atlas (decoded floats) for later encoding: per texel dom rgb, fill rgb, dir*t xyz, vis
    {
        let mut raw: Vec<u8> = Vec::with_capacity(w1 * w1 * 40);
        for t in &hi.tex { for v in t.dom.iter().chain(t.fill.iter()).chain(t.dt.iter()).chain(std::iter::once(&t.vis)) { raw.extend_from_slice(&v.to_le_bytes()); } }
        let p = out.join(format!("{stem}_relit_{w1}.f32x10"));
        std::fs::write(&p, &raw).unwrap();
        say!("raw relit atlas: {} ({w1}x{w1} x 10 f32: dom rgb, fill rgb, dir*t, vis; K {:.3})", p.display(), hi.k);
    }
    std::fs::write(out.join(format!("{stem}_report.txt")), &rep).unwrap();
    let _ = nat_t.take();
}
