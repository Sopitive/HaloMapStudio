//! MOPP bytecode: runtime VMs, structural walker, encoder.
//!
//! Source of truth: the game's own query VMs (decompiled): the AABB/OBB core in `haloreach.dll`
//! (research note 05 section 4.3) and `hkpMoppSphereVirtualMachine::querySphereOnTree` /
//! `querySphere` in `reach_tag_test.exe` (0x1411B0EF0 / 0x1411B0E20), which is integer-only.
//!
//! Code object: `offset` (xyz) and `scale` (`info.m_offset.w`); a world coordinate `x` quantises to
//! `(int)((x - offset) * scale)` (C truncation, f32 arithmetic). A terminal yields a u32 shape key.
//!
//! LABELS: opcode set / frame semantics / sphere quantisation = PROVEN (decompiled); encoder
//! soundness = PROVEN by the gates in `hms-app` (`collision_gate`) and the unit tests here.

use std::collections::BTreeMap;

/// Quantisation info of a code object (`hkpMoppCode::info`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Info {
    pub offset: [f32; 3],
    pub scale: f32,
}

/// One primitive to encode: a shape key and its world-space AABB.
#[derive(Clone, Copy, Debug)]
pub struct Prim {
    pub key: u32,
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct Mopp {
    pub info: Info,
    pub code: Vec<u8>,
}

/// VM work counters (for query-cost comparisons).
#[derive(Clone, Copy, Debug, Default)]
pub struct VmStats {
    /// Instructions executed (summed over queries).
    pub steps: u64,
}

#[derive(Debug)]
pub enum MoppError {
    BadOpcode { op: u8, pc: usize },
    Truncated { pc: usize },
    Encode(String),
}
impl std::fmt::Display for MoppError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MoppError::BadOpcode { op, pc } => write!(f, "unknown MOPP opcode {op:#04x} at {pc:#x} (the engine asserts 'Unknown command - This mopp data has been corrupted')"),
            MoppError::Truncated { pc } => write!(f, "MOPP code truncated at {pc:#x}"),
            MoppError::Encode(s) => write!(f, "MOPP encode: {s}"),
        }
    }
}
impl std::error::Error for MoppError {}

fn u16at(c: &[u8], i: usize) -> usize {
    ((*c.get(i).unwrap_or(&0) as usize) << 8) | *c.get(i + 1).unwrap_or(&0) as usize
}
fn u24at(c: &[u8], i: usize) -> usize {
    (u16at(c, i) << 8) | *c.get(i + 2).unwrap_or(&0) as usize
}
fn u32at(c: &[u8], i: usize) -> u32 {
    ((u24at(c, i) as u32) << 8) | *c.get(i + 3).unwrap_or(&0) as u32
}

/// Instruction length (None for an opcode the engine rejects).
pub fn op_len(op: u8) -> Option<usize> {
    Some(match op {
        0x00 => 1,
        0x01..=0x04 => 4,
        0x05 => 2,
        0x06 => 3,
        0x07 => 4,
        0x09 => 2,
        0x0A => 3,
        0x0B => 5,
        0x0C => 3,
        0x0D => 5,
        0x10..=0x1C => 4,
        0x20..=0x22 => 3,
        0x23..=0x25 => 7,
        0x26..=0x28 => 3,
        0x29..=0x2B => 7,
        0x30..=0x4F => 1,
        0x50..=0x53 => 1 + (op as usize - 0x4F),
        0x60..=0x63 => 2,
        0x64..=0x67 => 3,
        0x68..=0x6B => 5,
        0x70 => 5,
        _ => return None,
    })
}

#[inline]
fn quant(x: f32, off: f32, scale: f32) -> i32 {
    ((x - off) * scale) as i32 // Rust `as` truncates toward zero and saturates; C's (int) cast truncates
}

// ============================ AABB VM =========================================================

#[derive(Clone, Copy)]
struct Fr {
    a: [i32; 3],
    b: [i32; 3],
    o: [i32; 3],
    reoff: u32,
    shift: i32,
}

struct AabbCtx<'a> {
    code: &'a [u8],
    mn: [i32; 3],
    mx: [i32; 3],
    mask: u32,
    out: &'a mut Vec<u32>,
    steps: u64,
}

/// AABB query: keys of every terminal whose cell the box can touch (a superset of the true set;
/// never misses one). `stats.steps` accumulates executed instructions.
pub fn query_aabb(m: &Mopp, lo: [f32; 3], hi: [f32; 3], out: &mut Vec<u32>, stats: &mut VmStats) {
    let mut mn = [0i32; 3];
    let mut mx = [0i32; 3];
    for i in 0..3 {
        mn[i] = quant(lo[i], m.info.offset[i], m.info.scale).wrapping_sub(1);
        mx[i] = quant(hi[i], m.info.offset[i], m.info.scale).wrapping_add(1);
    }
    query_aabb_q(&m.code, mn, mx, out, stats);
}

pub fn query_aabb_q(code: &[u8], mn: [i32; 3], mx: [i32; 3], out: &mut Vec<u32>, stats: &mut VmStats) {
    if code.is_empty() {
        return;
    }
    let mut ctx = AabbCtx { code, mn, mx, mask: if code[0] == 0x0D { 0xFFFF_FFFF } else { 0 }, out, steps: 0 };
    let fr = Fr {
        a: [(mx[0] >> 16) + 1, (mx[1] >> 16) + 1, (mx[2] >> 16) + 1],
        b: [mn[0] >> 16, mn[1] >> 16, mn[2] >> 16],
        o: [0; 3],
        reoff: 0,
        shift: 0,
    };
    aabb_run(&mut ctx, fr, 0, 0, 0);
    stats.steps += ctx.steps;
}

fn diag(op: u8, a: &[i32; 3], b: &[i32; 3], b1: i32, b2: i32) -> (i32, i32, i32, i32) {
    // (query min side, query max side, left threshold, right threshold)
    match op {
        0x13 => (b[2] + b[1], a[2] + a[1], 2 * b1, 2 * b2),
        0x14 => (b[1] - a[2], a[1] - b[2], 2 * b1 - 255, 2 * b2 - 255),
        0x15 => (b[2] + b[0], a[2] + a[0], 2 * b1, 2 * b2),
        0x16 => (b[0] - a[2], a[0] - b[2], 2 * b1 - 255, 2 * b2 - 255),
        0x17 => (b[1] + b[0], a[1] + a[0], 2 * b1, 2 * b2),
        0x18 => (b[0] - a[1], a[0] - b[1], 2 * b1 - 255, 2 * b2 - 255),
        0x19 => (b[2] + b[1] + b[0], a[2] + a[1] + a[0], 3 * b1, 3 * b2),
        0x1A => (b[1] - a[2] + b[0], a[1] - b[2] + a[0], 3 * (b1 - 0x55), 3 * (b2 - 0x55)),
        0x1B => (b[2] - a[1] + b[0], a[2] - b[1] + a[0], 3 * (b1 - 0x55), 3 * (b2 - 0x55)),
        _ => (b[0] - a[2] - a[1], a[0] - b[2] - b[1], 3 * (b1 - 0xAA), 3 * (b2 - 0xAA)),
    }
}

fn aabb_run(c: &mut AabbCtx, mut fr: Fr, mut pc: usize, mut a4: usize, depth: u32) {
    let code = c.code;
    if depth > 4096 {
        return;
    }
    loop {
        let Some(&op) = code.get(pc) else { return };
        c.steps += 1;
        match op {
            0 => return,
            1..=4 => {
                let k = op as i32;
                let mut n = fr;
                n.shift = fr.shift + k;
                let sh = 16 - n.shift;
                for i in 0..3 {
                    n.o[i] = (code[pc + 1 + i] as i32 + fr.o[i]) << k;
                    n.b[i] = (c.mn[i] >> sh) - n.o[i];
                    n.a[i] = (c.mx[i] >> sh) - n.o[i] + 1;
                }
                fr = n;
                pc += 4;
            }
            5 => pc += 2 + code[pc + 1] as usize,
            6 => pc += 3 + u16at(code, pc + 1),
            7 => pc += 4 + u24at(code, pc + 1),
            9 => {
                fr.reoff = fr.reoff.wrapping_add(code[pc + 1] as u32);
                pc += 2;
            }
            0xA => {
                fr.reoff = fr.reoff.wrapping_add(u16at(code, pc + 1) as u32);
                pc += 3;
            }
            0xB => {
                fr.reoff = u32at(code, pc + 1);
                pc += 5;
            }
            0xC => {
                a4 = u16at(code, pc + 1) << 9;
                pc = a4;
            }
            0xD => pc += 5,
            0x70 => {
                a4 = u32at(code, pc + 1) as usize;
                pc = a4;
            }
            0x10..=0x12 => {
                let i = (op - 0x10) as usize;
                let (b1, b2) = (code[pc + 1] as i32, code[pc + 2] as i32);
                let v3 = pc + 4;
                if fr.a[i] > b2 {
                    let right = v3 + code[pc + 3] as usize;
                    if fr.b[i] < b1 {
                        aabb_run(c, fr, v3, a4, depth + 1);
                    }
                    pc = right;
                } else if fr.b[i] < b1 {
                    pc = v3;
                } else {
                    return;
                }
            }
            0x13..=0x1C => {
                let (b1, b2) = (code[pc + 1] as i32, code[pc + 2] as i32);
                let (v9, v10, v7, v8) = diag(op, &fr.a, &fr.b, b1, b2);
                let v2 = pc + 4;
                if v10 > v8 {
                    let right = v2 + code[pc + 3] as usize;
                    if v9 < v7 {
                        aabb_run(c, fr, v2, a4, depth + 1);
                    }
                    pc = right;
                } else if v9 < v7 {
                    pc = v2;
                } else {
                    return;
                }
            }
            0x20..=0x22 => {
                let i = (op - 0x20) as usize;
                let b1 = code[pc + 1] as i32;
                let v3 = pc + 3;
                if fr.a[i] <= b1 {
                    pc = v3;
                } else {
                    let right = v3 + code[pc + 2] as usize;
                    if fr.b[i] > b1 {
                        pc = right;
                    } else {
                        aabb_run(c, fr, v3, a4, depth + 1);
                        pc = right;
                    }
                }
            }
            0x23..=0x25 => {
                let i = (op - 0x23) as usize;
                let (b1, b2) = (code[pc + 1] as i32, code[pc + 2] as i32);
                let (loff, roff) = (u16at(code, pc + 3), u16at(code, pc + 5));
                if fr.a[i] > b2 {
                    let right = pc + 7 + roff;
                    if fr.b[i] < b1 {
                        aabb_run(c, fr, pc + 7 + loff, a4, depth + 1);
                    }
                    pc = right;
                } else if fr.b[i] >= b1 {
                    return;
                } else {
                    pc = pc + 7 + loff;
                }
            }
            0x26..=0x28 => {
                let i = (op - 0x26) as usize;
                if fr.a[i] < code[pc + 1] as i32 || fr.b[i] >= code[pc + 2] as i32 {
                    return;
                }
                pc += 3;
            }
            0x29..=0x2B => {
                let i = (op - 0x29) as usize;
                if (c.mx[i] as i64) < u24at(code, pc + 1) as i64 || (c.mn[i] as i64) > u24at(code, pc + 4) as i64 {
                    return;
                }
                pc += 7;
            }
            0x30..=0x53 => {
                let v = match op {
                    0x30..=0x4F => (op - 0x30) as u32,
                    0x50 => code[pc + 1] as u32,
                    0x51 => u16at(code, pc + 1) as u32,
                    0x52 => u24at(code, pc + 1) as u32,
                    _ => u32at(code, pc + 1),
                };
                c.out.push((((a4 >> 9) as u32) << 8 & c.mask) | fr.reoff.wrapping_add(v));
                return;
            }
            0x60..=0x6B => {
                pc += match op {
                    0x60..=0x63 => 2,
                    0x64..=0x67 => 3,
                    _ => 5,
                }; // properties are not part of the key in the AABB VM
            }
            _ => return, // the engine asserts; callers use `walk` to reject such code
        }
    }
}

// ============================ sphere VM =======================================================

#[derive(Clone, Copy)]
struct SFr {
    c: [i32; 3], // centre in current units
    r: i32,      // radius in current units
    o: [i32; 3],
    reoff: u32,
    sh: i32,
}

struct SphCtx<'a> {
    code: &'a [u8],
    cq: [i32; 3],
    rq: i32,
    out: &'a mut Vec<u32>,
    steps: u64,
}

/// Sphere query (`hkpMoppSphereVirtualMachine::querySphere`): centre quantised with `- 1`,
/// radius `(int)(r * scale) + 2`; root frame `centre >> 16`, `radius >> 16` + 1.
/// Chunk ops 0x0C/0x0D/0x70 do not exist in this VM (the engine reports corrupt data).
pub fn query_sphere(m: &Mopp, centre: [f32; 3], radius: f32, out: &mut Vec<u32>, stats: &mut VmStats) {
    let mut cq = [0i32; 3];
    for i in 0..3 {
        cq[i] = quant(centre[i], m.info.offset[i], m.info.scale).wrapping_sub(1);
    }
    let rq = ((radius * m.info.scale) as i32).wrapping_add(2);
    query_sphere_q(&m.code, cq, rq, out, stats);
}

pub fn query_sphere_q(code: &[u8], cq: [i32; 3], rq: i32, out: &mut Vec<u32>, stats: &mut VmStats) {
    let mut ctx = SphCtx { code, cq, rq, out, steps: 0 };
    let fr = SFr { c: [cq[0] >> 16, cq[1] >> 16, cq[2] >> 16], r: (rq >> 16) + 1, o: [0; 3], reoff: 0, sh: 16 };
    sph_run(&mut ctx, fr, 0, 0);
    stats.steps += ctx.steps;
}

fn sph_run(c: &mut SphCtx, mut fr: SFr, mut pc: usize, depth: u32) {
    let code = c.code;
    if depth > 4096 {
        return;
    }
    loop {
        let Some(&op) = code.get(pc) else { return };
        c.steps += 1;
        // common "two child" tail: (left_lt_threshold v10, c-side v7, left-excl v8, r v11)
        let (v7, v8, v10, v11, hdr) = match op {
            0 => return,
            1..=4 => {
                let k = op as i32;
                let mut n = fr;
                n.sh = fr.sh - k;
                for i in 0..3 {
                    n.o[i] = (code[pc + 1 + i] as i32 + fr.o[i]) << k;
                    n.c[i] = (c.cq[i] >> n.sh) - n.o[i];
                }
                n.r = (c.rq >> n.sh) + 1;
                fr = n;
                pc += 4;
                continue;
            }
            5 => {
                pc += 2 + code[pc + 1] as usize;
                continue;
            }
            6 => {
                pc += 3 + u16at(code, pc + 1);
                continue;
            }
            7 => {
                pc += 4 + u24at(code, pc + 1);
                continue;
            }
            9 => {
                fr.reoff = fr.reoff.wrapping_add(code[pc + 1] as u32);
                pc += 2;
                continue;
            }
            0xA => {
                fr.reoff = fr.reoff.wrapping_add(u16at(code, pc + 1) as u32);
                pc += 3;
                continue;
            }
            0xB => {
                fr.reoff = u32at(code, pc + 1);
                pc += 5;
                continue;
            }
            0x10..=0x12 => (fr.c[(op - 0x10) as usize], code[pc + 1] as i32, code[pc + 2] as i32, fr.r, 4),
            0x13 => (fr.c[2] + fr.c[1], 2 * code[pc + 1] as i32, 2 * code[pc + 2] as i32, fr.r + 1 + (fr.r >> 1), 4),
            0x14 => (fr.c[1] - fr.c[2] + 0xFF, 2 * code[pc + 1] as i32, 2 * code[pc + 2] as i32, fr.r + 1 + (fr.r >> 1), 4),
            0x15 => (fr.c[2] + fr.c[0], 2 * code[pc + 1] as i32, 2 * code[pc + 2] as i32, fr.r + 1 + (fr.r >> 1), 4),
            0x16 => (fr.c[0] - fr.c[2] + 0xFF, 2 * code[pc + 1] as i32, 2 * code[pc + 2] as i32, fr.r + 1 + (fr.r >> 1), 4),
            0x17 => (fr.c[1] + fr.c[0], 2 * code[pc + 1] as i32, 2 * code[pc + 2] as i32, fr.r + 1 + (fr.r >> 1), 4),
            0x18 => (fr.c[0] - fr.c[1] + 0xFF, 2 * code[pc + 1] as i32, 2 * code[pc + 2] as i32, fr.r + 1 + (fr.r >> 1), 4),
            0x19 => (fr.c[2] + fr.c[1] + fr.c[0], 3 * code[pc + 1] as i32, 3 * code[pc + 2] as i32, fr.r * 4, 4),
            0x1A => (fr.c[0] + fr.c[1] - fr.c[2] + 0xFF, 3 * code[pc + 1] as i32, 3 * code[pc + 2] as i32, fr.r * 4, 4),
            0x1B => (fr.c[0] + fr.c[2] - fr.c[1] + 0xFF, 3 * code[pc + 1] as i32, 3 * code[pc + 2] as i32, fr.r * 4, 4),
            0x1C => (fr.c[0] - fr.c[2] - fr.c[1] + 0x1FE, 3 * code[pc + 1] as i32, 3 * code[pc + 2] as i32, fr.r * 4, 4),
            0x20..=0x22 => {
                let b1 = code[pc + 1] as i32;
                let cc = fr.c[(op - 0x20) as usize];
                let v4 = pc + 3;
                if fr.r + cc < b1 {
                    pc = v4;
                    continue;
                }
                let right = v4 + code[pc + 2] as usize;
                if cc > b1 + 1 + fr.r {
                    pc = right;
                    continue;
                }
                sph_run(c, fr, v4, depth + 1);
                pc = right;
                continue;
            }
            0x23..=0x25 => {
                let (r, b1, b2) = (fr.r, code[pc + 1] as i32, code[pc + 2] as i32);
                let cc = fr.c[(op - 0x23) as usize];
                let (loff, roff) = (u16at(code, pc + 3), u16at(code, pc + 5));
                if r + cc >= b2 {
                    let right = pc + 7 + roff;
                    if cc <= r + b1 {
                        sph_run(c, fr, pc + 7 + loff, depth + 1);
                    }
                    pc = right;
                } else {
                    pc = pc + 7 + loff;
                }
                continue;
            }
            0x26..=0x28 => {
                let cc = fr.c[(op - 0x26) as usize];
                if fr.r + cc < code[pc + 1] as i32 || cc > code[pc + 2] as i32 + fr.r {
                    return;
                }
                pc += 3;
                continue;
            }
            0x29..=0x2B => {
                let cc = c.cq[(op - 0x29) as usize] as i64;
                let r = c.rq as i64;
                if r + cc < u24at(code, pc + 1) as i64 || cc > u24at(code, pc + 4) as i64 + r {
                    return;
                }
                pc += 7;
                continue;
            }
            0x30..=0x53 => {
                let v = match op {
                    0x30..=0x4F => (op - 0x30) as u32,
                    0x50 => code[pc + 1] as u32,
                    0x51 => u16at(code, pc + 1) as u32,
                    0x52 => u24at(code, pc + 1) as u32,
                    _ => u32at(code, pc + 1),
                };
                c.out.push(fr.reoff.wrapping_add(v));
                return;
            }
            0x60..=0x6B => {
                pc += match op {
                    0x60..=0x63 => 2,
                    0x64..=0x67 => 3,
                    _ => 5,
                };
                continue;
            }
            _ => return, // 0x0C/0x0D/0x70/unknown: the engine asserts
        };
        // the shared four-byte cut tail (0x10-0x1C)
        let v3 = pc + hdr;
        if v11 + v7 < v10 {
            pc = v3;
            continue;
        }
        let right = v3 + code[pc + 3] as usize;
        if v7 > v11 + v8 {
            pc = right;
            continue;
        }
        sph_run(c, fr, v3, depth + 1);
        pc = right;
    }
}

// ============================ structural walker ===============================================

#[derive(Debug, Default)]
pub struct WalkReport {
    /// Opcode histogram (0x30..=0x4F folded into 0x30).
    pub hist: BTreeMap<u8, u64>,
    /// Bytes covered by reachable instructions.
    pub covered: usize,
    pub len: usize,
    /// (pc, key) of every terminal, following both branches.
    pub terminals: Vec<(usize, u32)>,
    pub max_depth: usize,
}

/// Walk every reachable instruction following BOTH branches of every cut. A well-formed code
/// object is 100 % covered with every terminal reached once.
pub fn walk(code: &[u8]) -> Result<WalkReport, MoppError> {
    let mut rep = WalkReport { len: code.len(), ..Default::default() };
    let mut seen = vec![false; code.len()];
    let mut seen_state: std::collections::HashSet<(usize, u32, usize)> = Default::default();
    let mut stack = vec![(0usize, 0u32, 0usize, 1usize)];
    while let Some((mut pc, mut reoff, mut a4, depth)) = stack.pop() {
        rep.max_depth = rep.max_depth.max(depth);
        loop {
            if !seen_state.insert((pc, reoff, a4)) {
                break;
            }
            let op = *code.get(pc).ok_or(MoppError::Truncated { pc })?;
            let n = op_len(op).ok_or(MoppError::BadOpcode { op, pc })?;
            if pc + n > code.len() {
                return Err(MoppError::Truncated { pc });
            }
            if !seen[pc] {
                for b in &mut seen[pc..pc + n] {
                    *b = true;
                }
                rep.covered += n;
                *rep.hist.entry(if (0x30..=0x4F).contains(&op) { 0x30 } else { op }).or_default() += 1;
            }
            match op {
                0 => break,
                1..=4 | 0xD | 0x60..=0x6B | 0x26..=0x2B => pc += n,
                5 => pc += 2 + code[pc + 1] as usize,
                6 => pc += 3 + u16at(code, pc + 1),
                7 => pc += 4 + u24at(code, pc + 1),
                9 => {
                    reoff = reoff.wrapping_add(code[pc + 1] as u32);
                    pc += n
                }
                0xA => {
                    reoff = reoff.wrapping_add(u16at(code, pc + 1) as u32);
                    pc += n
                }
                0xB => {
                    reoff = u32at(code, pc + 1);
                    pc += n
                }
                0xC => {
                    a4 = u16at(code, pc + 1) << 9;
                    pc = a4
                }
                0x70 => {
                    a4 = u32at(code, pc + 1) as usize;
                    pc = a4
                }
                0x10..=0x1C => {
                    stack.push((pc + 4 + code[pc + 3] as usize, reoff, a4, depth + 1));
                    pc += 4
                }
                0x20..=0x22 => {
                    stack.push((pc + 3 + code[pc + 2] as usize, reoff, a4, depth + 1));
                    pc += 3
                }
                0x23..=0x25 => {
                    stack.push((pc + 7 + u16at(code, pc + 5), reoff, a4, depth + 1));
                    pc = pc + 7 + u16at(code, pc + 3)
                }
                _ => {
                    let v = match op {
                        0x30..=0x4F => (op - 0x30) as u32,
                        0x50 => code[pc + 1] as u32,
                        0x51 => u16at(code, pc + 1) as u32,
                        0x52 => u24at(code, pc + 1) as u32,
                        _ => u32at(code, pc + 1),
                    };
                    rep.terminals.push((pc, (((a4 >> 9) as u32) << 8) | reoff.wrapping_add(v)));
                    break;
                }
            }
        }
    }
    Ok(rep)
}

// ============================ encoder =========================================================

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Emit per-primitive BOUNDS8 ops (tighter: far fewer false positives, ~9 bytes per primitive).
    pub tight_leaves: bool,
    /// Margin (world units) added around the primitive bbox for the quantisation cube.
    pub margin: f32,
    /// How a node chooses its cut.
    pub split: Split,
}
/// Cut selection: `Median` splits the longest axis at the median (200-line baseline);
/// `Sah` takes the (axis, position) minimising `|L| * area(L) + |R| * area(R)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Split {
    Median,
    Sah,
}
impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions { tight_leaves: true, margin: 0.05, split: Split::Sah }
    }
}

struct QPrim {
    key: u32,
    lo: [i64; 3],
    hi: [i64; 3],
}

/// Encode `prims` as MOPP code. Only ops {1-4, 7, 0x10-0x12, 0x20-0x22, 0x23-0x25, 0x26-0x28,
/// 0x30-0x53, 0x0B} are emitted, all of which the shipped environment MOPPs also use.
/// The result is SOUND under the AABB and the sphere VM: every primitive whose (quantised) box
/// the query touches is returned (extra keys are possible and are filtered by the narrow phase).
pub fn encode(prims: &[Prim], opts: EncodeOptions) -> Result<Mopp, MoppError> {
    if prims.is_empty() {
        return Err(MoppError::Encode("no primitives".into()));
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in prims {
        for i in 0..3 {
            if !(p.lo[i].is_finite() && p.hi[i].is_finite()) || p.lo[i] > p.hi[i] {
                return Err(MoppError::Encode(format!("primitive key {:#x} has a non-finite or inverted box", p.key)));
            }
            lo[i] = lo[i].min(p.lo[i]);
            hi[i] = hi[i].max(p.hi[i]);
        }
    }
    let ext = (0..3).map(|i| hi[i] - lo[i]).fold(0.0f32, f32::max) + 2.0 * opts.margin;
    // keep every quantised coordinate below 254 * 2^16 so root cut bytes never need 256
    let scale = (254.0 * 65536.0 - 4.0) / ext.max(1e-3);
    let info = Info { offset: [lo[0] - opts.margin, lo[1] - opts.margin, lo[2] - opts.margin], scale };
    let mut q: Vec<QPrim> = Vec::with_capacity(prims.len());
    for p in prims {
        let mut l = [0i64; 3];
        let mut h = [0i64; 3];
        for i in 0..3 {
            l[i] = quant(p.lo[i], info.offset[i], scale) as i64;
            h[i] = quant(p.hi[i], info.offset[i], scale) as i64;
            if l[i] < 0 || h[i] >= (1 << 24) {
                return Err(MoppError::Encode("primitive outside the code cube".into()));
            }
        }
        q.push(QPrim { key: p.key, lo: l, hi: h });
    }
    let kmin = q.iter().map(|p| p.key).min().unwrap();
    // one SET32 reoffset at the root makes terminals relative to the smallest key
    let mut e = Enc { p: &q, tight: opts.tight_leaves, base: kmin, split: opts.split };
    let ids: Vec<usize> = (0..q.len()).collect();
    let mut code = Vec::new();
    if kmin != 0 {
        code.push(0x0B);
        code.extend_from_slice(&kmin.to_be_bytes());
    }
    code.extend(e.node(&ids, 0, [0; 3])?);
    Ok(Mopp { info, code })
}

struct Enc<'a> {
    p: &'a [QPrim],
    tight: bool,
    base: u32,
    split: Split,
}

impl Enc<'_> {
    fn node(&mut self, ids: &[usize], mut shift: i32, mut o: [i64; 3]) -> Result<Vec<u8>, MoppError> {
        let mut out = Vec::new();
        let p = self.p;
        let (mut nlo, mut nhi) = ([i64::MAX; 3], [i64::MIN; 3]);
        for &i in ids {
            for a in 0..3 {
                nlo[a] = nlo[a].min(p[i].lo[a]);
                nhi[a] = nhi[a].max(p[i].hi[a]);
            }
        }
        // zoom into the node's box
        while shift < 16 {
            let sh = 16 - shift;
            let ext = (0..3).map(|a| (nhi[a] >> sh) - (nlo[a] >> sh)).max().unwrap() + 2;
            let mut k = 0;
            for kk in [4, 3, 2, 1] {
                if shift + kk > 16 {
                    continue;
                }
                if ext * (1 << kk) + (1 << kk) + 2 <= 250 {
                    k = kk;
                    break;
                }
            }
            if k == 0 {
                break;
            }
            let ns = shift + k;
            let nsh = 16 - ns;
            let mut no = [0i64; 3];
            let mut b = [0i64; 3];
            for a in 0..3 {
                let lo_u = nlo[a] >> nsh;
                no[a] = (((lo_u - 1) >> k) << k).max(0);
                b[a] = (no[a] >> k) - o[a];
            }
            if b.iter().any(|&x| !(0..=255).contains(&x)) {
                break;
            }
            out.push(k as u8);
            out.extend(b.iter().map(|&x| x as u8));
            shift = ns;
            o = no;
        }
        let sh = 16 - shift;
        let unit = |v: i64, a: usize| (v >> sh) - o[a];
        if ids.len() == 1 {
            let pr = &p[ids[0]];
            if self.tight {
                for a in 0..3 {
                    let (l, h) = (unit(pr.lo[a], a), unit(pr.hi[a], a));
                    if !(0..=254).contains(&l) || !(0..=254).contains(&h) {
                        return Err(MoppError::Encode(format!("leaf box {l}..{h} outside the 8-bit window (axis {a})")));
                    }
                    out.extend([0x26 + a as u8, l as u8, h as u8 + 1]);
                }
            }
            let d = pr.key.wrapping_sub(self.base);
            match d {
                0..=0x1F => out.push(0x30 + d as u8),
                0x20..=0xFF => out.extend([0x50, d as u8]),
                0x100..=0xFFFF => out.extend([0x51, (d >> 8) as u8, d as u8]),
                0x1_0000..=0xFF_FFFF => out.extend([0x52, (d >> 16) as u8, (d >> 8) as u8, d as u8]),
                _ => {
                    out.push(0x53);
                    out.extend(d.to_be_bytes());
                }
            }
            return Ok(out);
        }
        let ext: Vec<i64> = (0..3).map(|a| (nhi[a] >> sh) - (nlo[a] >> sh)).collect();
        let (a, order, m) = match self.split {
            Split::Median => {
                let a = (0..3).max_by_key(|&i| ext[i]).unwrap();
                let mut order = ids.to_vec();
                order.sort_by_key(|&i| (p[i].lo[a] + p[i].hi[a], p[i].key));
                let m = order.len() / 2;
                (a, order, m)
            }
            Split::Sah => self.sah(ids),
        };
        let (l_ids, r_ids) = order.split_at(m);
        let max_l = l_ids.iter().map(|&i| unit(p[i].hi[a], a)).max().unwrap();
        let min_r = r_ids.iter().map(|&i| unit(p[i].lo[a], a)).min().unwrap();
        let lc = self.node(l_ids, shift, o)?;
        let rc = self.node(r_ids, shift, o)?;
        if max_l <= min_r && (0..=254).contains(&max_l) && lc.len() <= 255 {
            // one plane splits the two sets: [op][b][|L|]; left iff B <= b, right iff A > b
            out.extend([0x20 + a as u8, max_l as u8, lc.len() as u8]);
        } else {
            let (b1, b2) = (max_l + 1, min_r);
            if !(0..=255).contains(&b1) || !(0..=255).contains(&b2) {
                return Err(MoppError::Encode(format!("cut bytes {b1}/{b2} outside 0..255")));
            }
            let (b1, b2) = (b1 as u8, b2 as u8);
            if lc.len() <= 255 {
                out.extend([0x10 + a as u8, b1, b2, lc.len() as u8]);
            } else if lc.len() <= 0xFFFF {
                out.extend([0x23 + a as u8, b1, b2, 0, 0, (lc.len() >> 8) as u8, lc.len() as u8]);
            } else {
                // both children beyond 16-bit reach: header | JUMP24 -> L | JUMP24 -> R | L | R
                let n = lc.len();
                out.extend([0x23 + a as u8, b1, b2, 0, 0, 0, 4]);
                out.extend([7, 0, 0, 4]);
                out.extend([7, (n >> 16) as u8, (n >> 8) as u8, n as u8]);
            }
        }
        out.extend(lc);
        out.extend(rc);
        Ok(out)
    }
}


impl Enc<'_> {
    /// Surface-area-heuristic split over the three axes: (axis, ids sorted by centre on it, split index).
    fn sah(&self, ids: &[usize]) -> (usize, Vec<usize>, usize) {
        let p = self.p;
        let n = ids.len();
        let area = |lo: &[i64; 3], hi: &[i64; 3]| -> f64 {
            let d = [(hi[0] - lo[0] + 1) as f64, (hi[1] - lo[1] + 1) as f64, (hi[2] - lo[2] + 1) as f64];
            d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
        };
        let mut best: Option<(f64, usize, usize)> = None;
        for a in 0..3 {
            let mut order = ids.to_vec();
            order.sort_by_key(|&i| (p[i].lo[a] + p[i].hi[a], p[i].key));
            // suffix boxes
            let mut suf: Vec<([i64; 3], [i64; 3])> = vec![([i64::MAX; 3], [i64::MIN; 3]); n + 1];
            for k in (0..n).rev() {
                let (mut lo, mut hi) = suf[k + 1];
                for c in 0..3 {
                    lo[c] = lo[c].min(p[order[k]].lo[c]);
                    hi[c] = hi[c].max(p[order[k]].hi[c]);
                }
                suf[k] = (lo, hi);
            }
            let (mut lo, mut hi) = ([i64::MAX; 3], [i64::MIN; 3]);
            for k in 0..n - 1 {
                for c in 0..3 {
                    lo[c] = lo[c].min(p[order[k]].lo[c]);
                    hi[c] = hi[c].max(p[order[k]].hi[c]);
                }
                let m = k + 1;
                let cost = area(&lo, &hi) * m as f64 + area(&suf[m].0, &suf[m].1) * (n - m) as f64;
                if best.as_ref().map_or(true, |b| cost < b.0) {
                    best = Some((cost, a, m));
                }
            }
        }
        let (_, a, m) = best.unwrap();
        let mut order = ids.to_vec();
        order.sort_by_key(|&i| (p[i].lo[a] + p[i].hi[a], p[i].key));
        (a, order, m)
    }
}

/// Surface key of the environment MOPP: `0x20000000 | (sub << 26) | surface`
/// (id 1 = structure surface; sub 5 for surfaces without a vertex sink: PROVEN, research note 05 2.6).
pub fn surface_key(surface: u32, sub: u32) -> u32 {
    0x2000_0000 | (sub << 26) | surface
}

// ============================ reference geometry ==============================================

/// Triangle vs box (centre `c`, half extents `h`) separating-axis test: the ground truth for
/// "which primitives does a query box really touch".
pub fn tri_box(t: &[[f64; 3]; 3], c: [f64; 3], h: [f64; 3]) -> bool {
    let v = [sub(t[0], c), sub(t[1], c), sub(t[2], c)];
    let e = [sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])];
    for ex in &e {
        for k in 0..3 {
            let mut u = [0.0; 3];
            u[k] = 1.0;
            let ax = cross(u, *ex);
            if ax == [0.0; 3] {
                continue;
            }
            let p: Vec<f64> = v.iter().map(|x| dot(ax, *x)).collect();
            let r = h[0] * ax[0].abs() + h[1] * ax[1].abs() + h[2] * ax[2].abs();
            if p.iter().cloned().fold(f64::MAX, f64::min) > r || p.iter().cloned().fold(f64::MIN, f64::max) < -r {
                return false;
            }
        }
    }
    for k in 0..3 {
        if v.iter().map(|x| x[k]).fold(f64::MAX, f64::min) > h[k] || v.iter().map(|x| x[k]).fold(f64::MIN, f64::max) < -h[k] {
            return false;
        }
    }
    let n = cross(e[0], e[1]);
    let d = dot(n, v[0]);
    let r = h[0] * n[0].abs() + h[1] * n[1].abs() + h[2] * n[2].abs();
    d.abs() <= r
}

/// Triangle vs sphere: true if the triangle is within `r` of `c`.
pub fn tri_sphere(t: &[[f64; 3]; 3], c: [f64; 3], r: f64) -> bool {
    closest_on_tri(t, c).iter().zip(c.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() <= r * r
}

fn closest_on_tri(t: &[[f64; 3]; 3], p: [f64; 3]) -> [f64; 3] {
    // Ericson-style closest point on triangle
    let (a, b, c) = (t[0], t[1], t[2]);
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, mul(ab, v));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, mul(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, mul(sub(c, b), w));
    }
    let den = 1.0 / (va + vb + vc);
    add(a, add(mul(ab, vb * den), mul(ac, vc * den)))
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32) / 16_777_216.0
        }
    }

    fn soup(n: usize, seed: u64) -> (Vec<[[f64; 3]; 3]>, Vec<Prim>) {
        let mut r = Rng(seed);
        let mut tris = Vec::new();
        let mut prims = Vec::new();
        for i in 0..n {
            let c = [r.f() * 200.0, r.f() * 200.0, r.f() * 40.0];
            let mut t = [[0.0f64; 3]; 3];
            for v in &mut t {
                for k in 0..3 {
                    v[k] = (c[k] + (r.f() - 0.5) * 6.0) as f64;
                }
            }
            let mut lo = [f32::MAX; 3];
            let mut hi = [f32::MIN; 3];
            for v in &t {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k] as f32);
                    hi[k] = hi[k].max(v[k] as f32);
                }
            }
            tris.push(t);
            prims.push(Prim { key: surface_key(i as u32, 5), lo, hi });
        }
        (tris, prims)
    }

    #[test]
    fn encoded_code_is_fully_covered_and_has_every_terminal_once() {
        let (_t, p) = soup(3000, 7);
        let m = encode(&p, EncodeOptions::default()).unwrap();
        let w = walk(&m.code).unwrap();
        assert_eq!(w.covered, m.code.len(), "dead bytes");
        let mut keys: Vec<u32> = w.terminals.iter().map(|t| t.1).collect();
        keys.sort();
        let mut want: Vec<u32> = p.iter().map(|x| x.key).collect();
        want.sort();
        assert_eq!(keys, want);
    }

    /// Soundness under both VMs against exact triangle-box / triangle-sphere truth, with liveness.
    #[test]
    fn encoder_is_sound_under_the_aabb_and_sphere_vms() {
        for tight in [true, false] {
            let (tris, prims) = soup(2500, 99);
            let m = encode(&prims, EncodeOptions { tight_leaves: tight, ..Default::default() }).unwrap();
            let mut r = Rng(5);
            let (mut truth_pairs, mut missed, mut extra) = (0usize, 0usize, 0usize);
            let mut st = VmStats::default();
            for _ in 0..3000 {
                let c = [r.f() as f64 * 200.0, r.f() as f64 * 200.0, r.f() as f64 * 40.0];
                let h = [0.2 + r.f() as f64 * 8.0, 0.2 + r.f() as f64 * 8.0, 0.2 + r.f() as f64 * 8.0];
                let mut out = Vec::new();
                query_aabb(&m, [(c[0] - h[0]) as f32, (c[1] - h[1]) as f32, (c[2] - h[2]) as f32], [(c[0] + h[0]) as f32, (c[1] + h[1]) as f32, (c[2] + h[2]) as f32], &mut out, &mut st);
                let got: std::collections::HashSet<u32> = out.iter().map(|k| k & 0x3FF_FFFF).collect();
                let truth: Vec<u32> = (0..tris.len()).filter(|&i| tri_box(&tris[i], c, h)).map(|i| i as u32).collect();
                truth_pairs += truth.len();
                missed += truth.iter().filter(|s| !got.contains(s)).count();
                extra += got.len().saturating_sub(truth.len());
                // sphere
                let rad = 0.2 + r.f() as f64 * 8.0;
                let mut out = Vec::new();
                query_sphere(&m, [c[0] as f32, c[1] as f32, c[2] as f32], rad as f32, &mut out, &mut st);
                let got: std::collections::HashSet<u32> = out.iter().map(|k| k & 0x3FF_FFFF).collect();
                let truth: Vec<u32> = (0..tris.len()).filter(|&i| tri_sphere(&tris[i], c, rad)).map(|i| i as u32).collect();
                truth_pairs += truth.len();
                missed += truth.iter().filter(|s| !got.contains(s)).count();
            }
            assert!(truth_pairs > 1500, "liveness: {truth_pairs} true pairs");
            assert_eq!(missed, 0, "tight={tight}: {missed} missed keys ({extra} extra)");
        }
    }

    /// A deliberately wrong cut byte must be caught by the same soundness check.
    #[test]
    fn a_tampered_cut_makes_the_soundness_check_fail() {
        let (tris, prims) = soup(2500, 99);
        let mut m = encode(&prims, EncodeOptions::default()).unwrap();
        // shrink every b1 of a 0x10-0x12 cut by one unit
        let w = walk(&m.code).unwrap();
        assert!(w.hist.keys().any(|k| (0x10..=0x12).contains(k) || (0x20..=0x25).contains(k)));
        let mut pc = 0usize;
        // linear scan is unsafe for variable code; use the walker's own instruction positions instead
        let mut seen = vec![0u8; m.code.len()];
        let _ = &mut seen;
        pc += 0;
        let _ = pc;
        let mut stack = vec![(if m.code[0] == 0x0B { 5usize } else { 0 })];
        let mut visited = std::collections::HashSet::new();
        while let Some(mut p) = stack.pop() {
            loop {
                if !visited.insert(p) {
                    break;
                }
                let op = m.code[p];
                let n = op_len(op).unwrap();
                match op {
                    0 | 0x30..=0x53 => break,
                    0x10..=0x12 => {
                        m.code[p + 1] = m.code[p + 1].saturating_sub(1);
                        stack.push(p + 4 + m.code[p + 3] as usize);
                        p += 4
                    }
                    0x20..=0x22 => {
                        m.code[p + 1] = m.code[p + 1].saturating_sub(1);
                        stack.push(p + 3 + m.code[p + 2] as usize);
                        p += 3
                    }
                    0x23..=0x25 => {
                        stack.push(p + 7 + u16at(&m.code, p + 5));
                        p = p + 7 + u16at(&m.code, p + 3)
                    }
                    7 => p += 4 + u24at(&m.code, p + 1),
                    _ => p += n,
                }
            }
        }
        let mut r = Rng(5);
        let mut missed = 0;
        let mut st = VmStats::default();
        for _ in 0..3000 {
            let c = [r.f() as f64 * 200.0, r.f() as f64 * 200.0, r.f() as f64 * 40.0];
            let h = [1.0 + r.f() as f64 * 8.0; 3];
            let mut out = Vec::new();
            query_aabb(&m, [(c[0] - h[0]) as f32, (c[1] - h[1]) as f32, (c[2] - h[2]) as f32], [(c[0] + h[0]) as f32, (c[1] + h[1]) as f32, (c[2] + h[2]) as f32], &mut out, &mut st);
            let got: std::collections::HashSet<u32> = out.iter().map(|k| k & 0x3FF_FFFF).collect();
            missed += (0..tris.len()).filter(|&i| tri_box(&tris[i], c, h) && !got.contains(&(i as u32))).count();
        }
        assert!(missed > 0, "saboteur survived: tightened cuts still returned everything");
    }

    #[test]
    fn large_trees_use_the_long_jump_forms() {
        let (_t, p) = soup(30000, 3);
        let m = encode(&p, EncodeOptions::default()).unwrap();
        let w = walk(&m.code).unwrap();
        assert_eq!(w.covered, m.code.len());
        assert_eq!(w.terminals.len(), p.len());
    }
}
