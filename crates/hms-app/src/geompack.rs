//! #geom-pack (P4)  Reach render-geometry PACKER: triangle meshes <-> the engine's `scenario_structure_bsp` render geometry
//! (vertex buffers, index buffers, section/part/subpart rows, per-section compression bounds, the resource control
//! block + fixups) and the cache-level writer that puts a packed resource into a COPY of a donor `.map`.
//!
//! Facts used here come from our own decoder (`native/MccMapStudioDLL/MapBspParser.cpp`, the production reader) and from
//! byte-level inspection of stock maps (research/new-maps/12-render-geometry-packer.md); nothing is taken from another
//! community tool. Labels in the doc comments: PROVEN = a gate in this file's tests turns red if it is wrong; INFERRED =
//! fits all stock data but no engine run; UNRESOLVED = not recovered, copied or defaulted.
//!
//! Library rules (same as `cachewrite`): plain functions returning serde reports, structured `CacheError`s, no printing
//! outside `cli`, output files are NEW paths only (`cachewrite::check_output_path`).

use crate::cachewrite::{self as cw, err, hex, u32at, CacheError, Layout, R};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

// ------------------------------------------------------------------------------------------------
// constants of the on-disk render geometry (PROVEN by the stock-map gates)
// ------------------------------------------------------------------------------------------------

/// `s_mesh` row in the Lbsp `sections` block.
pub const SECTION_ROW: usize = 92;
pub const PART_ROW: usize = 24;
pub const SUBPART_ROW: usize = 16;
pub const BBOX_ROW: usize = 52;
pub const VERT: usize = 36;
/// vertex format byte at section +47
pub const VFMT_WORLD: u8 = 0;
pub const VFMT_RIGID: u8 = 1;
/// vertex-buffer declaration word (control record +4) = (stride << 16) | type
pub const DECL_WORLD: u32 = 0x0024_0001;
pub const DECL_RIGID: u32 = 0x0024_0002;
pub const DECL_UV2: u32 = 0x0004_0004;
pub const IFMT_LIST: u32 = 3;
/// U13 (current MCC) tag-field offsets (the 44 stock maps of Feb-2024 are all U13; older builds differ and are refused)
const SCNR_STRUCTURE_BSPS: u64 = 80;
const SCNR_LIGHTMAP: u64 = 1800;
const SBSP_BBOXES: u64 = 1116;
const SBSP_CLUSTERS: u64 = 312;
const SBSP_GEOM_INSTANCES: u64 = 600;
const CLUSTER_ROW: u64 = 140;
const CLUSTER_SECTION: u64 = 64;
const LBSP_SECTIONS: u64 = 124;
const LBSP_RESOURCE: u64 = 268;
const LBSP_COMPRESSION: u64 = 136;
const ZONE_RESOURCES: u64 = 100;
const ZONE_BLOB_SIZE: u64 = 328;
const ZONE_BLOB_PTR: u64 = 340;
const PLAY_PAGES: u64 = 24;
const PLAY_SEGMENTS: u64 = 60;
const ZONE_PAGES: u64 = 52;
const ZONE_SEGMENTS: u64 = 88;

fn le32(d: &[u8], o: usize) -> u32 { u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) }
fn le16(d: &[u8], o: usize) -> u16 { u16::from_le_bytes(d[o..o + 2].try_into().unwrap()) }
fn lef(d: &[u8], o: usize) -> f32 { f32::from_bits(le32(d, o)) }
fn slice<'a>(d: &'a [u8], o: u64, n: usize, what: &str) -> R<&'a [u8]> {
    d.get(o as usize..o as usize + n).ok_or_else(|| err("truncated", format!("{what}: range [{o:#x},+{n}) is past the end of the file"), Some(what), Some(o), "the structure points outside the file; the map is damaged or not a U13 Reach cache"))
}

// ------------------------------------------------------------------------------------------------
// the intermediate mesh type
// ------------------------------------------------------------------------------------------------

/// One decoded vertex, in exactly the numbers the production decoder returns (positions after de-quantisation,
/// normals/tangents = int16/32767, UV = half or u16/65535). `pos_w`, `nw`, `tw` are the three words the decoder
/// ignores (+0x0C float, normal.w, tangent.w); they are kept so a stock vertex can be re-packed byte-exactly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub pos_w: f32,
    pub nw: i16,
    pub tw: i16,
}
impl Vertex {
    pub fn new(pos: [f32; 3], normal: [f32; 3], tangent: [f32; 3], uv: [f32; 2]) -> Vertex { Vertex { pos, uv, normal, tangent, pos_w: 0.0, nw: 0, tw: 0 } }
}

/// Per-section compression constants of a RIGID section (the sbsp `bounding boxes` row of the same index).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Bounds { pub head: u32, pub pos_min: [f32; 3], pub pos_max: [f32; 3], pub uv_min: [f32; 2], pub uv_max: [f32; 2] }
impl Bounds {
    pub fn identity() -> Bounds { Bounds { head: 3, pos_min: [0.0; 3], pos_max: [1.0; 3], uv_min: [0.0; 2], uv_max: [1.0; 2] } }
    pub fn from_row(r: &[u8]) -> Bounds {
        Bounds { head: le32(r, 0), pos_min: [lef(r, 4), lef(r, 12), lef(r, 20)], pos_max: [lef(r, 8), lef(r, 16), lef(r, 24)],
                 uv_min: [lef(r, 28), lef(r, 36)], uv_max: [lef(r, 32), lef(r, 40)] }
    }
    pub fn to_row(&self) -> [u8; BBOX_ROW] {
        let mut r = [0u8; BBOX_ROW];
        r[0..4].copy_from_slice(&self.head.to_le_bytes());
        for (o, v) in [(4, self.pos_min[0]), (8, self.pos_max[0]), (12, self.pos_min[1]), (16, self.pos_max[1]), (20, self.pos_min[2]), (24, self.pos_max[2]),
                       (28, self.uv_min[0]), (32, self.uv_max[0]), (36, self.uv_min[1]), (40, self.uv_max[1])] { r[o..o + 4].copy_from_slice(&v.to_bits().to_le_bytes()); }
        r
    }
    /// the production decoder treats a bbox with Min==Max on EVERY position axis as "empty" and uses identity (0..1)
    pub fn empty(&self) -> bool { self.pos_min == self.pos_max }
}

/// A part (material range). Index range is into `Mesh::indices` (a triangle LIST); `vertex_count` is the stock field that
/// the engine keeps per part (UNRESOLVED derivation for ~1/3 of stock sections; the packer writes first-use counts).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PartDef { pub shader: i16, pub sort: i16, pub index_start: u32, pub index_count: u32, pub part_type: u16, pub flags: u16, pub vertex_count: u32 }

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Mesh {
    pub format: u8,
    pub verts: Vec<Vertex>,
    /// lightmap UV (u16/65535 decoded) when the section binds a stride-4 stream in slot 1 (world/cluster sections)
    pub uv2: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    pub parts: Vec<PartDef>,
    /// rigid sections only
    pub bounds: Option<Bounds>,
}

// ------------------------------------------------------------------------------------------------
// vertex codecs. decode_* mirror the production decoder (DecodeBspPositions/UVs/Normals/Tangents); encode_* are the inverse
// ------------------------------------------------------------------------------------------------

const INV32767: f32 = 1.0 / 32767.0;
const INV65535: f32 = 1.0 / 65535.0;

pub fn half_to_f32(h: u16) -> f32 { half::f16::from_bits(h).to_f32() }
pub fn f32_to_half(v: f32) -> u16 { half::f16::from_f32(v).to_bits() }
fn enc_snorm(v: f32) -> i16 { (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16 }
fn enc_unorm16(v: f32) -> u16 { (v * 65535.0).round().clamp(0.0, 65535.0) as u16 }

/// decode one 36-byte vertex of `format` (bounds only used for RIGID)
pub fn decode_vertex(b: &[u8], format: u8, bounds: &Bounds) -> Vertex {
    let (pos, uv) = if format == VFMT_WORLD {
        ([lef(b, 0), lef(b, 4), lef(b, 8)], [half_to_f32(le16(b, 16)), half_to_f32(le16(b, 18))])
    } else {
        let e = if bounds.empty() { Bounds::identity() } else { *bounds };
        let s = [e.pos_max[0] - e.pos_min[0], e.pos_max[1] - e.pos_min[1], e.pos_max[2] - e.pos_min[2]];
        let us = [e.uv_max[0] - e.uv_min[0], e.uv_max[1] - e.uv_min[1]];
        ([e.pos_min[0] + lef(b, 0) * s[0], e.pos_min[1] + lef(b, 4) * s[1], e.pos_min[2] + lef(b, 8) * s[2]],
         [e.uv_min[0] + (le16(b, 16) as f32 * INV65535) * us[0], e.uv_min[1] + (le16(b, 18) as f32 * INV65535) * us[1]])
    };
    let s16 = |o: usize| i16::from_le_bytes([b[o], b[o + 1]]);
    Vertex { pos, uv,
        normal: [s16(20) as f32 * INV32767, s16(22) as f32 * INV32767, s16(24) as f32 * INV32767],
        tangent: [s16(28) as f32 * INV32767, s16(30) as f32 * INV32767, s16(32) as f32 * INV32767],
        pos_w: lef(b, 12), nw: s16(26), tw: s16(34) }
}

/// Bit-exact inverse of the rigid position decode `p = min + x*scale` for one axis: starts from `(p-min)/scale` and
/// walks f32 neighbours until the DECODE reproduces `p` bit for bit (the quotient alone can be 1 ulp off).
fn enc_rigid_axis(p: f32, min: f32, max: f32) -> f32 {
    let s = max - min;
    if s == 0.0 { return 0.0; }
    let x0 = (p - min) / s;
    let dec = |x: f32| min + x * s;
    if dec(x0).to_bits() == p.to_bits() { return x0; }
    let b0 = x0.to_bits() as i64;
    for d in 1..=64i64 {
        for sgn in [-1i64, 1] {
            let c = f32::from_bits((b0 + sgn * d) as u32);
            if c.is_finite() && dec(c).to_bits() == p.to_bits() { return c; }
        }
    }
    x0
}

/// encode one vertex (inverse of `decode_vertex`)
pub fn encode_vertex(v: &Vertex, format: u8, bounds: &Bounds, out: &mut [u8]) {
    if format == VFMT_WORLD {
        for (i, c) in v.pos.iter().enumerate() { out[4 * i..4 * i + 4].copy_from_slice(&c.to_bits().to_le_bytes()); }
        out[16..18].copy_from_slice(&f32_to_half(v.uv[0]).to_le_bytes());
        out[18..20].copy_from_slice(&f32_to_half(v.uv[1]).to_le_bytes());
    } else {
        let e = if bounds.empty() { Bounds::identity() } else { *bounds };
        for i in 0..3 { out[4 * i..4 * i + 4].copy_from_slice(&enc_rigid_axis(v.pos[i], e.pos_min[i], e.pos_max[i]).to_bits().to_le_bytes()); }
        for i in 0..2 {
            let s = e.uv_max[i] - e.uv_min[i];
            let x = if s == 0.0 { 0.0 } else { (v.uv[i] - e.uv_min[i]) / s };
            out[16 + 2 * i..18 + 2 * i].copy_from_slice(&enc_unorm16(x).to_le_bytes());
        }
    }
    out[12..16].copy_from_slice(&v.pos_w.to_bits().to_le_bytes());
    for i in 0..3 {
        out[20 + 2 * i..22 + 2 * i].copy_from_slice(&enc_snorm(v.normal[i]).to_le_bytes());
        out[28 + 2 * i..30 + 2 * i].copy_from_slice(&enc_snorm(v.tangent[i]).to_le_bytes());
    }
    out[26..28].copy_from_slice(&v.nw.to_le_bytes());
    out[34..36].copy_from_slice(&v.tw.to_le_bytes());
}

pub fn decode_uv2(b: &[u8]) -> Vec<[f32; 2]> { b.chunks_exact(4).map(|c| [le16(c, 0) as f32 * INV65535, le16(c, 2) as f32 * INV65535]).collect() }
pub fn encode_uv2(uv: &[[f32; 2]]) -> Vec<u8> {
    let mut o = Vec::with_capacity(uv.len() * 4);
    for c in uv { o.extend_from_slice(&enc_unorm16(c[0]).to_le_bytes()); o.extend_from_slice(&enc_unorm16(c[1]).to_le_bytes()); }
    o
}

// ------------------------------------------------------------------------------------------------
// the raw render-geometry resource model
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct VbInfo { pub count: u32, pub decl: u32, pub dlen: u32, pub off: u32 }
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct IbInfo { pub fmt: u32, pub aux: u32, pub dlen: u32, pub off: u32 }

/// one `s_mesh` row + its part and subpart rows, verbatim
#[derive(Debug, Clone, PartialEq)]
pub struct SectionRaw { pub row: [u8; SECTION_ROW], pub parts: Vec<[u8; PART_ROW]>, pub subparts: Vec<[u8; SUBPART_ROW]> }
impl SectionRaw {
    pub fn vb_slot(&self, k: usize) -> i16 { le16(&self.row, 24 + 2 * k) as i16 }
    pub fn ib(&self) -> i16 { le16(&self.row, 40) as i16 }
    pub fn flags(&self) -> u16 { le16(&self.row, 44) }
    pub fn vfmt(&self) -> u8 { self.row[47] }
    pub fn ifmt(&self) -> u8 { self.row[50] }
    pub fn part(&self, j: usize) -> PartDef {
        let p = &self.parts[j];
        PartDef { shader: le16(p, 0) as i16, sort: le16(p, 2) as i16, index_start: le32(p, 4), index_count: le32(p, 8), part_type: le16(p, 16), flags: le16(p, 18), vertex_count: le32(p, 20) }
    }
}

/// The geometry resource of one Lbsp: control records + the data blob (resource-relative offsets)
#[derive(Debug, Clone)]
pub struct GeomResource {
    pub vbs: Vec<VbInfo>,
    pub ibs: Vec<IbInfo>,
    /// the three non-deterministic "runtime" dwords of the control block (wrapper/ header pointers); copied from the donor
    pub runtime: RuntimeWords,
    /// bytes of the resource data blob (VBs then IBs), `used` long
    pub data: Vec<u8>,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RuntimeWords { pub vb_wrap: u32, pub ib_wrap: u32, pub vb_hdr: u32, pub ib_hdr: u32, pub trailer_vb: u32, pub trailer_ib: u32 }
impl RuntimeWords { pub const ZERO: RuntimeWords = RuntimeWords { vb_wrap: 0, ib_wrap: 0, vb_hdr: 0, ib_hdr: 0, trailer_vb: 0, trailer_ib: 0 }; }

impl GeomResource {
    pub fn vb_bytes(&self, i: usize) -> &[u8] { let v = &self.vbs[i]; &self.data[v.off as usize..(v.off + v.dlen) as usize] }
    pub fn ib_bytes(&self, i: usize) -> &[u8] { let v = &self.ibs[i]; &self.data[v.off as usize..(v.off + v.dlen) as usize] }
}

/// control block + fixup rows + data layout of a geometry resource, built from buffer lists (the generator)
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltResource {
    pub ctl: Vec<u8>,
    /// (control offset of the pointer slot, encoded value) -- the `control fixups` rows
    pub fixups: Vec<(u32, u32)>,
    pub data: Vec<u8>,
    pub vbs: Vec<VbInfo>,
    pub ibs: Vec<IbInfo>,
}

/// VB/IB buffers to lay out: `(decl, count, bytes)` and `(fmt, bytes)`.
pub struct BufferSet<'a> { pub vbs: Vec<(u32, u32, &'a [u8])>, pub ibs: Vec<(u32, &'a [u8])> }

/// Generate the control block, fixup rows and data blob for a set of buffers. PROVEN structure (gate
/// `resource_builder_regenerates_stock_control_and_fixups`): `[VB info 28 B]*n [VB wrapper 12 B]*n [IB info 28 B]*m
/// [IB wrapper 12 B]*m [2 header items 12 B] [trailer 24 B]`; data = all VBs back to back then all IBs (each 4-aligned).
pub fn build_resource(set: &BufferSet, rt: RuntimeWords) -> BuiltResource {
    let (n, m) = (set.vbs.len(), set.ibs.len());
    let ibase = 28 * n + 12 * n;
    let wbase = ibase + 28 * m;
    let tbase = wbase + 12 * (m + 2);
    let mut ctl = vec![0u8; tbase + 24];
    let mut data: Vec<u8> = Vec::new();
    let mut fixups: Vec<(u32, u32)> = Vec::new();
    let (mut vbs, mut ibs) = (Vec::new(), Vec::new());
    for (i, (decl, count, bytes)) in set.vbs.iter().enumerate() {
        let off = data.len() as u32;
        data.extend_from_slice(bytes);
        let r = 28 * i;
        ctl[r..r + 4].copy_from_slice(&count.to_le_bytes());
        ctl[r + 4..r + 8].copy_from_slice(&decl.to_le_bytes());
        ctl[r + 8..r + 12].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        fixups.push(((r + 0x14) as u32, 0x4000_0000 | off));
        vbs.push(VbInfo { count: *count, decl: *decl, dlen: bytes.len() as u32, off });
    }
    for i in 0..n {
        let w = 28 * n + 12 * i;
        ctl[w + 8..w + 12].copy_from_slice(&rt.vb_wrap.to_le_bytes());
        fixups.push((w as u32, 0x2000_0000 | (28 * i) as u32));
    }
    while data.len() % 4 != 0 { data.push(0); }
    for (j, (fmt, bytes)) in set.ibs.iter().enumerate() {
        let off = data.len() as u32;
        data.extend_from_slice(bytes);
        while data.len() % 4 != 0 { data.push(0); }
        let r = ibase + 28 * j;
        ctl[r..r + 4].copy_from_slice(&fmt.to_le_bytes());
        ctl[r + 8..r + 12].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        fixups.push(((r + 0x14) as u32, 0x4000_0000 | off));
        ibs.push(IbInfo { fmt: *fmt, aux: 0, dlen: bytes.len() as u32, off });
    }
    for j in 0..m {
        let w = wbase + 12 * j;
        ctl[w + 8..w + 12].copy_from_slice(&rt.ib_wrap.to_le_bytes());
        fixups.push((w as u32, 0x2000_0000 | (ibase + 28 * j) as u32));
    }
    // the two header items after the IB wrappers carry only runtime words
    let h = wbase + 12 * m;
    ctl[h + 8..h + 12].copy_from_slice(&rt.vb_hdr.to_le_bytes());
    ctl[h + 20..h + 24].copy_from_slice(&rt.ib_hdr.to_le_bytes());
    // trailer {vb count, ptr -> VB wrapper array, runtime, ib count, ptr -> IB wrapper array, runtime}
    ctl[tbase..tbase + 4].copy_from_slice(&(n as u32).to_le_bytes());
    ctl[tbase + 8..tbase + 12].copy_from_slice(&rt.trailer_vb.to_le_bytes());
    ctl[tbase + 12..tbase + 16].copy_from_slice(&(m as u32).to_le_bytes());
    ctl[tbase + 20..tbase + 24].copy_from_slice(&rt.trailer_ib.to_le_bytes());
    fixups.push(((tbase + 4) as u32, 0x2000_0000 | (28 * n) as u32));
    fixups.push(((tbase + 16) as u32, 0x2000_0000 | wbase as u32));
    BuiltResource { ctl, fixups, data, vbs, ibs }
}

// ------------------------------------------------------------------------------------------------
// reading a cache
// ------------------------------------------------------------------------------------------------

pub struct Cache<'a> { pub d: &'a [u8], pub l: Layout }

#[derive(Debug, Clone, Serialize)]
pub struct LbspRef { pub bsp_index: usize, pub lbsp_tag: usize, pub sbsp_tag: Option<usize>, pub lbsp_off: u64, pub sbsp_off: Option<u64> }

/// Where a resource lives (all file offsets are DONOR offsets)
#[derive(Debug, Clone, Serialize)]
pub struct ResLoc {
    pub index: usize,
    pub row: u64,
    pub ctl_off: u32,
    pub ctl_size: u32,
    pub seg: i16,
    pub fix_count: u32,
    pub fix_off: u64,
    pub seg_row: u64,
    pub page: usize,
    pub page_off: u32,
    pub page_dsize: u32,
    /// bytes from the resource start to the next resource in the same page (or the page end)
    pub extent: u32,
}

impl<'a> Cache<'a> {
    pub fn new(d: &'a [u8]) -> R<Cache<'a>> { Ok(Cache { d, l: Layout::parse(d)? }) }
    pub fn tags_of(&self, group: &str) -> Vec<usize> {
        let Some(t) = self.l.tags.as_ref() else { return vec![] };
        t.inst.iter().enumerate().filter(|(_, (gi, _, raw))| *gi >= 0 && (*gi as usize) < t.classes.len() && t.classes[*gi as usize] == group && *raw != 0 && *raw != 0xFFFF_FFFF).map(|(i, _)| i).collect()
    }
    pub fn tag_off(&self, i: usize) -> Option<u64> { self.l.tags.as_ref()?.inst.get(i).and_then(|x| self.l.tag_off(x.2)) }
    /// `{count, ptr}` block at file offset `o` -> (count, file offset of element 0 or 0)
    pub fn block(&self, o: u64) -> R<(u32, u64)> {
        let c = u32at(self.d, o)?; let p = u32at(self.d, o + 4)?;
        if c == 0 || p == 0 { return Ok((c, 0)); }
        let f = self.l.tag_off(p).ok_or_else(|| err("layout", format!("block pointer {p:#x} at {o:#x} is outside tag memory"), Some("tag block"), Some(o), "damaged tag or wrong map build"))?;
        Ok((c, f))
    }
    /// 16-byte tag reference at `o` -> tag index
    pub fn tagref(&self, o: u64) -> R<Option<usize>> {
        let dat = u32at(self.d, o + 12)?;
        Ok(if dat == 0xFFFF_FFFF { None } else { Some((dat & 0xFFFF) as usize) })
    }
    fn first(&self, group: &str) -> R<usize> {
        self.tags_of(group).first().copied().ok_or_else(|| err("tag_select", format!("no '{group}' tag with data in this map"), Some("tag"), None, "geometry commands need a level map (scnr + zone + sbsp)"))
    }
    /// all (sbsp, Lbsp) pairs through scnr -> sLdT
    pub fn lbsp_list(&self) -> R<Vec<LbspRef>> {
        let scnr = self.tag_off(self.first("scnr")?).ok_or_else(|| err("layout", "scnr has no data", None, None, "internal"))?;
        let (nb, bp) = self.block(scnr + SCNR_STRUCTURE_BSPS)?;
        let mut sbsps = Vec::new();
        for k in 0..nb as u64 { sbsps.push(self.tagref(bp + 172 * k)?); }
        let Some(ltmp) = self.tagref(scnr + SCNR_LIGHTMAP)? else { return Ok(vec![]) };
        let lo = self.tag_off(ltmp).ok_or_else(|| err("layout", "scenario_lightmap has no data", None, None, "map has no lightmap tag"))?;
        let (nl, lp) = self.block(lo + 4)?;
        let mut out = Vec::new();
        for k in 0..nl as usize {
            let Some(lb) = self.tagref(lp + 32 * k as u64)? else { continue };
            let Some(loff) = self.tag_off(lb) else { continue };
            let sb = sbsps.get(k).copied().flatten();
            out.push(LbspRef { bsp_index: k, lbsp_tag: lb, sbsp_tag: sb, lbsp_off: loff, sbsp_off: sb.and_then(|s| self.tag_off(s)) });
        }
        Ok(out)
    }
    fn zone(&self) -> R<u64> { self.tag_off(self.first("zone")?).ok_or_else(|| err("layout", "zone has no data", None, None, "internal")) }
    /// (count, file offset) of the segment ("default location") table: play (stock) or zone (EK-built)
    pub fn segments(&self) -> R<(u32, u64)> {
        if let Some(&p) = self.tags_of("play").first() { if let Some(o) = self.tag_off(p) { let r = self.block(o + PLAY_SEGMENTS)?; if r.0 > 0 { return Ok(r); } } }
        let z = self.zone()?;
        self.block(z + ZONE_SEGMENTS)
    }
    pub fn page_table_block(&self) -> R<u64> {
        if let Some(&p) = self.tags_of("play").first() { if let Some(o) = self.tag_off(p) { let r = self.block(o + PLAY_PAGES)?; if r.0 > 0 { return Ok(o + PLAY_PAGES); } } }
        Ok(self.zone()? + ZONE_PAGES)
    }
    /// the zone control-blob (offset, size)
    pub fn zone_blob(&self) -> R<(u64, u32)> {
        let z = self.zone()?;
        let size = u32at(self.d, z + ZONE_BLOB_SIZE)?;
        let ptr = u32at(self.d, z + ZONE_BLOB_PTR)?;
        let off = self.l.tag_off(ptr).ok_or_else(|| err("layout", "zone control blob pointer outside tag memory", Some("zone+340"), Some(z + ZONE_BLOB_PTR), "damaged zone tag"))?;
        Ok((off, size))
    }
    /// resource handle -> location; `None` when the zone slot is empty (segment -1)
    pub fn res_loc(&self, handle: u32) -> R<Option<ResLoc>> {
        if handle == 0 || handle == 0xFFFF_FFFF { return Ok(None); }
        let z = self.zone()?;
        let (n, rows) = self.block(z + ZONE_RESOURCES)?;
        let idx = (handle & 0xFFFF) as usize;
        if idx >= n as usize { return Err(err("layout", format!("resource index {idx} >= zone resource count {n}"), Some("resource handle"), None, "handle does not belong to this map")); }
        let row = rows + 64 * idx as u64;
        let r = slice(self.d, row, 64, "zone resource row")?;
        let seg = le16(r, 34) as i16;
        if seg < 0 { return Ok(None); }
        let (nfix, fixp) = self.block(row + 40)?;
        let (ns, segs) = self.segments()?;
        if seg as u32 >= ns { return Err(err("layout", format!("segment {seg} >= segment count {ns}"), Some("segment"), Some(row + 34), "damaged resource row")); }
        let seg_row = segs + 16 * seg as u64;
        let s = slice(self.d, seg_row, 16, "segment row")?;
        let (pp, sp, po) = (le16(s, 0) as i16, le16(s, 2) as i16, le32(s, 4));
        if sp >= 0 { return Err(err("layout", format!("segment {seg} has a secondary page {sp}; geometry resources are single-page"), Some("segment"), Some(seg_row), "unsupported segment shape")); }
        let page = self.l.pages.get(pp.max(0) as usize).ok_or_else(|| err("layout", format!("segment {seg} page {pp} out of range"), Some("segment"), Some(seg_row), "damaged segment"))?;
        if pp < 0 || !page.own() { return Err(err("layout", format!("resource {idx} lives in page {pp} which is not an own page of this map (shared file {}); the packer only edits own pages", page.shared), Some("segment"), Some(seg_row), "pick a map whose geometry page is stored in the map itself (all stock multiplayer levels)")); }
        // extent: next segment offset in the same page
        let mut next = page.dsize as u32;
        for k in 0..ns as u64 {
            let t = slice(self.d, segs + 16 * k, 16, "segment row")?;
            if le16(t, 0) as i16 == pp { let o = le32(t, 4); if o > po && o < next { next = o; } }
        }
        Ok(Some(ResLoc { index: idx, row, ctl_off: le32(r, 20), ctl_size: le32(r, 24), seg, fix_count: nfix, fix_off: fixp, seg_row, page: pp as usize, page_off: po, page_dsize: page.dsize as u32, extent: next - po }))
    }
    pub fn page_data(&self, idx: usize) -> R<Vec<u8>> {
        let p = self.l.pages.get(idx).ok_or_else(|| err("tag_select", format!("page {idx} out of range"), Some("page"), None, "bad page index"))?;
        if !p.own() { return Err(err("tag_select", format!("page {idx} is not an own page"), Some("page"), None, "shared pages are not read here")); }
        let a = self.l.res_base.wrapping_add(p.off as u32) as usize;
        let raw = self.d.get(a..a + p.csize as usize).ok_or_else(|| err("truncated", format!("page {idx} runs past the end of the file"), Some("page"), Some(a as u64), "damaged page row"))?;
        if p.csize == p.dsize { return Ok(raw.to_vec()); }
        miniz_oxide::inflate::decompress_to_vec_with_limit(raw, p.dsize as usize + 1).map_err(|e| err("layout", format!("page {idx} does not inflate: {e:?}"), Some("page"), Some(a as u64), "page damaged"))
    }

    /// read the geometry resource of an Lbsp (`None` if the Lbsp carries none)
    pub fn geom_resource(&self, lbsp_off: u64, page_cache: &mut HashMap<usize, Vec<u8>>) -> R<Option<(ResLoc, GeomResource)>> {
        let handle = u32at(self.d, lbsp_off + LBSP_RESOURCE)?;
        let Some(loc) = self.res_loc(handle)? else { return Ok(None) };
        let (zb, zsize) = self.zone_blob()?;
        if loc.ctl_size < 24 || loc.ctl_off as u64 + loc.ctl_size as u64 > zsize as u64 { return Err(err("layout", format!("resource control range [{}, +{}) leaves the zone blob ({zsize})", loc.ctl_off, loc.ctl_size), Some("zone resource"), Some(loc.row), "damaged resource row")); }
        let ctl = slice(self.d, zb + loc.ctl_off as u64, loc.ctl_size as usize, "resource control")?;
        let tr = loc.ctl_size as usize - 24;
        let (n, m) = (le32(ctl, tr) as usize, le32(ctl, tr + 12) as usize);
        if n > 0x10000 || m > 0x10000 || 40 * n + 28 * m + 12 * (m + 2) + 24 != loc.ctl_size as usize {
            return Err(err("layout", format!("control block of {} B does not match {n} VBs / {m} IBs (expected {} B)", loc.ctl_size, 40 * n + 28 * m + 12 * (m + 2) + 24), Some("resource control"), Some(zb + loc.ctl_off as u64), "not the stock geometry control shape"));
        }
        let fx = slice(self.d, loc.fix_off, 8 * loc.fix_count as usize, "resource fixups")?;
        if loc.fix_count as usize != 2 * n + 2 * m + 2 { return Err(err("layout", format!("{} fixups for {n} VBs / {m} IBs (expected {})", loc.fix_count, 2 * n + 2 * m + 2), Some("resource fixups"), Some(loc.fix_off), "not the stock geometry fixup shape")); }
        let val = |i: usize| le32(fx, 8 * i + 4);
        let mut vbs = Vec::with_capacity(n);
        for i in 0..n { vbs.push(VbInfo { count: le32(ctl, 28 * i), decl: le32(ctl, 28 * i + 4), dlen: le32(ctl, 28 * i + 8), off: val(i) & 0x1FFF_FFFF }); }
        let ib0 = 40 * n;
        let mut ibs = Vec::with_capacity(m);
        for j in 0..m { ibs.push(IbInfo { fmt: le32(ctl, ib0 + 28 * j), aux: le32(ctl, ib0 + 28 * j + 4), dlen: le32(ctl, ib0 + 28 * j + 8), off: val(2 * n + j) & 0x1FFF_FFFF }); }
        let used = vbs.iter().map(|v| v.off + v.dlen).chain(ibs.iter().map(|v| v.off + v.dlen)).max().unwrap_or(0);
        let wb = ib0 + 28 * m;
        let rt = RuntimeWords { vb_wrap: if n > 0 { le32(ctl, 28 * n + 8) } else { 0 }, ib_wrap: if m > 0 { le32(ctl, wb + 8) } else { 0 },
            vb_hdr: le32(ctl, wb + 12 * m + 8), ib_hdr: le32(ctl, wb + 12 * m + 20), trailer_vb: le32(ctl, tr + 8), trailer_ib: le32(ctl, tr + 20) };
        if !page_cache.contains_key(&loc.page) { let pd = self.page_data(loc.page)?; page_cache.insert(loc.page, pd); }
        let pd = &page_cache[&loc.page];
        let end = loc.page_off as usize + used as usize;
        if end > pd.len() { return Err(err("layout", format!("geometry data [{}, +{used}) leaves page {} ({} B)", loc.page_off, loc.page, pd.len()), Some("segment"), Some(loc.seg_row), "offset in segment row is wrong")); }
        let data = pd[loc.page_off as usize..end].to_vec();
        Ok(Some((loc, GeomResource { vbs, ibs, runtime: rt, data })))
    }

    /// sections (+ parts + subparts) of an Lbsp
    pub fn sections(&self, lbsp_off: u64) -> R<Vec<SectionRaw>> {
        let (c, p) = self.block(lbsp_off + LBSP_SECTIONS)?;
        let mut out = Vec::with_capacity(c as usize);
        for k in 0..c as u64 {
            let r = slice(self.d, p + SECTION_ROW as u64 * k, SECTION_ROW, "section row")?;
            let (pc, pp) = self.block(p + SECTION_ROW as u64 * k)?;
            let (sc, sp) = self.block(p + SECTION_ROW as u64 * k + 12)?;
            let mut parts = Vec::new(); let mut subs = Vec::new();
            for j in 0..pc as u64 { parts.push(slice(self.d, pp + PART_ROW as u64 * j, PART_ROW, "part row")?.try_into().unwrap()); }
            for j in 0..sc as u64 { subs.push(slice(self.d, sp + SUBPART_ROW as u64 * j, SUBPART_ROW, "subpart row")?.try_into().unwrap()); }
            out.push(SectionRaw { row: r.try_into().unwrap(), parts, subparts: subs });
        }
        Ok(out)
    }
    /// sbsp bounding-box rows (compression constants for rigid sections)
    pub fn bboxes(&self, sbsp_off: u64) -> R<Vec<Bounds>> {
        let (c, p) = self.block(sbsp_off + SBSP_BBOXES)?;
        (0..c as u64).map(|k| Ok(Bounds::from_row(slice(self.d, p + BBOX_ROW as u64 * k, BBOX_ROW, "bbox row")?))).collect()
    }
    /// sbsp cluster -> section index (as the production decoder walks them)
    pub fn cluster_sections(&self, sbsp_off: u64) -> R<Vec<i16>> {
        let (c, p) = self.block(sbsp_off + SBSP_CLUSTERS)?;
        (0..c as u64).map(|k| Ok(le16(slice(self.d, p + CLUSTER_ROW * k + CLUSTER_SECTION, 2, "cluster row")?, 0) as i16)).collect()
    }
}

// ------------------------------------------------------------------------------------------------
// raw section -> Mesh (decode), Mesh -> raw buffers (pack)
// ------------------------------------------------------------------------------------------------

/// decode the sections of one Lbsp's geometry resource into `Mesh`es (index = section index; `None` = section has no vertex data)
pub fn decode_meshes(secs: &[SectionRaw], res: &GeomResource, bboxes: &[Bounds]) -> Vec<Option<Mesh>> {
    secs.par_iter().enumerate().map(|(si, s)| {
        let vi = s.vb_slot(0);
        if vi < 0 || vi as usize >= res.vbs.len() { return None; }
        let vb = &res.vbs[vi as usize];
        let fmt = s.vfmt();
        if (fmt != VFMT_WORLD && fmt != VFMT_RIGID) || vb.count == 0 || vb.dlen as usize != vb.count as usize * VERT { return None; }
        let bounds = if fmt == VFMT_RIGID { bboxes.get(si).copied().unwrap_or(Bounds::identity()) } else { Bounds::identity() };
        let bytes = res.vb_bytes(vi as usize);
        let verts: Vec<Vertex> = bytes.chunks_exact(VERT).map(|b| decode_vertex(b, fmt, &bounds)).collect();
        let mut uv2 = None;
        for k in 1..8 {
            let u = s.vb_slot(k);
            if u < 0 || u as usize >= res.vbs.len() { continue; }
            let ub = &res.vbs[u as usize];
            if ub.decl == DECL_UV2 && ub.count == vb.count { uv2 = Some(decode_uv2(res.vb_bytes(u as usize))); break; }
        }
        let mut indices = Vec::new();
        let ii = s.ib();
        if ii >= 0 && (ii as usize) < res.ibs.len() && s.ifmt() as u32 == IFMT_LIST {
            let ib = res.ib_bytes(ii as usize);
            if vb.count > 0xFFFF { indices.extend(ib.chunks_exact(4).map(|c| le32(c, 0))); } else { indices.extend(ib.chunks_exact(2).map(|c| le16(c, 0) as u32)); }
        }
        let parts = (0..s.parts.len()).map(|j| { let p = s.part(j); p }).collect();
        Some(Mesh { format: fmt, verts, uv2, indices, parts, bounds: if fmt == VFMT_RIGID { Some(bounds) } else { None } })
    }).collect()
}

/// packed form of one mesh: the three buffers + the bounds that were used
#[derive(Debug, Clone, PartialEq)]
pub struct PackedMesh { pub format: u8, pub vb: Vec<u8>, pub uv2: Option<Vec<u8>>, pub ib: Vec<u8>, pub bounds: Option<Bounds>, pub vertex_count: u32 }

/// tight compression bounds of a rigid section (min/max of the decoded positions and UVs)
pub fn fit_bounds(verts: &[Vertex], head: u32) -> Bounds {
    let mut b = Bounds { head, pos_min: [f32::MAX; 3], pos_max: [f32::MIN; 3], uv_min: [f32::MAX; 2], uv_max: [f32::MIN; 2] };
    for v in verts {
        for i in 0..3 { b.pos_min[i] = b.pos_min[i].min(v.pos[i]); b.pos_max[i] = b.pos_max[i].max(v.pos[i]); }
        for i in 0..2 { b.uv_min[i] = b.uv_min[i].min(v.uv[i]); b.uv_max[i] = b.uv_max[i].max(v.uv[i]); }
    }
    if verts.is_empty() { return Bounds::identity(); }
    b
}

/// Pack one mesh. `bounds` overrides the compression constants of a RIGID mesh (default: the mesh's own `bounds`, else tight).
pub fn pack_mesh(m: &Mesh, bounds: Option<Bounds>) -> PackedMesh {
    let b = if m.format == VFMT_RIGID { Some(bounds.or(m.bounds).unwrap_or_else(|| fit_bounds(&m.verts, 3))) } else { None };
    let bb = b.unwrap_or(Bounds::identity());
    let mut vb = vec![0u8; m.verts.len() * VERT];
    vb.par_chunks_mut(VERT).zip(m.verts.par_iter()).for_each(|(o, v)| encode_vertex(v, m.format, &bb, o));
    let ib: Vec<u8> = if m.verts.len() > 0xFFFF { m.indices.iter().flat_map(|i| i.to_le_bytes()).collect() } else { m.indices.iter().flat_map(|i| (*i as u16).to_le_bytes()).collect() };
    PackedMesh { format: m.format, vb, uv2: m.uv2.as_ref().map(|u| encode_uv2(u)), ib, bounds: b, vertex_count: m.verts.len() as u32 }
}

pub fn pack_all(meshes: &[Option<Mesh>]) -> Vec<Option<PackedMesh>> { meshes.par_iter().map(|m| m.as_ref().map(|m| pack_mesh(m, None))).collect() }

// ------------------------------------------------------------------------------------------------
// structural verifier for the geometry of one Lbsp (the P4 invariants; each check has a saboteur in the tests)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct GeomCheck { pub name: String, pub pass: bool, pub detail: String }
#[derive(Debug, Clone, Serialize)]
pub struct GeomReport { pub passed: bool, pub lbsp: usize, pub sections: usize, pub vertex_buffers: usize, pub index_buffers: usize, pub checks: Vec<GeomCheck> }

/// Inputs of the pure geometry checks (so the saboteurs can corrupt each one in memory)
pub struct GeomInputs<'a> {
    pub secs: &'a [SectionRaw],
    pub res: &'a GeomResource,
    pub bboxes: &'a [Bounds],
    /// the control block bytes and fixup rows as STORED in the cache
    pub ctl: &'a [u8],
    pub fixups: &'a [(u32, u32)],
    /// bytes available to the resource data in its page (to the next segment)
    pub extent: u32,
}

/// The P4 invariants, each a named check. Every check has a saboteur test that turns it red.
pub fn check_geometry(g: &GeomInputs) -> Vec<GeomCheck> {
    let (secs, res) = (g.secs, g.res);
    let mut checks = Vec::new();
    let mut add = |n: &str, ok: bool, d: String| checks.push(GeomCheck { name: n.into(), pass: ok, detail: d });
    let set = BufferSet { vbs: res.vbs.iter().enumerate().map(|(i, v)| (v.decl, v.count, res.vb_bytes(i))).collect(), ibs: res.ibs.iter().enumerate().map(|(i, v)| (v.fmt, res.ib_bytes(i))).collect() };
    let built = build_resource(&set, res.runtime);
    add("control block == regenerated from its own buffer table", built.ctl == g.ctl, format!("{} B", g.ctl.len()));
    let first_bad = built.fixups.iter().zip(g.fixups).position(|(a, b)| a != b);
    add("fixup rows == regenerated (slot offsets, encoded targets, order)", built.fixups.len() == g.fixups.len() && first_bad.is_none(),
        match first_bad { Some(i) => format!("{} rows; first difference at row {i}: stored {:x?} regenerated {:x?}", g.fixups.len(), g.fixups[i], built.fixups[i]), None => format!("{} rows (regenerated {})", g.fixups.len(), built.fixups.len()) });
    let lay_ok = built.vbs == res.vbs && built.ibs.iter().zip(&res.ibs).all(|(a, b)| a.off == b.off && a.dlen == b.dlen);
    add("data layout: VBs contiguous from 0, IBs 4-aligned after them", lay_ok, format!("data {} B", res.data.len()));
    add("buffer data fits the donor slot (extent to the next segment of the page)", res.data.len() as u32 <= g.extent, format!("{} <= {}", res.data.len(), g.extent));
    let (mut bad_vb, mut bad_ib, mut bad_idx, mut bad_part, mut bad_stride, mut bad_uv2, mut bad_bb, mut bad_tri, mut bad_sub) = (0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (si, s) in secs.iter().enumerate() {
        let vi = s.vb_slot(0);
        if vi < 0 { continue; }
        let Some(vb) = res.vbs.get(vi as usize) else { bad_vb += 1; continue };
        let fmt = s.vfmt();
        let want = if fmt == VFMT_WORLD { DECL_WORLD } else if fmt == VFMT_RIGID { DECL_RIGID } else { 0 };
        if want != 0 && vb.decl != want { bad_stride += 1; }
        if want != 0 && vb.dlen != vb.count * VERT as u32 { bad_stride += 1; }
        for k in 1..8 {
            let u = s.vb_slot(k);
            if u >= 0 { match res.vbs.get(u as usize) { None => bad_vb += 1, Some(ub) => if ub.decl == DECL_UV2 && ub.count > vb.count { bad_uv2 += 1 } } }
        }
        let ii = s.ib();
        if ii < 0 { continue; }
        let Some(ib) = res.ibs.get(ii as usize) else { bad_ib += 1; continue };
        let isz = if vb.count > 0xFFFF { 4 } else { 2 };
        let nidx = ib.dlen / isz;
        if ib.fmt != s.ifmt() as u32 { bad_ib += 1; }
        if s.ifmt() as u32 == IFMT_LIST && nidx % 3 != 0 { bad_tri += 1; }
        let bytes = res.ib_bytes(ii as usize);
        let mx = if isz == 2 { bytes.chunks_exact(2).map(|c| le16(c, 0) as u32).max() } else { bytes.chunks_exact(4).map(|c| le32(c, 0)).max() };
        if mx.map_or(false, |m| m >= vb.count) { bad_idx += 1; }
        let mut cur = 0u32;
        for j in 0..s.parts.len() { let p = s.part(j); if p.index_start != cur || p.index_start + p.index_count > nidx { bad_part += 1; } cur = p.index_start + p.index_count; }
        if !s.parts.is_empty() && cur != nidx { bad_part += 1; }
        if s.subparts.len() < s.parts.len() { bad_sub += 1; }
        if fmt == VFMT_RIGID && si >= g.bboxes.len() { bad_bb += 1; }
    }
    add("every section's primary VB exists and has the declared stride/size for its format", bad_vb == 0 && bad_stride == 0, format!("missing {bad_vb}, wrong stride/size {bad_stride}"));
    add("every section's IB exists and its format equals the control record's", bad_ib == 0, format!("{bad_ib} bad"));
    add("index count is a multiple of 3 (list format)", bad_tri == 0, format!("{bad_tri} sections"));
    add("every index < the section's vertex count", bad_idx == 0, format!("{bad_idx} sections out of range"));
    add("parts tile the index buffer (contiguous from 0, total = index count)", bad_part == 0, format!("{bad_part} violations"));
    add("every part has a subpart row", bad_sub == 0, format!("{bad_sub} sections"));
    add("UV2 stream is not longer than the section's vertex count", bad_uv2 == 0, format!("{bad_uv2} sections"));
    add("every rigid section has a bounding-box row", bad_bb == 0, format!("{bad_bb} sections"));
    checks
}

/// Check everything a reader of this geometry resource depends on, for one Lbsp of a cache.
pub fn verify_geometry(c: &Cache, lb: &LbspRef) -> R<GeomReport> {
    let mut pc = HashMap::new();
    let Some((loc, res)) = c.geom_resource(lb.lbsp_off, &mut pc)? else {
        return Ok(GeomReport { passed: true, lbsp: lb.lbsp_tag, sections: 0, vertex_buffers: 0, index_buffers: 0, checks: vec![GeomCheck { name: "lbsp has no geometry resource (empty slot)".into(), pass: true, detail: "nothing to check".into() }] });
    };
    let secs = c.sections(lb.lbsp_off)?;
    let bb = match lb.sbsp_off { Some(o) => c.bboxes(o)?, None => vec![] };
    let (zb, _) = c.zone_blob()?;
    let ctl = &c.d[(zb + loc.ctl_off as u64) as usize..(zb + loc.ctl_off as u64) as usize + loc.ctl_size as usize];
    let stored: Vec<(u32, u32)> = (0..loc.fix_count as usize).map(|i| { let o = loc.fix_off as usize + 8 * i; (le32(c.d, o), le32(c.d, o + 4)) }).collect();
    let mut checks = vec![GeomCheck { name: "control block size == 40n+28m+12(m+2)+24 and trailer counts match (read-time check)".into(), pass: true, detail: format!("{} VBs, {} IBs, ctl {} B", res.vbs.len(), res.ibs.len(), loc.ctl_size) }];
    checks.extend(check_geometry(&GeomInputs { secs: &secs, res: &res, bboxes: &bb, ctl, fixups: &stored, extent: loc.extent }));
    let passed = checks.iter().all(|c| c.pass);
    Ok(GeomReport { passed, lbsp: lb.lbsp_tag, sections: secs.len(), vertex_buffers: res.vbs.len(), index_buffers: res.ibs.len(), checks })
}

// ------------------------------------------------------------------------------------------------
// stock geometry bundle + the self-oracle comparison
// ------------------------------------------------------------------------------------------------

pub struct StockGeometry { pub loc: ResLoc, pub res: GeomResource, pub secs: Vec<SectionRaw>, pub bboxes: Vec<Bounds>, pub meshes: Vec<Option<Mesh>> }

pub fn read_geometry(c: &Cache, lb: &LbspRef) -> R<Option<StockGeometry>> {
    let mut pc = HashMap::new();
    let Some((loc, res)) = c.geom_resource(lb.lbsp_off, &mut pc)? else { return Ok(None) };
    let secs = c.sections(lb.lbsp_off)?;
    let bboxes = match lb.sbsp_off { Some(o) => c.bboxes(o)?, None => vec![] };
    let meshes = decode_meshes(&secs, &res, &bboxes);
    Ok(Some(StockGeometry { loc, res, secs, bboxes, meshes }))
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PackStats {
    pub sections: usize,
    pub meshes: usize,
    pub vertices: u64,
    pub triangles: u64,
    /// meshes whose packed 36-byte vertex stream equals the stock bytes
    pub vb_exact: usize,
    /// bytes differ but every vertex DECODES to the same numbers (pure quantisation-representation difference)
    pub vb_decode_equal: usize,
    pub vb_decode_diff: usize,
    pub vb_bytes_differ_total: u64,
    pub vb_bytes_total: u64,
    pub uv2_exact: usize,
    pub uv2_total: usize,
    pub ib_exact: usize,
    pub ib_total: usize,
    pub rigid_meshes: usize,
    pub rigid_vb_exact: usize,
    pub world_meshes: usize,
    pub world_vb_exact: usize,
    /// byte offset within the 36-byte vertex -> number of differing bytes (only vertices that differ)
    pub diff_by_offset: Vec<u64>,
    /// stock values of the three words the decoder ignores
    pub pos_w_nonzero: u64,
    pub nw_nonzero: u64,
    pub tw_nonzero: u64,
    pub rigid_pos_w_nonzero: u64,
    pub world_pos_w_nonzero: u64,
    pub tight_bounds: usize,
    pub loose_bounds: usize,
    /// rigid sections: position float words (3 per vertex) total / bit-identical to stock / worst |ulp| distance of the packed x from the stock x
    pub rigid_pos_words: u64,
    pub rigid_pos_words_exact: u64,
    pub rigid_pos_max_ulp: u32,
    /// every non-position byte (offsets 12..36) of every vertex identical
    pub non_position_bytes_exact: bool,
}

/// decode stock -> pack -> compare with the stock bytes (and decoded values when bytes differ)
pub fn pack_vs_stock(g: &StockGeometry) -> PackStats {
    let mut st = PackStats { sections: g.secs.len(), diff_by_offset: vec![0; VERT], non_position_bytes_exact: true, ..Default::default() };
    let packed = pack_all(&g.meshes);
    for (si, (m, p)) in g.meshes.iter().zip(&packed).enumerate() {
        let (Some(m), Some(p)) = (m, p) else { continue };
        let s = &g.secs[si];
        st.meshes += 1; st.vertices += m.verts.len() as u64; st.triangles += m.indices.len() as u64 / 3;
        let vi = s.vb_slot(0) as usize;
        let stock = g.res.vb_bytes(vi);
        st.vb_bytes_total += stock.len() as u64;
        let bb = m.bounds.unwrap_or(Bounds::identity());
        let eq = stock == &p.vb[..];
        if m.format == VFMT_RIGID { st.rigid_meshes += 1; } else { st.world_meshes += 1; }
        if eq && m.format == VFMT_RIGID { st.rigid_pos_words += 3 * m.verts.len() as u64; st.rigid_pos_words_exact += 3 * m.verts.len() as u64; }
        if eq { st.vb_exact += 1; if m.format == VFMT_RIGID { st.rigid_vb_exact += 1 } else { st.world_vb_exact += 1 } }
        else {
            let mut all_dec = true;
            for (a, b) in stock.chunks_exact(VERT).zip(p.vb.chunks_exact(VERT)) {
                if m.format == VFMT_RIGID {
                    for ax in 0..3 { st.rigid_pos_words += 1; let (x, y) = (le32(a, 4 * ax), le32(b, 4 * ax)); if x == y { st.rigid_pos_words_exact += 1 } else { st.rigid_pos_max_ulp = st.rigid_pos_max_ulp.max((x as i64 - y as i64).unsigned_abs() as u32) } }
                }
                if a != b {
                    if a[12..] != b[12..] { st.non_position_bytes_exact = false; }
                    for k in 0..VERT { if a[k] != b[k] { st.diff_by_offset[k] += 1; st.vb_bytes_differ_total += 1; } }
                    if decode_vertex(a, m.format, &bb) != decode_vertex(b, m.format, &bb) { all_dec = false; }
                }
            }
            if all_dec { st.vb_decode_equal += 1 } else { st.vb_decode_diff += 1 }
        }
        for v in &m.verts {
            if v.pos_w != 0.0 { st.pos_w_nonzero += 1; if m.format == VFMT_RIGID { st.rigid_pos_w_nonzero += 1 } else { st.world_pos_w_nonzero += 1 } }
            if v.nw != 0 { st.nw_nonzero += 1; }
            if v.tw != 0 { st.tw_nonzero += 1; }
        }
        if let Some(u) = &p.uv2 {
            st.uv2_total += 1;
            // find the stock stream the same way the decoder did
            for k in 1..8 { let ui = s.vb_slot(k); if ui >= 0 && (ui as usize) < g.res.vbs.len() && g.res.vbs[ui as usize].decl == DECL_UV2 && g.res.vbs[ui as usize].count == g.res.vbs[vi].count { if g.res.vb_bytes(ui as usize) == &u[..] { st.uv2_exact += 1; } break; } }
        }
        let ii = s.ib();
        if ii >= 0 && (ii as usize) < g.res.ibs.len() && s.ifmt() as u32 == IFMT_LIST {
            st.ib_total += 1;
            if g.res.ib_bytes(ii as usize) == &p.ib[..] { st.ib_exact += 1; }
        }
        if m.format == VFMT_RIGID {
            let fit = fit_bounds(&m.verts, bb.head);
            if fit.pos_min == bb.pos_min && fit.pos_max == bb.pos_max && fit.uv_min == bb.uv_min && fit.uv_max == bb.uv_max { st.tight_bounds += 1 } else { st.loose_bounds += 1 }
        }
    }
    st
}

// ------------------------------------------------------------------------------------------------
// writing into a COPY of a donor cache (page-level + tag-level patches through cachewrite::Assembly)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ResourceWrite {
    pub resource_index: usize,
    pub page: usize,
    pub page_offset: u32,
    pub data_bytes: usize,
    pub old_data_bytes: usize,
    pub slot_extent: u32,
    pub ctl_bytes: usize,
    pub old_ctl_bytes: u32,
    pub fixup_rows: usize,
    pub old_fixup_rows: u32,
}

/// A pending change of one page's decompressed bytes: `data` goes to `offset`, `clear` bytes from `offset` are zeroed first.
#[derive(Debug, Clone)]
pub struct Splice { pub page: usize, pub offset: usize, pub data: Vec<u8>, pub clear: usize }

/// Apply all splices (grouped per page, so two resources in one page cost ONE re-deflate) through `Assembly::replace_page`.
pub fn apply_splices(asm: &mut cw::Assembly, c: &Cache, splices: &[Splice], level: u8) -> R<Vec<cw::PageReplace>> {
    let mut pages: Vec<usize> = splices.iter().map(|s| s.page).collect();
    pages.sort(); pages.dedup();
    let mut out = Vec::new();
    for pg in pages {
        let mut data = c.page_data(pg)?;
        for s in splices.iter().filter(|s| s.page == pg) {
            let end = s.offset + s.clear.max(s.data.len());
            if end > data.len() { return Err(err("geom_fit", format!("splice [{}, {end}) leaves page {pg} ({} B)", s.offset, data.len()), Some("page"), None, "internal")); }
            data[s.offset..s.offset + s.clear].fill(0);
            data[s.offset..s.offset + s.data.len()].copy_from_slice(&s.data);
        }
        out.push(asm.replace_page(pg, &data, level)?);
    }
    Ok(out)
}

/// Patch the control block, fixup rows and the two resource-row fields of one geometry resource; returns the page splice
/// (applied later with `apply_splices`). The new resource must FIT the donor slot: control <= old, fixups <= old, data <= the
/// extent to the next segment of the page; a smaller one leaves the tail zeroed.
pub fn write_resource(asm: &mut cw::Assembly, c: &Cache, old: &StockGeometry, built: &BuiltResource) -> R<(ResourceWrite, Splice)> {
    let loc = &old.loc;
    if built.ctl.len() as u32 > loc.ctl_size { return Err(err("geom_fit", format!("new control block is {} B but the donor slot holds {} B", built.ctl.len(), loc.ctl_size), Some("ctl_size"), Some(loc.row + 24), "fewer buffers (a smaller control block fits; growing the zone blob is not implemented)")); }
    if built.fixups.len() as u32 > loc.fix_count { return Err(err("geom_fit", format!("new resource needs {} fixup rows but the donor has {}", built.fixups.len(), loc.fix_count), Some("fixups"), Some(loc.row + 40), "fewer buffers")); }
    if built.data.len() as u32 > loc.extent { return Err(err("geom_fit", format!("new buffer data is {} B but the donor slot (to the next resource in the page) is {} B", built.data.len(), loc.extent), Some("extent"), Some(loc.seg_row), "less geometry than the donor, or lower precision (growing a resource needs segment shifting, not implemented)")); }
    let d = c.d;
    let (zb, _) = c.zone_blob()?;
    let co = zb + loc.ctl_off as u64;
    let mut ctl = built.ctl.clone();
    ctl.resize(loc.ctl_size as usize, 0);
    asm.patch_file(co, Some(&d[co as usize..(co + loc.ctl_size as u64) as usize]), &ctl, "geometry control block")?;
    asm.patch_file(loc.row + 24, Some(&loc.ctl_size.to_le_bytes()), &(built.ctl.len() as u32).to_le_bytes(), "resource control size")?;
    let mut fx: Vec<u8> = Vec::with_capacity(8 * loc.fix_count as usize);
    for (slot, val) in &built.fixups { fx.extend_from_slice(&slot.to_le_bytes()); fx.extend_from_slice(&val.to_le_bytes()); }
    fx.resize(8 * loc.fix_count as usize, 0);
    asm.patch_file(loc.fix_off, Some(&d[loc.fix_off as usize..loc.fix_off as usize + fx.len()]), &fx, "geometry fixup rows")?;
    asm.patch_file(loc.row + 40, Some(&loc.fix_count.to_le_bytes()), &(built.fixups.len() as u32).to_le_bytes(), "resource fixup count")?;
    let old_len = old.res.data.len();
    let sp = Splice { page: loc.page, offset: loc.page_off as usize, data: built.data.clone(), clear: old_len.max(built.data.len()) };
    let rw = ResourceWrite { resource_index: loc.index, page: loc.page, page_offset: loc.page_off, data_bytes: built.data.len(), old_data_bytes: old_len, slot_extent: loc.extent, ctl_bytes: built.ctl.len(), old_ctl_bytes: loc.ctl_size, fixup_rows: built.fixups.len(), old_fixup_rows: loc.fix_count };
    Ok((rw, sp))
}

/// Build the resource for a set of packed meshes laid out in the donor's own buffer order. `sections[i]` binds slot 0 to
/// `vb_of[i]`; the UV2 stream of a mesh is placed at the donor's UV2 buffer index. For the stock-repack path every buffer
/// keeps its donor index, so ALL cross references (sections, per-instance UV tables, PVL tables) stay valid.
pub fn rebuild_same_layout(old: &StockGeometry, packed: &[Option<PackedMesh>]) -> BuiltResource {
    let mut vb: Vec<Vec<u8>> = (0..old.res.vbs.len()).map(|i| old.res.vb_bytes(i).to_vec()).collect();
    let mut ib: Vec<Vec<u8>> = (0..old.res.ibs.len()).map(|i| old.res.ib_bytes(i).to_vec()).collect();
    for (si, p) in packed.iter().enumerate() {
        let Some(p) = p else { continue };
        let s = &old.secs[si];
        let vi = s.vb_slot(0) as usize;
        vb[vi] = p.vb.clone();
        if let Some(u) = &p.uv2 { for k in 1..8 { let ui = s.vb_slot(k); if ui >= 0 && (ui as usize) < old.res.vbs.len() && old.res.vbs[ui as usize].decl == DECL_UV2 && old.res.vbs[ui as usize].count == old.res.vbs[vi].count { vb[ui as usize] = u.clone(); break; } } }
        let ii = s.ib();
        if ii >= 0 && (ii as usize) < ib.len() && s.ifmt() as u32 == IFMT_LIST { ib[ii as usize] = p.ib.clone(); }
    }
    let set = BufferSet {
        vbs: old.res.vbs.iter().enumerate().map(|(i, v)| (v.decl, (vb[i].len() / (v.dlen / v.count.max(1)).max(1) as usize) as u32, &vb[i][..])).collect(),
        ibs: old.res.ibs.iter().enumerate().map(|(i, v)| (v.fmt, &ib[i][..])).collect(),
    };
    // counts: keep the donor's count when the length is unchanged (PVL streams count 4-byte words, not vertices)
    let mut b = build_resource(&set, old.res.runtime);
    for (i, v) in old.res.vbs.iter().enumerate() {
        if vb[i].len() as u32 == v.dlen { b.ctl[28 * i..28 * i + 4].copy_from_slice(&v.count.to_le_bytes()); b.vbs[i].count = v.count; }
    }
    b
}

// ------------------------------------------------------------------------------------------------
// repack: stock geometry -> mesh -> pack -> write into a copy (the self-oracle writer)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RepackOpts { pub level: u8, pub allow_game_dir: bool, pub verify_output: bool, pub signature: Option<cw::SignatureMode> }
impl Default for RepackOpts { fn default() -> Self { RepackOpts { level: 3, allow_game_dir: false, verify_output: true, signature: None } } }

#[derive(Debug, Clone, Serialize)]
pub struct LbspRepack { pub bsp_index: usize, pub stats: PackStats, pub write: ResourceWrite, pub bbox_rows_patched: usize }
#[derive(Debug, Clone, Serialize)]
pub struct RepackReport {
    pub input: String,
    pub output: String,
    pub lbsps: Vec<LbspRepack>,
    pub pages: Vec<cw::PageReplace>,
    pub write: cw::WriteStats,
    pub stages: Vec<(String, f64)>,
    pub geometry_verify: Vec<GeomReport>,
    pub output_verify: Option<cw::VerifyReport>,
}
/// per-mesh mutation hook (bsp index, section index, mesh); used by the oracle to prove the packer controls what the decoder sees
pub type Mutate<'a> = &'a (dyn Fn(usize, usize, &mut Mesh) + Sync);

pub fn repack(input: &Path, out: &Path, opts: &RepackOpts, mutate: Option<Mutate>) -> R<RepackReport> {
    cw::check_output_path(out, input, opts.allow_game_dir)?;
    let mut stages = Vec::new();
    let t = std::time::Instant::now();
    let map = cw::open_map(input)?;
    let d: &[u8] = &map;
    let c = Cache::new(d)?;
    let list = c.lbsp_list()?;
    let mut asm = cw::Assembly::from_layout(d, c.l.clone())?;
    stages.push(("open+parse".to_string(), t.elapsed().as_secs_f64()));
    let t = std::time::Instant::now();
    let (mut lbsps, mut splices) = (Vec::new(), Vec::new());
    let mut seen_res = std::collections::HashSet::new();
    for lb in &list {
        let Some(mut g) = read_geometry(&c, lb)? else { continue };
        if !seen_res.insert(g.loc.index) { continue; }
        if let Some(f) = mutate { g.meshes.par_iter_mut().enumerate().for_each(|(si, m)| if let Some(m) = m { f(lb.bsp_index, si, m) }); }
        let stats = pack_vs_stock(&g);
        let packed = pack_all(&g.meshes);
        let built = rebuild_same_layout(&g, &packed);
        let (rw, sp) = write_resource(&mut asm, &c, &g, &built)?;
        splices.push(sp);
        // bbox rows that changed (rigid sections)
        let mut patched = 0;
        // the compression-info rows exist twice in stock maps with identical bytes (sbsp +0x45C and Lbsp +0x88): keep both in step
        let mut done_at: Vec<u64> = Vec::new();
        for (blk, label) in [(lb.sbsp_off.map(|o| o + SBSP_BBOXES), "sbsp bounding box row"), (Some(lb.lbsp_off + LBSP_COMPRESSION), "Lbsp compression info row")] {
            let Some(blk) = blk else { continue };
            let (bc, bp) = c.block(blk)?;
            // the cache builder de-duplicates identical blocks: when both tags point at the SAME memory, patch it once
            if bc > 0 && done_at.contains(&bp) { continue; }
            done_at.push(bp);
            for (si, p) in packed.iter().enumerate() {
                let Some(PackedMesh { bounds: Some(nb), .. }) = p else { continue };
                if si >= bc as usize { continue; }
                let o = bp + (BBOX_ROW * si) as u64;
                let old = &d[o as usize..o as usize + BBOX_ROW];
                let row = nb.to_row();
                if old[..44] != row[..44] { let mut full = old.to_vec(); full[..44].copy_from_slice(&row[..44]); asm.patch_file(o, Some(old), &full, label)?; patched += 1; }
            }
        }
        lbsps.push(LbspRepack { bsp_index: lb.bsp_index, stats, write: rw, bbox_rows_patched: patched });
    }
    stages.push(("decode+pack+tag patches".to_string(), t.elapsed().as_secs_f64()));
    let t = std::time::Instant::now();
    let pages = apply_splices(&mut asm, &c, &splices, opts.level)?;
    stages.push((format!("re-deflate {} page(s) level {}", pages.len(), opts.level), t.elapsed().as_secs_f64()));
    let t = std::time::Instant::now();
    asm.finalize(opts.signature.unwrap_or(cw::SignatureMode::ZeroWorkshop), true)?;
    stages.push(("finalize (3 SHA-1)".to_string(), t.elapsed().as_secs_f64()));
    let t = std::time::Instant::now();
    let ws = asm.write_to(out, &mut None)?;
    stages.push(("write".to_string(), t.elapsed().as_secs_f64()));
    let (mut gv, mut ov) = (Vec::new(), None);
    if opts.verify_output {
        let t = std::time::Instant::now();
        let o = cw::open_map(out)?;
        let oc = Cache::new(&o)?;
        for lb in oc.lbsp_list()? { gv.push(verify_geometry(&oc, &lb)?); }
        ov = Some(cw::verify(&o, &out.display().to_string(), &cw::VerifyOpts::default(), None));
        stages.push(("verify output (cache + geometry)".to_string(), t.elapsed().as_secs_f64()));
    }
    Ok(RepackReport { input: input.display().to_string(), output: out.display().to_string(), lbsps, pages, write: ws, stages, geometry_verify: gv, output_verify: ov })
}

// ------------------------------------------------------------------------------------------------
// synthetic geometry: a closed room (6 inward-facing quads) packed as an sbsp-shaped WORLD (cluster) section
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RoomSpec {
    /// half extents (world units)
    pub half: [f32; 3],
    /// shader (render method) indices of the three parts: walls, floor, ceiling -- indices into the donor sbsp `materials` block
    pub shaders: [i16; 3],
    /// world units per UV repeat
    pub uv_tile: f32,
}
impl Default for RoomSpec { fn default() -> Self { RoomSpec { half: [6.0, 4.0, 2.0], shaders: [0, 1, 2], uv_tile: 2.0 } } }

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn norm3(a: [f32; 3]) -> [f32; 3] { let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt(); [a[0] / l, a[1] / l, a[2] / l] }

/// Winding: PROVEN on 8,079 stock world triangles (0 exceptions) that `(b-a) x (c-a)` points the SAME way as the vertex normal,
/// i.e. counter-clockwise seen from the side the normal points to. The room's normals point INTO the room.
/// Tangent/binormal convention: stock has tangent.w == 0 everywhere (binormal = N x T, sign +1), so every face is built with
/// `binormal = N x T` (right-handed (T, B, N)).
pub fn room_mesh(spec: &RoomSpec) -> Mesh {
    // faces: (axis index of the wall, wall side) in part order: 4 walls, floor, ceiling
    let faces: [(usize, f32, usize); 6] = [(0, -1.0, 0), (0, 1.0, 0), (1, -1.0, 0), (1, 1.0, 0), (2, -1.0, 1), (2, 1.0, 2)];
    let mut verts = Vec::new();
    let mut uv2 = Vec::new();
    let mut indices = Vec::new();
    let mut parts: Vec<PartDef> = Vec::new();
    let mut cur_part = usize::MAX;
    for (fi, &(axis, side, part)) in faces.iter().enumerate() {
        let mut n = [0.0f32; 3]; n[axis] = -side; // inward
        let up = [0.0, 0.0, 1.0];
        let t = if axis == 2 { [1.0, 0.0, 0.0] } else { norm3(cross3(up, n)) };
        let b = cross3(n, t);
        let ht = (0..3).map(|a| t[a].abs() * spec.half[a]).sum::<f32>();
        let hb = (0..3).map(|a| b[a].abs() * spec.half[a]).sum::<f32>();
        let mut c = [0.0f32; 3]; c[axis] = side * spec.half[axis];
        if part != cur_part {
            if let Some(p) = parts.last_mut() { p.index_count = indices.len() as u32 - p.index_start; }
            parts.push(PartDef { shader: spec.shaders[part], sort: -1, index_start: indices.len() as u32, index_count: 0, part_type: 2, flags: 8, vertex_count: 0 });
            cur_part = part;
        }
        let base = verts.len() as u32;
        // atlas cell of this face in a 3 x 2 grid (inset by 1/64 so charts never bleed)
        let (cx, cy) = ((fi % 3) as f32 / 3.0, (fi / 3) as f32 / 2.0);
        let inset = 1.0 / 64.0;
        for &(su, sv) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let pos = [c[0] + su * ht * t[0] + sv * hb * b[0], c[1] + su * ht * t[1] + sv * hb * b[1], c[2] + su * ht * t[2] + sv * hb * b[2]];
            let uv = [(su * ht) / spec.uv_tile, (sv * hb) / spec.uv_tile];
            verts.push(Vertex::new(pos, n, t, uv));
            let (fu, fv) = ((su + 1.0) * 0.5, (sv + 1.0) * 0.5);
            uv2.push([cx + inset + fu * (1.0 / 3.0 - 2.0 * inset), cy + inset + fv * (0.5 - 2.0 * inset)]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    if let Some(p) = parts.last_mut() { p.index_count = indices.len() as u32 - p.index_start; }
    // part vertex counts = vertices first used by the part (the packer's rule)
    let mut seen = vec![false; verts.len()];
    for p in parts.iter_mut() {
        let mut n = 0;
        for &i in &indices[p.index_start as usize..(p.index_start + p.index_count) as usize] { if !seen[i as usize] { seen[i as usize] = true; n += 1; } }
        p.vertex_count = n;
    }
    Mesh { format: VFMT_WORLD, verts, uv2: Some(uv2), indices, parts, bounds: None }
}

/// 24-byte part row / 16-byte subpart row for a part of a mesh (field layout from the engine's `part_block` / `subpart_block`)
pub fn part_row(p: &PartDef, subpart_start: u16, subpart_count: u16) -> [u8; PART_ROW] {
    let mut r = [0u8; PART_ROW];
    r[0..2].copy_from_slice(&p.shader.to_le_bytes());
    r[2..4].copy_from_slice(&p.sort.to_le_bytes());
    r[4..8].copy_from_slice(&p.index_start.to_le_bytes());
    r[8..12].copy_from_slice(&p.index_count.to_le_bytes());
    r[12..14].copy_from_slice(&subpart_start.to_le_bytes());
    r[14..16].copy_from_slice(&subpart_count.to_le_bytes());
    r[16] = p.part_type as u8;
    r[17] = 0;
    r[18..20].copy_from_slice(&p.flags.to_le_bytes());
    r[20..22].copy_from_slice(&(p.vertex_count.min(0xFFFF) as u16).to_le_bytes());
    r
}
pub fn subpart_row(p: &PartDef, part_index: u16) -> [u8; SUBPART_ROW] {
    let mut r = [0u8; SUBPART_ROW];
    r[0..4].copy_from_slice(&p.index_start.to_le_bytes());
    r[4..8].copy_from_slice(&p.index_count.to_le_bytes());
    r[8..10].copy_from_slice(&part_index.to_le_bytes());
    r[10..12].copy_from_slice(&(p.vertex_count.min(0xFFFF) as u16).to_le_bytes());
    r[12..16].copy_from_slice(&0xFFBE_EF00u32.to_le_bytes()); // "analytical light index": the same uninitialised marker every stock row carries
    r
}

#[derive(Debug, Clone, Serialize)]
pub struct RoomReport {
    pub input: String,
    pub output: String,
    pub bsp_index: usize,
    pub room: RoomSpec,
    pub vertices: usize,
    pub triangles: usize,
    pub write: ResourceWrite,
    pub tag_patches: Vec<String>,
    pub page: Vec<cw::PageReplace>,
    pub stages: Vec<(String, f64)>,
    pub geometry_verify: Vec<GeomReport>,
    pub output_verify: Option<cw::VerifyReport>,
}

/// Replace ONE Lbsp's geometry in a copy of a donor by a synthetic room. Everything the production decoder walks is made
/// consistent: the Lbsp sections block (1 world section) with its part/subpart rows (written into the donor section 0's own
/// storage), the control block / fixups / data, the sbsp cluster block (1 cluster -> section 0) and the sbsp geometry-instance
/// name block (0). Everything else of the donor sbsp/Lbsp (collision, PVL tables, probes, instance tables...) is UNTOUCHED and
/// therefore describes the OLD level: this is a decoder-level fixture, not a loadable level (see 12-render-geometry-packer.md).
pub fn pack_room(input: &Path, out: &Path, bsp_index: usize, spec: &RoomSpec, opts: &RepackOpts) -> R<RoomReport> {
    cw::check_output_path(out, input, opts.allow_game_dir)?;
    let mut stages = Vec::new();
    let t = std::time::Instant::now();
    let map = cw::open_map(input)?;
    let d: &[u8] = &map;
    let c = Cache::new(d)?;
    let list = c.lbsp_list()?;
    let lb = list.iter().find(|l| l.bsp_index == bsp_index).ok_or_else(|| err("tag_select", format!("no lightmap bsp {bsp_index}"), Some("bsp"), None, "pick a bsp index of the scenario"))?;
    let sbsp_off = lb.sbsp_off.ok_or_else(|| err("tag_select", "bsp has no sbsp tag", None, None, "internal"))?;
    let g = read_geometry(&c, lb)?.ok_or_else(|| err("tag_select", format!("bsp {bsp_index} carries no geometry resource to replace"), Some("bsp"), None, "choose a bsp with geometry (see `geom verify`)"))?;
    let mut asm = cw::Assembly::from_layout(d, c.l.clone())?;
    let mesh = room_mesh(spec);
    let packed = pack_mesh(&mesh, None);
    let uv2 = packed.uv2.clone().unwrap();
    let set = BufferSet { vbs: vec![(DECL_WORLD, mesh.verts.len() as u32, &packed.vb[..]), (DECL_UV2, mesh.verts.len() as u32, &uv2[..])], ibs: vec![(IFMT_LIST, &packed.ib[..])] };
    let built = build_resource(&set, g.res.runtime);
    let (rw, sp) = write_resource(&mut asm, &c, &g, &built)?;
    let mut notes = Vec::new();
    // host section: the donor's section 0 gives its part / subpart storage to the room
    let (nsec, sec_rows) = c.block(lb.lbsp_off + LBSP_SECTIONS)?;
    let host = g.secs.first().ok_or_else(|| err("geom_fit", "donor has no sections", None, None, "internal"))?;
    if host.parts.len() < mesh.parts.len() || host.subparts.len() < mesh.parts.len() {
        return Err(err("geom_fit", format!("donor section 0 has {} parts / {} subparts but the room needs {}", host.parts.len(), host.subparts.len(), mesh.parts.len()), Some("sections[0]"), Some(sec_rows), "pick a donor bsp whose first section has at least 3 parts"));
    }
    let tpl = g.secs.iter().find(|s| s.vfmt() == VFMT_WORLD && (1..8).any(|k| s.vb_slot(k) >= 0)).ok_or_else(|| err("geom_fit", "donor has no world section with a UV2 stream to use as the row template", None, None, "pick a donor with cluster geometry"))?;
    let mut row = [0u8; SECTION_ROW];
    row[0..4].copy_from_slice(&(mesh.parts.len() as u32).to_le_bytes());
    row[4..8].copy_from_slice(&host.row[4..8]); // parts block pointer (donor storage)
    row[12..16].copy_from_slice(&(mesh.parts.len() as u32).to_le_bytes());
    row[16..20].copy_from_slice(&host.row[16..20]); // subparts block pointer
    for k in 0..8 { let v: i16 = match k { 0 => 0, 1 => 1, _ => -1 }; row[24 + 2 * k..26 + 2 * k].copy_from_slice(&v.to_le_bytes()); }
    row[40..42].copy_from_slice(&0i16.to_le_bytes()); // index buffer 0
    row[42..44].copy_from_slice(&(-1i16).to_le_bytes());
    row[44..46].copy_from_slice(&tpl.flags().to_le_bytes());
    row[46] = 0xFF; // rigid node index: none
    row[47] = VFMT_WORLD;
    row[48..52].copy_from_slice(&tpl.row[48..52]); // PRT type / lighting policy / index buffer type (3 = triangle list)
    // +52 instance-bucket block, +64 water indices, +76 runtime bounding radius / offset: all left empty (0)
    let rows_off = sec_rows;
    asm.patch_file(rows_off, Some(&d[rows_off as usize..rows_off as usize + SECTION_ROW]), &row, "Lbsp section 0 (room)")?; notes.push("Lbsp sections[0] row rewritten".into());
    let (pc, pp) = c.block(rows_off)?; let (sc, sp_off) = c.block(rows_off + 12)?;
    let mut pbytes = Vec::new(); let mut sbytes = Vec::new();
    for (i, p) in mesh.parts.iter().enumerate() { pbytes.extend_from_slice(&part_row(p, i as u16, 1)); sbytes.extend_from_slice(&subpart_row(p, i as u16)); }
    asm.patch_file(pp, Some(&d[pp as usize..pp as usize + pbytes.len()]), &pbytes, "room part rows")?;
    asm.patch_file(sp_off, Some(&d[sp_off as usize..sp_off as usize + sbytes.len()]), &sbytes, "room subpart rows")?;
    let _ = (pc, sc);
    asm.patch_file(lb.lbsp_off + LBSP_SECTIONS, Some(&nsec.to_le_bytes()), &1u32.to_le_bytes(), "Lbsp section count")?; notes.push(format!("Lbsp section count {nsec} -> 1"));
    // sbsp: one cluster that points at section 0, no geometry instances
    let (ncl, clp) = c.block(sbsp_off + SBSP_CLUSTERS)?;
    if ncl == 0 { return Err(err("geom_fit", "donor sbsp has no cluster rows", None, None, "internal")); }
    let old_sec = d[(clp + CLUSTER_SECTION) as usize..(clp + CLUSTER_SECTION) as usize + 2].to_vec();
    asm.patch_file(clp + CLUSTER_SECTION, Some(&old_sec), &0i16.to_le_bytes(), "sbsp cluster 0 section index")?;
    asm.patch_file(sbsp_off + SBSP_CLUSTERS, Some(&ncl.to_le_bytes()), &1u32.to_le_bytes(), "sbsp cluster count")?; notes.push(format!("sbsp cluster count {ncl} -> 1, cluster 0 -> section 0"));
    let (ngi, _) = c.block(sbsp_off + SBSP_GEOM_INSTANCES)?;
    if ngi != 0 { asm.patch_file(sbsp_off + SBSP_GEOM_INSTANCES, Some(&ngi.to_le_bytes()), &0u32.to_le_bytes(), "sbsp geometry instance count")?; notes.push(format!("sbsp geometry instances {ngi} -> 0")); }
    stages.push(("pack+patch".to_string(), t.elapsed().as_secs_f64()));
    let t = std::time::Instant::now();
    let pages = apply_splices(&mut asm, &c, &[sp], opts.level)?;
    stages.push((format!("re-deflate page level {}", opts.level), t.elapsed().as_secs_f64()));
    let t = std::time::Instant::now();
    asm.finalize(opts.signature.unwrap_or(cw::SignatureMode::ZeroWorkshop), true)?;
    let ws = asm.write_to(out, &mut None)?;
    let _ = ws;
    stages.push(("finalize+write".to_string(), t.elapsed().as_secs_f64()));
    let (mut gv, mut ov) = (Vec::new(), None);
    if opts.verify_output {
        let t = std::time::Instant::now();
        let o = cw::open_map(out)?;
        let oc = Cache::new(&o)?;
        for l in oc.lbsp_list()? { gv.push(verify_geometry(&oc, &l)?); }
        ov = Some(cw::verify(&o, &out.display().to_string(), &cw::VerifyOpts::default(), None));
        stages.push(("verify output".to_string(), t.elapsed().as_secs_f64()));
    }
    Ok(RoomReport { input: input.display().to_string(), output: out.display().to_string(), bsp_index, room: *spec, vertices: mesh.verts.len(), triangles: mesh.indices.len() / 3, write: rw, tag_patches: notes, page: pages, stages, geometry_verify: gv, output_verify: ov })
}

// ------------------------------------------------------------------------------------------------
// optimisation measurement over stock geometry (geomopt passes; nothing is written)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct WeldAgg { pub vertices_before: u64, pub vertices_after: u64, pub triangles_removed: u64, pub vertex_bytes_saved: u64 }
#[derive(Debug, Clone, Default, Serialize)]
pub struct OptReport {
    pub meshes: usize,
    pub triangles: u64,
    pub vertices: u64,
    pub threads: usize,
    pub acmr16_before: f64, pub acmr16_after: f64, pub acmr32_before: f64, pub acmr32_after: f64,
    pub weld_exact: WeldAgg, pub weld_fine: WeldAgg, pub weld_loose: WeldAgg,
    pub list_index_bytes: u64, pub strip_index_bytes: u64,
    pub vb_bytes: u64, pub uv2_bytes: u64,
    pub order_preserved_meshes: usize, pub order_violations: usize,
    pub secs_pack: f64, pub secs_cache_opt: f64, pub secs_weld: f64, pub secs_strip: f64,
    pub pack_secs_per_mtri: f64, pub cache_opt_secs_per_mtri: f64,
}

pub fn optimise_report(meshes: &[&Mesh]) -> OptReport {
    use crate::geomopt as go;
    let t = std::time::Instant::now();
    let packed: Vec<PackedMesh> = meshes.par_iter().map(|m| pack_mesh(m, None)).collect();
    let secs_pack = t.elapsed().as_secs_f64();
    let tris: u64 = meshes.iter().map(|m| m.indices.len() as u64 / 3).sum();
    let t = std::time::Instant::now();
    let opt: Vec<Mesh> = meshes.par_iter().map(|m| go::optimise_cache(m)).collect();
    let secs_cache_opt = t.elapsed().as_secs_f64();
    let mut r = OptReport { meshes: meshes.len(), triangles: tris, threads: rayon::current_num_threads(), secs_pack, secs_cache_opt, ..Default::default() };
    r.vertices = meshes.iter().map(|m| m.verts.len() as u64).sum();
    // ACMR (triangle-weighted)
    let (mut b16, mut a16, mut b32, mut a32) = (0u64, 0u64, 0u64, 0u64);
    for (m, o) in meshes.iter().zip(&opt) { b16 += go::acmr_parts(m, 16).0; a16 += go::acmr_parts(o, 16).0; b32 += go::acmr_parts(m, 32).0; a32 += go::acmr_parts(o, 32).0; }
    let tf = tris.max(1) as f64;
    r.acmr16_before = b16 as f64 / tf; r.acmr16_after = a16 as f64 / tf; r.acmr32_before = b32 as f64 / tf; r.acmr32_after = a32 as f64 / tf;
    // oriented-triangle preservation (the gate for the reorder)
    let ok: Vec<bool> = meshes.par_iter().zip(&opt).map(|(m, o)| go::canon_tris(m, None) == go::canon_tris(o, None)).collect();
    r.order_preserved_meshes = ok.iter().filter(|&&x| x).count(); r.order_violations = ok.len() - r.order_preserved_meshes;
    let t = std::time::Instant::now();
    let welds: Vec<[(usize, usize, usize); 3]> = meshes.par_iter().map(|m| {
        let f = |w: &go::WeldParams| { let (_, st) = go::weld(m, w); (st.vertices_before, st.vertices_after, st.degenerate_removed) };
        [f(&go::WeldParams::EXACT), f(&go::WeldParams::FINE), f(&go::WeldParams::LOOSE)]
    }).collect();
    r.secs_weld = t.elapsed().as_secs_f64();
    for (k, agg) in [&mut r.weld_exact, &mut r.weld_fine, &mut r.weld_loose].into_iter().enumerate() {
        for w in &welds { agg.vertices_before += w[k].0 as u64; agg.vertices_after += w[k].1 as u64; agg.triangles_removed += w[k].2 as u64; }
        agg.vertex_bytes_saved = (agg.vertices_before - agg.vertices_after) * (VERT as u64 + 0);
    }
    let t = std::time::Instant::now();
    let strips: Vec<(u64, u64)> = opt.par_iter().map(|o| {
        let w = if o.verts.len() > 0xFFFF { 4u64 } else { 2 };
        let restart = if w == 2 { 0xFFFF } else { 0xFFFF_FFFF };
        let mut strip_n = 0u64;
        for p in &o.parts { strip_n += go::stripify(&o.indices[p.index_start as usize..(p.index_start + p.index_count) as usize], restart).len() as u64; }
        (o.indices.len() as u64 * w, strip_n * w)
    }).collect();
    r.secs_strip = t.elapsed().as_secs_f64();
    for (a, b) in strips { r.list_index_bytes += a; r.strip_index_bytes += b; }
    for p in &packed { r.vb_bytes += p.vb.len() as u64; r.uv2_bytes += p.uv2.as_ref().map_or(0, |u| u.len() as u64); }
    let mt = tris as f64 / 1e6;
    r.pack_secs_per_mtri = secs_pack / mt.max(1e-9); r.cache_opt_secs_per_mtri = secs_cache_opt / mt.max(1e-9);
    r
}

// ------------------------------------------------------------------------------------------------
// CLI:  hms-app --geom <verify|repack|room|optimise> ...  (thin renderer over the library functions above)
// ------------------------------------------------------------------------------------------------

pub const USAGE: &str = "hms-app --geom <verb> ...   (render-geometry packer, P4; NOT loaded in MCC)
  verify   <map> [--oracle] [--json]               structural checks of every Lbsp geometry resource; --oracle also decodes -> packs and compares with the stock bytes
  repack   <in.map> <NEW out.map> [--level N] [--json]   decode every Lbsp geometry, re-pack it and write a copy (self-oracle writer; level 1-9, default 3)
  room     <in.map> <NEW out.map> [--bsp N] [--half x,y,z] [--level N] [--json]   replace bsp N's geometry (default 0) by a synthetic closed room (decoder-level fixture)
  optimise <map> [--json]                          measure vertex-cache order / weld / strips on the stock geometry (nothing is written)
Outputs must be NEW paths outside any game install (cache --allow-game-dir rules apply: --allow-game-dir).";

pub fn cli(args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let pos: Vec<&String> = { let mut v = Vec::new(); let mut i = 1; while i < args.len() { if matches!(args[i].as_str(), "--level" | "--bsp" | "--half") { i += 2 } else if args[i].starts_with("--") { i += 1 } else { v.push(&args[i]); i += 1 } } v };
    let emit_err = |e: &CacheError| -> i32 { if json { println!("{}", serde_json::json!({ "error": e })); } else { eprintln!("error: {e}"); } 2 };
    let level: u8 = flag("--level").and_then(|v| v.parse().ok()).unwrap_or(3);
    let allow = args.iter().any(|a| a == "--allow-game-dir");
    let opts = RepackOpts { level, allow_game_dir: allow, ..Default::default() };
    match args.first().map(|s| s.as_str()).unwrap_or("") {
        "verify" => {
            let Some(path) = pos.first() else { eprintln!("{USAGE}"); return 2 };
            let r = (|| -> R<(Vec<GeomReport>, Vec<PackStats>)> {
                let m = cw::open_map(Path::new(path.as_str()))?;
                let c = Cache::new(&m)?;
                let (mut reps, mut stats) = (Vec::new(), Vec::new());
                for lb in c.lbsp_list()? {
                    reps.push(verify_geometry(&c, &lb)?);
                    if args.iter().any(|a| a == "--oracle") { if let Some(g) = read_geometry(&c, &lb)? { stats.push(pack_vs_stock(&g)); } }
                }
                Ok((reps, stats))
            })();
            match r {
                Ok((reps, stats)) => {
                    let ok = reps.iter().all(|r| r.passed);
                    if json { println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "passed": ok, "bsps": reps, "oracle": stats })).unwrap()); }
                    else {
                        for r in &reps { println!("lbsp tag {}: {} sections, {} VBs, {} IBs", r.lbsp, r.sections, r.vertex_buffers, r.index_buffers); for c in &r.checks { println!("  {}  {}  [{}]", if c.pass { "PASS" } else { "FAIL" }, c.name, c.detail); } }
                        for st in &stats { println!("oracle: {} meshes, vb exact {} decode-equal-only {} decode-diff {}, uv2 {}/{}, ib {}/{}", st.meshes, st.vb_exact, st.vb_decode_equal, st.vb_decode_diff, st.uv2_exact, st.uv2_total, st.ib_exact, st.ib_total); }
                        println!("=> {}", if ok { "ALL PASS" } else { "FAILED" });
                    }
                    if ok { 0 } else { 1 }
                }
                Err(e) => emit_err(&e),
            }
        }
        "repack" => {
            if pos.len() < 2 { eprintln!("{USAGE}"); return 2; }
            match repack(Path::new(pos[0].as_str()), Path::new(pos[1].as_str()), &opts, None) {
                Ok(r) => {
                    let ok = r.output_verify.as_ref().map_or(true, |v| v.passed) && r.geometry_verify.iter().all(|g| g.passed);
                    if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else {
                        println!("{} -> {}  {} B ({})", r.input, r.output, r.write.bytes, r.write.mode);
                        for l in &r.lbsps { println!("  bsp {}: {} meshes, vb exact {} / decode-equal {} / diff {}, ib {}/{}, data {} B, ctl {} B", l.bsp_index, l.stats.meshes, l.stats.vb_exact, l.stats.vb_decode_equal, l.stats.vb_decode_diff, l.stats.ib_exact, l.stats.ib_total, l.write.data_bytes, l.write.ctl_bytes); }
                        for p in &r.pages { println!("  page {}: {} -> {} B compressed (level {}, {:.2}s), slot delta {}", p.index, p.old_csize, p.new_csize, p.level, p.secs_deflate, p.slot_delta); }
                        for (n, t) in &r.stages { println!("  stage {:<42} {:>8.3}s", n, t); }
                        println!("=> {}", if ok { "OUTPUT VERIFIED" } else { "OUTPUT FAILED VERIFICATION" });
                    }
                    if ok { 0 } else { 1 }
                }
                Err(e) => emit_err(&e),
            }
        }
        "room" => {
            if pos.len() < 2 { eprintln!("{USAGE}"); return 2; }
            let mut spec = RoomSpec::default();
            if let Some(h) = flag("--half") { let v: Vec<f32> = h.split(',').filter_map(|x| x.parse().ok()).collect(); if v.len() == 3 && v.iter().all(|x| *x > 0.1) { spec.half = [v[0], v[1], v[2]]; } else { eprintln!("--half needs three positive numbers x,y,z"); return 2; } }
            let bsp = flag("--bsp").and_then(|v| v.parse().ok()).unwrap_or(0);
            match pack_room(Path::new(pos[0].as_str()), Path::new(pos[1].as_str()), bsp, &spec, &opts) {
                Ok(r) => {
                    let ok = r.output_verify.as_ref().map_or(true, |v| v.passed) && r.geometry_verify.iter().all(|g| g.passed);
                    if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else {
                        println!("{} -> {}: room {:?}, {} verts, {} tris", r.input, r.output, r.room.half, r.vertices, r.triangles);
                        for n in &r.tag_patches { println!("  patch: {n}"); }
                        println!("  WARNING decoder-level fixture: the donor's collision, PVL, lightmap and instance tables still describe the OLD level; NOT a loadable level, NOT loaded in MCC");
                        println!("=> {}", if ok { "OUTPUT VERIFIED" } else { "OUTPUT FAILED VERIFICATION" });
                    }
                    if ok { 0 } else { 1 }
                }
                Err(e) => emit_err(&e),
            }
        }
        "optimise" => {
            let Some(path) = pos.first() else { eprintln!("{USAGE}"); return 2 };
            let r = (|| -> R<OptReport> {
                let m = cw::open_map(Path::new(path.as_str()))?;
                let c = Cache::new(&m)?;
                let mut all: Vec<Mesh> = Vec::new();
                for lb in c.lbsp_list()? { if let Some(g) = read_geometry(&c, &lb)? { all.extend(g.meshes.into_iter().flatten()); } }
                let refs: Vec<&Mesh> = all.iter().collect();
                Ok(optimise_report(&refs))
            })();
            match r {
                Ok(r) => { if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else { println!("{r:#?}"); } 0 }
                Err(e) => emit_err(&e),
            }
        }
        _ => { eprintln!("{USAGE}"); 2 }
    }
}

#[allow(dead_code)]
fn _unused(_: &Path, _: &CacheError) { let _ = hex(&[]); let _ = cw::HEADER_LEN; }

// ------------------------------------------------------------------------------------------------
// tests. Map-backed tests are #[ignore]d; run ONE MODULE PER PROCESS:
//   cargo test --profile quick -p hms-app geompack -- --ignored --test-threads=1 --nocapture
// ------------------------------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    pub fn maps_dir() -> PathBuf {
        for d in ["/mnt/990pro/SteamLibrary/steamapps/common/Halo The Master Chief Collection/haloreach/maps",
                  "/mnt/win/Program Files (x86)/Steam/steamapps/common/Halo The Master Chief Collection/haloreach/maps"] {
            if Path::new(d).is_dir() { return d.into(); }
        }
        panic!("no Reach maps folder found: these gates need real stock maps (a skipped gate is a vacuous gate)");
    }
    fn lerp_eq(a: f32, b: f32) -> bool { a.to_bits() == b.to_bits() }

    /// small pure unit gates (no map needed)
    #[test]
    fn codecs_roundtrip_bit_exact_for_every_representable_value() {
        // normals/tangents: every int16 survives decode->encode
        for raw in i16::MIN..=i16::MAX { let f = raw as f32 * INV32767; assert_eq!(enc_snorm(f), raw, "snorm {raw}"); }
        // uv2 / rigid uv: every u16 survives
        for raw in 0..=u16::MAX { let f = raw as f32 * INV65535; assert_eq!(enc_unorm16(f), raw, "unorm {raw}"); }
        // half: every finite half survives
        for h in 0..=u16::MAX { let f = half_to_f32(h); if f.is_finite() { assert_eq!(f32_to_half(f), h, "half {h:#x}"); } }
        // rigid position: decode(encode(p)) == p bit-exactly for pseudo-random p in a bbox
        let (mn, mx) = (-141.0f32, 37.5f32);
        let mut s = 0x1234_5678u32;
        for _ in 0..200_000 {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            let x = (s as f32 / u32::MAX as f32) as f32;
            let p = mn + x * (mx - mn);
            let e = enc_rigid_axis(p, mn, mx);
            assert!(lerp_eq(mn + e * (mx - mn), p), "rigid axis {p}");
        }
    }

    #[test]
    fn world_and_rigid_vertex_bytes_roundtrip() {
        let b = Bounds { head: 3, pos_min: [-4.0, 1.5, 0.25], pos_max: [9.0, 2.5, 7.0], uv_min: [-1.0, 0.0], uv_max: [6.5, 3.0] };
        let mut rng = 99u32;
        let mut raw = [0u8; 36];
        for fmt in [VFMT_WORLD, VFMT_RIGID] {
            for _ in 0..5000 {
                for byte in raw.iter_mut() { rng = rng.wrapping_mul(1664525).wrapping_add(1013904223); *byte = (rng >> 24) as u8; }
                if fmt == VFMT_RIGID { for i in 0..3 { let x = (raw[4 * i] as f32) / 255.0; raw[4 * i..4 * i + 4].copy_from_slice(&x.to_bits().to_le_bytes()); } }
                else { for i in 0..3 { let x = (raw[4 * i] as f32) - 100.0; raw[4 * i..4 * i + 4].copy_from_slice(&x.to_bits().to_le_bytes()); } raw[16] = 0; raw[17] = 0x3c; raw[18] = 0; raw[19] = 0x40; }
                raw[12..16].copy_from_slice(&0f32.to_bits().to_le_bytes());
                let v = decode_vertex(&raw, fmt, &b);
                let mut out = [0u8; 36];
                encode_vertex(&v, fmt, &b, &mut out);
                let v2 = decode_vertex(&out, fmt, &b);
                assert_eq!(v.pos.map(f32::to_bits), v2.pos.map(f32::to_bits), "decoded position must survive pack (fmt {fmt})");
                assert_eq!(v.normal, v2.normal); assert_eq!(v.tangent, v2.tangent); assert_eq!(v.nw, v2.nw); assert_eq!(v.tw, v2.tw);
                assert_eq!(v.uv.map(f32::to_bits), v2.uv.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn built_resource_shape_unit() {
        let vb0 = vec![1u8; 72]; let uv = vec![2u8; 8]; let ib = vec![3u8; 18];
        let set = BufferSet { vbs: vec![(DECL_WORLD, 2, &vb0), (DECL_UV2, 2, &uv)], ibs: vec![(IFMT_LIST, &ib)] };
        let r = build_resource(&set, RuntimeWords::ZERO);
        assert_eq!(r.ctl.len(), 40 * 2 + 28 + 12 * 3 + 24);
        assert_eq!(r.fixups.len(), 2 * 2 + 2 * 1 + 2);
        assert_eq!(r.ibs[0].off % 4, 0);
        assert_eq!(r.vbs[1].off, 72);
    }

    const GATE_MAPS: [&str; 5] = ["20_sword_slayer.map", "forge_halo.map", "45_aftship.map", "70_boneyard.map", "cex_beaver_creek.map"];

    #[test]
    #[ignore]
    fn stock_geometry_reads_verifies_rebuilds_and_repacks() {
        for name in GATE_MAPS {
            let path = maps_dir().join(name);
            if !path.exists() { eprintln!("skip {name}"); continue; }
            let m = cw::open_map(&path).unwrap();
            let c = Cache::new(&m).unwrap();
            let list = c.lbsp_list().unwrap();
            let t0 = std::time::Instant::now();
            for lb in &list {
                let rep = verify_geometry(&c, lb).unwrap();
                for k in &rep.checks { assert!(k.pass, "{name} lbsp {}: check failed: {} ({})", lb.lbsp_tag, k.name, k.detail); }
                let Some(g) = read_geometry(&c, lb).unwrap() else { eprintln!("{name} bsp {}: no geometry resource", lb.bsp_index); continue };
                let st = pack_vs_stock(&g);
                eprintln!("{name} bsp {} sections {} meshes {} (world {} rigid {}) world-vb-exact {} rigid-vb-exact {} rigid-pos-words {}/{} exact, max {} ulp, non-position bytes exact {} | verts {} tris {} | vb exact {} dec-equal-only {} dec-diff {} | uv2 {}/{} | ib {}/{} | tight bounds {} loose {} | pos_w!=0 {} (rigid {} world {}) nw!=0 {} tw!=0 {} | diff-by-offset {:?}",
                    lb.bsp_index, st.sections, st.meshes, st.world_meshes, st.rigid_meshes, st.world_vb_exact, st.rigid_vb_exact, st.rigid_pos_words_exact, st.rigid_pos_words, st.rigid_pos_max_ulp, st.non_position_bytes_exact, st.vertices, st.triangles, st.vb_exact, st.vb_decode_equal, st.vb_decode_diff, st.uv2_exact, st.uv2_total, st.ib_exact, st.ib_total,
                    st.tight_bounds, st.loose_bounds, st.pos_w_nonzero, st.rigid_pos_w_nonzero, st.world_pos_w_nonzero, st.nw_nonzero, st.tw_nonzero, st.diff_by_offset.iter().enumerate().filter(|x| *x.1 > 0).collect::<Vec<_>>());
                assert_eq!(st.vb_decode_diff, 0, "{name}: a packed vertex decodes differently from stock");
                assert_eq!(st.ib_exact, st.ib_total, "{name}: index buffers must repack bit-exactly");
                assert_eq!(st.uv2_exact, st.uv2_total, "{name}: UV2 streams must repack bit-exactly");
            }
            eprintln!("{name}: {} lbsp checked in {:.2}s", list.len(), t0.elapsed().as_secs_f64());
        }
    }

    // ---- end-to-end self-oracle through the PRODUCTION decoder (native/MccMapStudioDLL/MapBspParser.cpp via hms-native) ----
    use hms_native::NativeDll;
    #[derive(Debug, Clone, PartialEq)]
    struct MeshDump { sbsp: u32, mesh: u32, header: String, verts: Vec<u8>, idx: Vec<u8>, normals: Vec<u8>, tangents: Vec<u8>, binormals: Vec<u8>, uvs: Vec<u8>, uv2: Option<Vec<f32>> }
    fn native() -> NativeDll {
        let lib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/build-linux/libhalomapstudio.so");
        NativeDll::load(&lib).unwrap_or_else(|e| panic!("cannot load the production decoder {}: {e:#} (build it with native/build-linux.sh)", lib.display()))
    }
    fn native_dump(n: &NativeDll, path: &Path) -> Vec<MeshDump> {
        let c = n.open_cache(path.to_str().unwrap()).expect("native open_cache");
        let scnr = n.find_scenario(c).expect("scenario");
        let mut out = Vec::new();
        for sb in n.enumerate_sbsps(c, scnr, 64) {
            let Ok(b) = n.open_bsp(c, sb) else { continue };
            for i in 0..n.bsp_mesh_count(b) {
                let Some(m) = n.bsp_mesh(b, i) else { continue };
                let g = n.bsp_decode_geometry(b, i);
                out.push(MeshDump { sbsp: sb, mesh: i, header: format!("{m:?}"),
                    verts: g.as_ref().map(|g| g.vertices.clone()).unwrap_or_default(), idx: g.as_ref().map(|g| g.indices.clone()).unwrap_or_default(),
                    normals: n.bsp_decode_normals(b, i).unwrap_or_default(), tangents: n.bsp_decode_tangents(b, i).unwrap_or_default(),
                    binormals: n.bsp_decode_binormals(b, i).unwrap_or_default(), uvs: n.bsp_decode_uvs(b, i).unwrap_or_default(), uv2: n.bsp_decode_uv2(b, i) });
            }
            n.close_bsp(b);
        }
        n.close_cache(c);
        out
    }
    fn out_path(name: &str) -> PathBuf {
        let d = PathBuf::from(std::env::var("HOME").unwrap()).join("work-p4/out");
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        let _ = std::fs::remove_file(&p);
        p
    }
    fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }

    #[test]
    #[ignore]
    fn selforacle_repack_identity_decodes_identically_through_the_production_decoder() {
        let n = native();
        for name in ["20_sword_slayer.map", "forge_halo.map"] {
            let src = maps_dir().join(name);
            let d0 = native_dump(&n, &src);
            assert!(d0.len() > 100, "stock decode produced only {} meshes", d0.len());
            let out = out_path(&format!("{name}.repack_identity.map"));
            let rep = repack(&src, &out, &RepackOpts::default(), None).unwrap();
            for s in &rep.stages { eprintln!("  [{name}] stage {:<40} {:>8.3}s", s.0, s.1); }
            let ov = rep.output_verify.as_ref().unwrap();
            assert!(ov.passed, "{name}: cache verify of the output failed: {:?}", ov.checks.iter().filter(|c| !c.pass).map(|c| c.name.clone()).collect::<Vec<_>>());
            for g in &rep.geometry_verify { assert!(g.passed, "{name}: geometry verify failed {:?}", g.checks.iter().filter(|c| !c.pass).collect::<Vec<_>>()); }
            let d1 = native_dump(&n, &out);
            assert_eq!(d0.len(), d1.len(), "{name}: mesh count changed");
            let mut bad = 0;
            for (a, b) in d0.iter().zip(&d1) { if a != b { bad += 1; if bad < 4 { eprintln!("  MISMATCH sbsp {} mesh {} header {} vs {}", a.sbsp, a.mesh, a.header == b.header, a.verts == b.verts); } } }
            eprintln!("  [{name}] production decoder: {} meshes, {} bit-different (positions+normals+tangents+binormals+uv+uv2+indices+header)", d0.len(), bad);
            assert_eq!(bad, 0, "{name}: the production decoder reads the repacked geometry differently");
            for l in &rep.lbsps { eprintln!("  [{name}] bsp {} data {} -> {} B, ctl {} -> {} B, fixups {} -> {}", l.bsp_index, l.write.old_data_bytes, l.write.data_bytes, l.write.old_ctl_bytes, l.write.ctl_bytes, l.write.old_fixup_rows, l.write.fixup_rows); }
            for p in &rep.pages { eprintln!("  [{name}] page {} {} -> {} B compressed (dsize {}), slot delta {}, shifted {}, deflate L{} {:.2}s", p.index, p.old_csize, p.new_csize, p.dsize, p.slot_delta, p.shifted_pages, p.level, p.secs_deflate); }
            let _ = std::fs::remove_file(&out);
        }
    }

    #[test]
    #[ignore]
    fn selforacle_mutation_is_seen_by_the_production_decoder_and_nothing_else_changes() {
        let n = native();
        let name = "20_sword_slayer.map";
        let src = maps_dir().join(name);
        let d0 = native_dump(&n, &src);
        let out = out_path(&format!("{name}.repack_mutated.map"));
        let off = [10.0f32, -3.0, 2.5];
        let f = |_b: usize, _s: usize, m: &mut Mesh| {
            if m.format == VFMT_WORLD { for v in m.verts.iter_mut() { for i in 0..3 { v.pos[i] += off[i]; } for i in 0..2 { v.uv[i] = half_to_f32(f32_to_half(v.uv[i] + 0.25)); } } }
            else { m.bounds = None; } // force tight re-fit of rigid compression bounds (exercises the sbsp bbox row patch)
        };
        let rep = repack(&src, &out, &RepackOpts::default(), Some(&f)).unwrap();
        assert!(rep.output_verify.as_ref().unwrap().passed);
        let patched: usize = rep.lbsps.iter().map(|l| l.bbox_rows_patched).sum();
        eprintln!("  bbox rows patched: {patched}");
        assert!(patched > 100, "rigid refit must patch many bbox rows (sbsp + Lbsp copies)");
        let d1 = native_dump(&n, &out);
        assert_eq!(d0.len(), d1.len());
        let (mut cluster_ok, mut cluster_n, mut rigid_ok, mut rigid_n, mut max_rigid_err) = (0, 0, 0, 0, 0f32);
        for (a, b) in d0.iter().zip(&d1) {
            let inst = !a.header.contains("flags: 0,");
            if !inst {
                cluster_n += 1;
                let (pa, pb) = (f32s(&a.verts), f32s(&b.verts));
                let exp: Vec<f32> = pa.chunks(3).flat_map(|p| [p[0] + off[0], p[1] + off[1], p[2] + off[2]]).collect();
                let pos_ok = exp.len() == pb.len() && exp.iter().zip(&pb).all(|(x, y)| x.to_bits() == y.to_bits());
                let (ua, ub) = (f32s(&a.uvs), f32s(&b.uvs));
                let uv_ok = ua.len() == ub.len() && ua.iter().zip(&ub).all(|(x, y)| half_to_f32(f32_to_half(x + 0.25)).to_bits() == y.to_bits());
                if pos_ok && uv_ok && a.normals == b.normals && a.tangents == b.tangents && a.binormals == b.binormals && a.idx == b.idx && a.uv2 == b.uv2 { cluster_ok += 1; }
            } else {
                rigid_n += 1;
                let (pa, pb) = (f32s(&a.verts), f32s(&b.verts));
                let err = pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                max_rigid_err = max_rigid_err.max(err);
                if pa.len() == pb.len() && err < 1e-3 && a.normals == b.normals && a.idx == b.idx { rigid_ok += 1; }
            }
        }
        eprintln!("  cluster meshes shifted exactly: {cluster_ok}/{cluster_n}; instance meshes within 1e-3 after bounds refit: {rigid_ok}/{rigid_n} (max abs err {max_rigid_err:e})");
        assert_eq!(cluster_ok, cluster_n, "world/cluster mutation not seen exactly by the production decoder");
        assert_eq!(rigid_ok, rigid_n, "rigid refit changed decoded geometry beyond the error budget");
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    #[ignore]
    fn room_is_read_back_exactly_by_the_production_decoder() {
        let n = native();
        let name = "20_sword_slayer.map";
        let src = maps_dir().join(name);
        let out = out_path(&format!("{name}.room.map"));
        let spec = RoomSpec::default();
        let rep = pack_room(&src, &out, 0, &spec, &RepackOpts::default()).unwrap();
        for st in &rep.stages { eprintln!("  stage {:<30} {:>7.3}s", st.0, st.1); }
        for n in &rep.tag_patches { eprintln!("  patch: {n}"); }
        eprintln!("  room {} verts {} tris; resource data {} -> {} B, ctl {} -> {} B, fixups {} -> {}", rep.vertices, rep.triangles, rep.write.old_data_bytes, rep.write.data_bytes, rep.write.old_ctl_bytes, rep.write.ctl_bytes, rep.write.old_fixup_rows, rep.write.fixup_rows);
        let ov = rep.output_verify.as_ref().unwrap();
        assert!(ov.passed, "cache verify: {:?}", ov.checks.iter().filter(|c| !c.pass).map(|c| &c.name).collect::<Vec<_>>());
        for g in &rep.geometry_verify { assert!(g.passed, "geometry verify: {:?}", g.checks.iter().filter(|c| !c.pass).collect::<Vec<_>>()); }
        // expected values: the QUANTISED truth (decode of the packed bytes), also within the quantisation budget of the authored values
        let mesh = room_mesh(&spec);
        let pk = pack_mesh(&mesh, None);
        let dec: Vec<Vertex> = pk.vb.chunks_exact(VERT).map(|b| decode_vertex(b, VFMT_WORLD, &Bounds::identity())).collect();
        let uv2 = decode_uv2(pk.uv2.as_ref().unwrap());
        let cache_m = cw::open_map(&out).unwrap();
        let c = Cache::new(&cache_m).unwrap();
        let lb = c.lbsp_list().unwrap().into_iter().find(|l| l.bsp_index == 0).unwrap();
        let sb = lb.sbsp_tag.unwrap() as u32;
        let d1: Vec<MeshDump> = native_dump(&n, &out).into_iter().filter(|m| m.sbsp == sb).collect();
        assert_eq!(d1.len(), 3, "the room has 3 parts -> 3 production meshes, got {}", d1.len());
        let mut tri_total = 0;
        for (pi, md) in d1.iter().enumerate() {
            let p = &mesh.parts[pi];
            let (pos, nrm, tan, uv, u2) = (f32s(&md.verts), f32s(&md.normals), f32s(&md.tangents), f32s(&md.uvs), md.uv2.clone().expect("uv2"));
            assert_eq!(pos.len(), 3 * dec.len());
            for (i, v) in dec.iter().enumerate() {
                assert_eq!([pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]].map(f32::to_bits), v.pos.map(f32::to_bits), "position {i}");
                assert_eq!([nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]].map(f32::to_bits), v.normal.map(f32::to_bits), "normal {i}");
                assert_eq!([tan[3 * i], tan[3 * i + 1], tan[3 * i + 2]].map(f32::to_bits), v.tangent.map(f32::to_bits), "tangent {i}");
                assert_eq!([uv[2 * i], uv[2 * i + 1]].map(f32::to_bits), v.uv.map(f32::to_bits), "uv {i}");
                assert_eq!([u2[2 * i], u2[2 * i + 1]].map(f32::to_bits), uv2[i].map(f32::to_bits), "uv2 {i}");
                // within the quantisation budget of what the author gave
                for a in 0..3 { assert!((v.normal[a] - mesh.verts[i].normal[a]).abs() < 4e-5 && (v.pos[a] - mesh.verts[i].pos[a]).abs() == 0.0); }
                for a in 0..2 { assert!((v.uv[a] - mesh.verts[i].uv[a]).abs() < 2e-3 && (uv2[i][a] - mesh.uv2.as_ref().unwrap()[i][a]).abs() < 1e-4); }
            }
            let idx: Vec<u32> = md.idx.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect();
            let want = &mesh.indices[p.index_start as usize..(p.index_start + p.index_count) as usize];
            assert_eq!(&idx[..], want, "part {pi} indices");
            tri_total += idx.len() / 3;
        }
        assert_eq!(tri_total, 12);
        // closed room: every edge shared by exactly two triangles
        let mut e: HashMap<(u32, u32), i32> = HashMap::new();
        for t in mesh.indices.chunks_exact(3) { for k in 0..3 { let (a, b) = (t[k], t[(k + 1) % 3]); *e.entry((a.min(b), a.max(b))).or_default() += 1; } }
        // faces are separate quads (24 verts), so each quad has 4 boundary edges; interior diagonal shared by 2
        assert_eq!(e.values().filter(|&&c| c == 2).count(), 6, "one shared diagonal per quad");
        eprintln!("  production decoder reads the room back bit-exactly: 3 meshes, 24 verts, 12 tris");
        let _ = std::fs::remove_file(&out);
    }

    /// every named geometry check has a saboteur: corrupt ONE input in memory, the named check (and only the checks it implies) turn red
    #[test]
    #[ignore]
    fn geometry_checks_each_have_a_saboteur() {
        let path = maps_dir().join("45_aftship.map");
        let m = cw::open_map(&path).unwrap();
        let c = Cache::new(&m).unwrap();
        let lb = c.lbsp_list().unwrap().into_iter().find(|l| l.bsp_index == 1).unwrap();
        let g = read_geometry(&c, &lb).unwrap().unwrap();
        let (zb, _) = c.zone_blob().unwrap();
        let ctl0 = m[(zb + g.loc.ctl_off as u64) as usize..(zb + g.loc.ctl_off as u64) as usize + g.loc.ctl_size as usize].to_vec();
        let fx0: Vec<(u32, u32)> = (0..g.loc.fix_count as usize).map(|i| { let o = g.loc.fix_off as usize + 8 * i; (le32(&m, o), le32(&m, o + 4)) }).collect();
        let run = |secs: &[SectionRaw], res: &GeomResource, bb: &[Bounds], ctl: &[u8], fx: &[(u32, u32)], extent: u32| -> Vec<(String, bool)> {
            check_geometry(&GeomInputs { secs, res, bboxes: bb, ctl, fixups: fx, extent }).into_iter().map(|c| (c.name, c.pass)).collect()
        };
        let base = run(&g.secs, &g.res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(base.iter().all(|c| c.1), "positive control must be all green: {:?}", base.iter().filter(|c| !c.1).collect::<Vec<_>>());
        let red = |r: &[(String, bool)], needle: &str| r.iter().any(|c| !c.1 && c.0.contains(needle));
        let only = |r: &[(String, bool)], needle: &str| r.iter().filter(|c| !c.1).all(|c| c.0.contains(needle));
        // 1 control byte
        let mut ctl = ctl0.clone(); ctl[4] ^= 0x01;
        let r = run(&g.secs, &g.res, &g.bboxes, &ctl, &fx0, g.loc.extent);
        assert!(red(&r, "control block ==") && only(&r, "control block =="), "ctl saboteur: {:?}", r);
        // 2 fixup row
        let mut fx = fx0.clone(); fx[3].1 ^= 4;
        let r = run(&g.secs, &g.res, &g.bboxes, &ctl0, &fx, g.loc.extent);
        assert!(red(&r, "fixup rows") && only(&r, "fixup rows"), "fixup saboteur");
        // 3 layout: a VB offset moved
        let mut res = g.res.clone(); res.vbs[2].off += 4;
        let r = run(&g.secs, &res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "data layout"), "layout saboteur");
        // 4 slot too small
        let r = run(&g.secs, &g.res, &g.bboxes, &ctl0, &fx0, g.res.data.len() as u32 - 1);
        assert!(red(&r, "fits the donor slot") && only(&r, "fits the donor slot"), "extent saboteur");
        // 5 section points at a missing VB
        let mut secs = g.secs.clone(); let k = secs.iter().position(|s| s.vb_slot(0) >= 0).unwrap(); secs[k].row[24..26].copy_from_slice(&999i16.to_le_bytes());
        let r = run(&secs, &g.res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "primary VB exists"), "vb index saboteur");
        // 6 an index >= vertex count
        let mut res = g.res.clone();
        let s0 = g.secs.iter().find(|s| s.vb_slot(0) >= 0 && s.ib() >= 0 && s.ifmt() as u32 == IFMT_LIST && g.res.vbs[s.vb_slot(0) as usize].count <= 0xFFFF).unwrap();
        let ib = res.ibs[s0.ib() as usize]; res.data[ib.off as usize..ib.off as usize + 2].copy_from_slice(&0xFFFEu16.to_le_bytes());
        let r = run(&g.secs, &res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "every index <") , "index range saboteur");
        // 7 a part range is off by one
        let mut secs = g.secs.clone(); let k = secs.iter().position(|s| !s.parts.is_empty() && s.ib() >= 0).unwrap();
        let v = le32(&secs[k].parts[0], 4) + 3; secs[k].parts[0][4..8].copy_from_slice(&v.to_le_bytes());
        let r = run(&secs, &g.res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "parts tile"), "part saboteur");
        // 8 a subpart row missing
        let mut secs = g.secs.clone(); let k = secs.iter().position(|s| !s.parts.is_empty()).unwrap(); secs[k].subparts.clear();
        let r = run(&secs, &g.res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "subpart row"), "subpart saboteur");
        // 9 index format byte differs from the control record
        let mut secs = g.secs.clone(); let k = secs.iter().position(|s| s.ib() >= 0).unwrap(); secs[k].row[50] = 5;
        let r = run(&secs, &g.res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "IB exists and its format"), "ifmt saboteur");
        // 10 index count not a multiple of three
        let mut res = g.res.clone(); let ii = g.secs.iter().find(|s| s.ib() >= 0 && s.ifmt() as u32 == IFMT_LIST).unwrap().ib() as usize; res.ibs[ii].dlen -= 2;
        let r = run(&g.secs, &res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "multiple of 3"), "tri multiple saboteur");
        // 11 rigid section without a bbox row
        let r = run(&g.secs, &g.res, &[], &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "bounding-box row"), "bbox saboteur");
        // 12 wrong vertex stride in the control record for a world section
        let mut res = g.res.clone(); let ws = g.secs.iter().find(|s| s.vfmt() == VFMT_WORLD && s.vb_slot(0) >= 0).unwrap(); res.vbs[ws.vb_slot(0) as usize].decl = DECL_RIGID;
        let r = run(&g.secs, &res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "declared stride/size"), "decl saboteur");
        // 13 UV2 stream longer than the section
        let mut res = g.res.clone(); let u = ws.vb_slot(1); assert!(u >= 0); res.vbs[u as usize].count += 5;
        let r = run(&g.secs, &res, &g.bboxes, &ctl0, &fx0, g.loc.extent);
        assert!(red(&r, "UV2 stream"), "uv2 saboteur");
        eprintln!("  13 geometry-check saboteurs: each turned its named check red; positive control green");
    }

    #[test]
    #[ignore]
    fn optimisation_is_measured_on_stock_geometry() {
        for name in ["forge_halo.map", "20_sword_slayer.map", "70_boneyard.map", "45_aftship.map"] {
            let path = maps_dir().join(name);
            let m = cw::open_map(&path).unwrap();
            let c = Cache::new(&m).unwrap();
            let mut all: Vec<Mesh> = Vec::new();
            for lb in c.lbsp_list().unwrap() { if let Some(g) = read_geometry(&c, &lb).unwrap() { all.extend(g.meshes.into_iter().flatten()); } }
            let refs: Vec<&Mesh> = all.iter().collect();
            let r = optimise_report(&refs);
            let pct = |a: f64, b: f64| 100.0 * (a - b) / a.max(1e-12);
            eprintln!("OPT {name}: {} meshes {} tris {} verts | ACMR16 {:.3}->{:.3} ({:.1}% fewer misses) ACMR32 {:.3}->{:.3} ({:.1}%) | order preserved {}/{} | weld verts exact {}->{} fine {}->{} loose {}->{} (tris removed {} / {} / {}) | idx bytes list {} strip {} ({:.1}% smaller) | vb {} B uv2 {} B | pack {:.3}s ({:.2}s/Mtri) cache-opt {:.3}s ({:.2}s/Mtri) weld(3 tol) {:.3}s strips {:.3}s on {} threads",
                r.meshes, r.triangles, r.vertices, r.acmr16_before, r.acmr16_after, pct(r.acmr16_before, r.acmr16_after), r.acmr32_before, r.acmr32_after, pct(r.acmr32_before, r.acmr32_after), r.order_preserved_meshes, r.meshes,
                r.weld_exact.vertices_before, r.weld_exact.vertices_after, r.weld_fine.vertices_before, r.weld_fine.vertices_after, r.weld_loose.vertices_before, r.weld_loose.vertices_after,
                r.weld_exact.triangles_removed, r.weld_fine.triangles_removed, r.weld_loose.triangles_removed, r.list_index_bytes, r.strip_index_bytes, pct(r.list_index_bytes as f64, r.strip_index_bytes as f64),
                r.vb_bytes, r.uv2_bytes, r.secs_pack, r.pack_secs_per_mtri, r.secs_cache_opt, r.cache_opt_secs_per_mtri, r.secs_weld, r.secs_strip, r.threads);
            assert_eq!(r.order_violations, 0, "{name}: the cache reorder changed a triangle");
            assert!(r.acmr16_after <= r.acmr16_before + 1e-9, "{name}: reorder made ACMR worse");
        }
        // scale: replicate the biggest stock level to > 1 M triangles and time pack + cache optimisation
        let path = maps_dir().join("45_aftship.map");
        let m = cw::open_map(&path).unwrap();
        let c = Cache::new(&m).unwrap();
        let mut base: Vec<Mesh> = Vec::new();
        for lb in c.lbsp_list().unwrap() { if let Some(g) = read_geometry(&c, &lb).unwrap() { base.extend(g.meshes.into_iter().flatten()); } }
        let tris0: usize = base.iter().map(|m| m.indices.len() / 3).sum();
        let reps = (1_200_000 / tris0.max(1)) + 1;
        let big: Vec<&Mesh> = (0..reps).flat_map(|_| base.iter()).collect();
        let t = std::time::Instant::now();
        let packed: Vec<PackedMesh> = big.par_iter().map(|m| pack_mesh(m, None)).collect();
        let secs = t.elapsed().as_secs_f64();
        let tri: u64 = big.iter().map(|m| m.indices.len() as u64 / 3).sum();
        let t = std::time::Instant::now();
        let _opt: Vec<Mesh> = big.par_iter().map(|m| crate::geomopt::optimise_cache(m)).collect();
        let secs_o = t.elapsed().as_secs_f64();
        eprintln!("SCALE: {} triangles in {} meshes: pack {:.3}s = {:.3}s per Mtri; cache-optimise {:.3}s = {:.3}s per Mtri ({} threads); packed {} MB", tri, big.len(), secs, secs / (tri as f64 / 1e6), secs_o, secs_o / (tri as f64 / 1e6), rayon::current_num_threads(), packed.iter().map(|p| p.vb.len() + p.ib.len()).sum::<usize>() >> 20);
    }
}
