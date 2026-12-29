//! #cache-writer (M1)  A Halo: Reach MCC cache `.map` as a SECTION MODEL: parse, verify by recomputing
//! every derivable field from independent data, patch tag bytes in place with hash refresh, re-emit.
//!
//! Facts used here come from our own decode of the container (research/new-maps/01-cache-format.md,
//! re-derived by `research/new-maps/mapcheck.py` and by the engine's `cache_file_builder_security.cpp`
//! asserts in the Tool); nothing is taken from another community tool.
//!
//! Library rules (so a CLI verb, a script verb and an MCP tool are all thin wrappers):
//!  * every operation is a plain function returning a serde-serialisable report; nothing in here prints
//!    or exits (the `cli` function at the bottom is the only renderer);
//!  * errors are `CacheError` (what / field / offset / hint), meant to be read by an LLM;
//!  * long operations take an optional progress hook `FnMut(stage, done, total) -> bool` (false = cancel)
//!    but are synchronous;
//!  * output paths must be NEW files and must not be inside a game install (see `check_output_path`);
//!  * patches are named, bounds-checked edits that carry the expected OLD bytes.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const HEADER_LEN: usize = 0xA000;
const SECTION_NAMES: [&str; 4] = ["debug", "resource", "tag", "language_pack"];
/// Header byte ranges the engine zeroes before hashing the header (hash[0]); see 01 section 1.2.
const HASH_ZERO_RANGES: [(usize, usize); 8] =
    [(0x364, 4), (0x368, 0x44), (0x3CC, 0x100), (0x1E0, 0x100), (0x78, 8), (0x50, 0x28), (0x4FC, 8), (0x504, 8)];
const POINTER_EXPANDER: u64 = 0x5000_0000;

pub type Hook<'a> = &'a mut dyn FnMut(&str, u64, u64) -> bool;

// ------------------------------------------------------------------------------------------------
// errors
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct CacheError {
    /// short machine-readable class: not_a_cache, truncated, layout, tag_select, edit_mismatch, path, io, cancelled ...
    pub kind: &'static str,
    pub what: String,
    pub field: Option<String>,
    pub offset: Option<u64>,
    pub hint: String,
}
impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.kind, self.what)?;
        if let Some(x) = &self.field { write!(f, " (field {x})")?; }
        if let Some(o) = self.offset { write!(f, " (offset {o:#x})")?; }
        write!(f, ". Try: {}", self.hint)
    }
}
impl std::error::Error for CacheError {}

pub(crate) fn err(kind: &'static str, what: impl Into<String>, field: Option<&str>, offset: Option<u64>, hint: impl Into<String>) -> CacheError {
    CacheError { kind, what: what.into(), field: field.map(|s| s.to_string()), offset, hint: hint.into() }
}
pub(crate) fn io_err(what: &str, path: &Path, e: std::io::Error) -> CacheError {
    err("io", format!("{what} '{}': {e}", path.display()), None, None, "check the path exists, is readable, and the disk has space")
}
pub(crate) type R<T> = Result<T, CacheError>;

// ------------------------------------------------------------------------------------------------
// byte access
// ------------------------------------------------------------------------------------------------

pub(crate) fn u32at(d: &[u8], o: u64) -> R<u32> {
    let o = o as usize;
    d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| err("truncated", "read past end of file", None, Some(o as u64), "the file is shorter than its header claims; it is damaged or not a cache"))
}
pub(crate) fn u64at(d: &[u8], o: u64) -> R<u64> { Ok(u32at(d, o)? as u64 | (u32at(d, o + 4)? as u64) << 32) }
pub(crate) fn i16at(d: &[u8], o: u64) -> R<i16> {
    let o = o as usize;
    d.get(o..o + 2).map(|b| i16::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| err("truncated", "read past end of file", None, Some(o as u64), "the file is damaged"))
}
fn put32(h: &mut [u8], o: usize, v: u32) { h[o..o + 4].copy_from_slice(&v.to_le_bytes()); }
fn put64(h: &mut [u8], o: usize, v: u64) { h[o..o + 8].copy_from_slice(&v.to_le_bytes()); }
pub(crate) fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

// ------------------------------------------------------------------------------------------------
// layout (parsed model)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct Section {
    pub name: &'static str,
    /// file offset = section_offsets[i] + bounds[i].offset (mod 2^32)
    pub start: u64,
    pub size: u64,
    pub bound_off: u32,
    pub sec_off: u32,
}
#[derive(Debug, Clone, Serialize)]
pub struct DebugPart { pub label: &'static str, pub start: u64, pub end: u64 }
#[derive(Debug, Clone, Serialize)]
pub struct Page {
    pub index: usize,
    /// file offset of the 88-byte file-location row (inside tag memory)
    pub row: u64,
    pub flags: u8,
    pub codec: i8,
    pub shared: i16,
    pub off: i32,
    pub csize: i32,
    pub dsize: i32,
}
impl Page {
    pub fn own(&self) -> bool { self.shared < 0 && self.off >= 0 && self.csize > 0 }
}
#[derive(Debug, Clone)]
pub struct TagIndex {
    pub classes: Vec<String>,
    /// (group index, salt, raw pointer)
    pub inst: Vec<(i16, u16, u32)>,
}
#[derive(Debug, Clone)]
pub struct Layout {
    pub file_size: u64,
    pub sections: [Section; 4],
    /// indices into `sections`, in physical (file) order, empty sections omitted
    pub order: Vec<usize>,
    pub vbase: u64,
    pub bufs: [(u64, u32); 6],
    pub tag_start: u64,
    pub mask: u32,
    pub debug: Vec<DebugPart>,
    pub tags: Option<TagIndex>,
    pub page_src: &'static str,
    pub pages: Vec<Page>,
    pub res_base: u32,
}

impl Layout {
    pub fn parse(d: &[u8]) -> R<Layout> {
        if d.len() < HEADER_LEN { return Err(err("not_a_cache", format!("file is {} bytes, smaller than the 0xA000 header", d.len()), None, None, "this is not a Reach cache .map")); }
        if &d[0..4] != b"daeh" || u32at(d, 4)? != 13 || d[0xC] != 6 {
            return Err(err("not_a_cache", "magic/version/engine do not match a Reach MCC cache (daeh, 13, engine 6)", Some("header[0..0x10]"), Some(0), "only Halo: Reach .map files are supported by this verb"));
        }
        if u32at(d, 0x9FFC)? != 0x666F_6F74 { return Err(err("layout", "footer magic 'foot' missing at 0x9FFC", Some("footer"), Some(0x9FFC), "header is damaged")); }
        let mut sections: Vec<Section> = Vec::new();
        for i in 0..4 {
            let so = u32at(d, 0x4CC + 4 * i as u64)?;
            let bo = u32at(d, 0x4DC + 8 * i as u64)?;
            let bs = u32at(d, 0x4DC + 8 * i as u64 + 4)?;
            sections.push(Section { name: SECTION_NAMES[i], start: so.wrapping_add(bo) as u64, size: bs as u64, bound_off: bo, sec_off: so });
        }
        let mut order: Vec<usize> = (0..4).filter(|&i| sections[i].size > 0).collect();
        order.sort_by_key(|&i| sections[i].start);
        let sections: [Section; 4] = sections.try_into().unwrap();
        let mut pos = HEADER_LEN as u64;
        for &i in &order {
            let s = &sections[i];
            if s.start != pos { return Err(err("layout", format!("section '{}' starts at {:#x}, expected {:#x} (sections must tile the file after the header)", s.name, s.start, pos), Some(&format!("section_offsets/bounds[{i}]")), Some(0x4CC), "the section table is inconsistent with the file; run `cache verify` for the full list")); }
            pos += s.size;
        }
        if pos != d.len() as u64 { return Err(err("layout", format!("sections end at {:#x} but the file is {:#x} bytes", pos, d.len()), Some("section sizes / file size"), Some(8), "file is truncated or has trailing bytes")); }
        let mask = u32at(d, 0x364)?;
        // debug parts
        let mut debug = Vec::new();
        let dbg = &sections[0];
        if dbg.size > 0 {
            let h = |p: u32| p.wrapping_add(dbg.sec_off) as u64;
            let (fcount, fptr, fsize, fidx) = (u32at(d, 0x20)?, u32at(d, 0x24)?, u32at(d, 0x28)?, u32at(d, 0x2C)?);
            let (scount, sblob, ssize, sidx) = (u32at(d, 0x30)?, u32at(d, 0x34)?, u32at(d, 0x38)?, u32at(d, 0x3C)?);
            let (nscount, nsptr) = (u32at(d, 0x40)?, u32at(d, 0x44)?);
            for (label, a, len) in [
                ("string_id_index", h(sidx), 4 * scount as u64),
                ("string_id_blob", h(sblob), ssize as u64),
                ("string_id_namespaces", h(nsptr), 4 * nscount as u64),
                ("tag_names_blob", h(fptr), fsize as u64),
                ("tag_name_index", h(fidx), 4 * fcount as u64),
            ] {
                debug.push(DebugPart { label, start: a, end: a + len });
            }
            debug.sort_by_key(|p| p.start);
            let mut cur = dbg.start;
            for p in &debug {
                if p.start < cur || p.end > dbg.start + dbg.size {
                    return Err(err("layout", format!("debug part '{}' [{:#x},{:#x}) overlaps or leaves the debug section", p.label, p.start, p.end), Some("header 0x20..0x48 debug table"), Some(0x20), "debug table pointers are inconsistent"));
                }
                cur = p.end;
            }
        }
        // tag memory
        let tag = sections[2].clone();
        let (mut vbase, mut bufs, mut tags) = (0u64, [(0u64, 0u32); 6], None);
        let (mut page_src, mut pages, mut res_base) = ("none", Vec::new(), 0u32);
        if tag.size > 0 {
            vbase = u64at(d, 0x2E0)?;
            let mut p = vbase;
            for i in 0..6 {
                bufs[i] = (u64at(d, 0x300 + 0x10 * i as u64)?, u32at(d, 0x308 + 0x10 * i as u64)?);
                if bufs[i].1 == 0 && bufs[i].0 == 0 { continue; }
                if bufs[i].0 != p { return Err(err("layout", format!("tag buffer {i} base {:#x} != expected {:#x} (buffers must be contiguous from vbase)", bufs[i].0, p), Some(&format!("tag_buffer[{i}].base")), Some(0x300 + 0x10 * i as u64), "buffer table is inconsistent")); }
                p += bufs[i].1 as u64;
            }
            if p - vbase != tag.size { return Err(err("layout", format!("tag buffers sum to {:#x} but the tag section is {:#x}", p - vbase, tag.size), Some("tag_buffer sizes"), Some(0x308), "sizes inconsistent")); }
            let mut l = Layout { file_size: d.len() as u64, sections, order, vbase, bufs, tag_start: tag.start, mask, debug, tags: None, page_src: "none", pages: vec![], res_base: 0 };
            let ti = l.read_tag_index(d)?;
            res_base = u32at(d, 0x4D0)?;
            tags = Some(ti);
            l.tags = tags.clone();
            // resource pages from play (stock) or zone (HREK-built)
            let find = |g: &str| -> Option<u64> {
                let t = l.tags.as_ref()?;
                t.inst.iter().find(|(gi, _, raw)| *gi >= 0 && (*gi as usize) < t.classes.len() && t.classes[*gi as usize] == g && *raw != 0 && *raw != 0xFFFF_FFFF).and_then(|x| l.tag_off(x.2))
            };
            let blk = |o: u64| -> R<(i32, u64)> {
                let c = u32at(d, o)? as i32; let p = u32at(d, o + 4)?;
                Ok((c, if p != 0 { l.tag_off(p).unwrap_or(0) } else { 0 }))
            };
            let (pm, zm) = (find("play"), find("zone"));
            let (n, rows, src) = if let Some(pm) = pm { let (c, f) = blk(pm + 24)?; (c, f, "play") }
                else if let Some(zm) = zm { let (c, f) = blk(zm + 52)?; (c, f, "zone") }
                else { (0, 0, "none") };
            if n < 0 || (n > 0 && rows == 0) { return Err(err("layout", format!("page table of '{src}' tag has count {n} / pointer {rows:#x}"), Some("file locations block"), Some(rows), "tag memory pointer does not resolve inside the tag section")); }
            for i in 0..n as usize {
                let o = rows + 88 * i as u64;
                let b = d.get(o as usize..o as usize + 20).ok_or_else(|| err("truncated", "page row past end of file", None, Some(o), "damaged tag memory"))?;
                pages.push(Page { index: i, row: o, flags: b[2], codec: b[3] as i8, shared: i16::from_le_bytes([b[4], b[5]]),
                    off: i32::from_le_bytes(b[8..12].try_into().unwrap()), csize: i32::from_le_bytes(b[12..16].try_into().unwrap()), dsize: i32::from_le_bytes(b[16..20].try_into().unwrap()) });
            }
            page_src = src;
            l.page_src = page_src; l.pages = pages.clone(); l.res_base = res_base;
            return Ok(l);
        }
        Ok(Layout { file_size: d.len() as u64, sections, order, vbase, bufs, tag_start: tag.start, mask, debug, tags, page_src, pages, res_base })
    }

    /// #geom-pack  the segment ("default location") table: (primary page, secondary page, primary offset, secondary offset) per row.
    /// Stock maps carry it in `play` (+0x3C), EK-built maps in `zone` (+0x58); same choice as the page table.
    pub fn segment_rows(&self, d: &[u8]) -> R<Vec<(i16, i16, i32, i32)>> {
        let Some(t) = self.tags.as_ref() else { return Ok(vec![]) };
        let find = |g: &str| -> Option<u64> { t.inst.iter().find(|(gi, _, raw)| *gi >= 0 && (*gi as usize) < t.classes.len() && t.classes[*gi as usize] == g && *raw != 0 && *raw != 0xFFFF_FFFF).and_then(|x| self.tag_off(x.2)) };
        let (blk, _) = if self.page_src == "play" { (find("play").map(|o| o + 60), 0) } else { (find("zone").map(|o| o + 88), 0) };
        let Some(blk) = blk else { return Ok(vec![]) };
        let (c, p) = (u32at(d, blk)? as i32, u32at(d, blk + 4)?);
        if c <= 0 || p == 0 { return Ok(vec![]); }
        let rows = self.tag_off(p).ok_or_else(|| err("layout", "segment table pointer outside tag memory", Some("segments"), Some(blk), "damaged tag"))?;
        let mut out = Vec::with_capacity(c as usize);
        for i in 0..c as u64 {
            let o = (rows + 16 * i) as usize;
            let b = d.get(o..o + 16).ok_or_else(|| err("truncated", "segment row past end of file", Some("segments"), Some(o as u64), "damaged tag"))?;
            out.push((i16::from_le_bytes([b[0], b[1]]), i16::from_le_bytes([b[2], b[3]]), i32::from_le_bytes(b[4..8].try_into().unwrap()), i32::from_le_bytes(b[8..12].try_into().unwrap())));
        }
        Ok(out)
    }

    fn read_tag_index(&self, d: &[u8]) -> R<TagIndex> {
        let th = self.tag_off_addr(u64at(d, 0x2E8)?).ok_or_else(|| err("layout", "tags header address (0x2E8) is outside tag memory", Some("tags_header_when_loaded"), Some(0x2E8), "header damaged"))?;
        let (cc, cp, tc, tp) = (u32at(d, th)?, u64at(d, th + 8)?, u32at(d, th + 16)?, u64at(d, th + 24)?);
        let fcl = self.tag_off_addr(cp).ok_or_else(|| err("layout", "class table pointer outside tag memory", Some("class table"), Some(th + 8), "tag index damaged"))?;
        let ftb = self.tag_off_addr(tp).ok_or_else(|| err("layout", "tag table pointer outside tag memory", Some("tag instance table"), Some(th + 24), "tag index damaged"))?;
        let mut classes = Vec::with_capacity(cc as usize);
        for i in 0..cc as u64 {
            let o = (fcl + 16 * i) as usize;
            let b = d.get(o..o + 4).ok_or_else(|| err("truncated", "class table past end", None, Some(o as u64), "tag index damaged"))?;
            classes.push(String::from_utf8_lossy(&[b[3], b[2], b[1], b[0]]).into_owned());
        }
        let mut inst = Vec::with_capacity(tc as usize);
        for i in 0..tc as u64 {
            let o = ftb + 8 * i;
            inst.push((i16at(d, o)?, (u32at(d, o)? >> 16) as u16, u32at(d, o + 4)?));
        }
        Ok(TagIndex { classes, inst })
    }

    /// absolute tag-memory address -> file offset
    pub fn tag_off_addr(&self, a: u64) -> Option<u64> {
        let tag_size = self.sections[2].size;
        if a >= self.vbase && a < self.vbase + tag_size { Some(a - self.vbase + self.tag_start) } else { None }
    }
    /// 32-bit scaled tag pointer -> file offset
    pub fn tag_off(&self, raw: u32) -> Option<u64> { self.tag_off_addr(((raw as u64) << 2) + POINTER_EXPANDER) }
    /// which of the six tag buffers holds this file offset
    pub fn buffer_of(&self, file_off: u64) -> Option<usize> {
        let rel = file_off.checked_sub(self.tag_start)?;
        let mut p = 0u64;
        for (i, b) in self.bufs.iter().enumerate() {
            if rel >= p && rel < p + b.1 as u64 { return Some(i); }
            p += b.1 as u64;
        }
        None
    }
    pub fn tag_name(&self, d: &[u8], i: usize) -> Option<String> {
        let dbg = &self.sections[0];
        if dbg.size == 0 { return None; }
        let h = |p: u32| p.wrapping_add(dbg.sec_off) as u64;
        let (fcount, fptr, fsize, fidx) = (u32at(d, 0x20).ok()?, u32at(d, 0x24).ok()?, u32at(d, 0x28).ok()?, u32at(d, 0x2C).ok()?);
        if i >= fcount as usize { return None; }
        let off = u32at(d, h(fidx) + 4 * i as u64).ok()?;
        if off >= fsize { return None; }
        let s = (h(fptr) + off as u64) as usize;
        let e = d[s..].iter().position(|&b| b == 0)?;
        Some(String::from_utf8_lossy(&d[s..s + e]).into_owned())
    }
}

// ------------------------------------------------------------------------------------------------
// hashing (the three engine SHA-1s) -- computed from the chunks, never copied
// ------------------------------------------------------------------------------------------------

pub fn header_hash(header: &[u8]) -> [u8; 20] {
    let mut b = header[..HEADER_LEN].to_vec();
    for (o, n) in HASH_ZERO_RANGES { b[o..o + n].fill(0); }
    Sha1::digest(&b).into()
}

// ------------------------------------------------------------------------------------------------
// the assembler skeleton: header + ordered parts made of chunks
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum Data { Src { off: u64, len: u64 }, Owned(Vec<u8>) }
impl Data { fn len(&self) -> u64 { match self { Data::Src { len, .. } => *len, Data::Owned(v) => v.len() as u64 } } }
#[derive(Debug, Clone)]
pub struct Chunk { pub label: String, pub data: Data }
#[derive(Debug, Clone)]
pub struct Part {
    pub section: usize,
    /// Some(i) for tag buffer i
    pub buf: Option<usize>,
    pub chunks: Vec<Chunk>,
}
impl Part {
    pub fn len(&self) -> u64 { self.chunks.iter().map(|c| c.data.len()).sum() }
    fn feed(&self, src: &[u8], f: &mut dyn FnMut(&[u8])) {
        for c in &self.chunks {
            match &c.data { Data::Src { off, len } => f(&src[*off as usize..(*off + *len) as usize]), Data::Owned(v) => f(v) }
        }
    }
    /// bytes [rel, rel+n) of this part (through any earlier edits)
    pub fn read(&self, src: &[u8], rel: u64, n: u64) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let (mut pos, end) = (0u64, rel + n);
        for c in &self.chunks {
            let l = c.data.len();
            let (a, b) = (pos.max(rel), (pos + l).min(end));
            if a < b {
                let (ra, rb) = ((a - pos) as usize, (b - pos) as usize);
                match &c.data { Data::Src { off, .. } => out.extend_from_slice(&src[*off as usize + ra..*off as usize + rb]), Data::Owned(v) => out.extend_from_slice(&v[ra..rb]) }
            }
            pos += l;
        }
        if out.len() as u64 == n { Some(out) } else { None }
    }
    /// replace bytes [rel, rel+bytes.len()) (same length) by splitting chunks
    fn overwrite(&mut self, rel: u64, bytes: &[u8], label: &str) {
        let end = rel + bytes.len() as u64;
        let mut out: Vec<Chunk> = Vec::new();
        let mut pos = 0u64;
        for c in std::mem::take(&mut self.chunks) {
            let l = c.data.len();
            if pos + l <= rel || pos >= end { out.push(c); pos += l; continue; }
            let (a, b) = (rel.max(pos) - pos, end.min(pos + l) - pos);
            let piece = |lo: u64, hi: u64, lab: &str| -> Chunk {
                Chunk { label: lab.into(), data: match &c.data { Data::Src { off, .. } => Data::Src { off: off + lo, len: hi - lo }, Data::Owned(v) => Data::Owned(v[lo as usize..hi as usize].to_vec()) } }
            };
            if a > 0 { out.push(piece(0, a, &c.label)); }
            out.push(Chunk { label: label.into(), data: Data::Owned(bytes[(pos + a - rel) as usize..(pos + b - rel) as usize].to_vec()) });
            if b < l { out.push(piece(b, l, &c.label)); }
            pos += l;
        }
        self.chunks = out;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignatureMode {
    /// leave key id + RSA signature bytes exactly as the donor has them (identity copy)
    Keep,
    /// zero key id (0x3AC) and signature (0x3CC): the Workshop/EK-built shape
    ZeroWorkshop,
}

pub struct Assembly<'a> {
    pub src: &'a [u8],
    pub layout: Layout,
    pub header: Vec<u8>,
    /// physical order, non-empty sections only
    pub parts: Vec<Part>,
}

impl<'a> Assembly<'a> {
    /// Split the donor into parts. Every byte of the file belongs to the header or to exactly one chunk.
    pub fn from_layout(src: &'a [u8], layout: Layout) -> R<Assembly<'a>> {
        let mut parts = Vec::new();
        for &si in &layout.order {
            let s = &layout.sections[si];
            let (a0, a1) = (s.start, s.start + s.size);
            let mk = |label: String, a: u64, b: u64| Chunk { label, data: Data::Src { off: a, len: b - a } };
            match si {
                0 => {
                    let mut ch = Vec::new();
                    let mut cur = a0;
                    for p in &layout.debug {
                        if p.start > cur { ch.push(mk("debug padding".into(), cur, p.start)); }
                        if p.end > p.start { ch.push(mk(p.label.into(), p.start, p.end)); }
                        cur = p.end;
                    }
                    if cur < a1 { ch.push(mk("debug padding".into(), cur, a1)); }
                    parts.push(Part { section: si, buf: None, chunks: ch });
                }
                1 => {
                    let mut iv: Vec<(u64, u64, usize)> = layout.pages.iter().filter(|p| p.own())
                        .map(|p| { let a = layout.res_base.wrapping_add(p.off as u32) as u64; (a, a + p.csize as u64, p.index) }).collect();
                    iv.sort();
                    let mut ch = Vec::new();
                    let mut cur = a0;
                    for (a, b, idx) in iv {
                        if a < a0 || b > a1 { return Err(err("layout", format!("page {idx} [{a:#x},{b:#x}) lies outside the resource section"), Some("file location"), Some(layout.pages[idx].row), "page table is inconsistent")); }
                        if a > cur { ch.push(mk("resource padding".into(), cur, a)); }
                        if b > cur { ch.push(mk(format!("page {idx}"), cur.max(a), b)); cur = b; }
                    }
                    if cur < a1 { ch.push(mk("resource padding".into(), cur, a1)); }
                    parts.push(Part { section: si, buf: None, chunks: ch });
                }
                2 => {
                    let mut p = a0;
                    for (i, b) in layout.bufs.iter().enumerate() {
                        if b.1 == 0 { continue; }
                        parts.push(Part { section: si, buf: Some(i), chunks: vec![mk(format!("tag buffer {i}"), p, p + b.1 as u64)] });
                        p += b.1 as u64;
                    }
                }
                _ => parts.push(Part { section: si, buf: None, chunks: vec![mk("language pack".into(), a0, a1)] }),
            }
        }
        let header = src[..HEADER_LEN].to_vec();
        Ok(Assembly { src, layout, header, parts })
    }

    /// Re-derive every derivable header field from the parts (sizes, section offsets, buffer table, file size)
    /// and recompute the three content hashes. This is the part that is NOT a copy of the donor header.
    pub fn finalize(&mut self, sig: SignatureMode, refresh_hashes: bool) -> R<()> {
        // align non-tag sections to 0x1000 with an explicit pad chunk
        for pt in self.parts.iter_mut() {
            let l = pt.len();
            if pt.section != 2 && l % 0x1000 != 0 {
                let pad = 0x1000 - l % 0x1000;
                pt.chunks.push(Chunk { label: "align pad".into(), data: Data::Owned(vec![0; pad as usize]) });
            }
        }
        let mut sec_size = [0u64; 4];
        for pt in &self.parts { sec_size[pt.section] += pt.len(); }
        let mut pos = HEADER_LEN as u64;
        let mut sec_start = [0u64; 4];
        let mut seen = [false; 4];
        for pt in &self.parts {
            if !seen[pt.section] { seen[pt.section] = true; sec_start[pt.section] = pos; pos += sec_size[pt.section]; }
        }
        let h = &mut self.header;
        for i in 0..4 {
            if !seen[i] { continue; }
            let bo = self.layout.sections[i].bound_off;
            put32(h, 0x4CC + 4 * i, (sec_start[i] as u32).wrapping_sub(bo));
            put32(h, 0x4DC + 8 * i + 4, sec_size[i] as u32);
        }
        if seen[1] { let v = u32at(h, 0x4CC + 4)?; put32(h, 0x4D0, v); }
        put32(h, 0x08, pos as u32);
        if seen[2] {
            put32(h, 0x10, self.layout.sections[2].bound_off);
            put32(h, 0x14, sec_size[2] as u32);
            let mut p = self.layout.vbase;
            put64(h, 0x2E0, self.layout.vbase);
            let mut bsz = [0u64; 6];
            for pt in &self.parts { if let Some(b) = pt.buf { bsz[b] += pt.len(); } }
            for i in 0..6 {
                let absent = self.layout.bufs[i].1 == 0 && self.layout.bufs[i].0 == 0;
                if absent && bsz[i] == 0 { continue; }
                put64(h, 0x300 + 0x10 * i, p);
                put32(h, 0x308 + 0x10 * i, bsz[i] as u32);
                p += bsz[i];
            }
        }
        if sig == SignatureMode::ZeroWorkshop { h[0x3AC..0x4CC].fill(0); }
        if refresh_hashes {
            let (mut h1, mut h2) = (None, None);
            let hdr_clone = self.header.clone();
            let src = self.src;
            let parts = &self.parts;
            let hash_bufs = |lo: usize, hi: usize| -> [u8; 20] {
                let mut s = Sha1::new();
                for pt in parts { if let Some(b) = pt.buf { if b >= lo && b < hi { pt.feed(src, &mut |x| s.update(x)); } } }
                s.finalize().into()
            };
            if seen[2] && (u32at(&self.header, 0x364)? & 6) == 6 {
                let (a, b) = rayon::join(|| hash_bufs(0, 3), || hash_bufs(3, 6));
                h1 = Some(a); h2 = Some(b);
            }
            // header hash last: it covers the (zeroed-range) header only, so it is independent of the tag hashes
            if let Some(a) = h1 { self.header[0x384..0x398].copy_from_slice(&a); }
            if let Some(b) = h2 { self.header[0x398..0x3AC].copy_from_slice(&b); }
            let _ = hdr_clone;
            let h0 = header_hash(&self.header);
            self.header[0x370..0x384].copy_from_slice(&h0);
        }
        Ok(())
    }

    /// True when every chunk lands at the offset it came from (a same-size edit): the output can be a
    /// reflink/copy_file_range copy of the donor plus a few small writes.
    pub fn identity_layout(&self) -> bool {
        let mut pos = HEADER_LEN as u64;
        for pt in &self.parts {
            for c in &pt.chunks {
                if let Data::Src { off, .. } = &c.data { if *off != pos { return false; } }
                pos += c.data.len();
            }
        }
        pos == self.src.len() as u64
    }

    fn part_of_file_off(&self, off: u64) -> Option<(usize, u64)> {
        let (mut pos, _) = (HEADER_LEN as u64, 0);
        // identity layout positions: walk parts in order
        for (i, pt) in self.parts.iter().enumerate() {
            let l = pt.len();
            if off >= pos && off < pos + l { return Some((i, off - pos)); }
            pos += l;
        }
        None
    }

    /// #grow  Grow the tag section at its LOW end by `delta` zero bytes (research/new-maps/01 s1.3 / s7.3): the expected
    /// base address (`vbase`, header 0x2E0) moves DOWN by `delta` and the lowest present tag buffer (buffer 0, the play
    /// tag's, on stock maps; buffer 1 on EK builds that have no buffer 0) is enlarged by the same amount, with the new
    /// zeros in FRONT of its old bytes. Every existing tag keeps its absolute address (tag pointers are absolute), so no
    /// pointer is touched. `finalize` then re-derives header 0x08/0x10/0x14, the buffer table, `bounds[2].size`, the
    /// `section_offsets[]` of the sections after the tag section, and hash[1] (buffers 0-2 are hashed).
    /// `delta` must be a non-zero multiple of 64 KB (the builder's alignment) and the result must stay inside the tag window.
    /// Call it AFTER `apply_edit` (edits resolve addresses through the donor's `vbase`).
    pub fn grow_tag_section(&mut self, delta: u64) -> R<GrowReport> {
        if delta == 0 || delta % 0x1_0000 != 0 {
            return Err(err("grow", format!("growth {delta:#x} is not a non-zero multiple of 64 KB"), Some("delta"), None, "use a multiple of 0x10000, e.g. 0x10000, 0x100000"));
        }
        let first = self.parts.iter().position(|p| p.buf.is_some())
            .ok_or_else(|| err("grow", "this file has no tag section to grow", None, None, "grow a level map, not shared.map/campaign.map"))?;
        let old_vbase = self.layout.vbase;
        let old_size = self.layout.sections[2].size;
        if old_vbase.checked_sub(delta).map_or(true, |v| v < TAG_WINDOW_MIN) {
            return Err(err("grow", format!("growing by {delta:#x} would move the tag base {old_vbase:#x} below the tag window minimum {TAG_WINDOW_MIN:#x}"), Some("delta"), None, "use a smaller growth (the window is 0x150000000..0x1D0000000)"));
        }
        let buf = self.parts[first].buf.unwrap();
        self.parts[first].chunks.insert(0, Chunk { label: format!("grown tag space (+{delta:#x}, zero)"), data: Data::Owned(vec![0u8; delta as usize]) });
        self.layout.vbase = old_vbase - delta;
        // tag_off() of this layout is now post-growth; the section grows by delta
        self.layout.sections[2].size = old_size + delta;
        Ok(GrowReport { delta, buffer: buf, old_vbase, new_vbase: old_vbase - delta, old_tag_size: old_size, new_tag_size: old_size + delta })
    }

    /// #geom-pack  Same-size patch of bytes inside ONE tag buffer, addressed by the DONOR file offset (no tag selector).
    /// `expect` (when given) is compared with the donor bytes first. Fails (structured) if the range was already replaced
    /// by an earlier edit, crosses a tag-buffer boundary, or is not in tag memory. Because it resolves the donor offset
    /// through the surviving `Src` chunks, it stays correct after `replace_page` has moved later sections.
    pub fn patch_file(&mut self, foff: u64, expect: Option<&[u8]>, new: &[u8], label: &str) -> R<()> {
        let n = new.len() as u64;
        if n == 0 { return Ok(()); }
        let (b0, b1) = (self.layout.buffer_of(foff), self.layout.buffer_of(foff + n - 1));
        if b0.is_none() || b0 != b1 {
            return Err(err("edit_mismatch", format!("patch [{foff:#x},+{n}) is outside tag memory or crosses a tag-buffer boundary"), Some("offset"), Some(foff), "stay inside one tag buffer"));
        }
        if let Some(e) = expect {
            let have = self.src.get(foff as usize..(foff + n) as usize).ok_or_else(|| err("truncated", "patch range past end of donor", None, Some(foff), "internal"))?;
            if have != e { return Err(err("edit_mismatch", format!("old-value check failed: donor has {} but the patch expected {}", hex(have), hex(e)), Some("expect"), Some(foff), "the donor does not hold the bytes the caller assumed")); }
        }
        for pi in 0..self.parts.len() {
            if self.parts[pi].buf.is_none() { continue; }
            let mut pos = 0u64;
            let mut hit: Option<u64> = None;
            for c in &self.parts[pi].chunks {
                if let Data::Src { off, len } = &c.data {
                    if foff >= *off && foff + n <= *off + *len { hit = Some(pos + (foff - *off)); break; }
                }
                pos += c.data.len();
            }
            if let Some(rel) = hit { self.parts[pi].overwrite(rel, new, label); return Ok(()); }
        }
        Err(err("edit_mismatch", format!("patch [{foff:#x},+{n}) overlaps bytes that an earlier edit already replaced (or is not donor tag memory)"), Some("offset"), Some(foff), "apply each byte range once, in one patch"))
    }

    /// #geom-pack  Replace the decompressed content of own page `idx` by `new_data`: deflate it (`level` 1-9, miniz), derive
    /// the page row (compressed size, decompressed size, ~crc32, SHA-1 of all / first 1 KB / last 1 KB), keep the page in
    /// its old 4 KB-aligned slot when the new stream fits (so NO later page moves), otherwise grow the slot and shift every
    /// later page (their row offsets are patched). Returns the numbers. The caller re-runs `finalize` afterwards.
    pub fn replace_page(&mut self, idx: usize, new_data: &[u8], level: u8) -> R<PageReplace> {
        let p = self.layout.pages.get(idx).cloned().ok_or_else(|| err("tag_select", format!("page {idx} does not exist ({} pages)", self.layout.pages.len()), Some("page"), None, "pick a page index below the page count"))?;
        if !p.own() { return Err(err("tag_select", format!("page {idx} is not an own page of this map (shared file {}, csize {})", p.shared, p.csize), Some("page"), Some(p.row), "only pages stored in this .map can be replaced; shared.map is never touched")); }
        if p.codec != 0 { return Err(err("layout", format!("page {idx} uses codec {} (only eslib/raw-deflate = 0 is supported)", p.codec), Some("codec"), Some(p.row), "unsupported page codec")); }
        if new_data.is_empty() { return Err(err("layout", "empty replacement page", Some("new_data"), None, "a page must hold data")); }
        let t0 = Instant::now();
        let stream = miniz_oxide::deflate::compress_to_vec(new_data, level.clamp(1, 10));
        let secs_deflate = t0.elapsed().as_secs_f64();
        let (crc, sha_all) = rayon::join(|| !crc32fast::hash(new_data), || Sha1::digest(new_data));
        let k = new_data.len().min(0x400);
        let sha_first = Sha1::digest(&new_data[..k]);
        let sha_last = Sha1::digest(&new_data[new_data.len() - k..]);
        // find the resource part and the chunk
        let rp = self.parts.iter().position(|pt| pt.section == 1).ok_or_else(|| err("layout", "no resource section", None, None, "internal"))?;
        let label = format!("page {idx}");
        let ci = self.parts[rp].chunks.iter().position(|c| c.label == label).ok_or_else(|| err("layout", format!("page {idx} has no chunk in the resource section"), None, None, "internal"))?;
        let old_len = self.parts[rp].chunks[ci].data.len();
        let has_pad = self.parts[rp].chunks.get(ci + 1).map_or(false, |c| c.label == "resource padding");
        let last_page = !self.parts[rp].chunks[ci + 1..].iter().any(|c| c.label.starts_with("page "));
        let old_total = old_len + if has_pad { self.parts[rp].chunks[ci + 1].data.len() } else { 0 };
        let l = stream.len() as u64;
        let aligned = (l + 0xFFF) & !0xFFF;
        let new_total = if last_page { l } else if aligned <= old_total { old_total } else { aligned };
        let delta = new_total as i64 - old_total as i64;
        // row patches FIRST (they resolve donor offsets; the chunk surgery below moves later parts)
        let mut row = self.src[p.row as usize..p.row as usize + 88].to_vec();
        let old_row = row.clone();
        row[12..16].copy_from_slice(&(stream.len() as i32).to_le_bytes());
        row[16..20].copy_from_slice(&(new_data.len() as i32).to_le_bytes());
        row[20..24].copy_from_slice(&crc.to_le_bytes());
        row[24..44].copy_from_slice(&sha_all);
        row[44..64].copy_from_slice(&sha_first);
        row[64..84].copy_from_slice(&sha_last);
        self.patch_file(p.row, Some(&old_row), &row, "page row (replace_page)")?;
        let mut shifted = 0usize;
        if delta != 0 {
            let later: Vec<usize> = self.parts[rp].chunks[ci + 1..].iter().filter_map(|c| c.label.strip_prefix("page ").and_then(|s| s.parse().ok())).collect();
            for j in later {
                let pj = self.layout.pages[j].clone();
                let noff = (pj.off as i64 + delta) as i32;
                let old = pj.off.to_le_bytes();
                self.patch_file(pj.row + 8, Some(&old), &noff.to_le_bytes(), "page row offset (shift)")?;
                shifted += 1;
            }
        }
        let mut repl = vec![Chunk { label: label.clone(), data: Data::Owned(stream.clone()) }];
        if new_total > l { repl.push(Chunk { label: "resource padding".into(), data: Data::Owned(vec![0u8; (new_total - l) as usize]) }); }
        let end = ci + 1 + has_pad as usize;
        self.parts[rp].chunks.splice(ci..end, repl);
        Ok(PageReplace { index: idx, old_csize: p.csize, new_csize: stream.len() as i32, dsize: new_data.len() as i32, slot_bytes: new_total, slot_delta: delta, shifted_pages: shifted, level, secs_deflate })
    }

    /// #geom-pack  Re-pack the resource section: `dedupe` points every later own page whose decompressed content is identical
    /// (same size, CRC and SHA-1 in its row) at the FIRST copy's bytes and drops its own bytes; `compact` removes every
    /// padding hole except the 4 KB alignment between pages. Rows of moved pages get new offsets; nothing is re-deflated.
    /// FILE SIZE / DISK READ only (INFERRED: the engine inflates a page per use, so shared bytes cost no runtime memory).
    /// Engine tolerance of two page rows addressing the same bytes is UNRESOLVED (no MCC run): off by default in the CLI.
    pub fn pack_pages(&mut self, dedupe: bool, compact: bool) -> R<PagePackReport> {
        let rp = self.parts.iter().position(|pt| pt.section == 1).ok_or_else(|| err("layout", "no resource section", None, None, "internal"))?;
        let old_len = self.parts[rp].len();
        // pages in physical order with their chunks
        let mut order: Vec<(usize, usize)> = Vec::new(); // (chunk index, page index)
        for (ci, c) in self.parts[rp].chunks.iter().enumerate() { if let Some(j) = c.label.strip_prefix("page ").and_then(|x| x.parse::<usize>().ok()) { order.push((ci, j)); } }
        // duplicate groups by (dsize, crc, sha-all) straight from the rows (the verifier proves the rows match the data)
        let mut first_of: std::collections::HashMap<(i32, [u8; 4], [u8; 20]), usize> = std::collections::HashMap::new();
        let mut alias: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        if dedupe {
            for &(_, j) in &order {
                let p = &self.layout.pages[j];
                if !p.own() { continue; }
                let row = &self.src[p.row as usize..p.row as usize + 88];
                let key = (p.dsize, row[20..24].try_into().unwrap(), row[24..44].try_into().unwrap());
                match first_of.get(&key) { Some(&f) => { alias.insert(j, f); } None => { first_of.insert(key, j); } }
            }
        }
        // new layout: walk the chunks, drop aliased pages (and, with compact, padding), re-pad pages to 4 KB
        let mut new_chunks: Vec<Chunk> = Vec::new();
        let mut new_off: std::collections::HashMap<usize, i64> = std::collections::HashMap::new();
        let res_start_rel: i64 = 0; // offsets below are relative to the start of the resource part
        let mut pos: i64 = res_start_rel;
        let old_chunks = std::mem::take(&mut self.parts[rp].chunks);
        let mut dropped_bytes = 0u64;
        let mut i = 0;
        while i < old_chunks.len() {
            let c = &old_chunks[i];
            if let Some(j) = c.label.strip_prefix("page ").and_then(|x| x.parse::<usize>().ok()) {
                if let Some(&f) = alias.get(&j) { dropped_bytes += c.data.len(); let _ = f; i += 1; if old_chunks.get(i).map_or(false, |n| n.label == "resource padding") { dropped_bytes += old_chunks[i].data.len(); i += 1; } continue; }
                new_off.insert(j, pos);
                let l = c.data.len() as i64;
                new_chunks.push(c.clone());
                pos += l;
                i += 1;
                // the padding that followed: keep as is, or compact to 4 KB alignment
                let pad_old = if old_chunks.get(i).map_or(false, |n| n.label == "resource padding") { let n = old_chunks[i].data.len() as i64; i += 1; n } else { 0 };
                let pad_new = if compact { ((pos + 0xFFF) & !0xFFF) - pos } else { pad_old };
                if pad_new > 0 { new_chunks.push(Chunk { label: "resource padding".into(), data: Data::Owned(vec![0u8; pad_new as usize]) }); pos += pad_new; }
                dropped_bytes += (pad_old - pad_new).max(0) as u64;
                continue;
            }
            // non-page chunk (leading padding etc.): keep, or drop with compact when it is a pure hole
            if compact && c.label == "resource padding" { dropped_bytes += c.data.len() as u64; i += 1; continue; }
            pos += c.data.len() as i64;
            new_chunks.push(c.clone());
            i += 1;
        }
        // row patches: every page whose offset changed, and every aliased page
        let sec_start = self.layout.sections[1].start as i64;
        let res_base = self.layout.res_base as i64;
        let mut patched = 0usize;
        let mut pairs: Vec<(usize, i64)> = new_off.iter().map(|(&j, &o)| (j, o)).collect();
        for (&j, &f) in &alias { pairs.push((j, *new_off.get(&f).ok_or_else(|| err("layout", "alias target missing", None, None, "internal"))?)); }
        pairs.sort();
        for (j, rel) in pairs {
            let p = self.layout.pages[j].clone();
            let new_row_off = ((sec_start + rel) - res_base) as i32;
            if new_row_off != p.off { self.patch_file(p.row + 8, Some(&p.off.to_le_bytes()), &new_row_off.to_le_bytes(), "page row offset (pack_pages)")?; patched += 1; }
        }
        self.parts[rp].chunks = new_chunks;
        let new_len = self.parts[rp].len();
        Ok(PagePackReport { aliased_pages: alias.len(), rows_patched: patched, bytes_before: old_len, bytes_after: new_len, bytes_saved: old_len.saturating_sub(new_len), dropped_bytes })
    }

    /// Apply one named, bounds-checked, old-value-checked edit. Returns the change record.
    pub fn apply_edit(&mut self, e: &TagEdit) -> R<ChangedField> {
        let layout = &self.layout;
        let ti = layout.tags.as_ref().ok_or_else(|| err("tag_select", "this file has no tag section (resource-only container)", None, None, "edit a level map, not shared.map/campaign.map"))?;
        let idx = match &e.tag {
            TagSel::Index(i) => *i as usize,
            TagSel::Group(g) => {
                let hits: Vec<usize> = ti.inst.iter().enumerate().filter(|(_, (gi, _, raw))| *gi >= 0 && (*gi as usize) < ti.classes.len() && &ti.classes[*gi as usize] == g && *raw != 0 && *raw != 0xFFFF_FFFF).map(|(i, _)| i).collect();
                match hits.len() {
                    1 => hits[0],
                    0 => return Err(err("tag_select", format!("no tag with group '{g}' has data"), Some("tag"), None, "check the 4-letter group (e.g. scnr) or select by name")),
                    n => return Err(err("tag_select", format!("group '{g}' matches {n} tags"), Some("tag"), None, format!("select by name or index; first indices: {:?}", &hits[..hits.len().min(8)]))),
                }
            }
            TagSel::Name(nm) => {
                let n = ti.inst.len();
                let hits: Vec<usize> = (0..n).filter(|&i| layout.tag_name(self.src, i).map_or(false, |x| x.eq_ignore_ascii_case(nm))).collect();
                match hits.len() { 1 => hits[0], 0 => return Err(err("tag_select", format!("no tag named '{nm}'"), Some("tag"), None, "names are the debug-section tag names, e.g. levels\\multi\\forge_halo\\forge_halo")), k => return Err(err("tag_select", format!("name '{nm}' matches {k} tags (group differs)"), Some("tag"), None, "select by index")) }
            }
        };
        let (_, _, raw) = *ti.inst.get(idx).ok_or_else(|| err("tag_select", format!("tag index {idx} >= {}", ti.inst.len()), Some("tag"), None, "use an index below the tag count"))?;
        let base = layout.tag_off(raw).ok_or_else(|| err("tag_select", format!("tag {idx} has no data in this map (raw pointer {raw:#x})"), Some("tag"), None, "pick a tag with data"))?;
        let foff = base + e.offset as u64;
        let new = e.new.bytes();
        let old_expect = e.expect.bytes();
        if old_expect.len() != new.len() { return Err(err("edit_mismatch", format!("expected-old ({}) and new ({}) values differ in width", old_expect.len(), new.len()), Some("value"), None, "edits are same-size in M1; use the same type for old and new")); }
        let (b0, b1) = (layout.buffer_of(foff), layout.buffer_of(foff + new.len() as u64 - 1));
        if b0.is_none() || b0 != b1 {
            return Err(err("edit_mismatch", format!("edit [{foff:#x},+{}) is outside tag memory or crosses a tag-buffer boundary", new.len()), Some("offset"), Some(foff), "offset is relative to the tag's root struct start; stay inside the tag"));
        }
        let (pi, rel) = self.part_of_file_off(foff).ok_or_else(|| err("layout", "edit offset not in any part", None, Some(foff), "internal"))?;
        let cur = self.parts[pi].read(self.src, rel, new.len() as u64).ok_or_else(|| err("layout", "edit read failed", None, Some(foff), "internal"))?;
        if cur != old_expect {
            return Err(err("edit_mismatch", format!("old-value check failed: file has {} but the edit expected {}", hex(&cur), hex(&old_expect)), Some("expect"), Some(foff), "re-read the field with `cache peek` and pass its current value as the expected old value"));
        }
        self.parts[pi].overwrite(rel, &new, "edited");
        Ok(ChangedField { name: format!("tag[{idx}]{} +{:#x}", ti.classes.get(ti.inst[idx].0.max(0) as usize).map(|c| format!(" '{c}'")).unwrap_or_default(), e.offset), file_offset: foff, old: hex(&cur), new: hex(&new) })
    }

    /// Emit to a NEW file. Identity layouts use a kernel-side copy (reflink on btrfs/xfs) plus small writes.
    pub fn write_to(&self, out: &Path, hook: &mut Option<Hook>) -> R<WriteStats> {
        use std::io::{Seek, SeekFrom, Write};
        let t0 = Instant::now();
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(out).map_err(|e| io_err("cannot create (must not already exist)", out, e))?;
        let total = self.header.len() as u64 + self.parts.iter().map(|p| p.len()).sum::<u64>();
        let result = (|| -> R<WriteStats> {
            if self.identity_layout() {
                // pre-size + kernel copy of the donor, then overwrite the header and every Owned chunk
                let srcf = donor_file(self.src);
                let mut copied = 0u64;
                if let Some(p) = srcf {
                    let mut sf = std::fs::File::open(&p).map_err(|e| io_err("reopen donor", &p, e))?;
                    copied = std::io::copy(&mut sf, &mut f).map_err(|e| io_err("copy donor to", out, e))?;
                }
                if copied != total {
                    f.set_len(0).ok(); f.seek(SeekFrom::Start(0)).ok();
                    f.write_all(&self.src[..total as usize]).map_err(|e| io_err("write", out, e))?;
                }
                f.seek(SeekFrom::Start(0)).and_then(|_| f.write_all(&self.header)).map_err(|e| io_err("write header", out, e))?;
                let mut pos = HEADER_LEN as u64;
                let mut patched = 0u64;
                for pt in &self.parts { for c in &pt.chunks {
                    if let Data::Owned(v) = &c.data { f.seek(SeekFrom::Start(pos)).and_then(|_| f.write_all(v)).map_err(|e| io_err("write chunk", out, e))?; patched += v.len() as u64; }
                    pos += c.data.len();
                } }
                Ok(WriteStats { bytes: total, mode: "identity-layout copy + patch".into(), patched_bytes: patched + HEADER_LEN as u64, secs: 0.0 })
            } else {
                f.set_len(total).map_err(|e| io_err("pre-size", out, e))?;
                let mut w = std::io::BufWriter::with_capacity(8 << 20, &mut f);
                w.write_all(&self.header).map_err(|e| io_err("write", out, e))?;
                let mut done = self.header.len() as u64;
                for pt in &self.parts { for c in &pt.chunks {
                    match &c.data {
                        Data::Src { off, len } => w.write_all(&self.src[*off as usize..(*off + *len) as usize]),
                        Data::Owned(v) => w.write_all(v),
                    }.map_err(|e| io_err("write", out, e))?;
                    done += c.data.len();
                    if let Some(h) = hook.as_mut() { if !h("write", done, total) { return Err(err("cancelled", "write cancelled by caller", None, None, "partial output is deleted")); } }
                } }
                w.flush().map_err(|e| io_err("flush", out, e))?;
                Ok(WriteStats { bytes: total, mode: "streamed".into(), patched_bytes: total, secs: 0.0 })
            }
        })();
        drop(f);
        match result {
            Ok(mut s) => { s.secs = t0.elapsed().as_secs_f64(); Ok(s) }
            Err(e) => { let _ = std::fs::remove_file(out); Err(e) }
        }
    }
}

// the donor's path, remembered for the kernel copy (set by `open_map`)
thread_local! { static DONOR: std::cell::RefCell<Option<(usize, usize, PathBuf)>> = const { std::cell::RefCell::new(None) }; }
fn donor_file(src: &[u8]) -> Option<PathBuf> {
    DONOR.with(|d| d.borrow().as_ref().and_then(|(p, l, path)| if *p == src.as_ptr() as usize && *l == src.len() { Some(path.clone()) } else { None }))
}

/// Memory-map a map read-only. Remembers the path so identity-layout output can use a kernel copy.
pub fn open_map(path: &Path) -> R<memmap2::Mmap> {
    let f = std::fs::File::open(path).map_err(|e| io_err("open", path, e))?;
    let m = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| io_err("mmap", path, e))?;
    DONOR.with(|d| *d.borrow_mut() = Some((m.as_ptr() as usize, m.len(), path.to_path_buf())));
    Ok(m)
}

// ------------------------------------------------------------------------------------------------
// edits
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TagSel { Index(u32), Name(String), Group(String) }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EditValue { F32(f32), U32(u32), U16(u16), U8(u8), Bytes(Vec<u8>) }
impl EditValue {
    pub fn bytes(&self) -> Vec<u8> {
        match self { EditValue::F32(v) => v.to_le_bytes().to_vec(), EditValue::U32(v) => v.to_le_bytes().to_vec(), EditValue::U16(v) => v.to_le_bytes().to_vec(), EditValue::U8(v) => vec![*v], EditValue::Bytes(b) => b.clone() }
    }
    pub fn parse(ty: &str, s: &str) -> R<EditValue> {
        let bad = |w: &str| err("edit_mismatch", format!("cannot parse '{s}' as {w}"), Some("value"), None, "types: f32 u32 u16 u8 hex (hex = raw bytes like 0a0b)");
        let num = |s: &str| -> Option<u64> { if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16).ok() } else { s.parse().ok() } };
        Ok(match ty {
            "f32" => EditValue::F32(s.parse().map_err(|_| bad("f32"))?),
            "u32" => EditValue::U32(num(s).ok_or_else(|| bad("u32"))? as u32),
            "u16" => EditValue::U16(num(s).ok_or_else(|| bad("u16"))? as u16),
            "u8" => EditValue::U8(num(s).ok_or_else(|| bad("u8"))? as u8),
            "hex" => { if s.len() % 2 != 0 { return Err(bad("hex")); } EditValue::Bytes((0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16)).collect::<Result<_, _>>().map_err(|_| bad("hex"))?) }
            _ => return Err(bad("a known type")),
        })
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TagEdit {
    pub tag: TagSel,
    /// byte offset from the start of the tag's root struct
    pub offset: u32,
    pub expect: EditValue,
    pub new: EditValue,
}
/// top of the tag window (the builder packs tag memory against it) and its bottom
pub const TAG_WINDOW_MAX: u64 = 0x1_D000_0000;
pub const TAG_WINDOW_MIN: u64 = 0x1_5000_0000;
#[derive(Debug, Clone, Serialize)]
pub struct GrowReport { pub delta: u64, pub buffer: usize, pub old_vbase: u64, pub new_vbase: u64, pub old_tag_size: u64, pub new_tag_size: u64 }
#[derive(Debug, Clone, Serialize)]
pub struct PageReplace { pub index: usize, pub old_csize: i32, pub new_csize: i32, pub dsize: i32, pub slot_bytes: u64, pub slot_delta: i64, pub shifted_pages: usize, pub level: u8, pub secs_deflate: f64 }
#[derive(Debug, Clone, Serialize)]
pub struct PagePackReport { pub aliased_pages: usize, pub rows_patched: usize, pub bytes_before: u64, pub bytes_after: u64, pub bytes_saved: u64, pub dropped_bytes: u64 }
#[derive(Debug, Clone, Serialize)]
pub struct ChangedField { pub name: String, pub file_offset: u64, pub old: String, pub new: String }
#[derive(Debug, Clone, Serialize)]
pub struct WriteStats { pub bytes: u64, pub mode: String, pub patched_bytes: u64, pub secs: f64 }

// ------------------------------------------------------------------------------------------------
// output path safety
// ------------------------------------------------------------------------------------------------

/// Output must be a NEW path, not the input, and not inside a game install / stock maps folder / HREK / Steam-managed
/// folder unless `allow_game_dir` is set (a deliberately named flag).
pub fn check_output_path(out: &Path, input: &Path, allow_game_dir: bool) -> R<()> {
    if std::fs::symlink_metadata(out).is_ok() {
        return Err(err("path", format!("output '{}' already exists; refusing to overwrite", out.display()), Some("out"), None, "choose a file name that does not exist yet"));
    }
    let parent = out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let cparent = parent.canonicalize().map_err(|e| err("path", format!("output directory '{}' not usable: {e}", parent.display()), Some("out"), None, "create the directory first"))?;
    let name = out.file_name().ok_or_else(|| err("path", "output has no file name", Some("out"), None, "pass a file path"))?;
    let full = cparent.join(name);
    if let Ok(ci) = input.canonicalize() {
        if ci == full { return Err(err("path", "output is the input file", Some("out"), None, "write to a different, new file")); }
    }
    if !allow_game_dir {
        let s = full.to_string_lossy().to_lowercase().replace('\\', "/");
        let bad = ["/steamapps/", "/xboxgames/", "/windowsapps/", "halo the master chief collection", "/hrek/", "/haloreach/"];
        if let Some(b) = bad.iter().find(|b| s.contains(**b)) {
            return Err(err("path", format!("output '{}' is inside a game install / Steam-managed folder (matched '{}')", full.display(), b.trim_matches('/')), Some("out"), None,
                "write to a scratch folder you own, then copy it into a Workshop-shaped mod folder by hand; pass allow_game_dir (--allow-game-dir) only if you really mean it"));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// verify
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct Check { pub name: String, pub pass: bool, pub detail: String, pub secs: f64 }
#[derive(Debug, Clone, Serialize, Default)]
pub struct PageStats { pub total: usize, pub own: usize, pub empty: usize, pub shared: usize, pub checked: usize, pub inflated_ok: usize, pub crc_ok: usize, pub sha_ok: usize, pub first_ok: usize, pub last_ok: usize, pub bad: Vec<String>, pub compressed_bytes: u64, pub decompressed_bytes: u64 }
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub path: String,
    pub size: u64,
    pub passed: bool,
    pub checks: Vec<Check>,
    pub pages: PageStats,
    pub total_secs: f64,
    pub error: Option<CacheError>,
}
#[derive(Debug, Clone, Default)]
pub struct VerifyOpts { pub max_pages: Option<usize> }

fn chk(v: &mut Vec<Check>, name: &str, t: Instant, pass: bool, detail: String) {
    v.push(Check { name: name.into(), pass, detail, secs: t.elapsed().as_secs_f64() });
}

pub fn verify(d: &[u8], label: &str, opts: &VerifyOpts, mut hook: Option<Hook>) -> VerifyReport {
    let t_all = Instant::now();
    let mut checks = Vec::new();
    let mut pages = PageStats::default();
    let fail = |checks: Vec<Check>, e: CacheError, pages: PageStats| VerifyReport {
        path: label.into(), size: d.len() as u64, passed: false, checks, pages, total_secs: t_all.elapsed().as_secs_f64(), error: Some(e),
    };
    let t = Instant::now();
    let layout = match Layout::parse(d) {
        Ok(l) => { chk(&mut checks, "structure: magic/version/engine/footer, sections tile the file exactly, buffers contiguous", t, true,
            format!("order {:?}, file {} B, tag buffers {:?}", l.order.iter().map(|&i| l.sections[i].name).collect::<Vec<_>>(), l.file_size, l.bufs.iter().map(|b| format!("{:#x}", b.1)).collect::<Vec<_>>())); l }
        Err(e) => { chk(&mut checks, "structure: magic/version/engine/footer, sections tile the file exactly, buffers contiguous", t, false, e.to_string()); return fail(checks, e, pages); }
    };
    let hs = |o| u32at(d, o).unwrap_or(0);
    // file size field
    let t = Instant::now();
    chk(&mut checks, "header[0x08] file size == real size", t, hs(8) as u64 == d.len() as u64, format!("header {} vs actual {}", hs(8), d.len()));
    // tag section bookkeeping
    if layout.sections[2].size > 0 {
        let t = Instant::now();
        let sum: u64 = layout.bufs.iter().map(|b| b.1 as u64).sum();
        let ok = hs(0x14) as u64 == sum && hs(0x14) as u64 == layout.sections[2].size && hs(0x10) == layout.sections[2].bound_off;
        chk(&mut checks, "tag size fields: header[0x14] == sum(6 buffer sizes) == tag section size; header[0x10] == tag bound offset", t, ok,
            format!("0x14={:#x} sum={:#x} section={:#x} 0x10={:#x} bound={:#x}", hs(0x14), sum, layout.sections[2].size, hs(0x10), layout.sections[2].bound_off));
    }
    // tag memory is packed against the top of the window, 64 KB aligned (PROVEN on 56/56 maps, 01 s1.3): the invariant a grown file must keep
    if layout.sections[2].size > 0 {
        let t = Instant::now();
        let (vb, sz) = (layout.vbase, layout.sections[2].size);
        let ok = vb + sz == TAG_WINDOW_MAX && vb >= TAG_WINDOW_MIN && vb % 0x1_0000 == 0;
        chk(&mut checks, "tag window: vbase + tag size == 0x1D0000000 (packed against the top), vbase >= 0x150000000, 64 KB aligned", t, ok,
            format!("vbase {vb:#x} + size {sz:#x} = {:#x}", vb + sz));
    }
    // hashes recomputed from the sections, compared with stored
    let t = Instant::now();
    let h0 = header_hash(&d[..HEADER_LEN]);
    chk(&mut checks, "hash[0] header SHA-1 (zeroed ranges) recomputed == stored @0x370", t, h0[..] == d[0x370..0x384], format!("recomputed {} stored {}", hex(&h0), hex(&d[0x370..0x384])));
    if layout.sections[2].size > 0 && layout.mask == 7 {
        let t = Instant::now();
        let s1: u64 = layout.bufs[..3].iter().map(|b| b.1 as u64).sum();
        let s2: u64 = layout.bufs[3..].iter().map(|b| b.1 as u64).sum();
        let ts = layout.tag_start as usize;
        let (a, b) = rayon::join(|| Sha1::digest(&d[ts..ts + s1 as usize]), || Sha1::digest(&d[ts + s1 as usize..ts + (s1 + s2) as usize]));
        chk(&mut checks, "hash[1] SHA-1(tag buffers 0-2) recomputed == stored @0x384", t, a[..] == d[0x384..0x398], format!("recomputed {} stored {}", hex(&a), hex(&d[0x384..0x398])));
        chk(&mut checks, "hash[2] SHA-1(tag buffers 3-5) recomputed == stored @0x398", t, b[..] == d[0x398..0x3AC], format!("recomputed {} stored {}", hex(&b), hex(&d[0x398..0x3AC])));
    } else {
        let t = Instant::now();
        chk(&mut checks, "content_hash_mask is 1 (resource-only container: header hash only)", t, layout.sections[2].size == 0 && layout.mask == 1 || layout.sections[2].size > 0, format!("mask {}", layout.mask));
    }
    // string index
    if layout.sections[0].size > 0 {
        let t = Instant::now();
        let dbg = &layout.sections[0];
        let h = |p: u32| p.wrapping_add(dbg.sec_off) as usize;
        let (scount, sblob, ssize, sidx) = (hs(0x30) as usize, hs(0x34), hs(0x38) as usize, hs(0x3C));
        let blob = d.get(h(sblob)..h(sblob) + ssize).unwrap_or(&[]);
        let (mut q, mut i, mut ok) = (0usize, 0usize, true);
        while q < blob.len() && ok {
            let stored = d.get(h(sidx) + 4 * i..h(sidx) + 4 * i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
            if i >= scount || stored != Some(q as u32) { ok = false; break; }
            match blob[q..].iter().position(|&b| b == 0) { Some(e) => q += e + 1, None => { ok = false; break; } }
            i += 1;
        }
        chk(&mut checks, "string_id index regenerates from the blob (running NUL offsets)", t, ok && i == scount, format!("{scount} ids, {} blob bytes, walked {i}", ssize));
    }
    // tag instances inside tag memory
    if let Some(ti) = &layout.tags {
        let t = Instant::now();
        let with: Vec<u32> = ti.inst.iter().map(|x| x.2).filter(|&r| r != 0 && r != 0xFFFF_FFFF).collect();
        let inside = with.iter().filter(|&&r| layout.tag_off(r).is_some()).count();
        chk(&mut checks, "every tag instance with data points inside tag memory", t, inside == with.len(), format!("{} classes, {} instances, {} with data, {} inside", ti.classes.len(), ti.inst.len(), with.len(), inside));
    }
    // resource pages
    if layout.sections[1].size > 0 && !layout.pages.is_empty() {
        let t = Instant::now();
        let own: Vec<&Page> = layout.pages.iter().filter(|p| p.own()).collect();
        pages.total = layout.pages.len(); pages.own = own.len();
        pages.empty = layout.pages.iter().filter(|p| p.shared < 0 && !p.own()).count();
        pages.shared = layout.pages.iter().filter(|p| p.shared >= 0).count();
        let sel: Vec<&Page> = match opts.max_pages { Some(n) => own.iter().take(n).copied().collect(), None => own.clone() };
        pages.checked = sel.len();
        let rs = &layout.sections[1];
        // non-overlap + inside section
        let mut iv: Vec<(u64, u64)> = own.iter().map(|p| { let a = layout.res_base.wrapping_add(p.off as u32) as u64; (a, a + p.csize as u64) }).collect();
        iv.sort();
        iv.dedup(); // two rows addressing EXACTLY the same bytes (a de-duplicated page) are allowed; their hashes are still checked per row
        let overlap = iv.windows(2).filter(|w| w[1].0 < w[0].1).count();
        let outside = iv.iter().filter(|(a, b)| *a < rs.start || *b > rs.start + rs.size).count();
        chk(&mut checks, "own resource pages lie inside the resource section and do not overlap", t, overlap == 0 && outside == 0, format!("{} own pages, overlaps {overlap}, outside {outside}", own.len()));
        let t = Instant::now();
        let total = sel.len() as u64;
        let mut done = 0u64;
        let mut cancelled = false;
        // Longest-first scheduling: the biggest page (forge_halo: one 248 MB page) starts at once instead of
        // idling every core behind it; with no progress hook the whole set is ONE parallel pass.
        let mut sel = sel;
        sel.sort_by_key(|p| std::cmp::Reverse(p.dsize));
        let chunk = if hook.is_some() { 64 } else { sel.len().max(1) };
        for batch in sel.chunks(chunk) {
            let res: Vec<(usize, [bool; 5], u64, u64)> = batch.par_iter().map(|p| {
                let a = layout.res_base.wrapping_add(p.off as u32) as usize;
                let raw = &d[a..a + p.csize as usize];
                let mut r = [false; 5];
                let dec = if p.codec == 0 { miniz_oxide::inflate::decompress_to_vec_with_limit(raw, p.dsize.max(0) as usize + 1).ok() } else { None };
                if let Some(x) = dec {
                    if x.len() == p.dsize as usize {
                        r[0] = true;
                        let n = x.len().min(0x400);
                        let row = &d[p.row as usize..p.row as usize + 88];
                        let (crc, sha) = rayon::join(|| !crc32fast::hash(&x), || Sha1::digest(&x));
                        r[1] = crc.to_le_bytes() == row[20..24];
                        r[2] = sha[..] == row[24..44];
                        r[3] = Sha1::digest(&x[..n])[..] == row[44..64];
                        r[4] = Sha1::digest(&x[x.len() - n..])[..] == row[64..84];
                        return (p.index, r, p.csize as u64, x.len() as u64);
                    }
                }
                (p.index, r, p.csize as u64, 0)
            }).collect();
            for (idx, r, cs, ds) in res {
                pages.compressed_bytes += cs; pages.decompressed_bytes += ds;
                pages.inflated_ok += r[0] as usize; pages.crc_ok += r[1] as usize; pages.sha_ok += r[2] as usize; pages.first_ok += r[3] as usize; pages.last_ok += r[4] as usize;
                if !r.iter().all(|&x| x) && pages.bad.len() < 8 {
                    let which: Vec<&str> = ["inflate/size", "crc", "sha1", "first-1k sha1", "last-1k sha1"].iter().zip(r.iter()).filter(|(_, ok)| !**ok).map(|(n, _)| *n).collect();
                    pages.bad.push(format!("page {idx}: {}", which.join(", ")));
                }
            }
            done += batch.len() as u64;
            if let Some(h) = hook.as_mut() { if !h("pages", done, total) { cancelled = true; break; } }
        }
        let all = pages.inflated_ok == pages.checked && pages.crc_ok == pages.checked && pages.sha_ok == pages.checked && pages.first_ok == pages.checked && pages.last_ok == pages.checked;
        let detail = format!("{}/{} pages inflate to declared size; crc {} sha1 {} first-1k {} last-1k {}; {} B -> {} B{}{}",
            pages.inflated_ok, pages.checked, pages.crc_ok, pages.sha_ok, pages.first_ok, pages.last_ok, pages.compressed_bytes, pages.decompressed_bytes,
            if opts.max_pages.is_some() { " (SAMPLED: first N own pages only)" } else { "" },
            if pages.bad.is_empty() { String::new() } else { format!("; first failures: {}", pages.bad.join(" | ")) });
        chk(&mut checks, "resource pages: raw-deflate inflates to dsize; ~crc32, SHA-1(all), SHA-1(first 1k), SHA-1(last 1k) match the page row", t, all && !cancelled, if cancelled { format!("CANCELLED; {detail}") } else { detail });
    }
    // segments (default locations) must address inside their pages: guards every page replace that changes a decompressed size
    if !layout.pages.is_empty() {
        let t = Instant::now();
        match layout.segment_rows(d) {
            Ok(rows) if !rows.is_empty() => {
                let np = layout.pages.len() as i32;
                let bad = rows.iter().filter(|(pp, sp, po, so)| {
                    let ok = |pg: i16, off: i32| pg < 0 || (pg as i32) < np && off >= 0 && off <= layout.pages[pg as usize].dsize;
                    !(ok(*pp, *po) && ok(*sp, *so))
                }).count();
                chk(&mut checks, "segments (default locations): page indices valid and offsets <= the page's decompressed size", t, bad == 0, format!("{} segments, {} out of range", rows.len(), bad));
            }
            Ok(_) => {}
            Err(e) => chk(&mut checks, "segments (default locations): page indices valid and offsets <= the page's decompressed size", t, false, e.to_string()),
        }
    }
    // the assembler regenerates the whole header from the parts (sizes, offsets, buffer table, file size, 3 hashes)
    let t = Instant::now();
    match Assembly::from_layout(d, layout.clone()) {
        Ok(mut asm) => match asm.finalize(SignatureMode::Keep, true) {
            Ok(()) => {
                let diffs: Vec<String> = (0..HEADER_LEN / 4).filter(|i| asm.header[4 * i..4 * i + 4] != d[4 * i..4 * i + 4]).take(6).map(|i| format!("{:#x}", 4 * i)).collect();
                chk(&mut checks, "assembler regenerates the donor header byte-for-byte from the parts (all derived fields + 3 SHA-1s)", t, diffs.is_empty(), if diffs.is_empty() { "identical".into() } else { format!("differs at dwords {}", diffs.join(", ")) });
                let t = Instant::now();
                chk(&mut checks, "assembler parts tile the file (sum of chunks + header == file size)", t, asm.parts.iter().map(|p| p.len()).sum::<u64>() + HEADER_LEN as u64 == d.len() as u64, format!("{} parts, {} chunks", asm.parts.len(), asm.parts.iter().map(|p| p.chunks.len()).sum::<usize>()));
            }
            Err(e) => chk(&mut checks, "assembler regenerates the donor header", t, false, e.to_string()),
        },
        Err(e) => chk(&mut checks, "assembler regenerates the donor header", t, false, e.to_string()),
    }
    let passed = checks.iter().all(|c| c.pass);
    VerifyReport { path: label.into(), size: d.len() as u64, passed, checks, pages, total_secs: t_all.elapsed().as_secs_f64(), error: None }
}

// ------------------------------------------------------------------------------------------------
// rewrite / patch
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RewriteOpts {
    pub edits: Vec<TagEdit>,
    pub signature: Option<SignatureMode>,
    pub allow_game_dir: bool,
    /// re-open the output and run the full verifier on it
    pub verify_output: bool,
    pub max_pages_output_verify: Option<usize>,
    /// grow the tag section at the low end by this many bytes (0 = no growth; multiple of 64 KB)
    pub grow: u64,
}
impl Default for RewriteOpts {
    fn default() -> Self { RewriteOpts { edits: vec![], signature: None, allow_game_dir: false, verify_output: true, max_pages_output_verify: None, grow: 0 } }
}
#[derive(Debug, Clone, Serialize)]
pub struct RewriteReport {
    pub input: String,
    pub output: String,
    pub bytes: u64,
    pub identical_to_input: bool,
    pub signature_mode: SignatureMode,
    pub changed_fields: Vec<ChangedField>,
    pub grown: Option<GrowReport>,
    pub changed_header_dwords: Vec<String>,
    pub write: WriteStats,
    pub output_verify: Option<VerifyReport>,
    pub stages: Vec<(String, f64)>,
    pub warnings: Vec<String>,
}

pub fn rewrite(input: &Path, out: &Path, opts: &RewriteOpts, mut hook: Option<Hook>) -> R<RewriteReport> {
    check_output_path(out, input, opts.allow_game_dir)?;
    let mut stages = Vec::new();
    let t = Instant::now();
    let map = open_map(input)?;
    let d: &[u8] = &map;
    let layout = Layout::parse(d)?;
    stages.push(("open+parse".to_string(), t.elapsed().as_secs_f64()));
    let t = Instant::now();
    let mut asm = Assembly::from_layout(d, layout)?;
    let mut changed = Vec::new();
    for e in &opts.edits { changed.push(asm.apply_edit(e)?); }
    let grown = if opts.grow > 0 { Some(asm.grow_tag_section(opts.grow)?) } else { None };
    let sig = opts.signature.unwrap_or(if opts.edits.is_empty() && opts.grow == 0 { SignatureMode::Keep } else { SignatureMode::ZeroWorkshop });
    asm.finalize(sig, true)?;
    stages.push(("edit+finalize (3 SHA-1)".to_string(), t.elapsed().as_secs_f64()));
    let mut warnings = Vec::new();
    if (!opts.edits.is_empty() || opts.grow > 0) && sig == SignatureMode::Keep { warnings.push("tag bytes changed but the donor RSA signature was kept: it is now stale (valid only through the host override)".into()); }
    let t = Instant::now();
    let ws = asm.write_to(out, &mut hook)?;
    stages.push(("write".to_string(), t.elapsed().as_secs_f64()));
    let t = Instant::now();
    let (identical, hdiff) = {
        let o = open_map(out)?;
        let identical = o.len() == d.len() && o[..] == d[..];
        let hd: Vec<String> = (0..HEADER_LEN / 4).filter(|i| o[4 * i..4 * i + 4] != d[4 * i..4 * i + 4]).map(|i| format!("{:#x}", 4 * i)).collect();
        (identical, hd)
    };
    stages.push(("compare to input".to_string(), t.elapsed().as_secs_f64()));
    let mut ov = None;
    if opts.verify_output {
        let t = Instant::now();
        let o = open_map(out)?;
        ov = Some(verify(&o, &out.display().to_string(), &VerifyOpts { max_pages: opts.max_pages_output_verify }, None));
        stages.push(("verify output".to_string(), t.elapsed().as_secs_f64()));
    }
    Ok(RewriteReport { input: input.display().to_string(), output: out.display().to_string(), bytes: ws.bytes, identical_to_input: identical, signature_mode: sig, changed_fields: changed, grown, changed_header_dwords: hdiff, write: ws, output_verify: ov, stages, warnings })
}

/// Read bytes at a tag offset, for choosing the expected-old value of an edit.
pub fn peek(input: &Path, tag: &TagSel, offset: u32, len: u32) -> R<String> {
    let map = open_map(input)?;
    let d: &[u8] = &map;
    let asm = Assembly::from_layout(d, Layout::parse(d)?)?;
    // reuse the edit resolver with a self-edit that cannot fail the old-value check: read first via a dummy
    let probe = TagEdit { tag: tag.clone(), offset, expect: EditValue::Bytes(vec![0; len as usize]), new: EditValue::Bytes(vec![0; len as usize]) };
    let mut a2 = Assembly { src: d, layout: asm.layout.clone(), header: asm.header.clone(), parts: asm.parts.clone() };
    match a2.apply_edit(&probe) {
        Ok(_) => Ok(hex(&vec![0; len as usize])),
        Err(e) if e.kind == "edit_mismatch" && e.what.starts_with("old-value check failed: file has ") => {
            Ok(e.what["old-value check failed: file has ".len()..].split(' ').next().unwrap_or("").to_string())
        }
        Err(e) => Err(e),
    }
}

// ------------------------------------------------------------------------------------------------
// deflate level measurement (item: pick a default for pages that ARE recompressed)
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct LevelRow { pub level: u8, pub bytes: u64, pub ratio_vs_stock: f64, pub secs: f64, pub round_trips: bool }
#[derive(Debug, Clone, Serialize)]
pub struct DeflateBench { pub page: usize, pub decompressed: u64, pub stock_compressed: u64, pub rows: Vec<LevelRow> }

pub fn deflate_bench(d: &[u8], page: usize, levels: &[u8]) -> R<DeflateBench> {
    let l = Layout::parse(d)?;
    let p = l.pages.get(page).filter(|p| p.own()).ok_or_else(|| err("tag_select", format!("page {page} is not an own page of this map"), Some("page"), None, "pick an index of an own page (see `cache verify`)"))?;
    let a = l.res_base.wrapping_add(p.off as u32) as usize;
    let raw = &d[a..a + p.csize as usize];
    let dec = miniz_oxide::inflate::decompress_to_vec_with_limit(raw, p.dsize as usize + 1).map_err(|e| err("layout", format!("page {page} does not inflate: {e:?}"), Some("page"), Some(a as u64), "page damaged"))?;
    let mut rows = Vec::new();
    for &lv in levels {
        let t = Instant::now();
        let c = miniz_oxide::deflate::compress_to_vec(&dec, lv);
        let secs = t.elapsed().as_secs_f64();
        let back = miniz_oxide::inflate::decompress_to_vec_with_limit(&c, dec.len() + 1).map(|x| x == dec).unwrap_or(false);
        rows.push(LevelRow { level: lv, bytes: c.len() as u64, ratio_vs_stock: c.len() as f64 / raw.len() as f64, secs, round_trips: back });
    }
    Ok(DeflateBench { page, decompressed: dec.len() as u64, stock_compressed: raw.len() as u64, rows })
}

// ------------------------------------------------------------------------------------------------
// CLI renderer (the only place that prints)
// ------------------------------------------------------------------------------------------------

pub const USAGE: &str = "\
hms-app --cache verify <map> [--json] [--pages N]
hms-app --cache rewrite <in.map> <out.map> [--json] [--no-verify] [--keep-signature] [--allow-game-dir] [--grow <bytes>]
          [--patch <tag> <offset> <type> <expected-old> <new>]...
          --grow = enlarge the tag section at its low end (multiple of 64 KB, e.g. 0x100000); the tag base moves down by the same amount
          <tag> = #<index> | group=<4cc> | name=<tag name>   <type> = f32 u32 u16 u8 hex   <offset> = from the tag's root struct
hms-app --cache peek <map> <tag> <offset> <len>        print the current bytes (hex) to use as <expected-old>
hms-app --cache deflate-bench <map> [--page N] [--levels 1,4,6,9]";

fn parse_sel(s: &str) -> R<TagSel> {
    if let Some(i) = s.strip_prefix('#') { return i.parse().map(TagSel::Index).map_err(|_| err("tag_select", format!("bad tag index '{s}'"), Some("tag"), None, "use #123")); }
    if let Some(g) = s.strip_prefix("group=") { return Ok(TagSel::Group(g.into())); }
    if let Some(n) = s.strip_prefix("name=") { return Ok(TagSel::Name(n.into())); }
    Err(err("tag_select", format!("cannot parse tag selector '{s}'"), Some("tag"), None, "use #<index>, group=<4cc> or name=<tag name>"))
}
fn parse_off(s: &str) -> R<u32> {
    (if let Some(h) = s.strip_prefix("0x") { u32::from_str_radix(h, 16).ok() } else { s.parse().ok() }).ok_or_else(|| err("edit_mismatch", format!("bad offset '{s}'"), Some("offset"), None, "decimal or 0x hex"))
}

fn render_verify(r: &VerifyReport) {
    println!("{}  ({} B)", r.path, r.size);
    for c in &r.checks { println!("  {}  {:<110} {:>7.3}s\n        {}", if c.pass { "PASS" } else { "FAIL" }, c.name, c.secs, c.detail); }
    if let Some(e) = &r.error { println!("  ERROR {e}"); }
    println!("  => {}  in {:.3}s", if r.passed { "ALL PASS" } else { "FAILED" }, r.total_secs);
}

/// `args` are the words after `--cache`. Returns the process exit code.
pub fn cli(args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    let flag_val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let emit_err = |e: &CacheError| -> i32 {
        if json { println!("{}", serde_json::json!({ "error": e })); } else { eprintln!("error: {e}"); }
        2
    };
    let verb = args.first().map(|s| s.as_str()).unwrap_or("");
    match verb {
        "verify" => {
            let Some(path) = args.get(1).filter(|a| !a.starts_with("--")) else { eprintln!("{USAGE}"); return 2 };
            let max_pages = flag_val("--pages").and_then(|v| v.parse().ok());
            let m = match open_map(Path::new(path)) { Ok(m) => m, Err(e) => return emit_err(&e) };
            let r = verify(&m, path, &VerifyOpts { max_pages }, None);
            if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else { render_verify(&r); }
            if r.passed { 0 } else { 1 }
        }
        "rewrite" => {
            let words: Vec<&String> = { // positional words minus --patch groups
                let mut out = Vec::new(); let mut i = 1;
                while i < args.len() { if args[i] == "--patch" { i += 6; } else if args[i] == "--pages" || args[i] == "--grow" { i += 2 } else if args[i].starts_with("--") { i += 1 } else { out.push(&args[i]); i += 1 } }
                out
            };
            if words.len() < 2 { eprintln!("{USAGE}"); return 2; }
            let mut o = RewriteOpts::default();
            o.verify_output = !args.iter().any(|a| a == "--no-verify");
            o.allow_game_dir = args.iter().any(|a| a == "--allow-game-dir");
            if args.iter().any(|a| a == "--keep-signature") { o.signature = Some(SignatureMode::Keep); }
            if let Some(g) = args.iter().position(|a| a == "--grow").and_then(|i| args.get(i + 1)) {
                match parse_off(g) { Ok(v) => o.grow = v as u64, Err(e) => return emit_err(&e) }
            }
            let mut i = 0;
            while i < args.len() {
                if args[i] == "--patch" {
                    if i + 5 >= args.len() { eprintln!("--patch needs <tag> <offset> <type> <expected-old> <new>"); return 2; }
                    let e = (|| -> R<TagEdit> { Ok(TagEdit { tag: parse_sel(&args[i + 1])?, offset: parse_off(&args[i + 2])?, expect: EditValue::parse(&args[i + 3], &args[i + 4])?, new: EditValue::parse(&args[i + 3], &args[i + 5])? }) })();
                    match e { Ok(e) => o.edits.push(e), Err(e) => return emit_err(&e) }
                    i += 6;
                } else { i += 1; }
            }
            let mut last = Instant::now();
            let mut cb = |stage: &str, done: u64, total: u64| { if !json && last.elapsed().as_secs_f32() > 2.0 { eprintln!("  .. {stage} {done}/{total}"); last = Instant::now(); } true };
            match rewrite(Path::new(words[0]), Path::new(words[1]), &o, Some(&mut cb)) {
                Ok(r) => {
                    if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else {
                        println!("{} -> {}  {} B  ({})", r.input, r.output, r.bytes, r.write.mode);
                        println!("  byte-identical to input: {}", r.identical_to_input);
                        for c in &r.changed_fields { println!("  edit {} @{:#x}: {} -> {}", c.name, c.file_offset, c.old, c.new); }
                        println!("  header dwords that differ from input: {}", if r.changed_header_dwords.is_empty() { "none".into() } else { r.changed_header_dwords.join(" ") });
                        for w in &r.warnings { println!("  WARNING {w}"); }
                        for (n, s) in &r.stages { println!("  stage {:<28} {:>8.3}s", n, s); }
                        if let Some(v) = &r.output_verify { render_verify(v); }
                    }
                    if r.output_verify.as_ref().map_or(true, |v| v.passed) { 0 } else { 1 }
                }
                Err(e) => emit_err(&e),
            }
        }
        "peek" => {
            if args.len() < 5 { eprintln!("{USAGE}"); return 2; }
            let r = (|| -> R<String> { peek(Path::new(&args[1]), &parse_sel(&args[2])?, parse_off(&args[3])?, parse_off(&args[4])?) })();
            match r { Ok(h) => { if json { println!("{}", serde_json::json!({ "hex": h })); } else { println!("{h}"); } 0 } Err(e) => emit_err(&e) }
        }
        "deflate-bench" => {
            let Some(path) = args.get(1) else { eprintln!("{USAGE}"); return 2 };
            let m = match open_map(Path::new(path)) { Ok(m) => m, Err(e) => return emit_err(&e) };
            let page = flag_val("--page").and_then(|v| v.parse().ok()).unwrap_or_else(|| Layout::parse(&m).ok().and_then(|l| l.pages.iter().filter(|p| p.own()).max_by_key(|p| p.dsize).map(|p| p.index)).unwrap_or(0));
            let levels: Vec<u8> = flag_val("--levels").map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![1, 4, 6, 9]);
            match deflate_bench(&m, page, &levels) {
                Ok(b) => { if json { println!("{}", serde_json::to_string_pretty(&b).unwrap()); } else {
                    println!("page {}: {} B decompressed, stock compressed {} B", b.page, b.decompressed, b.stock_compressed);
                    for r in &b.rows { println!("  level {:>2}: {:>12} B  {:.4}x stock  {:>7.3}s  round-trip {}", r.level, r.bytes, r.ratio_vs_stock, r.secs, r.round_trips); } }
                  0 }
                Err(e) => emit_err(&e),
            }
        }
        _ => { eprintln!("{USAGE}"); 2 }
    }
}

// ------------------------------------------------------------------------------------------------
// tests. Map-backed tests are #[ignore]d (they read real maps); run them ONE MODULE PER PROCESS:
//   cargo test --profile quick -p hms-app cachewrite -- --ignored --test-threads=1
// ------------------------------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    fn maps_dir() -> PathBuf {
        for d in ["/mnt/990pro/SteamLibrary/steamapps/common/Halo The Master Chief Collection/haloreach/maps",
                  "/mnt/win/Program Files (x86)/Steam/steamapps/common/Halo The Master Chief Collection/haloreach/maps"] {
            if Path::new(d).is_dir() { return d.into(); }
        }
        panic!("no Reach maps folder found: these gates need real stock maps (a skipped gate is a vacuous gate)");
    }
    fn scratch(name: &str) -> PathBuf {
        let d = PathBuf::from(std::env::var("HOME").unwrap()).join("cache-m1-out");
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        let _ = std::fs::remove_file(&p);
        p
    }
    fn failed(r: &VerifyReport) -> Vec<String> { r.checks.iter().filter(|c| !c.pass).map(|c| c.name.split(':').next().unwrap().split(' ').take(2).collect::<Vec<_>>().join(" ")).collect() }
    fn red(r: &VerifyReport, needle: &str) -> bool { r.checks.iter().any(|c| !c.pass && c.name.contains(needle)) }
    fn green(r: &VerifyReport, needle: &str) -> bool { r.checks.iter().any(|c| c.pass && c.name.contains(needle)) }

    #[test]
    #[ignore]
    fn saboteurs_turn_the_verifier_red() {
        let m = maps_dir().join("m70_a.map"); // 37 MB level: small enough to copy per saboteur
        let orig = std::fs::read(&m).unwrap();
        let base = verify(&orig, "orig", &VerifyOpts::default(), None);
        assert!(base.passed, "positive control must be green: {:?}", failed(&base));
        let layout = Layout::parse(&orig).unwrap();
        let page = layout.pages.iter().find(|p| p.own()).expect("own page");

        // 1. file-size field
        let mut d = orig.clone(); put32(&mut d, 8, u32at(&orig, 8).unwrap() + 0x1000);
        let r = verify(&d, "s1", &VerifyOpts::default(), None);
        assert!(red(&r, "file size") && !r.passed, "size saboteur");
        assert!(green(&r, "hash[1]") && green(&r, "resource pages"), "size saboteur must be specific");
        // 2. a tag buffer size
        let mut d = orig.clone(); let o = 0x308 + 0x10 * 3; put32(&mut d, o, u32at(&orig, o as u64).unwrap() + 0x10);
        let r = verify(&d, "s2", &VerifyOpts::default(), None);
        assert!(!r.passed && red(&r, "structure"), "buffer size saboteur: {:?}", failed(&r));
        // 3. one page hash (row byte inside tag memory) : page check red, and (because the row lives in tag memory) exactly the tag hash covering it
        let mut d = orig.clone(); d[page.row as usize + 30] ^= 1;
        let r = verify(&d, "s3", &VerifyOpts::default(), None);
        assert!(red(&r, "resource pages") && r.pages.sha_ok == r.pages.checked - 1, "page hash saboteur: {:?}", failed(&r));
        assert!(green(&r, "hash[0]") && green(&r, "file size"), "page-hash saboteur must not touch the header checks");
        // 4. one stored SHA-1 byte per hash
        for (off, name, other) in [(0x370usize, "hash[0]", "hash[1]"), (0x384, "hash[1]", "hash[2]"), (0x398, "hash[2]", "hash[1]")] {
            let mut d = orig.clone(); d[off] ^= 0x40;
            let r = verify(&d, "s4", &VerifyOpts::default(), None);
            assert!(red(&r, name) && green(&r, other) && !r.passed, "stored {name} saboteur");
        }
        // 5. a tag byte flipped in the scenario (hash must catch it; pages unaffected)
        let scnr = { let ti = layout.tags.as_ref().unwrap(); let i = ti.inst.iter().position(|(g, _, _)| *g >= 0 && ti.classes[*g as usize] == "scnr").unwrap(); layout.tag_off(ti.inst[i].2).unwrap() };
        let mut d = orig.clone(); d[scnr as usize + 0x38] ^= 1;
        let r = verify(&d, "s5", &VerifyOpts::default(), None);
        assert!(!r.passed && (red(&r, "hash[1]") || red(&r, "hash[2]")) && green(&r, "resource pages"), "tag byte saboteur: {:?}", failed(&r));
        // 6. a byte inside a compressed page
        let mut d = orig.clone(); let a = layout.res_base.wrapping_add(page.off as u32) as usize; d[a + page.csize as usize / 2] ^= 0xFF;
        let r = verify(&d, "s6", &VerifyOpts::default(), None);
        assert!(red(&r, "resource pages") && r.pages.bad.len() >= 1, "page data saboteur");
        // 7. truncated file
        let r = verify(&orig[..orig.len() - 0x1000], "s7", &VerifyOpts::default(), None);
        assert!(!r.passed && red(&r, "structure"), "truncation saboteur");
        // 8. a derived header field the assembler regenerates (section_offsets[tag])
        let mut d = orig.clone(); let o = 0x4CC + 8; put32(&mut d, o, u32at(&orig, o as u64).unwrap() ^ 0x1000);
        let r = verify(&d, "s8", &VerifyOpts::default(), None);
        assert!(!r.passed && red(&r, "structure"), "section offset saboteur");
    }

    #[test]
    #[ignore]
    fn identity_rewrite_is_byte_identical_and_edit_refreshes_exactly_the_right_hashes() {
        let m = maps_dir().join("m70_a.map");
        let out = scratch("t_identity.map");
        let r = rewrite(&m, &out, &RewriteOpts::default(), None).unwrap();
        assert!(r.identical_to_input && r.changed_header_dwords.is_empty() && r.output_verify.as_ref().unwrap().passed);
        // same-size edit of the scenario float: old value is mandatory and checked
        let old = peek(&m, &TagSel::Group("scnr".into()), 0x38, 4).unwrap();
        let oldv = EditValue::Bytes((0..4).map(|i| u8::from_str_radix(&old[2 * i..2 * i + 2], 16).unwrap()).collect());
        let bad = TagEdit { tag: TagSel::Group("scnr".into()), offset: 0x38, expect: EditValue::F32(1.5), new: EditValue::F32(2.0) };
        let out2 = scratch("t_bad.map");
        let e = rewrite(&m, &out2, &RewriteOpts { edits: vec![bad], ..Default::default() }, None).unwrap_err();
        assert_eq!(e.kind, "edit_mismatch"); assert!(!out2.exists(), "failed edit must leave no file");
        let out3 = scratch("t_edit.map");
        let ed = TagEdit { tag: TagSel::Group("scnr".into()), offset: 0x38, expect: oldv, new: EditValue::F32(12345.0) };
        let r = rewrite(&m, &out3, &RewriteOpts { edits: vec![ed], ..Default::default() }, None).unwrap();
        assert!(!r.identical_to_input && r.output_verify.as_ref().unwrap().passed, "patched output must pass the full verifier");
        let a = std::fs::read(&m).unwrap(); let b = std::fs::read(&out3).unwrap();
        let diff: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
        assert!(diff.iter().all(|&i| i < HEADER_LEN || i >= r.changed_fields[0].file_offset as usize && i < r.changed_fields[0].file_offset as usize + 4), "only header + the 4 edited bytes differ");
        // header diffs: hash[0] (key id zeroed), one of the tag hashes, signature zeroing; never sizes/offsets
        for i in &diff { if *i < HEADER_LEN { assert!((0x370..0x4CC).contains(i), "unexpected header byte {i:#x} changed"); } }
        let l = Layout::parse(&a).unwrap();
        let buf = l.buffer_of(r.changed_fields[0].file_offset).unwrap();
        let (h1_changed, h2_changed) = (diff.iter().any(|&i| (0x384..0x398).contains(&i)), diff.iter().any(|&i| (0x398..0x3AC).contains(&i)));
        assert_eq!((h1_changed, h2_changed), (buf < 3, buf >= 3), "exactly the tag hash covering buffer {buf} changed");
        // path safety
        let e = rewrite(&m, &out3, &RewriteOpts::default(), None).unwrap_err(); assert_eq!(e.kind, "path");
        let e = rewrite(&m, &m, &RewriteOpts::default(), None).unwrap_err(); assert_eq!(e.kind, "path");
        let e = rewrite(&m, &maps_dir().join("zz_new.map"), &RewriteOpts::default(), None).unwrap_err(); assert_eq!(e.kind, "path");
        assert!(!maps_dir().join("zz_new.map").exists());
    }

    #[test]
    #[ignore]
    fn corpus_stock_maps_roundtrip_and_pass() {
        // the pristine Feb 2024 install copy (the current install also holds owner-modified files, which MUST go red)
        let dir = PathBuf::from("/mnt/990pro/SteamLibrary/steamapps/common/MCC Old Versions/Halo The Master Chief Collection - Feb 2024/haloreach/maps");
        assert!(dir.is_dir(), "pristine stock maps folder missing");
        let modified = maps_dir().join("forge_halo1.map"); // stock forge_halo with the tag section grown and hashes NOT refreshed (01 section 7.3)
        if modified.is_file() {
            let m = open_map(&modified).unwrap();
            let r = verify(&m, "forge_halo1", &VerifyOpts::default(), None);
            assert!(!r.passed && red(&r, "hash[1]") && green(&r, "resource pages"), "a hand-edited map with stale hashes must be red: {:?}", failed(&r));
        }
        let mut n = (0, 0, 0);
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "map")).collect();
        names.sort();
        for p in names {
            let m = open_map(&p).unwrap();
            if Layout::parse(&m).is_err() { println!("SKIP (not a verifiable Reach cache) {}", p.display()); continue; }
            n.0 += 1;
            let r = verify(&m, &p.display().to_string(), &VerifyOpts::default(), None);
            if r.passed { n.1 += 1 } else { println!("FAIL {} {:?}", p.display(), failed(&r)); }
            let mut asm = Assembly::from_layout(&m, Layout::parse(&m).unwrap()).unwrap();
            asm.finalize(SignatureMode::Keep, true).unwrap();
            if asm.header[..] == m[..HEADER_LEN] && asm.identity_layout() { n.2 += 1 }
        }
        println!("corpus: {} parsed, {} verifier-pass, {} regenerated-header+identity", n.0, n.1, n.2);
        assert!(n.0 >= 40 && n.0 == n.1 && n.0 == n.2);
    }

    #[test]
    fn part_overwrite_splits_chunks_and_reads_back_through_edits() {
        let src: Vec<u8> = (0..64u8).collect();
        let mut p = Part { section: 2, buf: Some(0), chunks: vec![Chunk { label: "a".into(), data: Data::Src { off: 0, len: 64 } }] };
        p.overwrite(10, &[0xAA, 0xBB, 0xCC], "e");
        p.overwrite(11, &[0x11], "e2"); // overlaps an Owned chunk
        assert_eq!(p.len(), 64);
        assert_eq!(p.read(&src, 8, 8).unwrap(), vec![8, 9, 0xAA, 0x11, 0xCC, 13, 14, 15]);
        assert!(p.read(&src, 60, 8).is_none(), "read past the part must fail, not wrap");
    }

    #[test]
    fn edit_values_parse_with_structured_errors() {
        assert_eq!(EditValue::parse("f32", "1.5").unwrap().bytes(), 1.5f32.to_le_bytes());
        assert_eq!(EditValue::parse("hex", "0a0B").unwrap().bytes(), vec![10, 11]);
        let e = EditValue::parse("u32", "nope").unwrap_err();
        assert_eq!((e.kind, e.field.as_deref()), ("edit_mismatch", Some("value")));
        assert!(!e.hint.is_empty());
    }

    #[test]
    fn output_path_rules() {
        let tmp = std::env::temp_dir();
        let input = tmp.join("cachewrite_rules_in.map");
        let _ = std::fs::write(&input, b"x");
        assert_eq!(check_output_path(&input, &input, false).unwrap_err().kind, "path"); // exists + is input
        assert_eq!(check_output_path(Path::new("/no/such/dir/x.map"), &input, false).unwrap_err().kind, "path");
        let g = Path::new("/home/sopitive/.steam/steamapps/common/Halo The Master Chief Collection/haloreach/maps/new.map");
        let e = check_output_path(g, &input, false);
        assert!(e.is_err(), "game-install paths are refused");
        let _ = std::fs::remove_file(&input);
    }

    /// #grow gate: low-end growth keeps every existing tag at its absolute address, re-derives the header, passes the full
    /// verifier; and wrong-vbase variants turn the verifier red.
    #[test]
    #[ignore]
    fn grow_tag_section_keeps_addresses_passes_verify_and_saboteurs_bite() {
        let m = maps_dir().join("m70_a.map");
        let orig = std::fs::read(&m).unwrap();
        let lo = Layout::parse(&orig).unwrap();
        for (name, delta) in [("t_grow64k.map", 0x1_0000u64), ("t_grow1m.map", 0x10_0000)] {
            let out = scratch(name);
            let r = rewrite(&m, &out, &RewriteOpts { grow: delta, ..Default::default() }, None).unwrap();
            assert!(r.output_verify.as_ref().unwrap().passed, "grown file must pass the full verifier: {:?}", failed(r.output_verify.as_ref().unwrap()));
            let g = r.grown.as_ref().unwrap();
            assert_eq!((g.old_vbase - g.new_vbase, g.new_tag_size - g.old_tag_size), (delta, delta));
            let d = std::fs::read(&out).unwrap();
            let ln = Layout::parse(&d).unwrap();
            assert_eq!(ln.vbase + ln.sections[2].size, TAG_WINDOW_MAX);
            assert_eq!(d.len() as u64, orig.len() as u64 + delta);
            // every old tag buffer byte sits at the SAME ABSOLUTE ADDRESS as before; the new space is all zero
            let (to, tn) = (lo.tag_start as usize, ln.tag_start as usize);
            let old_tags = &orig[to..to + lo.sections[2].size as usize];
            let new_tags = &d[tn..tn + ln.sections[2].size as usize];
            assert!(new_tags[..delta as usize].iter().all(|&b| b == 0), "new space must be zero");
            assert_eq!(&new_tags[delta as usize..], old_tags, "old tag memory must be byte-identical, shifted by delta in the file");
            let ti = lo.tags.as_ref().unwrap();
            for (i, x) in ti.inst.iter().enumerate().filter(|(_, x)| x.2 != 0 && x.2 != 0xFFFF_FFFF).take(2000) {
                assert_eq!(lo.tag_off(x.2).map(|o| o - lo.tag_start + lo.vbase), ln.tag_off(x.2).map(|o| o - ln.tag_start + ln.vbase), "tag {i} moved");
            }
            // sections before the tag section and the language pack are untouched
            assert_eq!(&orig[HEADER_LEN..lo.tag_start as usize], &d[HEADER_LEN..ln.tag_start as usize]);
            let (lp_o, lp_n) = (lo.sections[3].start as usize, ln.sections[3].start as usize);
            assert_eq!(&orig[lp_o..lp_o + lo.sections[3].size as usize], &d[lp_n..lp_n + ln.sections[3].size as usize]);
        }
        let e = rewrite(&m, &scratch("t_grow_bad.map"), &RewriteOpts { grow: 0x1234, ..Default::default() }, None).unwrap_err();
        assert_eq!(e.kind, "grow"); 

        // saboteurs on a correctly grown file (positive control green above)
        let good = std::fs::read(PathBuf::from(std::env::var("HOME").unwrap()).join("cache-m1-out/t_grow64k.map")).unwrap();
        assert!(verify(&good, "g", &VerifyOpts { max_pages: Some(4) }, None).passed);
        // (a) header vbase only moved: 0x2E0 != buffer 0 base
        let mut d = good.clone(); let v = u64at(&d, 0x2E0).unwrap(); put64(&mut d, 0x2E0, v - 0x1_0000);
        let r = verify(&d, "a", &VerifyOpts { max_pages: Some(4) }, None);
        assert!(!r.passed && red(&r, "structure"), "vbase-only saboteur: {:?}", failed(&r));
        // (b) vbase AND every buffer base shifted together, sizes unchanged: self-consistent buffers, but no longer packed to the top
        let mut d = good.clone(); put64(&mut d, 0x2E0, v - 0x1_0000);
        for i in 0..6 { let o = 0x300 + 0x10 * i; let b = u64at(&d, o as u64).unwrap(); if b != 0 { put64(&mut d, o, b - 0x1_0000); } }
        let r = verify(&d, "b", &VerifyOpts { max_pages: Some(4) }, None);
        // the absolute tag-index pointers no longer resolve, so the structure check goes red first; the window check is the
        // second line of defence and is exercised green on every good file (below)
        assert!(red(&r, "structure") && !r.passed, "all-bases-shifted saboteur: {:?}", failed(&r));
        let g = verify(&good, "g", &VerifyOpts { max_pages: Some(4) }, None);
        assert!(green(&g, "tag window"), "the window check must run and pass on a correctly grown file");
        // (c) growth recorded in the header but the zero bytes not inserted (sizes disagree with the file)
        let mut d = good.clone(); let s14 = u32at(&d, 0x14).unwrap(); put32(&mut d, 0x14, s14 + 0x1_0000);
        let r = verify(&d, "c", &VerifyOpts { max_pages: Some(4) }, None);
        assert!(!r.passed && red(&r, "tag size fields"), "0x14 saboteur: {:?}", failed(&r));
    }

    /// #geom-pack  replace_page: shrink keeps the slot, growth shifts every later page, every derived field verifies, saboteurs bite
    #[test]
    #[ignore]
    fn replace_page_grows_and_shrinks_slots_and_the_verifier_catches_each_derived_field() {
        let m = maps_dir().join("m70_a.map");
        let orig = std::fs::read(&m).unwrap();
        let layout = Layout::parse(&orig).unwrap();
        let own: Vec<&Page> = layout.pages.iter().filter(|p| p.own()).collect();
        // a page that has at least one own page after it in the file
        let mut by_off = own.clone(); by_off.sort_by_key(|p| p.off);
        let target = by_off[by_off.len() / 3];
        let later: Vec<usize> = by_off.iter().filter(|p| p.off > target.off).map(|p| p.index).collect();
        assert!(!later.is_empty());
        let page_bytes = |d: &[u8], p: &Page| -> Vec<u8> { let a = layout.res_base.wrapping_add(p.off as u32) as usize; miniz_oxide::inflate::decompress_to_vec_with_limit(&d[a..a + p.csize as usize], p.dsize as usize + 1).unwrap() };
        let data = page_bytes(&orig, target);
        let later_before: Vec<Vec<u8>> = later.iter().map(|&i| page_bytes(&orig, &layout.pages[i])).collect();

        // ---- GROW: append 40 KB of incompressible bytes
        let mut grown = data.clone(); let mut x = 0x9E37_79B9u32;
        for _ in 0..40_000 { x ^= x << 13; x ^= x >> 17; x ^= x << 5; grown.push(x as u8); }
        let out = scratch("rp_grow.map");
        let mut asm = Assembly::from_layout(&orig, layout.clone()).unwrap();
        let rep = asm.replace_page(target.index, &grown, 3).unwrap();
        asm.finalize(SignatureMode::ZeroWorkshop, true).unwrap();
        asm.write_to(&out, &mut None).unwrap();
        eprintln!("  grow: {:?}", rep);
        assert!(rep.slot_delta > 0 && rep.slot_delta % 0x1000 == 0 && rep.shifted_pages == later.len(), "growth must shift every later page by whole 4 KB units");
        let o = std::fs::read(&out).unwrap();
        let v = verify(&o, "grow", &VerifyOpts::default(), None);
        assert!(v.passed, "grown output must verify: {:?}", failed(&v));
        assert_eq!(v.pages.checked, v.pages.inflated_ok);
        let ol = Layout::parse(&o).unwrap();
        assert_eq!(page_bytes(&o, &ol.pages[target.index]).len(), grown.len());
        for (k, &i) in later.iter().enumerate() { assert_eq!(page_bytes(&o, &ol.pages[i]), later_before[k], "later page {i} must be unchanged after the shift"); assert_eq!(ol.pages[i].off as i64, layout.pages[i].off as i64 + rep.slot_delta); }

        // ---- saboteurs on the derived fields of the grown output
        let row = ol.pages[target.index].row as usize;
        let mut d = o.clone(); d[row + 16] ^= 1; // dsize
        let r = verify(&d, "s", &VerifyOpts::default(), None);
        assert!(red(&r, "resource pages") && !r.passed, "dsize saboteur");
        let mut d = o.clone(); d[row + 12] ^= 1; // csize
        let r = verify(&d, "s", &VerifyOpts::default(), None);
        assert!(red(&r, "resource pages") || red(&r, "do not overlap") || red(&r, "structure"), "csize saboteur: {:?}", failed(&r));
        let mut d = o.clone(); let r0 = ol.pages[later[0]].row as usize; let off = u32::from_le_bytes(d[r0 + 8..r0 + 12].try_into().unwrap()); d[r0 + 8..r0 + 12].copy_from_slice(&(off + 0x1000).to_le_bytes());
        let r = verify(&d, "s", &VerifyOpts::default(), None);
        assert!(red(&r, "resource pages") || red(&r, "do not overlap"), "shifted-offset saboteur: {:?}", failed(&r));
        let mut d = o.clone(); d[row + 20] ^= 1; // crc
        let r = verify(&d, "s", &VerifyOpts::default(), None);
        assert!(red(&r, "resource pages"), "crc saboteur");
        // segment offset beyond the page: the new check
        let segs = ol.segment_rows(&o).unwrap();
        assert!(!segs.is_empty());
        let (si, seg) = segs.iter().enumerate().find(|(_, s)| s.0 >= 0).unwrap();
        let _ = seg;
        // find the file offset of segment row si
        let find_seg_off = || -> usize { let t = ol.tags.as_ref().unwrap(); let g = if ol.page_src == "play" { "play" } else { "zone" }; let i = t.inst.iter().position(|(gi, _, raw)| *gi >= 0 && t.classes[*gi as usize] == g && *raw != 0).unwrap(); let b = ol.tag_off(t.inst[i].2).unwrap() + if g == "play" { 60 } else { 88 }; let p = u32::from_le_bytes(o[b as usize + 4..b as usize + 8].try_into().unwrap()); ol.tag_off(p).unwrap() as usize + 16 * si };
        let so = find_seg_off();
        let mut d = o.clone(); d[so + 4..so + 8].copy_from_slice(&0x7FFF_0000u32.to_le_bytes());
        let r = verify(&d, "s", &VerifyOpts::default(), None);
        assert!(red(&r, "segments"), "segment offset saboteur: {:?}", failed(&r));
        assert!(green(&verify(&o, "ok", &VerifyOpts::default(), None), "segments"), "positive control for the segment check");

        // ---- SHRINK: a page of zeros compresses to almost nothing -> the slot is KEPT, nothing shifts, identity layout
        let zeros = vec![0u8; data.len()];
        let out2 = scratch("rp_shrink.map");
        let mut asm = Assembly::from_layout(&orig, layout.clone()).unwrap();
        let rep2 = asm.replace_page(target.index, &zeros, 3).unwrap();
        asm.finalize(SignatureMode::ZeroWorkshop, true).unwrap();
        assert!(asm.identity_layout(), "a shrink must keep every later chunk where it was");
        asm.write_to(&out2, &mut None).unwrap();
        eprintln!("  shrink: {:?}", rep2);
        assert_eq!(rep2.slot_delta, 0); assert_eq!(rep2.shifted_pages, 0); assert!(rep2.new_csize < target.csize);
        let o2 = std::fs::read(&out2).unwrap();
        let v2 = verify(&o2, "shrink", &VerifyOpts::default(), None);
        assert!(v2.passed, "shrunk output must verify: {:?}", failed(&v2));
        let _ = (std::fs::remove_file(&out), std::fs::remove_file(&out2));
    }

    /// #geom-pack  pack_pages: de-duplicate identical pages and reclaim padding; the output must verify and every page must still inflate to its old bytes
    #[test]
    #[ignore]
    fn pack_pages_dedupes_and_compacts_and_the_output_verifies() {
        let cases: [(PathBuf, &str, bool, bool); 3] = [
            (maps_dir().join("forge_halo.map"), "stock forge_halo dedupe", true, false),
            (maps_dir().join("forge_halo.map"), "stock forge_halo dedupe+compact", true, true),
            (PathBuf::from("/mnt/win/Program Files (x86)/Steam/steamapps/common/HREK/maps/forge_halo.map"), "EK forge_halo dedupe+compact", true, true),
        ];
        for (path, label, dd, cp) in cases {
            if !path.exists() { eprintln!("skip {label}"); continue; }
            let m = open_map(&path).unwrap();
            let layout = Layout::parse(&m).unwrap();
            let mut asm = Assembly::from_layout(&m, layout.clone()).unwrap();
            let t = Instant::now();
            let rep = asm.pack_pages(dd, cp).unwrap();
            asm.finalize(SignatureMode::ZeroWorkshop, true).unwrap();
            let out = scratch(&format!("pp_{}.map", label.replace(' ', "_").replace('+', "_")));
            asm.write_to(&out, &mut None).unwrap();
            eprintln!("  {label}: {:?} in {:.2}s; file {} -> {} B", rep, t.elapsed().as_secs_f64(), m.len(), std::fs::metadata(&out).unwrap().len());
            let o = open_map(&out).unwrap();
            let v = verify(&o, label, &VerifyOpts::default(), None);
            assert!(v.passed, "{label}: output must verify: {:?}", failed(&v));
            // every own page still inflates to the same bytes as in the donor
            let ol = Layout::parse(&o).unwrap();
            let bad: usize = layout.pages.par_iter().filter(|p| p.own()).filter(|p| {
                let (a, b) = (layout.res_base.wrapping_add(p.off as u32) as usize, ol.res_base.wrapping_add(ol.pages[p.index].off as u32) as usize);
                let da = miniz_oxide::inflate::decompress_to_vec_with_limit(&m[a..a + p.csize as usize], p.dsize as usize + 1).unwrap();
                let db = miniz_oxide::inflate::decompress_to_vec_with_limit(&o[b..b + ol.pages[p.index].csize as usize], p.dsize as usize + 1).unwrap();
                da != db
            }).count();
            assert_eq!(bad, 0, "{label}: a page changed content");
            assert_eq!(ol.pages.iter().filter(|p| p.own()).count(), layout.pages.iter().filter(|p| p.own()).count());
            drop(o);
            let _ = std::fs::remove_file(&out);
        }
    }
}
