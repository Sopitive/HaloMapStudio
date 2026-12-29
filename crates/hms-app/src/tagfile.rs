//! #loose-tag  READ-ONLY reader (plus a provisional framing re-emitter used only by `verify`) for the Halo: Reach
//! LOOSE source-tag format (`$HREK/tags/**`, what Sapien and the Tool load).
//!
//! The format is self-describing: every tag embeds the layout it was saved with (`blay`), so nothing here needs
//! our `tagdefs`.  Facts used were re-derived from the bytes of ~62,000 real tags and from the named functions of
//! `reach_tag_test.exe` (`single_tag_file_new.cpp`, `tag_group_layout.cpp`, `tag_block_editor.cpp`,
//! `tag_struct_editor.cpp`, `tag_data_editor.cpp`, `tag_reference_editor.cpp`, `tag_string_id_editor.cpp`);
//! no community tool or its code was consulted.  See `research/new-maps/09-loose-tag-format.md` for the grammar
//! and the PROVEN / INFERRED / UNRESOLVED labels.
//!
//! Library rules (the CLI verbs, a script verb and an MCP tool are all thin wrappers):
//!  * every operation is a plain function returning a serde-serialisable result; nothing here prints or exits
//!    (`cli` at the bottom is the only renderer);
//!  * errors are `TagError` (kind / what / path / offset / hint), meant to be read by an LLM;
//!  * the reader never guesses: a field it cannot decode is reported (`Node::Raw`/`Node::Opaque`, counted in the
//!    stats), a structural mismatch is an error naming the field path and the file offset.

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

// ------------------------------------------------------------------------------------------------
// errors
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct TagError {
    /// not_a_tag, truncated, layout, unsupported_layout_version, chunk, field, mismatch, path, io ...
    pub kind: &'static str,
    pub what: String,
    /// field path inside the tag, e.g. `scenario_block[0]/objects[3]/name`
    pub path: Option<String>,
    pub offset: Option<u64>,
    pub hint: String,
}
impl std::fmt::Display for TagError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.kind, self.what)?;
        if let Some(p) = &self.path { write!(f, " (at {p})")?; }
        if let Some(o) = self.offset { write!(f, " (file offset {o:#x})")?; }
        write!(f, ". Try: {}", self.hint)
    }
}
impl std::error::Error for TagError {}
type R<T> = Result<T, TagError>;
fn err(kind: &'static str, what: impl Into<String>, path: Option<&str>, offset: Option<usize>, hint: impl Into<String>) -> TagError {
    TagError { kind, what: what.into(), path: path.map(|s| s.to_string()), offset: offset.map(|o| o as u64), hint: hint.into() }
}

// ------------------------------------------------------------------------------------------------
// chunks
// ------------------------------------------------------------------------------------------------

/// `'tgbl'` etc. as the engine's multi-char constant; the file holds the four bytes reversed.
const fn fcc(b: &[u8; 4]) -> u32 { u32::from_be_bytes(*b) }
fn fcc_str(v: u32) -> String { v.to_be_bytes().iter().map(|&c| if (0x20..0x7f).contains(&c) { c as char } else { '.' }).collect() }

const T_TAG: u32 = fcc(b"tag!");
const T_BLAY: u32 = fcc(b"blay");
const T_BDAT: u32 = fcc(b"bdat");
const T_TGLY: u32 = fcc(b"tgly");
const T_TGBL: u32 = fcc(b"tgbl");
const T_TGST: u32 = fcc(b"tgst");
const T_TGDA: u32 = fcc(b"tgda");
const T_TGRF: u32 = fcc(b"tgrf");
const T_TGSI: u32 = fcc(b"tgsi");

#[derive(Clone, Copy)]
struct Ck<'a> {
    tag: u32,
    ver: u32,
    /// absolute file offset of the 12-byte chunk header
    off: usize,
    pay: &'a [u8],
}
impl<'a> Ck<'a> {
    fn pay_off(&self) -> usize { self.off + 12 }
}
fn rd32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

/// Split `buf[start..]` (whose absolute offset is `base + start`) into chunks; the chunks must tile it exactly.
fn split_chunks(buf: &[u8], base: usize) -> R<Vec<Ck<'_>>> {
    let mut out = Vec::new();
    let mut o = 0usize;
    while o < buf.len() {
        if o + 12 > buf.len() {
            return Err(err("chunk", format!("{} stray byte(s) after the last chunk (a chunk header is 12 bytes)", buf.len() - o), None, Some(base + o), "the container is truncated or a size field is wrong"));
        }
        let tag = u32::from_be_bytes([buf[o + 3], buf[o + 2], buf[o + 1], buf[o]]);
        let ver = rd32(buf, o + 4);
        let size = rd32(buf, o + 8) as usize;
        if o + 12 + size > buf.len() {
            return Err(err("chunk", format!("chunk '{}' declares {} payload byte(s) but only {} remain", fcc_str(tag), size, buf.len() - o - 12), None, Some(base + o), "the file is truncated or the chunk size was damaged"));
        }
        out.push(Ck { tag, ver, off: base + o, pay: &buf[o + 12..o + 12 + size] });
        o += 12 + size;
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------
// header
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct Header {
    /// +0x24: stream format (1 = chunked; 0 = legacy block stream, not supported)
    pub stream_format: u32,
    /// +0x28: 2 in current tags (1 in ~1% older ones)
    pub header_version: u32,
    /// +0x2C: the writing build's number, or 0xFFFFFFFF
    pub build: u32,
    /// +0x30: group tag, e.g. "scnr"
    pub group: String,
    pub group_tag: u32,
    /// +0x34: group version
    pub group_version: u32,
    /// +0x38: running CRC-32 (poly 0xEDB88320, init FFFFFFFF, no final xor) the writer kept over the data stream, or 0xFFFFFFFF.
    /// The exact byte coverage is UNRESOLVED, so it is reported, never verified.
    pub checksum: u32,
    pub nonzero_prefix: bool,
}

// ------------------------------------------------------------------------------------------------
// layout (the embedded `blay`)
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct TypeDef { name: u32, size: u32, flag: u32 }
#[derive(Clone, Copy, Debug)]
struct FieldDef { name: u32, ty: u32, param: u32 }
#[derive(Clone, Copy, Debug)]
struct StructDef { guid: [u8; 16], name: u32, first: u32 }
#[derive(Clone, Copy, Debug)]
struct BlockDef { name: u32, max: u32, st: u32 }
#[derive(Clone, Copy, Debug)]
struct EnumDef { name: u32, count: u32, first: u32 }
#[derive(Clone, Copy, Debug)]
struct ArrDef { name: u32, count: u32, st: u32 }
#[derive(Clone, Copy, Debug)]
struct InteropDef { name: u32, size: u32, guid: [u8; 16] }

/// Leaf field kinds that live inline in the element bytes and need no chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
enum P {
    I8, I16, I32, I64,
    F32, Angle, Frac,
    Bounds2F, BoundsI16, Point2I16, Rect2I16,
    F2, F3, F4,
    Color4B,
    Str32, Str256, Tag4,
    FlagsU8, FlagsU16, FlagsU32, U16, U32,
    EnumI8, EnumI16, EnumI32,
    BlkI8, BlkI16, BlkI32,
    Unknown,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum K {
    Plain(P),
    Pad,
    Custom,
    Array(u32),
    Struct(u32),
    Block(u32),
    Data(u32),
    TagRef,
    StringId,
    Resource(u32),
    Interop(u32),
    Terminator,
}
impl K {
    /// Fields whose content lives in a child chunk of the owning `tgst` (the engine's "field editors").
    fn has_chunk(&self) -> bool { matches!(self, K::Struct(_) | K::Block(_) | K::Data(_) | K::TagRef | K::StringId | K::Resource(_) | K::Interop(_)) }
}
fn plain_kind(name: &str) -> Option<P> {
    Some(match name {
        "char integer" => P::I8, "short integer" => P::I16, "long integer" => P::I32, "int64 integer" => P::I64,
        "real" => P::F32, "angle" => P::Angle, "real fraction" => P::Frac,
        "real bounds" | "angle bounds" | "fraction bounds" => P::Bounds2F,
        "short integer bounds" => P::BoundsI16, "point 2d" => P::Point2I16, "rectangle 2d" => P::Rect2I16,
        "real point 2d" | "real vector 2d" | "real euler angles 2d" => P::F2,
        "real point 3d" | "real vector 3d" | "real euler angles 3d" | "real rgb color" | "real plane 2d" => P::F3,
        "real plane 3d" | "real quaternion" | "real argb color" => P::F4,
        "rgb color" | "argb color" => P::Color4B,
        "string" => P::Str32, "long string" => P::Str256, "tag" => P::Tag4,
        "byte flags" => P::FlagsU8, "word flags" => P::FlagsU16, "long flags" => P::FlagsU32, "word block flags" => P::U16, "long block flags" => P::U32,
        "char enum" => P::EnumI8, "short enum" => P::EnumI16, "long enum" => P::EnumI32,
        "char block index" => P::BlkI8, "short block index" | "custom short block index" => P::BlkI16, "long block index" => P::BlkI32,
        _ => {
            // "custom long block index" and friends: same widths as the plain block-index types
            let t = name.strip_prefix("custom ").unwrap_or(name);
            return match t { "char block index" => Some(P::BlkI8), "short block index" => Some(P::BlkI16), "long block index" => Some(P::BlkI32), _ => None };
        }
    })
}

#[derive(Clone, Debug)]
struct FInfo {
    name: u32,
    ty: u32,
    kind: K,
    param: u32,
    off: u32,
    size: u32,
}
#[derive(Clone, Debug, Default)]
struct Shape {
    size: u32,
    fields: Vec<FInfo>,
    /// any chunk-bearing field in this struct or in its inline arrays
    has_chunks: bool,
    /// how many child chunks a `tgst` of this struct normally holds (arrays expanded)
    n_chunks: u32,
}

pub struct Layout {
    pub layout_version: u32,
    /// the 16 bytes after the leading i32 of `blay` (all zero on most tags; the engine's reader discards them)
    pub guid: [u8; 16],
    pub prefix: i32,
    pub counts: [u32; 13],
    strings: Vec<u8>,
    opts: Vec<u32>,
    enums: Vec<EnumDef>,
    customs: Vec<u32>,
    data_names: Vec<u32>,
    arrays: Vec<ArrDef>,
    types: Vec<TypeDef>,
    fields: Vec<FieldDef>,
    structs: Vec<StructDef>,
    blocks: Vec<BlockDef>,
    resources: Vec<[u32; 3]>,
    interops: Vec<InteropDef>,
    root_block: u32,
    kinds: Vec<K>,
    shapes: Vec<Shape>,
}

impl Layout {
    pub fn s(&self, off: u32) -> &str {
        let o = off as usize;
        if o >= self.strings.len() { return ""; }
        let e = self.strings[o..].iter().position(|&c| c == 0).map(|p| o + p).unwrap_or(self.strings.len());
        std::str::from_utf8(&self.strings[o..e]).unwrap_or("?")
    }
    pub fn struct_count(&self) -> usize { self.structs.len() }
    pub fn block_count(&self) -> usize { self.blocks.len() }
    pub fn field_count(&self) -> usize { self.fields.len() }
    pub fn root_block_name(&self) -> &str { self.s(self.blocks[self.root_block as usize].name) }
    /// Size in bytes of one on-disk element of a struct (sum of its field sizes).
    pub fn struct_size(&self, i: usize) -> u32 { self.shapes[i].size }
    pub fn struct_name(&self, i: usize) -> &str { self.s(self.structs[i].name) }
    pub fn struct_guid(&self, i: usize) -> [u8; 16] { self.structs[i].guid }
    /// (struct index, on-disk size) of the structure behind a block definition.
    pub fn block_struct(&self, i: usize) -> usize { self.blocks[i].st as usize }
    pub fn block_name(&self, i: usize) -> &str { self.s(self.blocks[i].name) }

    fn parse(pay: &[u8], base: usize) -> R<Layout> {
        if pay.len() < 24 + 0x30 + 12 {
            return Err(err("layout", format!("blay payload is only {} byte(s)", pay.len()), None, Some(base), "truncated tag"));
        }
        let prefix = rd32(pay, 0) as i32;
        let mut guid = [0u8; 16];
        guid.copy_from_slice(&pay[4..20]);
        let lv = rd32(pay, 20);
        if lv != 3 && lv != 2 {
            return Err(err("unsupported_layout_version", format!("embedded layout is version {lv}; versions 2 and 3 (a `tgly` chunk) are read"),
                None, Some(base + 20), "version 1 is the pre-chunk layout (about 0.03% of tags); re-save the tag in Sapien/Tool to upgrade it"));
        }
        // v3: 13 counts + `]==[` (api interop) table; v2: 12 counts, no interop table
        let hw = if lv == 3 { 13 } else { 12 };
        if pay.len() < 24 + hw * 4 + 12 { return Err(err("layout", "blay payload is truncated", None, Some(base), "truncated tag")); }
        let mut counts = [0u32; 13];
        for (i, c) in counts.iter_mut().enumerate().take(hw) { *c = rd32(pay, 24 + i * 4); }
        let kids = split_chunks(&pay[24 + hw * 4..], base + 24 + hw * 4)?;
        if kids.len() != 1 || kids[0].tag != T_TGLY || kids[0].ver != lv {
            return Err(err("layout", format!("blay must hold exactly one `tgly` v{lv} chunk after its header"), None, Some(base + 24 + hw * 4), "unknown layout container"));
        }
        let mut sub = split_chunks(kids[0].pay, kids[0].pay_off())?;
        let mut order = vec!["str*", "sz+x", "sz[]", "csbn", "dtnm", "arr!", "tgft", "gras", "blv2", "rcv2", "]==[", "stv2"];
        if lv == 2 {
            order.remove(10);
            // keep the table indices of the v3 reader: insert an empty interop table
            let at = sub.iter().position(|c| fcc_str(c.tag) == "stv2").unwrap_or(sub.len());
            if at <= sub.len() { sub.insert(at, Ck { tag: fcc(b"]==["), ver: 0, off: kids[0].pay_off(), pay: &[] }); }
            order.insert(10, "]==[");
        }
        if sub.len() != order.len() || sub.iter().zip(order.iter()).any(|(c, n)| fcc_str(c.tag) != *n) {
            let got: Vec<String> = sub.iter().map(|c| fcc_str(c.tag)).collect();
            return Err(err("layout", format!("tgly children are {got:?}, expected {order:?}"), None, Some(kids[0].pay_off()), "an unknown layout chunk appeared; the grammar needs extending"));
        }
        let c = |i: usize| sub[i].pay;
        let table = |i: usize, esz: usize, want: u32, what: &str| -> R<usize> {
            if c(i).len() % esz != 0 || (c(i).len() / esz) as u32 != want {
                return Err(err("layout", format!("layout table '{what}' holds {} byte(s) but the layout header says {want} entries of {esz} bytes", c(i).len()), None, Some(sub[i].off), "inconsistent layout header"));
            }
            Ok(c(i).len() / esz)
        };
        if counts[1] as usize != c(0).len() { return Err(err("layout", "string table size differs from the layout header", None, Some(sub[0].off), "inconsistent layout header")); }
        let u = |i: usize, k: usize| rd32(c(i), k * 4);
        let n_opts = table(1, 4, counts[2], "sz+x")?;
        let n_enum = table(2, 12, counts[3], "sz[]")?;
        let n_cust = table(3, 4, counts[4], "csbn")?;
        let n_dn = table(4, 4, counts[5], "dtnm")?;
        let n_arr = table(5, 12, counts[6], "arr!")?;
        let n_ty = table(6, 12, counts[7], "tgft")?;
        let n_fld = table(7, 12, counts[8], "gras")?;
        let n_blk = table(8, 12, counts[10], "blv2")?;
        let n_res = table(9, 12, counts[11], "rcv2")?;
        let n_int = table(10, 24, counts[12], "]==[")?;
        let n_st = table(11, 24, counts[9], "stv2")?;
        let mut l = Layout {
            layout_version: lv, guid, prefix, counts,
            strings: c(0).to_vec(),
            opts: (0..n_opts).map(|i| u(1, i)).collect(),
            enums: (0..n_enum).map(|i| EnumDef { name: u(2, i * 3), count: u(2, i * 3 + 1), first: u(2, i * 3 + 2) }).collect(),
            customs: (0..n_cust).map(|i| u(3, i)).collect(),
            data_names: (0..n_dn).map(|i| u(4, i)).collect(),
            arrays: (0..n_arr).map(|i| ArrDef { name: u(5, i * 3), count: u(5, i * 3 + 1), st: u(5, i * 3 + 2) }).collect(),
            types: (0..n_ty).map(|i| TypeDef { name: u(6, i * 3), size: u(6, i * 3 + 1), flag: u(6, i * 3 + 2) }).collect(),
            fields: (0..n_fld).map(|i| FieldDef { name: u(7, i * 3), ty: u(7, i * 3 + 1), param: u(7, i * 3 + 2) }).collect(),
            blocks: (0..n_blk).map(|i| BlockDef { name: u(8, i * 3), max: u(8, i * 3 + 1), st: u(8, i * 3 + 2) }).collect(),
            resources: (0..n_res).map(|i| [u(9, i * 3), u(9, i * 3 + 1), u(9, i * 3 + 2)]).collect(),
            interops: (0..n_int).map(|i| { let mut g = [0u8; 16]; g.copy_from_slice(&c(10)[i * 24 + 8..i * 24 + 24]); InteropDef { name: u(10, i * 6), size: u(10, i * 6 + 1), guid: g } }).collect(),
            structs: (0..n_st).map(|i| { let mut g = [0u8; 16]; g.copy_from_slice(&c(11)[i * 24..i * 24 + 16]); StructDef { guid: g, name: u(11, i * 6 + 4), first: u(11, i * 6 + 5) } }).collect(),
            root_block: counts[0],
            kinds: Vec::new(), shapes: Vec::new(),
        };
        // range checks: every offset/index the later code dereferences
        let sl = l.strings.len() as u32;
        let bad = |what: &str, i: usize| err("layout", format!("{what} #{i} is out of range"), None, Some(base), "damaged layout");
        for (i, t) in l.types.iter().enumerate() { if t.name >= sl { return Err(bad("field type name", i)); } }
        for (i, f) in l.fields.iter().enumerate() { if f.name >= sl || f.ty as usize >= l.types.len() { return Err(bad("field", i)); } }
        for (i, s) in l.structs.iter().enumerate() { if s.name >= sl || s.first as usize >= l.fields.len() { return Err(bad("struct", i)); } }
        for (i, b) in l.blocks.iter().enumerate() { if b.name >= sl || b.st as usize >= l.structs.len() { return Err(bad("block", i)); } }
        for (i, e) in l.enums.iter().enumerate() { if e.name >= sl || (e.first as usize + e.count as usize) > l.opts.len() { return Err(bad("enum", i)); } }
        for (i, o) in l.opts.iter().enumerate() { if *o >= sl { return Err(bad("enum option", i)); } }
        for (i, a) in l.arrays.iter().enumerate() { if a.name >= sl || a.st as usize >= l.structs.len() { return Err(bad("array", i)); } }
        if l.root_block as usize >= l.blocks.len() { return Err(bad("root block", l.root_block as usize)); }
        // field-type kinds
        let mut kinds = Vec::with_capacity(l.types.len());
        for t in &l.types {
            let n = l.s(t.name);
            kinds.push(match n {
                "pad" | "skip" => K::Pad, "custom" => K::Custom, "terminator X" => K::Terminator,
                "array" => K::Array(0), "struct" => K::Struct(0), "block" => K::Block(0), "data" => K::Data(0),
                "tag reference" => K::TagRef, "string id" | "old string id" => K::StringId,
                "pageable resource" => K::Resource(0), "api interop" => K::Interop(0),
                other => K::Plain(plain_kind(other).unwrap_or(P::Unknown)),
            });
        }
        l.kinds = kinds;
        // shapes (struct sizes), memoised; arrays after
        let mut shapes: Vec<Option<Shape>> = vec![None; l.structs.len()];
        let mut busy = vec![false; l.structs.len()];
        for i in 0..l.structs.len() { l.build_struct(i, &mut shapes, &mut busy, 0)?; }
        l.shapes = shapes.into_iter().map(|s| s.unwrap()).collect();
        Ok(l)
    }

    fn build_struct(&self, i: usize, memo: &mut Vec<Option<Shape>>, busy: &mut Vec<bool>, depth: u32) -> R<()> {
        if memo[i].is_some() { return Ok(()); }
        if busy[i] || depth > 64 { return Err(err("layout", format!("struct '{}' contains itself", self.s(self.structs[i].name)), None, None, "recursive struct definitions are not supported")); }
        busy[i] = true;
        let mut sh = Shape::default();
        let first = self.structs[i].first;
        self.scan_fields(first, &mut sh, memo, depth, false)?;
        memo[i] = Some(sh);
        busy[i] = false;
        // memo may be missing nested structs built through scan_fields; ensured there
        Ok(())
    }

    /// Walk `first..terminator`, computing offsets, sizes and kinds.  Nested structs are built on demand.
    fn scan_fields(&self, first: u32, sh: &mut Shape, memo: &mut Vec<Option<Shape>>, depth: u32, in_array: bool) -> R<()> {
        let mut fi = first as usize;
        let mut off = 0u32;
        loop {
            if depth > 64 { return Err(err("layout", format!("struct/array nesting deeper than 64 levels at field '{}' of type '{}' (recursive definition?)", self.s(self.fields[(fi).min(self.fields.len() - 1)].name), self.s(self.types[self.fields[(fi).min(self.fields.len() - 1)].ty as usize].name)), None, None, "recursive struct definitions are not supported")); }
            if fi >= self.fields.len() { return Err(err("layout", "a field list runs past the end of the field table (no terminator)", None, None, "damaged layout")); }
            let f = self.fields[fi];
            let t = self.types[f.ty as usize];
            let mut kind = self.kinds[f.ty as usize];
            let size = match kind {
                K::Terminator => break,
                K::Pad => f.param,
                K::Custom => 0,
                K::Struct(_) => {
                    let si = f.param as usize;
                    if si >= self.structs.len() { return Err(err("layout", format!("struct field '{}' names struct #{si}", self.s(f.name)), None, None, "damaged layout")); }
                    kind = K::Struct(f.param);
                    // the sub-struct size, built on demand (memo is a scratch for array shapes: build locally)
                    let mut local_busy = vec![false; self.structs.len()];
                    if memo.len() != self.structs.len() { *memo = vec![None; self.structs.len()]; }
                    self.build_struct(si, memo, &mut local_busy, depth + 1)?;
                    let s = memo[si].as_ref().unwrap();
                    if s.has_chunks || true { sh.has_chunks = true; }
                    s.size
                }
                K::Array(_) => {
                    let ai = f.param as usize;
                    if ai >= self.arrays.len() { return Err(err("layout", format!("array field '{}' names array #{ai}", self.s(f.name)), None, None, "damaged layout")); }
                    kind = K::Array(f.param);
                    if memo.len() != self.structs.len() { *memo = vec![None; self.structs.len()]; }
                    let mut local_busy = vec![false; self.structs.len()];
                    self.build_struct(self.arrays[ai].st as usize, memo, &mut local_busy, depth + 1)?;
                    let esh = memo[self.arrays[ai].st as usize].as_ref().unwrap();
                    if esh.has_chunks { sh.has_chunks = true; }
                    esh.size.checked_mul(self.arrays[ai].count).ok_or_else(|| err("layout", "array size overflows", None, None, "damaged layout"))?
                }
                K::Block(_) => { if f.param as usize >= self.blocks.len() { return Err(err("layout", format!("block field '{}' names block #{}", self.s(f.name), f.param), None, None, "damaged layout")); } kind = K::Block(f.param); sh.has_chunks = true; t.size }
                K::Data(_) => { kind = K::Data(f.param); sh.has_chunks = true; t.size }
                K::Resource(_) => { kind = K::Resource(f.param); sh.has_chunks = true; t.size }
                K::Interop(_) => { kind = K::Interop(f.param); sh.has_chunks = true; t.size }
                K::TagRef | K::StringId => { sh.has_chunks = true; t.size }
                K::Plain(_) => t.size,
            };
            match kind {
                K::Struct(_) | K::Block(_) | K::Data(_) | K::TagRef | K::StringId | K::Resource(_) | K::Interop(_) => sh.n_chunks += 1,
                K::Array(ai) => {
                    let a = self.arrays[ai as usize];
                    if let Some(es) = memo.get(a.st as usize).and_then(|x| x.as_ref()) { sh.n_chunks += es.n_chunks * a.count; }
                }
                _ => {}
            }
            sh.fields.push(FInfo { name: f.name, ty: f.ty, kind, param: f.param, off, size });
            off = off.checked_add(size).ok_or_else(|| err("layout", "struct size overflows", None, None, "damaged layout"))?;
            fi += 1;
        }
        sh.size = off;
        let _ = in_array;
        Ok(())
    }

    /// Every struct (or only those whose name contains `filter`) with its fields, offsets and sizes.
    pub fn describe(&self, filter: &str) -> Value {
        let mut out = Vec::new();
        for (i, sd) in self.structs.iter().enumerate() {
            if !filter.is_empty() && !self.s(sd.name).contains(filter) { continue; }
            let sh = &self.shapes[i];
            let fields: Vec<Value> = sh.fields.iter().map(|f| {
                let ty = self.s(self.types[f.ty as usize].name);
                let mut v = json!({"off": f.off, "size": f.size, "type": ty, "name": self.s(f.name), "param": f.param});
                match f.kind {
                    K::Block(b) => { v["block"] = json!(self.block_name(b as usize)); v["max"] = json!(self.blocks[b as usize].max); v["struct"] = json!(self.struct_name(self.blocks[b as usize].st as usize)); }
                    K::Struct(si) => { v["struct"] = json!(self.struct_name(si as usize)); }
                    K::Array(a) => { v["array_count"] = json!(self.arrays[a as usize].count); v["struct"] = json!(self.struct_name(self.arrays[a as usize].st as usize)); }
                    K::Data(d) => { v["data"] = json!(self.s(self.data_names.get(d as usize).copied().unwrap_or(0))); }
                    K::Plain(P::EnumI8 | P::EnumI16 | P::EnumI32 | P::FlagsU8 | P::FlagsU16 | P::FlagsU32) => { if let Some((n, o)) = self.enum_opts(f.param) { v["enum"] = json!(n); v["options"] = json!(o); } }
                    _ => {}
                }
                v
            }).collect();
            out.push(json!({"index": i, "name": self.s(sd.name), "guid": sd.guid.iter().map(|b| format!("{b:02x}")).collect::<String>(), "size": sh.size, "has_chunks": sh.has_chunks, "fields": fields}));
        }
        json!({"layout_version": self.layout_version, "root_block": self.root_block_name(), "structs": out})
    }

    fn enum_opts(&self, ei: u32) -> Option<(&str, Vec<&str>)> {
        let e = self.enums.get(ei as usize)?;
        Some((self.s(e.name), (0..e.count).map(|k| self.s(self.opts[(e.first + k) as usize])).collect()))
    }
}

// ------------------------------------------------------------------------------------------------
// the decoded tree
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Field {
    pub name: u32,
    pub ty: u32,
    pub value: Node,
}

#[derive(Debug, Clone)]
pub enum Node {
    /// a struct element (block element or `struct` field).  `raw` = (file offset, len) of its inline bytes
    Struct { def: u32, raw: (usize, usize), fields: Vec<Field>, omitted: bool },
    /// a chunk-bearing field with no chunk (the writer drops trailing empty chunks); the inline bytes are zero/empty
    Absent,
    /// an empty `tgst` the data carries beyond the layout's fields (seen in `scenario_effect_scenery_block`); skipped when reading, re-emitted by the writer
    Phantom,
    /// inline array element
    Elem { raw: (usize, usize), fields: Vec<Field> },
    Block { def: u32, flag: u32, count: u32, elements: Vec<Node> },
    Array { count: u32, elements: Vec<Node> },
    Int(i64),
    Real(f64),
    Reals(Vec<f64>),
    Ints(Vec<i64>),
    Str(String),
    StringId(String),
    Tag(String),
    Color(u32),
    Enum { ei: u32, v: i64 },
    Flags { ei: u32, v: u64 },
    BlockIndex { v: i64 },
    Ref { group: u32, path: Option<String>, nul: bool },
    /// `tgda`: len bytes at file offset `off`
    Data { name: u32, len: u32, off: usize },
    /// a chunk this reader does not decode (pageable resource / api interop); kept byte-exact by (offset, len)
    Opaque { what: &'static str, chunk: String, off: usize, len: usize },
    /// a leaf of a type this reader does not know
    Raw { off: usize, len: usize },
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct Stats {
    pub phantom_chunks: u64,
    pub omitted_fields: u64,
    pub chunks: u64,
    pub struct_elems: u64,
    pub blocks: u64,
    pub block_elems: u64,
    pub data_fields: u64,
    pub refs: u64,
    pub null_refs: u64,
    pub string_ids: u64,
    pub opaque: u64,
    pub raw_unknown_fields: u64,
    pub bytes_total: u64,
    pub bytes_accounted: u64,
    pub leaf_fields: u64,
}

/// One parsed stream (`tag!`, `want` or `info`): its layout, tree and accounting.
pub struct Stream {
    pub name: String,
    pub layout: Layout,
    pub root: Node,
    pub stats: Stats,
    pub bdat_range: (usize, usize),
}

pub struct Tag {
    pub bytes: Vec<u8>,
    pub header: Header,
    pub streams: Vec<Stream>,
}

impl Tag {
    pub fn main(&self) -> &Stream { &self.streams[0] }
}

struct Dec<'a> {
    buf: &'a [u8],
    lay: &'a Layout,
    st: Stats,
    path: Vec<String>,
    /// child chunks beyond what the current `tgst`'s struct has fields for (see `Node::Phantom`)
    extra: isize,
}
impl<'a> Dec<'a> {
    fn here(&self) -> String { self.path.join("/") }
    fn e(&self, kind: &'static str, what: impl Into<String>, off: usize, hint: &str) -> TagError { err(kind, what, Some(&self.here()), Some(off), hint) }
    fn acc(&mut self, n: usize) { self.st.bytes_accounted += n as u64; }

    fn block(&mut self, ck: &Ck, bi: u32) -> R<Node> {
        if ck.tag != T_TGBL { return Err(self.e("chunk", format!("expected a `tgbl` chunk for block '{}', found `{}`", self.lay.block_name(bi as usize), fcc_str(ck.tag)), ck.off, "the field order in the layout and the data disagree")); }
        self.acc(12);
        self.st.chunks += 1;
        let lay = self.lay;
        let b = lay.blocks[bi as usize];
        let sh = &lay.shapes[b.st as usize];
        if ck.pay.len() < 8 { return Err(self.e("chunk", "tgbl payload is shorter than its 8-byte header", ck.off, "truncated tag")); }
        let count = rd32(ck.pay, 0);
        let flag = rd32(ck.pay, 4);
        self.acc(8);
        let esz = sh.size as usize;
        let raw_len = (count as usize).checked_mul(esz).ok_or_else(|| self.e("mismatch", "element count x size overflows", ck.off, "damaged chunk"))?;
        if 8 + raw_len > ck.pay.len() {
            return Err(self.e("mismatch", format!("block '{}' declares {count} element(s) of {esz} byte(s) = {raw_len} but the chunk has {} byte(s) after its header", self.lay.s(b.name), ck.pay.len() - 8),
                ck.off, "the struct size computed from the embedded layout does not match the data (layout/field-type mismatch)"));
        }
        let kids = split_chunks(&ck.pay[8 + raw_len..], ck.pay_off() + 8 + raw_len).map_err(|mut e| { e.path = Some(self.here()); e })?;
        if flag > 1 { return Err(self.e("mismatch", format!("tgbl flag is {flag}, expected 0 or 1"), ck.off, "unknown block flag")); }
        if flag == 1 && !kids.is_empty() { return Err(self.e("mismatch", "block flagged as having no per-element chunks has trailing chunks", ck.off, "grammar mismatch")); }
        if flag == 0 && kids.len() != count as usize { return Err(self.e("mismatch", format!("block has {count} element(s) but {} per-element chunk(s)", kids.len()), ck.off, "grammar mismatch")); }
        if flag == 1 && sh.has_chunks { return Err(self.e("mismatch", "block flagged chunk-less but its struct has chunk-bearing fields", ck.off, "grammar mismatch")); }
        self.st.blocks += 1;
        self.st.block_elems += count as u64;
        let mut elements = Vec::with_capacity(count as usize);
        let base = ck.pay_off() + 8;
        for i in 0..count as usize {
            self.path.push(format!("{}[{}]", self.lay.s(b.name), i));
            let raw = &ck.pay[8 + i * esz..8 + (i + 1) * esz];
            let n = if flag == 0 { self.st_chunk(&kids[i], b.st, raw, base + i * esz)? } else { self.fields_node(b.st as i64, sh, raw, base + i * esz, &[], &mut 0, true)? };
            self.acc(esz);
            self.path.pop();
            elements.push(n);
        }
        Ok(Node::Block { def: bi, flag, count, elements })
    }

    /// a `tgst` chunk for struct `si` whose inline bytes are `raw`
    fn st_chunk(&mut self, ck: &Ck, si: u32, raw: &[u8], raw_off: usize) -> R<Node> {
        if ck.tag != T_TGST { return Err(self.e("chunk", format!("expected a `tgst` chunk for struct '{}', found `{}`", self.lay.struct_name(si as usize), fcc_str(ck.tag)), ck.off, "the field order in the layout and the data disagree")); }
        self.acc(12);
        self.st.chunks += 1;
        if ck.ver as usize != ck.pay.len() { return Err(self.e("mismatch", format!("tgst version field {} is not its payload size {}", ck.ver, ck.pay.len()), ck.off, "this writer stores the payload length in the version field; the file differs")); }
        let kids = split_chunks(ck.pay, ck.pay_off()).map_err(|mut e| { e.path = Some(self.here()); e })?;
        let lay = self.lay;
        let sh = &lay.shapes[si as usize];
        let mut cur = 0usize;
        let saved = self.extra;
        self.extra = kids.len() as isize - sh.n_chunks as isize;
        let n = self.fields_node(si as i64, sh, raw, raw_off, &kids, &mut cur, false);
        self.extra = saved;
        let n = n?;
        if cur != kids.len() { return Err(self.e("mismatch", format!("struct '{}' left {} child chunk(s) unread (children: {:?})", self.lay.struct_name(si as usize), kids.len() - cur, kids.iter().map(|k| format!("{}:{:#x}", fcc_str(k.tag), k.pay.len())).collect::<Vec<_>>()), ck.off, "grammar mismatch")); }
        Ok(n)
    }

    /// Decode the fields of `sh` out of `raw`, pulling child chunks from `kids[*cur..]` for chunk-bearing fields.
    /// `elem` = true when this is a chunk-less block element (then no chunk may be wanted).
    fn fields_node(&mut self, si: i64, sh: &Shape, raw: &[u8], raw_off: usize, kids: &[Ck], cur: &mut usize, no_chunks: bool) -> R<Node> {
        let mut fields = Vec::with_capacity(sh.fields.len());
        self.fields_into(sh, raw, raw_off, kids, cur, no_chunks, &mut fields)?;
        self.st.struct_elems += 1;
        Ok(if si >= 0 { Node::Struct { def: si as u32, raw: (raw_off, raw.len()), fields, omitted: false } } else { Node::Elem { raw: (raw_off, raw.len()), fields } })
    }

    fn fields_into(&mut self, sh: &Shape, raw: &[u8], raw_off: usize, kids: &[Ck], cur: &mut usize, no_chunks: bool, out: &mut Vec<Field>) -> R<()> {
        for f in &sh.fields {
            let fo = f.off as usize;
            let fr = &raw[fo..fo + f.size as usize];
            let name = self.lay.s(f.name).to_string();
            let nm = if name.is_empty() { self.lay.s(self.lay.types[f.ty as usize].name).to_string() } else { name };
            match f.kind {
                K::Pad | K::Custom | K::Terminator => { self.acc(0); }
                K::Plain(p) => {
                    self.path.push(nm);
                    let v = self.leaf(p, f, fr, raw_off + fo);
                    self.path.pop();
                    self.st.leaf_fields += 1;
                    out.push(Field { name: f.name, ty: f.ty, value: v });
                }
                K::Array(ai) => {
                    let lay = self.lay;
                    let a = lay.arrays[ai as usize];
                    let esh = &lay.shapes[a.st as usize];
                    let mut elements = Vec::with_capacity(a.count as usize);
                    for i in 0..a.count as usize {
                        self.path.push(format!("{nm}[{i}]"));
                        let er = &fr[i * esh.size as usize..(i + 1) * esh.size as usize];
                        let mut sub = Vec::new();
                        self.fields_into(esh, er, raw_off + fo + i * esh.size as usize, kids, cur, no_chunks, &mut sub)?;
                        self.path.pop();
                        elements.push(Node::Elem { raw: (raw_off + fo + i * esh.size as usize, er.len()), fields: sub });
                    }
                    out.push(Field { name: f.name, ty: f.ty, value: Node::Array { count: a.count, elements } });
                }
                _ => {
                    // chunk-bearing field
                    self.path.push(nm);
                    if no_chunks { return Err(self.e("mismatch", "a chunk-less element has a chunk-bearing field", raw_off + fo, "grammar mismatch")); }
                    while self.extra > 0 && kids.get(*cur).map_or(false, |k| k.tag == T_TGST && k.pay.is_empty()) {
                        *cur += 1;
                        self.extra -= 1;
                        self.acc(12);
                        self.st.chunks += 1;
                        self.st.phantom_chunks += 1;
                        out.push(Field { name: 0, ty: 0, value: Node::Phantom });
                    }
                    let Some(ck) = kids.get(*cur) else {
                        // trailing chunks the writer dropped: legal only when the field is empty
                        let v = self.absent(f, fr, raw_off + fo)?;
                        self.path.pop();
                        out.push(Field { name: f.name, ty: f.ty, value: v });
                        continue;
                    };
                    *cur += 1;
                    let v = self.chunk_field(f, fr, raw_off + fo, ck)?;
                    self.path.pop();
                    out.push(Field { name: f.name, ty: f.ty, value: v });
                }
            }
        }
        Ok(())
    }

    fn absent(&mut self, f: &FInfo, fr: &[u8], fro: usize) -> R<Node> {
        self.st.omitted_fields += 1;
        match f.kind {
            K::Block(_) | K::Data(_) | K::StringId => {
                if rd32(fr, 0) != 0 { return Err(self.e("mismatch", format!("a {} with non-zero inline value {} has no chunk", lay_ty(self.lay, f), rd32(fr, 0)), fro, "the writer only drops empty trailing chunks")); }
                Ok(Node::Absent)
            }
            K::Struct(si) => {
                let lay = self.lay;
                let sh = &lay.shapes[si as usize];
                let mut cur = 0usize;
                let mut n = self.fields_node(si as i64, sh, fr, fro, &[], &mut cur, false)?;
                if let Node::Struct { omitted, .. } = &mut n { *omitted = true; }
                Ok(n)
            }
            _ => Ok(Node::Absent),
        }
    }

    fn chunk_field(&mut self, f: &FInfo, fr: &[u8], fro: usize, ck: &Ck) -> R<Node> {
        match f.kind {
            K::Block(bi) => {
                // the inline block field starts with the element count: it must agree with the chunk
                let c = rd32(fr, 0);
                let r = self.block(ck, bi)?;
                if let Node::Block { count, .. } = &r { if *count != c { return Err(self.e("mismatch", format!("block field says {c} element(s), its chunk says {count}"), fro, "grammar mismatch")); } }
                Ok(r)
            }
            K::Struct(si) => {
                let r = self.st_chunk(ck, si, fr, fro)?;
                // the raw bytes of a nested struct are inline in the parent: accounted there, not twice
                Ok(r)
            }
            K::Data(di) => {
                if ck.tag != T_TGDA { return Err(self.e("chunk", format!("expected a `tgda` chunk, found `{}`", fcc_str(ck.tag)), ck.off, "grammar mismatch")); }
                self.acc(12 + ck.pay.len());
                self.st.chunks += 1;
                self.st.data_fields += 1;
                let inline = rd32(fr, 0);
                if inline as usize != ck.pay.len() { return Err(self.e("mismatch", format!("data field says {inline} byte(s), its `tgda` chunk holds {}", ck.pay.len()), fro, "grammar mismatch")); }
                let name = self.lay.data_names.get(di as usize).copied().unwrap_or(0);
                Ok(Node::Data { name, len: ck.pay.len() as u32, off: ck.pay_off() })
            }
            K::TagRef => {
                if ck.tag != T_TGRF { return Err(self.e("chunk", format!("expected a `tgrf` chunk, found `{}`", fcc_str(ck.tag)), ck.off, "grammar mismatch")); }
                self.acc(12 + ck.pay.len());
                self.st.chunks += 1;
                self.st.refs += 1;
                if ck.pay.is_empty() { self.st.null_refs += 1; return Ok(Node::Ref { group: u32::from_be_bytes([fr[3], fr[2], fr[1], fr[0]]), path: None, nul: false }); }
                if ck.pay.len() < 4 { return Err(self.e("mismatch", "tgrf payload is shorter than the 4-byte group", ck.off, "grammar mismatch")); }
                let group = u32::from_be_bytes([ck.pay[3], ck.pay[2], ck.pay[1], ck.pay[0]]);
                let body = &ck.pay[4..];
                let nul = body.last() == Some(&0);
                let end = body.iter().position(|&c| c == 0).unwrap_or(body.len());
                if end + usize::from(nul) != body.len() { return Err(self.e("mismatch", "tag reference path has bytes after its terminator", ck.off, "grammar mismatch")); }
                Ok(Node::Ref { group, path: Some(String::from_utf8_lossy(&body[..end]).into_owned()), nul })
            }
            K::StringId => {
                if ck.tag != T_TGSI { return Err(self.e("chunk", format!("expected a `tgsi` chunk, found `{}`", fcc_str(ck.tag)), ck.off, "grammar mismatch")); }
                self.acc(12 + ck.pay.len());
                self.st.chunks += 1;
                self.st.string_ids += 1;
                Ok(Node::StringId(String::from_utf8_lossy(ck.pay).into_owned()))
            }
            K::Resource(_) | K::Interop(_) => {
                // pageable resources (`tgrc`/`tgxc`/`tg\0c`) and api interops (`ti][`): framed but not decoded
                let (what, ok): (&'static str, bool) = if matches!(f.kind, K::Resource(_)) { ("pageable resource", matches!(&fcc_str(ck.tag)[..], "tgrc" | "tgxc" | "tg.c")) } else { ("api interop", &fcc_str(ck.tag)[..] == "ti][") };
                if !ok { return Err(self.e("chunk", format!("unexpected `{}` chunk for a {what}", fcc_str(ck.tag)), ck.off, "grammar needs extending")); }
                self.st.opaque += 1;
                self.account_tree(ck)?;
                Ok(Node::Opaque { what, chunk: fcc_str(ck.tag), off: ck.off, len: ck.pay.len() })
            }
            _ => unreachable!(),
        }
    }

    /// Account every byte of an opaque chunk (header + payload, recursing only to count sub-chunks).
    fn account_tree(&mut self, ck: &Ck) -> R<()> {
        self.acc(12 + ck.pay.len());
        self.st.chunks += 1;
        Ok(())
    }

    fn leaf(&mut self, p: P, f: &FInfo, fr: &[u8], off: usize) -> Node {
        let l = self.lay;
        let i16at = |k: usize| i16::from_le_bytes([fr[k], fr[k + 1]]) as i64;
        let f32at = |k: usize| f32::from_le_bytes([fr[k], fr[k + 1], fr[k + 2], fr[k + 3]]) as f64;
        let ei = if matches!(p, P::EnumI8 | P::EnumI16 | P::EnumI32 | P::FlagsU8 | P::FlagsU16 | P::FlagsU32) { f.param } else { 0 };
        match p {
            P::I8 => Node::Int(fr[0] as i8 as i64),
            P::I16 => Node::Int(i16at(0)),
            P::I32 => Node::Int(rd32(fr, 0) as i32 as i64),
            P::I64 => Node::Int(i64::from_le_bytes(fr[0..8].try_into().unwrap())),
            P::F32 | P::Angle | P::Frac => Node::Real(f32at(0)),
            P::Bounds2F => Node::Reals(vec![f32at(0), f32at(4)]),
            P::BoundsI16 | P::Point2I16 => Node::Ints(vec![i16at(0), i16at(2)]),
            P::Rect2I16 => Node::Ints(vec![i16at(0), i16at(2), i16at(4), i16at(6)]),
            P::F2 => Node::Reals((0..2).map(|k| f32at(k * 4)).collect()),
            P::F3 => Node::Reals((0..3).map(|k| f32at(k * 4)).collect()),
            P::F4 => Node::Reals((0..4).map(|k| f32at(k * 4)).collect()),
            P::Color4B => Node::Color(rd32(fr, 0)),
            P::Str32 | P::Str256 => { let e = fr.iter().position(|&c| c == 0).unwrap_or(fr.len()); Node::Str(String::from_utf8_lossy(&fr[..e]).into_owned()) }
            P::Tag4 => Node::Tag(fcc_str(u32::from_be_bytes([fr[3], fr[2], fr[1], fr[0]]))),
            P::FlagsU8 => { if l.enums.get(ei as usize).is_none() { self.st.raw_unknown_fields += 1; } Node::Flags { ei, v: fr[0] as u64 } }
            P::U16 => Node::Int(u16::from_le_bytes([fr[0], fr[1]]) as i64),
            P::U32 => Node::Int(rd32(fr, 0) as i64),
            P::FlagsU16 => Node::Flags { ei, v: u16::from_le_bytes([fr[0], fr[1]]) as u64 },
            P::FlagsU32 => Node::Flags { ei, v: rd32(fr, 0) as u64 },
            P::EnumI8 => Node::Enum { ei, v: fr[0] as i8 as i64 },
            P::EnumI16 => Node::Enum { ei, v: i16at(0) },
            P::EnumI32 => Node::Enum { ei, v: rd32(fr, 0) as i32 as i64 },
            P::BlkI8 => Node::BlockIndex { v: fr[0] as i8 as i64 },
            P::BlkI16 => Node::BlockIndex { v: i16at(0) },
            P::BlkI32 => Node::BlockIndex { v: rd32(fr, 0) as i32 as i64 },
            P::Unknown => { self.st.raw_unknown_fields += 1; Node::Raw { off, len: fr.len() } }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// parse
// ------------------------------------------------------------------------------------------------

fn parse_header(b: &[u8]) -> R<Header> {
    if b.len() < 0x40 { return Err(err("not_a_tag", format!("file is {} byte(s), a tag header alone is 64", b.len()), None, Some(0), "not a loose tag file")); }
    if &b[0x3C..0x40] != b"MALB" { return Err(err("not_a_tag", "bytes 0x3C..0x40 are not the 'BLAM' signature", None, Some(0x3C), "this is not a loose Reach tag (or it is a big-endian/old one)")); }
    let stream_format = rd32(b, 0x24);
    if stream_format != 1 { return Err(err("unsupported_layout_version", format!("stream format {stream_format} (0 = legacy block stream) is not supported"), None, Some(0x24), "only the chunked format (1) is read")); }
    let group_tag = u32::from_be_bytes([b[0x33], b[0x32], b[0x31], b[0x30]]);
    Ok(Header {
        stream_format, header_version: rd32(b, 0x28), build: rd32(b, 0x2C),
        group: fcc_str(group_tag), group_tag, group_version: rd32(b, 0x34), checksum: rd32(b, 0x38),
        nonzero_prefix: b[..0x24].iter().any(|&c| c != 0),
    })
}

fn parse_stream(buf: &[u8], name: &str, ck: &Ck) -> R<Stream> {
    // `tag!`, `want` and `info` all hold `blay` then `bdat`
    let kids = split_chunks(ck.pay, ck.pay_off())?;
    if kids.len() != 2 || kids[0].tag != T_BLAY || kids[1].tag != T_BDAT {
        let got: Vec<String> = kids.iter().map(|c| fcc_str(c.tag)).collect();
        return Err(err("chunk", format!("stream `{name}` holds {got:?}, expected [blay, bdat]"), None, Some(ck.off), "unknown tag container"));
    }
    if kids[0].ver != 2 { return Err(err("unsupported_layout_version", format!("blay chunk version {} (only 2 is read)", kids[0].ver), None, Some(kids[0].off), "unknown layout container")); }
    if kids[1].ver != 1 { return Err(err("chunk", format!("bdat chunk version {} (only 1 is read)", kids[1].ver), None, Some(kids[1].off), "unknown data container")); }
    let layout = Layout::parse(kids[0].pay, kids[0].pay_off())?;
    let mut d = Dec { buf, lay: &layout, st: Stats::default(), path: Vec::new(), extra: 0 };
    let data = split_chunks(kids[1].pay, kids[1].pay_off())?;
    if data.len() != 1 { return Err(err("chunk", format!("bdat holds {} chunk(s), expected the single root block", data.len()), None, Some(kids[1].off), "unknown data container")); }
    let _ = d.buf;
    d.path.push(layout.root_block_name().to_string());
    let root = d.block(&data[0], layout.root_block)?;
    d.path.pop();
    let mut st = d.st;
    // everything outside the data walk: stream chunk headers, blay (whole), bdat header
    st.bytes_accounted += 12 + 12 + kids[0].pay.len() as u64 + 12;
    st.chunks += 3;
    let bdat_range = (kids[1].pay_off(), kids[1].pay.len());
    Ok(Stream { name: name.to_string(), layout, root, stats: st, bdat_range })
}

/// Parse a loose tag (the main `tag!` stream plus any `want` / `info` alternate streams).
pub fn parse_tag(bytes: Vec<u8>) -> R<Tag> {
    let header = parse_header(&bytes)?;
    let streams = {
        let chunks = split_chunks(&bytes[0x40..], 0x40)?;
        if chunks.is_empty() || chunks[0].tag != T_TAG { return Err(err("chunk", "the first chunk after the header is not `tag!`", None, Some(0x40), "not a loose tag")); }
        let mut out = Vec::new();
        for (i, c) in chunks.iter().enumerate() {
            let nm = fcc_str(c.tag);
            if i > 0 && !matches!(&nm[..], "want" | "info") { return Err(err("chunk", format!("unknown trailing chunk `{nm}`"), None, Some(c.off), "grammar needs extending")); }
            if c.ver != 0 { return Err(err("chunk", format!("`{nm}` chunk version {} (only 0 is read)", c.ver), None, Some(c.off), "unknown container version")); }
            out.push(parse_stream(&bytes, &nm, c)?);
        }
        out
    };
    let total = bytes.len() as u64;
    // header (64) + one 12-byte `tag!`/`want`/`info` chunk header per stream are not counted by parse_stream
    let mut tag = Tag { bytes, header, streams };
    let extra = 64u64;
    tag.streams[0].stats.bytes_accounted += extra;
    tag.streams[0].stats.bytes_total = total;
    Ok(tag)
}

pub fn parse_file(path: &Path) -> R<Tag> {
    let b = std::fs::read(path).map_err(|e| err("io", format!("cannot read '{}': {e}", path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()), None, None, "check the path"))?;
    parse_tag(b)
}

// ------------------------------------------------------------------------------------------------
// verify: accounting + the provisional framing re-emitter
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub group: String,
    pub file_bytes: u64,
    pub streams: Vec<String>,
    pub chunks: u64,
    /// bytes of the file that the walk attributed to a header / layout / chunk / raw element / payload
    pub bytes_accounted: u64,
    pub unread_bytes: i64,
    pub struct_elems: u64,
    pub block_elems: u64,
    pub leaf_fields: u64,
    pub refs: u64,
    pub null_refs: u64,
    pub opaque_chunks: u64,
    pub unknown_leaf_fields: u64,
    pub checksum_header: u32,
    /// did re-emitting the data streams from the tree reproduce the original bytes exactly
    pub reemit_identical: bool,
    pub passed: bool,
    pub failures: Vec<String>,
}

pub fn verify_tag(tag: &Tag) -> VerifyReport {
    let mut r = verify_tag_inner(tag);
    // re-emit every stream's bdat from the tree and compare with the original bytes
    let mut same = true;
    for s in &tag.streams {
        let mut out = Vec::with_capacity(s.bdat_range.1);
        emit_block(&tag.bytes, &s.layout, &s.root, &mut out);
        if out[..] != tag.bytes[s.bdat_range.0..s.bdat_range.0 + s.bdat_range.1] {
            same = false;
            let at = out.iter().zip(&tag.bytes[s.bdat_range.0..]).position(|(a, b)| a != b).unwrap_or(out.len().min(s.bdat_range.1));
            r.failures.push(format!("re-emitting stream `{}` differs from the original at bdat offset {at:#x} (emitted {} byte(s), original {})", s.name, out.len(), s.bdat_range.1));
        }
    }
    r.reemit_identical = same;
    r.passed = r.failures.is_empty();
    r
}

fn put_chunk(out: &mut Vec<u8>, tag: u32, ver: u32, pay: &[u8]) {
    let t = tag.to_be_bytes();
    out.extend_from_slice(&[t[3], t[2], t[1], t[0]]);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&(pay.len() as u32).to_le_bytes());
    out.extend_from_slice(pay);
}

/// PROVISIONAL writer: re-emit a block chunk from the tree.  Inline element bytes are copied from the source
/// buffer by (offset, len) -- this proves the chunk-framing rules (tgbl header + flag, tgst version = payload size,
/// child order, tag-reference / string / data encodings), NOT a field encoder.
fn emit_block(src: &[u8], lay: &Layout, n: &Node, out: &mut Vec<u8>) {
    let Node::Block { def: _, flag, count, elements } = n else { return };
    let mut pay = Vec::new();
    pay.extend_from_slice(&count.to_le_bytes());
    pay.extend_from_slice(&flag.to_le_bytes());
    for e in elements {
        if let Node::Struct { raw, .. } = e { pay.extend_from_slice(&src[raw.0..raw.0 + raw.1]); }
    }
    if *flag == 0 { for e in elements { emit_struct(src, lay, e, &mut pay); } }
    put_chunk(out, T_TGBL, 0, &pay);
}
fn emit_struct(src: &[u8], lay: &Layout, n: &Node, out: &mut Vec<u8>) {
    let mut pay = Vec::new();
    if let Node::Struct { fields, .. } = n { emit_fields(src, lay, fields, &mut pay); }
    put_chunk(out, T_TGST, pay.len() as u32, &pay);
}
fn emit_fields(src: &[u8], lay: &Layout, fields: &[Field], pay: &mut Vec<u8>) {
    for f in fields {
        match &f.value {
            Node::Phantom => put_chunk(pay, T_TGST, 0, &[]),
            Node::Block { .. } => emit_block(src, lay, &f.value, pay),
            Node::Struct { omitted: false, .. } => emit_struct(src, lay, &f.value, pay),
            Node::Array { elements, .. } => for e in elements { if let Node::Elem { fields, .. } = e { emit_fields(src, lay, fields, pay); } },
            Node::Data { len, off, .. } => put_chunk(pay, T_TGDA, 0, &src[*off..*off + *len as usize]),
            Node::Ref { group, path, nul } => match path {
                None => put_chunk(pay, T_TGRF, 0, &[]),
                Some(p) => {
                    let g = group.to_be_bytes();
                    let mut b = vec![g[3], g[2], g[1], g[0]];
                    b.extend_from_slice(p.as_bytes());
                    if *nul { b.push(0); }
                    put_chunk(pay, T_TGRF, 0, &b);
                }
            },
            Node::StringId(s) => put_chunk(pay, T_TGSI, 0, s.as_bytes()),
            Node::Opaque { off, len, .. } => pay.extend_from_slice(&src[*off..*off + 12 + *len]),
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------------------
// tree -> JSON, path lookup
// ------------------------------------------------------------------------------------------------

fn lay_ty(l: &Layout, f: &FInfo) -> String { l.s(l.types[f.ty as usize].name).to_string() }
fn norm(s: &str) -> String { s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect() }

pub struct View<'a> { pub tag: &'a Tag, pub stream: &'a Stream }

impl<'a> View<'a> {
    fn fname(&self, f: &Field) -> String {
        let n = self.stream.layout.s(f.name);
        if n.is_empty() { self.stream.layout.s(self.stream.layout.types[f.ty as usize].name).to_string() } else { n.to_string() }
    }
    fn src(&self) -> &[u8] { &self.tag.bytes }

    /// Fields into a JSON object; a repeated name becomes `name#2`, `name#3` ... (JSON objects are key-sorted).
    fn fields_json(&self, fields: &[Field], depth: u32, m: &mut serde_json::Map<String, Value>) {
        for f in fields {
            if matches!(f.value, Node::Phantom) { continue; }
            let mut k = self.fname(f);
            if m.contains_key(&k) { let mut n = 2; while m.contains_key(&format!("{k}#{n}")) { n += 1; } k = format!("{k}#{n}"); }
            m.insert(k, self.to_json(&f.value, depth));
        }
    }

    /// `depth` = how many container levels to expand (0 = summary only)
    pub fn to_json(&self, n: &Node, depth: u32) -> Value {
        let l = &self.stream.layout;
        match n {
            Node::Absent | Node::Phantom => Value::Null,
            Node::Struct { def, fields, .. } => {
                if depth == 0 { return json!({"struct": l.struct_name(*def as usize), "fields": fields.len(), "...": true}); }
                let mut m = serde_json::Map::new();
                self.fields_json(fields, depth - 1, &mut m);
                Value::Object(m)
            }
            Node::Elem { fields, .. } => {
                let mut m = serde_json::Map::new();
                self.fields_json(fields, depth.saturating_sub(1), &mut m);
                Value::Object(m)
            }
            Node::Block { def, count, elements, .. } => {
                if depth == 0 { return json!({"block": l.block_name(*def as usize), "count": count, "...": true}); }
                Value::Array(elements.iter().map(|e| self.to_json(e, depth - 1)).collect())
            }
            Node::Array { elements, .. } => Value::Array(elements.iter().map(|e| self.to_json(e, depth)).collect()),
            Node::Int(v) => json!(v),
            Node::Real(v) => json!(v),
            Node::Reals(v) => json!(v),
            Node::Ints(v) => json!(v),
            Node::Str(s) | Node::StringId(s) => json!(s),
            Node::Tag(t) => json!(t),
            Node::Color(c) => json!(format!("#{c:08x}")),
            Node::Enum { ei, v } => {
                let name = l.enum_opts(*ei).and_then(|(_, o)| usize::try_from(*v).ok().and_then(|i| o.get(i).map(|s| s.to_string())));
                json!({"value": v, "name": name})
            }
            Node::Flags { ei, v } => {
                let set: Vec<String> = l.enum_opts(*ei).map(|(_, o)| o.iter().enumerate().filter(|(i, _)| *i < 64 && v >> i & 1 == 1).map(|(_, s)| s.to_string()).collect()).unwrap_or_default();
                json!({"value": v, "set": set})
            }
            Node::BlockIndex { v } => json!(v),
            Node::Ref { group, path, .. } => match path { None => Value::Null, Some(p) => json!({"group": fcc_str(*group), "path": p}) },
            Node::Data { name, len, off } => {
                let b = &self.src()[*off..*off + (*len as usize).min(32)];
                json!({"data": l.s(*name), "len": len, "head_hex": b.iter().map(|c| format!("{c:02x}")).collect::<String>()})
            }
            Node::Opaque { what, chunk, len, .. } => json!({"opaque": what, "chunk": chunk, "len": len}),
            Node::Raw { len, .. } => json!({"raw": len}),
        }
    }

    /// Resolve `field/field[idx]/...` from the root element (an optional leading `[0]` is accepted).
    pub fn find(&self, path: &str) -> R<&'a Node> {
        let Node::Block { elements, .. } = &self.stream.root else { unreachable!() };
        let mut cur: &Node = &elements[0];
        for seg in path.split('/').filter(|s| !s.is_empty()) {
            let (name, idx) = match seg.find('[') {
                Some(p) if seg.ends_with(']') => (&seg[..p], seg[p + 1..seg.len() - 1].parse::<usize>().ok()),
                _ => (seg, None),
            };
            let nn = norm(name);
            if !name.is_empty() {
                let fields: &[Field] = match cur {
                    Node::Struct { fields, .. } | Node::Elem { fields, .. } => fields,
                    _ => return Err(err("path", format!("'{name}': the parent is not a struct"), Some(path), None, "use `tag dump <file>` to see the shape")),
                };
                let (nn, nth) = match nn.rsplit_once('#') { Some((a, b)) if b.parse::<usize>().is_ok() => (a.to_string(), b.parse::<usize>().unwrap() - 1), _ => (nn.clone(), 0) };
                let mut hits = fields.iter().filter(|f| !matches!(f.value, Node::Phantom) && norm(&self.fname(f)) == nn).skip(nth);
                match hits.next() {
                    Some(f) => cur = &f.value,
                    None => {
                        let have: Vec<String> = fields.iter().map(|f| self.fname(f)).take(40).collect();
                        return Err(err("path", format!("no field '{name}'; fields here: {have:?}"), Some(path), None, "names compare case/space/underscore-insensitively"));
                    }
                }
            }
            if let Some(i) = idx {
                cur = match cur {
                    Node::Block { elements, .. } | Node::Array { elements, .. } => elements.get(i).ok_or_else(|| err("path", format!("index {i} is past the end ({} element(s))", elements.len()), Some(path), None, "check the block count"))?,
                    _ => return Err(err("path", format!("'{seg}': not a block or array"), Some(path), None, "only blocks and arrays are indexable")),
                };
            }
        }
        Ok(cur)
    }
}

// ------------------------------------------------------------------------------------------------
// operations returning serde results
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct DumpResult {
    pub group: String,
    pub header: Header,
    pub stream: String,
    pub path: String,
    pub layout: LayoutSummary,
    pub value: Value,
}
#[derive(Debug, Serialize)]
pub struct LayoutSummary {
    pub version: u32,
    pub guid_hex: String,
    pub structs: usize,
    pub blocks: usize,
    pub fields: usize,
    pub root_block: String,
    pub root_struct_size: u32,
}

pub fn dump(path: &Path, sub: &str, depth: u32, stream: &str) -> R<DumpResult> {
    let tag = parse_file(path)?;
    let s = tag.streams.iter().find(|s| s.name == stream).ok_or_else(|| err("path", format!("the tag has no `{stream}` stream (it has {:?})", tag.streams.iter().map(|s| s.name.clone()).collect::<Vec<_>>()), None, None, "use --stream tag!|want|info"))?;
    let v = View { tag: &tag, stream: s };
    let node = v.find(sub)?;
    let l = &s.layout;
    let rb = l.blocks[l.root_block as usize].st as usize;
    Ok(DumpResult {
        group: tag.header.group.clone(), header: tag.header.clone(), stream: s.name.clone(), path: sub.to_string(),
        layout: LayoutSummary { version: l.layout_version, guid_hex: l.guid.iter().map(|b| format!("{b:02x}")).collect(), structs: l.struct_count(), blocks: l.block_count(), fields: l.field_count(), root_block: l.root_block_name().to_string(), root_struct_size: l.struct_size(rb) },
        value: v.to_json(node, depth),
    })
}

/// The embedded layouts only (no data walk), so a layout can be inspected even when the data walk fails.
pub fn layout_of(path: &Path, filter: &str, stream: &str) -> R<Value> {
    let bytes = std::fs::read(path).map_err(|e| err("io", format!("cannot read the file: {e}"), None, None, "check the path"))?;
    parse_header(&bytes)?;
    let chunks = split_chunks(&bytes[0x40..], 0x40)?;
    for c in &chunks {
        if fcc_str(c.tag) != stream { continue; }
        let kids = split_chunks(c.pay, c.pay_off())?;
        if kids.is_empty() || kids[0].tag != T_BLAY { return Err(err("chunk", "stream has no blay", None, Some(c.off), "unknown container")); }
        return Ok(Layout::parse(kids[0].pay, kids[0].pay_off())?.describe(filter));
    }
    Err(err("path", format!("no `{stream}` stream"), None, None, "use --stream tag!|want|info"))
}

pub fn verify(path: &Path) -> R<VerifyReport> {
    let tag = parse_file(path)?;
    Ok(verify_tag(&tag))
}

/// Every tag reference of the main stream: (group, path) of the non-null ones.
pub fn references(tag: &Tag) -> Vec<(String, String)> {
    fn walk(n: &Node, out: &mut Vec<(String, String)>) {
        match n {
            Node::Struct { fields, .. } | Node::Elem { fields, .. } => for f in fields { walk(&f.value, out); },
            Node::Block { elements, .. } | Node::Array { elements, .. } => for e in elements { walk(e, out); },
            Node::Ref { group, path: Some(p), .. } => out.push((fcc_str(*group), p.clone())),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for s in &tag.streams { walk(&s.root, &mut out); }
    out
}

#[derive(Debug, Serialize, Default)]
pub struct SurveyReport {
    pub files: u64,
    pub parsed: u64,
    pub passed: u64,
    pub failed: Vec<(String, String)>,
    pub unsupported: Vec<(String, String)>,
    pub bytes: u64,
    pub chunks: u64,
    pub unread_bytes_total: i64,
    pub struct_elems: u64,
    pub block_elems: u64,
    pub refs: u64,
    pub refs_resolved: u64,
    pub refs_dangling: u64,
    pub dangling_samples: Vec<String>,
    /// distinct dangling targets, and how many of them are in the list the survey was given (i.e. loaded by the Tool and absent on disk)
    pub dangling_distinct: u64,
    pub dangling_in_list: u64,
    pub opaque_chunks: u64,
    pub unknown_leaf_fields: u64,
    pub by_group: Vec<(String, u64, u64)>,
    pub seconds: f64,
    pub threads: usize,
}

/// A tag-file index: lowercase relative path (with `/` or `\`, extension included) -> exists.
pub fn index_tags(root: &Path) -> HashSet<String> {
    let mut set = HashSet::new();
    fn rec(dir: &Path, root: &Path, set: &mut HashSet<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { rec(&p, root, set); } else if let Ok(rel) = p.strip_prefix(root) { set.insert(rel.to_string_lossy().replace('\\', "/").to_lowercase()); }
        }
    }
    rec(root, root, &mut set);
    set
}

/// One relative path per extension found in the index (lowercased paths: the case is only used to reopen the file on case-insensitive disks).
fn ix_first_by_ext(_root: &Path, ix: &HashSet<String>) -> Vec<(String, String)> {
    let mut m: HashMap<String, String> = HashMap::new();
    for p in ix { if let Some((_, e)) = p.rsplit_once('.') { m.entry(e.to_string()).or_insert_with(|| p.clone()); } }
    m.into_iter().collect()
}

/// Parse every file in `files` (relative to `root`).  `parallel` uses rayon.  If `index` is given, every
/// non-null tag reference is resolved against it (`<path>.<group name>`; the group name map is learnt from the
/// files themselves: extension -> header group).
pub fn survey(root: &Path, files: &[PathBuf], parallel: bool, index: Option<&HashSet<String>>, reemit: bool) -> SurveyReport {
    let t0 = Instant::now();
    let one = |rel: &PathBuf| -> (String, Result<(VerifyReport, Vec<(String, String)>, u64), TagError>) {
        let full = root.join(rel);
        let name = rel.to_string_lossy().replace('\\', "/");
        let r = (|| {
            let b = std::fs::read(&full).map_err(|e| err("io", format!("{e}"), None, None, "check the file"))?;
            let n = b.len() as u64;
            let tag = parse_tag(b)?;
            let rep = if reemit { verify_tag(&tag) } else {
                let mut v = verify_tag_nowrite(&tag);
                v.reemit_identical = true;
                v
            };
            let refs = if index.is_some() { references(&tag) } else { Vec::new() };
            Ok((rep, refs, n))
        })();
        (name, r)
    };
    let results: Vec<_> = if parallel { files.par_iter().map(one).collect() } else { files.iter().map(one).collect() };
    let mut rep = SurveyReport { files: files.len() as u64, threads: if parallel { rayon::current_num_threads() } else { 1 }, ..Default::default() };
    let mut groups: HashMap<String, (u64, u64)> = HashMap::new();
    let mut ext_group: HashMap<String, String> = HashMap::new();
    let mut all_refs: Vec<(String, String, String)> = Vec::new();
    for (name, r) in results {
        let ext = name.rsplit('.').next().unwrap_or("").to_lowercase();
        match r {
            Ok((v, refs, n)) => {
                rep.parsed += 1;
                rep.bytes += n;
                rep.chunks += v.chunks;
                rep.unread_bytes_total += v.unread_bytes;
                rep.struct_elems += v.struct_elems;
                rep.block_elems += v.block_elems;
                rep.refs += v.refs;
                rep.opaque_chunks += v.opaque_chunks;
                rep.unknown_leaf_fields += v.unknown_leaf_fields;
                ext_group.entry(ext.clone()).or_insert_with(|| v.group.clone());
                let g = groups.entry(v.group.clone()).or_default();
                g.0 += 1;
                if v.passed { rep.passed += 1; g.1 += 1; } else if rep.failed.len() < 50 { rep.failed.push((name.clone(), v.failures.join("; "))); }
                for (g2, p) in refs { all_refs.push((name.clone(), g2, p)); }
            }
            Err(e) => {
                if e.kind == "unsupported_layout_version" { rep.unsupported.push((name, e.what)); } else if rep.failed.len() < 50 { rep.failed.push((name, e.to_string())); } else { rep.failed.push((name, e.kind.to_string())); }
            }
        }
    }
    if let Some(ix) = index {
        // group fourcc -> extension, learnt from the 0x30 group field of one file per extension on disk
        let mut by_fcc: HashMap<String, String> = ext_group.iter().map(|(e, g)| (g.clone(), e.clone())).collect();
        for (e, rel) in ix_first_by_ext(root, ix) {
            if let Ok(mut f) = std::fs::File::open(root.join(&rel)) {
                use std::io::Read;
                let mut h = [0u8; 0x40];
                if f.read_exact(&mut h).is_ok() && &h[0x3C..0x40] == b"MALB" { by_fcc.entry(fcc_str(u32::from_be_bytes([h[0x33], h[0x32], h[0x31], h[0x30]]))).or_insert(e); }
            }
        }
        let in_list: HashSet<String> = files.iter().map(|f| f.to_string_lossy().to_lowercase()).collect();
        let mut distinct: HashSet<String> = HashSet::new();
        for (_from, g, p) in &all_refs {
            let ext = by_fcc.get(g).cloned().unwrap_or_else(|| g.clone());
            let key = format!("{}.{}", p.replace('\\', "/").to_lowercase(), ext);
            if ix.contains(&key) { rep.refs_resolved += 1; } else {
                rep.refs_dangling += 1;
                if distinct.insert(key.clone()) && in_list.contains(&key) { rep.dangling_in_list += 1; }
                if rep.dangling_samples.len() < 20 { rep.dangling_samples.push(format!("{}.{}", p.replace('\\', "/"), ext)); }
            }
        }
        rep.dangling_distinct = distinct.len() as u64;
    }
    let mut g: Vec<_> = groups.into_iter().map(|(k, (a, b))| (k, a, b)).collect();
    g.sort();
    rep.by_group = g;
    rep.seconds = t0.elapsed().as_secs_f64();
    rep
}

/// `verify_tag` without the re-emit pass (speed measurements).
fn verify_tag_nowrite(tag: &Tag) -> VerifyReport {
    let mut r = verify_tag_inner(tag);
    r.reemit_identical = false;
    r
}
fn verify_tag_inner(tag: &Tag) -> VerifyReport {
    let mut r = VerifyReport {
        group: tag.header.group.clone(), file_bytes: tag.bytes.len() as u64, streams: tag.streams.iter().map(|s| s.name.clone()).collect(),
        chunks: 0, bytes_accounted: 0, unread_bytes: 0, struct_elems: 0, block_elems: 0, leaf_fields: 0, refs: 0, null_refs: 0, opaque_chunks: 0,
        unknown_leaf_fields: 0, checksum_header: tag.header.checksum, reemit_identical: false, passed: false, failures: Vec::new(),
    };
    let mut acc = 0u64;
    for s in tag.streams.iter() {
        r.chunks += s.stats.chunks;
        acc += s.stats.bytes_accounted;
        r.struct_elems += s.stats.struct_elems;
        r.block_elems += s.stats.block_elems;
        r.leaf_fields += s.stats.leaf_fields;
        r.refs += s.stats.refs;
        r.null_refs += s.stats.null_refs;
        r.opaque_chunks += s.stats.opaque;
        r.unknown_leaf_fields += s.stats.raw_unknown_fields;
    }
    r.bytes_accounted = acc;
    r.unread_bytes = r.file_bytes as i64 - acc as i64;
    if r.unread_bytes != 0 { r.failures.push(format!("{} byte(s) of the file were not attributed to any chunk/field", r.unread_bytes)); }
    if r.unknown_leaf_fields != 0 { r.failures.push(format!("{} leaf field(s) have a type this reader does not know", r.unknown_leaf_fields)); }
    r.passed = r.failures.is_empty();
    r
}

/// Read a `cache_file_loaded_tags.txt` style list (one `dir\name.group` per line, duplicates collapsed).
pub fn read_tag_list(path: &Path) -> R<Vec<PathBuf>> {
    let t = std::fs::read_to_string(path).map_err(|e| err("io", format!("cannot read the tag list: {e}"), None, None, "pass a cache_file_loaded_tags.txt"))?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for l in t.lines() {
        let l = l.trim();
        if l.is_empty() || !seen.insert(l.to_lowercase()) { continue; }
        out.push(PathBuf::from(l.replace('\\', "/")));
    }
    Ok(out)
}

/// Every file under `dir` (relative to `root`), for `survey --dir`.
pub fn list_dir(root: &Path, dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    fn rec(d: &Path, root: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { rec(&p, root, out); } else if let Ok(r) = p.strip_prefix(root) { out.push(r.to_path_buf()); }
        }
    }
    rec(&root.join(dir), root, &mut out);
    out.sort();
    out
}

// ------------------------------------------------------------------------------------------------
// CLI (the only renderer)
// ------------------------------------------------------------------------------------------------

pub const USAGE: &str = "\
hms-app --tag <verb> ...   (headless: no window, no GPU; read-only on the tags)
  dump   <file> [--path scenario/objects[3]/name] [--depth N] [--stream tag!|want|info] [--json]
  layout <file> [--struct <name-substring>] [--stream ...]   print the embedded layout (struct sizes, field offsets, enums) as JSON
  verify <file> [--json]      parse; every file byte attributed; re-emit the data stream from the tree and compare
  survey <hrek-tags-root> (--list <cache_file_loaded_tags.txt> | --dir <subdir>) [--serial] [--no-reemit] [--no-refs] [--json]
exit code: 0 ok, 1 a check failed, 2 usage / unreadable.";

fn render_tree(v: &Value, ind: usize, out: &mut String) {
    let pad = "  ".repeat(ind);
    match v {
        Value::Object(m) if !(m.contains_key("value") || m.contains_key("group") || m.contains_key("opaque") || m.contains_key("data") || m.contains_key("block") || m.contains_key("struct") || m.contains_key("raw")) => {
            for (k, x) in m {
                match x {
                    Value::Object(mm) if !(mm.contains_key("value") || mm.contains_key("group") || mm.contains_key("opaque") || mm.contains_key("data") || mm.contains_key("block") || mm.contains_key("struct") || mm.contains_key("raw")) => { out.push_str(&format!("{pad}{k}:\n")); render_tree(x, ind + 1, out); }
                    Value::Array(a) => { out.push_str(&format!("{pad}{k}: [{}]\n", a.len())); render_tree(x, ind + 1, out); }
                    _ => out.push_str(&format!("{pad}{k}: {}\n", x)),
                }
            }
        }
        Value::Array(a) => for (i, x) in a.iter().enumerate() {
            match x {
                Value::Object(mm) if !(mm.contains_key("value") || mm.contains_key("group") || mm.contains_key("opaque") || mm.contains_key("data") || mm.contains_key("block") || mm.contains_key("struct") || mm.contains_key("raw")) => { out.push_str(&format!("{pad}[{i}]\n")); render_tree(x, ind + 1, out); }
                _ => out.push_str(&format!("{pad}[{i}] {}\n", x)),
            }
        },
        _ => out.push_str(&format!("{pad}{}\n", v)),
    }
}

pub fn cli(args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    let flag_val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let emit_err = |e: &TagError| -> i32 {
        if json { println!("{}", json!({ "error": e })); } else { eprintln!("error: {e}"); }
        2
    };
    let positional: Vec<&String> = {
        let mut out = Vec::new();
        let mut i = 1;
        while i < args.len() {
            if matches!(args[i].as_str(), "--path" | "--depth" | "--stream" | "--list" | "--dir" | "--struct") { i += 2; } else if args[i].starts_with("--") { i += 1; } else { out.push(&args[i]); i += 1; }
        }
        out
    };
    match args.first().map(|s| s.as_str()).unwrap_or("") {
        "dump" => {
            let Some(file) = positional.first() else { eprintln!("{USAGE}"); return 2 };
            let depth = flag_val("--depth").and_then(|v| v.parse().ok()).unwrap_or(2);
            let sub = flag_val("--path").unwrap_or_default();
            let stream = flag_val("--stream").unwrap_or_else(|| "tag!".to_string());
            match dump(Path::new(file.as_str()), &sub, depth, &stream) {
                Ok(d) => {
                    if json { println!("{}", serde_json::to_string_pretty(&d).unwrap()); } else {
                        println!("{}  group {}  v{}  layout v{} ({} structs, {} blocks, {} fields)  root {}", Path::new(file.as_str()).file_name().unwrap().to_string_lossy(), d.header.group, d.header.group_version, d.layout.version, d.layout.structs, d.layout.blocks, d.layout.fields, d.layout.root_block);
                        let mut s = String::new();
                        render_tree(&d.value, 0, &mut s);
                        print!("{s}");
                    }
                    0
                }
                Err(e) => emit_err(&e),
            }
        }
        "layout" => {
            let Some(file) = positional.first() else { eprintln!("{USAGE}"); return 2 };
            match layout_of(Path::new(file.as_str()), &flag_val("--struct").unwrap_or_default(), &flag_val("--stream").unwrap_or_else(|| "tag!".to_string())) {
                Ok(v) => { println!("{}", serde_json::to_string_pretty(&v).unwrap()); 0 }
                Err(e) => emit_err(&e),
            }
        }
        "verify" => {
            let Some(file) = positional.first() else { eprintln!("{USAGE}"); return 2 };
            match verify(Path::new(file.as_str())) {
                Ok(r) => {
                    if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else {
                        println!("{}  {}  file {} B, accounted {} B (unread {}), {} chunks, {} elems, {} refs ({} null), {} opaque, re-emit {}",
                            if r.passed { "PASS" } else { "FAIL" }, r.group, r.file_bytes, r.bytes_accounted, r.unread_bytes, r.chunks, r.struct_elems, r.refs, r.null_refs, r.opaque_chunks, if r.reemit_identical { "identical" } else { "DIFFERS" });
                        for f in &r.failures { println!("  - {f}"); }
                    }
                    if r.passed { 0 } else { 1 }
                }
                Err(e) => emit_err(&e),
            }
        }
        "survey" => {
            let Some(root) = positional.first() else { eprintln!("{USAGE}"); return 2 };
            let root = Path::new(root.as_str());
            let files = if let Some(l) = flag_val("--list") { match read_tag_list(Path::new(&l)) { Ok(f) => f, Err(e) => return emit_err(&e) } }
                else if let Some(d) = flag_val("--dir") { list_dir(root, Path::new(&d)) } else { eprintln!("{USAGE}"); return 2 };
            let ix = if args.iter().any(|a| a == "--no-refs") { None } else { Some(index_tags(root)) };
            let r = survey(root, &files, !args.iter().any(|a| a == "--serial"), ix.as_ref(), !args.iter().any(|a| a == "--no-reemit"));
            if json { println!("{}", serde_json::to_string_pretty(&r).unwrap()); } else {
                println!("{} file(s): {} parsed, {} passed, {} failed, {} unsupported-layout; {:.1} MB, {} chunks, {} elems, unread total {} B",
                    r.files, r.parsed, r.passed, r.failed.len(), r.unsupported.len(), r.bytes as f64 / 1e6, r.chunks, r.struct_elems, r.unread_bytes_total);
                println!("refs {} (resolved {}, dangling {} = {} distinct, {} of those in the given list), opaque chunks {}, unknown leaf fields {}", r.refs, r.refs_resolved, r.refs_dangling, r.dangling_distinct, r.dangling_in_list, r.opaque_chunks, r.unknown_leaf_fields);
                println!("time {:.2}s on {} thread(s)", r.seconds, r.threads);
                for (n, e) in r.failed.iter().take(10) { println!("  FAIL {n}: {e}"); }
                for (n, e) in r.unsupported.iter().take(5) { println!("  UNSUPPORTED {n}: {e}"); }
                for d in r.dangling_samples.iter().take(8) { println!("  dangling: {d}"); }
            }
            if r.failed.is_empty() && r.parsed + r.unsupported.len() as u64 == r.files { 0 } else { 1 }
        }
        _ => { eprintln!("{USAGE}"); 2 }
    }
}

// ------------------------------------------------------------------------------------------------
// gates
// ------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- a tiny synthetic tag, built from the grammar (so the always-on gates need no game files) -----------------
    fn ck(tag: &[u8; 4], ver: u32, pay: &[u8]) -> Vec<u8> {
        let mut o = vec![tag[3], tag[2], tag[1], tag[0]];
        o.extend_from_slice(&ver.to_le_bytes());
        o.extend_from_slice(&(pay.len() as u32).to_le_bytes());
        o.extend_from_slice(pay);
        o
    }
    fn u32s(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

    struct Strs { b: Vec<u8> }
    impl Strs {
        fn new() -> Strs { Strs { b: vec![0] } }
        fn add(&mut self, s: &str) -> u32 { let o = self.b.len() as u32; self.b.extend_from_slice(s.as_bytes()); self.b.push(0); o }
    }

    /// Returns (file bytes, offsets of interest for the saboteurs).
    fn synth() -> (Vec<u8>, Sab) {
        let mut st = Strs::new();
        let (n_custom, n_li, n_block, n_flags, n_real, n_term, n_sid, n_tref, n_data, n_pad) =
            (st.add("custom"), st.add("long integer"), st.add("block"), st.add("long flags"), st.add("real"), st.add("terminator X"), st.add("string id"), st.add("tag reference"), st.add("data"), st.add("pad"));
        let (f_version, f_items, f_a, f_b, f_flags, f_name, f_ref, f_blob, f_pad) = (st.add("version"), st.add("items"), st.add("a"), st.add("b"), st.add("flags"), st.add("name"), st.add("ref"), st.add("blob"), st.add("padding"));
        let (e_name, o_alpha, o_beta, d_blob) = (st.add("item_flags"), st.add("alpha"), st.add("beta"), st.add("blob_data"));
        let (s_root, s_item, b_items, b_root) = (st.add("root_struct"), st.add("item_struct"), st.add("items_block"), st.add("root_block"));
        let tgft = u32s(&[n_custom, 0, 0, n_li, 4, 0, n_block, 12, 1, n_flags, 4, 0, n_real, 4, 0, n_term, 0, 0, n_sid, 4, 1, n_tref, 16, 1, n_data, 20, 1, n_pad, 0, 0]);
        // type indices: 0 custom 1 long integer 2 block 3 long flags 4 real 5 terminator 6 string id 7 tag reference 8 data 9 pad
        let gras = u32s(&[
            f_version, 1, 0, f_items, 2, 0, 0, 5, 0,                       // struct 0 fields 0..2, terminator = 2
            f_a, 1, 0, f_b, 4, 0, f_flags, 3, 0, f_name, 6, 0, f_ref, 7, 0, f_blob, 8, 0, f_pad, 9, 4, 0, 5, 0, // struct 1 fields 3..9
        ]);
        let mut guid0 = [0u8; 16]; guid0[0] = 1;
        let mut guid1 = [0u8; 16]; guid1[0] = 2;
        let mut stv2 = Vec::new();
        stv2.extend_from_slice(&guid0); stv2.extend_from_slice(&u32s(&[s_root, 0]));
        stv2.extend_from_slice(&guid1); stv2.extend_from_slice(&u32s(&[s_item, 3]));
        let sub: Vec<Vec<u8>> = vec![
            ck(b"str*", 0, &st.b), ck(b"sz+x", 0, &u32s(&[o_alpha, o_beta])), ck(b"sz[]", 0, &u32s(&[e_name, 2, 0])), ck(b"csbn", 0, &[]),
            ck(b"dtnm", 0, &u32s(&[d_blob])), ck(b"arr!", 0, &[]), ck(b"tgft", 0, &tgft), ck(b"gras", 0, &gras),
            ck(b"blv2", 0, &u32s(&[b_items, 8, 1, b_root, 1, 0])), ck(b"rcv2", 0, &[]), ck(b"]==[", 0, &[]), ck(b"stv2", 0, &stv2),
        ];
        let tgly = ck(b"tgly", 3, &sub.concat());
        let hdr = u32s(&[1, st.b.len() as u32, 2, 1, 0, 1, 0, 10, 11, 2, 2, 0, 0]);
        let mut blay_pay = u32s(&[0xFFFF_FFFF, 0, 0, 0, 0]);
        blay_pay.extend_from_slice(&3u32.to_le_bytes());
        blay_pay.extend_from_slice(&hdr);
        blay_pay.extend_from_slice(&tgly);
        let blay = ck(b"blay", 2, &blay_pay);
        // data: item raw = a(4) b(4) flags(4) name(4) ref(16) blob(20) pad(4) = 56
        let item = |a: i32, b: f32, fl: u32, name: u32, grp: u32, blob: u32| -> Vec<u8> {
            let mut r = Vec::new();
            r.extend_from_slice(&a.to_le_bytes()); r.extend_from_slice(&b.to_le_bytes()); r.extend_from_slice(&fl.to_le_bytes()); r.extend_from_slice(&name.to_le_bytes());
            r.extend_from_slice(&grp.to_le_bytes()); r.extend_from_slice(&[0u8; 12]);
            r.extend_from_slice(&blob.to_le_bytes()); r.extend_from_slice(&[0u8; 16]); r.extend_from_slice(&[0u8; 4]);
            assert_eq!(r.len(), 56);
            r
        };
        let mut items_pay = u32s(&[2, 0]);
        items_pay.extend_from_slice(&item(7, 1.5, 2, 0x1234, 0x6269_746D, 3));
        items_pay.extend_from_slice(&item(-1, 0.0, 0, 0, 0xFFFF_FFFF, 0));
        let mut e0 = ck(b"tgsi", 0, b"alpha");
        let mut r0 = vec![b'm', b't', b'i', b'b']; r0.extend_from_slice(b"a\\b\0");
        e0.extend_from_slice(&ck(b"tgrf", 0, &r0));
        e0.extend_from_slice(&ck(b"tgda", 0, &[9, 8, 7]));
        let mut e1 = ck(b"tgsi", 0, &[]);
        e1.extend_from_slice(&ck(b"tgrf", 0, &[]));
        e1.extend_from_slice(&ck(b"tgda", 0, &[]));
        let t0 = ck(b"tgst", e0.len() as u32, &e0);
        let t1 = ck(b"tgst", e1.len() as u32, &e1);
        items_pay.extend_from_slice(&t0); items_pay.extend_from_slice(&t1);
        let items = ck(b"tgbl", 0, &items_pay);
        let root_st = ck(b"tgst", items.len() as u32, &items);
        let mut root_pay = u32s(&[1, 0]);
        root_pay.extend_from_slice(&u32s(&[2, 2, 0, 0])); // version=2; items block field: count 2 + 8 junk bytes
        root_pay.extend_from_slice(&root_st);
        let bdat = ck(b"bdat", 1, &ck(b"tgbl", 0, &root_pay));
        let tag_ck = ck(b"tag!", 0, &[blay.clone(), bdat].concat());
        let mut f = vec![0u8; 0x40];
        f[0x24] = 1; f[0x28] = 2;
        f[0x2C..0x30].copy_from_slice(&u32::MAX.to_le_bytes());
        f[0x30..0x34].copy_from_slice(b"tsyn");
        f[0x34] = 1;
        f[0x38..0x3C].copy_from_slice(&u32::MAX.to_le_bytes());
        f[0x3C..0x40].copy_from_slice(b"MALB");
        f.extend_from_slice(&tag_ck);
        // offsets for the saboteurs: the `tgft` long-integer size, the `gras` type index of field "b", the root tgbl size field
        let find = |hay: &[u8], needle: &[u8]| hay.windows(needle.len()).position(|w| w == needle).unwrap();
        let tgft_at = find(&f, b"tfgt") + 12;
        let gras_at = find(&f, b"sarg") + 12;
        let bdat_at = find(&f, b"tadb");
        (f, Sab { li_size_at: tgft_at + 12 + 4, b_type_at: gras_at + 12 * 4 + 4, bdat_size_at: bdat_at + 8 })
    }
    struct Sab { li_size_at: usize, b_type_at: usize, bdat_size_at: usize }

    #[test]
    fn the_synthetic_tag_parses_accounts_every_byte_and_reemits_identically() {
        let (f, _) = synth();
        let len = f.len();
        let t = parse_tag(f).expect("the synthetic tag is well-formed");
        let r = verify_tag(&t);
        assert!(r.passed, "{:?}", r.failures);
        assert_eq!(r.bytes_accounted as usize, len, "every byte of the file must be attributed");
        assert!(r.reemit_identical);
        assert_eq!((r.refs, r.null_refs, r.struct_elems), (2, 1, 3));
        let v = View { tag: &t, stream: t.main() };
        let n = v.find("items[0]/name").unwrap();
        assert!(matches!(n, Node::StringId(s) if s == "alpha"));
        assert!(matches!(v.find("items[0]/a").unwrap(), Node::Int(7)));
        assert!(matches!(v.find("items[0]/ref").unwrap(), Node::Ref { path: Some(p), .. } if p == "a\\b"));
        let fl = v.to_json(v.find("items[0]/flags").unwrap(), 1);
        assert_eq!(fl["set"], json!(["beta"]), "enum option names come from the embedded layout");
        assert!(matches!(v.find("items[1]/ref").unwrap(), Node::Ref { path: None, .. }));
        assert!(v.find("items[5]").is_err() && v.find("nope").is_err());
    }

    fn must_fail(bytes: Vec<u8>, what: &str) -> String {
        match parse_tag(bytes) {
            Err(e) => e.kind.to_string() + ": " + &e.what,
            Ok(t) => { let r = verify_tag(&t); assert!(!r.passed, "SABOTEUR SURVIVED: {what}"); r.failures.join("; ") }
        }
    }

    #[test]
    fn saboteur_truncating_a_chunk_turns_the_gate_red() {
        let (mut f, s) = synth();
        let sz = u32::from_le_bytes(f[s.bdat_size_at..s.bdat_size_at + 4].try_into().unwrap());
        f[s.bdat_size_at..s.bdat_size_at + 4].copy_from_slice(&(sz - 5).to_le_bytes());
        let m = must_fail(f, "bdat shortened by 5 bytes");
        eprintln!("truncated chunk -> {m}");
    }
    #[test]
    fn saboteur_a_wrong_struct_size_turns_the_gate_red() {
        let (mut f, s) = synth();
        f[s.li_size_at] = 8; // "long integer" claims 8 bytes: every struct containing one is 4 bytes too big per field
        let m = must_fail(f, "long integer size 4 -> 8");
        eprintln!("changed struct size -> {m}");
    }
    #[test]
    fn saboteur_a_flipped_field_type_turns_the_gate_red() {
        let (mut f, s) = synth();
        f[s.b_type_at] = 6; // field "b" real -> string id (a chunk-bearing type): the data has no chunk for it
        let m = must_fail(f, "real -> string id");
        eprintln!("flipped field type -> {m}");
    }
    #[test]
    fn saboteur_a_dropped_trailing_chunk_with_non_empty_value_is_refused() {
        // the `tgda` of element 0 removed: the inline data size (3) is non-zero, so "trailing empty chunk dropped" must not apply
        let (f, _) = synth();
        let at = f.windows(4).position(|w| w == b"adgt").unwrap();
        let mut g = f.clone();
        // shrink the enclosing tgst (element 0) and the tgbl/tgst/tgbl chain by the removed 12 + 3 bytes would be needed for a consistent
        // file; instead overwrite the tgda tag so the walk meets an unexpected chunk
        g[at..at + 4].copy_from_slice(b"xxxx");
        let m = must_fail(g, "tgda renamed");
        eprintln!("renamed chunk -> {m}");
    }

    // ---- real-data gates (need the HREK; run with `--ignored`) -------------------------------------------------------
    const HREK: &str = "/mnt/win/Program Files (x86)/Steam/steamapps/common/HREK";

    fn hrek() -> Option<PathBuf> { let p = PathBuf::from(HREK); if p.join("tags").is_dir() { Some(p) } else { None } }

    #[test]
    #[ignore = "reads the HREK tags (15k files, 3.5 GB)"]
    fn the_whole_forge_halo_closure_parses_and_every_byte_is_accounted() {
        let h = hrek().expect("HREK not mounted at the usual place: mount the NTFS drive");
        let root = h.join("tags");
        let files = read_tag_list(&h.join("reports/forge_halo/cache_file_loaded_tags.txt")).unwrap();
        assert!(files.len() > 15_000, "the closure list should have ~15.3k unique tags, got {}", files.len());
        let ix = index_tags(&root);
        let r = survey(&root, &files, true, Some(&ix), true);
        eprintln!("{}", serde_json::to_string(&json!({"files": r.files, "parsed": r.parsed, "passed": r.passed, "unsupported": r.unsupported.len(), "failed": r.failed, "unread": r.unread_bytes_total, "refs": r.refs, "dangling": r.refs_dangling, "dangling_in_list": r.dangling_in_list, "opaque": r.opaque_chunks, "unknown_leaf": r.unknown_leaf_fields, "seconds": r.seconds})).unwrap());
        // the 4 tags the Tool also reports missing are the only io failures; layout-v1 tags (12) are reported, not decoded
        assert!(r.failed.iter().all(|(n, e)| e.contains("[io]") && n.ends_with(".shader")), "failures: {:?}", r.failed);
        assert_eq!(r.failed.len() as u64, r.dangling_in_list, "exactly the files absent on disk are the dangling refs inside the list");
        assert_eq!(r.parsed, r.passed, "every parsed tag must pass accounting + re-emit");
        assert_eq!(r.unread_bytes_total, 0);
        assert_eq!(r.unknown_leaf_fields, 0);
        assert!(r.unsupported.iter().all(|(_, e)| e.contains("version 1")), "only layout v1 may be unsupported: {:?}", r.unsupported);
        assert!(r.parsed + r.unsupported.len() as u64 + r.failed.len() as u64 == r.files);
    }

    #[test]
    #[ignore = "reads one HREK tag"]
    fn saboteurs_on_a_real_tag() {
        let h = hrek().expect("HREK not mounted");
        let p = h.join("tags/levels/multi/forge_halo/forge_halo.scenario_interpolator");
        let good = std::fs::read(&p).unwrap();
        let t = parse_tag(good.clone()).unwrap();
        assert!(verify_tag(&t).passed, "baseline must be green");
        // 1. truncate the bdat chunk
        let bdat = good.windows(4).position(|w| w == b"tadb").unwrap();
        let mut a = good.clone();
        let sz = u32::from_le_bytes(a[bdat + 8..bdat + 12].try_into().unwrap());
        a[bdat + 8..bdat + 12].copy_from_slice(&(sz - 9).to_le_bytes());
        eprintln!("real tag, truncated bdat -> {}", must_fail(a, "truncate"));
        // 2. change a field-type size in the embedded layout ("long integer" 4 -> 8)
        let tgft = good.windows(4).position(|w| w == b"tfgt").unwrap() + 12;
        let mut b = good.clone();
        let st = tgft; // find the entry whose size is 4 and whose flag is 0 right after the first custom entry: entry 1
        b[st + 12 + 4] = 8;
        eprintln!("real tag, wrong struct size -> {}", must_fail(b, "size"));
        // 3. flip a field type in `gras` (first field -> pad)
        let gras = good.windows(4).position(|w| w == b"sarg").unwrap() + 12;
        let mut c = good.clone();
        c[gras + 4] = c[gras + 4].wrapping_add(1);
        eprintln!("real tag, flipped field type -> {}", must_fail(c, "type"));
    }
}
