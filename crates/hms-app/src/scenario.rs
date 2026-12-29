//! #scn-s0  READ-ONLY typed access to the `scnr` (scenario) tag of a Halo: Reach MCC cache `.map`.
//!
//! Stage S0 of research/new-maps/11-scenario-mode-design.md. The container, tag index and tag-name
//! resolution come from `cachewrite::Layout`; the field layouts come from `scenario_schema.json`, generated
//! by `research/new-maps/scn_schema_gen.py` from (a) our `reverseme tagdefs reach_tag_test.exe scnr` dump
//! (cache-form root struct, exact offsets) and (b) the layout embedded in a loose `.scenario` tag (the
//! element structs the Tool reports as runtime-defined; cache stride == disk stride). Nothing here writes.
//!
//! Library rules (same as cachewrite / tagfile): plain functions returning serde values, structured
//! actionable errors (`CacheError`), nothing prints except the CLI renderer at the bottom.
//!
//! Value model (mirrors `hms-app --tag dump` so the two readers can be compared field for field):
//!   integers / block indices -> number; real, angle -> number (f32 widened); vectors -> arrays;
//!   enum -> {value, name}; flags -> {value, set}; string / string id -> string; tag reference ->
//!   {group, path} or null; data -> {len}; colour -> "#aarrggbb"; nested struct -> object; block -> array
//!   of element objects (or {block, count} once the depth budget is spent).

use crate::cachewrite::{open_map, CacheError, Layout};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

type R<T> = Result<T, CacheError>;

const SCHEMA_JSON: &str = include_str!("scenario_schema.json");

fn err(kind: &'static str, what: impl Into<String>, field: Option<&str>, offset: Option<u64>, hint: impl Into<String>) -> CacheError {
    CacheError { kind, what: what.into(), field: field.map(|s| s.to_string()), offset, hint: hint.into() }
}

// ------------------------------------------------------------------------------------------------
// schema
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Fld {
    pub n: String,
    pub o: u32,
    pub s: u32,
    pub t: String,
    #[serde(default)]
    pub opt: Vec<String>,
    #[serde(default)]
    pub c: u32,
    #[serde(default)]
    pub b: String,
    #[serde(default)]
    pub max: i64,
}
#[derive(Debug, Clone, Deserialize)]
pub struct StructDef { pub size: u32, pub fields: Vec<Fld> }
#[derive(Debug, Clone, Deserialize)]
pub struct BlockDef {
    pub name: String,
    pub off: u32,
    pub max: i64,
    pub elem: String,
    pub elem_size: u32,
    pub kind: String,
    pub cls: String,
    #[serde(default)]
    pub recompute: String,
}
#[derive(Debug, Clone, Deserialize)]
pub struct Schema {
    pub root_size: u32,
    pub root: Vec<Fld>,
    pub blocks: Vec<BlockDef>,
    pub structs: HashMap<String, StructDef>,
}
impl Schema {
    pub fn parse(json: &str) -> Schema { serde_json::from_str(json).expect("scenario_schema.json is generated and valid") }
    pub fn builtin() -> &'static Schema {
        static S: OnceLock<Schema> = OnceLock::new();
        S.get_or_init(|| Schema::parse(SCHEMA_JSON))
    }
    pub fn block(&self, name: &str) -> Option<&BlockDef> { self.blocks.iter().find(|b| b.name.eq_ignore_ascii_case(name)) }
}

// ------------------------------------------------------------------------------------------------
// the reader
// ------------------------------------------------------------------------------------------------

pub struct Scn<'a> {
    d: &'a [u8],
    layout: Layout,
    schema: &'a Schema,
    /// file offset of the scnr root struct
    pub root: u64,
    pub tag_index: usize,
    pub tag_name: String,
    sid_idx: u64,
    sid_blob: u64,
    sid_count: u32,
    sid_blob_len: u32,
    sid_ns: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockRow {
    pub name: String,
    pub root_offset: String,
    pub count: i64,
    pub max: i64,
    pub elem_size: u32,
    /// count * elem_size
    pub bytes: u64,
    pub kind: String,
    pub edit_class: String,
    pub array_file_offset: Option<String>,
    pub tag_buffer: Option<usize>,
    pub ok: bool,
    pub problem: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Extent { pub start: u64, pub end: u64, pub what: String }

#[derive(Debug, Clone, Serialize)]
pub struct StructureReport {
    pub tag: String,
    pub root_size: u32,
    pub blocks: usize,
    pub nonempty_blocks: usize,
    pub arrays_checked: usize,
    pub bytes_in_arrays: u64,
    /// gaps > 16 B between consecutive arrays (alignment padding is <= 3 B; the rest is data the schema does not reach)
    pub large_gaps: usize,
    pub problems: Vec<String>,
    pub ok: bool,
}

fn fcc(b: &[u8]) -> String { b.iter().rev().map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { '?' }).collect() }

impl<'a> Scn<'a> {
    pub fn open(d: &'a [u8]) -> R<Scn<'a>> { Scn::open_with(d, Schema::builtin()) }

    /// `schema` is a parameter so the saboteur tests can feed a deliberately wrong table.
    pub fn open_with(d: &'a [u8], schema: &'a Schema) -> R<Scn<'a>> {
        let layout = Layout::parse(d)?;
        let ti = layout.tags.as_ref().ok_or_else(|| err("tag_select", "this file has no tag section", None, None, "open a level map, not shared.map/campaign.map"))?;
        let hits: Vec<usize> = ti.inst.iter().enumerate()
            .filter(|(_, (gi, _, raw))| *gi >= 0 && (*gi as usize) < ti.classes.len() && ti.classes[*gi as usize] == "scnr" && *raw != 0 && *raw != 0xFFFF_FFFF).map(|(i, _)| i).collect();
        if hits.len() != 1 {
            return Err(err("tag_select", format!("expected exactly one scenario tag, found {}", hits.len()), Some("scnr"), None, "this does not look like a level cache map"));
        }
        let ix = hits[0];
        let root = layout.tag_off(ti.inst[ix].2).ok_or_else(|| err("layout", "scenario tag pointer is outside tag memory", Some("scnr"), None, "tag index is damaged; run `cache verify`"))?;
        let tag_name = layout.tag_name(d, ix).unwrap_or_default();
        let dbg = &layout.sections[0];
        let h = |p: u32| p.wrapping_add(dbg.sec_off) as u64;
        let rd = |o: u64| -> u32 { d.get(o as usize..o as usize + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0) };
        let s = Scn { d, schema, root, tag_index: ix, tag_name,
            sid_count: rd(0x30), sid_blob: if dbg.size > 0 { h(rd(0x34)) } else { 0 }, sid_blob_len: rd(0x38), sid_ns: if dbg.size > 0 && rd(0x40) <= 64 { (0..rd(0x40) as u64).map(|i| rd(h(rd(0x44)) + 4 * i) & 0x7_FFFF).collect() } else { Vec::new() }, sid_idx: if dbg.size > 0 { h(rd(0x3C)) } else { 0 }, layout };
        if (root + schema.root_size as u64) as usize > d.len() { return Err(err("truncated", "scenario root struct runs past the end of the file", Some("scnr"), Some(root), "file damaged")); }
        Ok(s)
    }

    pub fn layout(&self) -> &Layout { &self.layout }
    pub fn schema(&self) -> &Schema { self.schema }

    // ---- primitive reads (bounds-checked, errors name the offset) ----
    fn bytes(&self, at: u64, n: u64) -> R<&'a [u8]> {
        self.d.get(at as usize..(at + n) as usize).ok_or_else(|| err("truncated", format!("read of {n} bytes past the end of the file"), None, Some(at), "the offset is outside the file; the block pointer or element size is wrong"))
    }
    fn u32_at(&self, at: u64) -> R<u32> { Ok(u32::from_le_bytes(self.bytes(at, 4)?.try_into().unwrap())) }
    fn i32_at(&self, at: u64) -> R<i32> { Ok(self.u32_at(at)? as i32) }

    /// string id -> text. 0 / 0xFFFFFFFF are "none".
    pub fn string_id(&self, sid: u32) -> String {
        if sid == 0 || sid == 0xFFFF_FFFF || self.sid_count == 0 { return String::new(); }
        // sid = namespace(8 bits) << 19 | low(19 bits). Header 0x44 points at one u32 per namespace (17 on Reach):
        // entry 0 = `min` (ids below it are direct global indices), entries 1.. = the size of namespace i's run;
        // run i starts at min + sum(size[1..i]) and namespace 0's tail run (ids >= min) starts after all of them.
        // Validated on forge_halo: sid 0x804 (trigger volume name) -> global 6799 = "safe_zone_soft", script sid 0x29c -> 668 = "player0".
        let (ns, low) = ((sid >> 19) & 0xFF, (sid & 0x7_FFFF) as u64);
        let t = &self.sid_ns;
        if t.is_empty() { return String::new(); }
        let min = t[0] as u64;
        let idx = if ns == 0 {
            if low < min { low } else { low - min + (min + t[1..].iter().map(|&x| x as u64).sum::<u64>()) }
        } else if (ns as usize) < t.len() {
            min + t[1..ns as usize].iter().map(|&x| x as u64).sum::<u64>() + low
        } else { return String::new() };
        if idx >= self.sid_count as u64 { return String::new(); }
        let Ok(off) = self.u32_at(self.sid_idx + 4 * idx) else { return String::new() };
        if off >= self.sid_blob_len { return String::new(); }
        let s = (self.sid_blob + off as u64) as usize;
        match self.d.get(s..).and_then(|x| x.iter().position(|&b| b == 0)) { Some(e) => String::from_utf8_lossy(&self.d[s..s + e]).into_owned(), None => String::new() }
    }

    /// (file offset of element 0, count) of the block header at `at`; validates count, pointer and extent.
    fn block_at(&self, at: u64, esize: u32, max: i64, what: &str) -> R<(u64, usize)> {
        let count = self.i32_at(at)?;
        let raw = self.u32_at(at + 4)?;
        if count < 0 || (max > 0 && count as i64 > max) {
            return Err(err("layout", format!("block '{what}' has count {count} (engine maximum {max})"), Some(what), Some(at), "wrong block offset or element size in the schema, or a damaged map"));
        }
        if count == 0 { return Ok((0, 0)); }
        let off = self.layout.tag_off(raw).ok_or_else(|| err("layout", format!("block '{what}' pointer {raw:#x} does not resolve inside tag memory"), Some(what), Some(at), "wrong block offset in the schema, or a damaged map"))?;
        let len = count as u64 * esize as u64;
        let (b0, b1) = (self.layout.buffer_of(off), self.layout.buffer_of(off + len - 1));
        if b0.is_none() || b0 != b1 {
            return Err(err("layout", format!("block '{what}' array [{off:#x},+{len}) leaves its tag buffer (count {count} x {esize} B)", ), Some(what), Some(off), "element size or count is wrong for this block"));
        }
        Ok((off, count as usize))
    }

    // ---- block table ----
    pub fn blocks(&self) -> Vec<BlockRow> {
        self.schema.blocks.iter().map(|b| {
            let at = self.root + b.off as u64;
            let mut row = BlockRow { name: b.name.clone(), root_offset: format!("{:#x}", b.off), count: 0, max: b.max, elem_size: b.elem_size, bytes: 0,
                kind: b.kind.clone(), edit_class: b.cls.clone(), array_file_offset: None, tag_buffer: None, ok: true, problem: None };
            match self.block_at(at, b.elem_size, b.max, &b.name) {
                Ok((off, n)) => {
                    row.count = n as i64; row.bytes = n as u64 * b.elem_size as u64;
                    if n > 0 { row.array_file_offset = Some(format!("{off:#x}")); row.tag_buffer = self.layout.buffer_of(off); }
                }
                Err(e) => { row.ok = false; row.problem = Some(e.what); }
            }
            row
        }).collect()
    }

    fn block_def(&self, name: &str) -> R<&'a BlockDef> {
        self.schema.block(name).ok_or_else(|| {
            let names: Vec<&str> = self.schema.blocks.iter().map(|b| b.name.as_str()).collect();
            err("block", format!("no top-level scenario block named '{name}'"), Some("block"), None, format!("use `--scn list`; blocks include: {}", names.iter().take(12).cloned().collect::<Vec<_>>().join(", ")))
        })
    }

    pub fn count(&self, block: &str) -> R<usize> {
        let b = self.block_def(block)?;
        Ok(self.block_at(self.root + b.off as u64, b.elem_size, b.max, &b.name)?.1)
    }

    /// One element of a top-level block, fully typed. `depth` = how many nested container levels to expand.
    pub fn element(&self, block: &str, idx: usize, depth: u32) -> R<Value> {
        let b = self.block_def(block)?;
        let (off, n) = self.block_at(self.root + b.off as u64, b.elem_size, b.max, &b.name)?;
        if idx >= n { return Err(err("index", format!("{} has {n} elements; index {idx} is out of range", b.name), Some("index"), None, "use `--scn list` for counts")); }
        let sd = self.sdef(&b.elem)?;
        self.read_struct(sd, off + idx as u64 * b.elem_size as u64, depth)
    }

    pub fn elements(&self, block: &str, depth: u32) -> R<Vec<Value>> {
        let b = self.block_def(block)?;
        let (off, n) = self.block_at(self.root + b.off as u64, b.elem_size, b.max, &b.name)?;
        let sd = self.sdef(&b.elem)?;
        (0..n).map(|i| self.read_struct(sd, off + i as u64 * b.elem_size as u64, depth)).collect()
    }

    /// The scalar (non-block) fields of the scenario root struct.
    pub fn header(&self) -> R<Value> {
        let mut m = Map::new();
        for f in self.schema.root.iter().filter(|f| f.t != "block") { m.insert(f.n.clone(), self.read_field(f, self.root, 8)?); }
        Ok(Value::Object(m))
    }

    fn sdef(&self, name: &str) -> R<&'a StructDef> {
        self.schema.structs.get(name).ok_or_else(|| err("schema", format!("schema has no struct '{name}'"), None, None, "regenerate scenario_schema.json with research/new-maps/scn_schema_gen.py"))
    }

    fn read_struct(&self, sd: &StructDef, at: u64, depth: u32) -> R<Value> {
        let mut m = Map::new();
        for f in &sd.fields { m.insert(f.n.clone(), self.read_field(f, at, depth)?); }
        Ok(Value::Object(m))
    }

    fn read_field(&self, f: &Fld, base: u64, depth: u32) -> R<Value> {
        let at = base + f.o as u64;
        let sz = f.s as u64;
        let int = |n: usize, signed: bool| -> R<i64> {
            let b = self.bytes(at, n as u64)?;
            let mut buf = [0u8; 8];
            buf[..n].copy_from_slice(b);
            let u = u64::from_le_bytes(buf);
            Ok(if signed { let sh = 64 - 8 * n as u32; ((u << sh) as i64) >> sh } else { u as i64 })
        };
        Ok(match f.t.as_str() {
            "i1" => json!(int(1, true)?), "i2" => json!(int(2, true)?), "i4" => json!(int(4, true)?), "i8" => json!(int(8, true)?),
            "bi1" => json!(int(1, true)?), "bi2" => json!(int(2, true)?), "bi4" => json!(int(4, true)?),
            "e1" | "e2" | "e4" => {
                let n = (f.t.as_bytes()[1] - b'0') as usize;
                let v = int(n, true)?;
                let name = usize::try_from(v).ok().and_then(|i| f.opt.get(i).cloned());
                json!({"value": v, "name": name})
            }
            "f1" | "f2" | "f4" => {
                let n = (f.t.as_bytes()[1] - b'0') as usize;
                let v = int(n, false)?;
                let set: Vec<&String> = f.opt.iter().enumerate().filter(|(i, _)| *i < 64 && (v >> i) & 1 == 1).map(|(_, s)| s).collect();
                json!({"value": v, "set": set})
            }
            "rf" => json!(f32::from_le_bytes(self.bytes(at, 4)?.try_into().unwrap())),
            "rv" => {
                let n = f.c as usize;
                let b = self.bytes(at, 4 * n as u64)?;
                Value::Array((0..n).map(|i| json!(f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))).collect())
            }
            "iv2" => {
                let n = f.c as usize;
                let b = self.bytes(at, 2 * n as u64)?;
                Value::Array((0..n).map(|i| json!(i16::from_le_bytes(b[2 * i..2 * i + 2].try_into().unwrap()))).collect())
            }
            "col" => json!(format!("#{:08x}", self.u32_at(at)?)),
            "s" => {
                let b = self.bytes(at, sz)?;
                let e = b.iter().position(|&c| c == 0).unwrap_or(b.len());
                json!(String::from_utf8_lossy(&b[..e]).into_owned())
            }
            "sid" => json!(self.string_id(self.u32_at(at)?)),
            "tag" => json!(fcc(self.bytes(at, 4)?)),
            "ref" => {
                let b = self.bytes(at, 16)?;
                let datum = u32::from_le_bytes(b[12..16].try_into().unwrap());
                if datum == 0xFFFF_FFFF { Value::Null } else {
                    let idx = (datum & 0xFFFF) as usize;
                    json!({"group": fcc(&b[0..4]), "path": self.layout.tag_name(self.d, idx).unwrap_or_default(), "index": idx})
                }
            }
            "data" => json!({"len": self.u32_at(at)?}),
            "opaque" => json!({"opaque": true, "len": sz}),
            "struct" => self.read_struct(self.sdef(&f.b)?, at, depth)?,
            "array" => {
                let sd = self.sdef(&f.b)?;
                Value::Array((0..f.c as u64).map(|i| self.read_struct(sd, at + i * sd.size as u64, depth)).collect::<R<Vec<_>>>()?)
            }
            "block" => {
                let sd = self.sdef(&f.b)?;
                let (off, n) = self.block_at(at, sd.size, f.max, &f.n)?;
                if depth == 0 { json!({"block": f.n, "count": n}) } else {
                    Value::Array((0..n as u64).map(|i| self.read_struct(sd, off + i * sd.size as u64, depth - 1)).collect::<R<Vec<_>>>()?)
                }
            }
            other => return Err(err("schema", format!("unknown field type '{other}' for '{}'", f.n), Some(&f.n), Some(at), "regenerate the schema")),
        })
    }

    // ---- structure check: every block's count x element size is consistent with the layout ----

    /// All array extents reachable from the root (top-level blocks and every nested block), plus the root struct.
    pub fn extents(&self) -> R<Vec<Extent>> {
        let mut out = vec![Extent { start: self.root, end: self.root + self.schema.root_size as u64, what: "scnr root struct".into() }];
        for f in self.schema.root.iter().filter(|f| f.t == "data") { self.data_extent(self.root + f.o as u64, &f.n, &mut out)?; }
        for b in &self.schema.blocks {
            let (off, n) = self.block_at(self.root + b.off as u64, b.elem_size, b.max, &b.name)?;
            if n == 0 { continue; }
            out.push(Extent { start: off, end: off + n as u64 * b.elem_size as u64, what: b.name.clone() });
            let sd = self.sdef(&b.elem)?;
            for i in 0..n as u64 { self.nested_extents(sd, off + i * b.elem_size as u64, &format!("{}[{i}]", b.name), &mut out)?; }
        }
        Ok(out)
    }
    /// `data` field (20 B): size @0, tag pointer @12.
    fn data_extent(&self, at: u64, what: &str, out: &mut Vec<Extent>) -> R<()> {
        let n = self.u32_at(at)? as u64;
        if n == 0 { return Ok(()); }
        let raw = self.u32_at(at + 12)?;
        let off = self.layout.tag_off(raw).ok_or_else(|| err("layout", format!("data '{what}' pointer {raw:#x} outside tag memory"), Some(what), Some(at), "wrong field offset in the schema, or a damaged map"))?;
        if self.layout.buffer_of(off).is_none() || self.layout.buffer_of(off) != self.layout.buffer_of(off + n - 1) {
            return Err(err("layout", format!("data '{what}' ({n} B) leaves its tag buffer"), Some(what), Some(off), "wrong size or pointer"));
        }
        out.push(Extent { start: off, end: off + n, what: format!("data {what}") });
        Ok(())
    }
    fn nested_extents(&self, sd: &StructDef, at: u64, path: &str, out: &mut Vec<Extent>) -> R<()> {
        for f in &sd.fields {
            let a = at + f.o as u64;
            match f.t.as_str() {
                "data" => self.data_extent(a, &format!("{path}.{}", f.n), out)?,
                "struct" => self.nested_extents(self.sdef(&f.b)?, a, &format!("{path}.{}", f.n), out)?,
                "array" => { let s = self.sdef(&f.b)?; for i in 0..f.c as u64 { self.nested_extents(s, a + i * s.size as u64, &format!("{path}.{}[{i}]", f.n), out)?; } }
                "block" => {
                    let s = self.sdef(&f.b)?;
                    let (off, n) = self.block_at(a, s.size, f.max, &format!("{path}.{}", f.n))?;
                    if n == 0 { continue; }
                    out.push(Extent { start: off, end: off + n as u64 * s.size as u64, what: format!("{path}.{}", f.n) });
                    for i in 0..n as u64 { self.nested_extents(s, off + i * s.size as u64, &format!("{path}.{}[{i}]", f.n), out)?; }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The S0 structure gate as a library call: every root block resolves, count <= engine max, arrays are 4-aligned,
    /// lie in one tag buffer, and NO two arrays (or the root struct) overlap. A wrong element size / block offset
    /// makes arrays overlap or leave the buffer, so this goes red.
    pub fn check_structure(&self) -> StructureReport {
        let mut problems = Vec::new();
        let rows = self.blocks();
        for r in &rows { if !r.ok { problems.push(format!("{}: {}", r.name, r.problem.clone().unwrap_or_default())); } }
        let mut arrays = 0usize; let mut bytes = 0u64; let mut large_gaps = 0usize;
        match self.extents() {
            Ok(mut ex) => {
                for e in &ex { if e.start % 4 != 0 { problems.push(format!("{} is not 4-byte aligned ({:#x})", e.what, e.start)); } }
                arrays = ex.len() - 1;
                bytes = ex.iter().skip(1).map(|e| e.end - e.start).sum();
                ex.sort_by_key(|e| (e.start, e.end));
                // the cache builder shares identical arrays (e.g. the pvs "doors closed" copy): the SAME [start,end) twice is one
                // array referenced twice; only a partial overlap or containment is an inconsistency
                ex.dedup_by(|b, a| a.start == b.start && a.end == b.end);
                for w in ex.windows(2) {
                    if w[1].start > w[0].end + 16 { large_gaps += 1; }
                    if w[1].start < w[0].end {
                        if problems.len() < 40 { problems.push(format!("overlap: '{}' [{:#x},{:#x}) and '{}' [{:#x},{:#x})", w[0].what, w[0].start, w[0].end, w[1].what, w[1].start, w[1].end)); }
                    }
                }
            }
            Err(e) => problems.push(format!("walk failed: {e}")),
        }
        StructureReport { tag: self.tag_name.clone(), root_size: self.schema.root_size, blocks: rows.len(), nonempty_blocks: rows.iter().filter(|r| r.count > 0).count(),
            arrays_checked: arrays, bytes_in_arrays: bytes, large_gaps, ok: problems.is_empty(), problems }
    }

    // ---- placements ----

    pub fn objects(&self, type_filter: Option<&str>) -> R<Vec<Value>> {
        let mut out = Vec::new();
        for (blk, pal) in OBJECT_BLOCKS {
            if let Some(t) = type_filter { if !blk.eq_ignore_ascii_case(t) && !blk.replace(' ', "_").eq_ignore_ascii_case(t) { continue; } }
            out.extend(self.placements(blk, pal)?);
        }
        if out.is_empty() { if let Some(t) = type_filter { if !OBJECT_BLOCKS.iter().any(|(b, _)| b.eq_ignore_ascii_case(t) || b.replace(' ', "_").eq_ignore_ascii_case(t)) {
            return Err(err("block", format!("'{t}' is not a placement block"), Some("type"), None, format!("types: {}", OBJECT_BLOCKS.iter().map(|x| x.0.replace(' ', "_")).collect::<Vec<_>>().join(", "))));
        } } }
        Ok(out)
    }

    pub fn lights(&self) -> R<Vec<Value>> { self.placements("light volumes", "light volumes palette") }

    fn placements(&self, blk: &str, pal: &str) -> R<Vec<Value>> {
        let n = self.count(blk)?;
        let palette = self.elements(pal, 1)?;
        let names = self.elements("object names", 1)?;
        let mut out = Vec::with_capacity(n);
        for (i, e) in self.elements(blk, 3)?.into_iter().enumerate() {
            let od = &e["object data"];
            let pi = e["type"].as_i64().unwrap_or(-1);
            let tag = if pi >= 0 { palette.get(pi as usize).and_then(|p| p["name"]["path"].as_str()).map(|s| s.to_string()) } else { None };
            let ni = e["name"].as_i64().unwrap_or(-1);
            let name = if ni >= 0 { names.get(ni as usize).and_then(|x| x["name"].as_str()).map(|s| s.to_string()) } else { None };
            let rot = od["rotation"].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>()).unwrap_or_default();
            let mut row = json!({
                "block": blk, "index": i, "palette_index": pi, "tag": tag, "name": name,
                "position": od["position"], "rotation_rad": od["rotation"],
                "rotation_deg": rot.iter().map(|r| (r.to_degrees() * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                "scale": od["scale"], "placement_flags": od["placement flags"]["set"],
                "object_id": od["object id"],
            });
            if let Some(mp) = e.get("multiplayer data") {
                row["megalo_label"] = mp["megalo label"].clone();
                row["owner_team"] = mp["owner team"]["name"].clone();
                row["spawn_flags"] = mp["spawn flags"]["set"].clone();
                row["spawn_time"] = mp["spawn time"].clone();
            }
            if blk == "light volumes" { row["light_data"] = e["light data"].clone(); }
            out.push(row);
        }
        Ok(out)
    }
}

/// (placement block, its palette block)
pub const OBJECT_BLOCKS: [(&str, &str); 12] = [
    ("scenery", "scenery palette"), ("crates", "crate palette"), ("weapons", "weapon palette"), ("vehicles", "vehicle palette"),
    ("equipment", "equipment palette"), ("bipeds", "biped palette"), ("machines", "machine palette"), ("controls", "control palette"),
    ("sound scenery", "sound scenery palette"), ("effect scenery", "effect scenery palette"), ("giants", "giant palette"), ("creatures", "creature palette"),
];

// ------------------------------------------------------------------------------------------------
// path access: `object data.position`, `multiplayer data.megalo label`, `node orientations[2].x`
// ------------------------------------------------------------------------------------------------

pub fn pick<'v>(v: &'v Value, path: &str) -> R<&'v Value> {
    let mut cur = v;
    for seg in path.split('.') {
        let (name, idx) = match seg.find('[') {
            Some(p) if seg.ends_with(']') => (&seg[..p], seg[p + 1..seg.len() - 1].parse::<usize>().ok()),
            _ => (seg, None),
        };
        if !name.is_empty() {
            cur = cur.get(name).ok_or_else(|| {
                let keys: Vec<String> = cur.as_object().map(|m| m.keys().take(24).cloned().collect()).unwrap_or_default();
                err("field", format!("no field '{name}' here"), Some(path), None, format!("fields at this level: {}", keys.join(", ")))
            })?;
        }
        if let Some(i) = idx { cur = cur.get(i).ok_or_else(|| err("field", format!("index {i} out of range in '{path}'"), Some(path), None, "check the array length"))?; }
    }
    Ok(cur)
}

// ------------------------------------------------------------------------------------------------
// CLI (the only renderer)
// ------------------------------------------------------------------------------------------------

pub const USAGE: &str = "\
hms-app --scn list    <map> [--check] [--json]         the 128 scenario blocks: count, element size, edit class; --check = structure gate
hms-app --scn get     <map> <block|root>[idx] [--field a.b[2].c] [--depth N] [--limit N] [--json]    typed elements by name (root = scalar header fields)
hms-app --scn objects <map> [--type scenery|crates|weapons|vehicles|equipment|bipeds|machines|controls|sound_scenery|effect_scenery] [--limit N] [--json]
hms-app --scn lights  <map> [--json]                    light placements ('light volumes' block)
read-only; maps are opened with mmap. exit code: 0 ok, 1 a check failed, 2 usage / unreadable.";

pub fn cli(args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    let flag_val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let emit_err = |e: &CacheError| -> i32 {
        if json { println!("{}", json!({ "error": e })); } else { eprintln!("error: {e}"); }
        2
    };
    let positional: Vec<&String> = {
        let mut out = Vec::new();
        let mut i = 1;
        while i < args.len() {
            if matches!(args[i].as_str(), "--field" | "--depth" | "--limit" | "--type") { i += 2; } else if args[i].starts_with("--") { i += 1; } else { out.push(&args[i]); i += 1; }
        }
        out
    };
    let verb = args.first().map(|s| s.as_str()).unwrap_or("");
    let Some(map) = positional.first() else { eprintln!("{USAGE}"); return 2 };
    let m = match open_map(Path::new(map.as_str())) { Ok(m) => m, Err(e) => return emit_err(&e) };
    let s = match Scn::open(&m) { Ok(s) => s, Err(e) => return emit_err(&e) };
    let limit: usize = flag_val("--limit").and_then(|v| v.parse().ok()).unwrap_or(50);
    let show = |v: &Value| println!("{}", if json { serde_json::to_string(v).unwrap() } else { serde_json::to_string_pretty(v).unwrap() });
    let res: R<i32> = (|| match verb {
        "list" => {
            let rows = s.blocks();
            let rep = if args.iter().any(|a| a == "--check") { Some(s.check_structure()) } else { None };
            if json { println!("{}", json!({"tag": s.tag_name, "blocks": rows, "structure": rep})); } else {
                println!("{}  root {} B  {} blocks", s.tag_name, s.schema.root_size, rows.len());
                println!("{:<8} {:<42} {:>6} {:>6} {:>5} {:>9}  {:<12} {}", "offset", "block", "count", "max", "elem", "bytes", "kind", "edit class");
                for r in &rows { println!("{:<8} {:<42} {:>6} {:>6} {:>5} {:>9}  {:<12} {}{}", r.root_offset, r.name, r.count, r.max, r.elem_size, r.bytes, r.kind, r.edit_class, r.problem.as_ref().map(|p| format!("   PROBLEM: {p}")).unwrap_or_default()); }
                if let Some(rep) = &rep {
                    println!("structure: {} arrays ({} B) checked, {} non-empty root blocks => {}", rep.arrays_checked, rep.bytes_in_arrays, rep.nonempty_blocks, if rep.ok { "PASS" } else { "FAIL" });
                    for p in &rep.problems { println!("  {p}"); }
                }
            }
            Ok(if rep.map_or(true, |r| r.ok) { 0 } else { 1 })
        }
        "get" => {
            let spec = positional.get(1).ok_or_else(|| err("usage", "get needs a block name", Some("block"), None, "e.g. `--scn get forge_halo.map scenery[3]` or `root`"))?;
            let (name, idx) = match spec.find('[') { Some(p) if spec.ends_with(']') => (&spec[..p], spec[p + 1..spec.len() - 1].parse::<usize>().ok()), _ => (spec.as_str(), None) };
            let depth: u32 = flag_val("--depth").and_then(|v| v.parse().ok()).unwrap_or(2);
            let v = if name.eq_ignore_ascii_case("root") { s.header()? } else if let Some(i) = idx { s.element(name, i, depth)? } else {
                let all = s.elements(name, depth)?;
                let n = all.len();
                json!({"block": name, "count": n, "shown": n.min(limit), "elements": all.into_iter().take(limit).collect::<Vec<_>>()})
            };
            match flag_val("--field") { Some(f) => show(pick(&v, &f)?), None => show(&v) }
            Ok(0)
        }
        "objects" => {
            let rows = s.objects(flag_val("--type").as_deref())?;
            let n = rows.len();
            if json { println!("{}", json!({"count": n, "shown": n.min(limit), "objects": rows.iter().take(limit).collect::<Vec<_>>()})); } else {
                println!("{n} placements (showing {})", n.min(limit));
                for r in rows.iter().take(limit) {
                    let p: Vec<String> = r["position"].as_array().map(|a| a.iter().map(|x| format!("{:.3}", x.as_f64().unwrap_or(0.0))).collect()).unwrap_or_default();
                    println!("{:<14} #{:<4} {:<58} pos ({}) rot {:?} flags {} name {}", r["block"].as_str().unwrap_or(""), r["index"], r["tag"].as_str().unwrap_or("?"), p.join(", "), r["rotation_deg"], r["placement_flags"], r["name"]);
                }
            }
            Ok(0)
        }
        "lights" => {
            let rows = s.lights()?;
            if json { println!("{}", json!({"count": rows.len(), "lights": rows})); } else {
                println!("{} light placements", rows.len());
                for r in &rows { println!("#{:<4} {} pos {} light {}", r["index"], r["tag"].as_str().unwrap_or("?"), r["position"], r["light_data"]); }
            }
            Ok(0)
        }
        _ => { eprintln!("{USAGE}"); Ok(2) }
    })();
    match res { Ok(c) => c, Err(e) => emit_err(&e) }
}

// ------------------------------------------------------------------------------------------------
// tests (map-backed ones are #[ignore]: run ONE module per process, `--test-threads=1`)
// ------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const STOCK: &str = "/mnt/990pro/SteamLibrary/steamapps/common/MCC Old Versions/Halo The Master Chief Collection - Feb 2024/haloreach/maps";
    const HREK: &str = "/mnt/win/Program Files (x86)/Steam/steamapps/common/HREK";

    fn stock(name: &str) -> PathBuf {
        let p = Path::new(STOCK).join(name);
        assert!(p.is_file(), "pristine stock map {name} not found under the Feb-2024 folder: a skipped gate is a vacuous gate");
        p
    }

    /// Field-for-field comparison of the cache reader against the loose-tag reader's JSON (same value model).
    #[derive(Default, Debug)]
    pub struct Cmp { pub eq: u64, pub diff: u64, pub cache_only: u64, pub loose_only: u64, pub examples: Vec<String> }
    impl Cmp {
        fn bad(&mut self, path: &str, c: &Value, l: &Value) {
            self.diff += 1;
            if self.examples.len() < 12 { self.examples.push(format!("{path}: cache {} | loose {}", short(c), short(l))); }
        }
    }
    fn short(v: &Value) -> String { let s = v.to_string(); if s.len() > 90 { format!("{}...", &s[..90]) } else { s } }

    pub fn compare(path: &str, c: &Value, l: &Value, out: &mut Cmp) {
        match (c, l) {
            (Value::Object(co), Value::Number(ln)) if co.contains_key("value") => { if co["value"].as_f64() == ln.as_f64() { out.eq += 1 } else { out.bad(path, c, l) } }
            (Value::Object(co), Value::Object(lo)) => {
                if co.contains_key("path") && co.contains_key("group") && lo.contains_key("path") {
                    let ok = co["group"] == lo["group"] && co["path"].as_str().unwrap_or("").eq_ignore_ascii_case(lo["path"].as_str().unwrap_or(""));
                    if ok { out.eq += 1 } else { out.bad(path, c, l) }
                } else if co.contains_key("value") && lo.contains_key("value") && (co.contains_key("name") || co.contains_key("set")) {
                    if co["value"] == lo["value"] { out.eq += 1 } else { out.bad(path, c, l) }
                } else if co.contains_key("len") && lo.contains_key("len") {
                    if co["len"] == lo["len"] { out.eq += 1 } else { out.bad(path, c, l) }
                } else if co.contains_key("opaque") {
                    out.eq += 1;
                } else {
                    for (k, cv) in co {
                        match lo.get(k) { Some(lv) => compare(&format!("{path}.{k}"), cv, lv, out), None => out.cache_only += 1 }
                    }
                    out.loose_only += lo.keys().filter(|k| !co.contains_key(*k)).count() as u64;
                }
            }
            (Value::Array(ca), Value::Array(la)) => {
                if ca.len() != la.len() { out.bad(&format!("{path}[len]"), &json!(ca.len()), &json!(la.len())); }
                for (i, (a, b)) in ca.iter().zip(la.iter()).enumerate() { compare(&format!("{path}[{i}]"), a, b, out); }
            }
            (Value::Number(a), Value::Number(b)) => { if a.as_f64() == b.as_f64() { out.eq += 1 } else { out.bad(path, c, l) } }
            (Value::String(a), Value::String(b)) => { if a == b { out.eq += 1 } else { out.bad(path, c, l) } }
            (Value::Null, Value::Null) => out.eq += 1,
            _ => out.bad(path, c, l),
        }
    }

    fn loose_tree(rel: &str) -> (crate::tagfile::Tag, PathBuf) {
        let p = Path::new(HREK).join(rel);
        (crate::tagfile::parse_file(&p).expect("loose scenario parses"), p)
    }

    // ---------------- offline unit tests (no maps needed) ----------------

    #[test]
    fn schema_is_self_consistent() {
        let sc = Schema::builtin();
        assert_eq!(sc.blocks.len(), 128, "scnr has 128 top-level blocks");
        assert_eq!(sc.root_size, 2136);
        let mut names = std::collections::HashSet::new();
        for b in &sc.blocks {
            assert!(names.insert(b.name.to_lowercase()), "duplicate block name {}", b.name);
            assert!(b.off + 12 <= sc.root_size, "{} offset {:#x} is not a 12-byte slot inside the root", b.name, b.off);
            let st = &sc.structs[&b.elem];
            assert_eq!(st.size, b.elem_size, "{}", b.name);
        }
        for (n, st) in &sc.structs {
            let mut prev_end = 0u32;
            for f in &st.fields {
                assert!(f.o + f.s <= st.size, "{n}.{} [{}+{}] exceeds struct size {}", f.n, f.o, f.s, st.size);
                if matches!(f.t.as_str(), "struct" | "block" | "array") { assert!(sc.structs.contains_key(&f.b), "{n}.{} references missing struct {}", f.n, f.b); }
                let _ = &mut prev_end;
            }
        }
        for f in &sc.root { assert!(f.o + f.s <= sc.root_size, "root field {}", f.n); }
    }

    #[test]
    fn pick_walks_paths() {
        let v = json!({"object data": {"position": [1.0, 2.0, 3.0], "list": [{"x": 5}]}});
        assert_eq!(pick(&v, "object data.position[1]").unwrap(), &json!(2.0));
        assert_eq!(pick(&v, "object data.list[0].x").unwrap(), &json!(5));
        let e = pick(&v, "object data.nope").unwrap_err();
        assert_eq!(e.kind, "field");
        assert!(e.hint.contains("position"), "the error lists the fields at that level: {}", e.hint);
    }

    // ---------------- map-backed gates (ignored; one module per process, --test-threads=1) ----------------

    /// Blocks whose cache copy is allowed to differ from the loose tag: build products (derived by the Tool), stripped
    /// references and the hs compile output. Every OTHER block must match field for field.
    const BUILD_PRODUCT_BLOCKS: [&str; 13] = [
        "zone set audibility", "zone sets", "machine palette", "soft ceilings", "source files", "scenario resources", "scenario kill triggers",
        "scenario safe zone triggers", "hs syntax datums", "scenario cluster data", "decorators", "airprobes", "effect GPU data",
    ];

    fn design_counts() -> HashMap<u32, (String, i64)> {
        let md = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../research/new-maps/11-scenario-mode-design.md");
        let txt = std::fs::read_to_string(&md).expect("design doc readable");
        let app = &txt[txt.find("## Appendix A").expect("appendix")..];
        let mut out = HashMap::new();
        for line in app.lines() {
            let c: Vec<&str> = line.split('|').map(|x| x.trim()).collect();
            if c.len() > 6 && c[1].starts_with("0x") { out.insert(u32::from_str_radix(&c[1][2..], 16).unwrap(), (c[2].to_string(), c[5].parse().unwrap())); }
        }
        out
    }

    /// The S0 structure gate: red on any problem.
    fn structure_gate(s: &Scn) -> Result<(), String> {
        let rep = s.check_structure();
        if !rep.ok { return Err(format!("{} problems, first: {}", rep.problems.len(), rep.problems.first().cloned().unwrap_or_default())); }
        if rep.large_gaps > 3 { return Err(format!("{} gaps > 16 B between arrays (element sizes do not tile the tag)", rep.large_gaps)); }
        if rep.nonempty_blocks < 5 || rep.arrays_checked < 10 { return Err("liveness: too few arrays were checked".into()); }
        Ok(())
    }

    /// The loose-tag oracle gate: typed cache readout equals the loose reader's dump for every block that is not a build product.
    fn loose_gate(s: &Scn, tag: &crate::tagfile::Tag) -> Result<Cmp, String> {
        let v = crate::tagfile::View { tag, stream: tag.main() };
        let mut tot = Cmp::default();
        let mut bad: Vec<String> = Vec::new();
        for b in &s.schema.blocks {
            let Ok(node) = v.find(&b.name) else { continue };
            let lv = v.to_json(node, 40);
            let cv = match s.elements(&b.name, 40) { Ok(x) => Value::Array(x), Err(e) => { bad.push(format!("{}: read failed: {e}", b.name)); continue } };
            let mut c = Cmp::default();
            compare(&b.name, &cv, &lv, &mut c);
            tot.eq += c.eq; tot.diff += c.diff;
            if c.diff > 0 && !BUILD_PRODUCT_BLOCKS.contains(&b.name.as_str()) { bad.push(format!("{}: {} fields differ, e.g. {}", b.name, c.diff, c.examples.first().cloned().unwrap_or_default())); }
        }
        if tot.eq < 40_000 { bad.push(format!("liveness: only {} fields compared", tot.eq)); }
        if bad.is_empty() { Ok(tot) } else { Err(bad.join(" | ")) }
    }

    #[test]
    #[ignore]
    fn gate_structure_four_stock_maps_and_hrek_build() {
        let design = design_counts();
        assert_eq!(design.len(), 128, "appendix parsed");
        let mut paths: Vec<PathBuf> = ["forge_halo.map", "20_sword_slayer.map", "ff45_corvette.map", "m10.map"].iter().map(|n| stock(n)).collect();
        paths.push(Path::new(HREK).join("maps/forge_halo.map"));
        for p in &paths {
            let m = open_map(p).unwrap();
            let s = Scn::open(&m).unwrap();
            let rep = s.check_structure();
            eprintln!("{}: {} arrays, {} B, {} non-empty blocks, large gaps {}, ok {}", p.file_name().unwrap().to_string_lossy(), rep.arrays_checked, rep.bytes_in_arrays, rep.nonempty_blocks, rep.large_gaps, rep.ok);
            structure_gate(&s).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            // every object decodes through the palette, counts agree with the typed block counts
            let total: usize = crate::scenario::OBJECT_BLOCKS.iter().map(|(b, _)| s.count(b).unwrap()).sum();
            assert_eq!(s.objects(None).unwrap().len(), total, "{}", p.display());
            if p.file_name().unwrap() == "forge_halo.map" && p.starts_with(STOCK) {
                // the counts the design doc recorded from the stock forge_halo scnr root (an independent hand reading)
                for b in &s.schema.blocks {
                    let (n, want) = &design[&b.off];
                    assert_eq!(n.to_lowercase(), b.name.to_lowercase());
                    assert_eq!(s.count(&b.name).unwrap() as i64, *want, "count of '{}' differs from the design appendix", b.name);
                }
            }
        }
    }

    /// Liveness: the structure gate on EVERY pristine stock level (design S0 asks for >= 40 maps).
    #[test]
    #[ignore]
    fn gate_structure_all_stock_maps() {
        let mut ran = 0;
        let mut failures = Vec::new();
        let mut files: Vec<PathBuf> = std::fs::read_dir(STOCK).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "map")).collect();
        files.sort();
        for p in files {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if name == "shared.map" || name == "campaign.map" { continue; } // no scenario tag by design
            let m = open_map(&p).unwrap();
            match Scn::open(&m) {
                Ok(s) => { ran += 1; if let Err(e) = structure_gate(&s) { failures.push(format!("{name}: {e}")); } }
                Err(e) => failures.push(format!("{name}: open: {e}")),
            }
        }
        eprintln!("structure gate ran on {ran} stock levels");
        assert!(ran >= 40, "liveness: only {ran} maps");
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    #[ignore]
    fn gate_typed_readout_equals_loose_tag() {
        let m = open_map(&Path::new(HREK).join("maps/forge_halo.map")).unwrap();
        let s = Scn::open(&m).unwrap();
        let (tag, _) = loose_tree("tags/levels/multi/forge_halo/forge_halo.scenario");
        let c = loose_gate(&s, &tag).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("typed==loose: {} equal fields, {} differing (all inside the {} build-product blocks)", c.eq, c.diff, BUILD_PRODUCT_BLOCKS.len());
        assert!(c.diff < 1000, "build-product differences should stay near the 550 seen on 2026-11-03");
    }

    /// Break the schema three ways; each must turn at least one gate red while the unbroken schema is green.
    #[test]
    #[ignore]
    fn saboteurs_turn_the_scenario_gates_red() {
        let m = open_map(&Path::new(HREK).join("maps/forge_halo.map")).unwrap();
        let (tag, _) = loose_tree("tags/levels/multi/forge_halo/forge_halo.scenario");
        let good = Schema::builtin().clone();
        let run = |sc: &Schema| -> (Result<(), String>, Result<Cmp, String>) {
            match Scn::open_with(&m, sc) { Ok(s) => (structure_gate(&s), loose_gate(&s, &tag)), Err(e) => (Err(e.to_string()), Err(e.to_string())) }
        };
        let (a, b) = run(&good);
        assert!(a.is_ok() && b.is_ok(), "positive control must be green: {a:?} {b:?}");

        // 1. wrong element size: scenery elements 4 bytes too long
        let mut sc = good.clone();
        let st = sc.blocks.iter().find(|b| b.name == "scenery").unwrap().elem.clone();
        sc.structs.get_mut(&st).unwrap().size += 4;
        for bl in sc.blocks.iter_mut().filter(|b| b.name == "scenery") { bl.elem_size += 4; }
        let (a, b) = run(&sc);
        eprintln!("saboteur 1 (scenery element +4 B): structure {a:?} | loose {:?}", b.as_ref().err().map(|e| &e[..e.len().min(160)]));
        assert!(a.is_err(), "wrong element size must fail the structure gate");
        assert!(b.is_err(), "wrong element size must fail the loose gate");

        // 1b. element size too SHORT (leaves a hole instead of an overlap)
        let mut sc = good.clone();
        let st = sc.blocks.iter().find(|b| b.name == "effect scenery").unwrap().elem.clone();
        sc.structs.get_mut(&st).unwrap().size -= 4;
        for bl in sc.blocks.iter_mut().filter(|b| b.name == "effect scenery") { bl.elem_size -= 4; }
        let (a, b) = run(&sc);
        eprintln!("saboteur 1b (effect scenery element -4 B): structure {a:?} | loose {:?}", b.as_ref().err().map(|e| &e[..e.len().min(160)]));
        assert!(a.is_err() || b.is_err(), "short element size must turn a gate red");
        assert!(b.is_err(), "the loose oracle must catch a short element size");

        // 1c. a block-table element size that disagrees with its struct by 8 bytes (only the TILING can see this one on an
        //     unread block: named location volumes read fine, but the extents no longer abut their neighbours)
        let mut sc = good.clone();
        for bl in sc.blocks.iter_mut().filter(|b| b.name == "player starting profile") { bl.elem_size += 8; }
        let (a, b) = run(&sc);
        eprintln!("saboteur 1c (player starting profile table size +8): structure {a:?} | loose {:?}", b.as_ref().err().map(|e| &e[..e.len().min(160)]));
        assert!(a.is_err() || b.is_err(), "a table/struct size disagreement must turn a gate red");

        // 2. off-by-one block offset (one 12-byte slot to the right: reads the NEXT block's header)
        let mut sc = good.clone();
        for bl in sc.blocks.iter_mut().filter(|b| b.name == "trigger volumes") { bl.off += 12; }
        let (a, b) = run(&sc);
        eprintln!("saboteur 2 (trigger volumes block offset +12): structure {a:?} | loose {:?}", b.as_ref().err().map(|e| &e[..e.len().min(160)]));
        assert!(a.is_err() || b.is_err());
        assert!(b.is_err(), "the loose oracle must catch a wrong block offset");

        // 3. swapped fields: position <-> rotation in the object datum struct
        let mut sc = good.clone();
        let sd = sc.structs.get_mut("scenario_object_datum_struct").unwrap();
        let (ip, ir) = (sd.fields.iter().position(|f| f.n == "position").unwrap(), sd.fields.iter().position(|f| f.n == "rotation").unwrap());
        let (op, or) = (sd.fields[ip].o, sd.fields[ir].o);
        sd.fields[ip].o = or; sd.fields[ir].o = op;
        let (a, b) = run(&sc);
        eprintln!("saboteur 3 (position/rotation swapped): structure {a:?} | loose {:?}", b.as_ref().err().map(|e| &e[..e.len().min(160)]));
        assert!(a.is_ok(), "a swapped field is invisible to the structure gate (it only moves values)");
        assert!(b.is_err(), "the loose oracle must catch swapped fields");

        // 4. wrong string-id decoding (namespace table ignored): the oracle must notice names turning to garbage
        let mut sc = good.clone();
        for st in sc.structs.values_mut() { for f in st.fields.iter_mut() { if f.t == "sid" { f.t = "i4".into(); } } }
        let (_, b) = run(&sc);
        assert!(b.is_err(), "string ids read as ints must differ from the loose strings");
    }
}
