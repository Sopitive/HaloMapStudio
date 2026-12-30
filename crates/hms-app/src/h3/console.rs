//! Halo 3 variants saved by the Xbox 360 game before MCC (`mapv` chunk, body version 12). #h3-360
//!
//! `mapv` is not the packed stream MCC reads (`mvar`) but the console's memory, big-endian: 4 bytes of
//! padding, then `c_map_variant` (0xE090 bytes). Layout, checked field by field on two 2008 files
//! against MCC's own variants of the same map (counts, bounds, checksum, type starts, every quota's
//! price and maximum, and each quota's placed count against the slots):
//!
//!   +0x000 content header (unpacked)      +0x0F8 version, scenario slots, slots, quotas (u16 each)
//!   +0x100 map id  +0x104 bounds[6]       +0x11C game engine  +0x120 maximum / spent budget
//!   +0x129 built in  +0x12C checksum      +0x130 slots[640] of 0x54
//!   +0xD330 type_start[14] (i16)          +0xD34C quotas[256] of 12   +0xDF4C run-time only
//!
//!   slot: +0 flags u16 (low ten bits clear = empty; 2 placed, 8 the scenario's own, 0x20 removed)  +0xC quota
//!         +0x10 position, forward, up  +0x34 parent id (-1 none)  +0x3C game engine flags u16,
//!         flags, team, shared storage, spawn time, object type, shape, then width / radius,
//!         length, top, bottom
//!
//! Version 12 names a quota by the 360 map's tag datum; version 13 (MCC) by palette position. The
//! ORDER is the palette's in both, so `PALETTES` (read from MCC's shipped variants) turns one into the
//! other. A variant whose palette is not in it is refused, not guessed at. Version 12 also exists in
//! the packed `mvar` form (files other tools converted): there only the definitions differ.

use anyhow::{bail, Result};
use glam::Vec3;

use super::mvar::*;

/// Size of the `mapv` chunk, header included.
const CHUNK_SIZE: usize = 0xE0A0;
const SLOT: usize = 0x54;

/// (map id, palette checksum, `price_list` of the palette, quota definitions in order as (first,
/// count) runs), the usual order of a map's own objects past the palette first.
#[rustfmt::skip]
const PALETTES: &[(u32, u32, u32, &[(u32, u32)])] = &[
    (30, 0x3844B018, 0xD44CAF1F, &[(0x10000, 5), (0x20000, 25), (0x30000, 15), (0x40000, 21), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80017, 1), (0xC0020, 10)]),
    (30, 0xA9494AE8, 0xE736CFFB, &[(0x10000, 5), (0x20000, 18), (0x30000, 15), (0x40000, 21), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80017, 1), (0xC0020, 10)]),
    (30, 0xA9494AE8, 0xE736CFFB, &[(0x10000, 5), (0x20000, 18), (0x30000, 15), (0x40000, 21), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80017, 1), (0xC0020, 10), (0xA002D, 1)]),
    (30, 0xA9494AE8, 0xE736CFFB, &[(0x10000, 5), (0x20000, 18), (0x30000, 15), (0x40000, 21), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80017, 1), (0xC0020, 10), (0xA002D, 1), (0x7073A, 1), (0x803A7, 1)]),
    (31, 0x27B01475, 0xF7A7E973, &[(0x10000, 5), (0x20000, 27), (0x30000, 16), (0x40000, 70), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80009, 1), (0xC0013, 1), (0xC0015, 1)]),
    (300, 0x62C9F673, 0x383B86B0, &[(0x10000, 3), (0x20000, 22), (0x30000, 15), (0x40000, 21), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x8000D, 1), (0xC000E, 1), (0xC0010, 1), (0xC001A, 10)]),
    (310, 0xC9786BEC, 0x3918153A, &[(0x10000, 8), (0x20000, 22), (0x30000, 15), (0x40000, 31), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80014, 1), (0xC0015, 1), (0xC0034, 10)]),
    (320, 0xBD822912, 0x64FB438B, &[(0x10000, 1), (0x20000, 23), (0x30000, 15), (0x40000, 17), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80016, 1), (0xC0021, 1), (0xC0029, 10)]),
    (320, 0xBD822912, 0x64FB438B, &[(0x10000, 1), (0x20000, 23), (0x30000, 15), (0x40000, 17), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80016, 1), (0xC0021, 1), (0xC0029, 10), (0x80010, 6), (0x90001, 1), (0xB0006, 1), (0xC0001, 1), (0xC0003, 2), (0x8FBDB, 1)]),
    (330, 0x0F13C989, 0xEA69AE61, &[(0x10000, 5), (0x20000, 21), (0x30000, 15), (0x40000, 20), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x8000B, 1), (0xC000D, 10)]),
    (340, 0xF1A889B8, 0xC7AF79E8, &[(0x10000, 8), (0x20000, 18), (0x30000, 15), (0x40000, 15), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80019, 1), (0xC0009, 1), (0xC000B, 1), (0xC0011, 1), (0xC0021, 10)]),
    (340, 0xF1A889B8, 0xC7AF79E8, &[(0x10000, 8), (0x20000, 18), (0x30000, 15), (0x40000, 15), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80019, 1), (0xC0009, 1), (0xC000B, 1), (0xC0011, 1), (0xC0021, 10), (0x8000A, 1), (0x80013, 1), (0xC0004, 2), (0xC000D, 1), (0xC0018, 2), (0xC001C, 1), (0xA0AA7, 1), (0xA0AAA, 1), (0xA0AA9, 1), (0xA0232, 1), (0xA0231, 1), (0xA022A, 1), (0xA0234, 1)]),
    (350, 0x102B6C7A, 0x5ADC9F2D, &[(0x10000, 1), (0x20000, 23), (0x30000, 15), (0x40000, 20), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80016, 1), (0xC002C, 10)]),
    (350, 0x102B6C7A, 0x5ADC9F2D, &[(0x10000, 1), (0x20000, 23), (0x30000, 15), (0x40000, 20), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80016, 1), (0xC002C, 10), (0xA0150, 3), (0xA0139, 1)]),
    (360, 0xBF08D3D8, 0xB6425F56, &[(0x10000, 5), (0x20000, 23), (0x30000, 15), (0x40000, 11), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90001, 1), (0x80015, 1), (0xC0012, 1), (0xC001B, 10)]),
    (380, 0x5490CC8F, 0x4895E638, &[(0x10000, 2), (0x20000, 22), (0x30000, 15), (0x40000, 19), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80015, 1), (0xC001C, 10)]),
    (390, 0x17EA5C32, 0xFACDC532, &[(0x10000, 2), (0x20000, 21), (0x30000, 15), (0x40000, 23), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90000, 2), (0x80022, 1), (0xC001C, 1), (0xC000E, 1), (0xC0028, 1), (0xC002A, 10)]),
    (400, 0x0DA53B94, 0x9CE11A36, &[(0x10000, 10), (0x20000, 22), (0x30000, 14), (0x40000, 22), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90000, 1), (0x90008, 1), (0x80018, 1), (0xC0025, 10)]),
    (400, 0x3375A6F1, 0xBFC00F66, &[(0x10000, 10), (0x20000, 18), (0x30000, 14), (0x40000, 22), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90000, 1), (0x90008, 1), (0x80018, 1), (0xC0025, 10)]),
    (400, 0x3375A6F1, 0xBFC00F66, &[(0x10000, 10), (0x20000, 18), (0x30000, 14), (0x40000, 22), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90008, 1), (0x80018, 1), (0xC0025, 10)]),
    (400, 0x3375A6F1, 0xBFC00F66, &[(0x10000, 10), (0x20000, 18), (0x30000, 14), (0x40000, 22), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90000, 1), (0x90008, 1), (0x8000D, 2), (0x80011, 1), (0x80010, 1), (0x80012, 1), (0x8000F, 1), (0x80014, 1), (0x80017, 1), (0x80013, 1), (0x80016, 1), (0x80018, 1), (0x8001A, 4), (0x8001F, 1), (0x80021, 2), (0xC000F, 1), (0xC0025, 11)]),
    (410, 0x23ADA720, 0x99049084, &[(0x10000, 7), (0x20000, 23), (0x30000, 15), (0x40000, 30), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80012, 1), (0xC0022, 10)]),
    (440, 0x42DDA844, 0xD97F3360, &[(0x10000, 4), (0x20000, 27), (0x30000, 15), (0x40000, 29), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90004, 1), (0xA000D, 1), (0x8000D, 1), (0xC0016, 10)]),
    (440, 0xBCAFBE41, 0x1069A130, &[(0x10000, 4), (0x20000, 23), (0x30000, 15), (0x40000, 29), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90004, 1), (0xA000D, 1), (0x8000D, 1), (0xC0016, 10)]),
    (470, 0x1CC05515, 0xD24C4423, &[(0x10000, 9), (0x20000, 23), (0x30000, 15), (0x40000, 28), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80010, 1), (0xC001D, 10)]),
    (470, 0x9CD05A78, 0xBD083C18, &[(0x10000, 16), (0x20000, 24), (0x30000, 17), (0x40000, 60), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80010, 1), (0xC001D, 10)]),
    (480, 0x16C1599C, 0x8DBABDD8, &[(0x10000, 11), (0x20000, 26), (0x30000, 17), (0x40000, 67), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80001, 1), (0xC0023, 10)]),
    (480, 0x65DC145C, 0x169C79EE, &[(0x10000, 6), (0x20000, 23), (0x30000, 15), (0x40000, 35), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80001, 1), (0xC0023, 10)]),
    (480, 0x79DE9994, 0x8DBABDD8, &[(0x10000, 11), (0x20000, 26), (0x30000, 17), (0x40000, 67), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80001, 1), (0xC0023, 10)]),
    (480, 0xC0796B00, 0x8DBABDD8, &[(0x10000, 11), (0x20000, 26), (0x30000, 17), (0x40000, 67), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80001, 1), (0xC0023, 10)]),
    (490, 0x55478205, 0xE9446830, &[(0x10000, 2), (0x20000, 23), (0x30000, 15), (0x40000, 21), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0xA0012, 1), (0x8000E, 1), (0xC0012, 10)]),
    (500, 0xF025A6FA, 0x080BB536, &[(0x10000, 2), (0x20000, 24), (0x30000, 15), (0x40000, 25), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0xA0012, 1), (0x80001, 1), (0xC0013, 1), (0xC0015, 1), (0xC0014, 1), (0xC0016, 7)]),
    (520, 0x31DA07AB, 0x91120966, &[(0x10000, 2), (0x20000, 23), (0x30000, 15), (0x40000, 30), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80001, 1), (0xC0011, 10), (0xC001C, 1)]),
    (580, 0x2B6B853E, 0xA65526A0, &[(0x10000, 6), (0x20000, 26), (0x30000, 15), (0x40000, 28), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80013, 1), (0xC0014, 10)]),
    (580, 0xF1197F82, 0xB2401208, &[(0x10000, 6), (0x20000, 20), (0x30000, 15), (0x40000, 28), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80013, 1), (0xC0014, 10)]),
    (590, 0x2915FE0F, 0xE8DB1556, &[(0x10000, 2), (0x20000, 23), (0x30000, 15), (0x40000, 30), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x80012, 1), (0xC0014, 10)]),
    (600, 0xA468CD10, 0x72E8B95A, &[(0x10000, 2), (0x20000, 24), (0x30000, 15), (0x40000, 20), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x8000A, 1), (0xC000E, 10)]),
    (703, 0x43B0550F, 0xAD791A25, &[(0x10000, 5), (0x20000, 27), (0x30000, 15), (0x40000, 43), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x8000B, 1), (0xC000C, 1), (0xC000B, 1), (0xC000D, 1), (0xC000A, 1)]),
    (706, 0x5FA1851B, 0xA5BB725C, &[(0x10000, 5), (0x20000, 28), (0x30000, 17), (0x40000, 42), (0x50000, 3), (0x70000, 18), (0x60000, 9), (0x80013, 1), (0xC000D, 1), (0xC000F, 1)]),
    (720, 0x6B465319, 0xB965B7EC, &[(0x10000, 2), (0x20000, 23), (0x30000, 15), (0x40000, 18), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0xA0012, 1), (0x80012, 1), (0xC000D, 10)]),
    (720, 0x6B465319, 0xB965B7EC, &[(0x10000, 2), (0x20000, 23), (0x30000, 15), (0x40000, 18), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0xA0012, 1), (0x8000F, 6), (0x80019, 1), (0xC0018, 1), (0xC000D, 11)]),
    (730, 0x06E51BE7, 0x7E0A71BE, &[(0x10000, 16), (0x20000, 24), (0x30000, 17), (0x40000, 85), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10)]),
    (730, 0x510B9536, 0x0062BF8E, &[(0x10000, 16), (0x20000, 27), (0x30000, 17), (0x40000, 85), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10)]),
    (730, 0x59A2A65C, 0x28B2EDCE, &[(0x10000, 11), (0x20000, 24), (0x30000, 15), (0x40000, 64), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10)]),
    (730, 0x59A2A65C, 0x28B2EDCE, &[(0x10000, 11), (0x20000, 24), (0x30000, 15), (0x40000, 64), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10), (0xC0047, 1), (0xAF82B, 1), (0x1000B, 1)]),
    (730, 0x59A2A65C, 0x28B2EDCE, &[(0x10000, 11), (0x20000, 24), (0x30000, 15), (0x40000, 64), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10), (0xC000A, 1), (0xC0012, 1), (0xC0047, 1), (0xB01A6, 1), (0xA00C8, 1)]),
    (730, 0x8A039737, 0x0062BF8E, &[(0x10000, 16), (0x20000, 27), (0x30000, 17), (0x40000, 85), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10)]),
    (730, 0xA688EA39, 0x0062BF8E, &[(0x10000, 16), (0x20000, 27), (0x30000, 17), (0x40000, 85), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0x90005, 1), (0xA0011, 1), (0x80014, 1), (0x80001, 1), (0xC0045, 1), (0xC0019, 10)]),
    (740, 0x6616ACC9, 0x6B3F48FA, &[(0x10000, 2), (0x20000, 24), (0x30000, 15), (0x40000, 22), (0x50000, 3), (0x70000, 19), (0x60000, 9), (0xA0011, 1), (0x80011, 1), (0xC000C, 10)]),
];

/// FNV-1a over the maximum and price of a palette's quotas.
fn price_list<'a>(quotas: impl Iterator<Item = &'a H3Quota>) -> u32 {
    quotas.fold(0x811C_9DC5, |h, q| std::iter::once(q.maximum_allowed).chain(q.price.to_bits().to_be_bytes()).fold(h, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193)))
}

/// Give a version 12 variant's quotas MCC's definitions, and the version that goes with them. The
/// palette is the one with the variant's checksum, or else the map's whose maximums and prices are
/// the variant's, all of them in order: many files carry `F2697AA7`, a placeholder (left out; MCC's
/// own variants have it on four maps, with those maps' ordinary palettes).
fn translate(v: &mut H3Variant) -> Result<()> {
    let sandbox = |runs: &[(u32, u32)]| runs.iter().take_while(|r| r.0 >> 16 <= 7).map(|r| r.1 as usize).sum::<usize>();
    let total = |runs: &[(u32, u32)]| runs.iter().map(|r| r.1 as usize).sum::<usize>();
    if !v.quotas.is_empty() {
        let fits = |by_checksum: bool| PALETTES.iter().filter(|p| p.0 == v.map_id && v.quotas.len() >= sandbox(p.3)
            && if by_checksum { p.1 == v.checksum } else { p.2 == price_list(v.quotas[..sandbox(p.3)].iter()) }).collect::<Vec<_>>();
        let mut found = fits(true);
        if found.is_empty() { found = fits(false); }
        let Some(p) = found.iter().find(|p| total(p.3) == v.quotas.len()).or(found.first()) else {
            bail!("this Xbox 360 variant was made for a version of map {} (object list {:08X}) that MCC does not have", v.map_id, v.checksum);
        };
        let mut defs = p.3.iter().flat_map(|&(first, n)| first..first + n);
        for q in v.quotas.iter_mut() { q.definition = defs.next().unwrap_or(u32::MAX); }
    }
    v.version = H3_VARIANT_VERSION;
    Ok(())
}

struct Mem<'a>(&'a [u8]);
impl Mem<'_> {
    fn a<const N: usize>(&self, o: usize) -> [u8; N] { self.0[o..o + N].try_into().unwrap() }
    fn u8(&self, o: usize) -> u8 { self.0[o] }
    fn u16(&self, o: usize) -> u16 { u16::from_be_bytes(self.a(o)) }
    fn u32(&self, o: usize) -> u32 { u32::from_be_bytes(self.a(o)) }
    fn u64(&self, o: usize) -> u64 { u64::from_be_bytes(self.a(o)) }
    fn f32(&self, o: usize) -> f32 { f32::from_bits(self.u32(o)) }
    fn v3(&self, o: usize) -> [f32; 3] { [self.f32(o), self.f32(o + 4), self.f32(o + 8)] }
    fn cstr(&self, o: usize, max: usize) -> String {
        let b: Vec<u8> = self.0[o..o + max].iter().copied().take_while(|c| *c != 0).collect();
        String::from_utf8(b).unwrap_or_else(|e| e.as_bytes().iter().map(|c| *c as char).collect())
    }
    fn wstr(&self, o: usize, max: usize) -> String {
        let u: Vec<u16> = (0..max).map(|k| self.u16(o + 2 * k)).take_while(|c| *c != 0).collect();
        String::from_utf16_lossy(&u)
    }
}

/// The variant in a console chunk (header included), as MCC's version 13.
fn read_image(chunk: &[u8]) -> Result<H3Variant> {
    let m = Mem(&chunk[16..]);
    let version = m.u16(0xF8);
    if version != 12 { bail!("this is an Xbox 360 Halo 3 variant of version {version}; only version 12 is known"); }
    let (nso, nvo, nq) = (m.u16(0xFA), m.u16(0xFC), m.u16(0xFE));
    if nvo as usize > H3_SLOTS || nso > nvo || nq as usize > H3_QUOTA_SLOTS { bail!("counts out of range: {nso} / {nvo} objects, {nq} quotas"); }
    let (map_id, checksum) = (m.u32(0x100), m.u32(0x12C));
    let bounds: [f32; 6] = std::array::from_fn(|k| m.f32(0x104 + 4 * k));
    if !bounds.iter().all(|v| v.is_finite()) { bail!("world bounds {bounds:?} are not finite"); }
    let header = H3ContentHeader {
        unique_id: m.u64(0), name: m.wstr(8, 16), description: m.cstr(0x28, 128), author: m.cstr(0xA8, 16),
        file_type: m.u32(0xB8) as i32, author_is_online: m.u8(0xBC) != 0, author_xuid: m.u64(0xC0), size_bytes: m.u64(0xC8), date: m.u64(0xD0),
        length_seconds: m.u32(0xD8), campaign_id: m.u32(0xDC) as i32, map_id: m.u32(0xE0), game_engine_type: m.u32(0xE4),
        campaign_difficulty: m.u32(0xE8) as i32, hopper_id: m.u16(0xEC), game_id: m.u64(0xF0),
    };
    let mut objects = Vec::new();
    for slot in 0..nvo as usize {
        let e = 0x130 + slot * SLOT;
        let flags = m.u16(e);
        if flags & 0x3FF == 0 { continue; } // the engine's own writer's rule for an empty slot (sub_1800B8E9C)
        let parent = m.u64(e + 0x34);
        let mut o = H3VariantObject { slot, flags, quota: m.u32(e + 0xC) as i32, parent: (parent != u64::MAX).then_some(parent), placed: flags & 2 != 0,
            pos: [0.0; 3], fwd: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pos_q: [0; 3], up_is_global: true, up_q: 0, angle_q: 0, boundary_q: [0; 4],
            object_type: 0, mp_flags: 0, game_engine_flags: 0, shared_storage: 0, spawn_time: 0, team: 0, boundary_shape: 0, boundary: [0.0; 4] };
        if o.placed {
            let (pos, fwd, up) = (m.v3(e + 0x10), m.v3(e + 0x1C), m.v3(e + 0x28));
            if !pos.iter().chain(&fwd).chain(&up).all(|v| v.is_finite()) { bail!("object {slot} has no valid position"); }
            o.set_pose(pos, Vec3::from(fwd), Vec3::from(up), bounds);
            o.game_engine_flags = m.u16(e + 0x3C);
            o.mp_flags = m.u8(e + 0x3E);
            o.team = m.u8(e + 0x3F);
            o.shared_storage = m.u8(e + 0x40);
            o.spawn_time = m.u8(e + 0x41);
            o.object_type = m.u8(e + 0x42);
            let [width, length, top, bottom]: [f32; 4] = std::array::from_fn(|k| m.f32(e + 0x44 + 4 * k));
            let shape = m.u8(e + 0x43);
            o.set_boundary(shape, match shape { 1 => [width, 0.0, 0.0, 0.0], 2 => [width, top, bottom, 0.0], 3 => [width, length, top, bottom], _ => [0.0; 4] });
        }
        objects.push(o);
    }
    let quotas = (0..nq as usize).map(|k| {
        let e = 0xD34C + 12 * k;
        H3Quota { definition: m.u32(e), minimum: m.u8(e + 4), maximum: m.u8(e + 5), placed_on_map: m.u8(e + 6), maximum_allowed: m.u8(e + 7), price: m.f32(e + 8) }
    }).collect();
    let mut v = H3Variant { extras: Vec::new(), header, chunk_major: H3_MVAR_CHUNK_VERSION, chunk_minor: 1, version: H3_VARIANT_VERSION, checksum,
        num_scenario_objects: nso, num_variant_objects: nvo, num_quotas: nq, map_id, built_in: m.u8(0x129) != 0, bounds, game_engine_subtype: m.u32(0x11C),
        maximum_budget: m.f32(0x120), spent_budget: m.f32(0x124), objects, type_start: std::array::from_fn(|k| m.u16(0xD330 + 2 * k) as i16), quotas,
        mcc_map_id: None, end_bit: 0 };
    translate(&mut v)?;
    Ok(v)
}

/// An (unzipped) Xbox 360 variant file as the file MCC would have: `_blf`, `athr`, packed `mvar`,
/// `_eof`. None when `data` is anything else.
pub fn to_mcc(data: &[u8]) -> Option<Result<Vec<u8>>> {
    // packed already, but still version 12: only the quotas' definitions are the 360's
    if let Some((body, H3_MVAR_CHUNK_VERSION, _)) = blf_h3_mvar_chunk(data) {
        let mut v = parse_h3_payload_as_stored(body).ok()?;
        if v.version != 12 { return None; }
        return Some(translate(&mut v).and_then(|()| rebuild_h3_file(data, &v, &v.objects, None)));
    }
    let mut at = 0;
    loop {
        let head = data.get(at..at + 12)?;
        let size = u32::from_be_bytes(head[4..8].try_into().unwrap()) as usize;
        if &head[..4] == b"mapv" { break; }
        if size < 12 || &head[..4] == b"_eof" { return None; }
        at += size;
    }
    let chunk = data.get(at..at + CHUNK_SIZE)?;
    Some((|| {
        let v = read_image(chunk)?;
        let packed = encode_h3_payload(&v, &v.objects, None)?;
        let mut out = Vec::with_capacity(packed.len() + 160);
        let mut put = |magic: &[u8; 4], major: u16, minor: u16, body: &[u8]| {
            out.extend_from_slice(magic);
            out.extend_from_slice(&(body.len() as u32 + 12).to_be_bytes());
            out.extend_from_slice(&major.to_be_bytes());
            out.extend_from_slice(&minor.to_be_bytes());
            out.extend_from_slice(body);
            out.len() as u32
        };
        // the three small chunks as every shipped MCC variant has them
        let mut blf = [0u8; 36];
        blf[..2].copy_from_slice(&[0xFF, 0xFE]);
        blf[2..13].copy_from_slice(b"map variant");
        put(b"_blf", 1, 2, &blf);
        let mut athr = [0u8; 68];
        athr[16..24].fill(0xFF);
        athr[24..41].copy_from_slice(b"untracked version");
        put(b"athr", 3, 1, &athr);
        let end = put(b"mvar", H3_MVAR_CHUNK_VERSION, 1, &packed);
        let mut eof = [0u8; 5];
        eof[..4].copy_from_slice(&end.to_be_bytes());
        put(b"_eof", 1, 1, &eof);
        Ok(out)
    })())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `v` as the 360 stored it, quotas under made-up tag datums.
    fn image(v: &H3Variant) -> Vec<u8> {
        let mut b = vec![0u8; CHUNK_SIZE];
        b[..4].copy_from_slice(b"mapv");
        b[4..8].copy_from_slice(&(CHUNK_SIZE as u32).to_be_bytes());
        b[8..12].copy_from_slice(&[0, 12, 0, 1]);
        let m = &mut b[16..];
        let mut put = |o: usize, x: &[u8]| m[o..o + x.len()].copy_from_slice(x);
        for (k, c) in v.header.name.encode_utf16().enumerate() { put(8 + 2 * k, &c.to_be_bytes()); }
        put(0x28, v.header.description.as_bytes());
        put(0xE0, &v.header.map_id.to_be_bytes());
        for (k, n) in [12, v.num_scenario_objects, v.num_variant_objects, v.num_quotas].into_iter().enumerate() { put(0xF8 + 2 * k, &n.to_be_bytes()); }
        put(0x100, &v.map_id.to_be_bytes());
        for k in 0..6 { put(0x104 + 4 * k, &v.bounds[k].to_be_bytes()); }
        put(0x120, &v.maximum_budget.to_be_bytes());
        put(0x124, &v.spent_budget.to_be_bytes());
        put(0x12C, &v.checksum.to_be_bytes());
        for o in &v.objects {
            let e = 0x130 + o.slot * SLOT;
            put(e, &o.flags.to_be_bytes());
            put(e + 0xC, &o.quota.to_be_bytes());
            for (k, x) in o.pos.iter().chain(&o.fwd).chain(&o.up).enumerate() { put(e + 0x10 + 4 * k, &x.to_be_bytes()); }
            put(e + 0x34, &o.parent.unwrap_or(u64::MAX).to_be_bytes());
            put(e + 0x3C, &o.game_engine_flags.to_be_bytes());
            put(e + 0x3E, &[o.mp_flags, o.team, o.shared_storage, o.spawn_time, o.object_type, o.boundary_shape]);
            let q = o.boundary;
            for (k, x) in (if o.boundary_shape == 2 { [q[0], 0.0, q[1], q[2]] } else { q }).iter().enumerate() { put(e + 0x44 + 4 * k, &x.to_be_bytes()); }
        }
        for (k, t) in v.type_start.iter().enumerate() { put(0xD330 + 2 * k, &t.to_be_bytes()); }
        for (k, q) in v.quotas.iter().enumerate() {
            put(0xD34C + 12 * k, &(0xE174_0000 + k as u32 * 0x0001_0001).to_be_bytes());
            put(0xD350 + 12 * k, &[q.minimum, q.maximum, q.placed_on_map, q.maximum_allowed]);
            put(0xD354 + 12 * k, &q.price.to_be_bytes());
        }
        b
    }

    /// Every shipped variant put into the 360's layout comes back with the same objects and palette.
    #[test]
    fn console_variants_convert_to_the_shipped_ones() {
        let (mut n, mut objects) = (0, 0);
        for p in shipped_variants() {
            let data = crate::mvar::read_expanded(&p).unwrap();
            let (body, _, _) = blf_h3_mvar_chunk(&data).unwrap();
            let v = parse_h3_payload_as_stored(body).unwrap();
            if v.version != H3_VARIANT_VERSION || v.num_quotas == 0 { continue; }
            let name = p.display();
            let got = parse_h3_payload_as_stored(blf_h3_mvar_chunk(&to_mcc(&image(&v)).expect("recognised").unwrap()).unwrap().0).unwrap();
            assert_eq!((got.version, got.map_id, got.checksum, got.bounds, got.type_start), (v.version, v.map_id, v.checksum, v.bounds, v.type_start), "{name}");
            assert_eq!((&got.header.name, &got.header.description), (&v.header.name, &v.header.description), "{name}");
            assert_eq!(got.objects.len(), v.objects.len(), "{name}");
            for (a, b) in got.objects.iter().zip(&v.objects) {
                assert_eq!((a.slot, a.flags, a.quota, a.parent, a.placed, a.pos_q), (b.slot, b.flags, b.quota, b.parent, b.placed, b.pos_q), "{name}");
                assert_eq!((a.object_type, a.mp_flags, a.game_engine_flags, a.shared_storage, a.spawn_time, a.team), (b.object_type, b.mp_flags, b.game_engine_flags, b.shared_storage, b.spawn_time, b.team), "{name}");
                assert_eq!((a.boundary_shape, a.boundary_q), (b.boundary_shape, b.boundary_q), "{name}");
                assert!(Vec3::from(a.fwd).dot(Vec3::from(b.fwd)) > 0.9999 && Vec3::from(a.up).dot(Vec3::from(b.up)) > 0.9999, "{name} slot {}", a.slot);
                objects += a.placed as usize;
            }
            // past the palette the order is the variant's own, so only the palette's part is pinned
            for (k, (a, b)) in got.quotas.iter().zip(&v.quotas).enumerate().take_while(|(_, (_, b))| b.kind() <= 7) { assert_eq!(a, b, "{name} quota {k}"); }
            n += 1;
        }
        eprintln!("{n} variants, {objects} placed objects");
        assert!(n == 0 || n > 200);
    }

    #[test]
    fn unknown_palettes_and_other_files_are_left_alone() {
        assert!(to_mcc(b"_blf").is_none());
        let Some(p) = shipped_variants().into_iter().find(|p| p.ends_with("heavy_standoff_012.mvar")) else { return };
        let data = crate::mvar::read_expanded(&p).unwrap();
        assert!(to_mcc(&data).is_none(), "a packed file is not a console one");
        let v = parse_h3_payload_as_stored(blf_h3_mvar_chunk(&data).unwrap().0).unwrap();
        let out = to_mcc(&image(&v)).unwrap().unwrap();
        assert_eq!(out[..128], data[..128], "the `_blf` / `athr` chunks are the shipped ones");
        let mut other = v.clone();
        other.checksum ^= 1;
        assert!(to_mcc(&image(&other)).unwrap().is_ok(), "same prices, so the same palette");
        other.quotas[3].price += 1.0;
        assert!(to_mcc(&image(&other)).unwrap().is_err());
    }

    /// The packed version 12 form, without a usable checksum: every quota finds its definition again.
    #[test]
    fn packed_version_12_gets_its_palette_from_the_prices() {
        let (mut n, mut refused) = (0, 0);
        for p in shipped_variants() {
            let data = crate::mvar::read_expanded(&p).unwrap();
            let v = parse_h3_payload_as_stored(blf_h3_mvar_chunk(&data).unwrap().0).unwrap();
            if v.version != H3_VARIANT_VERSION || v.num_quotas == 0 { continue; }
            let mut old = v.clone();
            (old.version, old.checksum) = (12, 0xF269_7AA7);
            for (k, q) in old.quotas.iter_mut().enumerate() { q.definition = 0xE174_0000 + k as u32 * 0x0001_0001; }
            let old = rebuild_h3_file(&data, &old, &old.objects, None).unwrap();
            let Ok(new) = to_mcc(&old).expect("recognised") else { refused += 1; continue };
            let got = parse_h3_payload_as_stored(blf_h3_mvar_chunk(&new).unwrap().0).unwrap();
            assert_eq!((got.version, &got.objects), (H3_VARIANT_VERSION, &v.objects), "{}", p.display());
            for (k, (a, b)) in got.quotas.iter().zip(&v.quotas).enumerate().take_while(|(_, (_, b))| b.kind() <= 7) { assert_eq!(a, b, "{} quota {k}", p.display()); }
            n += 1;
        }
        eprintln!("{n} converted, {refused} refused (edited prices)");
        assert!(n == 0 && refused == 0 || n > 20 * refused);
    }

    /// Write the converted form of `HMS_H3_PROBE_MVAR` next to it (`<file>.mcc`), to check with another decoder.
    #[test]
    #[ignore]
    fn convert_probe() {
        let p = std::env::var("HMS_H3_PROBE_MVAR").unwrap();
        std::fs::write(format!("{p}.mcc"), crate::mvar::read_expanded(std::path::Path::new(&p)).unwrap()).unwrap();
    }
}
