//! `structure_physics` (`spdf`, 64 B at sbsp+0x40C) and `mopp_code_definition` (96 B): the parts of
//! the collision side of a structure that are DERIVED, not authored. Layouts: research note 05 s.2.5
//! (PROVEN on 38 stock + 12 Workshop MOPPs; re-checked by the `hms-app` gate on forge_halo).
//!
//! Pointers (block `ptr` fields, the vtable slot) are cache-writer business and stay zero here.

use crate::mopp::Mopp;

/// `k_minimum_physics_model_shape_reference_count` -- asserted by the engine at env-body creation.
pub const MOPP_REFCOUNT: u16 = 0x0080;
/// Padding the engine's Havok world box adds around the mopp bounds (`havok_world_new`).
pub const WORLD_PAD: f32 = 64.0;
/// `mopp bounds` = collision-vertex bbox -/+ this (measured 0.1001 on 5 maps).
pub const BOUNDS_MARGIN: f32 = 0.1;

/// The 96-byte `mopp_code_definition` for `mopp` (everything pointer-like zero).
/// +0x0A refcount 0x80; +0x20 offset xyz; +0x2C scale; +0x38 size; +0x3C capacity|DONT_DEALLOCATE;
/// +0x40 build type 0; +0x50 block count N (ptr zero).
pub fn mopp_code_definition(mopp: &Mopp) -> [u8; 96] {
    let mut d = [0u8; 96];
    d[0x0A..0x0C].copy_from_slice(&MOPP_REFCOUNT.to_le_bytes());
    for i in 0..3 {
        d[0x20 + 4 * i..0x24 + 4 * i].copy_from_slice(&mopp.info.offset[i].to_le_bytes());
    }
    d[0x2C..0x30].copy_from_slice(&mopp.info.scale.to_le_bytes());
    let n = mopp.code.len() as u32;
    d[0x38..0x3C].copy_from_slice(&n.to_le_bytes());
    d[0x3C..0x40].copy_from_slice(&(n | 0x8000_0000).to_le_bytes());
    d[0x50..0x54].copy_from_slice(&n.to_le_bytes());
    d
}

/// The 64-byte `structure_physics` struct: `mopp_code` block count 1 at +0x00, mopp bounds at
/// +0x10 / +0x1C; breakable mopp / key table blocks empty (count 0).
pub fn structure_physics(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> [u8; 64] {
    let mut s = [0u8; 64];
    s[0..4].copy_from_slice(&1u32.to_le_bytes());
    for i in 0..3 {
        s[0x10 + 4 * i..0x14 + 4 * i].copy_from_slice(&(bounds_min[i] - BOUNDS_MARGIN).to_le_bytes());
        s[0x1C + 4 * i..0x20 + 4 * i].copy_from_slice(&(bounds_max[i] + BOUNDS_MARGIN).to_le_bytes());
    }
    s
}

/// Size of the sbsp `leaves` block (+0x64): count equals the collision leaf count and the element
/// is 2 bits (7/7 BSPs checked). Zero-filled is correct for single-cluster levels; the multi-cluster
/// values are UNRESOLVED.
pub fn leaves_block_bytes(collision_leaf_count: usize) -> usize {
    collision_leaf_count.div_ceil(4)
}

/// The Havok world AABB the engine derives from the mopp bounds (`hard_floor.rs`).
pub fn havok_world_box(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (bounds_min.map(|x| x - BOUNDS_MARGIN - WORLD_PAD), bounds_max.map(|x| x + BOUNDS_MARGIN + WORLD_PAD))
}


// ---- scenario trigger-volume MOPP checksum (scnr+0x4E0 element +0x00) ----------------------------

/// Running CRC-32 as the engine's `sub_1401B55D0` computes it: reflected 0xEDB88320, the caller
/// supplies the seed (0xFFFFFFFF) and there is NO final xor.
pub fn crc_update(mut crc: u32, data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut v = i as u32;
            for _ in 0..8 {
                v = if v & 1 == 0 { v >> 1 } else { (v >> 1) ^ 0xEDB8_8320 };
            }
            *e = v;
        }
        t
    });
    for &b in data {
        crc = (crc >> 8) ^ t[((b as u32 ^ crc) & 0xFF) as usize];
    }
    crc
}

/// One scenario trigger volume as the checksum sees it: the 0x7C-byte element, its name, and the raw
/// bytes of its two sub-blocks (element +0x44: 0x14-byte entries; +0x50: 0x70-byte entries).
pub struct TrigVolume<'a> {
    pub name: &'a str,
    pub elem: &'a [u8],
    pub sub14: &'a [u8],
    pub sub70: &'a [u8],
}

/// `scenario_trigger_volumes.cpp` `sub_140158B30` (decompiled): the value stored next to the
/// trigger-volume MOPP; the engine rebuilds the MOPP when it differs.
pub fn trigger_volume_checksum(volumes: &[TrigVolume]) -> u32 {
    let mut c = crc_update(0xFFFF_FFFF, &1u32.to_le_bytes());
    for v in volumes {
        let e = v.elem;
        c = crc_update(c, v.name.as_bytes());
        for (o, n) in [(0x10, 12), (0x1C, 12), (0x28, 12), (0x34, 12), (0x40, 4)] {
            c = crc_update(c, &e[o..o + n]);
        }
        c = crc_update(c, v.sub14);
        c = crc_update(c, v.sub70);
        let flag = (u16::from_le_bytes([e[4], e[5]]) != 0xFFFF) as u8;
        c = crc_update(c, &[flag]);
        c = crc_update(c, &e[0x0C..0x0E]);
        c = crc_update(c, &e[0x5C..0x74]);
        c = crc_update(c, &e[0x74..0x78]);
        c = crc_update(c, &e[0x78..0x7A]);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mopp::{Info, Mopp};
    #[test]
    fn definition_fields() {
        let m = Mopp { info: Info { offset: [1.0, 2.0, 3.0], scale: 4.0 }, code: vec![0; 1000] };
        let d = mopp_code_definition(&m);
        assert_eq!(u16::from_le_bytes([d[0x0A], d[0x0B]]), 0x80);
        assert_eq!(u32::from_le_bytes(d[0x38..0x3C].try_into().unwrap()), 1000);
        assert_eq!(u32::from_le_bytes(d[0x3C..0x40].try_into().unwrap()), 1000 | 0x8000_0000);
        assert_eq!(f32::from_le_bytes(d[0x2C..0x30].try_into().unwrap()), 4.0);
        assert_eq!(leaves_block_bytes(882), 221);
        assert_eq!(leaves_block_bytes(117_922), 29_481);
    }
}
