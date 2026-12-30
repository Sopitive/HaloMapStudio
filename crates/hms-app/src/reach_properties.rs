//! Reach placement fields shared by the interactive and batch script hosts.
use crate::mvar::*;

pub struct Properties<'a> {
    pub placement: &'a mut u8,
    pub clips: &'a mut u8,
    pub channel: &'a mut u8,
    pub passability: &'a mut u8,
    pub location: &'a mut u16,
    pub parent: &'a mut i32,
    pub cached_type: u8,
    pub slot: u16,
}

impl Properties<'_> {
    pub fn set(self, field: &str, value: &str) -> Result<(), String> {
        let int = |low, high| {
            value
                .parse::<i32>()
                .ok()
                .filter(|n| (low..=high).contains(n))
                .ok_or_else(|| format!("{field} must be {low}..{high}"))
        };
        match field {
            "clips" | "weapon_clips" if self.cached_type == 1 => *self.clips = int(0, 255)? as u8,
            "clips" | "weapon_clips" => {
                return Err("clips requires a weapon (cached_type 1)".into())
            }
            "channel" | "tele_channel" | "passability" | "tele_passability" => {
                if !(12..=14).contains(&self.cached_type) {
                    return Err(
                        "channel and passability require a teleporter (cached_type 12..14)".into(),
                    );
                }
                let target = if field.ends_with("channel") {
                    self.channel
                } else {
                    self.passability
                };
                *target = int(0, 31)? as u8;
            }
            "location_name" if self.cached_type == 19 => *self.location = int(-1, 255)? as u16,
            "location_name" => return Err("location_name requires cached_type 19".into()),
            "parent" | "spawn_rel" => {
                let slot = int(-1, 650)?;
                // haloreach.dll drops a parented record when it loads the variant (c_map_variant::
                // rebuild_from 0x18006C56B copies only records whose parent is -1) and never creates
                // one (0x18006EF15), so a parent can only be taken away. #reach-parent
                if slot >= 0 {
                    return Err("Reach does not load an object that has a parent: it would be missing in game. Only -1 (none) can be set".into());
                }
                *self.parent = -1;
            }
            _ => *self.placement = edit_flags(*self.placement, field, value)?,
        }
        Ok(())
    }
}

fn edit_flags(old: u8, field: &str, value: &str) -> Result<u8, String> {
    let lower = value.to_ascii_lowercase();
    let value = lower.as_str();
    let (mask, bits) = match field {
        "physics" => (
            PLACE_PHYSICS_MASK,
            match value {
                "normal" => 0,
                "fixed" => 0x40,
                "phased" => 0xc0,
                _ => return Err("physics must be normal, fixed or phased".into()),
            },
        ),
        "symmetry" => (
            PLACE_SYMMETRY_MASK,
            match value {
                "never" => 0,
                "symmetric" => PLACE_SYMMETRIC,
                "asymmetric" => PLACE_ASYMMETRIC,
                "both" => PLACE_SYMMETRY_MASK,
                _ => return Err("symmetry must be never, symmetric, asymmetric or both".into()),
            },
        ),
        "placement" => return value.parse().map_err(|_| "placement must be 0..255".into()),
        _ => {
            let mask = match field {
                "at_start" | "placed_at_start" => PLACE_NOT_AT_START,
                "hide_unless_required" => PLACE_HIDE_UNLESS_REQUIRED,
                "shortcut" => PLACE_IS_SHORTCUT,
                "unique_spawn" => PLACE_UNIQUE_SPAWN,
                _ => return Err(format!("unknown field '{field}'")),
            };
            let on = match value {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => return Err(format!("{field} must be on or off")),
            };
            (
                mask,
                if on ^ (mask == PLACE_NOT_AT_START) {
                    mask
                } else {
                    0
                },
            )
        }
    };
    Ok((old & !mask) | bits)
}

#[test]
fn placement_fields_are_independent() {
    for old in 0..=255 {
        for (mode, bits) in [("normal", 0), ("fixed", 64), ("phased", 192)] {
            assert_eq!(edit_flags(old, "physics", mode), Ok(old & 63 | bits));
        }
        assert_eq!(edit_flags(old, "at_start", "off"), Ok(old | 2));
        assert_eq!(edit_flags(old, "at_start", "on"), Ok(old & !2));
        assert_eq!(edit_flags(old, "symmetry", "both"), Ok(old | 12));
        // #placement-bits: the engine's own order, bit 0 first
        for (field, bit) in [("unique_spawn", 1), ("shortcut", 16), ("hide_unless_required", 32)] {
            assert_eq!(edit_flags(old, field, "on"), Ok(old | bit));
        }
        assert_eq!(edit_flags(old, "symmetry", "symmetric"), Ok(old & !12 | 4));
        assert_eq!(edit_flags(old, "symmetry", "asymmetric"), Ok(old & !12 | 8));
    }
    assert!(edit_flags(12, "physics", "floating").is_err());
}

// A cylinder stores only one horizontal dimension before its heights.
pub(crate) fn height_slot(shape: u8, bottom: bool) -> usize {
    let top = if shape == 2 { 1 } else { 2 };
    top + usize::from(bottom)
}

#[test]
fn reach_properties_height_slots() {
    assert_eq!([height_slot(2, false), height_slot(2, true)], [1, 2]);
    assert_eq!([height_slot(3, false), height_slot(3, true)], [2, 3]);
}
