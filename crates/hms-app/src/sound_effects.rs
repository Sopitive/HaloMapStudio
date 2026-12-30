//! The "Show sounds and effects" switch (View > Overlays, Halo 3): placed sound and effect scenery,
//! which the game shows no object for. Hidden pieces leave the rendered set and every way of
//! selecting in the viewport; the object list, the panels and saving are unchanged. Persisted.

const SETTING_FILE: &str = "sound_effects.txt";

/// The object classes the switch covers.
pub fn is_sound_or_effect(class: [u8; 4]) -> bool { matches!(&class, b"ssce" | b"efsc") }

/// Default shown: absent / unreadable = true.
pub fn load_setting() -> bool { crate::project::settings_dir().is_none_or(|d| load_from_dir(&d)) }

pub fn load_from_dir(dir: &std::path::Path) -> bool {
    std::fs::read_to_string(dir.join(SETTING_FILE)).ok().and_then(|s| crate::map_spawns::parse_flag(&s)).unwrap_or(true)
}

pub fn save_setting(on: bool) {
    if let Some(d) = crate::project::settings_dir() { save_to_dir(&d, on); }
}

pub fn save_to_dir(dir: &std::path::Path, on: bool) {
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(SETTING_FILE), if on { "1" } else { "0" });
}

#[cfg(test)]
mod tests {
    #[test]
    fn round_trips_and_defaults_to_shown() {
        let d = std::env::temp_dir().join(format!("hms-soundfx-{}", std::process::id()));
        assert!(super::load_from_dir(&d));
        for on in [false, true] { super::save_to_dir(&d, on); assert_eq!(super::load_from_dir(&d), on); }
        let _ = std::fs::remove_dir_all(&d);
        assert!(super::is_sound_or_effect(*b"ssce") && super::is_sound_or_effect(*b"efsc") && !super::is_sound_or_effect(*b"scen"));
    }
}
