//! Structured tools use the same script commands as the editor console.
use serde_json::{json, Value};

const FIELDS: &[&str] = &[
    "physics",
    "symmetry",
    "at_start",
    "hide_unless_required",
    "shortcut",
    "unique_spawn",
    "placement",
    "team",
    "color",
    "label",
    "spawnseq",
    "respawn",
    "scale",
    "shape",
    "radius",
    "width",
    "length",
    "top",
    "bottom",
    "b0",
    "b1",
    "b2",
    "b3",
    "cached_type",
    "clips",
    "channel",
    "passability",
    "location_name",
    "parent",
    "scaled",
    "shadow",
    "damage",
];

pub fn schema() -> Value {
    json!({
        "type":"object",
        "properties":{
            "datum":{"type":"string","description":"0x-prefixed hex or decimal datum from list_objects, or selection."},
            "field":{"type":"string","enum":FIELDS},
            "value":{"type":["string","number","boolean"],"description":"physics normal/fixed/phased; symmetry both/never/symmetric/asymmetric; at_start, hide_unless_required, shortcut, unique_spawn on/off; placement raw byte; team name or -1..8; color -1..7; label name or none; spawnseq -128..127; respawn 0..255 seconds; scale positive X330 multiplier; shape none/sphere/cylinder/box; dimensions in world units; b0..b3 0..2047; cached_type 0..31; clips 0..255 (type 1); channel/passability 0..31 (types 12..14); location_name -1..255 (type 19); parent source slot or -1; scaled/shadow on/off/default; damage default/minor/medium/major/destroyed."}
        },
        "required":["datum","field","value"],
        "additionalProperties":false
    })
}

pub fn datum(args: &Value) -> Result<String, String> {
    let s = args["datum"].as_str().ok_or("datum is required")?;
    let n = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => s.parse::<u32>(),
    }
    .map_err(|_| "expected decimal or 0x-prefixed datum")?;
    if n == 0 {
        return Err("use selection explicitly for a group edit".into());
    }
    Ok(format!("0x{n:08X}"))
}

pub fn set(args: &Value) -> Result<String, String> {
    let d = if args["datum"] == "selection" {
        "selection".into()
    } else {
        datum(args)?
    };
    let field = args["field"]
        .as_str()
        .filter(|s| FIELDS.contains(s))
        .ok_or("unknown property")?;
    let value = match &args["value"] {
        Value::Bool(b) => {
            if *b {
                "on".to_string()
            } else {
                "off".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::String(s) if !s.trim().is_empty() && !s.contains(['\n', '\r', '\0']) => s.clone(),
        _ => return Err("expected a single-line property value".into()),
    };
    let range = match field {
        "cached_type" => Some((0, 31)),
        "color" => Some((-1, 7)),
        "spawnseq" => Some((-128, 127)),
        "b0" | "b1" | "b2" | "b3" => Some((0, 2047)),
        _ => None,
    };
    if let Some((lo, hi)) = range {
        if !value.parse::<i32>().is_ok_and(|n| (lo..=hi).contains(&n)) {
            return Err(format!("{field} must be {lo}..{hi}"));
        }
    }
    Ok(format!("set {d} {field} {value}"))
}

#[test]
fn structured_edits() {
    let mut args = json!({"datum":"0xd0000001","field":"physics","value":"phased"});
    assert_eq!(set(&args).unwrap(), "set 0xD0000001 physics phased");
    args["value"] = json!("fixed\ndelete");
    assert!(set(&args).is_err());
    assert!(set(&json!({"datum":"1","field":"color","value":8})).is_err());
    assert_eq!(
        set(&json!({"datum":"selection","field":"at_start","value":false})).unwrap(),
        "set selection at_start off"
    );
}
