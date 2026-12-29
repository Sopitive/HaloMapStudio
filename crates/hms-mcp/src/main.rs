//! hms-mcp — a Model Context Protocol (stdio) server that lets an LLM agent drive the Halo Map
//! Studio forge editor. It is a thin bridge:
//!
//!   LLM client  ⇄  (JSON-RPC over stdio)  ⇄  hms-mcp  ⇄  (TCP frame)  ⇄  hms-app cmd_server  ⇄  App::run_script
//!
//! Running hms-mcp in the editor's own process is impossible (egui/eframe own stdio and the App
//! state is not Send), so the executor lives in hms-app behind a localhost TCP server and this
//! binary forwards tool calls to it. The whole editor command grammar is reachable through the
//! `forge_script` tool; `list_palette`/`list_objects` are discovery conveniences; `place_object`
//! is a structured shortcut.
//!
//! Config: env `HMS_CMD_PORT` (default 47800) or `HMS_MCP_TARGET=host:port` selects the editor.

mod properties;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

const PROTOCOL_VERSION: &str = "2024-11-05";

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    let reader = stdin.lock();
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                // Parse error with no id we can echo — emit a generic JSON-RPC error.
                send(&mut out, &json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
                continue;
            }
        };
        // Notifications carry no id and get no response.
        let id = msg.get("id").cloned();
        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
        match method {
            "initialize" => {
                let client_ver = msg
                    .get("params")
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(PROTOCOL_VERSION)
                    .to_string();
                reply(&mut out, id, json!({
                    "protocolVersion": client_ver,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": { "name": "hms-mcp", "version": env!("CARGO_PKG_VERSION") }
                }));
            }
            "notifications/initialized" | "initialized" => { /* no response */ }
            "ping" => reply(&mut out, id, json!({})),
            "tools/list" => reply(&mut out, id, json!({ "tools": tool_defs() })),
            "tools/call" => {
                let params = msg.get("params").cloned().unwrap_or(Value::Null);
                match handle_tool_call(&params) {
                    Ok(text) => reply(&mut out, id, tool_result(&text, false)),
                    Err(text) => reply(&mut out, id, tool_result(&text, true)),
                }
            }
            "" => { /* response/unknown with no method — ignore */ }
            other => {
                if id.is_some() {
                    reply_err(&mut out, id, -32601, &format!("method not found: {other}"));
                }
            }
        }
    }
}

/// Tool catalog advertised to the agent.
fn tool_defs() -> Value {
    let grammar = "\
One command per line ('#'/'//' = comment):\n\
  place <name|#idx> [at X Y Z | rel <datum> DX DY DZ | onface <datum> <dir> | camera]\n\
  move <datum> DX DY DZ | moveto <datum> X Y Z | rotate <datum> <x|y|z> DEG\n\
  set <datum> <field> <value>   fields: team color label spawnseq scale cached_type respawn shape physics symmetry at_start placement clips channel passability parent\n\
                                shape = none|sphere|cylinder|box\n\
  select <datum|all|none> | delete [datum] | camera <to|lookat X Y Z|spawn|frame>\n\
  loadmap <name|path> | loadvariant <path> | screenshot <path|dir> [WxH] | wait\n\
  mapid [current|<mapname>|variant <path>]\n\
  list palette [f] | list maps [f] | list variants [current|<id>|map <name>|all] [f]\n\
  list objects [type <t>] [name <s>] [label <s>] | list types | get <datum> | echo <text>\n\
  foreach <variants…|maps…|objects…> as $v … end   ($v=item, $stem=file stem, $idx=index)\n\
Direction tokens: +x -x +y -y +z -z (aliases north/south/east/west/up/down).\n\
Datums are hex like 0xD8000001 (from 'list objects'). Use local palette min/max offsets in Halo world units.\n\
NOTE: this MCP server drives the LIVE editor window (map loads stream over frames, so a\n\
loadmap→screenshot chain may capture mid-load). For deterministic batch capture, run the\n\
headless CLI instead: hms-app --script <file>  (loads synchronously; foreach batches variants).";
    json!([
        {
            "name": "forge_script",
            "description": format!("Run one or more Halo Map Studio forge editor commands. Returns a per-line output log. The whole run is a single undo step.\n\nGrammar:\n{grammar}\n\nTypical flow: 'list palette block' to find an object, then 'place <name> at X Y Z', then 'list objects' to get its datum, then 'set <datum> color 1' etc."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string", "description": "Newline-separated commands." }
                },
                "required": ["script"]
            }
        },
        {
            "name": "get_object",
            "description": "Inspect a placed object, including transform, world bounds when available, placement physics, spawn and type properties.",
            "inputSchema": {"type":"object","properties":{"datum":{"type":"string"}},"required":["datum"]}
        },
        {
            "name": "set_object_property",
            "description": "Edit a Reach object or the current selection. Use get_object to check the result. Physics controls placement, independent of the physics overlay. Use forge_script for batches and game-specific fields.",
            "inputSchema": properties::schema()
        },
        {
            "name": "list_palette",
            "description": "List placeable objects. Reach includes unscaled render size and min/max offsets from the pivot in local XYZ world units (X forward, Z up). For adjacent unrotated pieces use next origin = first origin + first max - next min along the join axis. Render bounds may differ from collision, especially markers and hidden objects. Optional case-insensitive name filter.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "filter": { "type": "string", "description": "Substring to match object names (optional)." }
                }
            }
        },
        {
            "name": "list_objects",
            "description": "List objects currently in the scene with their datum id and position. Use the datum with move/rotate/set/delete.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "cache_verify",
            "description": "Headless, no editor needed: verify a Halo Reach .map cache by recomputing its derivable fields (file size, section tiling, the three header/tag SHA-1s, string index, every resource page's inflate + CRC + SHA-1) and report per-check PASS/FAIL as JSON. Read-only. Runs `hms-app --cache verify <map> --json` (set HMS_APP to the hms-app path if it is not next to hms-mcp). Errors carry kind/field/offset/hint.",
            "inputSchema": { "type": "object", "properties": {
                "map": { "type": "string", "description": "Path to a Reach .map file." },
                "pages": { "type": "integer", "description": "Only check the first N own resource pages (faster; result says SAMPLED)." } }, "required": ["map"] }
        },
        {
            "name": "cache_rewrite",
            "description": "Headless: write a NEW copy of a Reach .map, optionally with same-size named tag edits (each needs the expected OLD value; refuses on mismatch), recompute the SHA-1 hashes, zero the signature (Workshop shape) and re-verify the output. The output path must not exist and must not be inside a game install. Use cache_peek first to read the old value. Returns the JSON report (changed fields, stages, output verification).",
            "inputSchema": { "type": "object", "properties": {
                "input": { "type": "string" }, "output": { "type": "string", "description": "NEW file path." },
                "patches": { "type": "array", "description": "Edits: tag is '#<index>' | 'group=scnr' | 'name=<tag name>'; type is f32|u32|u16|u8|hex; offset from the tag root struct (decimal or 0x..).",
                    "items": { "type": "object", "properties": { "tag": {"type":"string"}, "offset": {"type":"string"}, "type": {"type":"string"}, "old": {"type":"string"}, "new": {"type":"string"} }, "required": ["tag","offset","type","old","new"] } } },
                "required": ["input", "output"] }
        },
        {
            "name": "geom_verify",
            "description": "Headless, read-only: structural checks of every Reach lightmap-BSP render-geometry resource in a .map (control block and fixups regenerate byte-for-byte, buffer layout, index ranges, part tiling, bounds rows); `oracle` also decodes -> packs and compares with the stock bytes. Runs `hms-app --geom verify <map> --json`.",
            "inputSchema": { "type": "object", "properties": { "map": { "type": "string" }, "oracle": { "type": "boolean" } }, "required": ["map"] }
        },
        {
            "name": "geom_repack",
            "description": "Headless: decode a level's BSP geometry, re-pack it and write a NEW copy of the map (page re-deflated, hashes refreshed, output re-verified). Output path must not exist and must not be inside a game install. Not loaded in MCC. `room` true writes a synthetic closed room instead (decoder-level fixture, not a loadable level).",
            "inputSchema": { "type": "object", "properties": { "input": { "type": "string" }, "output": { "type": "string" }, "room": { "type": "boolean" }, "level": { "type": "integer", "description": "deflate level 1-9 (default 3)" } }, "required": ["input", "output"] }
        },
        {
            "name": "cache_peek",
            "description": "Headless, read-only: hex of `len` bytes at `offset` in a tag's root struct (tag = '#<index>' | 'group=<4cc>' | 'name=<tag name>'), to use as the expected old value for cache_rewrite.",
            "inputSchema": { "type": "object", "properties": { "map": {"type":"string"}, "tag": {"type":"string"}, "offset": {"type":"string"}, "len": {"type":"integer"} }, "required": ["map","tag","offset","len"] }
        },
        {
            "name": "tag_dump",
            "description": "Headless, read-only: decode a Halo Reach LOOSE source tag (HREK tags/**, e.g. a .scenario) into JSON using the layout embedded in the file. `path` selects a sub-tree like 'scenery[3]/object data/position' (names compare case/space-insensitively; repeated names are name#2). `depth` limits how many block/struct levels are expanded (default 2). `stream` is tag! (default), want (dependency list) or info (import info).",
            "inputSchema": { "type": "object", "properties": { "file": {"type":"string"}, "path": {"type":"string"}, "depth": {"type":"integer"}, "stream": {"type":"string"} }, "required": ["file"] }
        },
        {
            "name": "tag_verify",
            "description": "Headless, read-only: parse a loose Reach tag, check that every byte of the file is attributed to a chunk or field, and re-emit the data stream from the decoded tree to compare it byte-for-byte. Returns the JSON report (passed, unread_bytes, counts, failures).",
            "inputSchema": { "type": "object", "properties": { "file": {"type":"string"} }, "required": ["file"] }
        },
        {
            "name": "tag_layout",
            "description": "Headless, read-only: the layout embedded in a loose tag (structs, field offsets and sizes, enum options, block maxima). `struct` filters by name substring.",
            "inputSchema": { "type": "object", "properties": { "file": {"type":"string"}, "struct": {"type":"string"}, "stream": {"type":"string"} }, "required": ["file"] }
        },
        {
            "name": "scn_list",
            "description": "Headless, read-only: the 128 top-level blocks of a Reach .map's scenario tag (count, element size, engine max, authored/derived/passthrough kind, edit class). `check` also runs the structure gate (arrays inside their tag buffer, no overlaps). Runs `hms-app --scn list`.",
            "inputSchema": { "type": "object", "properties": { "map": {"type":"string"}, "check": {"type":"boolean"} }, "required": ["map"] }
        },
        {
            "name": "scn_get",
            "description": "Headless, read-only: typed, schema-named scenario data. `block` is a block name ('scenery', 'trigger volumes', 'player starting locations'...), optionally with [index], or 'root' for the scalar header fields. `field` picks a path like 'object data.position' or 'multiplayer data.megalo label'. Tag references are resolved to tag names, string ids to text.",
            "inputSchema": { "type": "object", "properties": { "map": {"type":"string"}, "block": {"type":"string"}, "field": {"type":"string"}, "depth": {"type":"integer"}, "limit": {"type":"integer"} }, "required": ["map", "block"] }
        },
        {
            "name": "scn_objects",
            "description": "Headless, read-only: every object placement in the scenario (scenery, crates, weapons, vehicles, equipment, bipeds, machines, controls, sound scenery, effect scenery...) with tag name, object name, position, rotation, flags. `type` filters (e.g. 'scenery').",
            "inputSchema": { "type": "object", "properties": { "map": {"type":"string"}, "type": {"type":"string"}, "limit": {"type":"integer"} }, "required": ["map"] }
        },
        {
            "name": "scn_lights",
            "description": "Headless, read-only: the scenario's light placements ('light volumes' block) with position and light data.",
            "inputSchema": { "type": "object", "properties": { "map": {"type":"string"} }, "required": ["map"] }
        },
        {
            "name": "place_object",
            "description": "Place a palette object by name (substring) or #index at an absolute world position. Returns the new object's datum.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Palette object name substring, or '#<index>'." },
                    "x": { "type": "number" }, "y": { "type": "number" }, "z": { "type": "number" }
                },
                "required": ["name", "x", "y", "z"]
            }
        }
    ])
}

/// Turn a tool call into a script string, forward it to the editor, return the output log.
fn handle_tool_call(params: &Value) -> Result<String, String> {
    let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(Value::Null);
    if name.starts_with("cache_") { return run_cache_tool(name, &args); }
    if name.starts_with("geom_") { return run_geom_tool(name, &args); }
    if name.starts_with("tag_") { return run_tag_tool(name, &args); }
    if name.starts_with("scn_") { return run_scn_tool(name, &args); }
    let script = match name {
        "forge_script" => args
            .get("script")
            .and_then(|s| s.as_str())
            .ok_or("forge_script requires a 'script' string")?
            .to_string(),
        "list_palette" => {
            let f = args.get("filter").and_then(|s| s.as_str()).unwrap_or("");
            format!("list palette {f}").trim().to_string()
        }
        "get_object" => format!("get {}", properties::datum(&args)?),
        "set_object_property" => properties::set(&args)?,
        "list_objects" => "list objects".to_string(),
        "place_object" => {
            let obj = args.get("name").and_then(|s| s.as_str()).ok_or("place_object requires 'name'")?;
            let x = num(&args, "x")?;
            let y = num(&args, "y")?;
            let z = num(&args, "z")?;
            format!("place {obj} at {x} {y} {z}")
        }
        other => return Err(format!("unknown tool '{other}'")),
    };
    let result = send_to_editor(&script)?;
    if matches!(name, "get_object" | "set_object_property")
        && result.lines().any(|line| line.starts_with("ERROR") || line.starts_with("no object ")) {
        return Err(result);
    }
    Ok(result)
}

/// `tag_*` tools run the HEADLESS loose-tag verbs (`hms-app --tag ...`).
fn run_tag_tool(name: &str, a: &Value) -> Result<String, String> {
    let s = |k: &str| a.get(k).and_then(|v| v.as_str()).map(|x| x.to_string());
    let file = s("file").ok_or_else(|| format!("{name} requires 'file' (string)"))?;
    let mut argv: Vec<String> = vec!["--tag".into()];
    match name {
        "tag_dump" => {
            argv.extend(["dump".into(), file]);
            if let Some(p) = s("path") { argv.extend(["--path".into(), p]); }
            if let Some(d) = a.get("depth").and_then(|v| v.as_u64()) { argv.extend(["--depth".into(), d.to_string()]); }
            if let Some(x) = s("stream") { argv.extend(["--stream".into(), x]); }
        }
        "tag_verify" => argv.extend(["verify".into(), file]),
        "tag_layout" => {
            argv.extend(["layout".into(), file]);
            if let Some(x) = s("struct") { argv.extend(["--struct".into(), x]); }
            if let Some(x) = s("stream") { argv.extend(["--stream".into(), x]); }
        }
        other => return Err(format!("unknown tool '{other}'")),
    }
    argv.push("--json".into());
    let exe = std::env::var("HMS_APP").ok().map(std::path::PathBuf::from).or_else(|| {
        let me = std::env::current_exe().ok()?; let dir = me.parent()?;
        ["hms-app", "hms-app.exe"].iter().map(|n| dir.join(n)).find(|p| p.is_file())
    }).unwrap_or_else(|| "hms-app".into());
    let out = std::process::Command::new(&exe).args(&argv).output().map_err(|e| format!("cannot run {}: {e}. Set HMS_APP to the hms-app binary.", exe.display()))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.code() == Some(2) || text.trim().is_empty() { Err(if text.trim().is_empty() { String::from_utf8_lossy(&out.stderr).into_owned() } else { text }) } else { Ok(text) }
}

/// `scn_*` tools run the HEADLESS read-only scenario verbs (`hms-app --scn ...`).
fn run_scn_tool(name: &str, a: &Value) -> Result<String, String> {
    let s = |k: &str| a.get(k).and_then(|v| v.as_str()).map(|x| x.to_string());
    let n = |k: &str| a.get(k).and_then(|v| v.as_u64()).map(|x| x.to_string());
    let map = s("map").ok_or_else(|| format!("{name} requires 'map' (string)"))?;
    let mut argv: Vec<String> = vec!["--scn".into(), name["scn_".len()..].into(), map];
    if name == "scn_get" { argv.push(s("block").ok_or("scn_get requires 'block'")?); }
    for (key, flag) in [("field", "--field"), ("type", "--type")] { if let Some(v) = s(key) { argv.extend([flag.into(), v]); } }
    for (key, flag) in [("depth", "--depth"), ("limit", "--limit")] { if let Some(v) = n(key) { argv.extend([flag.into(), v]); } }
    if a.get("check").and_then(|v| v.as_bool()) == Some(true) { argv.push("--check".into()); }
    argv.push("--json".into());
    let exe = std::env::var("HMS_APP").ok().map(std::path::PathBuf::from).or_else(|| {
        let me = std::env::current_exe().ok()?; let dir = me.parent()?;
        ["hms-app", "hms-app.exe"].iter().map(|n| dir.join(n)).find(|p| p.is_file())
    }).unwrap_or_else(|| "hms-app".into());
    let out = std::process::Command::new(&exe).args(&argv).output().map_err(|e| format!("cannot run {}: {e}. Set HMS_APP to the hms-app binary.", exe.display()))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.code() == Some(2) || text.trim().is_empty() { Err(if text.trim().is_empty() { String::from_utf8_lossy(&out.stderr).into_owned() } else { text }) } else { Ok(text) }
}

/// `geom_*` tools run the HEADLESS verb (`hms-app --geom ...`), same child-process pattern as `cache_*`.
fn run_geom_tool(name: &str, a: &Value) -> Result<String, String> {
    let s = |k: &str| a.get(k).and_then(|v| v.as_str()).map(|x| x.to_string()).ok_or_else(|| format!("{name} requires '{k}' (string)"));
    let mut argv: Vec<String> = vec!["--geom".into()];
    match name {
        "geom_verify" => { argv.extend(["verify".into(), s("map")?]); if a.get("oracle").and_then(|v| v.as_bool()) == Some(true) { argv.push("--oracle".into()); } }
        "geom_repack" => {
            argv.extend([if a.get("room").and_then(|v| v.as_bool()) == Some(true) { "room" } else { "repack" }.into(), s("input")?, s("output")?]);
            if let Some(l) = a.get("level").and_then(|v| v.as_u64()) { argv.extend(["--level".into(), l.to_string()]); }
        }
        other => return Err(format!("unknown tool '{other}'")),
    }
    argv.push("--json".into());
    let exe = std::env::var("HMS_APP").ok().map(std::path::PathBuf::from).or_else(|| {
        let me = std::env::current_exe().ok()?; let dir = me.parent()?;
        ["hms-app", "hms-app.exe"].iter().map(|n| dir.join(n)).find(|p| p.is_file())
    }).unwrap_or_else(|| "hms-app".into());
    let out = std::process::Command::new(&exe).args(&argv).output().map_err(|e| format!("cannot run {}: {e}. Set HMS_APP to the hms-app binary.", exe.display()))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.code() == Some(2) || text.trim().is_empty() { Err(if text.trim().is_empty() { String::from_utf8_lossy(&out.stderr).into_owned() } else { text }) } else { Ok(text) }
}

/// `cache_*` tools run the HEADLESS verb (`hms-app --cache ...`): no editor, no cmd_server, no GUI.
fn run_cache_tool(name: &str, a: &Value) -> Result<String, String> {
    let s = |k: &str| a.get(k).and_then(|v| v.as_str()).map(|x| x.to_string()).ok_or_else(|| format!("{name} requires '{k}' (string)"));
    let mut argv: Vec<String> = vec!["--cache".into()];
    match name {
        "cache_verify" => { argv.extend(["verify".into(), s("map")?]); if let Some(n) = a.get("pages").and_then(|v| v.as_u64()) { argv.extend(["--pages".into(), n.to_string()]); } }
        "cache_rewrite" => {
            argv.extend(["rewrite".into(), s("input")?, s("output")?]);
            for p in a.get("patches").and_then(|v| v.as_array()).into_iter().flatten() {
                let g = |k: &str| p.get(k).and_then(|v| v.as_str()).ok_or_else(|| format!("patch needs '{k}'"));
                argv.extend(["--patch".into(), g("tag")?.into(), g("offset")?.into(), g("type")?.into(), g("old")?.into(), g("new")?.into()]);
            }
        }
        "cache_peek" => argv.extend(["peek".into(), s("map")?, s("tag")?, s("offset")?, a.get("len").and_then(|v| v.as_u64()).ok_or("cache_peek requires 'len'")?.to_string()]),
        other => return Err(format!("unknown tool '{other}'")),
    }
    argv.push("--json".into());
    let exe = std::env::var("HMS_APP").ok().map(std::path::PathBuf::from).or_else(|| {
        let me = std::env::current_exe().ok()?; let dir = me.parent()?;
        ["hms-app", "hms-app.exe"].iter().map(|n| dir.join(n)).find(|p| p.is_file())
    }).unwrap_or_else(|| "hms-app".into());
    let out = std::process::Command::new(&exe).args(&argv).output().map_err(|e| format!("cannot run {}: {e}. Set HMS_APP to the hms-app binary.", exe.display()))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    // exit 0 = pass, 1 = verified-but-failed (still a normal JSON report), 2 = structured error (JSON {"error":..})
    if out.status.code() == Some(2) || text.trim().is_empty() { Err(if text.trim().is_empty() { String::from_utf8_lossy(&out.stderr).into_owned() } else { text }) } else { Ok(text) }
}

fn num(args: &Value, key: &str) -> Result<f64, String> {
    args.get(key).and_then(|v| v.as_f64()).ok_or_else(|| format!("'{key}' must be a number"))
}

/// Connect to the editor's TCP command server, send one framed request, read the framed reply.
fn send_to_editor(script: &str) -> Result<String, String> {
    let target = std::env::var("HMS_MCP_TARGET").unwrap_or_else(|_| {
        let port = std::env::var("HMS_CMD_PORT").unwrap_or_else(|_| "47800".into());
        format!("127.0.0.1:{port}")
    });
    let mut stream = TcpStream::connect(&target)
        .map_err(|e| format!("cannot reach HMS editor at {target}: {e}. Is hms-app running?"))?;
    // Request frame: "<len>\n<body>"
    let req = format!("{}\n{}", script.len(), script);
    stream
        .write_all(req.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("send failed: {e}"))?;
    // Response frame: "<len>\n<body>"
    let mut reader = BufReader::new(stream);
    let mut header = String::new();
    reader.read_line(&mut header).map_err(|e| format!("recv failed: {e}"))?;
    let n: usize = header.trim().parse().map_err(|_| "bad response frame from editor".to_string())?;
    let mut buf = vec![0u8; n];
    reader.read_exact(&mut buf).map_err(|e| format!("recv body failed: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn tool_result(text: &str, is_error: bool) -> Value {
    json!({
        "content": [ { "type": "text", "text": text } ],
        "isError": is_error
    })
}

fn reply(out: &mut impl Write, id: Option<Value>, result: Value) {
    let id = id.unwrap_or(Value::Null);
    send(out, &json!({ "jsonrpc": "2.0", "id": id, "result": result }));
}

fn reply_err(out: &mut impl Write, id: Option<Value>, code: i64, message: &str) {
    let id = id.unwrap_or(Value::Null);
    send(out, &json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }));
}

fn send(out: &mut impl Write, v: &Value) {
    let s = v.to_string();
    let _ = writeln!(out, "{s}");
    let _ = out.flush();
}
