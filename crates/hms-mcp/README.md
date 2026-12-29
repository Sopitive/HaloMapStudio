# hms-mcp — LLM-driven forge editing for Halo Map Studio

An [MCP](https://modelcontextprotocol.io) (Model Context Protocol) stdio server that lets an LLM
agent drive the HMS forge editor: place/move/rotate objects, set labels / spawn sequences / scale /
shape, control the camera, and place objects relative to (or snapped against) other objects.

## Architecture

```
LLM client ⇄ (JSON-RPC / stdio) ⇄ hms-mcp ⇄ (TCP frame) ⇄ hms-app cmd_server ⇄ App::run_script
```

The editor's command executor lives inside `hms-app` (`src/script.rs` + `App::execute_command`),
reachable both from the in-app **⌨ Script** panel and over a localhost TCP command server
(`hms-app/src/cmd_server.rs`). `hms-mcp` is a thin bridge that forwards MCP tool calls to it —
the editor process keeps stdio for itself and `App` state never has to be `Send`.

## Running

1. Start the editor: `hms-app.exe` (the command server binds `127.0.0.1:47800` on startup;
   override with `HMS_CMD_PORT`, disable with `HMS_CMD_PORT=0`).
2. Register `hms-mcp.exe` with your MCP client.

Claude Desktop / Claude Code `mcpServers` entry:

```json
{
  "mcpServers": {
    "hms-forge": {
      "command": "C:\\path\\to\\halo-map-studio-rust\\target\\release\\hms-mcp.exe",
      "env": { "HMS_CMD_PORT": "47800" }
    }
  }
}
```

`HMS_MCP_TARGET=host:port` overrides the whole address if the editor is elsewhere.

## Tools

| Tool | Purpose |
|---|---|
| `forge_script` | Run one or more editor commands (the full grammar). One undo step per call. |
| `list_palette` | List palette names and indices, plus measured Reach sizes and pivot offsets. Accepts a case-insensitive name filter. |
| `get_object` | Inspect a datum, including physics, properties, transform and available world bounds. |
| `set_object_property` | Edit a Reach field on one datum or on `selection`. |
| `list_objects` | List scene objects with datum id + position. |
| `place_object` | Place a palette object by name/#index at an absolute world position. |
| `cache_verify` | **Headless** (no editor/cmd_server): recompute and check a Reach `.map` cache's derived fields, hashes and resource pages; JSON per-check PASS/FAIL. Read-only. |
| `cache_rewrite` | **Headless**: write a NEW copy of a Reach `.map`, optionally with named same-size tag edits that must state the expected old value; recomputes the SHA-1s, zeroes the signature (Workshop shape), re-verifies the output. Refuses existing paths and game-install folders. |
| `cache_peek` | **Headless**: read bytes at an offset of a tag's root struct (to get the expected old value). |

The `cache_*` tools run `hms-app --cache <verb> ... --json` as a child process (they do not need a running
editor). They find `hms-app` next to `hms-mcp`, or via `HMS_APP=<path>`. The same verbs work by hand:
`hms-app --cache verify <map> [--json] [--pages N]`, `hms-app --cache rewrite <in> <out> [--patch <tag> <offset> <type> <old> <new>]...`,
`hms-app --cache peek <map> <tag> <offset> <len>`, `hms-app --cache deflate-bench <map>`.

### Measuring and placing Reach pieces

[Forge World size table](forge-world-sizes.csv) contains 348 render-model measurements from the MCC Forge World palette. The first two columns are file identifiers. Use the live `list_palette` index to place a piece, since indices and display names may differ between hosts. Filter by name to keep responses short.

All triples are local **X, Y, Z** in world units, with X forward and Z up at default rotation. `size = max - min`. Min and max are offsets from the placement origin. These are unscaled render bounds. Decorative overhangs, attachments, variants, collision hulls and hidden markers can differ. A hidden block may have a tiny marker mesh. Use the visible structure entry for construction and check the placed world bounds with `get_object` after the editor redraws.

| Piece | Size X × Y × Z | Z min to max |
|---|---|---|
| Block 5x5 Flat | 5 × 5 × 0.2 | −0.1 to 0.1 |
| Block 2x2 Tall | 2 × 2 × 3 | −1.5 to 1.5 |
| Tower | 4.8 × 4.8026 × 4.7 | 0 to 4.7 |
| Fusion coil | 0.2687 × 0.2687 × 0.4639 | 0 to 0.4639 |
| Warthog (base model) | 1.993 × 1.0154 × 0.775 | −0.0079 to 0.7671 |

For flush placement along +X with default rotation use `B.x = A.x + A.max_x - B.min_x`. To build a road at elevation 8.4, place flat 5×5 blocks at Z 8.3, five units apart. Place a coil on the shoulder at Z 8.4. For rotated pieces, use `snapto` or `coincident` and check the result.

### Reach properties

Call `set_object_property` with e.g. `{"datum":"0xD0000001","field":"physics","value":"phased"}`. A datum of `"selection"` applies the change to every selected editable object. Batch edits through `forge_script` share one undo step. Read back with `get_object`. Save the live variant with `save as <path>`. The batch host can inspect Reach properties and preview changes in memory. Reach variant saving requires the interactive editor.

| Field | Values |
|---|---|
| physics | normal, fixed, phased. Use normal for vehicles and loose coils. The separate `physics on` command toggles a view overlay. |
| symmetry | both, symmetric, asymmetric, never |
| at_start, hide_unless_required, unique_spawn, shortcut | on or off. Each preserves unrelated placement bits. |
| placement | Raw decimal byte 0–255. Replaces all the above flags together. |
| parent | Existing source slot 0–650 or −1 to clear. Use the slot reported by get. |
| cached_type | 0–31. Set the correct type before its type-specific fields. |
| clips | 0–255 for weapons (1) |
| channel, passability | 0–31 for teleporters (12–14) |
| location_name | Location index 0–255 or −1 for none (19) |
| team, color, label | Team name or −1–8, color −1–7, label text or none |
| respawn, spawnseq | 0–255 seconds, signed sequence −128–127 |
| shape, radius, width, length, top, bottom | none, sphere, cylinder, box and corresponding boundary dimensions in world units. Raw b0–b3 accept 0–2047. |
| scale | Positive gametype multiplier using the scale label and spawn sequence |
| scaled, shadow, damage | Editor display overrides. See the [script reference](../../docs/scripting.html) for other games and display values. |

### Command grammar (`forge_script`)

```
place <name|#idx> [at X Y Z | rel <datum> DX DY DZ | onface <datum> <dir> | camera]
move <datum> DX DY DZ | moveto <datum> X Y Z | rotate <datum> <x|y|z> DEG
set <datum> <field> <value>    fields: team color label spawnseq scale cached_type respawn shape
                               shape = none|sphere|cylinder|box
select <datum|all|none> | delete [datum] | camera <to|lookat X Y Z|spawn|frame>
loadmap <name|path> | loadvariant <path> | screenshot <path|dir> [WxH] | wait
mapid [current|<mapname>|variant <path>]
list palette [f] | list maps [f] | list variants [current|<id>|map <name>|all] [f]
list objects [type <t>] [name <s>] [label <s>] | list types | get <datum> | echo <text>
foreach <variants…|maps…|objects…> as $v … end     # $v=item, $stem=file stem, $idx=index
```

## Headless batch / automation (`hms-app --script`)

The MCP server drives the **live** editor window — map loads stream over frames, so a
`loadmap → screenshot` chain there may capture mid-load. For deterministic, unattended batch
work (loads are synchronous), run the same grammar headlessly:

```
hms-app --script build.hscr        # run a script file
hms-app --exec "list maps"         # run one inline command
```

`HMS_MVAR_DIRS=<;-separated dirs>` tells the query layer where your `.mvar` library lives
(so `list variants` / `foreach variants` can find them). `HMS_SHOT_SIZE=WxH` sets the default
render size. Example — screenshot every variant of the current map:

```
# shots.hscr   →   hms-app --script shots.hscr
foreach variants all as $v
  loadvariant $v
  camera frame
  screenshot out/$stem.png 1280x720
end
```

This replaces the old `HMS_BATCH` environment-variable mode: batching is now just a script.

Directions: `+x -x +y -y +z -z` (aliases `north/south/east/west/up/down`). Datums are hex
(`0xD8000001`) from `list objects`. Lines starting with `#` or `//` are comments.

### Typical agent flow

```
list palette block          → discover object names/indices
place block 1x1x1 at 0 0 0  → returns a datum, e.g. 0xD8000001
list objects                → confirm datum + position
place block 1x1x1 onface 0xD8000001 +x   → snap a second block to the first's +x face
set 0xD8000002 color 1      → tint it
```
