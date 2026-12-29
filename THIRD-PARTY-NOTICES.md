# Third-party notices

Halo Map Studio bundles or links the following third-party software. Each is
licensed under its own terms, reproduced or referenced below; those terms apply
to the respective components only. Everything else in this repository is
covered by `LICENSE.md` (PolyForm Noncommercial 1.0.0).

## Vendored in the native library (`native/`)

| Component | Version | License | Location |
|---|---|---|---|
| libdeflate | vendored | MIT (Eric Biggers) | `native/MccMapStudioDLL/libdeflate/COPYING` |
| miniz | 3.1.1 | MIT (Rich Geldreich / RAD Game Tools) | `native/MccMapStudioDLL/miniz.h` |

## Rust dependencies

The Rust crates link against third-party crates fetched from crates.io
(among them `eframe`/`egui`, `wgpu`, `glam`, `rayon`, `serde`, `serde_json`,
`png`, `half`, `bytemuck`, `pollster`, `rfd`, `anyhow`, `thiserror`, `log`,
`env_logger`, `miniz_oxide`, `windows`, `libloading`). They are licensed under
MIT, Apache-2.0, BSD, Zlib or similar permissive terms. The full list with
license texts can be generated from the lock file with
`cargo about` or `cargo license` (see `Cargo.lock`).

## Documentation consulted (no code used)

### ReachVariantTool documentation — CC0 1.0 (public domain)

`DavidJCobb/ReachVariantEditor` ships its user documentation under **CC0 1.0** (a public-domain
dedication). HMS's Reach game-variant reader (`crates/hms-app/src/film_variant.rs`) consulted
that documentation for a FIELD INVENTORY and for the human-readable names of some option values —
for example which five choices the Reach UI offers for *Player Species*, and what *Loadout Camera
Time* means.

**No program code from that project was read, copied, ported or translated.** ReachVariantTool's
program code is GPLv3 and is deliberately not a source here. The binary layout HMS implements was
established independently from Halo: Reach's own shipped binaries — `haloreach.dll` (the
base-variant bitstream decode and the loadout accessor) and `reach_tag_test.exe` (the engine's own
tag reflection data, which names every field) — and is documented with those addresses in
`re-notes/reach_saved_film_layout.md`. Binary format facts are not copyrightable; code is.

CC0 1.0 Universal: <https://creativecommons.org/publicdomain/zero/1.0/>

## Game data

No Halo game content (maps, tags, textures, shaders) is distributed with this
software. The software reads the user's own installed copy of Halo: The Master
Chief Collection. Halo is a trademark of Microsoft Corporation. This project
is not affiliated with or endorsed by Microsoft or 343 Industries.

---

### libdeflate — MIT

Copyright 2016 Eric Biggers

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### miniz — MIT

Copyright 2013-2014 RAD Game Tools and Valve Software
Copyright 2010-2014 Rich Geldreich and Tenacious Software LLC

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
