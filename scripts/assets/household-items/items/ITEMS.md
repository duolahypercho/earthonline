# Items: loader limits, commands, results

## Commands (from `items/`; set ITEMS_ROOT if the scripts move away from `items/src-scripts/`)
```
python3 -I src-scripts/fetch4k.py downloads                    # 4K maps and leaf masks (CC0) for close-up items
sh src-scripts/blender.sh build.py [item ...]                  # scan -> out/<item>/ (GLBs, meta, parts, collision, provenance)
sh src-scripts/blender.sh check.py [--no-render] [item ...]    # re-read + re-import every GLB; renders; out/<item>/check.json
sh src-scripts/blender.sh sheets.py                            # before/after sheets and table.md
sh src-scripts/blender.sh front_sheet.py                       # every item from +Z, renders/front_*.png
sh src-scripts/blender.sh render_raw.py <item> ...             # the untouched source parts under the same light
python3 -I src-scripts/install.py <REPO or scratch folder>     # checked items into public/assets/items/
```
`blender.sh` waits while `<root>/../engine10/quiet` exists (ITEMS_QUIET overrides) and runs Blender with
`-b --factory-startup -t 6 --python-exit-code 1`; `rlib.py` forces Cycles on the CPU. Items are listed in `config.py`.

## Item loader (`native/eo-app/src/house_items.rs`, `load_asset`)
- Reads `public/assets/items/<item>/<item>.provenance.json`, keys `<item>`, `<item>__body`, `<item>__<node>`; paths from the repo root; hash and length checked.
- Files of one item share materials **by name** (`share_materials`, `eo-render/src/authored.rs:1722`), so they must hold identical maps and one UV atlas.
- Registers full-size texture sets (`hero_uv4k_specs`), so 2K/4K maps do reach the GPU for these items.
- `collision.json` boxes `{min, max}` in the GLB frame. No detail levels are read.
- Textures cannot be shared between files: `eo-assets/src/park_models.rs:624` refuses an external image URI in a GLB.
- Parts do not carry each other (no hierarchy): a lamp's lower arm does not take the upper arm with it.

## Loader limits (code read at 6593d59b7; paths under `native/`)

### Uv0 hero path (`Uv0HeroLibrary`): data-driven, what these items target first
- `eo-render/src/authored.rs:1468` struct; `load_provenance` reads `"assets": {key: {path, sha256, bytes, thinSheet?}}`; hash or length mismatch skips the file.
- `eo-assets/src/park_models.rs:945` `load_glb_bytes`: embedded PNG or **baseline** JPEG only (`decode_image_bytes`, :449); node transforms are applied and the
  mesh is flattened by material, so **node names are lost** (moving parts need their own GLB); `cook_material` keeps the ORM red channel (AO) as given.
- Textures are resized to `eo_assets::kit::HIGH_RES` = **512** (`eo-assets/src/kit.rs:24`). Source resolution reaches the GPU only through uv4k specs
  (`eo-app/src/cc0_runtime.rs:343` `GlbUv4kSpec`), which today are registered per house file (`eo-app/src/house_furnishings.rs:321`).
- No tangents read, no detail levels. Single-sided unless the material is alpha mask, or `thinSheet` + `doubleSided` (`authored.rs`, `insert_mesh`).
- UV0 is packed to half floats (`authored.rs:1377`). Untextured blend material named `...:clear-glass` becomes glass (`register_material`).

### Instanced prop path (`PropLibrary`): for many copies of small items
- `eo-render/src/props_lib.rs` `read_glb`: **one atlas per model** (first material with a base colour texture), so single-material items only.
- Albedo resampled to **512**, normal and ORM to **256** (`props_lib.rs:97-99`); 4K only for the named hero slots.
- 3 detail levels (`props_lib.rs:104` `LODS`), one file each. Tangents not read.
- A new model needs Rust registration (`eo_props::Model`); it cannot be added by data today. Untested for these items.

### Shared rules (`eo-assets/src/validate.rs`, AGENTS.md)
Unit normals, UV0 inside f16, roughness 0.04-0.98, dielectric albedo 0.03-0.85 linear, metal 0 for dielectrics. No triangle or byte limit found in either loader.

## Item folder
`out/<item>/`: `<item>.glb`, `<item>__body.glb` and `<item>__<node>.glb` where parts move, `_lod1`/`_lod2`, `parts.json`, `collision.json`,
`<item>.meta.json`, `<item>.provenance.json`, `check.json`. Metres, +Y up, front +Z; origin on the floor, the wall or the ceiling (`mount`).

## For the floor plan
TV stand `table_low_wood` (or `cabinet_low_long` where 2.44 m fits); the gas range is another maker's (`stove_electric_narrow` unused);
hall lamp `ceiling_socket_bulb_pull_chain`; kitchen lamp `ceiling_lamp_globe`; second living-room lamp `desk_lamp_jointed` (`bulb` in its JSON).

## Results
77 pass, 0 fail []. Table: `table.md`. Files with sizes and SHA-256: `FILES.md`.
Sheets: `renders/sheet_0_wear.png`, `sheet_01..10.png`, `sheet_parts.png`, `front_1..3.png`. Nothing has been loaded in the game.
