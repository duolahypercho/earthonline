# 3D asset UV, PBR, shader tagging and 4K quality guide

*Applies only when authoring, editing, or importing 3D assets, Blender/GLB
models, PBR textures, or world geometry/materials. Non-asset tasks (UI, audio,
networking, simulation, CI, docs) do not use this checklist.*

Every 3D asset created for Earth Online should render through the engine's
unified global shaders (`draw.wgsl` + `cc0.wgsl` + `look_light.wgsl`,
`props_draw.wgsl` + `look_light.wgsl`, `agents_draw.wgsl` + `look_light.wgsl`)
with smooth geometry, clean UVs, accurate PBR channels, and 4K texture quality.

## 1. UV0 unwrapping and smooth normals

- **UV0 (`TEXCOORD_0`)**: Unwrap every exported mesh primitive with clean seams,
  consistent texel density, finite coordinates inside IEEE-754 f16 range
  (`|u|, |v| < 65504`), and no collapsed single-point UV islands.
- **Smooth shading (`NORMAL`)**: Export unit vertex normals using `Shade Smooth`
  with auto-smooth/weighted crease angles and edge bevels so curved surfaces and
  architectural trims shade smoothly without faceting.

## 2. Glass shader tagging (`F_GLASS`)

Always tag glazing materials so `look_light.wgsl` runs the global glass shader
(Fresnel clearcoat, glass IBL, SSR/RT reflections) rather than flat alpha
blending:

| Pipeline | How to tag glass |
| --- | --- |
| Buildings / kit GLBs (`eo-render::authored`) | Kit glass names in `native/eo-assets/data/kit-material-specs.json` (`glass-clear`, `glass-low-iron`, `glass-storefront`, `glass-reflective`, `glass-dark`, `glass-frosted`, `glass-door`), or `:glass` / `:clear-glass` / `:frosted-glass` suffix |
| `F_UV0_MAPS` hero GLBs (`Uv0HeroLibrary`, `ParkAaaAssets`, `gas_station`, `supermarket`) | `:glass` / `:clear-glass` / `:frosted-glass` suffix (works for both blended transparent glass and opaque reflective glass), or `AlphaMode::Blend` with a glazing name (`*glass*`, `polycarb`, `acrylic`, `globe`, `dome`, `lens`) |
| Landmarks & structures (`eo-landmarks`) | `Material { draw: Some("glass-pane".into()), ... }` |
| Street props (`eo-render::props_lib`) | `:emissive-glass`, `:lamp-glass`, `:glass`, `:clear-glass`, `:frosted-glass`, or `:glass-block` |
| Vehicles (`eo-agents`) | `VehicleGlass` or `VehicleGlassTint` |

## 3. Metallic tagging and PBR metalness

- **Bare metals**: Tag materials with `:metallic`, `:metal`, `:bare-metal`,
  `:chrome`, `:stainless`, `:brass`, `:copper`, `:bronze`, `:zinc`, or
  `:aluminum` (or kit finishes `anodized-aluminium`, `standing-seam-metal`,
  `corrugated-metal`, `brushed-stainless`, `diamond-plate`). Set
  `metallicFactor` to `0.85–1.0` — and always `1.0` when driven by an ORM
  texture, because glTF loaders multiply `ORM.B * metallicFactor`.
- **Painted or coated metals**: Tag `:painted-metal` (or kit `painted-steel*`,
  `enamel-metal`, or `surface = "painted-steel"`). Keep `metallicFactor = 0.0`
  on the paint layer unless exposed bare metal is painted in the ORM blue
  channel.
- **Dielectrics** (`:wood`, `:stone`, `:concrete`, `:brick`, `:stucco`,
  `:fabric`, `:foliage`, `:soil`, `:plaza`, `:asphalt`): Explicitly author
  `metallicFactor = 0.0` (an omitted glTF `metallicFactor` defaults to `1.0`).

## 4. Roughness calibration

Calibrate `roughnessFactor` and the ORM green channel
(`[R=AO, G=roughness, B=metalness]`) to measured physical ranges:

| Material class | Typical roughness |
| --- | --- |
| Clear architectural / vehicle glass | `0.04–0.14` |
| Frosted / textured glass | `0.25–0.55` |
| Polished / brushed bare metal | `0.15–0.45` |
| Painted / powder-coated metal | `0.35–0.55` |
| Weathered stone, brick, concrete, stucco, wood, asphalt | `0.65–0.95` |

Avoid uncalibrated `0.0` mirror spikes and flat `1.0` chalk on untextured
materials.

## 5. 4K PBR quality and global shaders first

1. **Reuse shared 4K (`4096x4096`) CC0 materials first** so assets automatically
   bind `eo_render::cc0` + `draw.wgsl` + `look_light.wgsl`:
   - Kit names from `native/eo-assets/data/kit-material-specs.json`
     (`<kit-name>`, `<kit-name>@rrggbb`, `<kit-name>*<scale>~<contrast>`).
   - Streets, sidewalks, plazas, park paths, and bridge decks:
     `materials.street()`.
   - Bridges, landmarks, and custom structures
     (`eo_render::cc0::structure_class_for()`): standard `surface` kinds or
     semantic tags parsed by `eo_assets::material_tags`.
2. **Earth-wide tag-once automatic 4K PBR & substrate aging (`--tag-materials`)**:
   Tag any Blender `.glb`, building, landmark, structure, or street-prop
   material using the unified grammar `<part>:<substrate>[:<wear>][@rrggbb]`.
   `eo_assets::material_tags` binds the matching shared 4K CC0 PBR set (world
   meshes) or substrate-matched triplanar micro-detail slot (street props) plus
   substrate-accurate weathering automatically — no per-asset texture authoring
   or shader overrides needed across cities:

   | Substrate tag(s) | Auto 4K CC0 / detail scan | Automatic physical aging & roughness |
   | --- | --- | --- |
   | `:painted-metal`, `:enamel`, `:powder-coat` | `blue_metal_plate` (slot 6) | Weathered coastal enamel (`0.46–0.84`), chipped dark-iron bevels, dielectric seam/drip/base rust (`metal -> 0`) |
   | `:cast-iron`, `:iron`, `:steel` | `blue_metal_plate` (slot 6) | Heavy matte cast iron (`0.50–0.88`), pitted flaking iron-oxide rust & rising damp corrosion |
   | `:rusted-metal`, `:rust`, `:corten`, `:weathered-steel` | `blue_metal_plate` / `corrugated_iron_02` (slot 6) | Full-surface oxidized matte iron-oxide crust (`0.84–0.97`, dielectric `metal -> 0`) |
   | `:bronze`, `:brass`, `:copper` | `blue_metal_plate` (slot 6) | Warm burnished metallic rims (`0.22–0.38`), dark umber tarnish & green verdigris patina in concave seams |
   | `:bare-metal`, `:metal`, `:metallic`, `:stainless`, `:chrome`, `:aluminum`, `:zinc` | `Metal049A` / `blue_metal_plate` (slot 6) | Brushed metallic reflectance (`0.26–0.62`), light oxidation blotches & fastener seam tarnish |
   | `:wood`, `:timber`, `:cedar`, `:planks` | `Planks010` / `WoodSiding009` (slot 5) | Matte weathered timber grain (`0.68–0.94`), upward UV silvering & damp ground rot (zero iron rust) |
   | `:concrete`, `:precast`, `:stone`, `:granite`, `:sandstone`, `:marble` | `concrete_wall_008` / `granite_wall` / `white_sandstone_blocks_02` (slot 0/3) | Matte mineral tooth (`0.72–0.96`), vertical rain streaks, crevice moss & efflorescence (zero iron rust) |
   | `:brick`, `:masonry`, `:terracotta`, `:tile` | `red_bricks_04` / `brick_wall_006` / `rectangular_facade_tiles` (slot 4) | Mortar joint grime, damp rising efflorescence & weathered brick roughness (zero iron rust) |
   | `:stucco`, `:plaster`, `:render` | `white_stucco` / `plastered_wall_02` (slot 2) | Hand-troweled matte plaster (`0.72–0.96`), rain runoff & hairline weathering |
   | `:fabric`, `:canvas`, `:awning`, `:cloth` | `Fabric030` / `white_stucco` (slot 2) | Matte woven canvas (`0.84–0.97`), UV fade & rain darkening (zero iron rust) |
   | `:soil`, `:mulch`, `:organic-mulch`, `:dirt` | `park_dirt` (slot 7) | Deep porous matte (`0.90–0.98`) |
   | `:rubber`, `:plastic`, `:vinyl` | `Rubber004` / `Plastic018B` (slot 0) | Scuffed matte elastomer/polymer (`0.46–0.82`), zero iron rust |

   Optional wear modifiers can be appended directly to any substrate tag:
   - *(omitted)*: realistic outdoor city default (`1.0x`)
   - `:clean` / `:new` / `:interior`: freshly painted / clean maintained (`0.16x`)
   - `:aged` / `:weathered` / `:patina`: clearly weathered outdoor patina (`1.24x`)
   - `:rusty` / `:heavy` / `:abandoned`: heavy corrosion / flaking rust / deep grime (`1.75x`)

   Examples: `lamp_shaft:painted-metal`, `lamp_collar:bronze:aged`,
   `hydrant_body:cast-iron:rusty`, `bench_slats:wood:aged`, `bollard:concrete`,
   `facade_wall:brick:weathered`, `storefront:glass@d8ecf4`.
3. **Custom hero PBR assets**: Bake full **4096x4096** PBR triplets (sRGB
   albedo, OpenGL `+Y` tangent-space normal, ORM `[R=AO, G=roughness,
   B=metalness]`) and route through `HeroPbrAsset` (4K BC7 street props),
   `uv4k` (`eo_render::cc0::set_uv4k_materials`), or `park_textures_4k`.
4. **Never bypass global shaders**: Keep all geometry inside the engine's
   unified lighting, shadow, weather, and reflection passes instead of adding
   per-asset custom shaders or untagged flat materials.

### Optional height for material parallax

With `--advanced-pbr` or `--material-parallax`, scanned materials use the manifest's linear
height map and the finish's physical depth. An explicit zero stays flat.
The renderer traces only visible relief and keeps the same texture
coordinates across the base colour, normal and ORM maps.

For a new opaque UV0 atlas, store linear height in the **alpha of the ORM
PNG**. White marks the top and black the bottom. Declare the full depth
in the material name, for example `panel:height-6mm:wood` for 6 mm.
Use one depth per shared prop atlas and leave padding around UV islands.
The importer accepts positive values up to 100 mm. Leave out the tag for
flat materials. Base-colour alpha remains reserved for coverage.
Glass, alpha masks and blended surfaces retain their original projection.
Use `--no-material-parallax` for a matched comparison with legacy relief.

## 6. Natural, calibrated albedos (no blunt or flat color)

- Keep linear dielectric albedos inside measured real-world reflectance ranges
  (`0.03–0.85` linear): avoid chalky whites above `0.85`, crushed blacks below
  `0.03`, and raw oversaturated digital primaries that turn plastic or blunt
  under global lighting and filmic tone mapping.
- Ground hues and tonal contrast in real-world open photographs of the actual
  material and place — break up uniform flat fills with realistic scan-backed
  grain, subtle hue/value drift, grime/weathering, and micro-roughness variation
  rather than uniform solid-color shaders.

## 7. Agent self-check before finishing a 3D asset

Before wrapping up any new or edited `.glb`, Blender scene, or world material,
verify directly during authoring/export that:
- Every primitive has finite, non-degenerate `TEXCOORD_0` UVs and smooth unit
  `NORMAL`s.
- All glazing carries a global glass tag (`F_GLASS`), bare metals carry a
  metallic tag + accurate `metallicFactor` / ORM blue channel, and dielectrics
  set `metallicFactor = 0.0`.
- Roughness and linear albedo values sit in natural physical ranges with 4K PBR
  detail routed through the engine's global shaders.
