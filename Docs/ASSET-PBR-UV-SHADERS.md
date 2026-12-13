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
     `:steel`, `:metal`, `:metallic`, `:concrete`, `:stone`, `:granite`,
     `:brick`, `:stucco`, `:wood`, `:plaza`, `:sand`, `:planting`, `:park`,
     `:asphalt`.
2. **Custom hero PBR assets**: Bake full **4096x4096** PBR triplets (sRGB
   albedo, OpenGL `+Y` tangent-space normal, ORM `[R=AO, G=roughness,
   B=metalness]`) and route through `HeroPbrAsset` (4K BC7 street props),
   `uv4k` (`eo_render::cc0::set_uv4k_materials`), or `park_textures_4k`.
3. **Never bypass global shaders**: Keep all geometry inside the engine's
   unified lighting, shadow, weather, and reflection passes instead of adding
   per-asset custom shaders or untagged flat materials.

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
