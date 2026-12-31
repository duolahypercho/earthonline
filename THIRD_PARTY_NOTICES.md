# Third-party notices

Earth Online's own code is Apache-2.0 licensed (see [LICENSE](LICENSE)). This file
lists the third-party code, data and assets the project ships or reads, with
their licences and where the full terms and provenance are kept. It keeps
only what the records in this repository support; entries that could not be
confirmed from those records are marked **Unconfirmed**.

The repository has three kinds of third-party material:

1. **Shipped**: files tracked in this repository.
2. **Read when present**: optional content the program reads from the
   git-ignored `external/` folder at the repository root (or from a folder
   an environment variable names). The repository holds only a manifest
   that pins each file by size and SHA-256; the files themselves are
   downloaded from their source by `scripts/setup-assets.py`, are never
   committed, and are not redistributed here.
3. **Dependencies**: Rust crates fetched by Cargo at build time.

No source, agency or author listed here endorses Earth Online.

## Code

### Native MetaHuman behavior evaluation

The [DNA reader and evaluator](native/eo-agents/src/dna/mod.rs) adapt the
indexed data layout and the conditional, pose-space, radial basis and
joint evaluation algorithms from [OpenRigLogic 5.9](https://github.com/EpicGames/OpenRigLogic/tree/d3d329bbd6992ac38adc1c1b24203ceb998f75c0).
The Rust implementation uses sparse control columns and reusable instance
storage. The native build contains no Epic libraries or character files.

Copyright (c) 2026 Epic Games, Inc. The [MIT license](native/eo-agents/LICENSES/OpenRigLogic-MIT.txt)
applies to the upstream work. This notice concerns the evaluator only.
Source characters and materials retain their own terms.

### MetaHuman crowd assembly

Unreal Engine, Copyright 1998–2026 Epic Games, Inc. All rights reserved.

The Rust [collection](native/eo-agents/src/library/metahuman/collection.rs)
is Modified Code translated and adapted from Unreal Engine 5.9.0-release
(`3eff67728f3af055923319b71972e86b39cc77bd`). Recipients may use these files
only as Licensed Technology under the included
[Unreal Engine End User License Agreement](native/eo-agents/LICENSES/UnrealEngine-5.9.txt)
dated December 10, 2026. Keep the agreement with any source distribution.

The [collection builder](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Plugins/MetaHuman/MetaHumanCrowd/Source/MetaHumanCrowdEditor/Private/MetaHumanCrowdEditorPipeline.cpp)
provides per-head combination enumeration, extended here to garment choices.
The [crowd pipeline](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Plugins/MetaHuman/MetaHumanCrowd/Source/MetaHumanCrowd/Private/MetaHumanCrowdPipeline.cpp)
provides the slot compatibility and fitted-item resolution in
`AreSlotSelectionsAllowed` and `AssembleCollection`.
The [representation subsystem](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Plugins/MetaHuman/MetaHumanCrowd/Source/MetaHumanCrowd/Private/Mass/MetaHumanMassRepresentationSubsystem.cpp)
provides registration and mesh ordering. The [identity initializer](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Plugins/MetaHuman/MetaHumanCrowd/Source/MetaHumanCrowd/Private/Mass/MetaHumanMassIdentityInitializer.cpp)
provides the appearance provider and fallback order. The port uses local
fitted parts, a fixed registry and one animated mesh per assembled look.
The single-actor adapter keeps the original simulation identity. The
EOH1 format and mesh packing in `collection/geometry.rs` are original work.

### MetaHuman collection materials

Names beginning with `scripts/metahuman/` below identify the separate authoring
tools recorded by the original transfer. They identify the provenance of the
private maps and are absent from the game source tree. The current
[native workflow](sandbox/characters/NATIVE-AUTHORING.md) uses
[`cook_expressions`](native/eo-agents/examples/cook_expressions/main.rs)
and [`assemble_portraits`](native/eo-agents/examples/assemble_portraits.rs)
with an existing verified cast, its source calibration and its fit.

The transfer's `complexion.py` adapts the low-frequency
tone projection, grading and cubic resampling in Unreal Engine 5.9.0
(`3eff67728f3af055923319b71972e86b39cc77bd`).
The source files under `MetaHumanCoreTechLib/Private/texture_synthesis`
and their digests are in the `scripts/metahuman/materials.lock.json`.
These functions are Modified Code under the
[Unreal Engine EULA](native/eo-agents/LICENSES/UnrealEngine-5.9.txt).
Copyright Epic Games, Inc. All Rights Reserved.

The eye, cloth and skin functions in
[`people_hero_collection.wgsl`](native/eo-render/src/people_hero_collection.wgsl)
adapt portions of Epic Games' Unreal Engine 5.9.0 release
(`3eff67728f3af055923319b71972e86b39cc77bd`).
The source functions are `EyeBxDF`, `ClothBxDF` and `DualSpecularGGX` in
`Engine/Shaders/Private/ShadingModels.ush` and `D_InvGGX` and `Vis_Cloth`
in `Engine/Shaders/Private/BRDF.ush`. Hair absorption and the reflection
and transmission terms adapt `HairShading` from
`Engine/Shaders/Private/HairBsdf.ush`. The measured groom in
[`people_hero_strands.wgsl`](native/eo-render/src/people_hero_strands.wgsl)
also uses `HairColorToAbsorption` from
`Engine/Shaders/Private/HairShadingCommon.ush`, the strand tangent
calculation in `Engine/Shaders/Private/HairStrands/HairStrandsTangent.usf`
and `ReflectionEnvironmentSH` from
`Engine/Shaders/Private/HairStrands/HairStrandsEnvironmentLighting.usf`.
The material settings follow `M_hair_unified`, `MI_hair_unified`,
`MF_hair_rootTipSwitch` and `MF_hair_perRegionSwitch`
at content revision `6f69c116a96f7664f770d8b5cb6e05ca9cc33a09`.
The diffusion profile also uses
`GetSubsurfaceProfileDualSpecular`, `GetTransmissionProfile` and thin
profile transmission from `SubsurfaceProfileCommon.ush`,
`TransmissionCommon.ush` and `Substrate/SubstrateEvaluation.ush` under
`Engine/Shaders/Private`. The Burley lookup and profile conversion follow
`ComputeTransmissionProfileBurley` and the profile loader in
`BurleyNormalizedSSS.cpp` and `SubsurfaceProfile.cpp` under
`Engine/Source/Runtime/Engine/Private/Rendering`. These functions
use the licensed `SSP_skin_unified` settings listed in the private
portrait provenance. The environment reflection visibility function
also adapts `GetSpecularOcclusion` in
`Engine/Shaders/Private/ReflectionEnvironmentShared.ush` with the
roughness convention from `ReflectionEnvironmentPixelShader.usf`.
The WGSL adaptations are Modified Code under the
[Unreal Engine EULA](native/eo-agents/LICENSES/UnrealEngine-5.9.txt).
Copyright Epic Games, Inc. All Rights Reserved.

The `heye_lid_opacity` function in
[`people_hero_eye.wgsl`](native/eo-render/src/people_hero_eye.wgsl)
adapts the attenuation masks in Epic's `M_eye_occlusion_unified` and
`MI_eye_occlusion_unified` from
`Engine/Plugins/MetaHuman/MetaHumanCharacter/Content/Lookdev_UHM/Eye/Materials/`
at revision `6f69c116a96f7664f770d8b5cb6e05ca9cc33a09`.
The native adaptation omits the scene-colour blur. This function is
Modified Code under the
[Unreal Engine EULA](native/eo-agents/LICENSES/UnrealEngine-5.9.txt).
Copyright Epic Games, Inc. All Rights Reserved.

The `micro_surface` and `micro_blend` functions in
`portrait_maps.py` and
`mh_specular_cavity` in `people_hero_collection.wgsl` adapt the
MetaHuman material graphs `MF_skin_microSkinDetails`, `MF_normalStrength`
and `MF_blendNormals`. Settings come from
`MI_skin_unified_MH_preset_Baked` and `M_skin_unified` at revision
`6f69c116a96f7664f770d8b5cb6e05ca9cc33a09`. The
`scripts/metahuman/portrait.lock.json` pins the graphs.
These adaptations are Modified Code under the
[Unreal Engine EULA](native/eo-agents/LICENSES/UnrealEngine-5.9.txt).
Copyright Epic Games, Inc. All Rights Reserved.

The separate `scripts/metahuman/regions.py` adapts
`MF_skin_regionMasks`, `MF_skin_regionAdjustments`,
`MF_skin_region_specular`, `MF_skin_region_roughness`,
`MF_skin_cavity` and `MF_skin_globalAdjustments` from that content revision.
The eye material in `people_hero_eye.wgsl` adapts `M_eye_eyeball_unified`,
the `MI_eye_eyeball_unified` preset hierarchy, `MF_refractedUVs`,
`MF_pupilScale`, `MF_normalRotator`, `MF_normalStrength` and
`MF_circularMask`. The `scripts/metahuman/materials.lock.json`
identifies the engine sources and the eye and hair graphs.
The surface reflection uses `EyeBxDF` and the eye override in
`Engine/Shaders/Private/DeferredShadingCommon.ush` at the engine
revision above. These changes are Modified Code under the
[Unreal Engine EULA](native/eo-agents/LICENSES/UnrealEngine-5.9.txt).
Copyright Epic Games, Inc. All Rights Reserved.

The optional head, eye, groom and garment sources belong to Epic Games.
The standalone cook reads authorised local files. Each private output
retains the source paths, revision, digests and licence references.
The repository does not grant a separate licence to those assets.

### Optional MetaHuman tools and character data

The separately supplied offline adapter under `scripts/metahuman/` uses the
[OpenRigLogic 5.9 DNA and RigLogic libraries](https://github.com/EpicGames/OpenRigLogic/tree/d3d329bbd6992ac38adc1c1b24203ceb998f75c0)
by Epic Games, Inc. (2026). Build them from a separate checkout and retain
the [MIT licence](https://github.com/EpicGames/OpenRigLogic/blob/d3d329bbd6992ac38adc1c1b24203ceb998f75c0/LICENSE)
with any redistributed copy of the adapter binary.

The reference face and body come from Epic's
[Unreal Engine 5.9 dependency manifest](https://github.com/UnrealEngine/UnrealEngine/blob/6f69c116a96f7664f770d8b5cb6e05ca9cc33a09/Engine/Build/Commit.gitdeps.xml).
[Humanoit's publisher catalog](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/services/character-pins.json)
identifies the upstream files. The optional download records each source,
revision and digest alongside the local files. The reference data and
derivatives remain subject to [Epic's licence](https://github.com/UnrealEngine/UnrealEngine/blob/6f69c116a96f7664f770d8b5cb6e05ca9cc33a09/LICENSE.txt).
The repository contains no grant to redistribute standalone DNA, presets,
textures, grooms or outfits. Check the source terms of each additional
Creator export and each item of Fab content separately.

The [native body fitter](native/eo-agents/src/dna/body.rs) and
[facial identity evaluator](native/eo-agents/src/dna/identity.rs) use
techniques and data layouts from [Humanoit](https://github.com/azakhary/humanoit/tree/36021fae83065b0112b2a4b4ccc165bb79826857).
Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors.
Retain the [MIT notice](native/eo-agents/LICENSES/Humanoit-MIT.txt).
The body study covers `services/character-body/{archive,dna,geometry,rig}.mjs`
and `src/epic/{bind,sampling,shape,solve,tapes}.js`. The face study covers
`services/character-head/convert.py`, `src/conform/face-projection.js`
and `src/head/{identity,ocular,occlusion,regions}.js`. The Rust versions
read private source data locally, fit measurement constraints and transfer
edits to the game’s registered rest surfaces.

The regional PCA calibration reader in `scripts/metahuman/identities.py`
uses the file layout documented by
[Humanoit’s converter](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/services/character-head/convert.py).
The following [MIT licence](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/LICENSE)
covers the converter. Epic’s calibration data retains its own terms.

```text
MIT License

Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


### Unreal Engine Nanite

The [page planner](native/eo-render/src/cluster_geometry/nanite_pages/mod.rs)
adapts [Unreal Engine 5.9.0 page assignment](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodePageAssignment.cpp).
Copyright Epic Games, Inc. All Rights Reserved. The Rust adaptation orders
whole static refinement packets, checks the packed byte and cluster budgets
and preserves Earth Online's pinned roots. The [selection shader](native/eo-render/src/cluster_geometry/nanite_pages/lod.wgsl)
adapts the perspective sphere projection and rigid detail tests from
[NaniteCullingCommon.ush](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Shaders/Private/Nanite/NaniteCullingCommon.ush)
and [NaniteClusterCulling.usf](https://github.com/UnrealEngine/UnrealEngine/blob/3eff67728f3af055923319b71972e86b39cc77bd/Engine/Shaders/Private/Nanite/NaniteClusterCulling.usf).
The same [Nanite directory](native/eo-render/src/cluster_geometry/nanite_pages/)
also adapts triangle and position coding, group reduction, hierarchy construction and
traversal, page residency and opaque visibility. The Rust and WGSL
adaptations and their tests are licensed under the [Unreal Engine EULA](native/eo-render/src/cluster_geometry/nanite_pages/LICENSE.txt)
dated December 10, 2026. Recipients may use this source only as Licensed
Technology under that agreement. Include the agreement with distributions
of this source. See the [package licence map](native/eo-render/LICENSE.md) for provenance and changes.

> Earth Online uses Unreal(R) Engine. Unreal(R) is a trademark or registered trademark of Epic Games, Inc. in the United States of America and elsewhere.

> Unreal(R) Engine, Copyright 1998 - 2026, Epic Games, Inc. All rights reserved.

### Unreal Engine foliage assembly

The [rigid vegetation assembly](native/eo-render/src/rigid_vegetation/assembly/)
adapts Unreal Engine 5.9.0 assembly, skinning, voxel sampling and wind code
from the same revision. Copyright Epic Games, Inc. All Rights Reserved.
The [source inventory](native/eo-render/src/rigid_vegetation/assembly/UPSTREAM.json)
records original files, symbols, SHA-256 digests and modifications.
Include the [agreement](native/eo-render/src/rigid_vegetation/assembly/LICENSE.md)
with distributions of the source. The voxel sampler also includes the Imath
Jacobi solver. Retain its [BSD 3-Clause notice](native/eo-render/src/rigid_vegetation/assembly/IMATH-NOTICE.txt)
in source and binary distributions.

### Unreal Engine Lumen

The [native Lumen source](native/eo-render/src/lumen/) contains Rust and WGSL
Modified Code adapted from Unreal Engine 5.9.0, revision
`3eff67728f3af055923319b71972e86b39cc77bd`. Copyright Epic Games, Inc. All Rights
Reserved. The [source map](native/eo-render/src/lumen/UPSTREAM.json) records
15 adapted modules, 109 upstream inputs, original source hashes, line ranges
and modifications. The [Unreal Engine agreement](native/eo-render/src/lumen/LICENSE.txt)
and required attribution accompany the adapted code. The probe direction
mapping also attributes Clarberg (2008), *Fast Equal-Area Mapping of the
(Hemi)Sphere using SIMD*.

### Unreal Engine PCG shape grammar

The [building grammar](native/eo-kit/src/grammar/mod.rs) adapts Unreal Engine
5.9.0 PCG grammar code at revision `3eff67728f3af055923319b71972e86b39cc77bd`.
Copyright Epic Games, Inc. All Rights Reserved. The [building grammar licence
map](native/eo-kit/LICENSE.md) records the original source files, hashes and
modifications. Recipients must retain the [Unreal Engine agreement](native/eo-kit/src/grammar/LICENSE.txt)
and applicable attribution.

### Optional surveyed fig assembly

The [fig manifest](native/assets/fig-manifest.json) pins an optional Earth Online
Indian laurel fig pack and its source provenance. The pack uses San Francisco
Public Works and DataSF [tree inventory](https://data.sf.gov/d/tkzw-k3nq) and
[plant data](https://data.sf.gov/d/vmnk-skih) under PDDL 1.0. The bark uses
Charlotte Baglioni's [Chinese Hackberry Bark](https://polyhaven.com/a/chinese_hackberry_bark)
from Poly Haven under CC0 1.0. Procedural geometry draws on Photoreal Trees
generator output and ez-tree conventions. The generated asset provenance
records its input hashes, terms and processing.

### Rust crates

The native build depends on crates from crates.io under permissive
licences. A summary by declared licence is generated at the end of this file
(see [Rust crate licences](#rust-crate-licences)). Two crates (`r-efi`)
offer LGPL-2.1-or-later only as one option of a choice that includes MIT;
the project uses them under MIT or Apache-2.0.

Some crates are licensed under the Apache License 2.0 alone (the
`Apache-2.0` row of that table, among them `rapier3d`, `parry3d`,
`nalgebra`, `winit` and `cpal`). A build of the game contains their object
code, so the licence text they require is kept in
[LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

### wgpu-hal (modified copy)

`native/vendor/wgpu-hal/` is a copy of the `wgpu-hal` 30.0.2 crate from the
wgpu project (<https://github.com/gfx-rs/wgpu>), MIT OR Apache-2.0, used in
place of the crates.io release. Earth Online changed its Metal backend so
that one shader module can be compiled in Metal's relaxed math mode instead
of fast math; the changed places are marked "Earth Online change", and
[native/vendor/wgpu-hal/EARTH-ONLINE.md](native/vendor/wgpu-hal/EARTH-ONLINE.md)
lists them with the source crate's SHA-256. Licence texts:
[LICENSE.MIT](native/vendor/wgpu-hal/LICENSE.MIT),
[LICENSE.APACHE](native/vendor/wgpu-hal/LICENSE.APACHE).

### Surveyed street-tree growth records

`native/eo-props/data/survey-models-v1.json.gz` contains quantised procedural
output from the Photoreal Trees generator (GPL-3.0), using San Francisco
Public Works street-tree data (PDDL 1.0) and the species table described in
`native/eo-props/data/sf-tree-species-v1.NOTICE.txt`. The accompanying
`survey-models-v1.json.NOTICE.txt` identifies the inputs and digests.
The accompanying shoot orientations and individual blade samples in
`survey-foliage-v1.json.gz` come from the same procedural generator.
`survey-foliage-v1.json.NOTICE.txt` records the exporter and input digests.
`survey-forms-v1.json.gz` (`--tree-forms`) is output of the same generator, reshaped
by `scripts/vegetation/build-survey-forms.py` with the same city data and the USDA
Forest Service Urban Tree Database (RDS-2016-0005);
`survey-forms-v1.json.NOTICE.txt` lists its inputs and digests.
`crown-outlines-v1.json` holds crown sizes and outlines by species, measured by
`scripts/vegetation/crown-lidar/` from the USGS 3D Elevation Program's San Francisco
survey of April 2023 (public domain) at the trees of the city list (PDDL 1.0). Building
footprints (DataSF, PDDL 1.0; OpenStreetMap, ODbL 1.0) served only to reject trees.
The original meshes use the game's existing vegetation atlas.
The optional `public/assets/vegetation/survey-sprays-v1.png` is baked from
these procedural records by `scripts/vegetation/bake-survey-sprays.py`.
Its adjacent provenance file lists the licence, sources and SHA-256.

### ez-tree (port)

`native/eo-props/src/eztree/` is a Rust port of ez-tree's tree generator.
MIT License, Copyright (c) 2024 Daniel Greenheck. Full text:
[native/eo-props/src/eztree/LICENSE](native/eo-props/src/eztree/LICENSE).

### Cloud Lab (port)

[native/eo-render/cloud_lab.rs](native/eo-render/cloud_lab.rs) ports the
[cumulus recipe and distance field](https://github.com/lovisdotio/cloud-lab/blob/ca81df11147cdfc32b9a65cac83fc8c7dc6e5ba3/engine/forms.mjs)
by Lovis Odin. The renderer uses its own noise, weather and light.
MIT License, Copyright (c) 2026 Lovis Odin.
[Full licence](native/eo-render/LICENSE-cloud-lab).

### tidewater (port)

Parts of the water model in `native/eo-water/` are ported from tidewater.
MIT License, Copyright (c) 2026 DRG Software Solutions LLC. Full text:
[native/eo-water/LICENSE-tidewater.md](native/eo-water/LICENSE-tidewater.md).

### ACES 2.0 output transform (port)

`native/eo-look/src/tone/aces2.rs` is a Rust translation of the Academy
Color Encoding System 2.0 reference CTL (aces-aswf/aces-core and
aces-output), Copyright Contributors to the ACES Project, Apache License 2.0
([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). The source commit,
file digests and the changes made are in
[native/eo-look/data/camera/ACES.NOTICE.txt](native/eo-look/data/camera/ACES.NOTICE.txt).

### Weather and tide data in the native crates

- **NOAA / National Weather Service ASOS METAR reports** of San Francisco
  International Airport (KSFO), 2014-2023, as archived by the Iowa
  Environmental Mesonet (Iowa State University): public domain (U.S.
  Government work). Summarised in
  `native/eo-look/data/ksfo-clear-day-sky.csv`; source, query and digests in
  its `.NOTICE.txt`.
- **NOAA National Ocean Service CO-OPS**, station 9414290 hourly wind and
  current station SFB1203 harmonic constants: public domain (U.S.
  Government work). Summarised in
  `native/eo-water/data/golden-gate-climate.json`; source and digests in its
  `.NOTICE.txt`.

## Fonts

- **kenpixel** (`native/assets/fonts/kenpixel.ttf`), from Kenney Fonts
  (https://www.kenney.nl/assets/kenney-fonts): CC0 1.0. The interface's
  fallback font. Source and digest:
  [native/assets/fonts/kenpixel.LICENSE.txt](native/assets/fonts/kenpixel.LICENSE.txt).
- **Overpass 3.0.5** (read when present): SIL Open Font License 1.1,
  Copyright 2015 Red Hat, Inc. (the font is dual OFL-1.1 / LGPL-2.1; used
  under OFL-1.1). The sign atlases rasterise its glyphs when the sign art
  folder is present, and `scripts/assets/build-signal-poles-v1.py` bakes them
  into the push buttons' R10-3e(CA) sign in `public/assets/signal-poles/` (its
  digest is in that set's provenance). `scripts/blender-buildings/supermarket/`
  draws every label, price tag, menu and sign in the Bay Market's textures in
  it, and extrudes the storefront sign's letters from it
  (`public/assets/buildings/supermarket/`): each of those assets names
  Overpass, the files it was drawn with and their SHA-256 in its provenance,
  and the OFL text is in
  [public/assets/buildings/supermarket/bay-market-fonts.LICENSE.txt](public/assets/buildings/supermarket/bay-market-fonts.LICENSE.txt).
  The font file is not copied into the repository.
  Source and digest are in `native/eo-props/data/sign-art-manifest.json`.
- **Handwriting and print on household items** (`books_stack`, `fridge`, `mail_pile`, and the everyday things
  `bag_cloth_slumped`, `bookcase_low_filled`, `papers_magnets_panel`, `things_beside_stove`, `things_cabinet_top`,
  `things_coffee_table`, `things_counter_back`, `things_sink_side`, `toaster_two_slot`):
  SIL Open Font License 1.1. Glyphs are drawn into the items' textures; no font
  file is copied into the repository. The licence texts are in
  [public/assets/items/household-items-fonts.LICENSE.txt](public/assets/items/household-items-fonts.LICENSE.txt).
  - [Caveat](https://github.com/google/fonts/tree/main/ofl/caveat): Copyright 2014 The Caveat Project Authors (https://github.com/googlefonts/caveat)
  - [EB Garamond](https://github.com/google/fonts/tree/main/ofl/ebgaramond): Copyright 2017 The EB Garamond Project Authors (https://github.com/octaviopardo/EBGaramond12)
  - [Gochi Hand](https://github.com/google/fonts/tree/main/ofl/gochihand): Copyright (c) 2011, Juan Pablo del Peral (juandelperal@htfonts.com)
  - [Libre Franklin](https://github.com/google/fonts/tree/main/ofl/librefranklin): Copyright 2020 The Libre Franklin Project Authors (https://github.com/googlefonts/Libre-Franklin)
  - [Oswald](https://github.com/google/fonts/tree/main/ofl/oswald): Copyright 2016 The Oswald Project Authors (https://github.com/googlefonts/OswaldFont)
  - [Reenie Beanie](https://github.com/google/fonts/tree/main/ofl/reeniebeanie): Copyright (c) 2010, James Grieshaber (james@typeco.com)

## City and map data (shipped)

Each data file under `public/data/sf/` has a `*.NOTICE.txt` beside it with
its source, retrieval, SHA-256 and required attribution. `sf-city.json.gz`
carries its sources under `meta.sources`.

- **OpenStreetMap**: © OpenStreetMap contributors, Open Database License
  (ODbL) 1.0, https://www.openstreetmap.org/copyright. Used in
  `sf-city.json.gz`, `sf-lots-parks.json.gz`, `sf-parking-osm.json.gz`, `sf-lot-survey.json.gz`, `sf-garages.json.gz`,
  `sf-map-citywide.json.gz`, `building-metadata/`, `sf-parcel-fronts-v1.bin.gz` (its road distances), the [traffic stop controls](native/eo-data/data/sf-traffic-stops.NOTICE.txt),
  the [San Francisco passenger rail routes and boarding points](native/eo-landmarks/data/sf-trains.NOTICE.txt),
  the [4th & King terminal tracks and islands](native/eo-landmarks/data/sf-terminal.NOTICE.txt),
  and the [7th & Harrison underpass site](native/eo-props/data/underpass-7th-harrison.NOTICE.txt),
  and through the street grades of `native/assets/sf-decks-v1.json`.
  These are Derivative Databases of OpenStreetMap and
  are offered under the ODbL; publishing a modified version of them obliges
  you to publish it under the ODbL too. The ODbL does not apply to the code.
- **OpenStreetMap contributors**. The [Canberra campus test extract](native/eo-app/tests/osm-derived/v1/canberra.NOTICE.txt)
  contains four building footprints and their nodes. © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
  The complete derived database is included as `canberra.json` under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- **DataSF**, City and County of San Francisco: Open Data Commons Public
  Domain Dedication and License (PDDL) 1.0. Building Footprints
  (`ynuv-fyni`), SF Shoreline and Islands, Stormwater inlets, drains and
  catch basins (`jtgq-b7c5`, maintained by the SFPUC), Registered Business
  Locations (`g8m3-pdis`), the Assessor Historical Secured Property Tax
  Rolls (`wv5m-vpq2`), the Street Tree List (`tkzw-k3nq`, San Francisco
  Public Works; `sf-tree-sizes.json.gz`), San Francisco Public Works' Streets
  Data - Pavement Condition Index (PCI) Scores (`5aye-4rtt`) and Historical
  PCI Scores (`78va-8dhi`) in `sf-pavement.json.gz`, and the SFMTA's MTA Bike
  Network Linear Features (`ygmz-vaxd`) in `sf-bikeways.json.gz`, and its
  Parking regulations (`hi6h-neyh`), Parking Meters (`8vzz-qzz9`) and Traffic
  Signals (`ybh5-27n2`) in `sf-street-survey.json.gz`, and its On-Street
  Parking Census (`9ivs-nf5y`), SFMTA Managed Off-street Parking
  (`vqzx-t7c4`) and Blue Curb Spaces (`g69s-9jxr`), with the same regulations
  and meters, in `sf-parking.json.gz`, and the San Francisco
  Plant Finder (`vmnk-skih`; its sidewalk plants' type, bloom time, flower colour
  and size) in `native/eo-props/data/sf-ground-plants-v1.json`, and the
  Parcels - Active and Retired (`acdm-wktn`; the active lots' outlines and
  property lines) in `sf-parcel-fronts-v1.bin.gz`, and the Analysis
  Neighborhoods (`j2bu-swwd`) in `sf-frontage-areas-v1.json.gz`. The same
  file carries the Planning Department's Historic Districts (`63x5-g3m4`),
  public domain per the dataset's metadata.
- **USDA Forest Service, Urban Tree Database** (`sf-tree-allometry.json`):
  McPherson, E. Gregory; van Doorn, Natalie S.; Peper, Paula J. 2016. Urban
  tree database. Fort Collins, CO: Forest Service Research Data Archive.
  Updated 21 January 2020. https://doi.org/10.2737/RDS-2016-0005 (report:
  Gen. Tech. Rep. PSW-GTR-253, https://doi.org/10.2737/PSW-GTR-253). U.S.
  Government work: "can be used without additional permissions or fees";
  the citation is requested. [Build record](public/data/sf/sf-tree-allometry.NOTICE.txt).
- **World ecoregion and climate grid**
  (`native/eo-props/data/biome-grid-v1.bin.gz`): Ecoregions 2017 (c) RESOLVE
  (Dinerstein et al. 2017, doi:10.1093/biosci/bix014), CC BY 4.0; Koeppen-Geiger
  maps (Beck et al. 2023, doi:10.1038/s41597-023-02549-6), CC BY 4.0 as the
  text of https://www.gloh2o.org/koppen/ states. To confirm before a release:
  the link under those words points at the CC BY-NC 4.0 deed and the figshare
  record names no licence. Both rasterised to 0.25 degrees; see the
  [build record](native/eo-props/data/biome-grid-v1.NOTICE.txt).
- **SF Planning, San Francisco Land Use** (`c5ge-t6pj`): CC0 1.0, as
  recorded in `public/data/sf/building-metadata/*/index.json`.
- **U.S. Geological Survey, 3D Elevation Program** (1 m DEM in
  `sf-elevation.bin.gz`, `native/assets/sf-decks-v1.json` and `golden-gate-park-relief.bin.gz`; 1 arc-second DEM for the far shore, read when
  present): public domain (U.S. Government work). Credit: U.S. Geological
  Survey.
- **OpenStreetMap contributors**. The closed movable road spans at Islais Creek use ODbL 1.0 way and node records. [Source versions and digests](native/eo-data/data/movable-road-spans.NOTICE.txt).
- **OpenStreetMap contributors**. Connections between elevated parking aisles use shared
  OSM nodes under ODbL 1.0. [Source versions and digests](native/eo-data/data/parking-junctions.NOTICE.txt).
- **USGS 3DEP classified LiDAR**, CA_SanFrancisco_1_B23. Elevations for bridge roads, Saint Charles Avenue and its service drive
  use classified bridge-deck and exposed ground returns. U.S. Geological Survey, public domain.
  [Survey inputs and digests](native/eo-data/data/bridge-roads.NOTICE.txt).
  The Golden Gate lamp stations and head heights use the same survey.
  [Lamp survey and digests](native/eo-landmarks/data/golden-gate-lamps.NOTICE.txt). The concrete pylon crown measurements use the same public-domain survey. [Pylon survey and digests](native/eo-landmarks/data/golden-gate-pylons.NOTICE.txt).
- **Golden Gate Park tree crowns** use Kyle Kristian Kabasares’s 2 m San Francisco height-above-ground raster, v1 (2025), derived from USGS 3DEP, under CC BY 4.0. The builder masks heights with SF Planning’s Urban Tree Canopy (PDDL 1.0) and the shipped park geometry, then segments and fits crown ellipses. [Height raster](https://doi.org/10.5281/zenodo.15443630) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [SF canopy polygons](https://data.sf.gov/d/ni2e-vpbg) · [Derived data notice](public/data/sf/golden-gate-park-canopy.NOTICE.txt)
- **The other mapped greens' trees** (`sf-park-trees.bin.gz`) are measured from the same Kabasares height map (CC BY 4.0), with greens and footprints from OpenStreetMap contributors (ODbL 1.0), footprints from DataSF (PDDL 1.0) and bare ground from the public-domain USGS 3DEP 1 m DEM; the park species mixes cite SF Recreation and Park’s plans and tree reports. [Derived data notice](public/data/sf/sf-park-trees.NOTICE.txt)
- **Conservatory Valley flowerbed outlines and mapped palm stems** are derived from OpenStreetMap. © OpenStreetMap contributors, ODbL 1.0. The Conservatory’s reconstructed glazing and joinery draw on the public preservation record and the restoration architects’ account. [Garden notice](public/data/sf/conservatory-garden.NOTICE.txt) · [SF Planning case 2014.0690A](https://commissions.sfplanning.org/hpcpackets/2014.0690A.pdf) · [Architectural Resources Group](https://www.argcreate.com/portfolio/conservatory-of-flowers/)
- **Golden Gate Park ground cover** uses USDA FPAC-BC Geospatial Enterprise Operations’ 2022 California NAIP imagery (public domain), SF Planning's Urban Tree Canopy (ODC PDDL), and Kyle Kristian Kabasares’ USGS-derived height map (CC BY 4.0). The park outline contains © OpenStreetMap contributors’ data under ODbL 1.0. [Ground field provenance](public/data/sf/golden-gate-park-ground.NOTICE.txt) · [Ground material observations](public/data/sf/golden-gate-park-surface.NOTICE.txt) · [Overlapping crowns and habitat site provenance](public/data/sf/golden-gate-park-habitat.NOTICE.txt).
- **Frontage survey** (`sf-frontage-survey-v1.bin.gz`) measures the ground where each house meets its street from the public-domain USGS 3DEP 1 m bare-earth DEM (projects CA_SanFrancisco_B23 and CA_CaliforniaGaps_B23), against the lots of `sf-parcel-fronts-v1.bin.gz` (DataSF, PDDL 1.0) and the kit's building fronts from OpenStreetMap contributors' data under ODbL 1.0; its setback ground classes come from ESA WorldCover 2021 (CC BY 4.0, credited below) and, at Liberty Hill, from USGS 3DEP lidar and USDA NAIP (public domain). [Sources, digests and method](public/data/sf/sf-frontage-survey-v1.NOTICE.txt)
- **Polo Fields cycling terrain** uses the public-domain USGS 3DEP 1 m San Francisco B23 bare-earth survey in a corridor defined by OpenStreetMap contributors’ geometry, ODbL 1.0. [Elevation source and hashes](public/data/sf/golden-gate-park-cycle-grade.NOTICE.txt)
- **Polo Fields cycling oval** uses the full centerline of two OpenStreetMap ways, © OpenStreetMap contributors, ODbL 1.0. [Coordinates, source records and hashes](public/data/sf/golden-gate-park-cycle-alignment.NOTICE.txt)
- **Polo Fields upper running and riding track** uses OpenStreetMap contributors’ mapped boundaries under ODbL 1.0 and USDA FPAC-BC Geospatial Enterprise Operations’ 2022 NAIP observations (public domain). [Source relation](https://www.openstreetmap.org/relation/7002077) · [Derived data and attribution](public/data/sf/golden-gate-park-upper-track.NOTICE.txt). The worn verge also uses Kyle Kristian Kabasares’s USGS-derived above-ground height map under CC BY 4.0. [Wear field provenance](public/data/sf/golden-gate-park-upper-wear.NOTICE.txt)
- **Polo Fields trackside hedge** uses the public-domain USGS 3D Elevation Program San Francisco B23 point cloud and USDA National Agriculture Imagery Program imagery, with the OpenStreetMap outer track boundary under ODbL 1.0. The city identifies the planting as Australian tea tree shrubs. The model uses original inferred shoots. [Source notice](public/data/sf/golden-gate-park-polo-hedge.NOTICE.txt) · [USGS survey metadata](https://portal.opentopography.org/usgsDataset?dsid=CA_SanFrancisco_1_B23) · [San Francisco park record](https://sfrecpark.org/Facilities/Facility/Details/Polo-Field-419) · [Botanical description](https://vicflora.rbg.vic.gov.au/flora/taxon/cceb9dbe-48dc-494b-84a8-8a84693b48e0)
- **Golden Gate Park pavement widths** derive from the SFMTA Right of Way curb lines (Steph A. Nelson, Manzell Blakeley, Public Works, SFGIS, SFMTA), SFMTA Digital Curb (PDDL 1.0), OpenStreetMap contributors (ODbL 1.0), and 2022 USDA NAIP imagery (public domain). [City curb service](https://services.sfmta.com/arcgis/rest/services/ROW/rightofway/MapServer/1) · [Digital Curb](https://data.sf.gov/d/atn5-adnf) · [Inputs, licensing and hashes](public/data/sf/golden-gate-park-widths.NOTICE.txt)
- **Golden Gate Park walkways, lake shorelines and the Conservatory Valley steps** use OpenStreetMap contributors’ data under ODbL 1.0. The 2022 USDA NAIP survey (public domain, USDA Farm Production and Conservation – Business Center, Geospatial Enterprise Operations) provides the width estimates for the central stair and its landings. [Trail notice](public/data/sf/golden-gate-park-trails.NOTICE.txt) · [Lake notice](public/data/sf/golden-gate-park-lakes.NOTICE.txt) · [NAIP collection](https://catalog.data.gov/dataset/national-agriculture-imagery-program-naip-imagery)
- **NOAA NCEI Continuously Updated Digital Elevation Model (CUDEM)**, 1/9
  arc-second topobathymetric tiles (seabed in `sf-elevation.bin.gz`): public
  domain (U.S. Government work). Cite as: Cooperative Institute for Research
  in Environmental Sciences (CIRES) at the University of Colorado, Boulder,
  2014, https://doi.org/10.25921/ds9v-ky35. Not for navigation; NOAA and
  NCEI give no warranty and do not endorse this product.
- **NOAA NCEI ETOPO 2022**, 15 arc-second global relief. The regional shelf and
  Bay subset supplies offshore soundings beyond the detailed city grid. US
  Government public-domain data. [Dataset](https://doi.org/10.25921/fd45-gt74)
  and [build record](public/data/sf/sf-shelf.NOTICE.txt). The planetary pilot
  uses a separate [half-degree sample](public/data/planet/relief.NOTICE.txt)
  of the same NOAA NCEI dataset under [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- **U.S. Geological Survey geologic map databases** (`native/assets/sf-lithology-v1.json.gz`:
  the map units read as rock classes): Blake, M.C., Jr., Graymer, R.W., and
  Jones, D.L., 2000, MF-2337; Bonilla, M.G., 1998, Open-File Report 98-354;
  Graymer, R.W., 2000, MF-2342. Public domain (U.S. Government work). Credit:
  U.S. Geological Survey; no endorsement implied. Sources, digests and the
  unit table are in the [build record](native/assets/sf-lithology-v1.NOTICE.txt).
- **ESA WorldCover 10 m 2021 v200** (`sf-land-cover.bin.gz`): © ESA
  WorldCover project 2021 / Contains modified Copernicus Sentinel data
  (2021) processed by ESA WorldCover consortium. Zanaga, D. et al., 2022,
  https://doi.org/10.5281/zenodo.7254221. Creative Commons Attribution 4.0
  International (CC BY 4.0); attribution is required.
- **USDA NAIP orthoimagery**, through the USGS National Map image service:
  public domain. `native/assets/roof-colours-v1.bin.gz` and
  `native/assets/ground-green-v1.bin.gz` are measurements derived from it
  (roof colours and vegetation shares); no imagery is stored in the
  repository. Credit: U.S. Geological Survey.
- **California street-design standards**: values cited from the California
  MUTCD, the California Vehicle Code, the Caltrans Highway Design Manual and
  Standard Plans, and San Francisco local standards, as listed with
  document, edition, section and URL in
  `scripts/world-data/sources/california-street-standards.json`.

City transit, service and response markings shown in the simulation are
fictional.

## Models and textures (shipped)

Every file under `public/assets/` has a provenance file beside it with its
source, licence and SHA-256; the program refuses a file that does not match.

- **Poly Haven** texture sets and models: CC0 1.0. Per-set authors, pages,
  download URLs and digests are in `public/assets/polyhaven-*.provenance.json`,
  `public/assets/facade-atlas-v2.provenance.json` (the facade atlas; authors
  Rob Tuytel, Dimitrios Savva, Amal Kumar, Dario Barresi and Charlotte
  Baglioni) and `public/assets/facade-detail-v1.provenance.json` (repacked
  from shipped atlas cells).
- **ambientCG**: CC0 1.0. The bark texture of the vegetation atlas
  (Bark001). The CC0 legal text is in
  `public/assets/world-assets-cc0-v1.LICENSE.txt`.
- **Vehicle surface `vinyl-floor-speckle`** (`external/vehicle-surfaces/`, the bus and light
  rail floor): AI generated. The source picture was made with the codex CLI (codex-cli 0.172.0,
  its image generation tool) from a description of the material alone; the height, normal and
  roughness maps are computed from it by `native/tools/vehicle_surfaces.py`.
- **Vegetation atlas** (`public/assets/vegetation/`): leaf, grass and flower
  textures and meshes from ez-tree by Daniel Greenheck (MIT), and the
  ambientCG bark (CC0). Terms:
  [public/assets/vegetation/ez-vegetation-v1.LICENSE.txt](public/assets/vegetation/ez-vegetation-v1.LICENSE.txt).
- **Hand-built buildings** (`public/assets/buildings/`): original geometry
  built in Blender by `scripts/blender-buildings/` from open data (DataSF
  footprints, LiDAR heights, the assessor roll). Per-building provenance
  beside each model.
- **Vehicles** (`public/assets/vehicles/fleet-v3/`): hand-built in Blender
  for this project; see `build-report.json` beside them. The fleet-v4 bodies
  (`public/assets/vehicles/fleet-v4/`, drawn only with `--fleet-v4`) are those
  bodies detailed in Blender by `scripts/assets/enhance-vehicles/`; no
  third-party geometry or pixels. Per-body provenance:
  `public/assets/vehicles/fleet-v4/fleet-v4.provenance.json`.
- **Vehicles, fleet-v5** (`public/assets/vehicles/fleet-v5/`, drawn only with
  `--fleet-v5`): `sedan`, an invented mid-size saloon, and `sedanSport`, an
  invented sport sedan, both with no real maker, model or badge. For each,
  the design pictures came from image generators and one body was generated
  from them with Tripo Studio on 2026-12-25. The outer shape was measured
  from that body; the car itself is built part by part with this project's
  own Blender scripts, and no generated mesh or texture is in the files.
  Tripo's terms are applied to them as to the animals below:
  each file keeps its AI-generated label (`asset.extras.aiGenerated`), and it
  may not be used to develop, train or improve AI or machine-learning models
  that compete with Tripo (Holymolly). Provenance:
  `public/assets/vehicles/fleet-v5/sedan.provenance.json` and
  `public/assets/vehicles/fleet-v5/sedanSport.provenance.json`.
- **Animals** (`public/assets/animals/`): a French bulldog, a rock pigeon,
  and an American crow (*Corvus brachyrhynchos*). Each began as a scan
  generated with Tripo on the owner's paid plan (rights held by the owner;
  the generation task IDs were not recorded), was rigged and animated for the
  owner, and is retopologised, baked and exported in four LODs by
  `scripts/assets/animals/build-animals-v1.py` (bulldog and rock pigeon) or
  `scripts/assets/animals/build-crow-v1.py` (American crow). The dog's puddle
  and poop props come from the same rigged scene. Sources (off-repository
  store, `artifacts/tripo/animals-v1/` and `artifacts/tripo/crow-v1/`),
  digests and the build recipes are in
  `public/assets/animals/animals-v1.provenance.json`,
  `public/assets/animals/crow-v1.provenance.json`, and the provenance beside
  each file. Tripo's terms (https://www.tripo3d.ai/terms, updated 2026-11-13)
  let a paid user publish, distribute and license these models (section
  5.2.2), on two conditions (section 3.2) that go with them: each bulldog,
  pigeon and crow file says in its own metadata that it was AI-generated with
  Tripo (`asset.generator`, `asset.extras.aiGenerated`), and that label may
  not be removed, altered or obscured; and the models may not be used, nor may
  anyone be permitted to use them, to develop, train or improve AI or
  machine-learning models that compete with Tripo (Holymolly). The puddle and
  poop props are not Tripo output.
- **Household items** (not in the repository: `external/household-items/`, pinned by
  `native/assets/household-items.json`): 130 items, installed by
  `scripts/assets/household-items/items/src-scripts/install.py`. Each item's
  folder has a provenance file with its source files, authors, links, licences
  and SHA-256. Modified from their sources: resized, re-origined, retextured,
  worn, split into moving parts and, for some, texture-halved by script.
- **Household items from Poly Haven** (models, or made by script around a scan; CC0 1.0):
  - [Television_01](https://polyhaven.com/a/Television_01), Gabriel Radić: `television_tube_small`
  - [alarm_clock_01](https://polyhaven.com/a/alarm_clock_01), Yann Kervran; James Ray Cock: `alarm_clock_twin_bell`
  - [desk_lamp_arm_01](https://polyhaven.com/a/desk_lamp_arm_01), Yann Kervran; Kuutti Siitonen: `desk_lamp_jointed`
  - [dustpan](https://polyhaven.com/a/dustpan), Balen: `dustpan_painted`
  - [faded curtain panel, drawn further across, pulled toward one side](https://polyhaven.com/a/rough_linen), made by script; fabric scan by colormass and Rico Cilliers: `curtain_faded_drawn`
  - [faded curtain panel, pushed well back](https://polyhaven.com/a/rough_linen), made by script; fabric scan by colormass and Rico Cilliers: `curtain_faded_gathered`
  - [garden_hose_wall_mounted_01](https://polyhaven.com/a/garden_hose_wall_mounted_01), Kuutti Siitonen: `hose_wall_reel`
  - [hanging_picture_frame_02](https://polyhaven.com/a/hanging_picture_frame_02), James Ray Cock: `picture_frame_white_wide`. Its print is a chart of 1857 by the United States Coast Survey, public domain ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:1857_U.S._Coast_Survey_Chart_or_Map_of_the_Chesapeake_Bay_-_Geographicus_-_ChesapeakeBay2-uscs-1857.jpg))
  - [long wooden curtain rod with end knobs](https://polyhaven.com/a/weathered_brown_planks), made by script; wood scan by Dimitrios Savva and Rico Cilliers: `curtain_rod_long`
  - [loose square cushion](https://polyhaven.com/a/throw_pillows_01), Serhii Khromov (scan); covers by script: `cushion_loose_faded_print`, `cushion_loose_green`
  - [metal_trash_can](https://polyhaven.com/a/metal_trash_can), GurJas Studios: `trash_can_metal`, `trash_can_metal_dented`
  - [modern_ceiling_lamp_01](https://polyhaven.com/a/modern_ceiling_lamp_01), James Ray Cock: `ceiling_lamp_globe`
  - [modern_wooden_cabinet](https://polyhaven.com/a/modern_wooden_cabinet), Patrik Pangerl: `cabinet_low_long`
  - [old_wooden_floor_01](https://polyhaven.com/a/old_wooden_floor_01), Charlotte Baglioni and Dario Barresi, and [old_wooden_floor_02](https://polyhaven.com/a/old_wooden_floor_02), Charlotte Baglioni and Jenelle van Heerden (scans); boards and wear by script: `floor_oak_dining`, `floor_oak_entry`, `floor_oak_hall_cross`, `floor_oak_hall_long`, `floor_oak_living`, `floor_oak_threshold_100`, `floor_threshold_oak_071`, `floor_threshold_oak_081`
  - old_wooden_floor_01 as above, with [SurfaceImperfections008](https://ambientcg.com/view?id=SurfaceImperfections008), [SurfaceImperfections013](https://ambientcg.com/view?id=SurfaceImperfections013) and [Smear008](https://ambientcg.com/view?id=Smear008), Lennart Demes (ambientCG); boards and wear by script: `floor_fir_bedroom`, `floor_fir_closet`, `floor_fir_closet_tunnel`, `floor_fir_landing`
  - [old_linoleum_flooring_01](https://polyhaven.com/a/old_linoleum_flooring_01), Charlotte Baglioni, with [concrete_floor_worn_001](https://polyhaven.com/a/concrete_floor_worn_001), Dimitrios Savva and Rico Cilliers, and the three ambientCG scans above: `floor_vinyl_kitchen`; the same without the linoleum, tiles by script: `floor_tile_bath`
  - [painted_wooden_chair_01](https://polyhaven.com/a/painted_wooden_chair_01), Kuutti Siitonen: `chair_wood_white`
  - [painted_wooden_chair_02](https://polyhaven.com/a/painted_wooden_chair_02), Kirill Sannikov: `chair_wood_ladderback_blue`
  - [painted_wooden_nightstand](https://polyhaven.com/a/painted_wooden_nightstand), Kirill Sannikov: `nightstand_painted`
  - [planter_box_01](https://polyhaven.com/a/planter_box_01), James Ray Cock: `planter_box_wood`
  - [planter_pot_clay](https://polyhaven.com/a/planter_pot_clay), Amal Kumar: `pot_clay_stained`
  - [plastic_broom](https://polyhaven.com/a/plastic_broom), L: `broom_push_leaning`
  - [plastic_crate_01](https://polyhaven.com/a/plastic_crate_01), PierreB3D: `crate_plastic`
  - [plastic_monobloc_chair_01](https://polyhaven.com/a/plastic_monobloc_chair_01), Kuutti Siitonen: `chair_plastic_garden`
  - [pot_enamel_01](https://polyhaven.com/a/pot_enamel_01), Kuutti Siitonen: `pot_enamel`
  - [pull_chain_light_socket](https://polyhaven.com/a/pull_chain_light_socket), Josh Dean: `ceiling_socket_bulb_pull_chain`
  - [rubber_boots](https://polyhaven.com/a/rubber_boots), L: `boots_rubber_pair`
  - [small_wooden_table_01](https://polyhaven.com/a/small_wooden_table_01), Ulan Cabanilla: `table_low_wood`
  - [thin dark fringed throw with a woven border](https://polyhaven.com/a/poly_wool_herringbone), made by script; fabric scan by colormass and Rico Cilliers: `throw_blanket_dark_fringed`
  - [watering_can_metal_01](https://polyhaven.com/a/watering_can_metal_01), Charles Nderitu: `watering_can_galvanised`
  - [waxed canvas jacket and cloth tote on a two-hook rail](https://polyhaven.com/a/hessian_380), made by script; fabric scans by colormass and Rico Cilliers, wood scan by Dimitrios Savva and Rico Cilliers: `coat_on_hook`
  - [wicker_basket_01](https://polyhaven.com/a/wicker_basket_01), Kuutti Siitonen: `basket_wicker_shallow`
  - [wooden_cutting_board](https://polyhaven.com/a/wooden_cutting_board), Kuutti Siitonen: `cutting_board_wood`
  - [wooden_table_02](https://polyhaven.com/a/wooden_table_02), Serhii Khromov: `table_wood_plain`
  - [worn bordered rug](https://polyhaven.com/a/dirty_carpet), made by script; carpet scan from Poly Haven: `rug_worn_bordered`
  - [worn wooden armchair with leather cushions](https://polyhaven.com/a/modern_arm_chair_01), Vibrant Nordic (scan); wear by script: `armchair_wood_leather_worn`
  - [wall_clock](https://polyhaven.com/a/wall_clock), PierreB3D: `wall_clock_steel`
  - Parts of the everyday things, reshaped, repainted and joined by script:
    - [decorative_book_set_01](https://polyhaven.com/a/decorative_book_set_01), James Ray Cock, and the panorama [harties](https://polyhaven.com/a/harties), Greg Zaal: `bookcase_low_filled`
    - `frames_wall_mixed`, its frames modelled here, holds [Gray Day on the Bay](https://clevelandart.org/art/1957.423), William Merritt Chase, CC0 (Cleveland Museum of Art); a [beach](https://commons.wikimedia.org/wiki/File:AsburyParkBeach.jpg), Detroit Publishing Co., public domain; and a [street](https://commons.wikimedia.org/wiki/File:Looking_south_on_Spring_Street_from_First_Street,_Los_Angeles,_1900-1910_(CHS-2348).jpg), author unknown, public domain. The drawing and the cross stitch are ours
    - prints from the panoramas [flower_road](https://polyhaven.com/a/flower_road), [golden_bay](https://polyhaven.com/a/golden_bay), [hamburg_canal](https://polyhaven.com/a/hamburg_canal) and [lakeside](https://polyhaven.com/a/lakeside), Greg Zaal, and [gray_pier](https://polyhaven.com/a/gray_pier), Sergey Rudavin: `things_coffee_table`
    - a print from the panorama [autumn_field](https://polyhaven.com/a/autumn_field), Sergej Majboroda: `wall_calendar_paper`
    - prints from the panoramas [lilienstein](https://polyhaven.com/a/lilienstein) and [spiaggia_di_mondello](https://polyhaven.com/a/spiaggia_di_mondello), Andreas Mischok: `papers_magnets_panel`
    - [long_life_food](https://polyhaven.com/a/long_life_food), Mia Pecina Zorko, and [yellow_onion](https://polyhaven.com/a/yellow_onion), Kuutti Siitonen: `things_counter_back`
    - [wool_boucle](https://polyhaven.com/a/wool_boucle), colormass and Rico Cilliers: `laundry_basket_full`, `towel_hand_crumpled`
  - [hanging_picture_frame_01](https://polyhaven.com/a/hanging_picture_frame_01), James Ray Cock: `picture_frame_thin_print`. Its print is
    [Plantae Selectae No. 5, Anona](https://clevelandart.org/art/1957.191), Georg Dionysius Ehret, 1750 to 1773,
    CC0 (Cleveland Museum of Art)
- **Household items modelled for this project** (91; their scanned surfaces are CC0 1.0, listed next):
  `area_drain`, `bag_cloth_slumped`, `base_cabinet`, `basin_wall_or_pedestal`, `bath_mat`, `bathtub_alcove`, `bed_double_slept_in`, `bin_swing_top`, `bookcase_low_filled`, `books_stack`, `cabinet_filler`, `cardboard_box_taped`, `ceiling_light_dining`, `coping_metal`, `coping_stucco`, `cord_extension_floor`, `cord_lamp_to_socket`, `counter_run`, `counter_short`, `counter_sink`, `dish_rack`, `door_frame_071`, `door_frame_081_a`, `door_frame_081_b`, `door_frame_092`, `door_frame_100`, `door_frame_180`, `downpipe`, `drawer_base`, `dryer_vent`, `entry_gate`, `entry_gate_b`, `frames_wall_mixed`, `fridge`, `front_door_casing`, `front_door_lite`, `front_door_panelled`, `front_step_concrete`, `front_step_terrazzo`, `furnace_grille`, `garage_door`, `garage_door_glazed`, `garage_door_plain`, `grill`, `house_number_plate`, `jacket_over_chair`, `kettle`, `ladder`, `laundry_basket_full`, `laundry_line`, `mail_pile`, `mat_woven_small`, `medicine_cabinet`, `mini_blind_122x107`, `outlet_plate`, `outlet_plate_with_plug_cord`, `papers_magnets_panel`, `papers_table_pile`, `plant_broadleaf_small`, `plant_leafy_tall`, `porch_light`, `porch_light_b`, `rail_level`, `rail_post`, `rail_slope`, `range`, `room_door_28`, `room_door_32`, `shower_rail_curtain`, `sink`, `sink_base`, `slippers_cloth_pair`, `stool`, `switch_plate`, `table_lamp_cloth_shade`, `things_beside_stove`, `things_cabinet_top`, `things_coffee_table`, `things_counter_back`, `things_cutting_board`, `things_sink_side`, `toaster_two_slot`, `toilet_roll_holder`, `toilet_two_piece`, `towel_dish_on_hook`, `towel_hand_crumpled`, `towel_on_bar`, `vent_round`, `vent_square`, `wall_cabinet`, `wall_calendar_paper`.
- **Scanned surfaces on household items** (CC0 1.0): [Cardboard004](https://ambientcg.com/a/Cardboard004) (Lennart Demes (ambientCG)); [Chipboard004](https://ambientcg.com/a/Chipboard004) (Lennart Demes (ambientCG)); [Fabric030](https://ambientcg.com/a/Fabric030) (Lennart Demes (ambientCG)); [Ground054](https://ambientcg.com/a/Ground054) (Lennart Demes (ambientCG)); [Metal009](https://ambientcg.com/a/Metal009) (Lennart Demes (ambientCG)); [Metal032](https://ambientcg.com/a/Metal032) (Lennart Demes (ambientCG)); [Metal049A](https://ambientcg.com/a/Metal049A) (Lennart Demes (ambientCG)); [Paint001](https://ambientcg.com/a/Paint001) (Lennart Demes (ambientCG)); [PaintedWood009C](https://ambientcg.com/a/PaintedWood009C) (Lennart Demes (ambientCG)); [Paper001](https://ambientcg.com/a/Paper001) (Lennart Demes (ambientCG)); [Plastic010](https://ambientcg.com/a/Plastic010) (Lennart Demes (ambientCG)); [Plastic013B](https://ambientcg.com/a/Plastic013B) (Lennart Demes (ambientCG)); [Porcelain002](https://ambientcg.com/a/Porcelain002) (Lennart Demes (ambientCG)); [Rubber004](https://ambientcg.com/a/Rubber004) (Lennart Demes (ambientCG)); [Rust004](https://ambientcg.com/a/Rust004) (Lennart Demes (ambientCG)); [american_walnut_veneer](https://polyhaven.com/a/american_walnut_veneer) (Jenelle van Heerden); [blue_metal_plate](https://polyhaven.com/a/blue_metal_plate) (Rob Tuytel); [concrete_floor_02](https://polyhaven.com/a/concrete_floor_02) (Rob Tuytel); [brown_leather](https://polyhaven.com/a/brown_leather) (Rob Tuytel); [fine_grained_wood](https://polyhaven.com/a/fine_grained_wood) (Rob Tuytel); [hessian_380](https://polyhaven.com/a/hessian_380) (colormass and Rico Cilliers); [knitted_fleece](https://polyhaven.com/a/knitted_fleece) (colormass and Rico Cilliers); [metal_trash_can](https://polyhaven.com/a/metal_trash_can) (GurJas Studios); [oak_veneer_01](https://polyhaven.com/a/oak_veneer_01) (Jenelle van Heerden); [oak_veneer_05](https://polyhaven.com/a/oak_veneer_05) (Jenelle van Heerden); [poly_wool_herringbone](https://polyhaven.com/a/poly_wool_herringbone) (colormass and Rico Cilliers); [ribbed_corduroy](https://polyhaven.com/a/ribbed_corduroy) (colormass and Rico Cilliers); [rough_linen](https://polyhaven.com/a/rough_linen) (colormass and Rico Cilliers); [weathered_brown_planks](https://polyhaven.com/a/weathered_brown_planks) (Dimitrios Savva; Rico Cilliers); [white_stucco_02](https://polyhaven.com/a/white_stucco_02) (Dimitrios Savva).
- **Household couch** (`couch_three_seat_worn`): its shape was generated with Tripo
  Studio and rebuilt by script; the generated weave, normal and roughness maps
  were dropped, and its cloth is a scanned CC0 fabric. The plan the account was
  on when it was generated is not recorded. Tripo's terms apply to it as to the
  animals above: the file keeps its AI-generated label
  (`asset.extras.aiGenerated`), and it may not be used to develop, train or
  improve AI or machine-learning models that compete with Tripo (Holymolly).
- **Street props** (`public/assets/street-props/`): three models, all
  from Poly Haven under CC0 1.0: `cafeSet` (Outdoor Table Chair Set 01,
  James Ray Cock), `sandwichBoard` (Standing Chalkboard 01, ParzivalCG) and
  `utilityBox` (Utility Box 02, James Ray Cock). Source pages and digests are
  in `public/assets/street-props/street-props-v1.provenance.json`.
- **Signal poles** (`public/assets/signal-poles/`): built in code by
  `scripts/assets/build-signal-poles-v1.py` from the dimensions of Caltrans
  Revised Standard Plans ES-7C and ES-7E and the CA MUTCD 2026 (push button
  height, sign sizes; the R10-3e(CA) sign redrawn after Figure 2B-27(CA)); no
  third-party geometry or image is used. The push button sign's legends are
  Overpass glyphs (see [Fonts](#fonts)). Sources and digests:
  `public/assets/signal-poles/signal-poles-v1.provenance.json`.
- **Signal heads** (`public/assets/street-signals/`): built by
  `scripts/assets/build-street-signals-v1.py` from two models by
  Signalrenders, each licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
  "[McCain Leotek 12 Inch Signal Set](https://sketchfab.com/3d-models/mccain-leotek-12-inch-signal-set-5d1544f61cc74047a2453d55791882ba)"
  and "[McCain LED Pedestrian Signals Pack](https://sketchfab.com/3d-models/mccain-led-pedestrian-signals-pack-8c245f9477594831908c570c4f9a1385)".
  Only their geometry is used. Modified: one head of each kept, rescaled to
  the game's lens pitch and re-framed, a backplate with a yellow border added,
  the housings rebaked and weathered. The photographs the models carry as lens
  and face textures are not used: the lens and face images are drawn by the
  script.
  The sources' digests, what was changed and the built files' digests are in
  `public/assets/street-signals/street-signals-v1.provenance.json`. The
  licensor does not endorse this project.

### Not distributed

These are kept locally, untracked and ignored by Git, and are not part of
the repository or any release. Without the optional prop and vehicle
models the game draws simple proxies for those objects.

- 22 street-prop models made with a text-to-3D service, whose output terms
  are not recorded: `bench`, `bikeRack`, `bollard`, `busStopFlag`,
  `cobraArm`, `hydrant`, `lampBanner`, `lampCobra`, `lampHistoric`,
  `lantern`, `mailbox`, `newsBox`, `palm`, `palmFar`, `parkingMeter`,
  `payStation`, `signPole`, `signPost`, `signalHead`, `transitShelter`,
  `utilityPole` and `wasteBin`.
- The robo-cab and urban-utility vehicles, whose source model's origin is
  not recorded.

## Sounds (shipped)

- **House sounds** (`public/assets/sounds/house/`): 16 clips (doors, drawers,
  a blind, switches, a tap, a flush, a fridge, a clock, steps on grass) cut,
  filtered, faded and mixed to mono from 15 recordings by Joseph Sardin,
  [BigSoundBank](https://bigsoundbank.com/), each under CC0 1.0. Pages and
  digests of the originals: `house-sounds.provenance.json` there; the clips'
  own: `house-sounds.json`. `house-sounds-bank.json` names clips the sound
  bank already has.
- **Animal sounds** (`public/assets/animals/sfx/`): the leashed bulldog's
  23 clips (barks, breathing, sniffs, run taps, shaking, peeing, pooping,
  straining), cut, filtered, faded and mixed to mono by
  `scripts/assets/animals/build-animal-sounds-v1.py` from the originals
  below (off-repository store, `artifacts/sfx/animals-v1/`). Per-clip
  sources, cuts and digests are in
  `public/assets/animals/sfx/animal-sounds-v1.provenance.json`; the game's
  list of the clips is `native/assets/animal-sounds.json`.
  - Freesound recordings, each dedicated to the public domain under
    [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (licence
    read on each sound's page, 2026-12-01; no attribution required, credited
    here anyway):

    | Author | Freesound ID | Title | Licence |
    | --- | --: | --- | --- |
    | PHetish | [398885](https://freesound.org/s/398885/) | dog.wav | CC0 1.0 |
    | daddy\_z | [700079](https://freesound.org/s/700079/) | French Bulldog breaths heavy | CC0 1.0 |
    | felix.blume | [134820](https://freesound.org/s/134820/) | A dog groaning, moaning, sniffing, panting and grunting | CC0 1.0 |
    | td6d | [547563](https://freesound.org/s/547563/) | Dog - Snif - Sniffing - Animal - Breathing - Search.wav | CC0 1.0 |
    | giddster | [435368](https://freesound.org/s/435368/) | Dog shaking himself dry | CC0 1.0 |
    | launemax | [249926](https://freesound.org/s/249926/) | urinating on a wall | CC0 1.0 |
    | Breviceps | [445109](https://freesound.org/s/445109/) | Mud Splat | CC0 1.0 |
    | Funky\_Audio | [696017](https://freesound.org/s/696017/) | LIQImpt\_clay gentle drops plops and slaps\_Funky Audio\_FASS.wav | CC0 1.0 |
    | 15GPanskaBokstefflova\_Nicola | [461522](https://freesound.org/s/461522/) | dog\_running on stone tiles 2.wav | CC0 1.0 |
    | Nox\_Sound | [495390](https://freesound.org/s/495390/) | Foley\_Clothes\_Jacket\_Whoosh\_Sequence\_Stereo.wav | CC0 1.0 |

  - Paw steps, landings, the ramp slide and the hind-paw scrapes (10
    clips): generated with ElevenLabs Sound Effects on the owner's paid
    plan; rights held by the owner. They are **not part of this repository
    or its distribution**: the ElevenLabs Sound Effects terms
    (https://elevenlabs.io/creative-terms, Exhibit 4 §2, updated
    2026-10-09) forbid making the output available as isolated audio files.
    They are kept in the owner's local copy (`external/animal-sfx`, or the
    folder `EO_ANIMAL_SFX_ROOT` names) under those terms; the tracked
    `native/assets/animal-sounds-owner.json` pins them by size and SHA-256.
    A clone without them plays CC0 paw taps for the dog's steps; its
    landings, slide and claw scrapes are silent.

## Read when present (not in the repository)

These are downloaded from their source into `external/` by
`scripts/setup-assets.py` and never committed; the manifests named here pin
every file. The aerial imagery and the Golden Gate survey set are not part
of that setup: the imagery is fetched by its own tool, and the survey set is
read from the folder `EO_SURVEY_ROOT` names.

- **Microsoft Rocketbox motion tracks** (MIT License, Copyright (c) 2020
  Microsoft): 326 in-place clips from CodePawl's GLB repackaging. The
  installer extracts joint transforms and animation channels and verifies
  both the upstream and installed hashes. The original licence travels
  with the installed joint tracks. [Microsoft Rocketbox upstream](https://github.com/microsoft/Microsoft-Rocketbox)
  · [Motion manifest](native/assets/people-motions-manifest.json).
- **100STYLE dataset**, Ian Mason: Creative Commons Attribution 4.0
  International (CC BY 4.0). Walking and running styles for the street people
  and player, read from a GLB repackaging. Manifest:
  `native/assets/100style-manifest.json`.
- **HOLD: Humanoid Omniskill Loco-manipulation Dataset** (`--hero-locomotion`;
  `external/hero-motions/hold/`): RAI Institute and Boston Dynamics
  (https://github.com/rai-opensource/hold), licensed under Creative Commons
  Attribution 4.0 International (CC BY 4.0). Curated 120 Hz Vicon optical
  motion-capture locomotion trajectories (walks, jogs, runs, full-room sprints,
  sharp pivots, smooth speed transitions, turns-in-place, sidesteps, and
  backward walks) with calibrated heel and toe sole-contact bones. Retargeted
  at runtime to the Bip01 skeleton; downloaded files are not modified.
  Manifest: `native/assets/hero-motions-manifest.json`.
- **CMU Graphics Lab Motion Capture Database** (`--hero-locomotion` jump
  supplement; `external/hero-motions/`): The data used in this project was
  obtained from https://mocap.cs.cmu.edu/. The database was created with
  funding from NSF EIA-0196217. Licensed under `LicenseRef-CMU-Mocap`
  (https://mocap.cs.cmu.edu/faqs.php; free for use in commercial and
  non-commercial products, raw data may not be resold as-is). Airborne jump
  captures read from CodePawl's glTF 2.0 `skeleton/` repackaging on Hugging
  Face (`codepawl/cmu-mocap-glb`). Manifest:
  `native/assets/hero-motions-manifest.json`.
- **Sounds**: clips from Freesound through the FSD50K dataset (Fonseca et
  al., 2020, https://zenodo.org/records/4060432; the dataset is CC BY 4.0,
  each clip keeps its own licence, and only CC0 1.0 and CC BY 3.0 clips are
  used), and the SFX Kit by Wyzowl (https://github.com/wyzowl/sfx-kit, CC0
  1.0) for interface sounds. Every CC BY clip is credited by uploader,
  Freesound ID and title in
  [native/assets/AUDIO-CREDITS.md](native/assets/AUDIO-CREDITS.md).
  Manifest: `native/assets/audio-manifest.json`.
- **In-car radio music**: Kainotomic released the tracks under CC0 1.0 in
  the [Kaino Free Asset Library](https://kaino.dev/library/music). Bay Jazz
  plays “Tidal Satellite” and “Quiet Voltage”. Sunset Circuit plays “Quiet
  Spark” and “Drifting Anthem”. Install with
  `python3 scripts/setup-assets.py --only radio`. The
  [radio manifest](native/assets/radio-manifest.json) pins each original WAV
  and records its source page.
- **Poly Haven and ambientCG scanned surface sets**: CC0 1.0. Per-file
  source, authors, URL and digest in `native/assets/cc0-manifest.json`
  (written by `native/tools/fetch-cc0.mjs`, or `fetch_cc0.py` without Node).
- **FHWA Standard Highway Signs 2024** (MUTCD 11th Edition) vector layouts:
  public domain, a work of the U.S. Government (17 U.S.C. 105).
- **Caltrans California sign specification sheets**: used under the
  Caltrans conditions of use (https://dot.ca.gov/conditions-of-use), which
  the manifest records as a public-domain basis. A person reads them for
  dimensions; the program does not parse them. **Unconfirmed**: that
  reading of the conditions has not been independently reviewed.
- **Overpass** font: see [Fonts](#fonts).
- **USGS 3DEP 1 arc-second DEM** for the far shore: public domain.
  Manifest: `native/assets/dem-manifest.json`.
- **USDA NAIP aerial imagery** for the roof and yard survey tools: public domain.
- **USGS 3DEP lidar point cloud** (project CA_SanFrancisco_B23, work unit
  CA_SanFrancisco_1_B23, the Entwine copy on the AWS Open Data bucket
  `usgs-lidar-public`) for the hill builder's tree cook (`external/lidar`,
  fetched by `native/tools/fetch-lidar.py`; nothing of it is shipped) and
  `--yard-lidar-trees`: public domain (U.S. Government work). Credit: U.S.
  Geological Survey, 3D Elevation Program. Each area's files, URLs, retrieval
  times and SHA-256 are listed in its `PROVENANCE.json`.
- **DataSF "Parcels - Active and Retired"** (dataset acdm-wktn, City and
  County of San Francisco): Open Data Commons Public Domain Dedication and
  License (PDDL 1.0). The active parcels of one surveyed area, for the yard
  survey tool and `--yard-detail`; the query, its URL, the date and the
  sha-256 written beside them by `native/tools/fetch-parcels.py`.
- **The Golden Gate survey set** (`EO_SURVEY_ROOT`; read by the
  `eo_farshore::survey` readers). Manifest, with path, bytes and SHA-256 per
  file and each group's attribution: `native/assets/survey-manifest.json`
  (written by `native/tools/survey-manifest.mjs`, or `survey_manifest.py` without Node).
  - **U.S. Geological Survey, 3D Elevation Program**, 1 m DEM GeoTIFFs
    (projects CA_SanFrancisco_B23 and CA_NoCal_Wildfires_B5b_QL1_2018):
    public domain (U.S. Government work). Credit: U.S. Geological Survey,
    3D Elevation Program.
  - **NOAA NCEI CUDEM** 1/9 arc-second topobathymetric tiles: public domain
    (U.S. Government work). Cite as: Cooperative Institute for Research in
    Environmental Sciences (CIRES) at the University of Colorado, Boulder,
    2014, https://doi.org/10.25921/ds9v-ky35. Not for navigation; NOAA and
    NCEI give no warranty and do not endorse this product.
  - **USDA NAIP orthoimagery** (0.6 m RGB), through the USGS National Map
    image service: public domain (U.S. Government work,
    https://www.usa.gov/publicdomain/label/1.0/). Credit: Imagery: USDA NAIP,
    via the U.S. Geological Survey National Map.
    The Marin landing terrain colours use these tiles. The source URLs and
    file hashes are in [the Marin landing notice](native/assets/marin-landing.NOTICE.txt).
    The headland and Vista Point surface atlas uses the same USDA NAIP survey.
    Its [source tiles and attribution](native/assets/marin-headlands.NOTICE.txt) accompany the atlas.
    The distant Marin hills use a wider National Map export. [Overview image provenance](native/assets/marin-overview.NOTICE.txt).
  - **Poly Haven** scanned rocks and plants (glTF models and their 2k
    texture maps): CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/);
    no attribution required, credited to Poly Haven (polyhaven.com).
  - The USGS lidar point clouds listed in the download were not fetched; the
    manifest records them as such.

The sign art and sign font are pinned, with source URL, licence basis and
digest per file, in `native/eo-props/data/sign-art-manifest.json`. No
trademark or brand logo is drawn on any sign face.

### Blender AgX Base sRGB

`native/tools/import_agx.py` verifies and copies the user's local Blender
5.3 `datafiles/colormanagement/luts/AgX_Base_sRGB.cube` to
`external/agx/`. SHA-256
`e707a36f3e90ee79bc342332febf91334c02ce3974cac700ece00ca9d4507491`.
Blender's configuration credits [Troy Sobotka](https://github.com/sobotka/AgX)
and [Zijun Eary Zhou, Mark Faderbauer and Sakari Kapanen](https://github.com/EaryChow/AgX).
The table remains local and subject to the licence of the original
distribution. This repository does not redistribute the table or Blender.

## Removed material

- An earlier motion-capture pack was removed because its terms prohibit
  redistribution. The reusable motion sets above animate the verified
  MetaHuman characters.
- The NeuroMechFly body and the male CNS connectome tables were part of the
  browser build and are no longer in the repository.
- The earlier browser build and its JavaScript dependencies have been
  removed from the repository.

The optional 21 Beaver Street floor finish uses Dimitrios Savva’s *Wood Floor Worn* for Poly Haven, released under CC0 1.0. Eight board strips were cropped from the diffuse, OpenGL normal and roughness maps. The [material provenance](public/assets/buildings/beaver-terrace/finishes/floorboards.provenance.json) records the original files and their checksums. [Asset](https://polyhaven.com/a/wood_floor_worn) · [Licence](https://polyhaven.com/license)

The weathered 21 Beaver Street variant uses six CC0 photographic materials from Poly Haven. Amal Kumar photographed *Clay Roof Tiles 02*, Rob Tuytel created *Plaster Grey 04*, Dimitrios Savva created *White Stucco 02* and *Wood Floor Worn*, Charlotte Baglioni created *Gravel Floor 03*, and colormass and Rico Cilliers produced *Rough Linen*. The [surface manifests](public/assets/buildings/beaver-terrace/finishes/patina) list each input and its SHA-256. The optional fitted roof samples sixteen individual tile faces from Kumar’s scan for its [clay material](public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo/mission-clay.provenance.json). [CC0 licence](https://polyhaven.com/license)

## Rust crate licences

<!-- BEGIN GENERATED: cargo-licences -->
Generated from `cargo metadata --format-version 1 --manifest-path native/Cargo.toml`: the `license` field of every
third-party package in `native/Cargo.lock` (341 packages, including platform-specific ones a given build may not compile),
grouped by that field exactly as each crate declares it. Regenerate it after a dependency change.

| Declared licence | Packages | Crates |
| --- | --: | --- |
| `MIT OR Apache-2.0` | 173 | ahash 0.8.12, allocator-api2 0.2.21, android-activity 0.6.1, android_system_properties 0.1.6, anyhow 1.0.104, arrayvec 0.7.8, as-raw-xcb-connection 1.0.1, ash 0.38.0+1.3.281, bitflags 2.13.2, block-buffer 0.12.1, bumpalo 3.20.3, cc 1.11.2, cfg-if 1.0.5, core-foundation 0.9.4, core-foundation-sys 0.8.7, core-graphics 0.23.2, core-graphics-types 0.1.3, cpufeatures 0.3.1, crc32fast 1.5.5, crossbeam-utils 0.8.23, crypto-common 0.2.2, dasp_frame 0.11.0, dasp_sample 0.11.0, digest 0.11.3, document-features 0.2.12, downcast-rs 2.0.2, earcut 0.4.12, either 1.19.0, ena 0.14.4, errno 0.3.15, fdeflate 0.3.7, find-msvc-tools 0.1.15, flate2 1.1.11, futures-core 0.3.34, futures-task 0.3.34, futures-util 0.3.34, getrandom 0.3.4, getrandom 0.4.3, glam 0.30.10, glam 0.31.1, glam 0.32.1, glam 0.33.12, glam 0.34.3, glamx 0.3.1, gltf 1.4.1, gltf-derive 1.4.1, gltf-json 1.4.1, gpu-allocator 0.28.0, half 2.7.1, hash32 0.3.1, hashbrown 0.16.1, hashbrown 0.17.1, heapless 0.8.0, hermit-abi 0.5.3, hybrid-array 0.4.15, image-webp 0.2.4, itoa 1.0.19, jni 0.22.4, jni-macros 0.22.4, jni-sys 0.3.1, jni-sys 0.4.1, jni-sys-macros 0.4.1, jobserver 0.1.35, jpeg-decoder 0.3.2, js-sys 0.3.107, lazy_static 1.5.1, libc 0.2.191, litrs 1.0.1, lock_api 0.4.14, log 0.4.35, memmap2 0.9.12, meshopt 0.7.0, naga 30.0.2, naga-types 30.0.2, ndk 0.9.0, ndk-context 0.1.1, ndk-sys 0.6.0+11769913, num-bigint 0.4.8, num-complex 0.4.6, num-derive 0.4.2, num-derive 0.5.1, num-integer 0.1.47, num-rational 0.4.2, num-traits 0.2.19, num_cpus 1.17.0, once_cell 1.21.4, parking_lot 0.12.5, parking_lot_core 0.9.12, percent-encoding 2.3.2, pkg-config 0.3.34, png 0.18.1, presser 0.3.1, proc-macro-crate 3.5.0, proc-macro2 1.0.107, profiling 1.0.18, profiling-procmacros 1.0.18, quote 1.0.47, range-alloc 0.1.5, raw-window-metal 1.1.0, renderdoc-sys 1.1.0, robust 1.2.0, rstar 0.13.1, rtrb 0.3.6, rustc_version 0.4.1, rustversion 1.0.23, scopeguard 1.2.0, semver 1.0.28, serde 1.0.229, serde_core 1.0.229, serde_derive 1.0.229, serde_json 1.0.154, sha2 0.11.1, shlex 2.0.1, simdutf8 0.1.5, smallvec 1.16.5, smol_str 0.2.2, spade 2.15.1, stable_deref_trait 1.2.1, static_assertions 1.1.0, syn 2.0.119, syn 3.0.10, thiserror 1.0.69, thiserror 2.0.21, thiserror-impl 1.0.69, thiserror-impl 2.0.21, toml_datetime 1.1.3+spec-1.1.0, toml_edit 0.25.19+spec-1.1.0, toml_parser 1.1.5+spec-1.1.0, ttf-parser 0.25.1, typenum 1.20.1, unicode-segmentation 1.13.3, unicode-width 0.2.3, wasm-bindgen 0.2.130, wasm-bindgen-futures 0.4.80, wasm-bindgen-macro 0.2.130, wasm-bindgen-macro-support 0.2.130, wasm-bindgen-shared 0.2.130, web-sys 0.3.107, web-time 1.1.0, weezl 0.1.12, wgpu 30.0.2, wgpu-core 30.0.2, wgpu-core-deps-apple 30.0.2, wgpu-core-deps-emscripten 30.0.2, wgpu-core-deps-windows-linux-android 30.0.2, wgpu-hal 30.0.2, wgpu-naga-bridge 30.0.2, wgpu-types 30.0.2, windows 0.62.2, windows-collections 0.3.2, windows-core 0.62.2, windows-future 0.3.2, windows-implement 0.60.2, windows-interface 0.59.3, windows-link 0.2.1, windows-numerics 0.3.1, windows-result 0.4.1, windows-strings 0.5.1, windows-sys 0.52.0, windows-sys 0.59.0, windows-sys 0.61.2, windows-targets 0.52.6, windows-threading 0.2.1, windows_aarch64_gnullvm 0.52.6, windows_aarch64_msvc 0.52.6, windows_i686_gnu 0.52.6, windows_i686_gnullvm 0.52.6, windows_i686_msvc 0.52.6, windows_x86_64_gnu 0.52.6, windows_x86_64_gnullvm 0.52.6, windows_x86_64_msvc 0.52.6, x11rb 0.13.2, x11rb-protocol 0.13.2 |
| `MIT` | 68 | alsa-sys 0.4.0, android-properties 0.2.2, block2 0.5.1, block2 0.6.2, bytes 1.12.1, calloop 0.13.0, calloop-wayland-source 0.3.0, cfg_aliases 0.2.2, combine 4.6.9, crunchy 0.2.4, dispatch 0.2.0, dlib 0.5.3, ebur128 0.1.11, float-cmp 0.10.0, inflections 1.1.1, ispc_rt 2.0.4, libm 0.2.16, libredox 0.1.25, objc-sys 0.3.5, objc2 0.5.3, objc2 0.6.5, objc2-app-kit 0.2.2, objc2-cloud-kit 0.2.2, objc2-contacts 0.2.2, objc2-core-data 0.2.2, objc2-core-image 0.2.2, objc2-core-location 0.2.2, objc2-encode 4.1.0, objc2-foundation 0.2.2, objc2-foundation 0.3.2, objc2-link-presentation 0.2.2, objc2-metal 0.2.2, objc2-quartz-core 0.2.2, objc2-symbols 0.2.2, objc2-ui-kit 0.2.2, objc2-uniform-type-identifiers 0.2.2, objc2-user-notifications 0.2.2, orbclient 0.3.55, ordered-float 5.5.1, quick-xml 0.41.0, redox_syscall 0.4.1, redox_syscall 0.5.18, redox_syscall 0.9.5, sctk-adwaita 0.10.1, simd-adler32 0.3.10, slab 0.4.12, smithay-client-toolkit 0.19.2, strict-num 0.1.1, texpresso 2.0.2, tiff 0.10.3, tokio 1.54.1, tracing 0.1.44, tracing-core 0.1.36, wayland-backend 0.3.17, wayland-client 0.31.15, wayland-csd-frame 0.3.0, wayland-cursor 0.31.14, wayland-protocols 0.32.13, wayland-protocols-plasma 0.3.12, wayland-protocols-wlr 0.3.12, wayland-scanner 0.31.11, wayland-sys 0.31.11, winnow 1.0.5, x11-dl 2.21.0, xcursor 0.3.11, xkbcommon-dl 0.4.2, xml-rs 0.8.29, zmij 1.0.23 |
| `Apache-2.0` | 18 | ab_glyph 0.2.32, ab_glyph_rasterizer 0.1.10, approx 0.5.1, codespan-reporting 0.13.1, cpal 0.18.2, gethostname 1.1.0, gl_generator 0.14.0, glutin_wgl_sys 0.6.1, hound 3.5.1, khronos_api 3.1.0, nalgebra 0.35.0, nalgebra-macros 0.3.0, owned_ttf_parser 0.25.1, parry3d 0.31.1, rapier3d 0.36.1, simba 0.10.2, spirv 0.4.0+sdk-1.4.341.0, winit 0.30.13 |
| `Apache-2.0 OR MIT` | 15 | atomic-waker 1.1.2, autocfg 1.5.1, bit-set 0.10.0, bit-vec 0.9.1, concurrent-queue 2.5.0, const-oid 0.10.3, equivalent 1.0.3, indexmap 2.14.2, pin-project 1.1.13, pin-project-internal 1.1.13, pin-project-lite 0.2.17, polling 3.11.0, portable-atomic 1.15.0, portable-atomic-util 0.2.8, simd_cesu8 1.2.0 |
| `MIT/Apache-2.0` | 14 | bitflags 1.3.2, coreaudio-rs 0.14.2, downcast-rs 1.2.1, foreign-types 0.5.0, foreign-types-macros 0.2.4, foreign-types-shared 0.3.1, intel_tex_2 0.5.0, khronos-egl 6.0.0, matrixmultiply 0.3.11, plain 0.2.3, quick-error 2.0.1, rawpointer 0.2.1, scoped-tls 1.0.1, version_check 0.9.5 |
| `Zlib OR Apache-2.0 OR MIT` | 14 | bytemuck 1.25.2, bytemuck_derive 1.12.1, dispatch2 0.3.1, objc2-audio-toolbox 0.3.2, objc2-avf-audio 0.3.2, objc2-core-audio 0.3.2, objc2-core-audio-types 0.3.2, objc2-core-foundation 0.3.2, objc2-core-graphics 0.3.2, objc2-io-surface 0.3.2, objc2-metal 0.3.2, objc2-quartz-core 0.3.2, safe_arch 1.2.0, wide 1.7.1 |
| `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | 6 | linux-raw-sys 0.12.1, linux-raw-sys 0.4.15, rustix 0.38.44, rustix 1.1.6, wasip2 1.0.4+wasi-0.2.12, wit-bindgen 0.57.1 |
| `Unlicense OR MIT` | 5 | byteorder 1.5.0, byteorder-lite 0.1.0, memchr 2.8.3, termcolor 1.4.1, winapi-util 0.1.11 |
| `MIT OR Apache-2.0 OR Zlib` | 4 | cursor-icon 1.2.0, glow 0.17.0, raw-window-handle 0.6.2, xkeysym 0.2.1 |
| `Apache-2.0/MIT` | 3 | alsa 0.11.0, pollster 1.0.1, rustc-hash 1.1.0 |
| `Zlib` | 3 | foldhash 0.2.0, slotmap 1.1.1, zlib-rs 0.6.8 |
| `BSD-2-Clause OR Apache-2.0 OR MIT` | 2 | zerocopy 0.8.63, zerocopy-derive 0.8.63 |
| `BSD-3-Clause` | 2 | tiny-skia 0.11.4, tiny-skia-path 0.11.4 |
| `BSD-3-Clause OR MIT OR Apache-2.0` | 2 | num_enum 0.7.6, num_enum_derive 0.7.6 |
| `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | 2 | r-efi 5.3.0, r-efi 6.0.0 |
| `MIT OR Zlib OR Apache-2.0` | 2 | miniz_oxide 0.8.9, miniz_oxide 0.9.1 |
| `Unlicense/MIT` | 2 | same-file 1.0.6, walkdir 2.5.0 |
| `(MIT OR Apache-2.0) AND Unicode-3.0` | 1 | unicode-ident 1.0.27 |
| `0BSD OR MIT OR Apache-2.0` | 1 | adler2 2.0.1 |
| `Apache-2.0 AND MIT` | 1 | dpi 0.1.2 |
| `BSD-2-Clause` | 1 | arrayref 0.3.9 |
| `BSD-2-Clause OR MIT OR Apache-2.0` | 1 | mach2 0.6.0 |
| `ISC` | 1 | libloading 0.8.9 |
<!-- END GENERATED: cargo-licences -->

The submerged reef uses reduced colour, normal and roughness maps from *Coast Sand 04* by Rob Tuytel, Dario Barresi ([source](https://polyhaven.com/a/coast_sand_04), [provenance](public/assets/shore/coast-sand-04.provenance.json)) and *Damp Beach Sand* by Dimitrios Savva ([source](https://polyhaven.com/a/damp_beach_sand), [provenance](public/assets/shore/damp-beach-sand.provenance.json)). Both scans are from Poly Haven under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The reef rocks also use the credited *Seaside Rock* scan.

The Black Point shoreline uses *Seaside Rock* by Dimitrios Savva for Poly Haven under CC0 1.0. The game ships reduced colour, normal and roughness maps from this scan. [Source](https://polyhaven.com/a/seaside_rock) · [Licence](https://polyhaven.com/license) · [Provenance](public/assets/shore/seaside-rock.provenance.json)

The optional 21 Beaver sitting-room carpet uses the public-domain recto photograph of *Carpet*, attributed to Turkey, first half of the nineteenth century, Bequest of Joseph V. McMullan, 1973, accession 1974.149.36. The material builder rectifies and resamples the photograph. [The Metropolitan Museum of Art object record](https://www.metmuseum.org/art/collection/search/452588) · [The Met Open Access policy](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access).

- The private frontage tree uses the City and County of San Francisco street-tree inventory (DataSF dataset `tkzw-k3nq`, PDDL 1.0). The original mesh follows the position, height and crown recorded in the existing city data. [Street Tree List](https://data.sfgov.org/d/tkzw-k3nq).

The optional private courtyard and paved apron at 21 Beaver use the CC0 scans [Park Dirt](https://polyhaven.com/a/park_dirt) by Christopher Melani, [Leafy Grass](https://polyhaven.com/a/leafy_grass) by Charlotte Baglioni and [Concrete Floor Worn 001](https://polyhaven.com/a/concrete_floor_worn_001) by Dimitrios Savva, Rico Cilliers. [Poly Haven licence](https://polyhaven.com/license).

Rob Tuytel photographed the frontage tree’s bark. Dimitrios Savva photographed the terracotta used on the porch and steps. The optional house uses these CC0 colour, normal and roughness maps. [Bark Brown 02](https://polyhaven.com/a/bark_brown_02) · [Terracotta Floor Tiles](https://polyhaven.com/a/terracotta_floor_tiles) · [Poly Haven licence](https://polyhaven.com/license).

The optional house courtyard follows parcel 3561049 from the City and County of San Francisco parcel survey, released under PDDL 1.0. [Parcels – Active and Retired](https://data.sf.gov/d/acdm-wktn) · [Source and licence](scripts/blender-buildings/sources/beaver-parcel.NOTICE.txt).

The Black Point shoreline uses *Seaside Rock* by Dimitrios Savva for Poly Haven under CC0 1.0. The game ships reduced colour, normal and roughness maps from this scan. [Source](https://polyhaven.com/a/seaside_rock) · [Licence](https://polyhaven.com/license) · [Provenance](public/assets/shore/seaside-rock.provenance.json)

### San Francisco Bay underwater daylight

The cove daylight preview uses a regional median from USGS station 20 (37.82° N, 122.393333° W). The 2016–2021 release includes 102 nonempty positive values of `Extinction_Coefficient` at that station, one per sampling date. Their median is 0.80 m⁻¹ and the middle half range from 0.60 to 0.90 m⁻¹. The measurements describe vertical attenuation of photosynthetically active radiation in the water column. They do not measure viewing distance or establish the conditions on a particular day at Aquatic Park.

Tara Schraga, Erica S. Nejad, Charles A. Martin and James E. Cloern, *USGS Measurements of Water Quality in San Francisco Bay (CA), 2016–2021*, version 4.0, March 2023. [USGS data release](https://doi.org/10.5066/F7D21WGF), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Source SHA-256 values:

- `2016_2021SanFranciscoBayWaterQualityData.csv` — `726906506c62e64b5a3e78a8c4e41100cf4e1f6f82c54a13e5adcf892639ddcf`
- `SFBay_TableofStationLocations_v4.csv` — `55f28f5b4f706ec0b0d78feafc56be1779e665fc7e9ebd5dfc0041c8edec7726`

## Procedural marine forms

The two rock outcrops, sponges, branching colony, kelp-column arrangement and
baitfish use mesh generators by Maksymilian Dendura, copyright 2026, licensed
under MIT. The source leaf shader supplies the kelp's taper, curl, width, twist,
edge ruffling and pigment. Earth Online bakes the geometry, adds a midrib and
adapts the animation and placement to the coastal habitat. Earth Online contributors
modeled the bull-kelp forms, eelgrass shoots, bedrock ledges and fractured boulders. Their biological
references are listed in the provenance record. The shipped model includes
[the original license](public/assets/ocean/reef-forms.LICENSE.txt) and a
[provenance record](public/assets/ocean/reef-forms.provenance.json).
[Upstream source at the pinned revision](https://github.com/Noniv/abyssal-garden/tree/a596354eff400d458bc2aeb9bdf5e0a9734b2bcf).

The Bay Bridge Skyway light-standard measurements come from the USGS 3D Elevation Program, CA_SanFrancisco_1_B23, a United States Government work in the public domain. The register and generating inputs are identified in [the measurement notice](native/eo-data/data/skyway-lamps.NOTICE.txt).

## Coastal liquid phase memory and shallow-water optics concepts

The 4-channel coastal liquid phase memory architecture (`wet`, `film`, `foam`, `strand`),
sand-ripple trough pooling (`troughBias`), short-crested crossing oblique wave-packet forcing,
shallow-water normal calm damping, and 1-tap directional foam pillow self-shadowing in
`native/eo-render/src/liquid_sim.wgsl`, `native/eo-render/src/shore_surface.wgsl`, and
`native/eo-render/src/water.wgsl` adapt concepts from NeuralSpecOcean, licensed under MIT
([upstream repository](https://github.com/bgbg108555/NeuralSpecOcean)). The 2D finite-volume
hydrostatic shallow-water solver follows Audusse et al. (2004), *A Fast and Stable Well-Balanced
Scheme with Hydrostatic Reconstruction for Shallow Water Flows*, SIAM J. Sci. Comput. 25(6),
2050–2065.
