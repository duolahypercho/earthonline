# Car materials: paint, glass, lamps, wheels and cabins

Status: plan only, written 2026-12-16 at the owner's request. Nothing here
is built. The code was read on `main` at `50bdb2622`. This is the detailed
plan for the material half of two items in
[EARTH-ENGINE-PLAN.md](EARTH-ENGINE-PLAN.md) section 5.14: **VH2** (cars
to the bar) and **VH13** (cars at night and in rain). It builds on
**SU1** (one surface model) and the material library (part 4, row 6). Where
this plan and those items disagree, the engine plan wins until the owner
says otherwise. The visual gate's recorded verdict is **REJECT**, and
nothing in this plan changes it.

How to read the numbers:

- **Measured** means read in the code or data at that commit.
- **Sourced** means taken from a standard, a paper or a publisher's own
  page, cited in [References](#references).
- **Estimate** or **proposal** means a design figure of this plan. Each one
  names the step that measures it. None becomes a default before it is
  measured (engine plan, law 2).

## Contents

1. [Goal](#1-goal)
2. [The reference library](#2-the-reference-library)
3. [Where we start](#3-where-we-start)
4. [What we are missing](#4-what-we-are-missing)
5. [What a real car looks like](#5-what-a-real-car-looks-like)
6. [The design](#6-the-design)
7. [The steps](#7-the-steps)
8. [Proof and the gate](#8-proof-and-the-gate)
9. [Decisions for the owner](#9-decisions-for-the-owner)
10. [Risks](#10-risks)
11. [Crashes](#11-crashes)
12. [Status and handoff](#12-status-and-handoff)
13. [References](#references)

## 1. Goal

1. **A car in the game holds up beside a photograph of a car on a San
   Francisco street** at arm's length, across the street and down the
   block, in sun, shade, night and rain. The judge is the visual gate.
2. **Every number that sets a car's look lives in a record with its
   source**, is shared by Blender and the game, and can be tuned while the
   game runs.
3. **Cars look their age.** Most cars on the street are years old, dusty
   and unwashed. Clean showroom paint on every car is a tell.
4. **The frame stays inside the 10 ms budget**, with car shading on a line
   of its own inside part 7's "Cars and props" line.

## 2. The reference library

The owner pointed at a commercial engine's automotive material library
(documentation read 2026-12-16; the link stays out of the repository under
AGENTS.md "Quality claims"). It is built for showroom renders: one car under
studio light. It has **10 master materials and 164 instances** made from
them, 4K scanned textures on every material, and either the model's own UVs
or a projection from three sides in the object's local space.

Its files ship under a marketplace licence we have not cleared for this
engine. **This plan uses none of its files, textures or graphs**, only the
published description of what each master does.

### 2.1 Its masters, beside ours

Our registry already copies its structure: the same ten masters
(`eo-agents/src/automotive.rs:12-23`) and 164 instances
(`automotive.rs:55`). The gap is in what each master does and where its
numbers come from.

| Master | What the reference does | What ours does today |
| --- | --- | --- |
| Car paint | Clear coat; metal flakes; orange peel as a surface ripple; a second colour at grazing angles; fingerprints and dust | Clear coat at 4 % face-on, roughness 0.04 new to 0.12 old (`agents_draw.wgsl:1811-1816`); flakes as extra metalness plus sun-only glints (`:2825-2830`, `:3868-3890`); orange peel as a roughness widening on traffic (`:3623-3624`), a normal ripple on the player's car only (`:2427-2429`); pearl as a hue shift (`:2799-2800`); chalk and failed lacquer (`:2840`, `:3769-3779`) |
| Opaque | Metal, carbon fibre, leather, plastic, wood, rubber, reflectors; optional clear coat | Brushed metal with an anisotropic lobe (`brushed.wgsl`); leather, perforation, suede and carbon twill as procedural detail on bound slots only (`agents_draw.wgsl:2361-2412`) |
| Glass | Inner and outer windscreen shells; edge darkening; a dark band at the edge; dust, fingerprints, stains | One blended list for glass and lenses (`vehicles.rs:7`); thin glass, no refraction; a two-interface windscreen with an edge band and top shade band (`agents_draw.wgsl:1601-1615`); the cabin seen through it, dimmed green-grey as float glass is (`:3563-3564`); dust haze (`:3796-3816`) |
| Tint | Lamp colour layer, shifting at grazing angles | Tinted lens covers with pillow optics (`:2010-2050`, `:3008-3045`) |
| Emissive | Brighter face-on | Lamp channels set by material name (`vehicles.rs:202-209`); strength is a multiplier, no photometry; LED dots (`agents_draw.wgsl:2122-2128`) |
| Additive | Screens brighter face-on | Cabin screens dark when parked (`:3158-3174`) |
| Textile | Softness, wear, perforation | A grazing brightening plus a CC0 fabric scan on bound slots (`:2366-2374`) |
| Masked | Cut-out grilles | An open-area percentage in the instance (`automotive.rs:32-34`) |
| Brake rotor | Radial rings, cracks, rust, stains | Machined rings and rust (`:2970-2984`); `--rotor-pbr` swept band and drilled holes (`:2477-2553`) |
| Decal | Projected images that follow the panel | A procedural plate with characters, frame, bolts and the year sticker (`:2303`); incident soot and scrape marks under `--car-signals` (`:218`, `:341`) |

### 2.2 Its rules, and whether we keep them

| Its rule | Keep? | Why |
| --- | --- | --- |
| Every material is fully metal or fully non-metal | Keep | AGENTS.md's metallic rules; SU1's validator. Our paint mixes metalness 0.55 to stand in for flakes (`agents_draw.wgsl:1821`); CM4 replaces that with a flake layer |
| The non-metal reflectance is never tuned | Keep | A clear coat's refractive index of about 1.5 gives 4 % face-on. The Blender builder sets glass `specular=0.85` (`scripts/assets/enhance-vehicles/common_parts.py:131-148`); CM2 removes that |
| Roughness carries the finish and the wear | Keep | Our roughness ranges (ASSET-PBR-UV-SHADERS.md section 4) |
| One imperfections layer on every master | Keep, extend | Ours has three grime paths (`ag_weather`, `ag_car_grime`, `ag_cf_grime`); fingerprints and wash marks only on the player's car (`:2435-2447`). CM3 makes one layer for every car |
| Object-space projection from three sides | For the imperfections layer | Dust stays on the panel as the car moves and keeps one size on every body |
| A cheap second ray bounce | Not needed | Our traced hit already uses the scene's cheap hit light, the sun with a shadow ray and a sky share (`agents_rt.wgsl:9-31`) |
| 4K scanned maps on every material | Keep | AGENTS.md requires 4K vehicle maps; the fleet bodies carry none (`vehicles.rs:12`). CM8 bakes them |
| Face-on brightening for lamps and screens | Replace | The lamp's measured light distribution (FMVSS 108) instead (CM6) |
| A second colour at grazing angles | A control, off by default | Colour-shifting paint is rare on San Francisco streets |

## 3. Where we start

Measured on `main` at `50bdb2622`; paths under `native/`.

| Area | Today | Where |
| --- | --- | --- |
| Bodies | fleet-v4 (10 bodies, 3 levels of detail each), fleet-v3, 5 studio cars; glTF factors only, no images. A private workshop car must carry 4K maps | `public/assets/vehicles/`; `eo-agents/src/vehicles.rs:12`; `library/local_coupe/workshop.rs:7-30` |
| Roles | Material names map to roles and Blender slot names, with `@preset` overrides; 63 named slots | `vehicles.rs:187-219`, `:281-313`; `automotive/surface.rs:20-66`; `automotive.rs:276-340` |
| Instances | 164 static instances (colour, roughness, metalness, one detail byte); 48 paints; four paint finishes | `automotive.rs:53-229` |
| Shader | One car shader of 4,788 lines with 154 module-level constants, 112 of them float or vector look values (CM0 recount; the first draft said 129). A few name a source (skin scattering from Jensen et al. 2001, the bus livery from a photograph); none is marked as an estimate (the one "estimate" in the file is a comment on diffuse irradiance, `:1249`). It sits near Metal's compiler limit: features are stripped to fit, and `--car-lamps` and `--car-wet` crash the compiler in the play set | `eo-render/src/agents_draw.wgsl` (`rg '^const '`); `agents.rs:954-958`, `:1064-1066`, `:2509-2511`; `eo-app/src/play.rs:2023` |
| Lighting | The shared GGX with a multi-scatter term and a clear coat layer | `look_light.wgsl:964-982`, `:4437-4538` |
| Reflections | Probes and screen-space reflections; the 32 brightest street lamps mirrored (`--car-reflections`); traced reflections (`--car-rt`) and per-car traced maps (`--car-rt-maps`). **Both traced switches are on in the play look** since PR #138 (`4e6fa01c1`, 2026-12-14; asserted by a test), so play draws the maps: the nearest 48 cars within 60 m each get a 64 x 64 octahedral map traced in a compute pass, full within 40 m, none past 60 m, and paint, glass and bare metal read it with no ray per pixel. `--no-car-rt-maps` gives the per-pixel mode: one ray a pixel, full within 30 m, none past 46 m (the first draft's "within 46 m" is this mode only). The traced scene is there because `--glass-rt` is on in play too. **But in the play look the traced pipelines draw only the cars' glass and lenses:** with `--physical-materials` and a traced reflection on (`--rt-reflect` or `--glass-rt`, both on in play) the renderer draws every car's opaque surfaces (paint, bare metal, trim) with the untraced receiver and gives them the shared traced reflection pass, so `draw_rest` skips the cars and only `draw_glass_rt` uses the car-rt pipelines. CM0's card agrees: with `--no-car-rt` the subject car's pixels change no more than between two runs of the same build, except a small change at 5 m in midday sun (mean 0.29 of 255 against 0.09; section 12). So a step that changes the paint's reflection works in the receiver and the shared pass, not in `agents_rt*.wgsl`. Five comments said "off" in the play look (the first draft counted two): CM0 fixed the four in eo-app (`main.rs`, `play.rs`); the fifth, `eo-render/src/agents.rs:317-320`, which also says glass and bare metal still trace a ray per pixel with the maps (`agents_rt_maps.wgsl:1-4`, `:121` say no fragment ray), is left to CM1, which owns that file | `play.rs:2034-2036`, `:2210`, test `:8067-8094`; `agents_car_rt.rs:23-27`; `agents_rt_maps.wgsl:44-45`; `agents_rt.wgsl:26-27`; `main.rs:1533-1540`; `eo-render/src/lib.rs:2618`, `:4867-4875`, `:4954-4968`; `agents.rs:3648-3665`, `:3800-3830`; `rt_composite.rs:244-247` |
| Cost | `--car-rt` with its maps, as play runs it: CM0's re-bench (2026-12-16; play look, 1920 x 1080, two runs a side, a busy machine) finds no GPU cost above noise on the five standard paths and `drive`. With it on, the GPU serial sums run from 19.2 ms (`elevated_sweep`) to 28.2 ms (`kit_street`); `sidewalk_walk` and `drive` read 1.13 and 0.54 ms lower than with `--no-car-rt`. The first draft's "4.33 ms off, 7.51 on" was PR #83's medium-quality bench of `--glass-rt --car-finish --car-rt` against the defaults, which is not this comparison. No other car switch has a bench | Engine plan 5.14 "Traced paint"; section 12 |
| Blender | The fleet builders set their own numbers: paint coat roughness 0.025 (the game's new coat 0.04), glass `specular` 0.85-0.90 | `scripts/assets/enhance-vehicles/common_parts.py:23-152` |
| Tests | Roles, plates, rigs, normals, compatible presets, switch parsing. **No test reads a shaded pixel or a reflectance value** | `eo-agents/tests/car_materials.rs`, `studio_cars.rs`; `automotive.rs:517-653`; `eo-render/tests/car_rt.rs` |
| Paint colours | 19 colours with no source (white 16 %, silver 10, black 9, mid-grey 9 ...) | `eo-agents/data/agents-js.json` `paint_sets` |
| Free textures | `Fabric030`, `Plastic006`, `Plastic018B`, `Rubber004`; no leather, carbon fibre, smudge or fingerprint set | `assets/cc0-manifest.json` |

## 4. What we are missing

Ranked by how much it blocks the rest, then by what a player sees.

1. **The shader is at the compiler's ceiling.** Every new car feature
   competes for room, and lamps and wet roads cannot be turned on in play.
   The reference library splits by master; we draw every master through
   one pipeline.
2. **The numbers are not records.** 164 instances are compiled in, 112 look
   constants (154 constants in all) are written in the shader, Blender
   uses different values, and almost none name a source. Law 2 needs each
   to be measured or cited, and the owner's live-editing goal needs them
   tunable while playing.
3. **The fleet bodies have no maps.** No ambient occlusion, cavity, wear
   mask or tread. Everything is procedural from position hashes, so dirt
   does not follow the shape of the panel.
4. **Age is half there.** Chalk, failed lacquer, faded trim, brake dust and
   disc rust exist. Missing: yellowed headlamp covers, swirl scratches
   around the sun's reflection, chips, scratches and door dings, water
   spots after rain, tyre browning, and fingerprints on traffic. The three
   grime paths are separate and seeded by hashes, not by a car's age.
5. **Paint is close but not complete.** Flakes sparkle only in the sun, so
   paint at night under street lamps is flat. Orange peel on traffic is a
   blur, so the reflection of a straight facade edge in a near car's door
   is too straight. The pearl is a hue shift, not an interference layer.
6. **Lamps have no photometry** and are off in play (VH13).
7. **Glass is one darkness everywhere.** The law sets at least 70 % light
   through the windscreen and front side windows; rear windows on SUVs and
   vans are often dark privacy glass. We use about 75 % on every window.
8. **Tyres have no tread.**
9. **No pixel tests.** A change can break paint energy or lamp colour and
   every test still passes.
10. **Paint colour shares have no source.**

## 5. What a real car looks like

Every row is a fact to confirm against approved photographs or a cited
source before it sets a number. Photographs follow the engine plan's rules:
openly licensed, approved per file by the owner, kept outside the
repository with URL, author, licence and capture time; never map-service
imagery, never generated images.

### 5.1 Paint

| Fact | Value | Status |
| --- | --- | --- |
| Layer stack of factory paint | Clear coat about 45 µm, base colour 10-20 µm, primer about 25 µm, electrocoat about 20 µm, phosphate about 5 µm | Sourced (NIST presentation); one patent's preferred clear coat is 1.8-2.3 mil, 46-58 µm (US 4,971,841) |
| Clear coat reflectance face-on | About 4 % (refractive index about 1.5) | Physics |
| Metal flakes | Aluminium, 0.1-2 µm thick, 0.5-200 µm across; leafing flake, the kind that patent uses, sits near the top of the base coat. The shader assumes about 30 µm flakes covering a third of the area (`agents_draw.wgsl:3615-3622`) | Sourced range (patent); size per finish to measure |
| Orange peel | Surface ripple from 0.1 to 30 mm. One published split: short wave 0.3-1.2 mm, long wave 1.2-12 mm. The paper gives no viewing distance for either band. The shader assumes about 4 mm | Wavebands sourced; viewing distances unsourced; strength per car to fit to photographs |
| Colour shares, North America | White about 31 % (2025); about 2022: black 19, grey 20, silver 9 | Sourced (paint maker's yearly report); replaces `paint_sets` under VH1 |
| Measured paint reflectance | Open datasets of real car paints (a university set from a car maker's samples, a lab's material database, a 100-material set, a national lab's grey metallic) | Licences to read first (decision 3) |

### 5.2 Glass and lamps

| Fact | Value | Status |
| --- | --- | --- |
| Windscreen and front side windows | At least 70 % of light through at normal incidence | Sourced (FMVSS 205 and the glazing standard it adopts) |
| Rear and rear side windows on SUVs and vans | Not regulated for light through; factory privacy glass is common | Sourced (NHTSA); share and darkness to count in photographs |
| California film rules | Limits on film over the windscreen and front sides; a strip allowed at the top | Sourced in part (CVC 26708); read the official text |
| Lamp colours | Red and amber limits as colour coordinates | SAE J578; read from the standard |
| Lamp strength | A one-compartment stop lamp gives at least 80 cd at its test point; the rest from FMVSS 108's tables | Sourced in part (engine plan source 11) |

### 5.3 Age and dirt

CM3 sourced how fast each tell grows (2026-12-16). The numbers are records
in `native/eo-agents/data/car-age.json` (set `car-age`, CM2's record shape),
each with its source, or labelled "estimate, measured in CM3". In short:

| Tell | How it grows | Sourced from |
| --- | --- | --- |
| Car age | Model year drawn from San Francisco's light-duty fleet: 410,813 vehicles in ZIP codes 941xx on 1/1/2026; model years 2012-2026 counted, the older bucket split as a geometric tail fitted to the 2019 snapshot's 2012-to-2011 step. Mean age 11.2 years; 42.6 % older than 10, 23.2 % than 15, 13.5 % than 20 (the tail is derived) | California DMV, Vehicle Fuel Type Count by Zip Code (data.ca.gov) |
| Washing | Interval drawn from the US answers: weekly 6 %, a few times a month 21 %, monthly 26 %, every couple of months 32 %, twice a year 12 %, yearly 4 %, plus 4 % not in a year; 30 % wash at home (tap-water spots) | International Carwash Association, 2018 consumer study (US, N = 1281) |
| Rain | Wet days a month (at least 0.01 in) and cleaning rains (at least 0.10 in), by month; a rain of 2.5 mm cleans, 0.3 mm does not; a cleaning rain leaves a fifth of the dust | NOAA 1991-2020 normals, San Francisco Downtown; Mejia and Kleissl 2013; Micheli and Muller 2017; Cuddihy and Willis 1984 |
| Dust | Tops gain 0.006 of cover a day between cleaning rains, sides 1/30 of that; colour from sieved street dust | Mejia and Kleissl 2013 with Smestad et al. 2020 (San Jose); Garg; USGS street-dust reflectance |
| Road film | Full below 0.4 m, none above 0.95 m (estimate), behind the wheels; a rain-resistant film forms in 30-60 days | Karbasi 2018 (stone-chip zones); Cuddihy and Willis 1984; USGS unsieved dust colour |
| Water spots | Rain drops of 1-2 mm dry to spots of 1.4-2.7 mm; tap water leaves 27 times the solids of rain | Cann and White 2021; clear-coat contact angle (US 6,562,903); SFPUC 2025 |
| Swirls | A laboratory wash of 10 cycles keeps 68 % of the gloss; 44 % of the loss reflows; so about 2 % of the gloss per wash | Covestro 2021; ISO 20566 |
| Chips | Grow with miles driven (miles by age 1-20), in the front 0.15 m and the low 0.4 m; 0.25-3 mm across | NHTSA DOT HS 809 952; Karbasi 2018; SAE J400 |
| Dings and scuffs | In the bumper band 16-20 in and the door band; about 60 % of owners report parking damage (a floor) | 49 CFR 581; ValuePenguin 2022 |
| Clear coat | A Weibull onset: about 5 % of 1989-2004 model years fail by 10 years, 1-2 % of others; dark paint 1.5-2 times sooner | Schoff 2004; Bauer 2002 |
| Sun fade | Black trim greys, lenses yellow, tyres bloom brown; San Francisco takes about 318 MJ/m2 of UV a year | NREL (Habte; 1994 data manual); SPE (black SMC in Florida) |

Approved photographs of older cars in San Francisco (CC0 and CC BY, outside
the repository with their sources) show what the levels must look like:
`~/Code/earth/car-materials-evidence/downloads/cm3-photos/` and CM0's set.

## 6. The design

- **Keep the ten masters and the roles.** They are the artists'
  vocabulary and already match the reference.
- **Split the car shader by master family**: paint; opaque (trim, metal,
  rubber, rotor); glass and tint; emissive and additive; textile. Each
  becomes its own pipeline built from shared pieces, so each stays well
  under the compiler's limit. Pixel-equal to today before anything else
  changes.
- **Finishes become records** in the material library (engine plan part 4,
  row 6): master, parameters, measured bounds, how it wets, how it ages,
  and each number's source and status. The 164 instances and the shader's
  look constants move into them. `automotive.rs` maps roles to records;
  `eo-render` uploads them as a material table; the `play/live` editor
  reloads them while the game runs; a Blender script applies the same
  records to the Principled BSDF in place of `common_parts.py`'s own
  numbers.
- **One surface model.** Every master's lobes come from SU1's shared
  library (GGX with multi-scatter, clear coat, sheen, anisotropy). If SU1
  has not landed, the car work lands its lobes there, not in the car
  shader.
- **One imperfections layer** for every master and every car: object-space
  masks from three sides, plus each body's baked wear mask (CM8), weighted
  by the car's state (section 6.2).
- **Each car carries a small state**: model year, days since a wash,
  wetness and a seed, all derived from its id so clients and the server
  agree (`eo-agents/src/automotive/wear.rs`, section 6.2).
- **Distance.** Today's level-of-detail tiers stay (22, 60, 160, 400 m by
  default, `agents.rs:1122-1133`). Fine detail keeps fading by pixel
  footprint, as glints and procedural detail already do. A new feature
  states which tier drops it.

### 6.1 CM1: how the car shader is built and drawn (measured)

- **Source.** `agents.rs` `AgentsGpu::new` builds one WGSL string per
  module: `agents_city_source_for` (the city's `look_light.wgsl` and its
  helpers with the interior, station and people features stripped), the
  generated constants (`car_wgsl`), `agents_types.wgsl`,
  `agents_common.wgsl`, `agents_draw.wgsl` through `look::sf_select`
  (`// sf:` blocks; `const SF_*` from `ShaderFeatures`), and
  `sky_velocity.wgsl`. `AG_PIPE` picks the agents a module serves: 0 all
  (the mixed module, also the velocity, contact and bore pipelines), 1 the
  cars, 2 the people. The cars' module exists only when `--car-finish`,
  `--car-signals`, a traced receiver or the workshop's `--car-rt` asks for
  it (`split_pipes`) and the library's vehicle meshes all come before the
  people's (`person_mesh_split`) or it has no people; without it every
  agent draws with the mixed module. **Measured in CM1: the play look's
  city library has no such split**, so the play look draws its cars with
  the mixed module: its Metal log (`EO_PERF_LOG`, tag `shader`) builds one
  `agent-opaque` and one `agent-glass` and no `agent-opaque-people`,
  `agent-car-receiver` or `agent-*-car-rt` pipeline. `--car-rt` is on in
  the play look but builds nothing there; the traced car pipelines only
  build in the workshop and in libraries without people (tests).
- **Car pipelines from the cars' module.** `agent-opaque` and `agent-glass`
  (`build`), `agent-car-receiver` (the traced composite's G-buffer, which
  draws the opaque cars in the play look), and `agent-opaque-car-rt` /
  `agent-glass-car-rt` (`enable_car_rt`: the module with `car_rt_source`
  or `car_rt_maps_source` spliced in at `CAR_RT_*_AT`; the glass one draws
  the cars' glass in the play look).
- **Families in the shader.** Material is per vertex (`AgentVertex::tag &
  0xffff`), so one draw shades every family of a body. `ag_surface` loads
  the material and its per-car overrides (`ag_vehicle_instance`: base,
  `params`, emissive, `rough_flatten`, `thin_absorption`; never `flags` or
  `layer`), lamps' emission; `ag_car_prepare` then branches by flags and
  role: lamps (early return), the bus sign, paint (`AG_M_PAINT` or the
  livery role: muni livery, custom paint, chalking, `ag_cf_paint`), the
  wheel finish (wheel and brake roles), the master-family detail
  (`params.w` 4/5/6/9) and `switch role` (glass/tint/lens, tyre, plate,
  chrome/reflector, cabin, wheel, trim, emergency, badge, brake). One
  `look_light` call lights every family; `ag_car_finish` adds the
  finish's light and the far lamps' reflections; the AAA window and lamp
  branches follow.
- **Draws.** GPU-driven: `agents_cull.wgsl` `offsets` writes one
  `DrawIndexedIndirect` per mesh and list (camera opaque, camera glass,
  three cascades); each colour pipeline draws its mesh range with one
  `multi_draw_indexed_indirect`. A mesh is one LOD of a body with an opaque
  and a blended index range (vehicles.rs: glTF `BLEND` materials go to the
  glass range).
- **The cut taken (and why not the family pipelines of the list above).**
  Splitting a body's opaque range into family draws changes the order its
  triangles are drawn in (exact depth ties then resolve differently) and
  the glass list cannot be reordered at all (blending), so neither is
  pixel-equal by construction. The cut that is: each list keeps its own
  draws and order, and its pipelines compile only the families its draws
  hold. `--car-split` scans the vehicle meshes' two index ranges at attach
  (every index, the material its vertex names) and sets the module's
  `AG_FAM_*` constants (`agents_car_split.rs` `Kinds`: paint, lamp, glass,
  thin glass, blended, opaque, the 16 roles; a flag the shader itself adds,
  roles 1/2/6 and the coupe cover's layer -5, counts as held). Guards are
  `AG_FAM_X && <the test that was there>`, so a guard is false only where
  its test was false for every pixel. In the cars' library (`--car-materials`
  cook) the opaque list holds paint, lamps and roles 0, 3-5, 7-13 and no
  glass or blend; the glass list holds glass, thin glass, blend and roles
  0, 1, 2, 6, no paint, lamps or opaque. Without a car-only module (the
  play look) the mixed module's two colour pipelines are specialised the
  same way over every agent mesh; velocity, contact and bore keep the one
  module. Per-family pipelines inside the opaque list (the list above)
  stay possible later on the same constants, with a reordered copy of the
  vehicle indices and family commands from `offsets`; they need their own
  pixel proof (depth ties).
- **Measured limits of the proof** (eo-render test `car_split`, six bodies
  by day and night, HDR target bytes). The cars' own module, split: byte-
  equal. The mixed module, split: the glass list alone is byte-equal; with
  the opaque list split, 2 of 57,600 pixels move by one f16 step by day and
  1 by night, while two unsplit frames agree exactly. The moved pixels sit
  in adjacent pairs (quad edges), and compiling out a different set of
  dead branches (a bisection: the roles alone) moved six other paired
  pixels by up to 202 f16 steps. Not yet explained; likely Metal's code
  shape (relaxed math, `agents_draw.wgsl [relaxed-math]`) acting through
  screen derivatives of values computed per material (`dpdx(g.n)` after
  `ag_surface`) at quad edges. A guard that is exact can still move them;
  the difference is the owner's to accept (section 10) or CM2's to find.
  naga's MSL is the same size with and without the split (naga folds no
  `false` branch); only Metal's compile removes the code.

### 6.2 CM3: the imperfections layer (built up to the shader)

CM3's first stage builds everything except the shader, because CM2 is
moving the shader's constants into records. Nothing the game draws changes
yet. The shader stage (the work list below) lands behind `--car-wear`
after CM2.

- **Car state from the id** (`CarState::from_id`, `automotive/wear.rs`).
  A hash of the car's id draws its model year from the DMV shares, a sale
  date within that model year's sale window, a wash interval from the
  survey's bins and a phase within it, whether it is washed at home, a
  mileage factor, a clear-coat draw, and a seed. Clients and the server
  get the same car from the same id. The day comes from the game's date;
  a rain calendar (`RainCalendar`) draws each date's rain against the
  monthly normals, the same on every client. Wetness comes from the
  weather. CM11's scuff count enters through `CarState::scuffs`.
- **Levels** (`Wear::of`): dust on tops and on sides, road film, water
  spots, prints, swirls, chips, dings, scuffs, failed clear coat, trim
  fade, lens haze, tyre bloom and wetness, each from 0 to its cap. Dust
  grows between cleaning rains and only its rain-resistant share stays
  through them; film and spots grow with wet days since the wash; swirls
  with washes; chips with miles; dings and scuffs are counts drawn by age;
  clear coat fails after the car's onset age. `Wear::pack` puts them in
  16 bytes (unorm8 levels, 4-bit counts, the seed's low 16 bits, one byte
  kept for CM11's paint transfer). `GpuAgent` is full at 64 bytes, so the
  16 bytes go in a side list, one entry a car.
- **Textures, shared by every car.** Two tileable 4096 x 4096 RGBA PNGs
  made by `scripts/assets/enhance-vehicles/make_wear_textures.py`:
  `wear-scan.png` (R dust, G road-spray specks, B run-off streaks: CC0
  ambientCG scans; A dried rain spots, generated) and `wear-marks.png`
  (R prints: a CC0 scan; G stone chips and B, A swirl-scratch directions,
  generated). Every channel is rank-equalised, or for the generated marks
  holds each mark's rank, so a threshold at 1 - c shows a share c. Off-repo
  like CM8's masks, under `wear/` beside them, pinned in
  `native/eo-agents/data/vehicle-wear-textures.json` with provenance
  (`build_wear.py --build`, `--check`, `--push`, `--fetch`). Seams checked:
  the mean step across the wrap over the mean step inside is 0.68 to 1.38
  for every channel (generated marks wrap by construction).
- **Projection.** Object space, from three sides blended by the normal
  (no UVs; the wear stays put as the car moves; the same on every level of
  detail), at each tell's tile size from the records. CM8's dirt mask (A)
  through its mask coordinates weights dust and film where the body holds
  dirt, by each role's `mask_trust` (0 where the bake is not trusted, as on
  glass).
- **Roles.** Every tell has a weight for each of 16 slots (paint, the 14
  roles, unpainted body), record `car/wear/roles`: dust on everything but
  the cabin; swirls on paint, chrome, wheels and livery; clear-coat failure
  on paint (and half on wheels); sun fade on tyres, lenses, trim and
  badges.
- **How each tell draws.** Dust and road film as a density: opacity =
  level x (1 - grain / 2 + grain x mask), so the mean is the level and the
  scan only varies it. Spots, prints, chips and swirls as thresholds on
  their channel. Film full below 0.4 m, thinning as a power to none at
  0.95 m. Prints in the handle band, on faces steeper than 45 degrees.
  Chips in the front 0.15 m and the low 0.4 m, showing primer grey. Spots
  hidden while wet. Swirls raise the coat's roughness along each scratch
  and glint across the sun's reflection by the scratch's direction. Failed
  clear coat chalks (matte, lighter, greyer) over its area, and a share of
  it peels in patches read from a coarse mip of the dust channel. Trim
  greys, lenses yellow and haze, tyres bloom brown.
- **Distance (proposal, measured in the shader stage).** Within 22 m every
  tell. To 60 m: drop prints, spots, chips and dings (under a pixel) and
  keep their mean as roughness. Past 60 m: no texture reads; each tell's
  mean colour and roughness from its level.
- **What it replaces.** `ag_weather`, `ag_car_grime`, `ag_cf_grime`, the
  failed lacquer in `ag_cf_paint`, `AG_CAR_CHALK` and the fingerprints in
  `ag_topcoat`, once the layer matches or beats them in matched captures.
  CM2's `car/look/imperfections` constants stay until then. Values change
  only behind `--car-wear`.

**The shader stage, after CM2** (in order):

1. Declare the `AG_WEAR_` constants (39) from `car-age.json` through CM2's
   record-to-WGSL path (`RecordSet::shader_constants`).
2. Fill the per-car side list from `CarState` and `Wear::pack`, one 16-byte
   entry a car, indexed by the agent's instance.
3. Bind `wear-scan.png` and `wear-marks.png` with mips, CM8's masks and
   mask coordinates. Call `WearTextures::verify` and the mask registration
   at library load; with the files absent, draw without the layer and log
   it, as CM8 does.
4. Sample from three sides in object space: three projections of each
   texture near, fewer far, and the peel patches at a fixed coarse mip
   (`AG_WEAR_PEEL_MIP`).
5. Draw each tell as above, masked by role.
6. Swirl glints from the direction channels: an anisotropic highlight
   across each scratch, around the sun's reflection.
7. Dings and scuffs placed from the seed in the bumper and door bands,
   their count from the side list; CM11 adds its own.
8. The distance tiers above.
9. Remove the old grime paths behind `--car-wear`; `--no-car-wear` stays
   pixel-equal to before.
10. Cost inside the 0.3 ms line shared by CM3 to CM9 (section 8) on
    `street_walk`, `authored_street` and `drive`; the car card on and off
    beside the photographs at 5, 15 and 40 m.

## 7. The steps

Sizes follow AGENTS.md "Proof sizes". Almost every step changes the shared
car shader, so almost every step is large: benches, matched captures, and
the owner's gate before it becomes a default. Every switch's `--no-` form
restores the previous output.

| Step | What | Switch | Size | Depends on | Done when |
| --- | --- | --- | --- | --- | --- |
| **CM0** References and baseline | The photograph set (section 5); a fixed car card in the game (a parked car at a surveyed kerb, in sun, shade, night and rain); matching offline renders; today's captures of that card and the engine plan's cards 5 and 6; a quiet re-bench of `--car-rt`; the engine plan's 5.14 rows corrected (traced reflections are on in play) | None | Docs and tools | Owner approves each photograph | Every row of section 5 has a source or a named photograph; a fresh critic read says which car tells remain with `--car-rt` on |
| **CM1** Split the shader | Section 6's pipelines; a pixel-test harness (white furnace, glint average, transmittance, lamp colour, switch off equals before) | None: pixel-equal to today | Large | None | Pixel-equal on every card; each pipeline's compiled size logged; `--car-lamps` and `--car-wet` compile in the play set |
| **CM2** Finish records | Instances and look constants into sourced records; live reload; Blender reads the same records | None: pixel-equal; values change only in later steps | Large | CM1; SU1's record shape | Pixel-equal; the registry refuses a role with no record; every record names a source or "estimate, measured in CMn" |
| **CM3** Age and dirt | One imperfections layer; car state from model year and wash; the missing tells of section 5.3. Stage 1 (records, car state, textures, offline preview) is built; stage 2 is the shader (section 6.2) | `--car-wear` | Large | CM2 for stage 2; registration data (decision 8, answered by the downloads approval) | Matched captures beside photographs at 5, 15 and 40 m; the old grime paths removed once the new layer matches or beats them |
| **CM4** Paint | Flake glints from every light (sky, probes, street lamps); orange peel as a normal ripple near the camera; flake layer in place of mixed metalness; a coat normal; sourced colour shares | `--car-paint-master` | Large | CM2, SU1 | Paint brightness and colour inside the photographs' measured range; sparkle under street lamps in the night card; a moving clip with no shimmer |
| **CM5** Glass | Light-through by window position; privacy glass by body type; window dirt and water spots | `--car-glass-master` | Large | CM2 | Glass darkness matches photographs by position; the cabin reads through clean front glass at 5 m |
| **CM6** Lamps (VH13) | Photometry from FMVSS 108; tail and indicator colours inside J578; yellowed covers with age; `--car-lamps` and `--car-wet` on in play | `--car-lamp-master` | Large | CM1, LI7 | Lamps light the road at night; no body glow; colours inside J578 |
| **CM7** Wheels | Tread normal map; rotor and caliper records; tyre bloom | `--car-wheel-master` | Large | CM2 | Wheels match photographs at 5 m |
| **CM8** Fleet maps | Baked 4K ambient occlusion, cavity and wear masks per fleet body; re-export through the builders; the registration check requires them | None: assets | Assets, then large when the shader reads them | CM2 | Every fleet body passes the check with maps; dirt follows panel shape in captures |
| **CM9** Stickers and marks | Parking permit and registration stickers, fleet liveries, projected on the panel's curve; generic marks only | `--car-decals` | Medium | CM2 | Stickers sit on the glass and panels at the right size |
| **CM11** Crash marks (section 11) | A per-car damage record written by the contact step; scuffs and paint transfer, dents, broken lamps and glass drawn from it; collision shapes unchanged | `--car-damage` | Large | CM3, CM5, CM6; decision 9 | The crash fixture of section 11.4 matches photographs of real damage at each speed |
| **CM10** Defaults | The gate's review; the kept steps on in the play look | Each step's switch | Large | The gate | The owner keeps each one after playing it |

Order (proposal): CM0, CM1, CM2, then CM6 and CM3 (night glow and
too-clean cars are visible on every street), then CM4, CM5, CM7, CM8, CM9,
CM11 if decision 9 says yes, and CM10 last. CM8's bake can run beside CM1
to CM3: it changes assets, not shaders.

## 8. Proof and the gate

- **Matched captures** per step: the car card, cards 5 and 6, and a drive
  clip, with the step's switch on and off, same build, fresh start each
  side.
- **Photographs beside captures** in the same light. A step with no
  photograph is not judged.
- **Tests that survive a rewrite** (CM1's harness): paint energy in a white
  furnace within SU1's tolerance; glints averaging to the plain lobe at
  distance; glass light-through at normal incidence equal to its record;
  lamp colours inside the J578 boxes; every role resolving to a record;
  every switch's off form pixel-equal to before.
- **Cost** from `tools/bench_ab.py` per step on the play look's paths plus
  `drive`, and the bench bot's comment on each pull request. Proposal for
  the car-shading line: CM3 to CM9 together add at most 0.3 ms GPU at
  1920 x 1080 on `street_walk`, `authored_street` and `drive`.
- **Reports** use AGENTS.md's completion report and carry the REJECT
  verdict.

### 8.1 The car card

`native/tools/critic/cards/sf-cars.shots.json` (CM0), 14 shots in eo-app's
`--shots` format. Every step captures it unchanged, before and after, in
the play look (`--play-look`), with the same pose list in the same order.

- **Where.** Capp Street between 16th and 17th Street (Mission). The
  subject is a car the game parks there itself (eo-props `parking.rs`; a
  `vehicles` pin would draw as a moving car, not a parked one): the east
  kerb, 23 m south of 16th Street, a `sedan` body in pearl white
  (`#d4d5cd`, `paint_sets`), nose north, 2.6 m from a planned street lamp.
  Found from the run's plan with a throwaway eo-props probe (not
  committed); its listing and the card's generator are in the CM0
  evidence folder.
- **Distances.** About 5 m at eye level from the east footway (the kerb
  side and the nose), 15 m from the west footway (the street side and the
  nose) and 40 m from the west footway down the block (the tail and the
  parked row, seen between a street tree and a sign pole; an eye at the
  kerb's edge was tried and dropped: passing traffic hid the car,
  differently in each run). Eye 1.7 m above the drawn footway (the
  gate's), the game's 52 degree field of view.
- **Light.** Midday sun (13:00, cloudless), open shade (17:00, cloudless:
  the low sun behind the west-side buildings), night (card 6: 21:00,
  clear) and wet (card 5: 16:00, drizzle); day 265 throughout. Twelve
  shots: three distances by four lights.
- **The player's car.** `car-player-05m-midday`: the play sedan in its red
  (`#a8332b`, `PLAYER_CAR_BODY`, `PLAYER_CAR_PAINT`) pinned at the west
  kerb, 5 m from the west footway. Pinned cars draw without the player
  flag (the flag changes culling and detail level, not shading) and
  without a paint-shop tuning (`eo-app/src/agents/paint.rs`; none by default).
- **Driving.** `car-drive-chase-midday`: the drive camera's resting chase
  pose behind that sedan going south (4.58 m back, 1.81 m up, -4.7
  degrees, field of view 55: an estimate worked out from eo-player
  `camera.rs`'s constants, not read from a running drive camera), the
  parked row ahead on the left.
- **Not in it yet.** Photographs: each shot's light is the game's, until
  the owner approves photographs (decision 2); a photographed shot then
  takes the photograph's pose and METAR in a new card, and this one stays
  as the regression card.

## 9. Decisions for the owner

The owner's answers so far (2026-12-16):

- Decisions 1, 4, 6, 7 and 9 were taken with the recommended option.
- **Downloads (decisions 2, 3 and 8).** The owner approved downloading
  whatever the work needs, so long as nothing is malware. Photographs and data
  stay outside the repository with their sources and licences.
- **Decision 3, measured paint data.** MERL is an offline fitting target only.
  Nothing fitted from it ships, so no CC BY-SA file enters the game.
- **Decision 5, stickers.** Yes: generic parking permits and registration
  stickers, with no real numbers. They sit behind `--car-decals`, off until
  the owner keeps them.
- **CM1's split.** The mixed module's difference is accepted: at most 2 of
  57,600 test pixels, each by one f16 step (section 10).

1. **Home of this plan.** Keep it as the detailed plan under VH2 and VH13
   with a pointer from the engine plan (recommended), or fold it in.
2. **Photographs.** Approve the car photographs per file: a car under 5 m
   at eye level in known light, a night street, a wet street, older cars
   with clear coat failure and yellowed headlamps.
3. **Measured paint data.** Whether to use open measured car-paint
   reflectance, offline only, as fitting targets, once each dataset's
   licence is read. Nothing from them ships unless its licence allows.
   Licences as read by CM0:
   - MERL: re-released in 2023 under CC BY-SA 4.0, 25 paint-like
     materials. Fitted parameters could ship only as a separate CC BY-SA
     data file with attribution.
   - EPFL RGL: CC0, but its only car paints are colour-shift aerosols.
   - Cornell: no licence, so fit offline at most and ship nothing.
   - NIST grey metallic: usable as cited facts, a sanity check on paint
     energy.
4. **Colour-shifting paint.** Keep as a control, off for every finish
   (recommended), or drop.
5. **Stickers.** Whether drawn parking permits and registration stickers
   are wanted, generic with no real numbers.
6. **Cabins on traffic cars.** Near cars only (recommended) or the
   player's car only.
7. **Order.** Night lamps and age first (recommended), or paint first.
8. **Car age data.** Whether to add the state's open registration counts
   as a data source for model years.
9. **Crash damage.** Whether a hit should mark the car (CM11), and whether
   damage that changes driving (a bent wheel, a dead engine, a door that
   will not shut) gets its own physics plan. Recommended: CM11 after CM3,
   CM5 and CM6; a physics plan only if the owner wants damage in play.

## 10. Risks

- **The split may not be pixel-equal at first.** Shared helpers inlined
  differently can change rounding. CM1 holds until it is equal, or the
  owner accepts a stated difference.
- **SU1 timing.** If SU1 slips, CM4 lands its lobes into SU1 itself.
- **Shimmer.** Glints and orange peel can flicker under temporal
  upscaling. Every step that adds fine detail shows a moving clip.
- **Cost.** `--car-rt` is on in play. CM0's re-bench found no cost above
  noise, but the machine was busy (other sessions' runs set aside two to
  five paths a side for GPU interference). Sub-millisecond claims, CM3 to
  CM9's 0.3 ms line included, need a quieter run than CM0 had.
- **Re-export time.** Ten fleet-v4 bodies and five studio cars at 4K, each
  through the registration check.
- **Licences.** The reference library's files and the measured paint
  datasets are not cleared. The plan uses neither until cleared.
- **Damage in multiplayer.** Two players must see the same dent. CM11
  writes damage only where the contact is authoritative and sends the
  record with the car, like the pose.

## 11. Crashes

The owner asked how car crashes work. This section records what the code
does at `50bdb2622`, what the reference engine publishes about its vehicle
damage, and what a real crash leaves on a car. The marks on the car belong
to this plan (CM11). Damage that changes how a car drives does not:
decision 9 asks whether it gets its own plan.

### 11.1 How a crash works today (measured)

1. **Traffic is scripted until it is near the player.** Traffic cars follow
   their routes as poses. `ContactTraffic::sync`
   (`native/eo-player/src/traffic_contact.rs:504`) turns a car into a full
   physics vehicle with wheels when it comes within 3.5 m plus half its
   length plus 0.3 s of the two speeds (`:521-523`). `approaching_traffic`
   (`vehicle/peer.rs:47`) first checks that the two bodies are closing.
2. **The hit is between two rigid boxes.** Each chassis is a rounded box
   (corner radius `CHASSIS_BORDER_RADIUS_M` 0.16 m, `vehicle.rs:367`) with
   friction 0.4 and restitution 0.05 (`vehicle.rs:492-493`). The physics
   solver trades momentum by mass and inertia. Traffic masses are curb
   weights per model, from 1,277 kg for the coupe to 12,578 kg for the city
   bus (`traffic_contact.rs:73-88`). Tests:
   `traffic_impact_conserves_horizontal_momentum_under_gravity`
   (`:717`) and `native/eo-player/tests/high_speed_impacts.rs`.
3. **Two players' cars** in different streaming worlds meet in
   `resolve_peer_contact` (`vehicle/peer.rs:74-119`): one impulse at the
   contact centre, with the effective mass at that point, the lower of the
   two restitutions and friction capped by the contact force.
4. **After the hit, the traffic driver brakes and waits.** It brakes to a
   stop and parks while something blocks its front
   (`traffic_contact.rs:341-344`). The car goes back to its scripted route
   once it is 8 m beyond reach, quiet for 0.5 s, untouched, and within
   0.20 m, 0.5 m/s and about 2.6 degrees of its route pose (`:11-16`,
   `:530-550`). If it cannot get back, it is returned to the route once
   both it and the route are 25 m away. A pushed parked car stays where it
   was pushed (`:555-560`).
5. **People.** With `--pedestrian-physics`, a walker near a car becomes a
   75 kg capsule that trades impulses with it, can fall and gets up again
   ([VEHICLE-PHYSICS.md](VEHICLE-PHYSICS.md#contact-with-a-pedestrian)).
6. **Nothing marks the car.** There is no damage state: no scuff, dent,
   broken lamp or broken glass, and no part comes off. No sound plays from
   a real hit, and the camera does not react (the drive camera's shake was
   never ported, `native/eo-player/src/camera.rs:13-15`). A car looks new
   after a hit at any speed.
7. **Scripted incidents are a separate system.** `--traffic-incidents`
   (off by default, `native/eo-sim/src/incidents.rs`) stages fender
   benders, severe crashes, breakdowns and lane blocks on a seeded timer
   (45 s mean, `:40`). Drivers get out, argue or wait; police, ambulance
   and tow come with `--traffic-emergencies`. With `--car-signals` the
   cars show smoke, debris and scrape marks
   (`native/eo-render/src/agents_draw.wgsl:341-366`; `--no-injury-fx`
   hides them). A real hit raises none of this. The crash cue plays the car
   door sample (`native/eo-audio/src/city.rs:1136`).

### 11.2 How games and papers do it (sourced)

Read 2026-12-16. Papers are cited in [References](#references). Commercial
engines, games and studios are described, not named (AGENTS.md); their
pages stay out of the repository, as in section 2.

There are five families, from cheapest to most expensive.

1. **Rigid bodies, no marks.** Our state today (section 11.1).
2. **Rigid physics, deformed drawing.** The collision shape stays a rigid
   body. Hits write to a damage store, and the drawn mesh moves. The
   reference engine's sample city does this with a rig: physics bodies
   around the car body detect hits, joints locked to one axis push parts
   of the body inward, and joint plasticity keeps the push once it passes
   a set threshold. One rig serves every drivable car. Its constraint
   settings expose that threshold directly, as a percentage of distance
   for sliding and degrees for turning. A trade article on racing games
   describes two layers: morph targets for large damage (a folded bonnet,
   a crushed roof) and vertex offsets for 15 to 30 cm dents at the
   contact point, with the collision mesh kept separate. Add-ons sold for
   the reference engine work the same way.
3. **A coarse simulated cage drives the drawn mesh.** A low-resolution
   cage of control points encloses the car. Each drawn vertex follows its
   nearest points by inverse-distance weights computed once, with the
   power at about 3 to 4 so a dent stays local (Kenwright 2023). The cage
   is solved with position-based constraints; past a yield strain a
   constraint takes its deformed length as its new rest length. Free-form
   lattice deformation did the same in 2005 (Rodrigues, Pires and Dias).
   A corotational tetrahedral finite-element version with an embedded
   drawn mesh and fracture shipped in a console game in 2009 (Parker and
   O'Brien).
4. **The whole car is a soft body.** A soft-body driving simulator builds
   every car from mass nodes and massless beams. Each beam has a strain
   past which its rest length changes for good and a strength past which
   it breaks. It steps at 2,000 Hz (0.5 ms of simulated time per step) to
   keep beams stiff, and is CPU heavy. A demolition racing game uses its
   own soft-body engine with no authored damage states; dents form where
   and as large as the hit, and damage changes handling. A 2026 developer
   write-up runs a few hundred nodes per car at 100 Hz on an open physics
   engine, skinning each drawn vertex to its four nearest nodes. Its
   lesson: plasticity must be gated. When every strained spring
   re-rested, cars sagged over a session from kerbs and nudges alone. The
   fix was an impact-energy threshold, yield that spreads outward from
   the contact point, a settling window of about a second, and rest
   lengths that only ever shorten.
5. **Offline finite elements and learned stand-ins.** Engineering crash
   solvers are too slow for play. Neural networks trained on their runs
   now predict a full-vehicle side-pole crash's deformation to 3.2 mm mean
   error (a 2026 preprint), but they are built to speed up design studies,
   not to run inside a frame. For us they are a way to bake damage
   examples offline, not to run a crash live.

Stiff soft bodies need small steps. One iteration in each of n small
steps beats n iterations in one large step (Macklin et al. 2019). Our
physics runs a fixed 60 Hz step with rigid bodies; family 4 would need its
own solver beside the physics engine, sub-stepped, for every car near the
player, and would have to agree between server and clients.

The lesson for us: keep the rigid boxes for collision and handling
(family 2) and draw dents from a small cage per car (family 3, solved only
when a hit lands). Damage that changes handling is family 4's territory
and stays out of this plan (decision 9).

### 11.3 What a real crash leaves (sourced)

- **Small knocks mark only the bumper cover.** A US passenger car must
  take 2.5 mph (4 km/h) hits front and rear, and 1.5 mph (2.4 km/h) at the
  corners, with no paint coming away and no permanent change of shape
  30 minutes later, except on the bumper face bar (49 CFR 581.5).
  Only passenger cars are covered: multipurpose passenger vehicles (most
  SUVs and vans), trucks (pickups) and low-speed vehicles are outside the
  rule (581.3).
- **A 35 mph (56 km/h) full-width hit on a rigid barrier crushes the front
  by about 0.37 to 0.65 m.** Across 405 federal new-car full-frontal tests
  with a recorded crush (model years 2012 to 2025; 178 SUVs, 98 sedans,
  61 pickups and smaller groups; two clearly bad entries dropped), maximum
  static crush is 366 mm at the 10th percentile, 487 mm at the median and
  646 mm at the 90th. This is the deep end of the dent scale. The federal
  crash test database's public API gives, per test, the test mass, speed,
  body type, the six-point crush profile C1-C6 and the crush width, so no
  bulk download is needed; CM11 reads the fleet's body types from it into
  a table before choosing caps. It has no frontal barrier test of a
  mid-engine coupe, a box truck or a city bus, so those three take
  estimated A and B.
- **Crush grows with absorbed energy.** Accident reconstruction models the
  crush force per unit width as linear in crush depth, F = A + B C, with
  A (the force before any permanent crush) and B (the stiffness) fitted
  per vehicle from barrier tests in the same database (Campbell's model).
  Energy absorbed over a width w is then
  w (A C + B C^2 / 2 + A^2 / (2 B)). Published class averages carry large
  errors, so CM11 fits A and B per fleet body type from that body type's
  own tests.
- **Glass breaks in two ways.** Windshields are laminated: they crack in a
  web and stay in the frame. Side and rear windows are commonly tempered
  and fall out in small pieces (FMVSS 205 and Z26.1).

### 11.4 CM11 crash marks (proposal)

- **The record.** When a contact passes the bumper threshold of 11.3, the
  contact step writes the point, direction, the energy lost in the hit
  and the time into a per-car damage record. Drawn cars carry no room for
  it (`GpuAgent` is 64 bytes), so it travels in a side list by car id, as
  the incident marks already do (`vehicle_incident_fx`,
  `native/eo-sim/src/output.rs:562`). Only the authoritative side writes
  it, so every player sees the same dent.
- **The cage.** Each fleet body gets a coarse cage of control points,
  built in Blender with the body and exported with it, with each vertex's
  weights to its nearest points baked in (11.2, family 3). A hit moves the
  cage points near the contact inward along the hit direction. The depth
  comes from the hit's energy through that body type's A and B (11.3),
  capped at its measured barrier crush. Points only ever move inward, the
  move spreads from the contact with a falloff, and it settles once, so
  driving over kerbs never adds up to damage. An undamaged car reads no
  cage and costs nothing.
- **What is drawn.** Under the bumper threshold: scuffs and paint transfer
  on the bumper, through CM3's imperfections layer. Above it: the vertex
  shader offsets the car by its cage, with normals rebuilt from the
  offset. Broken lamps through CM6 (lens dark, cover cracked); a cracked
  windshield and missing tempered side glass through CM5.
- **Unchanged.** Collision shapes, handling, traffic behaviour and the
  scripted incident system.
- **Proof.** A fixture drives a sedan into a parked sedan at 4, 15 and
  50 km/h at the front, corner and side, on and off, with captures beside
  approved photographs of real damage at those severities (decision 2).
- **Outside this plan, listed for decision 9.** A hit sound from the
  real impulse instead of the door sample; a camera kick; a real hit
  starting the scripted incident so the other driver gets out.

## 12. Status and handoff

| Item | State |
| --- | --- |
| Branch | `vehicles/car-materials` (from main `50bdb2622`), not pushed. CM1 (`vehicles/car-materials-cm1`) and CM8 (`vehicles/car-materials-cm8`) merged into it on 2026-12-16; each step works in its own worktree and merges here |
| Built (CM0) | CM0, the in-repo half (2026-12-16): the car card (section 8.1); baseline captures; the `--car-rt` re-bench; the stale rows and comments fixed. CM0's photographs and offline renders are a separate task with no repo change |
| Baseline captures | Play look (`--play-look`; every manifest records `cine_camera`, `screen_gi`, `car_rt` and `car_rt_maps` on, or the last two off with `--no-car-rt`), 1920 x 1080, binary from `faefb08ec` (code equal to main `50bdb2622`). The car card, all 14 shots in one launch, every shot settled, no panic; the card again in a second launch for the 10 shots outside 40 m (run-to-run noise); the card with `--no-car-rt`, all but the four 40 m shots (that launch used a 40 m eye since dropped, and the re-take was withdrawn to free the shared run slots: owed); engine plan cards 5 and 6. Kept outside the repo in `~/Code/earth/car-materials-evidence/cm0/` with each run's command, binary hash, load and log |
| What the card shows | `--car-rt` barely shows on a parked car in the play look. Over the subject car at 5 m (an 840 x 460 crop), the mean change with `--no-car-rt` is 0.29 of 255 at midday (0.09 between two runs of one build), and at or near run-to-run noise in shade (0.13 against 0.12), at night (3.0 to 4.1 against 2.5, with one noise pair only) and in the wet (1.5 to 1.9 against 2.8). Section 3 "Reflections" has the reason. Card 5 (wet Embarcadero) shows no car, and card 6 (night) only cars in the middle distance, so the car card carries the wet and night car looks. In the wet shots the road reads wet and the car paint reads dry (`--car-wet` is off in play) |
| Bench | `tools/bench_ab.py run --rounds 2` on `street_walk`, `elevated_sweep`, `authored_street`, `kit_street`, `sidewalk_walk` and `drive` with `--bench --play-look`. Play against `--no-car-rt`, and play against `--no-car-rt-maps`; numbers in the engine plan's 5.14 "Traced paint" row. A busy machine (one-minute load 8 to 58; each four-run phase took about 90 minutes of GPU-turn queueing): the GPU serial sums are the measure, and frame medians are load-sensitive |
| Stale facts fixed | Engine plan 5.14 "Traced paint" and "Cost", and the VH2 (3), measured, cost, VHO9 and RK22 notes: `--car-rt` was "off in the play look" with "several GPU ms"; it has been on since PR #138, and CM0 measures no cost above noise. Four eo-app comments (`main.rs:1533-1540`, `play.rs:1565-1567`). Section 3 of this plan (constant count, line references, the 46 m reach, the five comments) |
| Left from CM0 | The `agents.rs` comment on the maps was fixed by CM1 (`b875b7bae`). `native/README.md:1895` credits the maps with "+0.14 ms against +4.8 to 8.2 ms" per pixel; CM0 measured per-pixel against maps within 0.75 ms on five paths in the play look |
| Built (CM1) | CM1 stage 1: `--car-split` (opt-in, off by default): the agents' colour pipelines compiled per list (section 6.1), the cars' own module when there is one and the mixed module otherwise (the play look); the material harness `eo-render/src/car_material_tests.rs`; the eo-render test `car_split` (the cars' module byte-equal split and unsplit, day and night; the mixed module within 2 pixels of one f16 step) |
| CM1 finding | The play look draws its cars with the mixed module: its library has no vehicle range before the people, so the car-only module, the agents' traced receiver and `--car-rt`'s car pipelines were not built in a play-look capture's Metal log (section 6.1; one card, `park-soma-7th-harrison`, base 50bdb2622). With no car-only module the receiver is `None`, so `draw_rest` draws the vehicles with the mixed `agent-opaque` (its comment: a library with interleaved people and vehicles keeps the ordinary draw) and `draw_glass_rt` falls back to the mixed `agent-glass` (`car_rt_pipes` is `None`). CM0 read the play look as the receiver plus `--car-rt` glass path; its `--no-car-rt` pair at 5 m differs over about as many pixels as its own repeat pair (1.40 M vs 1.29 M of 2.07 M), so that pair does not show `--car-rt` acting. Whether `--car-rt` changes any car pixel in the city needs a pair below the run-to-run noise. CM2 should decide where car code lives before adding to it |
| CM1 measured | Paint white furnace: a white base under the lacquer returns up to 1.0139 at lacquer roughness 0.03 (1.0083 at 0.14, under 1 from 0.37); test `#[ignore]`d for CM2. Flake glints: `ag_cf_count`'s mean is the lobe's within 1% except near one glint a pixel (+7.7% at 1, +3% at 1.5, +1% at 2); the far lights' speckle keeps its mean and is exactly 1 past `AG_CF_GLINT_PX`. Lamps against SAE J578 (49 CFR 571.108 S14.4.1.4.2): every red and amber lamp colour is outside its box (`AG_CAR_LED_RED` x 0.629 y 0.334, `AG_CAR_LED_AMBER` 0.514/0.430, the fleet's tail 0.619/0.337, brake 0.625/0.336, indicator 0.507/0.425); head and reverse (white, D65) are inside. Linear Rec. 709 holds no J578 red (its red primary has x + y 0.97 < 0.98) and no J578 amber (the red-green edge passes below the box), so CM6 needs a wider working space or output gamut for lamps |
| CM1 not done | Per-family pipelines inside the opaque list (section 6.1, last bullet); the glass transmittance test (look_light's thin-glass branch is inline, not a function: CM2 cuts it out); every lamp inside J578 (`#[ignore]`d test, CM6) |
| Not reproduced | The plan's "`--car-lamps` / `--car-wet` abort the compiler with the play look" did not happen on main 50bdb2622 on this Mac (M-series, 256 GB): both compile and draw in the play look, with and without `--car-split` (Metal log: every agent pipeline `ok=true`; `agent-opaque` 3036 ms one module, 2561 ms split; `agent-glass` 1858 ms, 2486 ms; one sample each on a loaded machine, no verdict on compile time) |
| CM1 proof state | Pixels: the byte-level proof is the GPU test above. Play-look captures (parking cards, day and night, 1280 x 720) are not deterministic run to run: CM0's base-vs-base repeat of the car card differs on the subject car (hood up to 3/255, side up to 26/255) and in the sky (1/255), which no agent pipeline draws. Base vs `--car-split` on `park-soma-7th-harrison` differs on the near parked cars by at most 9/255 in under 2% of their pixels, inside that noise; whole frames differ mostly in building windows. A same-session base-vs-base pair of the parking cards and the new binary's default-path capture were withdrawn or killed by the RAM guard and are owed. Cost: the bench A/Bs (default vs base, split vs default) were stopped on an overloaded machine (every segment logged GPU contention; base reps killed by the memory guard); only one rep finished, so no cost number is claimed. Owed: two runs a side on `street_walk`, `authored_street`, `kit_street`, `drive`, `sidewalk_walk` on a quiet machine, and one `--bench --check-max` |
| CM8 built (asset half) | Every fleet-v4 body and studio car (15) has a 4096 x 4096 RGBA mask PNG (R occlusion, G cavity, B edge wear, A dirt) and a per-corner coordinate file, baked by `scripts/assets/enhance-vehicles/build_masks.py` in Blender 4.5.3 from the unchanged LOD0 GLB. The masks are off-repo (owner decision): in `external/vehicle-masks/` (or `EO_VEHICLE_MASKS_ROOT`), kept in the asset store by SHA-256, fetched with `build_masks.py --fetch` (`--push` uploads). `native/eo-agents/data/vehicle-masks.json` pins them, with provenance beside it. A clean clone draws every car without masks and logs `masks not fetched`; masks present but wrong fail registration. No shader reads them: the game draws as before |
| CM8 cost | 291.1 MB in the store (PNG 267.3, coordinates 23.7), nothing in Git; GLBs unchanged |
| CM8 proof | Matched play-look `--shots` of the parking cards, base vs branch: owed (launches on hold) |
| CM8 next | The shader half: read the masks in the car shader behind a switch. LOD1 and LOD2 have no masks yet; the far levels need their own coordinates or a projection |
| Built (CM3, stage 1) | Branch `vehicles/car-materials-cm3` (2026-12-16/17, from `19eb06dfd`; CM2's record shape cherry-picked as `d82e952ea`). The age and dirt records `native/eo-agents/data/car-age.json` (13 records, 39 `AG_WEAR_` constants, every value sourced or "estimate, measured in CM3"); `eo-agents/src/automotive/wear.rs` (records, car state from the id, rain calendar, levels, 16-byte pack, texture registration; 10 tests `car_wear_*`); the two wear textures and their scripts, pin and provenance (section 6.2). No shader reads any of it: the game draws as before, and no switch exists yet |
| CM3 cost | Store: `wear-scan.png` 51.2 MB and `wear-marks.png` 20.3 MB (71.5 MB); nothing in Git but the scripts, records and pins. An earlier `wear-scan.png` (57.3 MB, `56b224ac`, pinned only by `8e66fc5eb`) is orphaned in the local store, to prune with the owner's OK |
| CM3 proof | Tests: `cargo test --release -p eo-agents --lib car_wear` (10 with `--include-ignored`): records parse with `RecordSet::parse` and an unsourced role vector is refused; the same id gives the same car; over 200,000 ids the model-year and wash shares match their tables within 5 sigma, the mean age within 0.6 years, washes a year within 20 % of the survey's; levels grow with days and years; clear coat fails at 10 years on 1.5 % of modern and 5 % of 1989-2004 cars; each role masks its tells; the rain calendar's wet days a month are within 0.6 of the normals over 400 years; pack and unpack agree; the textures register, or are refused when wrong. `build_wear.py --check` and `build_masks.py --check` in step. Offline: Blender 4.5.3 Cycles previews of the sedan, compact SUV and hatch with CM8's masks at ages 0, 3, 8 and 15 years and 1, 30 and 180 days since a wash, at 1, 5 and 15 m, beside the approved photographs (`~/Code/earth/car-materials-evidence/cm3/preview/`). No game capture: stage 1 changes no pixel |
| CM3 preview, what is wrong | Three rounds; the first two led to the record changes in `70d9d2e54` (blotchy dust, prints on the bonnet, centimetre spot blotches, speckled clear-coat failure). Still wrong beside the photographs: (1) failed clear coat reads as grey patches spread over the whole top; photographs show a uniform chalky fade on single-stage paint and peel starting at edges, so chalk should be stronger and peel rarer and edge-led. (2) Headlamp lenses go opaque brown; photographs keep them translucent and glossy while yellow. (3) No wiper arcs on the windscreen, and dust on glass catches the sky as a bright band. (4) No run-off streaks under windows and door seams; the streaks sit only in the low film band. (5) Swirls and dings do not show (no anisotropic glint, no placed dents: both are shader work). (6) The preview's sky is flat, so paint sheen differences read weakly. The preview forces a failing clear coat on every 15-year car (draw 0.02); in the fleet, among paint that is not dark, about 16 % of 1989-2004 cars and 5 % of later ones have failed by 15 years. The visual gate's verdict stays **REJECT** |
| CM3 open | Estimates to measure in the shader stage: the role vectors, tiles, film top and falloff, spot and print caps, chip lifetime density, ding and scuff rates, peel share, clear-coat spread, trim and lens fade. The DMV tail before 2012 is a geometric fit. The wash model gives about 15 washes a year against the survey's 13.6. Swirls reach 0.54 at 3 years, likely fast (one wash a cycle is an estimate). Rain spots and prints may read strong at 30 days. Nothing was generated with an image model |
| CM3 next | The shader stage (section 6.2's list) after CM2 lands its record-to-WGSL path |
| Next | CM1's owed proofs through the shared engine (`earth_ab.py`); the owner's call on the mixed module's one-step difference (section 10); CM2 on the list constants; then CM3's shader stage; owner decisions 2, 3, 5 and 8 (downloads and data) |

## References

Standards and rules:

- 49 CFR 571.205, FMVSS 205 (glazing materials), and the ANSI/SAE Z26.1-1996
  glazing standard it adopts; NHTSA interpretations on the 70 % luminous
  transmittance test.
  <https://www.ecfr.gov/current/title-49/subtitle-B/chapter-V/part-571/subpart-B/section-571.205>
- 49 CFR 571.108, FMVSS 108 (lamps), and NHTSA interpretations (engine plan
  source 11).
- 49 CFR 581, bumper standard: 581.3 (which vehicles), 581.5 (speeds and
  damage limits), 581.7 (pendulum, barrier and corner tests).
  <https://www.law.cornell.edu/cfr/text/49/581.5>
- NHTSA Vehicle Crash Test Database, NCAP frontal barrier test reports
  (maximum static crush per test).
  <https://catalog.data.gov/dataset/vehicle-crash-test-database>
  Report files: <https://nrd-static.nhtsa.dot.gov/reports/vehdb/>
  (for example `v10000/v10700/v10768R001.pdf`).

Crash simulation and crush energy (section 11):

- Kenwright, "Scalable Real-Time Vehicle Deformation for Interactive
  Environments", 2023. <https://arxiv.org/abs/2304.05045>
- Rodrigues, Pires and Dias, "D4MD: deformation system for a vehicle
  simulation game", ACE 2005.
  <https://www.researchgate.net/publication/220982525_D4MD_deformation_system_for_a_vehicle_simulation_game>
- Parker and O'Brien, "Real-Time Deformation and Fracture in a Game
  Environment", SCA 2009. <https://diglib.eg.org/handle/10.2312/14973>
- Macklin et al., "Small Steps in Physics Simulation", SCA 2019.
  <https://diglib.eg.org/handle/10.1145/3309486-3340247>
- "Crash Assessment via Mesh-Based Graph Neural Networks and
  Physics-Aware Attention", 2026 preprint. <https://arxiv.org/abs/2605.11784>
- Campbell, "Energy Basis for Collision Severity", SAE 740565, 1974 (the
  linear crush model); a short derivation:
  <https://arxiv.org/abs/physics/0511127>; class trends in frontal
  stiffness coefficients:
  <https://www.jsheld.com/uploads/Vehicle-Frontal-Crush-Stiffness-Coefficients-Trends.pdf>
- Trade article on vehicle damage in arcade racing (morph targets plus
  vertex offsets).
  <https://www.gameindustry.com/news-industry-happenings/wrecked-car-ongoing-race-how-vehicle-damage-systems-work-in-arcade-racing/>
- SAE J578, colour specification for vehicle lamps.
  <https://saemobilus.sae.org/content/J578_201603>
- California Vehicle Code 26708 and 26708.5 (material on windows).
  <https://law.justia.com/codes/california/code-veh/division-12/chapter-4/section-26708-5>

Paint:

- Nichols, "Paint materials and processes from an automotive OEM
  perspective", NIST presentation (layer thicknesses).
  <https://www.nist.gov/document/nichols-paintmaterialsandprocessesfromanautomotiveoempersppdf>
- US patent 4,971,841, reflective automotive coating compositions (flake
  size range). <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4971841>
- Journal of Coatings Technology and Research, 2023 (short- and long-wave
  bins). <https://link.springer.com/article/10.1007/s11998-023-00775-6>
- Paint maker's 2025 global automotive colour popularity report.
  <https://www.pcimag.com/articles/114283-axalta-releases-2025-global-automotive-color-popularity-report>

Measured reflectance datasets (licences to read, decision 3):

- Cornell Program of Computer Graphics, automotive paints.
  <https://en-cg-web.coecis.cornell.edu/online/measurements/reflectance/carpaints/index.html>
- EPFL Realistic Graphics Lab material database.
  <https://rgl.epfl.ch/pages/lab/material-database>
- MERL BRDF database. <https://cfg.mit.edu/wojciech/brdfdatabase/>;
  2023 re-release under CC BY-SA 4.0: <https://doi.org/10.5281/zenodo.8101680>
- NIST BRDF measurements rendered in Radiance. <https://math.nist.gov/~FHunt/brdf>

Age and dirt (CM3; each value's own citation is in `car-age.json`):

- California DMV, Vehicle Fuel Type Count by Zip Code, snapshots as of
  1/1/2019 and 1/1/2026. <https://data.ca.gov/dataset/vehicle-fuel-type-count-by-zip-code>
- International Carwash Association, 2018 Australian Car Wash Consumer
  Study (United States respondents).
- NOAA NCEI U.S. Climate Normals 1991-2020, San Francisco Downtown
  (USW00023272).
  <https://www.ncei.noaa.gov/data/normals-monthly/1991-2020/access/USW00023272.csv>
- Mejia and Kleissl, "Soiling losses for solar photovoltaic systems in
  California", Solar Energy 95, 357-363, 2013.
- Micheli and Muller, "An investigation of the key parameters for
  predicting PV soiling losses", Progress in Photovoltaics 25, 291-307,
  2017. <https://iris.uniroma1.it/retrieve/e383532e-94dc-15e8-e053-a505fe0a3de9/Micheli_postprint_An-investigation_2017.pdf>
- Smestad et al., Scientific Reports 10:58, 2020 (soiling at San Jose).
  <https://www.nature.com/articles/s41598-019-56868-z.pdf>
- Cuddihy and Willis, JPL Publication 84-72, 1984 (dust layers on
  photovoltaic modules).
- Katoski, Gellis and Cashman, USGS data release, 2021 (street-dust
  reflectance). <https://doi.org/10.5066/P9LSN4W3>
- Karbasi, stone-chip dissertation, Cuvillier, 2018.
  <https://cuvillier.de/get/ebook/5637/9783736988460_eBook.pdf>
- Cann and White, Journal of Hydrometeorology 22, 1783, 2021 (drop sizes
  in coastal Northern California rain).
- US patent 6,562,903 (clear-coat contact angle).
  <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6562903>
- SFPUC 2025 water quality report.
  <https://www.sfpuc.gov/sites/default/files/accounts-and-services/water-quality/water-quality-en-SF-2025.pdf>
- Covestro, automotive clear coats benchmark study, 2021, and ISO 20566
  (laboratory car wash).
  <https://web.archive.org/web/2025id_/https://solutions.covestro.com/-/media/covestro/solution-center/story/brochures/automotive-clearcoats-benchmark-study.pdf>
- NHTSA DOT HS 809 952 (Lu, 2006), vehicle survivability and travel
  mileage schedules.
- SAE J400 (gravelometer chip test); 49 CFR 581 (bumper height).
- ValuePenguin parked-car damage survey, 2022.
- Schoff, CoatingsTech, 2004 (clear-coat delamination, 1989-2004); Bauer,
  Journal of Coatings Technology, 2002 (weathering service life).
- NREL: Habte, UV irradiance at Miami; 1994 Solar Radiation Data Manual.
- SPE, black SMC after 24 months of South Florida exposure.
- ambientCG (Lennart Demes), CC0 scans SurfaceImperfections003, 015, 019
  and Fingerprints002. <https://ambientcg.com/view?id=SurfaceImperfections015>
