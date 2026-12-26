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
| The non-metal reflectance is never tuned | Keep | A clear coat's refractive index of about 1.5 gives 4 % face-on. The Blender builder set glass `specular=0.85` (`scripts/assets/enhance-vehicles/common_parts.py:131-148`); a build that opts into the records (`car_records.install`) draws them at 0.5 (section 6.4) |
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
| Lamp colours | Red and amber limits as colour coordinates | Sourced: SAE J578 as 49 CFR 571.108 S14.4.1.4.2 writes it; boxes and cited lamp colours in `eo-agents/data/car-lamps.json` (section 6.2) |
| Lamp strength | A one-compartment stop lamp gives at least 80 cd at H-V and at most 300 cd; every lamp kind's test points in FMVSS 108's tables | Sourced: each kind's table in `car-lamps.json` (CM6, section 6.2) |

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

Aged headlamp covers, sourced (CM6; record `car/lamp-cover/headlamp-age`
in `car-lamps.json`, for CM3 and CM6):

| Fact | Value | Source |
| --- | --- | --- |
| When covers start to yellow | At 5 years of age, give or take 2 | AAA 2018, abstract |
| Beam left from a yellowed cover | Four used 2007 low beams gave 22.43 % of a new lamp's output; restored, 69.2 % (by hand) and 73.4 % (professional). Their beams were "extremely diffuse" with almost no cut-off | AAA 2018, pp. 1 and 14 |
| Covers by build year (1.5 mm plates re-moulded from shredded covers; new polycarbonate: 89 % light through, yellowness 1, haze 1 %) | Built 1990-2001: 79 %, yellowness 17, haze 18 %. 2002-2006: 72 %, 25, 42 %. 2007-2018: 81 %, 8, 35 % | ISAL 2025, Table 1 (CC BY 4.0) |
| A hard-coated panel in Florida, 3 years at 45 degrees | Haze 0.5 % to 4.25 %, yellowness 0.55 to 1.75 (read from the graph) | RadTech 2012, Fig. 6 |
| The same coat under xenon light | Haze passes 7 % near 12,200 kJ/m² UV, about 4.4 Florida years at 2,800 kJ/m² a year; yellowness 3.4 at 11,700 kJ/m² | RadTech 2012, Fig. 5 and p. 4 |
| Arizona against Florida | About 20 % more UV | Q-Lab LL-9025 |
| What the law and the makers allow after 3 years outdoors | FMVSS 108: haze at most 30 % for outer lenses, light through changed by at most 25 %, headlamp lenses "no deterioration"; the makers' compliance body: haze under 7 %, yellowness under 4 | 49 CFR 571.108 S14.4.2.2.4; RadTech 2012 p. 1 |
| What a yellowed cover does to colour | Taken as a loss in blue alone (no spectral transmittance of yellowed covers was found): yellowness 8, 17 and 25 make linear Rec. 709 transmittance (0.82, 0.82, 0.74), (0.80, 0.80, 0.64) and (0.74, 0.74, 0.52) at the cohorts' light through | Derived (`car_lamps::aged_cover_tint`, ASTM E313 as Frenzel 2025 applies it); the blue-only shape is an estimate, measured in CM6 against the approved photographs |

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
  `eo-render` sets the shader's constants from them (built in CM2 as
  compile-time constants, not an uploaded table: section 6.4); the
  `play/live` editor reloads them while the game runs; a Blender script
  applies the same records to the Principled BSDF in place of
  `common_parts.py`'s own numbers, in a build that opts in.
- **One surface model.** Every master's lobes come from SU1's shared
  library (GGX with multi-scatter, clear coat, sheen, anisotropy). If SU1
  has not landed, the car work lands its lobes there, not in the car
  shader.
- **One imperfections layer** for every master and every car: object-space
  masks from three sides, plus each body's baked wear mask (CM8), weighted
  by the car's state (section 6.2).
- **Each car carries a small state**: model year, days since a wash,
  wetness and a seed, all derived from its id so clients and the server
  agree (`eo-agents/src/automotive/wear.rs`, section 6.5).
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

### 6.2 CM6: lamp photometry, colour to the screen, and light units (design)

CM6's data half (2026-12-16) wrote the lamps' numbers as records and the
design below; nothing draws from them yet. The shader half runs after CM2
lands (section 7.1). The records are `eo-agents/data/car-lamps.json`, in
CM2's material record shape, read by `eo-agents/src/car_lamps.rs`.

**What the regulation asks of each lamp.** 49 CFR 571.108 (FMVSS 108),
passenger cars under 2032 mm wide, one lighted section. Angles are degrees
from the lamp's axis: L or R, U or D. "Today" is what draws the lamp now.

| Lamp | Today | Table | Colour | At H-V (cd) | Most (cd) | Design (cd) |
| --- | --- | --- | --- | --- | --- | --- |
| Tail | `M_TAIL`, `VehicleTaillamp` | VIII | Red | 2.0 | 18 at H and above | 8 (`TAIL_LAMP_CD`) |
| Stop | `M_BRAKE`, `VehicleBrakeLamp` | IX | Red | 80 | 300 | 100 (`STOP_LAMP_CD`) |
| High-mounted stop | Lit as a tail lamp: the builders give `Lamp_CHMSL` `VehicleTaillamp` | XV | Red | 25 | 160 | 50 |
| Front turn | `M_INDICATOR` | VI-a | Amber | 200; 500 within 100 mm of a low beam | None | 500 |
| Rear turn | `M_INDICATOR` | VII | Amber (or red) | 130 | 750 | 260 |
| Side marker, front / rear | No channel (`MarkerFront`, `MarkerRear` meshes) | X | Amber / red | 0.62 / 0.25 at 45L to 45R, 10U to 10D | None | 1.24 / 0.5 |
| Reverse | `M_REVERSE`, one in each tail lamp | XII, each lamp of two | White | 80 | 300 at H and above | 160 |
| Plate | No material: `AG_CAR_PLATE_LAMP` = 0.025 of the tail lamps | S7.7.13 | White | 8 lx at each station, at most 20:1 | | 16 lx |
| Parking | No channel | XIV | Amber or white | 4.0 | 125 (250 below H) | 8 |
| Daytime running | `M_DRL`, `VehicleDRL` | S7.10.13 | White to yellow | 500 | 3,000 | 700 (`DRL_CD`) |
| Low beam | `M_HEAD`, `VehicleHeadlamp` | XIX-a, LB2M | White | 10,000 to 20,000 at 0.5D-1.5R; 15,000 at 1.5D-2R | 125 above 10U | 20,000 (`LOW_BEAM_PEAK_CD`) |
| High beam | No channel | XVIII, UB2 | White | 40,000 | 75,000 | 50,000 |

Each record carries every test point (with its group and the group sums),
the table's figure and the print page it was checked against. Design
intensities that are not today's constants are estimates, measured in CM6.
Tests (`cargo test --release -p eo-agents car_lamps`) read values back
against the tables, check each group's points against its sum (a misread
number shows), check each design intensity against its table, and check
that every fleet lamp channel and the plate have a record.

**Faults found in today's lamps** (fix in the shader half):

- The high-mounted stop lamp lights with the tail lamps at night and
  does not brighten under braking (`common_parts.py` builds `Lamp_CHMSL`
  with `mats['tail_emit']`; so does `enhance_compact_hatch_cross.py`).
- Two sets of rear-lamp numbers: eo-render `agents.rs` (tail 8 cd, stop
  100 cd, lens 0.0125 m²) and eo-sky `lights.rs` (tail 10 cd, stop 120 cd,
  lens 0.03 m²). One must go.
- The lamps' look is not photometric: `agents-js.json` `hero_lamp` sets
  day and night multipliers per channel (tail 0 by day and 7.5 at night,
  brake 1.8 and 11, indicator 1.9 and 3.2) on top of the emissive colour.
- Every red and amber colour is outside J578 (CM1's finding, now a test:
  `AG_CAR_LED_RED` sits at x 0.629 y 0.334, `AG_CAR_LED_AMBER` at 0.514 /
  0.430).
- No high beam, parking lamp or side-marker channel; the plate's light is
  a share of the tail lamps', not lux on the plate.

**Lamp colours, sourced.** Inside each J578 box, from measured lamps:

| Colour | Target (x, y) | Source |
| --- | --- | --- |
| Red | 0.680, 0.320 (an LED; a filtered incandescent matched to it at 0.678, 0.320) | UMTRI-2000-7 p. 9 |
| Amber | 0.572, 0.427 (an LED; an incandescent amber at 0.573, 0.423) | UMTRI-2000-7 p. 11; a phosphor amber LED's bin 2 centres near 0.570, 0.425 (Lumileds DS58 Table 10) |
| White, LED | 0.33, 0.34 | ams-OSRAM LUW HWQP datasheet p. 5 |
| White, halogen | About 0.428, 0.405 (seven lamps) | UMTRI-2004-37 Fig. 4, read from the graph |

**Where colour goes from the scene to the screen today** (read in the
code at this branch):

1. The scene is lit in linear Rec. 709 into an RGBA16F target, which can
   hold negative values.
2. The camera look (eo-look `tone/camera.rs`) clamps each channel at 0,
   converts Rec. 709 to ACES AP0, runs the ACES 2.0 output transform with
   **Rec. 709 limiting primaries** at 100 nits (`OdtParams::new(100.0,
   &REC709)`), encodes sRGB, and is baked into a 3D table read through a
   per-channel log2 shaper on Rec. 709 values.
3. The window (eo-app `display.rs`): in SDR the first sRGB surface format
   with colour space Auto, which wgpu-hal 30.0.2 on Metal makes
   `kCGColorSpaceSRGB`; in HDR an Rgba16Float surface in
   `ExtendedSrgbLinear`.

So the display receives sRGB-limited colour in every mode, and macOS maps
it onto the panel. This Mac's two external panels report wide gamuts in
their EDID (red primaries at 0.669, 0.327 and 0.685, 0.307), wider than
sRGB, but the frame never asks for more than sRGB.

**What each output gamut can show of each box** (computed by
`car_lamps.rs`, tested; area in CIE xy):

| Output | Red | Amber | White |
| --- | --- | --- | --- |
| sRGB / Rec. 709 | None | None | All |
| Display P3 | 19 % of the box | 48 % | All |
| Rec. 2020 | 57 % | 63 % | All |

sRGB holds no J578 red (its red primary has x + y = 0.97, the box needs
0.98) and no J578 amber (the red-green edge passes under the box). Display
P3's red primary is the red target itself. The amber target is outside P3,
but moved toward D65 onto P3's edge it lands at 0.564, 0.424, still inside
the box; an AlInGaP red of 617 nm (about 0.685, 0.315) lands at 0.671,
0.316, inside too. On sRGB both land outside. (By EDID, the AMZG27F6Q
panel can show 5.5 % of the amber box and the Acer X27 none of it: the
panel, not only the frame, limits what reaches the eye.)

**Design: lawful lamp colour to the screen.**

1. **Lamp colour as a record.** The shader stops carrying `AG_CAR_LED_RED`
   and `AG_CAR_LED_AMBER` as hand-set RGB. eo-render converts each lamp's
   `chromaticity_xy` into linear Rec. 709 with negative parts kept (red:
   1, -0.034, -0.016; amber: 1, 0.206, -0.045) and writes CM2's constants
   from it. Rec. 709 stays the working space: nothing else changes.
2. **No clamp between the lamp and the output transform.** The target is
   already float. Every pass a lamp's light crosses (bloom, temporal
   filters, the camera look's `max(0)` above) keeps negative channels, or
   clamps in AP1 instead. Both targets are positive in AP1 (tested), so
   the look table's shaper indexes AP1 in place of Rec. 709.
3. **A wider output, behind its own switch** (`--display-p3`, proposal):
   SDR asks the window for `SurfaceColorSpace::DisplayP3` (wgpu supports
   it on Metal), the output transform limits to P3 primaries
   (`OdtParams::new(peak, &P3_D65)`) and encodes P3; HDR keeps
   `ExtendedSrgbLinear` and limits to P3. Captures carry a P3 tag so the
   evidence shows what the screen showed.
4. **Two tests of "inside J578".** Scene-referred, on every display: each
   lamp's emitted colour lies in its box (the record test, and an emitted
   pixel read back from the HDR target). Display-referred, with P3 output
   only: the output pixel, read as P3, lies in its box. On sRGB output a
   lawful red or amber cannot be shown, and the plan says so instead of
   claiming it.
5. **Owner decision.** P3 output widens the limit for every pixel (sky,
   leaves, paint), not just lamps. It is a whole-frame look change and goes
   through the visual gate like any other.

**From candela to the engine's light.** A lamp seen from direction θ has
luminance L(θ) = I(θ) / A(θ): its intensity over its lit area projected
toward the viewer (cd/m²). The engine's radiance is L times the units per
lux in force: by day `1 / eo_sky::photometry::lux_per_unit()` (14,887 lux
a unit on this branch, measured by eo-sky's test), at night the emitters'
own rig, `night::lamp_units_per_lux()` (measured: 799 times the day's units
by day, 1,599 times at night). `sky.rs` already blends the two as the
lamps come on.

| Lamp | Design (cd) | Lit area (m²) | L (cd/m²) | Day units | Night units |
| --- | --- | --- | --- | --- | --- |
| Tail | 8 | 0.0125 | 640 | 0.043 | 69 |
| Stop | 100 | 0.0125 | 8,000 | 0.54 | 859 |
| High-mounted stop | 50 | 0.0029 (the law's least) | 17,200 | 1.16 | 1,850 |
| Daytime running | 700 | 0.006 | 116,700 | 7.8 | 12,500 |
| Low beam | 20,000 | 0.004 (estimate, a 70 mm projector lens) | 5,000,000 | 336 | 537,000 |

The lit areas are estimates today (one figure for every car). The shader
half measures each body's lamp areas from its mesh at load (the emissive
triangles' area projected along the lamp's axis), so a slim light guide
and a large tail lamp of the same intensity differ in brightness as they
do on the street.

The angular shape comes from the table: the lamp's intensity at (h, v)
is its table's minimum there, interpolated between test points, scaled
so H-V equals the design intensity. Scaled minimums meet every minimum by
construction; a test checks every point against its maximum. Past the
table's last points the existing floor (`REAR_LAMP_FLOOR`) stays. This
replaces `hero_lamp`'s day and night multipliers.

**Lamps lighting the road.** The light list already carries the low beams
and, as kind 8, the rear lamps, in candela times the vehicle scale
(`agents_lamps.wgsl`; `sky.rs` `veh_k`). For scale, from LB2M's own
numbers (derived): a low beam 0.65 m up gives about 24 lux on a surface
facing it 25 m ahead, but only about 0.6 lux on the road there (1.5 degrees
of grazing light), and about 6 lux on the road at 10 m (an estimate of
10,000 cd at 3.7D). The engine plan's contract 7 (one emitter registry:
kind, place, photometry, colour, schedule, source; LI7) is not built (no
code names it). Until it is, CM6 feeds the light list from `car-lamps.json`
directly: kind, mount point and axis from the body, photometry from the
record, colour from `chromaticity_xy`, schedule from the car's state
(lamps on, braking, turning, reversing). When LI7 lands, these become its
first car rows unchanged.

**Yellowed covers** (section 5.3): the cover's tint and light through
come from the age record by the car's model year (CM3's car state); haze
spreads the low beam's cut-off, as AAA saw. The blue-only tint is an
estimate until photographs confirm it.
### 6.3 CM9: stickers and marks

Built before the shader (branch `vehicles/car-materials-cm9`); no shader
or game pixel changes yet.

- **Facts, with sources.** California plates are 12 x 6 in with two
  stickers on the rear plate, month upper left and year upper right; the
  year colour rotates blue, yellow, red, green, orange (CHP HPM 82.5 ch. 2,
  Feb 2023, sections 6 and 7; DMV VR manual 10.050). Measured on
  Wikimedia Commons plate photographs: the year sticker 1.72 x 0.95 in,
  centred at 0.878, 0.817 of the plate (u across as read, v up); the month
  sticker 1.70 x 1.00 in at 0.111, 0.851; the year colours as
  photographed (2018 orange through 2026 red), which confirm the rotation
  from a blue 2024. SF residential permits went on the left rear bumper or
  the lower left rear window (SFMTA) and became virtual on 2022-04-01, so
  any still on a car is a relic at least that old. Clean-air decals came
  in sets of four (rear quarters behind the wheel wells, front bumper
  sides; 13 CCR 156.00) and ended on 2025-09-30 (CARB). Toll tags sit
  above or right of the mirror (Bay Area FasTrak). SF taxis show their
  number in 4 in numerals under the front door windows and on the trunk,
  San Francisco Taxicab in 2 in letters on the rear quarters and trunk, and
  their scheme's name on the doors (Transportation Code 1113(c), 2009
  text). Carriers show USDOT and a number on both sides, legible at 50 ft
  (49 CFR 390.21). Cut vinyl lasts 6 years on a vertical face, metallic
  4, brilliant blue 3 (ORACAL 651 data sheet, 05/2026). Sources and
  downloads: `~/Code/earth/car-materials-evidence/downloads/cm9-stickers/SOURCES.md`.
- **Records.** `native/eo-agents/data/car-decals.json`, CM2's shape
  (`eo_assets::material_record`, set `car-decals`, 13 records under
  `car/decal/` and `car/livery/`, master `decal`): sizes, places, colours,
  shares and ageing. 26 of 81 values are cited, measured or derived; the
  other 55 are `estimate, measured in CM9`, owed street photographs (sizes
  of the permit, tag, cling, clean-air decals; every share; the fade and
  lift rates). Nothing in `car-finishes.json` changes (CM2 owns it).
- **Art.** Original vector art per sticker at its real size
  (`scripts/assets/car-decals/make_art.py` writes 47 SVGs from the records,
  lettering in its own stroke font, `glyphs.py`): no state name, seal,
  agency or company mark, no real plate, serial or permit number; invented
  words; telephone numbers from 555-0100..0199. `build_atlas.py` draws
  them with its own exact-coverage rasteriser into a 4096 x 4096 sRGB
  albedo atlas (colours as photographed times the film record's albedo
  scale; liveries white, tinted per car) and an aux atlas (R ink, G edge
  band 0 to 3 mm, B fade class, A coverage), each cell on a 16-texel grid
  with a 16-texel bled gutter (mip-safe to 16 x 16). No image generator
  was used. The atlas is off-repo like CM8's masks: `external/car-decals/`
  or `EO_CAR_DECALS_ROOT`, the store by SHA-256, `--push`/`--fetch`/`--check`,
  pinned by `car-decals-atlas.json` with provenance.
- **Age.** `decals::Ageing::wear(years, exposure, fast)`: chroma falls
  exponentially to the record's share at the ink's life (vertical 6 years,
  blue inks 3, a flat face half, inside the windscreen four times), and
  the edge band lifts only past the life. It takes a plain number of years
  today; CM3's car state (model year, months since registration) feeds it
  later. A renewed year sticker goes over last year's (the record's
  `stack_keep`, `stack_offset`).
- **Places.** Plate stickers use the plate's own coordinates (vehicles.rs
  gives every plate them under `--car-materials`). Everything else uses
  per-body frames (`car-decal-frames.json`, `frames.py`): origin on the
  surface, across, up and outward normal in body space, for the rear plate,
  rear window lower left, windscreen top and driver's top corner, bumpers,
  rear quarters, doors, trunk and van sides, on all 31 fleet-v3 and fleet-v4
  bodies. `rear_window_left` is missing on 8 bodies whose rear pane a level
  ray does not meet (coupes, vans, box truck, patrol sedan): the permit
  goes to the bumper there. A few bumper frames land on lamps or chrome;
  `decals::PLACES` names the surface each sticker needs and skips the rest.

Shader work list, after CM2's records land (behind `--car-decals`, on in
the play look since 2026-12-25; off is pixel-equal):

1. Declare the records' constants in `agents_draw.wgsl` from
   `car-decals.json` (`AG_CAR_DECAL_ROUGH`, `_LIFE`, `_LIFE_BLUE`,
   `_CHROMA_AT_LIFE`, `_LIFT_RATE`, `_FLAT_LIFE`, `_GLASS_LIFE`,
   `_YEAR_RECT`, `_MONTH_RECT`) the way CM2 generates its own.
2. Bind the two atlas textures (mipmapped, sRGB and linear) with the cell
   table (one `vec4` rectangle per cell, under 64 cells) in the agents' bind
   group, beside CM8's masks; a body draws no sticker when
   `decals::atlas_state` says not fetched.
3. Per car: from its seed and the records' shares, pick its stickers
   (year and month from CM3's months since registration, age from its model
   year), at most 6 frames, packed into the model's spare words.
4. Plate: replace `ag_car_plate`'s hash-coloured year box
   (`agents_draw.wgsl:2307`, u 0.8..0.93, v 0.74..0.92) with the atlas cells
   at `AG_CAR_DECAL_YEAR_RECT` and `_MONTH_RECT`, last year's beneath.
5. Panels and glass: object-space projection. For a fragment of the frame's
   surface within the frame's box (half width, half height, 3 cm deep),
   uv = (d . across / w + 0.5, d . up / h + 0.5) from the body-space
   position, faded out where the surface normal turns more than 60 degrees
   from the frame's, so the card follows the panel's curve and stops at its
   edges. Needs a body-space position varying if the vertex stage does not
   pass one.
6. Blend onto the surface before lighting: base colour by the albedo's
   coverage, roughness to `AG_CAR_DECAL_ROUGH`, the clear coat off under
   film; on glass the film is opaque where covered. No discard and no cut-out,
   so the depth pass and `ag_holes` stay as they are; a sticker that ever
   needs a hole adds it to `ag_holes` too. Cabin-side art (toll tag,
   reminder) is read mirrored through the glass, under its tint.
7. Age: chroma toward the luminance by `Wear.chroma`; past the life, the
   aux edge band below `Wear.lift` turns rough and pale (a lifting edge).
8. Distance: plate and glass stickers stop past the 60 m tier (a 44 mm
   sticker is under a pixel there at 1080p), liveries at 160 m.
9. Proof: matched play-look captures with and without `--car-decals` at 1,
   5 and 15 m beside the real photographs, and the cost within CM3 to CM9's
   0.3 ms line.

Blender preview (offline, `scripts/assets/car-decals/preview_blender.py`,
Blender 4.5.3, Cycles, sedan, compact SUV and delivery van at 1, 5 and
15 m in sun, beside Commons photographs; renders in
`~/Code/earth/car-materials-evidence/cm9/preview/`). What is wrong:
the plate in the GLB is blank, so the stickers sit on an empty plate (the
game draws the plate's characters); the first render's month letters were
thinner, smaller and paler than the 2025 Commons NOV sticker's, so they now
follow its measure (cap 0.59 of the sticker's height, stems 0.24 of the
cap, ink `#4070B2` from a stem's core) and the year digits are heavier; the
year sticker still shows two digits where the real one has four and a
serial (no real serials, by decision 5), and the stacked older sticker
shows at its edge as in that photograph; the plate
frame band's lower words sit partly under the sedan's modelled frame lip;
the clean-air decal and bumper sticker frames are estimates, and the bumper
sticker sits tilted where the compact SUV's bumper curves; nothing is dirty or worn
at 0.1 years, and lift is not shown; at 15 m only the van's lettering
reads, as in the photographs. Sizes and places on the plate match the
photographs.
### 6.4 CM2: the finish records (built)

- **The shape** is the material library's (engine plan contract 6: owner
  eo-assets, built by SU1): `native/eo-assets/src/material_record.rs`,
  schema `eo-material-records/1`. SU1 has no record on main or any branch
  (only eo-render `surface_ranges.rs`, its class validator), so CM2
  defined it for SU1 to adopt: a record is an id, a master, an optional
  SU1 class (`surface_ranges::PBR_CLASSES`), a source, and three groups of
  parameters, `params`, `wet` and `age` (SU5's "wets, ages"). A parameter
  is a bare value or one with bounds, unit, the shader constant it sets
  (`wgsl`), source and note; a value is a number, a vector or an sRGB
  `#RRGGBB`. Every parameter answers to a source, its own or its
  record's: a citation, `measured: ...`, `derived: ...`, or
  `estimate, measured in CM<n>`. Unsourced values, values outside their
  bounds, duplicate ids and a constant set twice are refused.
- **The cars' set**: `native/eo-agents/data/car-finishes.json`, read
  through `eo_data::tables` (eo-builtin carries the binaries' copy).
  `car/finish/<name>` holds the reference library's 164 instances and
  `car/finish-extra/<name>` the five extras: colour, roughness,
  metalness and one detail parameter by master (a paint's `finish`; glass
  and tint `absorption`; rotor `rings`; opaque `grain`; textile `weave`;
  emissive and additive `gain`; decal `coverage`; masked `open_area`).
  `car/master/<paint|glass|emissive|rotor>` and `car/look/<topic>` (Muni
  livery, lamp cover, bus sign, tyre, caliper, cabin, plate, badge,
  imperfections, shading) hold the 94 look constants of agents_draw.wgsl
  and car_wgsl's running lamp (two numbers). Every value is today's; each is sourced or
  `estimate, measured in CM<n>` for the step that measures it (paint CM4,
  glass and cabin CM5, lamps CM6, wheels CM7, grime CM3). The plate's
  three colours are CM2's own estimates, not yet measured (CM9 measured
  the stickers, not the sheeting): each record's note says what
  measurement settles it.
- **Roles to records.** eo-agents `automotive/records.rs` loads the set
  (`current`, `reload`); `automotive.rs` `SLOTS` maps each of the 63 roles
  to its default finish, and a role whose finish has no record is refused
  by name. The compiled tables are gone; the bound GPU rows are
  byte-identical (6,727 rows, one digest, test pinned). The cook cache key
  holds the instances as read, so an edited value re-cooks the library.
- **Look constants stay compile-time** (not a uniform-buffer material
  table, as this section first said). CM1 found Metal's compile sensitive
  to the code's shape, so literals moved into a buffer would likely not
  be pixel-equal (not tried), and the shared engine's text A/B would lose
  those lines. agents_draw.wgsl keeps each declaration with today's value;
  eo-render `car_records.rs` rewrites a constant's literal from its record
  when the cars' shader is assembled, only where the two differ (as the
  f32 naga reads). With today's records the assembled sources are
  byte-identical. A step that changes a value edits the record (behind its
  switch); a step that adds a constant declares it in the shader and names
  it in a record (`wgsl`). A car look constant with no record fails a
  test.
- **Other car record sets.** CM6's `car-lamps.json` (13 `AG_CAR_*_CD`
  and plate-lamp constants) and CM9's `car-decals.json` (9
  `AG_CAR_DECAL_*` constants) are sets of the same shape. Each joins the
  rewriter by one line in eo-agents `records::SHADER_SETS` (its file name
  and its text, e.g. `automotive::decals::CAR_DECALS`); the live preview
  takes it once reload.rs lists the same name. A finishes constant must be
  declared in agents_draw.wgsl; another set's constant that the shader
  does not declare yet is left for that step's shader pass, and one it
  declares is set from the record; no constant may be named by two sets
  (eo-render test `car_records_take_the_other_car_record_sets`). The three
  files name 116 constants with none twice (read 2026-12-16 from
  `vehicles/car-materials` and `vehicles/car-materials-cm6`).
- **Live.** The records are the live preview's module
  `car-finishes.json`: `earth_watch` on
  `native/eo-agents/data/car-finishes.json` rebuilds the agents' preview
  pipelines with the edited look constants (eo-render test
  `car_records_follow_the_watched_text_in_a_preview`; not yet run in the
  shared engine, which needs the Rust joined). An edited instance (a
  finish's colour or roughness) applies at the next launch (the cook key);
  rewriting the GPU rows live needs each row's pre-bind material and slot,
  which the cooked library does not keep (decision 10).
- **Blender.** `scripts/assets/enhance-vehicles/car_records.py` gives the
  Principled inputs that draw a slot as `Bindings::bind` does. A build
  that calls `car_records.install(common_parts)` first has
  `common_parts.ensure_vehicle_material` take them in place of its own
  numbers (29 of the 31 calibrated materials change; VehicleVoid and
  VehiclePlate have no slot). It is opt-in: the fleet's provenance pins
  `common_parts.py`'s bytes (eo-agents `tests/fleet_v4.rs`), and the first
  version edited that file, which broke that test from the CM2 merge until
  2026-12-17. Adopting it in a fleet rebuild makes new models: the owner's call. Paint keeps the caller's colour with the
  paint master's coat roughness (0.04, was 0.025); dielectrics reflect 4 %
  (Specular IOR Level 0.5, was 0.85-0.90 on glass and lenses); no coat but
  the paint's. The shipped GLBs are not re-exported.
- **Where car code lives.** Finish data in eo-agents (`data/` and
  `automotive/`), the record shape in eo-assets, the shader's use of it in
  eo-render `car_records.rs`; shader code stays in agents_draw.wgsl and
  look_light.wgsl.
### 6.5 CM3: the imperfections layer (built up to the shader)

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
| **CM3** Age and dirt | One imperfections layer; car state from model year and wash; the missing tells of section 5.3. Stage 1 (records, car state, textures, offline preview) is built; stage 2 is the shader (section 6.5) | `--car-wear` | Large | CM2 for stage 2; registration data (decision 8, answered by the downloads approval) | Matched captures beside photographs at 5, 15 and 40 m; the old grime paths removed once the new layer matches or beats them |
| **CM4** Paint | Flake glints from every light (sky, probes, street lamps); orange peel as a normal ripple near the camera; flake layer in place of mixed metalness; a coat normal; sourced colour shares | `--car-paint-master` | Large | CM2, SU1 | Paint brightness and colour inside the photographs' measured range; sparkle under street lamps in the night card; a moving clip with no shimmer |
| **CM5** Glass | Light-through by window position; privacy glass by body type; window dirt and water spots | `--car-glass-master` | Large | CM2 | Glass darkness matches photographs by position; the cabin reads through clean front glass at 5 m |
| **CM6** Lamps (VH13) | Photometry from FMVSS 108; tail and indicator colours inside J578; yellowed covers with age; `--car-lamps` and `--car-wet` on in play | `--car-lamp-master` | Large | CM1, CM2; LI7 for the registry (section 7.1 feeds the light list until then) | Lamps light the road at night; no body glow; colours inside J578 |
| **CM7** Wheels | Tread normal map; rotor and caliper records; tyre bloom | `--car-wheel-master` | Large | CM2 | Wheels match photographs at 5 m |
| **CM8** Fleet maps | Baked 4K ambient occlusion, cavity and wear masks per fleet body; re-export through the builders; the registration check requires them | None: assets | Assets, then large when the shader reads them | CM2 | Every fleet body passes the check with maps; dirt follows panel shape in captures |
| **CM9** Stickers and marks | Parking permit and registration stickers, fleet liveries, projected on the panel's curve; generic marks only. Records, art, atlas and per-body frames built; the shader half follows CM2 ([6.3](#63-cm9-stickers-and-marks)) | `--car-decals` | Medium | CM2 | Stickers sit on the glass and panels at the right size |
| **CM11** Crash marks (section 11) | A per-car damage record written by the contact step; scuffs and paint transfer, dents, broken lamps and glass drawn from it; collision shapes unchanged | `--car-damage` | Large | CM3, CM5, CM6; decision 9 | The crash fixture of section 11.4 matches photographs of real damage at each speed |
| **CM10** Defaults | The gate's review; the kept steps on in the play look | Each step's switch | Large | The gate | The owner keeps each one after playing it |

Order (proposal): CM0, CM1, CM2, then CM6 and CM3 (night glow and
too-clean cars are visible on every street), then CM4, CM5, CM7, CM8, CM9,
CM11 if decision 9 says yes, and CM10 last. CM8's bake can run beside CM1
to CM3: it changes assets, not shaders.

### 7.1 CM6: the shader work, in order (after CM2 lands)

The data and design half is done (section 6.2). Each item below is behind
`--car-lamp-master` (off by default; off draws as before), with its own
proof, in this order:

1. **Read the table at run time.** `car_lamps` reads `car-lamps.json`
   through `eo_data::tables` with a copy in `eo-builtin` (the same path as
   CM2's `car-finishes.json`); CM2's eo-render step writes the
   `AG_CAR_*_CD`, `AG_CAR_REAR_LENS_M2` and `AG_CAR_PLATE_LX` constants
   from it once `agents_draw.wgsl` declares them. Proof: pixel-equal with
   the switch off; the record test.
2. **One set of rear-lamp numbers.** Retire eo-sky `lights.rs`'s rear
   constants or eo-render's (section 6.2), the survivor reading the
   record. Proof: the light-list test; a night capture pair.
3. **Lamp colour from chromaticity.** `led_red` and `led_amber` in CM2's
   `car/master/emissive` become derived from the stop and turn records'
   `chromaticity_xy` (linear Rec. 709, negatives kept). Proof: CM1's
   `#[ignore]`d J578 test un-ignored and passing on the emitted HDR value.
4. **No clamp on the way out.** The camera look's `max(0)` moves to AP1;
   the look table's shaper indexes AP1; bloom and the temporal filters are
   checked for clamps a lamp's light crosses. Proof: pixel-equal on scenes
   with no out-of-gamut light (every card without lamps), and the lamp
   pixel's chromaticity read back from the HDR target inside J578.
5. **Display P3 output** (`--display-p3`, owner decision): window colour
   space, output transform limits, capture tag. Proof: a red and an amber
   lamp's output pixels inside J578 read as P3; the gate on the whole
   frame.
6. **Photometric intensity and shape.** Intensity at (h, v) from the
   table's minimums scaled to the design intensity (section 6.2), in place
   of `hero_lamp`'s multipliers; luminance = intensity / the lamp's lit
   area, measured per body from its mesh. Proof: a unit test sampling the
   shader's function at every test point against the table; night card
   captures beside the approved night photographs (owner decision 2).
7. **The missing channels.** The high-mounted stop lamp on the stop
   channel (the builders' `Lamp_CHMSL` material, re-exported through the
   registration check), and high beam, parking and side-marker channels
   where the bodies have them. Proof: braking and night captures.
8. **The plate in lux.** The plate lamp lights the plate at `design_lx`
   (8 lx at least, at most 20:1), not as a share of the tail lamps.
9. **Road light from every lamp.** The light list takes each car's lamps
   from the records (kind, mount, axis, photometry, colour, schedule),
   shaped to become LI7's registry rows. Proof: the road under a car at
   night against the derived illuminance; the bench (lights per frame).
10. **Yellowed covers.** The headlamp cover's tint and light through from
    the age record by model year, with CM3's car state; haze widens the
    low beam's cut-off. Proof: matched captures beside photographs of old
    covers.
11. **`--car-lamps` and `--car-wet` on in play** (the CM6 row's original
    ask), after the gate.

### 7.2 CM7 shader work (after CM2)

CM7's asset half is built (section 12): three tyre types' 4K tread and
sidewall maps, every fleet tyre measured, and the wheels' records in
`native/eo-agents/data/car-wheels.json` (CM2's record shape; constants
`AG_CM7_*`). The shader half, behind `--car-wheel-master` (off: pixel-equal
to today), is:

1. **Bind the maps.** One `texture_2d_array` for each of the four maps
   (tread normal, tread height/occlusion, sidewall normal, sidewall
   height/occlusion), three layers (passenger, light truck, bus and truck).
   Upload from mip 2 (1024 x 1024) down: at 0.5 m on a 4K screen a pixel
   covers about 0.27 mm of tyre and a 1024 texel 0.2 mm, so the top two mips
   are never sampled in play; the 4096 files stay the source for offline
   renders. Normals as BC5 (x, y; z rebuilt), the other maps as BC7: 12
   layers x 1.33 MB with mips, about 16 MB. The cook converts them; the
   registration check (`automotive/treads.rs`) already proves the files.
2. **Per-tyre table.** The cook writes, for each body, level and tyre, from
   `vehicle-treads.json`: the type layer, `tread_face`, the band, the outer,
   bead and two shoulder radii, `tread_tiles` and up to six knots, into a
   storage buffer indexed by the instance's body and level. No GLB changes:
   no shipped tyre has usable UVs (fleet-v3 and fleet-v4 have none; the two
   studio hatches have UV0, but their tread faces are off), so every tyre
   uses the cylindrical projection below.
3. **Projection** (in `case 3u` of `agents_draw.wgsl`, in the wheel frame it
   already builds: `q` from the pivot with steer undone, `tw` the spin
   angle). Tread face (not `side`, inside the band, `rr` at the shoulder or
   above): column = the knots' inverse of `q.x * sign(piv.x)` (mm), row =
   `fract(tw * tread_tiles / 2pi)`. Sidewall (`side`, between bead and
   shoulder): column = `fract(-tw / pi)` outboard and `fract(tw / pi)`
   inboard (the size code reads left to right on both), row = (shoulder -
   r) / (shoulder - bead). Tangent frame: tread x across the tyre, y around
   it, z radial; sidewall x around the tyre, y radial out, z axial out.
4. **Shade.** The normal map tilts `nb` (strength 1); occlusion (G) scales
   the diffuse and specular of the rubber; the void mask (B) on the tread
   adds no colour of its own (it gates wet water in grooves, CM3).
   `ag_car_glyph`'s procedural lettering gives way to the sidewall's
   lettering mask (B) when the switch is on.
5. **Which level drops them.** LOD0 (to 22 m): both maps, normals fading
   to none between 15 and 22 m. LOD1 (to 60 m): occlusion only, from mip
   4 and below (a 200 mm tile covers about 9 pixels at 22 m in 1080p), no
   normals. LOD2 and the box: none (the tyre is a few pixels).
6. **Wear and wear bars.** CM3's car state gives tread left (mm). The
   height map is cut to it: `h' = min(h, left / new_depth)`, flattening the
   land into the grooves; the bars (A) rise to `AG_CM7_TWI_MM` on
   `AG_CM7_TWI_COUNT` tiles a turn (every `tread_tiles / 6`th tile). At
   1.6 mm left the bars meet the land.
7. **Bloom.** The sidewall's albedo moves from `AG_CM7_RUBBER_NEW` to
   `AG_CM7_TYRE_BLOOM` with CM3's age; the tread's contact band stays new
   (the road wears bloom off).
8. **Brakes.** `car/brake/<class>` (each body's in the list) holds sourced
   rotor and caliper sizes. The fleet's discs are modelled (fleet-v4 sedan:
   400 mm front, a midsize car's is 305 mm), so the shader cannot fix their
   size: rebuilding the discs is an asset change for the owner to approve
   (section 9). The shader reads the records' finish only. It extends the
   procedural 4K rotor and caliper textures already on main
   (`native/eo-render/src/agents/rotor.rs`, `caliper.rs`) and their branch
   in `ag_wheel_finish`; it does not redraw them. Their numbers are
   `car/brake/rotor-texture` and `car/brake/caliper-texture`, each with
   today's value in its note. Behind `--car-wheel-master` the measured ones
   replace today's: the swept track starts at 0.57 of the disc radius at
   the front and 0.653 at the rear (`AG_CM7_ROTOR_TRACK_IN`; today 0.514 for
   every disc), rust is 0.181, 0.057, 0.017 at roughness 1.0
   (`AG_CM7_ROTOR_RUST`, `AG_CM7_ROTOR_RUST_ROUGH`; today 0.125, 0.056,
   0.024 and only 0.21 of stain added), and iron's F0 is
   `AG_CM7_ROTOR_IRON`. The bake keeps the swept ring clean (a driven car);
   a parked-and-wet input rusts it like the hat (`AG_CM7_ROTOR_PARKED_WET`)
   until the first stops. Floating calipers, most of the fleet, are plated
   cast iron, not enamel: a second caliper finish beside the enamel, which
   stays for fixed aluminium calipers.
9. **Proof.** Pixel-equal with the switch off; the contact sheet's views
   matched in game at 1, 5 and 15 m beside approved tyre photographs; a
   bench of the tyre branch (two extra samples a tyre pixel at LOD0).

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
- **Where the cars' time goes** (the FPS session, 2026-12-16 and 17):
  - The cost is hidden layers, not paint shading. A `discard` anywhere in the opaque
    agents' shader makes Apple's GPU shade every layer of a car, including the layers
    hidden behind the body.
  - The engine lab toggle `agent_solid=2` (a depth pre-pass, byte-identical by day, off
    by default; job `solid2-225805-ae8b`) took GPU ms at High, 1080p, from 28.11 to
    22.55 at `kit_street` and from 25.26 to 20.81 at `sidewalk_walk`.
  - The rule for new holes: no mid-shader `discard`. Set `ag_hole = true`; `ag_shade` and
    `ag_shade_bore` discard once, at the end; each hole's condition also goes into
    `ag_holes`, or the depth pre-pass closes it. Mid-shader discards left black, alpha-0
    pixels in holes: 17,183 in one close-up, against 0 with the discard at the end.
  - So a step's cost is read with `agent_solid` both off and on once it ships, and no
    step adds a hole it can blend instead.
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
  - The coordinator's reading for CM9 (2026-12-16), which the owner can
    override: a taxi's or carrier's number is drawn from invented digits,
    seeded per car, only on invented companies, and copies no real
    vehicle's identity, so it counts as no real number. The taxi's "San
    Francisco Taxicab" words stay, since the Transportation Code requires
    them and they are generic text, not a mark. The taxi scheme's name is
    invented ("Kestrel Cab") and echoes none on SFMTA's taxi company list.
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
   - **9a. The no-damage speed b0** (section 11.3), raised by CM11.
     - Keep 2.5 mph from the bumper rule (now): every hit over 4 km/h
       dents, and slow dents run deep.
     - Or take the two-speed pairs' median, 6.3 m/s: hits under about
       23 km/h leave no dent, which needs CM3's scuffs to show them.
     - Or fit b0 per class from the pairs, where a class has enough.

     Recommended: the pairs' median once CM3's scuffs draw the slow hits.
     Until then, keep the rule, so a slow hit still shows.
   - **9b. Cage size** (section 11.4). The cages hold 571 to 1,436 points,
     more than the plan's "a few hundred", because a hull-only cage let
     the parts behind a panel show through a dent. A finer inside grid
     (0.2 m, 1,143 points on the sedan) looked slightly better in the
     evidence sheet but was not kept.
10. **Live finish edits** (CM2). Look constants reload while the game runs
    (section 6.4); an edited finish (a role's colour, roughness) applies
    at the next launch. Rewriting the GPU rows live needs the cook to keep
    each row's pre-bind material and slot (a cook-format change).
    Recommended: build it with the first editor panel that edits finishes;
    next launch until then.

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
- **The fitted table (CM11, 2026-12-16).** `scripts/assets/enhance-vehicles/fit_crush.py`
  pulled the database's NCAP full-frontal rigid-barrier tests (model years
  2012 to 2025). It kept 357 tests with a plausible six-point profile:
  tests whose maximum crush disagrees with the measured shortening of the
  car are dropped. The table is `native/eo-player/data/crush-stiffness.json`
  (every row lists its test ids; the raw pulls stay in the evidence
  folder). Method:
  - Per test, b1 comes from the six-point energy (the CRASH3 integral) at
    b0.
  - Per class, the median b1 and the median mass per crush width give A
    and B as one pair.
  - The cap is the deepest static crush measured in the class.

  The rows below are at each class's test mass. `Crush::for_model` scales
  them to the fleet body's own mass.

  | Class | Tests | A (kN/m) | B (MN/m²) | Cap (m) | Median crush (m) |
  | --- | --- | --- | --- | --- | --- |
  | sedan | 96 | 49.1 | 1.534 | 0.738 | 0.488 |
  | hatchback | 28 | 50.5 | 1.698 | 0.655 | 0.445 |
  | coupe | 16 | 41.9 | 1.298 | 0.740 | 0.478 |
  | wagon | 4 | 40.4 | 1.180 | 0.555 | 0.500 |
  | minivan | 4 | 62.9 | 1.877 | 0.546 | 0.499 |
  | pickup (light duty) | 35 | 49.7 | 1.262 | 0.796 | 0.564 |
  | van | 3 | 69.5 | 2.100 | 0.542 | 0.465 |
  | compact SUV | 85 | 52.4 | 1.686 | 0.627 | 0.460 |
  | mid SUV | 62 | 57.4 | 1.729 | 0.685 | 0.483 |
  | full-size SUV | 24 | 68.5 | 1.982 | 0.976 | 0.518 |
  | mid-engine coupe | estimate | 43.6 | 1.352 | 0.740 | - |
  | box truck | estimate | 109.9 | 3.323 | 0.542 | - |
  | city bus | estimate | 437.0 | 29.17 | 0.542 | - |

  The three estimates have no frontal barrier test in the database:
  - mid-engine coupe: the coupe row at its own mass;
  - box truck: the van row at its own mass;
  - city bus: a slope from NHTSA test 3161, with the van's cap.

  Fed back the class's own tests at 56.3 km/h, the table lands inside the
  class's measured 10th to 90th percentile crush; the median predicted
  over measured crush is 0.94 to 1.13 per class.
- **b0 is taken from the bumper rule, and it over-predicts slow crush.**
  b0 is the speed with no permanent crush: 2.5 mph (1.118 m/s), from 49 CFR
  581.5. The table has a check, `two_speed_check`, built from 27 pairs of
  one model tested at two barrier speeds:
  - Fitted on their own, the pairs give a median b0 of 6.27 m/s (10th to
    90th percentile 2.64 to 9.29).
  - With this table's b0, the high-speed test predicts the low-speed test's
    crush at a median 1.36 times what was measured (1.07 to 2.53).

  So the table dents low-speed hits deeper than the pair tests show. It
  also marks every hit over 4 km/h, where the pairs would leave hits under
  about 23 km/h unmarked. This is decision 9a (section 9).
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
- **Built (CM11's data, cage and maths half, 2026-12-16).** These parts
  are built; the drawing is not.
  - **The maths** is `native/eo-player/src/crash_marks.rs`: pure f64 with
    15 unit tests.
    - The contact step feeds each tick's `Contact` (point and direction
      in the body's GLB frame, the energy this body absorbed, the engaged
      width) to the car's `CrashMarks`.
    - `energy_shares` splits a pair's lost energy as equal force does.
    - Contacts within `SETTLE_S` (1 s) and one width of each other are
      one hit.
    - `settle` closes a hit once. Under `w A^2 / (2 B)` (a barrier hit at
      b0) it leaves nothing and no state, so kerbs, nudges and slow pushes
      never add up. Over it, it becomes one `Dent`: depth from Campbell,
      capped; footprint radius from the class's edge ratio; crush zone the
      class's deepest measured crush.
    - `cage_offsets(rest, dents)` moves the cage. It pushes the body's
      face near the hit back by the depth, with a biweight falloff across
      the footprint, and shortens the crush zone behind the face evenly.
      Points only move inward, and the deepest dent wins, so the same hit
      twice changes nothing.
    - `Crush::for_model` gives every fleet model its class's row at its
      own mass.
  - **The cages** are built by `scripts/assets/enhance-vehicles/build_cages.py`
    (Blender 4.5.3, headless; `bake_cages.py`) from each body's
    finest GLB:
    - points spread at least 0.2 m apart over the convex hull (wheels,
      mirrors, antennae and spotlights left out);
    - a 0.3 m grid inside the hull, which keeps a dented panel from
      passing the parts behind it;
    - 571 to 1,436 points per body (decision 9b).
    - For every level of detail, each vertex is weighted to its nearest 8
      points by modified Shepard inverse distance, power 4 (Franke and
      Nielson). Weights are unorm16 summing to exactly 65535; a vertex at
      or under a `Wheel_*` node has all-zero weights (rigid).
    - Storage is off-repo, like CM8's masks: `external/vehicle-cages/`
      (or `EO_VEHICLE_CAGES_ROOT`), 45 files, 73.9 MB in the asset store,
      pinned by `native/eo-agents/data/vehicle-cages.json` with
      provenance.
    - Registration (`native/eo-agents/src/automotive/cages.rs`) refuses
      wrong files and draws a car whose cages are not fetched undented,
      with a note.
  - **Proven**:
    - Every level's weights sum to one per vertex.
    - A still cage moves no vertex, and a cage moved as one moves every
      vertex but the wheels by exactly that much.
    - A 0.2 m dent at the front left corner moves no vertex a metre or
      more away, in the rear half or on a wheel, on all 15 bodies.
    - The bake reproduces byte for byte.
    - The evidence sheet (`~/Code/earth/car-materials-evidence/cm11/sheet/`,
      Workbench renders, not the game) shows a front-corner hit at 4, 15
      and 50 km/h on every body: about 2 cm, about 0.2 m and the class's
      cap (sedan 0.72 m).
  - **Known limits**:
    - At 50 km/h some inner parts still show through the crushed corner.
    - Panels next to a wheel can pass through it, because wheels are
      rigid.
    - The hit's frame is the GLB's (+Y up, +Z forward); the contact step
      must move its contact into that frame.
- **Drawing work list** (waits for CM3, CM5 and CM6):
  1. **Cook-order mapping.** The cage files list vertices by node index,
     every mesh node of the scene. The vehicle cook walks the node tree
     depth first, skips `shadow-proxy` nodes and may filter panels
     (`--car-panels`). At cook time:
     - map each `(node, primitive)` row of the cage file to the cooked
       vertex range;
     - write a per-vertex cage stream in cook order, or none for a body
       without cages.
     Test: every cooked vertex finds its row, and the stream is empty when
     the cages are not fetched.
  2. **A compact weight stream.** Eight u32 words a vertex is 4.5 MB for
     the sedan's LOD0. Options:
     - keep the 4 largest weights, renormalised to 65535 (8 bytes a
       vertex), and measure the change on the evidence dents against all
       8 (target: under 1 mm);
     - or keep 8 for LOD0 and 4 for LOD1 and LOD2.
  3. **Per-car offsets.** A car with dents gets a slot in a storage
     buffer of cage offsets (P x 3 f32, at most 1,436 points: 17 KB). It
     is filled from `cage_offsets` when a dent settles, and found by car id
     through the damage record's side list (`GpuAgent` stays 64 bytes).
     An undented car reads no slot and does no extra work: the shader
     branches on a slot of none.
  4. **The vertex shader.** It adds `sum w_i offset_i` to the rest
     position in the body's scene frame, before the wheel, steer, spin and
     driver-door transforms, so an open door keeps its dent. Rigid
     vertices read zero weights and do not move.
  5. **Normals.** The normal is rebuilt from the offset field's
     derivative:
     - each vertex carries the gradient of its weights, or
     - the shader differences the offset at two tangent-side points along
       the stored tangent frame.
     Cheaper fallback: rotate the rest normal by the offset's change
     across the triangle in the fragment shader, using screen
     derivatives. Test: an undented car's normals are byte-equal with and
     without the switch.
  6. **The far levels and shadows.** LOD1 and LOD2 carry their own
     weights to the same cage, so a dent reads at every level, and the
     shadow and depth passes must use the same offset. The far impostors
     and HLOD draw undented.
  7. **Switch and cost.** `--car-damage` stays off by default. Bench the
     undamaged city with and without the switch (no cost above noise is
     the gate), then 20 dented cars in view.
- **What is drawn.** Under the bumper threshold: scuffs and paint transfer
  on the bumper, through CM3's imperfections layer. Above it: the vertex
  shader offsets the car by its cage, with normals rebuilt from the
  offset. Broken lamps through CM6 (lens dark, cover cracked); a cracked
  windshield and missing tempered side glass through CM5.
- **Built (CM11's marks, 2026-12-17).** Branch
  `vehicles/car-materials-sh-marks` (from `dc40e49ed`), not pushed. Under
  `--car-damage` only; offline proof only (the shared engine was not
  restarted with the switch).
  - **The record** keeps, for each entry, the other surface's slide across
    the car over the hit (summed each step, car frame) and whom it was with
    (the other car's key, the world's, or none off the wire). The wire
    carries the slide (3 x i8 at 2 cm) and a u8 hit count (merged
    saturating), so a full record is 391 of the 392 bytes; it does not
    carry whom.
  - **The marks** (`eo-agents feed::DamageMark`: `slide`, and `paint`, the
    other car's colour as drawn, sRGB with bit 24 set) ride in the cars'
    blocks of binding 16, now seen by the fragment stage too (no new
    binding, no texture). A scuffed car with no dent or no cage gets a
    block of marks alone. A scuff's `radius_m` is half the width of a dent
    of the same hit.
  - **The drawing** uses `eo-render/src/agents_marks.wgsl` only when the
    library holds dent weights. It adds surface marks after CM3 and CM9
    in `ag_shade`, glass damage in CM5's `ag_cg_damage`, and glints after
    `look_light` but before CM5's gain.
  - **Scuffs (round 3).** The shader dulls and lightens a band of clear
    coat as wide as the contact. Scratches run along the slide in groups
    angled up to 8.6 degrees from it. Each line can turn another 2.9
    degrees, bow and taper. The lines vary in width (0.4 to 6 mm),
    length and spacing. They cluster near the core, where two sets of
    wider scratches cross. Shallow cuts lighten the coat. Deeper cuts
    expose primer or bumper plastic. Each line contributes its share of
    the pixel, and groups finer than a pixel contribute their mean.
  - **Paint transfer (round 3).** The other car's paint forms streaks
    1.5 to 20 mm wide. When it is lighter than the underlying paint, the
    shader also lays down two crossing sets of matte bands 1 to 3 cm
    wide (roughness 0.8). The bands taper into strands along the slide.
    Their contribution ramps up as the difference in linear luminance
    rises from 0.1 to 0.35 (reference photographs m04 and m05).
  - **Dents.** A bumper's paint flakes off the struck face past 8 cm of crush,
    in big chips (about 9 cm) with hard, jagged edges, down to black
    plastic or grey primer; a lamp cracks from 2 cm of crush and goes dark
    from 5 to 10 cm, pieces of its cover gone. A plate, a grille or bare
    trim neither flakes nor is cut through. Glass (`--car-glass-master`): a
    front hit from 15 kJ a car (whole by 35 kJ) cracks the windscreen in a
    web, in place: radial cracks that bend, each its own length, and
    between each two a chord at its own distance (the rings an uneven
    polygon), a crushed core. 37 long cracks and 97 short ones, each
    2 mm wide (2.8 pixels at the median of 200 crossings in photograph 41,
    near a millimetre a pixel, less the camera's blur: an estimate); one
    thinner than the pixel keeps its share of it. Until 24 December they
    were 18 and 41, drawn up to 13 mm wide. The cracks scatter 0.45 of the light on
    CM5's haze, adjusted for its second-face gain. The aim is to keep
    the cracked area no brighter on average than nearby white paint.
  - **Windscreen glints (round 3).** `ag_mk_glints` reflects the sky and
    ground on each crack face and adds a sun glint where direct light
    reaches the glass. The faces tilt 14 to 63 degrees from the glass
    and twist by up to 0.3 rad over about 3 cm. The model uses 0.6
    reflectance and a GGX alpha of 0.12. It accounts for sky visibility
    with `--enclosed-light` and garage lighting with `--ref-lookdev`.
    The glints fade out at dusk (`look.sun.y` at or below −0.03).
  - **Tempered glass.** The shader blends out a side pane past 8 cm of
    crush or a rear window past 20 cm of rear crush. It leaves the mesh
    intact. Sizes and thresholds are estimates from photographs.
  - **Earlier tests (rounds 1 and 2).** The following results from
    eo-render `tests/car_marks.rs` cover the earlier shader. The evidence
    is in `~/Code/earth/car-materials-evidence/cm11-marks/`. An undamaged car
    with the switch on draws the off bytes (no car marked, a marked car
    out of view, every car an empty block; both modules, CM3, CM5 and CM6
    on, day and night); marks on six bodies change the frame with no NaN
    and no empty pixel in both modules and the traced cars; the off
    frames are byte-equal to frames saved at `dc40e49ed`. The crash fixture
    (eo-player's sedan into a parked sedan at 4, 15 and 50 km/h, front,
    corner and side) drawn off, dent alone and with marks from 4, 15 and
    50 m, beside photographs m01 to m12 (owner decision 2).
  - **Earlier visual checks.** Round 1 REJECT (soft, mottled patches; a windscreen
    web lit about five times a white surface at night). Round 2 (`r2/`
    beside round 1 at the same poses, and `sheets/marks-vs-photos.jpg`):
    scrape lines PASS, paint transfer PASS on a light car and weak on a
    dark one (its white streaks read like the scratches), chips PASS, the
    windscreen's glow fixed (PASS) but the web faint by day at 4 m,
    tempered panes' crumbled border not drawn (CM5's frame holds no pane
    outline).
  - **Round 3 verification.** The earlier results do not establish the
    appearance or cost of the revised scratches, paint transfer or glints.
    Compare the same crash poses by day and night and measure frame time
    with damage enabled before judging this revision.
  - **Known limits.** At 4 m a 960-pixel frame's pixel is about 8 mm, so
    the scrapes read grey rather than the photographs' white; the 4 km/h
    side touch leaves almost nothing; nothing tears, hangs or comes off (a
    50 km/h front stays whole but for its paint, lamps and glass); a
    head-on hit's slide is a few centimetres of bumper dive, so its
    lines run level; lamps are judged by their own crush, and their
    light on the world stays (the light list is not told); the impostors
    and the traced copy draw no marks, and the far level was not checked;
    online cars draw their scuffs without the other car's paint. The cost
    with the switch on is not measured live (owed with the dents').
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
| Integration branch | `vehicles/car-materials-main` (PR #175, from main `51c00fbb9`), clean worktree beside the main checkout: merges `vehicles/car-materials-engine` (CM1–CM11 and the shared-engine baseline), the CM4 cost-doc commit and the three CM11 marks code commits from `vehicles/car-materials-sh-marks`. Car data notices, plan/README rows, AGENTS `eo-hot` owner row, switch registry and layer manifest are current; `cargo build --release`, `eo-render` `car_marks`, `eo-player` damage, `eo-agents` and `eo-render` car library tests pass; all car switches stay off by default, the visual gate remains **REJECT**, and `external/` assets stay local/gitignored. CM9 studio frames: running `frames.py` on the five studio GLBs finds their frames, but their rear plates measure 0.4995 x 0.121 m and fail the 0.3048 x 0.1524 m plate assertion, so the 5 studio bodies stay plate-only until the studio plate mesh or the test is decided by the owner |
| Built (CM0) | CM0, the in-repo half (2026-12-16): the car card (section 8.1); baseline captures; the `--car-rt` re-bench; the stale rows and comments fixed. CM0's photographs and offline renders are a separate task with no repo change |
| Baseline captures | Play look (`--play-look`; every manifest records `cine_camera`, `screen_gi`, `car_rt` and `car_rt_maps` on, or the last two off with `--no-car-rt`), 1920 x 1080, binary from `faefb08ec` (code equal to main `50bdb2622`). The car card, all 14 shots in one launch, every shot settled, no panic; the card again in a second launch for the 10 shots outside 40 m (run-to-run noise); the card with `--no-car-rt`, all but the four 40 m shots (that launch used a 40 m eye since dropped, and the re-take was withdrawn to free the shared run slots: owed); engine plan cards 5 and 6. Kept outside the repo in `~/Code/earth/car-materials-evidence/cm0/` with each run's command, binary hash, load and log |
| What the card shows | `--car-rt` barely shows on a parked car in the play look. Over the subject car at 5 m (an 840 x 460 crop), the mean change with `--no-car-rt` is 0.29 of 255 at midday (0.09 between two runs of one build), and at or near run-to-run noise in shade (0.13 against 0.12), at night (3.0 to 4.1 against 2.5, with one noise pair only) and in the wet (1.5 to 1.9 against 2.8). Section 3 "Reflections" has the reason. Card 5 (wet Embarcadero) shows no car, and card 6 (night) only cars in the middle distance, so the car card carries the wet and night car looks. In the wet shots the road reads wet and the car paint reads dry (`--car-wet` is off in play) |
| Bench | `tools/bench_ab.py run --rounds 2` on `street_walk`, `elevated_sweep`, `authored_street`, `kit_street`, `sidewalk_walk` and `drive` with `--bench --play-look`. Play against `--no-car-rt`, and play against `--no-car-rt-maps`; numbers in the engine plan's 5.14 "Traced paint" row. A busy machine (one-minute load 8 to 58; each four-run phase took about 90 minutes of GPU-turn queueing): the GPU serial sums are the measure, and frame medians are load-sensitive |
| Stale facts fixed | Engine plan 5.14 "Traced paint" and "Cost", and the VH2 (3), measured, cost, VHO9 and RK22 notes: `--car-rt` was "off in the play look" with "several GPU ms"; it has been on since PR #138, and CM0 measures no cost above noise. Four eo-app comments (`main.rs:1533-1540`, `play.rs:1565-1567`). Section 3 of this plan (constant count, line references, the 46 m reach, the five comments) |
| Left from CM0 | The `agents.rs` comment on the maps was fixed by CM1 (`b875b7bae`). `native/README.md:1895` credits the maps with "+0.14 ms against +4.8 to 8.2 ms" per pixel; CM0 measured per-pixel against maps within 0.75 ms on five paths in the play look |
| Built (CM1) | CM1 stage 1: `--car-split` (opt-in, off by default): the agents' colour pipelines compiled per list (section 6.1), the cars' own module when there is one and the mixed module otherwise (the play look); the material harness `eo-render/src/car_material_tests.rs`; the eo-render test `car_split` (the cars' module byte-equal split and unsplit, day and night; the mixed module within 2 pixels of one f16 step) |
| CM1 finding | The play look draws its cars with the mixed module: its library has no vehicle range before the people, so the car-only module, the agents' traced receiver and `--car-rt`'s car pipelines were not built in a play-look capture's Metal log (section 6.1; one card, `park-soma-7th-harrison`, base 50bdb2622). With no car-only module the receiver is `None`, so `draw_rest` draws the vehicles with the mixed `agent-opaque` (its comment: a library with interleaved people and vehicles keeps the ordinary draw) and `draw_glass_rt` falls back to the mixed `agent-glass` (`car_rt_pipes` is `None`). CM0 read the play look as the receiver plus `--car-rt` glass path; its `--no-car-rt` pair at 5 m differs over about as many pixels as its own repeat pair (1.40 M vs 1.29 M of 2.07 M), so that pair does not show `--car-rt` acting. Whether `--car-rt` changes any car pixel in the city needs a pair below the run-to-run noise. CM2 should decide where car code lives before adding to it |
| CM1 measured | Paint white furnace: a white base under the lacquer returns up to 1.0139 at lacquer roughness 0.03 (1.0083 at 0.14, under 1 from 0.37); test `#[ignore]`d for CM2. Flake glints: `ag_cf_count`'s mean is the lobe's within 1% except near one glint a pixel (+7.7% at 1, +3% at 1.5, +1% at 2); the far lights' speckle keeps its mean and is exactly 1 past `AG_CF_GLINT_PX`. Lamps against SAE J578 (49 CFR 571.108 S14.4.1.4.2): every red and amber lamp colour is outside its box (`AG_CAR_LED_RED` x 0.629 y 0.334, `AG_CAR_LED_AMBER` 0.514/0.430, the fleet's tail 0.619/0.337, brake 0.625/0.336, indicator 0.507/0.425); head and reverse (white, D65) are inside. Linear Rec. 709 holds no J578 red (its red primary has x + y 0.97 < 0.98) and no J578 amber (the red-green edge passes below the box), so CM6 needs a wider working space or output gamut for lamps |
| CM1 not done | Per-family pipelines inside the opaque list (section 6.1, last bullet); every lamp inside J578 (`#[ignore]`d test, CM6). The glass transmittance test was CM2's (done) |
| Built (CM2) | Branch `vehicles/car-materials-cm2` (from `vehicles/car-materials` 9d045aa45), not merged. The record shape (eo-assets `material_record.rs`), the cars' set (`eo-agents/data/car-finishes.json`: 169 finishes, 14 look records, 94 shader constants and the running lamp's two numbers), the loader and role check (eo-agents `automotive/records.rs`), the shader's constants from the records (eo-render `car_records.rs`), the live preview module, the Blender module (`car_records.py`), and look_light's thin-glass branch as a function (`lk_thin_glass_alpha`). Section 6.4 |
| CM2 proof | Bound GPU rows: 6,727 rows over every role, start material and finish, byte-identical to the compiled table's (sha256 23f09db9..., eo-agents test pinned). Assembled sources: `physical_materials_test_source`, `compact_agent_source` (mixed, cars-only) and `car_wgsl` byte-identical to 9d045aa45 (sha256 ab6317c5..., 007faa80..., 0956dbe6..., 423d4f72...). Frames: eo-render `tests/car_records.rs`, CM1's six bodies through the cars' own and the mixed module, 13 h and 21.5 h, HDR bytes: 0 of 57,600 pixels differ from 9d045aa45's frames in all four, before and after the thin-glass cut and after the other record sets joined the rewriter; a planted coat roughness (0.2 for 0.04) moves 6,184 and 6,559 pixels and the table put back draws the first bytes again. Glass: every glass and tint finish transmits (1 - 0.04)(1 - absorption) head-on, with and without the conserving switches. Shared engine (`earth_ab.py --files look_light.wgsl`, the thin-glass cut; the records' Rust is not joined and changes no shader text): `kit_street` pictures the same within the engine's repeat noise, GPU 28.78 to 28.70 ms (no change above 0.77 ms), main thread 5.91 to 5.76 ms (none above 0.32); `here` (a park, no cars) GPU 25.75 to 25.10 ms (none above 3.56 ms), pictures the same but for four small areas on foliage the base-vs-base pair also moves and a black blotch already in the base frame; a pictures-only re-run of `here` read the same within the repeat noise (mean 0.011 against the repeat's 0.033). The engine's model preview kept its own look_light text, so the preview path is not in this A/B. Evidence in `~/Code/earth/car-materials-evidence/cm2/` |
| CM2 not done | Live rewrite of the finishes' GPU rows (decision 10; edits apply at the next launch). The white furnace's 1.4 % is left for CM4: its fix changes pixels in the paint layer CM4 replaces (the flake layer, the coat normal), so a switch now would carry code CM4 rewrites; the test stays `#[ignore]`d with CM4's name. Lamps inside J578 stay CM6's. The mixed module's one-step split difference (section 6.1) was not looked into. `records::SHADER_SETS` is empty on this branch: the merge with CM6 and CM9 adds their two lines (and their names to reload.rs for the live preview) |
| Not reproduced | The plan's "`--car-lamps` / `--car-wet` abort the compiler with the play look" did not happen on main 50bdb2622 on this Mac (M-series, 256 GB): both compile and draw in the play look, with and without `--car-split` (Metal log: every agent pipeline `ok=true`; `agent-opaque` 3036 ms one module, 2561 ms split; `agent-glass` 1858 ms, 2486 ms; one sample each on a loaded machine, no verdict on compile time) |
| CM1 proof state | Pixels: the byte-level proof is the GPU test above. Play-look captures (parking cards, day and night, 1280 x 720) are not deterministic run to run: CM0's base-vs-base repeat of the car card differs on the subject car (hood up to 3/255, side up to 26/255) and in the sky (1/255), which no agent pipeline draws. Base vs `--car-split` on `park-soma-7th-harrison` differs on the near parked cars by at most 9/255 in under 2% of their pixels, inside that noise; whole frames differ mostly in building windows. A same-session base-vs-base pair of the parking cards and the new binary's default-path capture were withdrawn or killed by the RAM guard and are owed. Cost: the bench A/Bs (default vs base, split vs default) were stopped on an overloaded machine (every segment logged GPU contention; base reps killed by the memory guard); only one rep finished, so no cost number is claimed. Owed: two runs a side on `street_walk`, `authored_street`, `kit_street`, `drive`, `sidewalk_walk` on a quiet machine, and one `--bench --check-max` |
| CM1 in the shared engine | 2026-12-17, `earth_ab.py --toggle car_split=1` on the engine that carries the car branch and the depth pre-pass (`agent_solid`), 1920 x 1080, High. Pictures: the same within the engine's own repeat noise at `kit_street` (mean 0.031 against a repeat of 0.080) and `here` (0.0037 against 0.0071) (job ab-002957-541c). GPU over 3 rounds (job ab-005522-76e0): `kit_street` 24.32 -> 23.57 ms, **0.75 ms faster** (0.55 ms provable; city_rest -0.28, water_and_glass -0.10); `sidewalk_walk` -0.34 ms, not proven (0.72 provable); `here` +0.22 ms, not proven (one round). Main-thread CPU unchanged. Before the depth pre-pass the same toggle saved 1.46 ms at `kit_street` (the main thread's job fix-car-split-001530-df47): the pre-pass took part of the cost the split removes. Earlier toggle answers from before 00:15 on 12-17 compared a side with itself (a lab probe bug, fixed) and do not count |
| CM8 built (asset half) | Every fleet-v4 body and studio car (15) has a 4096 x 4096 RGBA mask PNG (R occlusion, G cavity, B edge wear, A dirt) and a per-corner coordinate file, baked by `scripts/assets/enhance-vehicles/build_masks.py` in Blender 4.5.3 from the unchanged LOD0 GLB. The masks are off-repo (owner decision): in `external/vehicle-masks/` (or `EO_VEHICLE_MASKS_ROOT`), kept in the asset store by SHA-256, fetched with `build_masks.py --fetch` (`--push` uploads). `native/eo-agents/data/vehicle-masks.json` pins them, with provenance beside it. A clean clone draws every car without masks and logs `masks not fetched`; masks present but wrong fail registration. No shader reads them: the game draws as before |
| CM8 cost | 291.1 MB in the store (PNG 267.3, coordinates 23.7), nothing in Git; GLBs unchanged |
| CM8 proof | Matched play-look `--shots` of the parking cards, base vs branch: owed (launches on hold) |
| CM8 next | The shader half: read the masks in the car shader behind a switch. LOD1 and LOD2 have no masks yet; the far levels need their own coordinates or a projection |
| CM8 built (shader half) | Branch `vehicles/car-materials-sh-surface` (2026-12-16/17). `--car-wear` is opt-in and off by default, in the play look too. eo-render `car_wear.rs` and `car_wear.wgsl` add group 2 bindings 10 (the masks, a BC7 array from 2048 with mips) and 11 (a corner table). Both are always bound, as 1 x 1 stand-ins when off. A fragment finds its mask coordinate from `primitive_index` and the barycentrics, so the device needs wgpu `PRIMITIVE_INDEX` and `SHADER_BARYCENTRICS`. A body's masks load the first time one of its cars comes within LOD1's range; they are cached in `native/cache/vehicle-masks/`. R (occlusion) darkens ambient light, specular and clear coat on LOD0, faded out from 60 % to 100 % of LOD0's range. G, B and A are bound but draw nothing until CM3. Every path is covered: the cars' own module, the mixed module, `--car-rt`/`--car-rt-maps` and the G-buffer receiver (`fs_rtg`), which draws the cars in the play look. In the engine scratch only (`vehicles/car-materials-sh-surface-engine`, df6ea1f58), the switch also reads the lab toggle `car_wear`, and the lab loads every body's masks |
| CM8 shader proof | eo-render `tests/car_wear.rs` and `car_wear_frames.rs`, CM1's six bodies by day (13 h) and night (21.5 h), 320 x 180. On, of 57,600 pixels: mixed module 9,636 / 12,391 moved; own module 9,592 / 12,364; traced 9,733 / 12,190; play-look path 10,173 / 12,540. About 99 % of the moved pixels are darker. All 10 masked bodies load, 75.7 MB. Off: 0 of 57,600 pixels differ against frames saved before the switch: the 6 frames of the base e5aa11465 on this branch, and all 8 (the play-look path's too) of the shared engine's f32548895 and 98890b548 with this branch merged (those two sets are byte-identical file for file). With the engine's lab enabled and the toggles off, every masked body's masks (75.7 MB) and the sticker atlas (11.2 MB) are on the GPU and all 8 frames still differ in 0 pixels, against the saved set and against frames drawn outside the lab (engine-only test `car_wear_off_frames_in_the_lab_*`, 2d734ebe8). The warm load (BC7 cache on disk, files in the OS cache) takes 0.02 to 0.03 s for all 10 bodies on the calling thread. In the engine scratch, the depth pre-pass (`agent_solid`, 2 tests, with and without the lab) and `car_split` (3) pass. Evidence in `~/Code/earth/car-materials-evidence/cm8-shader/` |
| CM8 shader not proven | Cost at `kit_street`. The 2026-12-17 scratch-Rust A/Bs did not run the wear code (the lab rebuilt the agents' draws with the closure stored at load), so they measured nothing; the `car_wear` toggle in restart #2 is the way to measure it. No visual gate yet: occlusion alone is not the aged look. LOD1 and LOD2 have no masks |
| Built (CM6, data and design) | Branch `vehicles/car-materials-cm6` (2026-12-16), no shader change. `eo-agents/data/car-lamps.json` in CM2's record shape (CM2's shape commit cherry-picked): 13 lamp kinds with their FMVSS 108 test points, group sums and colour; the J578 boxes; cited lamp colours; headlamp cover ageing. `eo-agents/src/car_lamps.rs` loads and checks it and holds the colour arithmetic; 10 tests (filter `car_lamps`). Section 5.3's ageing table, section 6.2's design, section 7.1's work list |
| CM6 proven | By test: the records parse in the record shape; values read back against the CFR tables (checked against the 2024 print edition's pages); each group's points sum to its group minimum within 5 %; design intensities inside their tables; every fleet lamp channel and the plate have a record; today's red and amber outside J578; no sRGB colour inside J578 red or amber, Display P3 holds 19 % and 48 % of them; the cited targets mapped to P3 stay inside, mapped to sRGB do not; the targets are positive in AP1. By reading code: the output is sRGB-limited in SDR and HDR (section 6.2) |
| CM6 not proven | (data half) The design intensities other than today's and the blue-only cover tint are estimates. Table XIX-a's other columns, XIX-b and -c, the motorcycle tables and the turn signal flash rate (Figure 2) were not transcribed. Which low and high beam the fleet's headlamps stand for (LB2M and UB2 assumed). The panels' gamuts are their EDID claims, not measured |
| Built (CM6, shader) | Branch `vehicles/car-materials-sh-lamps` (2026-12-17), `--car-lamp-master`, off by default (the off text is byte-identical); in the shared engine since restart #2 (lab toggle `car_lamp_master`). Section 7.1 items 1 to 4 and 6 to 10: the records read at run time; one rear set (tail 8 cd, stop 100 cd, lens 0.0125 m²) for the draw, the light list and the reflections; red and amber drawn inside Rec. 709 at their measured Oklab hue (`chromaticity_xy_rec709` in car-lamps.json, set when the records are read; the resolve untouched); every signal lens at its FMVSS 108 table's intensity toward the eye over its lit lens, the areas measured from each body's mesh (group 2 binding 17 with `--car-materials`), never under FMVSS 108's least lens for the lamp (Tables IV-a and IV-b; 19 of 21 bodies have a lens under it, front turn lenses down to 1 cm²); the CHMSL found among the tail lenses (8 of 21 bodies), lit with the stop only; the plate at 16 lx; the light list's turn, hazard and reversing lights at the records' 260, 520 and 320 cd; the headlamp covers' light through by build cohort (CM3's model year and lens haze with `--car-wear`, a paint and model hash without) |
| CM6 shader proof | By test (eo-render, filters `car_lamp`, `car_`, `rear_lamps`): off, 0 of 57,600 pixels differ in each of 6 frames (cars, mixed and signals modules, 13 h and 21.5 h) from frames saved before the switch, also on the engine head; on, 0 negative pixels, lit red at Oklab hue 28.1 to 28.6 against the drawn 28.96; the shader's `ag_lm_cd` meets every table point on the GPU; the draw text and the light gather validate on and off, with and without `--car-materials` and `--car-signals`, and against a stand-in of CM3's car state; engine head c09b61bbc: `agent_solid` 0 changed and 0 black holes, `car_split` and `car_records` pass. In play (shared engine, cinematic High, 1920 x 1080): Mission at 16th by night, a braking pickup's stop lamps and CHMSL lit, its tail-lit CHMSL of before dark when not braking (Sansome at Sutter); lit red pixels on the pickup 8,943 to 11,642, mean red 229.5 to 204.8 (less clipped, the LED rows visible); by day the same box within 0.1 of its mean sRGB. Beside the approved night photographs D2 and B1 (evidence `cm6-shader/live-restart2`) |
| CM6 shader cost | Group 2 sampled textures in the car-rt maps pipeline with everything on: 40 of Metal's 96 (binding 17 one of them). GPU, shared engine by day (its clock; `--shots` are not timed, so no night timing): kit_street +0.82 ms, Mission at 16th -0.64 ms, neither past what the runs prove (3.1 and 4.7 ms; other work on the GPU, canary 2.8 to 3.8 ms). The code runs on lamp lenses only and its path is the same by day and night |
| CM6 not proven (shader) | Absolute lamp luminance against the camera's exposure beside a measured photograph; the median lit lens measured 0.0068 m² (the record's 0.0125). On, the play look's anamorphic lens (`--anamorphic-lens`, cine_camera.wgsl `cam_find_source`, look_cine_anamorphic.wgsl) draws long red streaks from every near tail lamp: its point sources start at an exposed red luma of 3.15, about 10 cd/m² of lamp red at the Mission night's exposure, and the lenses' luminance on their tables (pickup tail 789, stop 9,861, CHMSL 5,602 cd/m², inside FMVSS 108's range) puts each at its length cap; the old lamps (agents-js.json `hero_lamp` night 7.5 and 11) sat at about 40 to 60 cd/m². The effect's tuning is its owner's (evidence `cm6-shader/streak-diag`). The CHMSL on 13 bodies whose CHMSL has no lamp material (fleet GLB re-export, owner decision); high beam, parking and side-marker channels (cook-time flags and a library rebuild). Haze widening the low beam's cut-off. The coupe's diffuser layers (-3, -4) keep their hold; a body with a tail lens and a separate stop lens lights both. The cost below 3 ms |
| CM6 next | Owner decisions: Display P3 output (Rec. 709 holds no J578 red or amber: the drawn colours sit on its edge at the measured hue; P3 holds 19 % and 48 % of the boxes), the fleet GLB re-export for the CHMSLs. The item 10 hook joins with CM3's engine scratch (restart #3): `car_lamp_master::wear_state_compiled()` reads `crate::car_wear::active()` there. Item 11 (`--car-lamps`, `--car-wet` on in play) is not this half's |
| CM11 built (data, cage and maths half) | Branch `vehicles/car-materials-cm11` (2026-12-16). Crush table from 357 NHTSA NCAP barrier tests (`eo-player/data/crush-stiffness.json`, three classes estimated). The maths in `eo-player/src/crash_marks.rs` (`CrashMarks`, `Dent`, `cage_offsets`, `Crush::for_model`). Cages and weights for all 15 bodies at every level of detail, off-repo (`build_cages.py`, pinned by `eo-agents/data/vehicle-cages.json`), with registration in `eo-agents/src/automotive/cages.rs` and the eo-data set `VEHICLE_CAGES`. Section 11.4 has the details. The per-car damage record is a separate task (worktree `car-materials-cm11-record`). Nothing draws a dent: the game draws as before |
| CM11 cost | 73.9 MB in the store (45 cage files), nothing in Git but the pins (21 KB list, 25 KB provenance) and the 20 KB crush table. GLBs unchanged |
| CM11 proof | Unit tests: crash_marks (15), cages (7, on the fetched files), the fleet_v4 cage registration test, eo-data `VEHICLE_CAGES`. Byte-for-byte `--verify` of the bake; `--fetch` into an empty folder passes `--check`. Dent sheets at 4, 15 and 50 km/h per body (Workbench, not the game) in `~/Code/earth/car-materials-evidence/cm11/sheet/renders/`. No play-build proof: nothing is drawn yet |
| CM11 next | The drawing work list of section 11.4, after CM3, CM5 and CM6. Decisions 9a (b0) and 9b (cage size). Crash fixture photographs (decision 2) |
| CM11 record | Built on `vehicles/car-materials-cm11-record` (from `9d045aa45`, with the dent maths `0ffc7815b`, `0222174f6`, `0003b31e4` cherry-picked), not pushed. `--car-damage` is opt-in and off by default. Every eo-app parser and `eo-server` take it. Section 11.4's record is in eo-player `damage.rs`. After each Rapier step it reads the normal impulses `P` of each car pair, and of each car's body against the fixed world, with the bodies' state before the step, and takes the loss as `P u - k P^2 / 2`. The solver is unchanged. The fixed world is a collider on no body or a fixed one, in the WORLD or STREET layer: ground and street tiles, kerb and wall faces, building prisms, the drawn solids (landmark meshes, kit parts, street props and poles, and parked-car boxes under `--no-contact-physics`), decks, underwater rocks and `MovableBox`. It is the crush table's barrier, with infinite mass: `k` is the car's alone, `mu` is the car's mass, and the car takes the whole loss and every dent. A push within 45 degrees of vertical is the ground or a deck carrying the body, not a hit (estimate). Wheels are rays, not colliders, so a tyre on a kerb is no contact. Left out: walkers, dogs and bikes (PEDESTRIAN and CHARACTER layers) and boats. A step that closes slower than 0.33 m/s is two cars pressing and counts nothing (estimate). Contacts within 1 s (`crash_marks::SETTLE_S`) of a pair's first make one hit. The hit writes one entry per car when it loses more than `mu v^2 (1 - e^2) / 2` at 2.5 mph (front, rear) or 1.5 mph (corner, within 0.4 m of a side, estimate) (49 CFR 581.5(a); 581.6(b)(3) makes the pendulum's mass the car's own). Sides take the corner speed (estimate). 49 CFR 571.214 (the side standard) gives no speed without damage: its tests are occupant crash tests, a moving barrier at 53 km/h and a rigid 254 mm pole at up to 32 km/h. Every step also feeds `CrashMarks` each car's share (`energy_shares`). The bumper threshold and the dent gate both use 2.5 mph. The record applies it to the pair's closing speed. The gate applies it to one car's barrier-equivalent speed over the engaged width. So a full-width hit between equal cars writes an entry from 4.0 km/h and dents from about 8 km/h. Bounds: 8 entries and 6 dents per car (later ones merge into the nearest) and 1024 cars (the stalest goes). A full record is 375 bytes on the wire (eo-net `car_damage`; the reliable budget is 396). Keys: in local play, traffic keeps its id and the player's cars are `PLAYER_KEY` + index; on a server, network ids. A takeover (`TrafficBodies::handoff`, eo-app `Choice::claim`) moves the record from the traffic id to `PLAYER_KEY` + the new car's index (`CarDamage::adopt`), with its open windows and gathering dents. No path hands a player's car back to traffic. A server has no takeover, so its keys never change. Crush: traffic uses its `TrafficModel`. The player's cars, peers' cars and the server's players use `TrafficModel::Road` of their `VehicleModel`. Parked cars use their target's model. A taken-over contact-traffic car keeps its traffic model. |
| CM11 record measured | Sedan into a parked sedan, by tests and logs only (no launch; logs in `~/Code/earth/car-materials-evidence/cm11-record/logs/`). Measured loss against the at-point analytic loss `(1 - e^2) u^2 / 2k`: front 447 / 6,645 / 74,021 J against 465 / 6,708 / 74,545 J at 4, 15 and 50 km/h (0.96 to 0.99); corner 382 / 5,028 / 55,985 J against 398 / 5,455 / 60,026 J (0.92 to 0.96); side 432 / 6,615 / 74,077 J against 455 / 6,687 / 74,588 J (0.95 to 0.99). Entries: at 4 km/h (2.49 mph) the front writes none, the corner writes both cars and the side writes the parked car only; every faster hit writes one entry per car. Dents: 0.031 m at 15 km/h and 0.187 m at 50 km/h, front (each car takes half, a barrier hit at half the speed). The 30 km/h dent is 0.098 m, as the 15 km/h barrier anchor predicts. Under the threshold (corner 2, front 3.5, side 2 km/h): nothing. Ten 15 km/h kerb strikes, 20 nudges at 1.5 km/h and a 4 s push: nothing. The record survives the parked car going back to its route and coming back, and a second hit merges into it. Off: poses bit-identical to on, with nothing named, measured or kept. Momentum tests still pass. Server: 36 km/h into stopped traffic loses 38,262 J (0.967 of central), and a 50 km/h closing head-on between two players loses 76,318 J (0.976). Both clients decode the same record, equal to the server's. Fixed world, 15 km/h full width into a wall: 13,449 J lost at 4.15 m/s (0.986 of central), one entry, a 0.098 m dent over 1.39 m (the 0.1 m barrier anchor). The same into a 254 mm pole: 12,716 J (0.932) and 0.269 m over 0.26 m. The kerb strikes still write nothing. The server's session world: a wall at 15 km/h gives 13,534 J (0.977), other mass 0, and a 0.098 m dent under the car's network id, and the client holds the same record. Takeover: a parked sedan dented at 30 km/h and taken over keeps its record, unchanged, as the player's car 1 |
| CM11 record owed | In game: a drive into parked and driving traffic in local play and through `--connect local`, with the mesh chassis, kerbs and slopes; the frame cost with the switch on (Measure is one branch a step when off). Not recorded: walkers, dogs, bikes and boats, and friction's work. A ghost contact on a trimesh's inner edge with a sideways normal would count as a world hit if it closes faster than 0.33 m/s and passes the bumper threshold; none was seen in the tests. Owed: a drive along walls, bollards and poles in play with the mesh chassis. The 45 degree carry cut is an estimate. The player's own cars and other players' cars are not in the side list (they are not vehicle slots). The drawing (CM11 built) finds them by `PLAYER_KEY` + index (local) or network id (online) where `PlayerVisual` and the peers draw them. It draws the dents; the marks are drawn on `vehicles/car-materials-sh-marks` (next row). A dented car drawn in play, local and through `--connect local`, is owed |
| CM11 marks | Branch `vehicles/car-materials-sh-marks` (2026-12-17, from `dc40e49ed`), not pushed; section 11.4 "Built (CM11's marks)". The record keeps each entry's slide and whom it was with; the blocks carry the slide and the other car's paint; `agents_marks.wgsl` draws scuffs, paint transfer, flaked bumper paint, broken lamps and (with `--car-glass-master`) the cracked windscreen and fallen tempered panes. No new binding (binding 16 is fragment-visible too), no texture, 31 KB of WGSL compiled in only with the dent weights. Offline proof: undamaged on draws the off bytes; off frames byte-equal to `dc40e49ed`'s; the crash fixture beside photographs m01 to m12 (`~/Code/earth/car-materials-evidence/cm11-marks/sheets/`, round 1 beside round 2 in `r2/`). Visual gate round 2: scrape lines, chips and the windscreen's glow fix PASS; paint transfer weak on a dark car; the web faint by day; no crumbled border on a fallen pane; the 50 km/h front still whole (nothing tears or hangs, geometry). Owed: the transfer on dark cars, the live cost, a marked car in play, the other car's paint online, the light list for broken headlamps, owner decision 2 on the photograph set |
| CM9 built (before the shader) | Branch `vehicles/car-materials-cm9` (from `19eb06dfd`, CM2's record shape `c1bbd219f` cherry-picked): the sticker records `native/eo-agents/data/car-decals.json` in CM2's shape; 47 original SVG stickers and the 4096 x 4096 albedo and aux atlases drawn from them (`scripts/assets/car-decals/`), off-repo in `external/car-decals/` and the store, pinned with provenance; per-body frames for 31 fleet bodies; `eo_agents::automotive::decals` (records, rotation, ageing, atlas pin and registration check, frames); `eo_data::external::CAR_DECALS`. Section 6.3 has the design and the shader work list. No shader, switch or game pixel changes |
| CM9 cost | 1.52 MB in the store (albedo 678,915 B, aux 838,498 B; the first build's two blobs, 1.50 MB, are left unreferenced in the local store); in Git about 155 KB of SVG, 81 KB of frames, 22 KB of records and 12 KB of pin; GLBs unchanged |
| CM9 proof | `cargo test --release -p eo-agents --test integration car_decals` (8 tests: the records through `RecordSet::parse`; plate rectangles from the measured centres and sizes; the year rotation against the photographs; ageing; the pin's grid, gutters and sizes; the atlas drawn from today's records, art and scripts; registration refusing a changed or half atlas; every frame within 4 mm of its surface on the very GLB in the checkout). The push and fetch round trip through the local store. The Blender preview (section 6.3) with what is wrong |
| CM9 open | 55 values are CM9 estimates owed street photographs (permit, tag, cling and clean-air sizes; every share; fade and lift rates). Invented taxi and USDOT digits and the "San Francisco Taxicab" words: the coordinator's call (section 9, decision 5), the owner's to override. CM2: `car/look/plate`'s three colours say "estimate, measured in CM9"; CM9 measured the stickers, not the plate's sheeting, so the coordinator passes them to CM2. `rear_window_left` is missing on 8 bodies. The shader half (section 6.3 list) waits for CM2 |
| CM9 built (shader half) | Branch `vehicles/car-materials-sh-surface` (2026-12-17; 4f40e8290, 041646b7d, e48f0598d). `--car-decals` is opt-in and off by default, in the play look too. eo-render `car_decals.rs` and `car_decals.wgsl` add group 2 bindings 12 (the albedo atlas, BC7 sRGB from 2048 with mips), 13 (the aux atlas) and 14 (an Rgba32Uint table). All three are always bound, as 1 x 1 stand-ins when off. The table holds, per model, the slots its body has room for, from its frames matched by the finest mesh's bounds within 3 cm, then the cells, the fleet's ages at 64 quantiles (CM3's `car-age.json`) and the digits' layout. Each car's picks, years and digits come from its hash and the records' shares, so nothing is uploaded per car. The rear plate draws its month and year stickers in place of the old box: a current year over last year's, or a lapsed car's old one alone, faded by pixel size. Within 60 m: an old SF permit (rear window or bumper), a toll tag and a service reminder inside the windscreen, clean-air decals on plug-in cars, a bumper sticker. Out to 160 m: taxi scheme, number and words, and a van's trade or delivery livery. Stickers are projected in body space, cut by depth (3 cm, or 10 % of the art's length) and facing, aged by the records (chroma loss, a lifted edge band), and blended into the surface before the light with no discard. Glass under a film becomes opaque film; inside films keep the glass's reflection. `car-decals.json` gained wgsl tags and 10 params (cut-offs, facing, depth, depth share, lifted edge, letter colours, plug-in share), each sourced or an estimate. The atlas drawn again from these records is byte-for-byte the pinned one (provenance only). In the engine scratch only, the switch also reads the lab toggle `car_decals` |
| CM9 shader proof | eo-render lib `car_decals` (5): the records set the shader's constants and leave it byte-for-byte as written; the pin's runs are the shader's; the fleet's ages rise (median within 4 to 14 years); with the switch, the cars' own, receiver, traced and traced-maps modules carry both hooks and pass naga validation; off, the same text. Integration `car_decals_reach_the_play_look`: on the row, the play-look path moves 1,136 of 230,400 pixels (640 x 360, every sticker shown), with 11.2 MB on the GPU; off, nothing but the stand-ins. `car_decals_bodies_find_their_frames`: 16 of 21 bodies find their frames. Evidence at 1, 5 and 15 m (sedan rear, its windscreen, the van's side, a taxi's side) in `~/Code/earth/car-materials-evidence/cm9-shader/frames/`, and again after the depth share and the taxi pair's centring in `frames-v2/`. Moved pixels at 1, 5 and 15 m (of 518,400): sedan rear 8,408 / 3,504 / 719, windscreen 10,182 / 1,882 / 308, van side 37,360 / 2,989 / 1,105, taxi side 60,321 / 7,974 / 2,352 (38,809 / 4,332 / 1,463 before the fix, when the scheme was cut at the door's shoulder). Off: the CM8 off frames above are byte-equal with this branch merged, in the lab too |
| CM9 shader open | Cost at `kit_street` (lab toggle `car_decals`): on against off cost +10.4 ms until 1385c39da; the pick's per-slot private arrays (20 u32, 20 f32) cost it by being compiled in, run or not (probe: the decal code stripped, -12.0 ms; skipped at run time, nothing provable). Without arrays: -8.5 ms against the arrays (provable 1.9), frames identical; on against off since: +1.7 ms median, not provable (floor 5.8 ms, the GPU shared). The 11.2 MB atlas plus a 2.5 KB table row per model. Five bodies (`compactHatch`, `compactHatchSport`, `coupe`, `sedanLuxe`, `sedanSport`) are 3 to 15 cm off the frames measured on the fleet GLBs, so they carry only the plate stickers until `frames.py` is run on their own GLBs. Not drawn yet: carrier USDOT numbers (owner question: an invented number could match a real carrier), plate frames, and the taxi words on the trunk. Seen wrong in `frames-v2/taxi-side-5m-on.png`: the taxi's "San Francisco" words lose their start. The cell is 0.93 m long; the rear quarter's frame sits near the tail and is turned 17 degrees rearward; `clamp_length` moves the words forward over the rear wheel arch, where that plane stands off the body side by more than the depth cut. The fix needs SF taxi photographs for where the words go (rear door or quarter), then a plane laid along the body side there. Shares and sizes remain CM9 estimates owed street photographs. The visual gate stays **REJECT**: no side-by-side against the street photographs yet |
| Built (CM3, stage 1) | Branch `vehicles/car-materials-cm3` (2026-12-16/17, from `19eb06dfd`; CM2's record shape cherry-picked as `d82e952ea`). The age and dirt records `native/eo-agents/data/car-age.json` (13 records, 39 `AG_WEAR_` constants, every value sourced or "estimate, measured in CM3"); `eo-agents/src/automotive/wear.rs` (records, car state from the id, rain calendar, levels, 16-byte pack, texture registration; 10 tests `car_wear_*`); the two wear textures and their scripts, pin and provenance (section 6.5). No shader reads any of it: the game draws as before, and no switch exists yet |
| CM3 cost | Store: `wear-scan.png` 51.2 MB and `wear-marks.png` 20.3 MB (71.5 MB); nothing in Git but the scripts, records and pins. An earlier `wear-scan.png` (57.3 MB, `56b224ac`, pinned only by `8e66fc5eb`) is orphaned in the local store, to prune with the owner's OK |
| CM3 proof | Tests: `cargo test --release -p eo-agents --lib car_wear` (10 with `--include-ignored`): records parse with `RecordSet::parse` and an unsourced role vector is refused; the same id gives the same car; over 200,000 ids the model-year and wash shares match their tables within 5 sigma, the mean age within 0.6 years, washes a year within 20 % of the survey's; levels grow with days and years; clear coat fails at 10 years on 1.5 % of modern and 5 % of 1989-2004 cars; each role masks its tells; the rain calendar's wet days a month are within 0.6 of the normals over 400 years; pack and unpack agree; the textures register, or are refused when wrong. `build_wear.py --check` and `build_masks.py --check` in step. Offline: Blender 4.5.3 Cycles previews of the sedan, compact SUV and hatch with CM8's masks at ages 0, 3, 8 and 15 years and 1, 30 and 180 days since a wash, at 1, 5 and 15 m, beside the approved photographs (`~/Code/earth/car-materials-evidence/cm3/preview/`). No game capture: stage 1 changes no pixel |
| CM3 preview, what is wrong | Three rounds; the first two led to the record changes in `70d9d2e54` (blotchy dust, prints on the bonnet, centimetre spot blotches, speckled clear-coat failure). Still wrong beside the photographs: (1) failed clear coat reads as grey patches spread over the whole top; photographs show a uniform chalky fade on single-stage paint and peel starting at edges, so chalk should be stronger and peel rarer and edge-led. (2) Headlamp lenses go opaque brown; photographs keep them translucent and glossy while yellow. (3) No wiper arcs on the windscreen, and dust on glass catches the sky as a bright band. (4) No run-off streaks under windows and door seams; the streaks sit only in the low film band. (5) Swirls and dings do not show (no anisotropic glint, no placed dents: both are shader work). (6) The preview's sky is flat, so paint sheen differences read weakly. The preview forces a failing clear coat on every 15-year car (draw 0.02); in the fleet, among paint that is not dark, about 16 % of 1989-2004 cars and 5 % of later ones have failed by 15 years. The visual gate's verdict stays **REJECT** |
| CM3 open | Estimates to measure in the shader stage: the role vectors, tiles, film top and falloff, spot and print caps, chip lifetime density, ding and scuff rates, peel share, clear-coat spread, trim and lens fade. The DMV tail before 2012 is a geometric fit. The wash model gives about 15 washes a year against the survey's 13.6. Swirls reach 0.54 at 3 years, likely fast (one wash a cycle is an estimate). Rain spots and prints may read strong at 30 days. Nothing was generated with an image model |
| CM3 next | The shader stage (section 6.5's list) after CM2 lands its record-to-WGSL path |
| CM3 shader built | Branch `vehicles/car-materials-sh-surface` (2026-12-17), behind `--car-wear` with CM8's masks: no new switch. `eo-render/src/car_age.rs` and `car_age.wgsl`; group 2's slots 25 (the state table, `Rgba32Uint` 192 x 65: 4096 keys of 3 texels, then a header row) and 26 (`wear-scan.png` and `wear-marks.png` as one BC7 array from 2048 with mips, cooked on a thread and cached like the masks). A car's key is its paint code and model hashed (`ag_age_key`, `car_age::key` on the CPU); key k holds `CarState::from_id(k)` on the game's date (the records' snapshot year at the sun's day of the year), made again only when the day changes; wetness is the frame's weather. `ag_wear_state(a)` gives other passes a car's levels, days since the wash, years, seed and model year. The layer runs on every level of detail (CM8's occlusion only where a body has masks), skips glass, tint, the cabin and blended surfaces, and replaces the old grime and the old chalk (two markers in `agents_draw.wgsl`, filled only with the switch). Order and amounts follow the CM3 data half's preview (`preview_wear.py`): sun fade, failed clear coat tops first (chalk, a share peeled), chips, road film, dust, spots, prints, then the clear coat over what is left. New record `car/wear/look` in `car-age.json` (31 values, all the preview's, each "estimate, measured in CM3"); CM2's `car_records.rs` learned `array<f32, N>` constants for the role vectors. Textures past 60 m: none (each tell's mean) |
| CM3 shader proof | eo-render lib `car_age` (4): the records set the layer's constants and leave its text as written; the table is the cars' state (keys, header, a model year and age read back); the day count is eo-agents' calendar's inverse; with the switch the cars' own, receiver, traced and traced-maps modules carry the layer, lose the old grime and chalk, and pass naga validation, with no `discard`. Integration `car_wear_age_reaches_the_cars_own_module` and `..._play_look`: on the row, the layer moves 13,735 / 14,870 (own) and 13,897 / 13,803 (play look) of 57,600 pixels at 13 h / 21.5 h past CM8's masks alone, 80 to 84 % of them lighter; CM8's masks alone still move 9,592 / 12,364 (own), as before. Its GPU bytes: 11.4 MB (table and textures), on in 0.72 s cold, 0.00 s warm. Off: the switch's default frames are byte-equal with `e5aa11465` (own, mixed, traced; 6 frames) and the engine's `f32548895` (play look; 2 frames). Evidence (`car_age_evidence`) in `~/Code/earth/car-materials-evidence/cm3-shader/`: `frames-v2/` and `sheet-v2.png`, an old maroon sedan (key 1050: 22.3 years, 40 days since the wash, clear coat failed 0.58) at 5, 15 and 40 m, off, masks alone and on, and beside a young one (key 2084: 2.3 years, 2 days) at 15 m, with the photographs of 1990, 1993 and 1997 cars; `frames-v1/` and `sheet-v1.png` the first pass, where the paint class came from the pixel's albedo and flipped in rectangles over the body's atlas variation |
| CM3 shader open | Cost at `kit_street` (lab toggles `car_wear`, `car_age`): CM3 on CM8 cost +14.1 ms until 794e6a5e7; its role tables, copied into a local array and indexed per pixel, cost it by being compiled in (probe: the layer stripped, -18.3 ms; its 27 texture reads removed, -3.0 ms, not provable). As constant vectors: -15.8 ms (provable 3.9), frames identical. Since: CM3 on CM8 -0.9 ms median (floor 6.2 ms), the whole switch on against off +2.4 ms median with city_rest +1.3 ms (provable 1.0); under 1 ms for CM3 is not proven (the GPU shared). Every car switch on against off (glass, lamps, wheels, wear with age, decals): +2.59 ms (provable 2.47). Up to 6 texture reads per plane within 60 m (shared tiles read once, 6ea4b8045). In the live game (restart #3) the police SUV, the red van and the dark pickup went flat grey on every panel: their bodies draw as roles 13 (livery) and 15 (unpainted body), which took the trim's sun fade toward 0.153 grey. Since 1f18b71a5 `car/wear/roles` sun_fade is 0 for both (livery is paint or vinyl over paint; role 15 is drawn by painted bodies whose material lacks the paint flag). Open: role tagging that tells bare cladding apart from such bodies. Fleet bodies (model ids taxi*, patrol*, police*, deliveryVan; the header row marks them by bit) read a second half of the state table, washed every 7, 15 or 30 days (shares 0.5, 0.3, 0.2; police wash rules) and never at home, and are of the last 4 model years (`fleet_body_model_years`: a police car's service life, a four-year budgeted life and 100,000-mile lifecycles; taxis and vans take it as an estimate, San Francisco's code setting no taxi age cap; open: an age a fleet class). `dust_opacity` 0.51 from Smestad et al. 2020's loss per coverage, crossed twice; d03's finger strokes gave no value (stroke against beside-stroke 3.6 to 27.6 on panels in the same light). Prints are off since b77171d72 (`car/wear/fingerprints` max_cover 0): at 0.35 they covered a third of the whole 0.8 to 1.15 m strip of every steep face, a mottled band on dark bodies, where real prints sit at the handles and the boot lid's edge. Open: handle positions from CM8's masks or per-model data, then prints there only (the code stays). Live look of these values (restart #3's Rust, so one table half and no fleet draw; a WGSL probe carries the record values, `cm3-shader/live-v6/off-on-d02.png`): the police SUV's black rear face is x1.20, x1.31 and x1.92 its off luminance at 5, 15 and 40 m (with prints x1.23, x1.38, x1.92; v3 x1.93, x3.20, x2.82); the rear quarter box at 5 m x1.38 (with prints x1.57; v3 x3.67), smooth. Left at 40 m: the road film on the lower rear (x1.92, x1.23 without it in a probe; d02 shows film on the lower bumper, and fleet washing lowers the police SUV's). car-finish's failed lacquer (`ag_cf_paint`, on in play's preset) ran under CM3's; since 2ed23d7a3 the switch writes it out (`/* CAR_WEAR_FAIL */`). Visual gate **REJECT**. In `frames-v2/` the peeled patches read as cream flecks over the whole top at 5 m, and the failed coat reached the sides (the 0.3 floor of `coat_tops`) where the 1990 Corolla's sides are still deep red. `frames-v3/` (`sheet-v3.png`) fails the tops only (`coat_tops` [0, 1], from the Corolla: bonnet sRGB 209, 157, 147, linear 1 : 0.52 : 0.46; front wing side 55, 34, 43), as one region read from mip 6 of the dust channel (contrast 2.214 measured, edge 0.15), and bares the base coat only in a band along that region's edge (`peel_band` 0.3). Still wrong in v3: the region's edge shows the coarse mip's texel squares at 5 m, and at 40 m the old car is lighter overall than the Corolla. Judged on the test ground only, not yet in the live game. Not drawn yet: dings and scuffs (counts are in the state), film behind the wheels and square backs (`film_behind_m`, `film_square_back`), door and bumper wear bands, swirl glints (swirls only roughen the coat), chips on chrome and the wheels' swirls. The chips' front zone is the faces ahead of the front axle (no body length in `AgModel`), not the record's leading 0.15 m. Past 22 m the swirl share is the level, not the marks' share. Swirls reach 0.92 on a 2.3-year-old car (the data half's open item) |
| CM7 built (asset half) | Branch `vehicles/car-materials-cm7`. The wheels' records in `native/eo-agents/data/car-wheels.json` (CM2's record shape, 23 records: the three tyre types' tread and sidewall designs, the wear bars, the rubber new and bloomed, 13 brake classes, and the numbers of main's procedural rotor and caliper textures with measured replacements; every number cited or "estimate, measured in CM7"). Three generic tyre types (passenger, light truck, bus and truck), each with a 4096 x 4096 tread map and sidewall map (normal; height, occlusion, void or lettering, wear bar or rib), drawn from those records (original patterns, no maker's tread; the sidewall carries ribs and the size code only) and baked by `scripts/assets/enhance-vehicles/build_treads.py` in Blender 4.5.3. Every shipped body (fleet-v3 21, fleet-v4 10, studio 5) has its tyres measured on LOD0 and LOD1 into `vehicle-treads.json`: radii, band, modelled grooves, tiles around and the knots that lay the map's grooves on the modelled ones. Off-repo as CM8: `external/vehicle-treads/` (or `EO_VEHICLE_TREADS_ROOT`), the asset store by SHA-256. Registration (`automotive/treads.rs`) refuses a body measured on another build or a type's maps present but wrong; unfetched maps leave one note a type. No shader reads them: the game draws as before |
| CM7 measured | The tread face takes the map on 12 bodies: fleet-v4's ten (3 modelled grooves about 3.2 to 3.8 mm deep, 49 mm apart, laid on the map's 3) and fleet-v3's bus and box truck (4 grooves, the map's 4). It stays off on the other 24: fleet-v3's cars and van model 4 grooves 44 mm wide and 8 mm deep (the passenger and light-truck maps have 3), the pickup and the studio cars model a tread pattern. Void ratio: passenger 23.9 %, light truck 34.6 %, bus 22.0 %, inside the sourced ranges (20 to 45 % all-season, 20 to 25 % rib truck) |
| CM7 cost | 18.0 MB in the store (12 PNGs), nothing large in Git (the list 0.18 MB, provenance 0.02 MB, the records 0.06 MB); GLBs unchanged; a bake takes about 5 minutes (two Blender jobs of 16 threads) and gives the same bytes each time |
| CM7 proof | A Blender contact sheet (Cycles; sun 35 degrees up, raking the outboard sidewall; the front wheel turned out 20 degrees as parked; rubber at the records' new colour and roughness 0.7): each type on a fleet body (fleet-v4 sedan, fleet-v4 van, fleet-v3 bus) with and without the maps, the sidewall at 1.2 m and the tread at 1, 5 and 15 m (`~/Code/earth/car-materials-evidence/cm7/sheet/cm7-contact-sheet.png`). At 1 m the maps lay the notches, blocks and sipes on the modelled grooves, and the sidewall's ribs, serrations and size code reading round the tyre with the letters' tops outward; at 5 m only the lateral grooves show; at 15 m nothing differs, which is why LOD1 keeps occlusion only and LOD2 nothing. Seen wrong: the rubber reads mid-grey, near the asphalt (the sheet's flat sky lights the rough lobe; its light is not the game's); diagonal strokes on the bus's ribs come from the render's per-corner coordinates on its 32-sided tyre (the shader projects per pixel); the zig-zag sipes read as bent lines (4 segments); the sidewall's texels are 0.23 mm round the tyre and 0.02 mm across it. Maps from three bakes are byte-identical. No game capture: no shader reads the maps. REJECT stands until CM7's shader half matches tyre photographs |
| CM7 next | The shader work of section 7.2 after CM2; the owner's call on rebuilding the fleet's brake discs at the recorded sizes and on fleet-v3's four-groove tyres (a four-groove passenger map, or tread off as now) |
| Built (CM5) | Branch `vehicles/car-materials-sh-glass` (2026-12-17, from `52053bdb5`), not pushed: `a00762bf0` records, `609fbacc0` shader, `e2f56b1dc` switch. `--car-glass-master`, opt-in and off by default everywhere, with `--car-materials`. Records `eo-agents/data/car-glass.json` (CM2's shape; 10 records, 17 `AG_CG_` constants, joined to `records::SHADER_SETS` and the live reload): light-through head-on by position, windscreen 0.73 (NHTSA 63 FR 37821's example), front side 0.75 (tint-meter readings, 77 % and about 72 %), behind the front doors 0.75 (FMVSS 205), privacy glass on multipurpose vehicles (glass top over 1.5 m) at a 65 % share (CARB) between 0.16 and 0.29, aftermarket film on other cars but buses at a 12 % share (estimate) at 0.32 (Virginia RD375). `eo-agents/src/automotive/glass.rs` builds each model's glass frame from its LOD0 glass: the B-pillar as the driver door's glass's rear edge (else 0.6 of the wheelbase back), the glass top, and whether the body draws each pane as two faces. The frames are group 2 binding 21 (a 256-wide `Rgba32Float` texture), bound with `--car-materials`. The shader (`// sf:CAR_GLASS`, `ag_cg_pane`): each face is side glass by its outward normal (|x| over 0.6, `cm5/tools/classify_check.py` on 13 bodies) and front or behind by the B-pillar, else windscreen or rear window; light-through falls with the angle seen (both faces' Fresnel, path 1 / cos of the refracted angle: 0.73 head-on is 0.650 at a 60 degree rake, NHTSA's example, eo-agents test); a pane drawn as one face takes its second face's reflection in a gain, a pane drawn as two puts the glass on the face toward the eye and CM3's haze on it alone; the cabin's light is scaled by the glass it is seen through (front glass forward of the B-pillar, the car's behind glass aft). A per-car days-since-wash draw (mean 30 days) adds an organic film's roughness (to 0.04) and dried spots' haze (to 0.02), estimates. `ag_cg_damage` is CM11's hook (a laminated windscreen's cracks roughen it in place; a tempered pane fallen out writes a blend of zero, no hole), returning nothing yet. Engine copy: `vehicles/car-materials-sh-glass-engine` `52f4b0795` (from `3d18b9e01`), for the restart join binding 21 needs |
| CM5 proof | Off: the shader text with the switch off is the text at `52053bdb5` byte for byte (eo-render lib test `the_car_glass_compiles_in_and_out`; `cm5/tools/off_text.py`); the frames with binding 21 bound are byte-equal to frames without it, 0 of 57,600 pixels, cars and mixed modules, 13 h and 21.5 h (eo-render `tests/car_glass.rs`). `car_records` (lib 5, integration 2) pass with the new constants. Engine copy: `agent_solid` 72 bodies in 16 views, 0 changed, 0 with black holes; `car_split` 3 of 3; `car_records`; the off byte test. Shared engine, off (`earth_ab.py --files agents_draw.wgsl`, `kit_street`): the same within the engine's repeat noise (mean 0.013 against the repeat's 0.080; the engine's own repeat is not byte-equal today), GPU 24.81 to 24.28 ms (no change above 0.76 ms). On: every module validates (AG_PIPE 0 and 1, the traced maps' variant); the GPU test's six bodies change 3,656 to 4,437 of 57,600 pixels; with the switch on, `agent_solid` keeps 0 changed and 0 holes and `car_split`'s cars module stays byte-equal |
| CM5 not proven | Nothing on screen in the play look yet: binding 21 waits for the engine's restart. Owed: the on path at `kit_street` and the car card at 5 and 15 m, day and night, beside the photographs; the cost with the switch on. With the switch on the mixed module's `--car-split` moves 3 pixels by one f16 step at 13 h (CM1 held it to 2): the same quad-edge drift, a stated on-path difference |
| CM5 open | The windscreen's shade band and its 70 % line (AS-1) are not drawn. The bus's glass has no tint source (drawn clear). Fleet panes classed by their normal spill at edges (the sedan rear window's wrapped edge reads as rear side glass, the same light-through; the minivan's front quarter partly as windscreen, 0.73 for 0.75); the city bus's driver window straddles its B-pillar; the coupe's quarter glass overlaps the split by 2 cm. Film share, film and spot rates are estimates. CM3's wear layer should give each car its days since a wash and its wetness on the GPU; until then the glass draws its own days from the car's hash. Binding 22 is unused |
| Built (CM4) | Branch `vehicles/car-materials-sh-paint` (2026-12-17, from `52053bdb5`), not pushed. `--car-paint-master`, off by default. A flake layer takes the place of the mixed metalness. The lacquer takes its split-sum directional albedo out of the base. The flakes glint from the sun, the sky and the probes, and the street lamps. Orange peel tilts the lacquer's normal and fades out by 4 mm a pixel. The civilian fleet's colours are drawn by sourced shares. SU1 does not exist, so CM4 lands its lobes itself: `agents_car_paint.rs` splices `agents_car_paint.wgsl` and six calls into the cars' copy of look_light and sky_light (agents.rs `agents_city_source_for`), and agents_draw.wgsl's `// sf:CAR_PAINT_DRAW` blocks set the layers. Records: `eo-agents/data/car-paint.json` (`records::SHADER_SETS`, reload.rs `MODULES`) |
| CM4 fit | Offline, `car-materials-evidence/cm4/tools/paint_fit.py`. The model is a GGX lacquer (F0 0.04) over a diffuse plus a Fresnel-weighted flake lobe, fitted in log space. Fit errors (log RMS of f cos, relative L1): EPFL RGL (CC0) entry 35: 0.070, 0.075; 37: 0.50, 0.44; 38: 0.55, 0.53; 40: 0.31, 0.19; 42: 0.33, 0.13. MERL, as an offline target only and never in Git: two-layer-silver 0.35, 0.49; silver-metallic-paint 0.39, 0.47; silver-metallic-paint2 0.46, 0.49; red-metallic-paint 0.42, 0.98; blue-metallic-paint2 0.40, 0.97; green-metallic-paint2 0.38, 0.81; pearl-paint 0.15, 0.15; white-paint 0.29, 0.50; dark-red-paint 0.052, 0.066. Decoder check: EPFL's 18 % grey card 0.045 (albedo 0.16 to 0.17). The single lobe underfits the metallic paints' sharp spikes; a fixed-coat fit was worse (0.10 to 0.66). Shipped: flake share 0.7, roughness 0.42, albedo 0.76 (derived from entry 37); slope 0.18 (derived); density, glint pixel and gain, peel wave and slope are estimates |
| CM4 proof | Off: look_light.wgsl and sky_light.wgsl are unchanged, and agents_draw.wgsl's text is the text before over 202 feature sets (`cm4/tools/car_paint_sf.py`). The cars' frames (CM1's six bodies, 13 h and 21.5 h, cars' and mixed modules) are byte-equal to the base build's, 0 of 57,600 pixels each (`car_records` with `EO_CAR_FRAMES_BEFORE`). earth_ab with the switch off at kit_street and here: "same within the engine's own repeat noise" (0.031 against a repeat of 0.079; the engine's own repeat is never identical there). On: eo-render `car_paint` (both modules compile, 24 to 28 % of the test frame's pixels move, every one finite); lib tests: white furnace 1.0000 at every roughness and angle; glints average to 1 within 4 standard errors over 48 cases, never over the gain, and exactly 1 past the glint pixel; splices find their lines once; the paint compiles into the cars' module alone. earth_ab on against off (scratch switch on, `cm4-paint-on-014130-c0d3`): kit_street changes in 92 areas, all on the cars. On the 3 s clip the frame-to-frame flicker on the changed pixels is 35.90 against 35.75 (ratio 1.004), and pixels that pop only with the paint match those that pop only without it (12,390 against 12,322 a frame) |
| CM4 cost | Not proven: the GPU was shared while timing. kit_street +1.17 ms (1 round, provable 4.43 ms), +2.42 ms (8 rounds, provable 4.37 ms) and +1.99 ms (8 rounds, provable 5.99 ms), the last two flagged "the GPU was shared with other work"; CPU no change above 0.22 ms. Three positive readings suggest a real cost of 1 to 2 ms, over CM3-CM9's shared 0.3 ms: a quiet-GPU timing is owed before the switch goes anywhere, and the lamp loop's per-light glints are the first thing to cut |
| CM4 open | The visual gate stands at REJECT. No card shows sparkle: the 5 m night card's car is a solid pearl-white and the player's car a solid red, so neither has flakes, and the change on them is slight. Owed: a metallic car close under a street lamp at night, and paint brightness and colour against the card photographs' measured range. The fleet shares come from Los Angeles citations: 80.8 % white, black, grey and silver against agents-js.json's 65.0 %; an SF metro figure gives 16.9 % colourful against these 19.2 %. Parked cars keep agents-js.json's weights (cooked with the street, eo-props). A clip close to a car at night would test shimmer harder than kit_street's 10-40 m cars |
| CM4 engine | Branch `vehicles/car-materials-sh-paint-engine` (2026-12-17, from the engine branch `a171db532`), not pushed. `car_paint_master()` reads the resident lab's toggle `car_paint_master` (`earth_ab --toggle car_paint_master=1`); the paint loads nothing of its own, and the fleet's colour shares follow the command-line switch alone. Fixed: the lacquer's energy line rewrote the coat line `--car-rt` splices at, so with the paint on the traced cars turned off (and the lab's rebuild would stop on it); the paint now scales the base on a line of its own before it (test `car_paint_keeps_the_traced_cars`). Off: the cars' frames byte-equal to the engine base's (`car_records`, `car_paint` off, cars' and mixed modules, 13 h and 21.5 h: 0 of 57,600 pixels each); `agent_solid` 0 changed, 0 holes; `car_split`, `car_glass`, `car_lamp_master`, `car_wheel_master` pass. `car_rt`'s pipelines test fails the same way on the base (Metal interrupts the agents' pipeline compile) |
| CM4 sparkle | Same branch, `d7fb44ad2`. Targets: 12 photographs (Wikimedia Commons, CC0 / CC BY / CC BY-SA, look targets only, never in Git; `car-materials-evidence/downloads/cm4-sparkle/SOURCES.md`), measured with `cm4/tools/sparkle_measure.py` (grain: the spread of the paint over its smoothed self; a glint: a spot over 1.5x its surround). s08, maroon metallic in sun, 0.8 mm a pixel: grain 0.089, glints 0.107 a cm² over 1.5x and 0.041 over 2x, peak 1.81x, about 3 px across; box-filtered to the game's 1.46 mm a pixel (1080p, 1 m): grain 0.068, 0.019 a cm², peak 1.57x. s06, silver at 9 m (1.8 mm a pixel): no glints. g13, at night under an LED lamp, 1.3 mm a pixel: grain 0.058, 0.005 a cm²; at 1.46 mm: grain 0.048, none. So sparkle stops reading by about 1.5 to 1.8 mm a pixel. Before the fix (a72342c76), sun at 1 m, 1080p: grain 1.41, half the pixels dark, the 99.9th percentile 9.7x, inside a hard-edged disc. Fix (agents_car_paint.wgsl and the `CAR_PAINT_DRAW` block only): most flakes spread a light over a 0.1 sr cone of their own (`flake_cone`) and 0.33 % are mirrors that see only the light's own solid angle (`flake_mirror`); a cell's glint fades smoothly into the mean as its count falls, never passes the gain, and keeps the mean; the count's normals are GGX like the lobe it shares (they were Beckmann, which made the night flanks grainy); density 2.2e9 a m² (was 4.7e8). Offline (eo-render `car_paint_sparkle_evidence`, `cm4-sparkle/render-1080-v4`, `render-4k-v4`, sheets in `sheets-v4/`), 1080p: sun at 1 m, silver: grain 0.071, 0.061 a cm² over 1.5x, 0.029 over 2x, peak 1.98x; red: 0.063, 0.049 a cm²; 2 m: grain 0.025, none; street lamp at 1 m: grain 0.033 to 0.036, none; 5 m: the plain lobe. 4K at 1 m: grain 0.10 to 0.12, 0.11 to 0.13 a cm² over 1.5x (the photo 0.107), peaks 2.6 to 3.4x (the photo's 1.81x is its lens spreading each glint over about 3 px); lamp grain 0.066 (g13 0.058); sparkle reads to about 2 to 3 m at 4K, 1 to 2 m at 1080p. Live (shared engine, restart #4 plus this branch's hot patch, High, 1080p; a bronze metallic car on Capp Street's east kerb; `cm4-sparkle/live/`, sheets in `live/sheets/`): 13:00 at about 1.3 m: grain 0.057, a few soft glints (about 0.008 a cm² counted by eye, peak 1.65x) on a smooth lobe; at 2 m: grain 0.039, 0.0013 a cm², peak 2.6x; 21:30 under the lamp at 1.3 m: grain 0.025, no glints (as g13). The paint before this fix, live at 2 m at night: grain 0.159 and 0.024 a cm² of salt and pepper; now 0.040 and none. A sentinel that would have scaled the density only if the live compile read the old 4.7e8 left the hood the same within 1 level (`ab-071300-7521` against `ab-070956-e12c`), so the live jobs ran the new records. Off: the cars' frames byte-equal to the engine base's (cars' and mixed modules, 13 h and 21.5 h, 0 of 57,600 pixels); `agent_solid` 0 changed, 0 holes; `car_split` passes; lib tests `car_paint` and `car_records` (10) and eo-agents `paint record` (13) pass. Seen on the way, not CM4's: the default finish (switch off) draws a near-black patch with bright fireflies on a sunlit hood at 1 to 1.3 m, offline and live (live grain 1.15, a quarter of the pixels dark, the 99.9th percentile 14.5x); the paint on removes it |
| CM4 live checks | Shared engine, 13:00, 1080p, High (`cm4-sparkle/live/`). The lacquer keeps its reflection with the paint on: the paint's energy line scales `lit` before the coat's line adds the coat's sky, sun and lamps, and the paint changes no coat input but the orange peel's tilt (rms 0.001). Measured with the lacquer taken out on one side (a throwaway `sky_coat = 0`, never committed; `cm4/tools/coat_measure.py`, display-linear): what the lacquer adds to a dark teal hood from 1.6 m is +0.027 off and +0.069 on (8 % and 30 % of its light), to the bronze one +0.007 and +0.035, at 4 m -0.012 and +0.016, at a door +0.0029 both. Against s08 (CC0), each scaled to its own sunlit asphalt: s08's sky reflection adds 0.21 of the asphalt over its maroon, the teal with the paint 0.24, without it 0.09. What s08 has and the game does not is a sharp image in the lacquer (trees behind the camera, off the screen: the traced coat, `--car-rt`, or the probes), the same with the paint off; sheets `live/coat-sheets/`. The default finish's fireflies (switch off) are `--car-finish`'s flake glints (agents_draw.wgsl `ag_cf_light`: AG_CF_FLAKE_RATE 5100 leaves most cells with no flake, so they take the whole lobe out and clamp to black, a few take n/lam of it), drawn while a pixel spans under AG_CF_GLINT_PX (2 mm): in full to about 1.1 m and gone by about 2.2 m at 1080p, twice that at 4K. Live, the bronze car in the sun's lobe (grain, dark share, 99.9th percentile; off, then on): 1.3 m 1.15, 25 %, 14.5x; 0.057, 0.5 %, 1.26x. 2 m 0.178, 1.5 %, 1.94x; 0.083, 0.1 %, 1.34x (the band by the lobe 0.039 against 0.182 display-linear: 4.7x too dark). 5 m and 10 m the same off and on (panel edges). Sheets `live/firefly-sheets/`. The flakes' one lobe refitted offline (`cm4/tools/paint_fit2.py`, `paint_sweep.py`, `paint_sweep2.py`; EPFL RGL entries 37, 38, 40 and 42, CC0; the lacquer F0 0.04 as drawn): at the shipped 0.42 the log RMS is 0.709, 0.791, 0.481 and 0.391 (mean 0.593); each entry's own best single lobe 0.537 (0.178), 0.549 (0.077), 0.463 (0.102) and 0.389 (0.333); the best common single lobe (0.15 to 0.2) 0.557; two lobes per entry 0.284 (0.151 and 0.469), 0.538, 0.488 and 0.376; the best common pair (0.15 and 0.50) 0.460 with relative L1 0.597 to 0.519 once the lacquer's roughness is refined (`paint_sweep2.py` kept it on an 8-step grid and gave 0.492 with relative L1 rising to 0.785; that was the grid). Then the same sweep across 14 entries, those 4 and MERL's 10 metallic paints (blue, blue2, gold, gold2, gold3, green, green2, red, silver, silver2; CC BY-SA 4.0, offline targets only, nothing from them ships; `cm4/tools/paint_sweep_all.py`, `paint_sweep_mixw.py`, MERL subsampled to 8000 directions; mean log RMS / mean relative L1 over the 14): the shipped 0.42 0.534 / 1.010; each entry's own best single lobe 0.464 / 0.874 (0.08 to 0.64), own best two lobes 0.415 / 0.807. Common single lobes: 0.35 0.589 / 1.327, 0.46 0.527 / 0.936 (better on both on 8 of 14), 0.50 0.530 / 0.807 (relative L1 better on all 14, log RMS on 7), 0.55 0.544 / 0.780, 0.60 0.571 / 0.777. No common single roughness clearly beats 0.42 on both: the log RMS gain is at most 1.3 %, and the sets pull apart (EPFL's best common single is 0.15 to 0.2, MERL's 0.46 to 0.5). The pair 0.15 and 0.50 gives 0.431 / 0.733 (better on both on 11 of 14), but only with the narrow share fitted per paint (0 on 6 of the 14, up to 0.8); with one share for every paint it is worse than 0.42 at every share tried (0.03 to 0.5: 0.565 to 0.685 / 1.121 to 4.302; EPFL alone would take it, 0.480 / 0.536 at 0.3, MERL refuses it, 0.767 / 4.053). So `flake_rough` stays 0.42 and there is no second lobe; a second lobe means a per-paint narrow share, which needs a factory paint's measured BRDF per finish. Cost, `car_paint_master` 0 against 1 on the shared engine, 12 rounds, the GPU not shared: kit_street (ab-093238-2460) 24.972 to 25.063 ms, no change above 0.303 ms, city_rest +0.157 ms (proved to 0.05 ms); the bronze car from 2 m, half the frame (ab-093408-5936, ab-093536-e0e8) +0.545 and +0.371 ms, no change above 0.696 and 0.708 ms, city_rest +0.226 and +0.228 ms (proved to 0.145 and 0.157 ms); the CPU's main thread no change above 0.25, 0.111 and 0.143 ms. At that pose a draw list overflows on both sides, so both leave the same objects out |
| Quality round (2026-12-17) | On `vehicles/car-materials-main` (PR #175): CM5 classifies each vehicle glass pane from its connected geometry in `glass.rs` under `--car-glass-master`, carried in vertex tag bits 24..27 so wrapped edges, tumblehome quarters, the coupe's quarter overlap and the bus's driver window keep their pane's `glass_pane` class in the shader; off path leaves vertices and shader text byte-identical (`car_glass` 2 integration, 4 eo-agents tests, lib compile-in/out test pass; AS-1 shade band still open). CM3 adds behind-wheel/square-back film, parking dings and scuffs, swirl glints, chrome chips, prints at measured GLB handle centres (`car/wear/handles`), a Corolla-derived warmer chalk tint and a finer failed-coat edge; `car_age` 6 lib and `car_wear` 18 integration tests pass, off frames byte-equal (`car_wear_off_frames_*`), cost still owed. CM9 condenses angled decal frames in place instead of sliding them off the panel (taxi words keep their start), adds rear-window frames for four more bodies and feeds `ag_wear_state` into decal age when `--car-wear` compiles in; `car_decals` 6 integration + 8 eo-agents tests pass; studio plate size remains owner-blocked. CM11 slides dented panels along tyres instead of shrinking the move and bounds drawn depth by the crush zone (0.35, ceiling 0.30 m; since 25 December 0.55, still 0.35 from the side, and 0.45 m, with the long triangles cut and the first quarter of the zone going back whole); `car_dents` 4 integration + dent_stream 5 + eo-app dents 4 tests pass. CM4 skips per-light glint work past the footprint and widens orange-peel normal fade to 35-85% of the 4 mm wave; `car_paint` 3 integration and 5 lib tests pass. `--car-split` now treats the dog's ground marks as helpers at the split call, so the opt-in play strip builds the car-only module and receiver like the pre-creature path; `car_split` 3 integration pass, play-look capture/bench owed. CM7 wires the 4K maps' H/B/A channels under `--car-wheel-master` (tread void height/ink, sidewall lettering/ribs, TWI bars on 6 tiles a turn using the recorded TWI/depth constants) and lends CM3 the brake role around its age-layer call so sidewall bloom and tread-new stay CM7's while dirt/marks stay CM3's; `car_wheel_master` 4 integration + 5 lib tests pass, off frames byte-equal, per-car tread wear depth and cost still owed. CI fixes: bit-exact 8-bit sRGB LUT in `eo-agents` for the bound-row hash (Linux/macOS agree), the tiled-GI furnace test's `rt_guide` stub vector signature, and 46 `needs-gpu` lines for the new car tests in `scripts/ci/test-expectations.txt`; Plan checks and GPU tests above pass local, CI re-run pending |
| Next | The shader halves now that CM2's records are in: CM3 (age and dirt), CM4 (paint), CM5 (glass), CM6 (lamps, section 7.1), CM7 (wheels, section 7.2), CM8's masks in the shader, CM9 (stickers, section 6.3) and the rest of CM11's drawing (section 11.4: the dents are drawn, CM11 built; the marks are drawn on `vehicles/car-materials-sh-marks`, round 2's scrapes, chips and glass passed against the photographs, the transfer on dark cars owed), each behind its switch and pixel-equal when off. CM1's owed `car_split` A/B once the shared engine's build-reads probe records builder toggles. Owner decisions 2, 3, 8 and 10, and Display P3 output (CM6). The switch registry is rebuilt once, before any PR |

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

Lamps and lamp covers (CM6, section 6.2 and 5.3):

- 49 CFR 571.108 as of 2025-01-01, eCFR full text (S7, S14.4.1.4.2 J578
  boxes, S14.4.2.2 plastics test).
  <https://www.ecfr.gov/api/versioner/v1/full/2025-01-01/title-49.xml?part=571&section=571.108>
  Its tables are Federal Register images: VI-a ER04DE07.001, VII
  ER04DE07.003, VIII ER08AU11.161, IX ER08AU11.162, XII ER08AU11.164, XIV
  ER08AU11.165, XV ER08AU11.166, XVIII ER04DE07.012, XIX-a ER08AU11.167
  (`https://img.federalregister.gov/<id>/<id>_large.png`), checked against
  49 CFR (10-1-24 edition), govinfo, pp. 454-469.
  <https://www.govinfo.gov/app/collection/cfr>
- Sullivan and Flannagan, "Effects of the Spectra of Innovative Sources in
  Signal Lamps", UMTRI-2000-7, 2000 (red and amber LED and incandescent
  chromaticities). <https://deepblue.lib.umich.edu/bitstream/handle/2027.42/49414/UMTRI-2000-7.pdf>
- Sivak, Schoettle and Flannagan, "Mercury-Free HID Headlamps: Glare and
  Color Rendering", UMTRI-2004-37, 2004 (Fig. 4: halogen and HID
  chromaticities in the SAE white box).
  <https://deepblue.lib.umich.edu/bitstream/2027.42/55201/1/UMTRI-2004-37.pdf>
- Lumileds DS58 (LUXEON Rebel white and PC amber, Table 10 colour bins)
  and DS59 (red-orange and amber, Table 2: red-orange 617 nm dominant).
  <https://lumileds.com/wp-content/uploads/files/DS58.pdf>
- ams-OSRAM, OSLON Black Flat LUW HWQP datasheet v1.12, 2023 (forward
  lighting LED, Cx 0.33, Cy 0.34).
  <https://look.ams-osram.com/m/61223dc82b7731e9/original/LUW-HWQP.pdf>
- CIE 1931 2-degree colour-matching functions, CIE 2019, CC BY-SA 4.0
  (the spectral locus in the evidence script only).
  <https://doi.org/10.25039/CIE.DS.xvudnb9b>
- AAA Automotive Engineering, "Headlamp Lens Deterioration", 2018.
  <https://www.aaa.com/AAA/common/AAR/files/Headlamp-Lens-Deterioration.pdf>
- ISAL 2025 proceedings (TU Darmstadt, CC BY 4.0), Table 1: recycled
  headlamp-cover polycarbonate by build year. <https://d-nb.info/1379639794/34>
- Haubrich, Mordhorst and Slocum, "Radiation Curable Hardcoats with
  Generally Improved Weathering Performance", RadTech 2012.
  <https://radtech.org/proceedings/2012/papers/Session%201%20-%20Weathering%20%26%20Exterior/JHaubrich_Lubrizol.pdf>
- Q-Lab, "Outdoor Weathering Exposure Procedures", technical bulletin
  LL-9025. <https://www.q-lab.com/sites/default/files/Technical%20Bulletins/LL-9025_Outdoor_Weathering_Exposure_Procedures_Technical_Bulletin.pdf>
- Frenzel et al., Applied Sciences 15(19) 10361, 2025, CC BY 4.0 (ASTM
  E313 yellowness with D65 and 10-degree coefficients).
  <https://www.mdpi.com/2076-3417/15/19/10361>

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
