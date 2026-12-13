# Vegetation: photoreal plants, anywhere on Earth

Status: plan only, written 2026-12-03; growth over time, every tree its
own and the algorithm choice (sections 4.10-4.12) added 2026-12-05.
Nothing here is built. The code was
read at `origin/main` `cf1c3826`. The plan starts on the true 1:1 line
(`world/true-scale-1to1`) and plugs into the planet-scale plan
(`PLANET-SCALE-PLAN.md`, commit `d19dd645`, not yet on `main`: it is on
the local branch `integrate/aaa-photoreal` only, and is cited here by name
and section until it lands). The visual gate's recorded verdict is
**REJECT**, and nothing in this plan changes it.

Since 2026-12-09, repairs and V0 slices are being built on the branch
`claude/vegetation-flat-plants-49f21c`, which is not on `main`. Section 12
has their status and the guide for an agent who takes the work over.

How to read the numbers:

- **Measured** means read in the code or data at that commit, or measured on
  matched captures of it. A number from an earlier build is marked †.
- **Sourced** means taken from a publisher's own page or a paper, cited by
  author and year.
- **Estimate** or **proposal** means a design figure of this plan. Each one
  names the step that measures it.

## Goal

1. **A plant in the game holds up beside a photograph of the same plant** at
   arm's length, across a street, inside a park, on a hill 2 km away and
   from the air, in sun, shade, wind and every season, and as it ages.
   The judge is the visual gate, not this plan.
2. **The same code, formats and budgets draw vegetation anywhere on Earth**
   from open data with recorded licences. San Francisco is the surveyed
   island. It is data, never a special case in code.
3. **A plant exists for the whole game,** not only for the renderer:
   physics, the server, people, animals and sound read the same plants.
4. **The frame stays inside stated budgets** on every bench path, with a
   line of its own for vegetation
   ([native/README.md](../native/README.md#performance-target)).

Out of scope here, each with its own plan or a later one: kelp and other
sea plants (the ocean plan); house plants indoors (the house plans); play
that changes plants, such as felling, planting and fire. The record leaves
room for that last one: a runtime exception is the same record as a surveyed
one.

This plan covers eleven things:

1. Where we start.
2. What photoreal takes, and how it is judged.
3. The vegetation record: where plants are, and what they are.
4. The plant library: how a plant is made, how it ages, and what makes
   each one its own.
5. Drawing it: levels, light, shadow, ground, wind, seasons and budgets.
6. Physical presence.
7. Data sources and licences.
8. The steps, in order.
9. The risks.
10. The decisions the owner must make.
11. The next deliverable.

## Summary

- **The fault is structure, not colour.** Three blind rounds of the AI
  critic panel scored game frames 35-44 of 100 and photographs 80-94, and
  picked the photograph out every time. Colour and exposure switches moved
  the vegetation items by at most 0.25 of 5. The game's own trees, path
  traced offline, still look made: flat sprays on the crown shell, two leaf
  cards per species, branches that are separate tubes.
- **The largest single faults have numbers:**
  - the ground under a crown receives 97 % of the open-sky light;
  - a park draws about 10 % canopy cover where the survey we already ship
    has about 60 %;
  - lawn blades are 11-17 mm wide where real ones are 2-5 mm;
  - six grown taxa cover a third of the street trees, and a 423-row species
    table ships unused.
- **One plant layer answers four questions for any cell on Earth:** which
  plants stand here, what canopy is overhead, what covers the ground, and
  what season it is. The renderer, physics, the server, life and sound all
  read it.
- **The record is a procedural base plus measured exceptions.** A coarse
  cell gives canopy height, cover and a species mix, and the client scatters
  plants from a deterministic pattern. A surveyed tree is a record of about 12
  bytes that replaces the base around it. San Francisco's 136,595 inventory
  trees are about 1.6 MB.
- **One growth engine makes every plant.** 26 archetypes cover the Earth's
  growth forms, and San Francisco needs about 17. A trait row per species
  sets them. Leaves grow on their own twig nodes, wood is one welded
  surface, and every coarser level is baked from the level above, so a leaf
  is attached at every distance by construction.
- **What repeats is below branch scale, as on a real tree.** Leaves, shoots
  and small branches are shared per kind of plant. The trunk and main limbs
  are grown per plant near the camera and drawn from a pool beyond it. A
  rule keeps neighbours from sharing a form. The first tree is cooked whole,
  and shared parts arrive only after a blind test shows nobody can tell.
- **Light is half of the look.** One two-sided leaf model for every level
  and for grass, every plant casting at every distance, and a canopy map
  that shades the ground under trees. Shade under trees is the cheapest
  early step: it needs no new asset.
- **The whole-Earth test runs in San Francisco.** Draw the city from global
  data alone, with every survey hidden, and compare it with the surveyed
  city. If global data cannot draw a believable San Francisco, it cannot
  draw a city nobody surveyed.
- **All land gets a coarse stand tile, about 1 kB per km².** Detail is
  published only where a player can walk at street level.
- **The data stack is open and commercial.** Eight global layers come to
  about 0.41 TB. The sources that are non-commercial, no-derivatives or
  unlicensed are listed with their substitutes.
- **Every tree is its own, and trees age with the date** (sections
  4.10-4.12). A tree's form is a function of its id, its record and the
  date, so nothing is stored or simulated per tree, and the planting dates
  already ship. Every plant drawn within about 155 m gets its own trunk and
  limbs; leaves and shoots stay shared. Growth runs on workers, about once a
  year per tree at the real calendar and capped under a faster one, and adds
  nothing to the frame. No new algorithm: the planned engine is made stable
  from year to year, and V3 tests it.
- **Vegetation has no frame line today,** and play's look already runs
  12-16 ms against the 10 ms rule. No vegetation cost has ever been
  isolated. The plan proposes 1.3 ms at `medium` and 2.5 ms at `high`, and
  the first step measures before anything is built.
- **Fourteen steps, V0 to V13,** each behind a switch, each with a
  measurement. The first eleven are in San Francisco.
  - V0 measures, and runs three cheap experiments that can each change the
    plan: what a real leaf costs, how well global data describes the city,
    and whether people take the offline tree for a photograph.
  - V2 is three repairs to what is drawn today, before any new tree: shade
    under trees, far trees that match near ones, and parks drawn from
    measured crowns. They need no new asset.
  - V3 is one tree right in the game, and V4 is every species.
  - The new tree starts with the three species of the gate's corridor and
    widens only after people have judged it.

## 1. Where we start (2026-12-03)

Everything in this section was read in `origin/main` at `cf1c3826`, or
measured on captures of it in play's look at 1920x1080. Those captures still
use the 1.25 ground plan; the 1:1 world is on branches. A number taken on an
earlier build is marked †.

### How it looks

Three blind rounds of the AI critic panel put photographs and game frames
side by side. The panel is an internal signal, not the gate.

| Round | Photos (of 100) | Game (of 100) | Vegetation items, photos (of 5) | Vegetation items, game (of 5) | Photo picked out |
| --- | --- | --- | --- | --- | --- |
| Dry run, 2026-11-28 † | 94.3 | 39.5-43.7 | 4.80 | 1.77-2.02 | 10 of 10 sets |
| r1 † | 80.4 | 35.3-36.5 | 4.64 | 1.78-1.84 | 25 of 25 sets |
| r2 † | 85.1 | 36.2-37.3 | 4.68 | 1.88-1.94 | 25 of 25 sets |

- Across the three rounds, colour and exposure switches moved the vegetation
  items by at most 0.25 of 5. The panel objects to geometry and content, not
  to colour.
- The game's own trees were path traced offline (2026-11-29 †). They still
  look computer-made. The fault is the structure of the asset (flat sprays
  laid along the crown shell, large holes, two leaf cards per species), not
  texture resolution and not the shading.

The faults, ranked from matched game frames and open photographs of San
Francisco:

| # | Fault | Measured in the game | The same thing in photographs or survey data |
| --- | --- | --- | --- |
| 1 | **Tree structure and outline.** Every broadleaf is one recipe: a thin straight pole, a few straight sticks, leaf clumps at the ends | Variants differ by 8 % in height, 12 % in spread and 7 % in tint | The 24 inventory records of one block span trunks of 3-15 in, heights of 3.2-14.9 m and crowns of 2.7-14.5 m |
| 2 | **Leaves are flat cards** laid on the crown shell. No single leaf can be seen at 5-15 m | 45-49 % of crown-edge pixels are hard one-pixel steps †. Two leaf cards per species, repeated 550-1,135 times | 4-5 % in path-traced renders of the same trees † |
| 3 | **Parks and forests are lawn with a few small trees** | Golden Gate Park by default: about 16 trees per hectare and about 10 % crown cover | The 2 m height survey already shipped for the same park: 7,922 crowns, median height 23 m, about 60 % cover |
| 4 | **No crown shadow on the ground, and black blades under palms** | The ground under a crown receives 97 % of the open-sky light. Lawn blades in crown shade are 16-30 times darker than the ground they stand on | Real shaded lawn is 0.13 of the sunlit lawn. A sidewalk in tree shade is about 11 times darker than in sun |
| 5 | **Trunk, bark and ground contact.** Constant-diameter cylinders with stretched bark, no root flare, wells as plain dark squares | Not measured | Leaning trunks that swell at the foot, in soil wells with lifted paving and litter |
| 6 | **Leaf lighting.** Crowns are flat-lit or near black; backlit trees have no glowing rim | 0.93 EV between sun and shade inside one crown †. Sunlit leaf lightness 0.47 and chroma 0.031-0.053 (Oklab) † | 2.67 EV over 32 approved photos. Lightness 0.60, chroma 0.056-0.075 |
| 7 | **The lawn is one uniform carpet** | Red/green 0.71-0.78, Oklab hue 129-131, 0 % straw. Blades 11-17 mm wide at 363 per m² | Red/green 0.90-1.12, hue 97-125, 14-93 % straw blocks. Blades 2-5 mm wide |
| 8 | **Hill scrub and hill ground.** Dark blobs carrying blurred cards; no cured grass, bare rock or trails | Twin Peaks on 19 July: red/green 0.81 (green) | Unirrigated San Francisco grass: red/green 1.11-1.15 (straw), already in April |
| 9 | **Whole layers are missing:** understory, hedges, shrub beds, vines, planters, leaf litter | None is drawn | Every house front on the reference street has shrubs, hedges and small trees |
| 10 | **No distant canopy.** Far rows dissolve into puffs; parks and hills are smooth domes | The tree list ends and woodland becomes paint in the terrain shader | A continuous forest ridge with a ragged outline; trees fill the gaps between buildings |
| 11 | **Species variety** | Six grown taxa cover 32.7 % of the street trees; the rest draw as 8 forms | The shipped species table has 423 rows |
| 12-18 | Crown density (see-through or solid); branch joints and leaf attachment; tree shadows (blobby, barely darker than sun); palms (stiff ribbons, clones); colour (each tree a different flat green); street-tree size against buildings; planters and crack weeds | | |

### Trees

- **Two generators, and neither reads the species table.**
  - `--arbor` (v1) grows six hero taxa: 16 variants each at 3 levels, 288
    forms. It covers 42,526 of the 129,869 list trees (32.7 %). Routing is
    by genus class, so every fig draws as one fig.
  - Everything else is a port of an open preset generator: 67.3 % of the
    street trees and every park, coastal and yard tree. It has 8 street
    forms in use, 4 generic leaf sprigs and 1 bark.
  - Both draw each branch as a separate open tube, and both lay leaf cards
    on the crown shell rather than on twigs.
- **A 423-row species table ships and nothing grows from it.**
  `eo-props/data/sf-tree-species-v1.json` gives each species an archetype
  (12 names), habit, pruning, leaf, bark group, flowers, fruit and
  phenology, each field marked as referenced or inferred. About 75 rows
  cover 90 % of the trees. Today the table only picks one of the 8 legacy
  forms.
- **Species are compiled in:** a six-value enum, and a slot in the upper
  byte of a u16 that holds at most 15 taxa.
- **Only decurrent broadleaf street trees have a growth rule.** The table
  assigns palm, conifer, eucalypt, weeping, columnar and multi-stem
  archetypes to about 21 % of the trees; none of them has one.
- **Palms are not generated.** Street palms draw one model, made by a
  text-to-3D service whose terms are not recorded, for every palm species.
- **Sizes.** 26.6 % of the trees carry a placeholder trunk diameter. Sizes
  come from 95 urban allometry equations for U.S. cities, matched to the
  tree's own species for 55 % of them.
- **Twelve vegetation switches that play's look turns on draw nothing.**
  Their code never landed. The trait, region and wind modules
  (`veg_traits.rs`, `veg_region.rs`, `veg_wind.rs`) are empty.

- **No tree changes with time.** The list's planting dates are read
  (`TreeRow::planted` in `eo-data`), and the urban tree database's young
  trees by year (`Young::by_age`) size placeholder trunks under
  `--young-trees`. No form reads the date, and the city's trees share a
  small mesh set: 288 grown forms and 8 legacy street forms.

### Leaves and light

- **Two unrelated leaf paths.** A legacy matte path (one albedo for both
  faces, no normal map, a non-physical wrap term) draws 68 % of the trees
  and all park, yard and palm foliage. `--leaf-pbr` draws the six hero taxa
  in play's look.
- **Edges.** One alpha test at 0.42. No multisampling, no
  alpha-to-coverage, no hashed alpha, and no motion vectors for moving
  leaves, so the temporal resolve smears or flickers them.
- **Crown light is a heuristic.** The sky-visibility channel holds 0. The
  ambient volume has no tree occluders. The ray-traced sun visibility has
  no park specimens in it, which is the cause of fault 4.
- **Wind.** One height-weighted sway per tree. Impostors do not move.
- **Season.** One coastal California grass curve. No tree reads the date:
  the 28 % of street trees that are deciduous or semi-deciduous never
  change.
- **Place-specific code sits in shaders:** a discard box at fixed
  coordinates, palm detection by an exact tint value.

### Ground cover

- **Seven unrelated layers**, each with its own placement, models, light
  and wind:
  1. terrain-shader turf, cover and bare ground;
  2. GPU lawn blades on mapped lawns, out to 44 m;
  3. meadow, annual grass and scrub patches planted on the CPU, out to
     110 m;
  4. 17 generated street plant species;
  5. a rear-yard lidar pilot (one area);
  6. a hand-surveyed park set (off);
  7. painted litter.
- **Lawn blades.** 363 blades per m² near the camera, 11-17 mm wide. The
  whole city is prebuilt at start: 8,443 chunks, 136 MB, 6.9-7.7 s.
- **The cover class is an 8 m vertex colour** that shaders infer again by
  colour thresholds.
- **Scrub** is seven forms of dark displaced spheres carrying flat sprig
  cards. It is gone at 110 m.

### Parks, forests and hills

- **Five unconnected placement sources:** a 14 m lattice inside OSM park
  polygons, coastal stands, hill-park lidar (16,187 crowns in nine parks),
  an opt-in park survey, and hand lists.
- **17 preset meshes** stretched per instance draw all of them. The species
  inside a park is guessed from the crown's aspect ratio and noise.
- **Measured stand density is far above the default:** lidar gives 36
  crowns per hectare in the west of Golden Gate Park and 39 on Mount
  Davidson, against about 16 from the lattice.
- **A citywide 2 m height map (CC BY 4.0) is already pinned** and is used
  for one park polygon only.

### Distance

- **Levels switch by distance** (70, 200 and 360 m), and each level is a
  different object.
- **Impostors** are 8x8 views at 64 px, baked from the far form. The
  three-view blend is cut at 0.5, which keeps 41-60 % of the outline, so
  crowns thin with distance.
- **No canopy tier.** About 155,000 far records stay resident for the whole
  city (cap 262,144). Past the tree list, woodland is paint.
- **Fixed limits.**
  - Instances stream per 128 m tile into one arena of 131,072 slots shared
    with all street furniture.
  - The props library is built once at start: 1,248 meshes of a 1,280
    fast-path limit. One more hero species adds 36.
  - Metal has no indirect-count draw, so every indirect command is its own
    draw.
- **Shadows.** Three cascades of 3,072 px reach 160 m. The near tree form
  never casts.

### Data

- **Every vegetation input is San Francisco-only:** two municipal tree
  lists, OSM greens, a U.S.-only aerial classifier (canopy recall 0.66) and
  U.S. lidar.
- **The two tree lists are one survey at two dates.** The drawn list holds
  129,869 trees and is compiled into the binary. The inventory holds 136,595
  records with species and trunk diameter. They are joined at start by the
  nearest point within 1 m.
- **Seeds come from list order and scaled game metres.** A re-export, the
  1:1 change or the true projection reshuffles every tree.
- **The cook cannot be re-run from the repository** for another place, nor
  fully for San Francisco.
- **The 1:1 branch does not rescale the 14 m park lattice**, so density per
  real hectare falls by a factor of 1.56 there, and it does not re-key the
  hashes.

### Physical presence

- **Plants exist only for the renderer.** There is no trunk, hedge or
  planter collider. The player, vehicles and the camera pass through them.
- **`eo-player`, `eo-server`, `eo-sim` and `eo-audio` cannot reach plant
  placement**, because none of them depends on `eo-props`. Pigeons, dogs
  and sound read land cover as coarse grids.
- **The street solver already computes planting strips, tree wells and
  hedges** (`eo-streetscape`'s roadside zones). Nothing draws them.

### Cost and process

- **Play's look is over budget before any of this.** `street_walk` 13.18 ms,
  `kit_street` 13.00, `sidewalk_walk` 12.98, `park` 12.06, `city_overview`
  16.37, against the 10 ms rule. The bench checks it against the tier's
  16.6 ms.
- **Vegetation cost has never been isolated.** There is no GPU timer around
  it and no drawn counts. `veg-budget.json` has every measurement null. The
  0.6 ms "cars and props" line holds all vegetation.
- **Whole-frame timing cannot judge a vegetation line.** On the shared dev
  machine two runs of one side differed by 3.2 ms on `street_walk`, more
  than any line proposed here. All 40 GPU timer slots serve other passes.
- **No enforced bench path walks a park, a forest or a hill.** `park` is a
  paved square.
- **Switches.** 36 vegetation switch names are read in 8 tables across the
  app. The capture manifest's look digest does not provably cover them, so
  two captures can share a digest and differ in vegetation.
- **The capture noise floor is known:** the same binary captured twice
  differs by at most 0.04 in mean absolute difference on a static card.
- **The gate cannot judge vegetation.** It has no vegetation card and no
  vegetation line in its rubric, and it has never been run on the native
  build.
- **The vegetation photo library is gone from its folder.** The 13
  vegetation cards are noon, clear, eye-level stills at stale positions in
  game metres.
- **No structural metric exists:** nothing measures canopy cover, tree
  height, stems per area or leaf attachment.

### Work in flight

None of this is on `main`. This plan builds on it; it does not restart it.

Most of it is not on `origin` either. On 2026-12-03 these branches existed
on one disk only, and that disk had 44 GB free: `integrate/aaa-photoreal`
(371 commits ahead of `origin/main`), `world/true-scale-1to1` (14),
`vegetation/arbor3` (7), `vegetation/arbor2` (5) and the planet plan's
branch (1). The leaf generator is not in any branch.

| Work | Where | State |
| --- | --- | --- |
| Grown trees: space colonization, pipe-model radii, collared joins, leaf fall | `vegetation/arbor2` (`e6079a96`) | Off by default. Six taxa. The owner's verdict on its last round: still fake, leaves do not attach |
| Hero pollarded plane, grown to every leaf, wood welded into one surface | `vegetation/arbor3` (`7437eda2`) | Stages 1-2 of 7 of its port plan. Offline path-traced renders exist (round 11, no blind verdict); nothing is in the game. Leaf stalks sit within 3 mm of the wood |
| Procedural leaf generator | An untracked script | Ten species written by hand. Reviewers preferred it 30-0 over the old leaves and rated its realism about 5 of 10 |
| Clumped narrow-blade lawn (`--turf-sward`) and statistical natural ground (`--natural-ground`) | `integrate/aaa-photoreal` (local only) | Off. Captured at the withdrawn 1.25 scale. No verdict |
| Park assets and 4K textures | `origin/feat/aaa-park-assets`, `origin/feat/park-4k-pbr-textures` | Opt-in. One-place assets, about 671 MB of VRAM for one park |
| Rear-yard and lot plants from lidar | `--yard-lidar-trees` on `main`, more on `yards/photoreal` | A pilot in one area |
| True 1:1 scale | `world/true-scale-1to1`, `aaa/base11` | The owner has decided on it. Not on `main` |
| Planet-scale coordinates and streaming | `PLANET-SCALE-PLAN.md` on its branch | Plan only |
| Species photo review | Outside the repository | 155 of 315 species reviewed |
| Light balance and canopy light | `wip/aaa-bounce-light-2026-12-04` (`--light-balance`), `wip/canopy-light` | Local only. Not judged at 1:1 |

## 2. What photoreal takes, and how it is judged

### 2.1 What a photoreal frame shows

Each row is something a reviewer sees in a photograph and does not see in the
game. The fix for almost every row is geometry, content or light. None is
fixed by colour grading.

| What the eye checks | Why the game fails it today | What delivers it | Step |
| --- | --- | --- | --- |
| **Structure.** Tapering limbs that grow out of each other, lean, forks at different heights, dead twigs, a different outline for every tree | One recipe of straight sticks; separate tubes; variants differ by a few per cent | One growth engine that grows wood as one surface from the root flare to the twig, driven by species traits, site and a seed per plant | V3, V4 |
| **Leaves.** Thousands of separate leaves on visible twigs, a soft feathered outline, dark gaps between sprays | Cards on the crown shell; 45-49 % hard edge steps | Real leaf geometry on twig nodes near the camera. Every coarser level is baked from the same shoots, so a leaf is attached at every distance | V3 |
| **Light in the crown.** Bright sunlit tops, glowing backlit edges, a deep interior: 2-3 stops inside one tree | A matte path, a heuristic crown tone, no sky occlusion | One two-sided leaf model with transmission, bounded by measured reflectance. Sky visibility and depth in the crown baked by the generator and carried by every level | V3 |
| **Shadows from plants.** A soft dark pool under a crown, sun flecks, long shadows across walls and roads | The near form does not cast; the ground under a crown sees 97 % of the sky | Every plant casts at every distance. A canopy map darkens ground, walls and grass under trees | V2 |
| **Trunk and ground contact.** Root flare, a soil well with litter and weeds, lifted paving, a contact shadow | A cylinder through a flat panel | A contact shadow and collar shade at every trunk. The generator grows the flare. The street cook cuts the well | V2, V4, V7 |
| **Layers.** Grass, shrubs, saplings, mid trunks, high crowns and hazed trees behind, all in one view | Lawn and one sparse row | Stands built from measured canopy height and cover, with understory, shrubs, dead wood and litter from the same record | V2, V5 |
| **Ground.** Grass that hides the soil, mixed lengths, green and straw in one clump, clover, worn paths, soft edges | 11-17 mm blades on a uniform carpet; seven layers that do not agree | One ground generator on the GPU, fed by one ground field | V6 |
| **Distance.** Vegetation fills every gap between buildings; forest keeps its ragged outline and its light to the horizon | The tree list ends; woodland is paint | Impostors baked from the full plant, then a canopy surface built from canopy height | V2, V3, V5 |
| **Variety and species.** A cypress, a eucalyptus, a pollard and a palm are each recognisable; no two neighbours match | 6 grown taxa, 8 legacy forms | Archetypes for every growth form; a trait row per species; a rule that neighbours never share a form | V4 |
| **Plants in the street.** Hedges, planters, vines on walls, weeds in cracks, branches in front of signs and wires | None drawn, or flat decals | The street solver's planting zones and the yard survey drawn by the same generators | V7 |
| **Motion.** Trunks sway slowly, branches faster, leaves flutter; gusts cross a lawn as a front | One sway per tree; far trees are frozen | One wind field. Per-branch motion from the generator's own skeleton | V8 |
| **Stability.** No shimmer on leaf edges, no pop when a tree changes level | An alpha test with no motion vectors; levels are different objects | Hashed alpha or alpha-to-coverage with motion vectors. Levels that are the same plant, cross-faded at a fixed screen size | V3 |
| **Season and age.** Leaf-out, autumn colour, bare branches, cured grass, fallen leaves in the gutter; old and young trees side by side | One grass curve; no tree reads the date | A season state per place and species. Leaf colour from pigments, so a season is a drift in pigment, not a new texture | V8 |
| **Colour.** One species is one family of greens, warm in sun and cool in shade, with dry material mixed in | Each tree a different flat green; lawn hue 129-131 | Colour comes out of measured leaf reflectance and the light model. It is checked against photo bands, never tuned by eye per tree | V3, V6 |

### 2.2 The gate

The visual gate's recorded verdict is **REJECT**. Nothing in this plan
changes it, and no step below claims a look. It changes only through a new
review round under [VISUAL_QUALITY_GATE.md](VISUAL_QUALITY_GATE.md): at
least five independent reviewers, the gate's eight scene cards, a weighted
mean of at least 82 of 100 with no dimension below its floor, and two
consecutive rounds for the AAA-level label. The AI critic panel stays an
internal signal.

Three things in the gate shape this plan:

- **The gate judges a scene, not an asset.** Vegetation is assessed together
  with buildings, streets, vehicles and people under the same light. A tree
  approved on its own proves nothing. So every look step is captured on the
  gate's cards as well as on its own.
- **The gate's next milestone is depth before breadth:** one walkable
  150-250 m corridor at the Ferry Building that passes all eight cards,
  before coverage widens. The inventory has 122 trees within 200 m of the
  Ferry Building, of three species: 77 London planes, 35 Canary Island date
  palms and 10 Indian laurel figs. Steps V3 and V4 take those three first.
  The whole-Earth steps are data and plumbing. None of them is a visual
  pass, and none becomes a default ahead of that milestone.
- **The gate has no vegetation card and no vegetation line in its rubric**
  (section 1, "Cost and process"). This plan does not edit the gate. Step V0
  drafts an addendum for the owner (decision VO3): vegetation cards beside
  the eight, and where plants are scored. Until the owner adopts it,
  vegetation is judged inside the eight cards as they stand.

**A card set for vegetation.** Every pose is a latitude, a longitude and a
height above ground, so it survives the 1:1 change, the true projection and
any other city. Each card has one owner-approved, openly licensed photograph
matched in place, lens, month and hour. The photographs serve measurement
and the internal panel. A gate round pairs a card with a category brief, as
the gate requires, never with an image.

| Card | What it catches |
| --- | --- |
| Near leaf, 0.5-1 m | Leaf, stalk and twig join |
| Single tree, 15-20 m | Structure, crown light, trunk and ground contact |
| Street row along the kerb, at least 8 trees | Repetition, size against buildings |
| Park interior, under canopy | Layers, shade, understory |
| Forest edge | Tree wall, edge shrubs, depth |
| Hill at 0.5-2 km | Distant canopy, scrub, cured grass |
| Lawn at 1 m and at 4 m | Blade width, density, patchiness |
| Golden-hour backlight | Transmission, rim light |
| Overcast | Form without sun |
| Aerial over canopy, 150-300 m | Cover between buildings, crown variety |
| Trunk at 2-3 m | Bark relief, flare, ground contact, age and damage |
| Blossom row in spring | Flowers as organs, season |
| Bare deciduous tree in January | Winter structure, twig density |
| Street tree after rain | Wet leaves and bark |
| Crown under a street lamp at night | Night light through leaves |
| Wind clip, 10 s | Motion, flicker |
| Walk-through clip, 20 s across two level hand-overs | Pops |

**Signals that can fail a step but never pass one.** These are numbers, not
approval:

- **Structure against data,** per 100 m cell: canopy cover and height
  quantiles against lidar or the height map; stems per hectare against the
  inventory.
- **Attachment,** on the mesh: every leaf stalk ends on drawn wood within
  5 mm at the nearest level; every card hangs on the node of the shoot it
  was baked from.
- **Repetition:** the share of trees in a row whose outline matches a
  neighbour's.
- **Image measures already on record:** hard edge steps, the sun-to-shade
  gap inside a crown, shade over sun on the ground, lawn red/green and straw
  share, blade width, sunlit leaf against sky and against sidewalk as
  within-frame ratios (absolute Oklab bands are retired: see VR20).
- **Clips:** flicker energy, and the frame-to-frame change inside the
  vegetation mask at a hand-over.

**A pass rule written before capture.** For a step to become a default:

1. "After" beats "before" on a sign test at p <= 0.05 over cards x
   reviewers.
2. No card where a majority prefers "before".
3. No new critical artefact: a pop, a detached leaf, a floating trunk,
   visible tiling.
4. Every bench path keeps its envelope (section 5.9), and the plain default
   is unchanged with the switch off.
5. The report states the photo-detection rate as the distance still to go,
   and states REJECT.

Who the reviewers are for rule 1 is decision VO3. Where a step changes the
look, [AGENTS.md](../AGENTS.md#kill-switches) requires review under the
gate before it becomes a default: independent reviewers, blind, with labels
revealed only after every form is locked.

## 3. The vegetation record: where plants are, and what they are

### 3.1 One plant layer, four questions

A plant layer sits below the renderer, physics, the simulation, audio and the
server (a new crate, decision VO1). It answers four questions for any cell on
Earth, with the same answer on every machine:

| Query | Returns | Read by |
| --- | --- | --- |
| `plants_in(cell)` | Every tree, shrub and large herb standing in the cell: identity, position, species, height, crown radius, trunk diameter, age class, management state | The renderer, colliders, perches for birds, trees for dogs, sound emitters |
| `canopy_at(point)` | Canopy cover, canopy top height and leaf state above the point | The canopy map, sky occlusion, rain shelter, sound, lines of sight |
| `ground_at(point)` | The ground-cover mix: class shares, height, density, cure, wear, substrate | The ground generator, footsteps, tyre grip |
| `season_at(point, date)` | Leaf-out, colour-turn and leaf-fall fractions, grass cure, snow | Every vegetation shader, leaf litter, sound |

Each answer is a pure function of the record, the cell id and the world
date. No query may read the camera, the frame, a level of detail or the
order of a list. This is what makes the server, the client and a second
client agree on where a trunk stands.

### 3.2 Base and exceptions

Every whole-Earth system reviewed for this plan stores vegetation the same
way, and the ones that did not could not scale:

- **The base is procedural.** A coarse key selects a species mix and a
  density; the client scatters plants per cell from a deterministic pattern.
- **Measured plants are exceptions.** A surveyed or detected plant is a
  short record that replaces the base around it.

Instance lists for forests do not scale. The Earth has about 3 trillion
trees; at 6 bytes each that is about 18 TB before any level of detail.

Rules:

- An exception suppresses base candidates within its crown radius, or 2 m,
  whichever is larger.
- **An exception is a point, a line or a polygon.** A tree is a point. A
  hedge or a row of trees is a line with a species, a height and a spacing.
  A bed, an orchard or a vineyard is a polygon with a pattern: spacing, row
  direction and an ecotope. Lines and polygons keep whole-Earth cases small:
  an orchard is one record, not 4,000.
- **Class-complete bits.** An identity cell carries one bit per class
  (street trees, park trees, hedges, beds). Where a survey is complete for a
  class, its bit is set and the base for that class is off in that cell.
- **Rule-made plants use the same record.** Where a street has no survey,
  the street cook may place trees by rule. They enter as exceptions with the
  source class "rule", so the renderer, physics and the server see no
  difference. The rule's values come from the standards table or from
  survey data, never from literals (decision VO16). Where the rule reads
  street geometry from OSM, its plants are computed on the client and never
  published, so no published table is derived from ODbL data.
- An exception whose place now has zero canopy height in a newer raster
  expires. The newer of survey and raster wins.

A point exception is about 12 bytes. A proposed layout, which step V1
fixes with round-trip tests:

| Field | Bits | Range and step |
| --- | ---: | --- |
| Position inside the identity cell, per axis | 11 + 11 | About 0.07 m on a 141 m cell |
| Height | 9 | 0.25 m steps, to 127 m |
| Crown radius | 8 | 0.1 m steps, to 25.5 m |
| Trunk diameter | 10 | 1 cm steps, to 10.2 m |
| Species, an index into the cell's palette | 8 | 256 species per cell |
| Hash of the source's own key | 32 | Unique inside the cell; the cook fails on a collision |
| Home direction: none or one of the eight neighbouring cells | 4 | |
| Flags: source class, confidence, landmark | 3 | |

San Francisco's 136,595 inventory trees are then about 1.6 MB.

- **A corrected position may cross into another cell.** The record moves to
  the cell that contains its point, as section 3.3 requires. Its id stays
  (first home cell, key hash): the home direction field names the
  neighbouring cell it came from. A tree that moves further than one cell is
  a new tree.
- **Several sources describe the same tree.** The inventory, crowns
  segmented from the height map, lidar crowns and map nodes are merged in
  that order of priority. Two points of different sources within a match
  radius (a proposal: half the smaller crown radius, at least 1 m) are one
  tree. The higher-priority source gives the tree its values, but the first
  key the tree had stays its id, and later keys are recorded as aliases, so
  a lidar-only tree keeps its form when the inventory lists it. Two points
  of one source within the radius are not merged: they are reported for
  review. Today 1,947 trees of the city's lists stand within 1 m of another;
  the merge reports every pair it joins or flags.
- **A tree removed from a source is a tombstone,** not a missing row. A cell
  publishes deltas against its previous version: added, moved, removed. A
  tombstone suppresses the base as the tree did, until a newer raster shows
  the ground open.

### 3.3 Identity and seeds

Today a tree's seed comes from its place in a list and from scaled game
metres. A re-export, the 1:1 change or the true projection gives every tree
in the city a different shape.

- **Identity cell.** Inside a build region it is the region's 128 m tile.
  Outside, it is the level-16 cube cell (about 141 m). It never depends on
  the level being drawn.
- **Plant id = (identity cell, slot).**
  - For a base plant the slot is its index in the cell's candidate pattern.
  - For an exception the slot is a hash of the source's own key, for example
    the inventory's tree id. A corrected position then keeps its tree.
- **Every random value of a plant is `hash(plant id, purpose)`.** Nothing
  else may seed a plant.
- **Candidates come from a ranked blue-noise pattern.** Each candidate has a
  fixed rank. A candidate is accepted when its rank is below the local
  density. A far level draws the ranks below its cut-off and enlarges the
  survivors to keep the covered area. So a coarse level is always a subset
  of a fine one, and a tree never moves or changes when the camera does.
- **The pattern does not repeat by tile.** The cell id selects the pattern's
  orientation and offset. Two wavelengths of low-frequency noise form
  species stands and height cohorts.

- **Integers only.** Identity, acceptance and position use integer hashes
  and fixed-point coordinates local to the cell (the record's grid of about
  0.07 m).
  No floating-point result decides whether or where a plant stands. Tests
  hold a digest per cell that must match on every host.
- **Borders.** A plant belongs to the cell that contains its point.
  Suppression and the no-repeat rule of section 4.7 read the neighbouring
  cells' records within one crown radius, so the answer is the same from
  either side of a border, a cube edge or the date line. Two base
  candidates closer than the pattern allows across a border are resolved by
  rank: the lower rank stands, on both sides.
- **The seam of a build region.** Inside a region's outline its own tiles
  hold the records; outside, the global cells do. A plant is on exactly one
  side, by its point. The base fields are the same data on both sides, so
  density does not step at the outline.
- **A data update moves as little as it can.** A new canopy raster changes
  which ranks are accepted; a tree that stays keeps its place, its id and
  its form. A palette change re-draws species from cumulative weights in a
  fixed order, so a small change in weights changes few trees.
- **Versions.** Every record carries a format version and a placement
  version, and both enter the cache key.

The switch to stable ids reshuffles the city's trees once. It lands in the
same train as the 1:1 change (step V1), so that there is one reshuffle, not
three.

### 3.4 What a cell carries

The levels and classes are those of
`PLANET-SCALE-PLAN.md`, sections 2.3 and 2.4.

| Levels | Cell edge | Class | What the vegetation layer carries | Size (estimates, measured in V9) |
| --- | --- | --- | --- | --- |
| 6-11 | 9-290 km | Published | Canopy statistics: cover, mean and top height, leaf-type shares, tint | Under 50 bytes per km² |
| 12 | 2.25 km | Published for all land | **The stand tile.** 64 x 64 texels of about 35 m: canopy top height, canopy cover, ground class, leaf type and habit, and a 4-bit index into the tile's own list of up to 16 ecotopes. One 16-byte climate record, from which the season is computed (section 5.8). Sources | About 1 kB per km² packed |
| 14 | 560 m | Published only where street-level play is published | **The detail tile.** 64 x 64 texels of about 9 m: canopy height and cover. The exception lists, grouped by identity cell. Place-pack references | Rural: 0.3-6 kB per km². A surveyed city: 40-150 kB per km² |
| 15 | 281 m | Cooked on the client, cached | The canopy surface tile and the far plant list (rank prefixes) | Cache only |
| 16 | 141 m | Built on the client in memory, never written to disk | The plant list and colliders. The canopy map and the ground field of section 5 are filled from it around the camera | None: a tile's list takes about 43 ms to build today (measured) |
| 17 and finer | 70 m and less | Generated at runtime | Blades, herbs, litter, small scrub | Not stored |

Two things keep the published size down:

- **The stand tile is enough to draw land from the air and from a road at
  speed,** because trees are placed by the pattern, not stored. Stand tiles
  for all ice-free land are about 0.13 TB (estimate).
- **The detail tile exists only where a player can walk at street level,**
  and where the 10 m sources add something the stand tile lacks: a single
  field tree, a hedge line, a clearing. Experiment VX2 (section 8) measures,
  in San Francisco, what the 35 m tile loses against the 10 m one.

A plant list is never cached on disk. It is a pure function of small
records, it is cheap to rebuild, and cached plant lists are how a cook cache
grows without bound.

The global tables add a few megabytes: the species trait table and the
ecotope catalogue.

Inside San Francisco the same fields live in the region's own 128 m and
256 m tiles.

### 3.5 Masks

Reported failures of shipped whole-Earth vegetation are trees in water, on
runways, in fields and on roofs, and trees 20-30 m tall everywhere. The
causes are known: no hard masks, height from a species range instead of a
measurement, and seeds local to a tile.

- **The plantable mask is built on the client from the same vectors that
  draw the streets, buildings, water and rail,** with a clearance per
  feature class. Clearances come from the street standards table where it
  has them, or from survey data, never from literals.
- **Building footprints are cut out of canopy height** before it is trusted.
  A height raster includes roofs.
- **Height comes from the canopy raster or the exception,** clamped by the
  species' allometry. Never from the species range alone.
- **Zero trunks inside a mask** is a cook-time gate for every cell.

### 3.6 Ecotopes, palettes and place packs

**An ecotope** is one entry of a global catalogue, 64-128 bytes: up to eight
canopy species with weights; understory and ground sets; stems per hectare
at full cover; the shape of the size distribution; the wavelengths of stand
and cohort noise; the season mix; a management type (natural, plantation,
orchard, row, street, park, garden); and a provenance id. A cell stores an
ecotope id, not species.

**Density** follows from cover and crown size: stems per m² =
-ln(1 - cover) / (pi r²), capped by self-thinning. Understory light is about
exp(-0.5 x leaf area index), which decides what grows beneath.

**The palette builder** makes the ecotopes of a place, in this order:

1. Strata from land cover and canopy height: street and yard trees, park
   trees, woodland canopy, understory, shrubland, tall herbs, mown turf,
   crops, orchards, wetland.
2. A candidate pool from the botanical country's checklist, trimmed by a
   climate envelope.
3. Local evidence: licence-filtered occurrence records at three scales,
   corrected for observer effort.
4. Authoritative layers win where they exist: a city inventory, forest
   inventory rasters, a crop map.
5. Shrinkage toward the ecoregion's prior where local records are few.
6. A ranked list capped per stratum (proposed: 12 trees, 8 shrubs, 12 ground
   species) with an evidence grade A to D and its source keys.

The cap bounds how many kinds of plant are live around the camera. The grade
is shown on a validation map, so a weak palette is labelled, not hidden.

**A place pack** is a named polygon with overrides: plant lists, beds,
hedges, exclusions, a density, a falloff distance, an ecotope override. It
feathers into the base at its edge. It is content, never code. One park's
262 hand rows, today a literal table with a bounding box, become the first
place pack. A place pack is also how a creator plants a site: it is to
plants what the platform plan's venue pack is to a building, and it uses the
same anchoring by latitude and longitude.

### 3.7 Tiers

The record has one form and three tiers of source, as in the planet plan:

| Tier | Vegetation sources | Where |
| --- | --- | --- |
| S | Tree inventories, lidar crowns, the 2 m height map, hand lists, place packs | San Francisco today |
| R | National lidar and aerial imagery, forest inventory rasters, national land cover, city inventories | The Bay Area ring first |
| G | The global stack of section 7.1 and the palette builder | Everywhere |

The higher tier wins field by field, and every field keeps its tier and
source.

**The acceptance test for the whole Earth lane is run in San Francisco**
(step V9). The city is drawn four ways and compared:

| Arm | Sources | It shows |
| --- | --- | --- |
| Today | The legacy lists and lattices | The starting point |
| G | The global stack alone, every survey hidden | What a city nobody surveyed gets |
| R | G plus national lidar, forest inventory and land cover | What a country with open lidar gets |
| S | Everything | The surveyed city, the reference |

If global data cannot draw a believable San Francisco, it cannot draw a city
nobody surveyed. "Believable" has a stated meaning here (decision VO9): the
right layers, canopy cover, heights and growth forms when seen from across a
street and farther, with an evidence grade on the map. It does not mean the
right species on the right corner.

### 3.8 The cook

- **It runs from the repository.** One tool turns pinned sources into cell
  files; every input has a source, licence and digest. Today the cook cannot
  be re-run for another place, nor fully for San Francisco.
- **Gates run in the cook, per cell:** zero trunks inside masks; plant count
  against canopy cover; the height histogram against the canopy raster; the
  species mix against an inventory where one exists.
- **The output of the gates is a map,** so correctness at scale does not
  need human eyes on every region. Humans review sampled cells.
- **The gates prove the cook, not the place.** A cell that passes is
  consistent with its sources. Whether it looks like the place is judged
  only at the sites of section 8.4 and step V12.
- **Two kinds of stage.** A stage that reads pinned files and does integer
  work is digest-exact: the same inputs give the same bytes on every host.
  A stage that resamples rasters or runs floating-point models is
  tolerance-checked: its output is compared field by field within a stated
  tolerance, and its digest is recorded but does not gate.
- **More gates:** continuity across a tier boundary (in 100 m strips on
  either side, cover within 10 points and mean height within 2 m, as
  proposals); a reader that rejects a
  malformed or oversized cell instead of trusting it; and a report of the
  share of land at each evidence grade.
- **The format is fixed after a compression bake-off.** Before format v1 is
  frozen, the stand and detail tiles are packed in at least three ways on
  the VX2 tiles and the smallest that decodes inside the budget wins.
- **Cook cost is a range, not a figure:** 0.25-2.6 CPU-seconds per km²
  from the design panel's estimates, which is 9,000-97,000 CPU-hours for
  all ice-free land. V11 measures it on the Bay Area.
- **Attribution travels with the data.** A streamed region carries the
  provenance ids of its sources, and the credits screen is generated from
  what is resident, so a player sees the credit lines of the places loaded.
- **Where the global cook runs** is decision VO7. The dev machine cannot
  hold the sources: it had under 60 GB free on 2026-12-03, and the lean
  global stack is about 410 GB.

## 4. The plant library: how a plant is made

The owner's decisions fix the direction: generators, not hand-made assets; a
small set of shared archetypes set by species traits and a seed per plant;
leaves attached to twigs by construction; every species judged against
photographs of that species.

### 4.1 One growth engine

A plant is a graph of **metamers**: an internode, the leaves on its node,
and its buds. The engine grows the graph a year at a time:

1. Each bud's light is estimated from a coarse shadow grid.
2. Buds live, sleep or die by their light and their rank on the shoot.
3. Shoots extend with the species' leaf arrangement and tropisms.
4. Branches sag under their weight and partly recover.
5. Shaded branches are shed.
6. Radii are solved from the tips down with the pipe model (exponent
   1.8-2.3 by species), keeping the memory of wood that was pruned.

The same mechanism, re-started on old wood, gives mature crowns, pollards,
coppice and clipped hedges. Nothing in the engine knows a place.

- **Inputs:** the species' trait row; the plant's seed; its age or trunk
  diameter; its site (neighbouring crowns and walls as an occluder grid, the
  prevailing wind, the slope); its management state (crown raised to the
  street clearance, pollarded, sheared, topped under wires, left alone).
  Clearance heights come from the street standards table.
- **Output:** one graph. Every level of detail, every collider and the wind
  skeleton are derived from it.
- **It is written in Rust, with no new dependency,** and runs at cook time
  or on streaming workers, never in the frame.
- **Its year step is stable** (section 4.10): year n is year n-1 plus that
  year's growth, minus logged removals. Every random value is keyed on the
  plant, the node and the year, and a bud reads its neighbours as
  envelopes at their age, never their grown graphs. That is what lets a
  tree age with the date, and lets plants grow independently on any
  worker.
- **It grows from the two branches in flight, in stages.**
  `vegetation/arbor2` has space colonization inside a crown envelope,
  pipe-model radii and collared joins. `vegetation/arbor3` has a tree grown
  to every leaf and wood welded into one surface. Both know six street taxa.
  - Step V3 uses what they have: growth inside an envelope clipped by
    neighbours and walls.
  - Light competition, sag, shedding and reiteration are added in step V4,
    one at a time, when natural crowns and conifers need them. Each addition
    must win a blind comparison against the tree without it.
- **Copyleft generators are reference only.** None of the permissively
  licensed ones grows trees by light competition, so the engine is ours.

### 4.2 Archetypes

An archetype is a growth rule set, not a model. The broadleaf and conifer
archetypes are presets of the growth engine: botany describes tree
architecture by four criteria (how the trunk grows, how it branches, whether
an axis is upright or flat, and where it flowers), and each archetype is one
setting of them. Palms, tree ferns, bamboo and cacti have direct parametric
rules, but they write the same graph and use the same levels, light, wind
and cache.

| Family | Archetype | Examples |
| --- | --- | --- |
| Broadleaf trees | B1 Rhythmic trunk, upright branches in whorls | Oak, ash, maple, plane |
| | B2 Arching, flat-branched axes | Elm, beech, lime, many legumes |
| | B3 Dome of forking branch complexes | Mango |
| | B4 Continuous diffuse growth | Mangroves, many evergreen tropical trees |
| | B5 Tiered | Terminalia, dogwood, kapok |
| | B6 Forking | Frangipani, sumac, tree euphorbias |
| | B7 Continuous trunk with flat side branches | Coffee, cocoa |
| Conifers and ginkgo | C1 Whorled tiers | Fir, spruce, araucaria |
| | C2 Pine with needle bundles | Pines |
| | C3 Scale-leaf sprays | Cypress, juniper, thuja |
| | C4 Long and short shoots | Larch, cedar, ginkgo, bald cypress |
| Rosette trees | M1 Solitary feather palm | Date palms |
| | M2 Solitary fan palm | Fan palms |
| | M3 Clustering or trunkless palm | |
| | M4 Cycad | |
| | M5 Tree fern | |
| | M6 Strap-leaf rosette tree | Yucca, dracaena, cordyline, tree aloe, agave |
| | M7 Giant herb with a false stem | Banana |
| Bamboo | G1 Culms, clumping or running | |
| Stem succulents | X1 Ribbed columns, candelabras and barrels | Cacti |
| | X2 Jointed pads or cylinders | Prickly pear |
| Shrubs | S1 Upright, many stems from the base | |
| | S2 Arching cane | Rose, elder |
| | S3 Dense mound or cushion | |
| | S4 Prostrate mat | |
| Climbers | W1 Woody climber on a support | Ivy, bougainvillea, wisteria |

That is 26 archetypes for the Earth.

- **No open table maps species to archetypes.** Step V4 assigns San
  Francisco's 423 rows by genus and family, by hand, and checks each
  assignment against photographs of the species. The example genera above
  come from the botanical literature and are checked the same way.
- **San Francisco needs about 17 of the 26** (an estimate until V4 assigns
  every row): most broadleaf archetypes, all four conifer archetypes,
  feather and fan palms, tree ferns, strap-leaf rosette trees, bamboo, the
  four shrub forms and climbers.
- **They are built in waves by tree count, never all at once.** First the
  three species of the gate's corridor: the pollarded plane, the Canary
  Island date palm and the Indian laurel fig. Then the archetypes that cover
  90 % of the city's trees, about nine. Then the rest of the city's list. An
  archetype that San Francisco does not need is built when a place needs it
  (V11, V12).

**Modifiers,** not archetypes: weeping, fastigiate, bottle trunk, buttress,
stilt roots, multi-trunk, pollard, coppice, hedge, crown lift, wind
flagging, age stage.

The 12 archetype names in today's species table (dome, oval, round, vase,
weeping, columnar, umbrella, flowering, multi-stem, conifer, eucalypt, palm)
are crown shapes. They become an archetype plus modifiers, and the shape
becomes an outcome that is checked, not an input.

### 4.3 Traits, and what "every species matters" means on a planet

- **One global trait table,** one row per species, about 24 fields plus
  archetype extras: archetype; allometry; apical control; branching angle
  and spread; bud arrangement; shoot and internode length; tropism; shade
  tolerance; wood density; radius exponent; twig diameter; leaf size, shape,
  margin, compoundness, stalk; phenology class; bark class and colour.
- **Every field carries a provenance code:** measured (with its dataset),
  imputed from the genus, the family or the archetype, or inferred. An
  imputed value must never look as authoritative as a measured one.
- **San Francisco's 423 rows are the first rows.** Their fields already
  carry referenced-or-inferred marks.
- **Open data is uneven.** It is strong for height, allometry (5,163
  species), leaf area, growth form, woodiness (49,064 species) and palms
  (2,557 species). It is weak for bark, crown shape and leaf shape, and
  nearly absent for branching angles, where three open lidar skeleton sets
  cover a few dozen species.
- **A look class** is what the plant builder makes: an archetype, a quantised
  trait vector, a leaf program and a bark class. Many species share one look
  class until someone gives a species its own measured row.
- **So "every species matters" is a ladder, and each species' rung is
  recorded:**

| Rung | The species has | Judged against | Where |
| --- | --- | --- | --- |
| 1 | Its own measured row, leaf and bark, fitted to its photographs | The per-species photo set, blind | The species that dominate a place: the 75 that cover 90 % of San Francisco's trees first |
| 2 | Its own row, partly imputed from its genus | Sampled photo checks | The rest of a surveyed city's list |
| 3 | A look class shared with relatives | Structural checks and its family's photographs | Everywhere else |

  A species climbs a rung by data, never by code.

### 4.4 Leaves, needles and fronds

- **One leaf program** grows a leaf as it develops: outline, margin, lobing,
  veins. A compound leaf is a small axis with leaflets on its nodes. Pine
  needles are bundles on dwarf shoots. Scale leaves are sprays of short
  axes. A palm frond is a rachis with leaflets.
- **Needles and scale leaves are meshes, not alpha cards, in L0.** A pine
  fascicle is a few opaque needles on its dwarf shoot; a cypress spray is an
  opaque branched mesh. What "real leaves to 20 m" means for them is
  decision VO19.
- **The underside differs from the top.** Many species have a paler, matte
  or hairy underside; the leaf row holds both faces, and wind that turns a
  leaf shows the underside. Built in V3 for the hero species.
- **Flowers, fruit and seed heads are organs,** with their own node, level
  and bake channel: a blossom row is not a pigment state. The Kwanzan and
  ornamental cherry rows alone are about 4,300 trees, and the plane keeps
  its seed balls through winter. Organs are built in step V8.
- **A leaf exists only as a member of a metamer.** There is no leaf without
  a parent node. That is the whole of "attached by construction", and a test
  enforces it.
- **The untracked leaf generator comes into the repository** as the
  program's first version, as already decided. It has ten hand-written
  species today.
- **Outline and venation are measured per family** from the cleared-leaf
  image collection (CC BY 4.0) and from herbarium sheets marked CC0 or
  CC BY. Photographs are measured. They are never used as textures.
- **Colour comes from pigments.** A published plate model turns
  chlorophyll, carotenoids, anthocyanins, brown pigment, water and dry
  matter into reflectance and transmittance. We write our own
  implementation of about 60 lines and a coefficient table; the common code
  is GPL. The model arrives with seasons (step V8). Until then a leaf has
  one measured reflectance and transmittance per species, inside the bounds
  below.
  - A sun leaf, a shade leaf, a young leaf, an autumn leaf and a dead leaf
    are the same leaf with different pigments.
  - The results are held inside measured bounds: a green leaf reflects about
    0.07 / 0.11 / 0.06 and transmits about 0.03 / 0.09 / 0.01 in red, green
    and blue; needles reflect 0.08-0.09 and transmit 0.04-0.05; dry grass
    reflects 0.44 / 0.33 / 0.22.

### 4.5 Wood and bark

- **Wood is one surface** from the root flare to the twig: a smooth union of
  the branch volumes, extracted as one mesh. No tube pokes out of another.
  The offline weld took about 3.7 s for 346,000 triangles; the cook welds
  per module and per scaffold, once, into the cache.
- **About ten bark classes** (smooth, rough, furrowed, tessellated, fibrous,
  stringy, flaky, papery, corky, spiny), each at true scale and at several
  girth stages. Texture coordinates are in metres along the axis and around
  the girth, so bark never stretches. Bark blends by local stem diameter and
  across forks.
- **Scans first, a generator only when needed.** The first bark sets are
  CC0 scans shipped through the asset store with per-file approval, as
  already decided for the plane. There are 39 open bark scans: enough for
  the classes, not a species library. A crack-and-peel bark generator is
  built when a class has no scan, or when a trunk card fails on bark.
- **Root flare, buttress and the soil line** are grown by the generator. The
  tree well is cut by the street cook (section 5.7).
- **Relief near the camera.** Bark carries height and normal detail at true
  scale. wgpu has no tessellation stage, so furrows are cooked into the L0
  trunk mesh within a few metres and are parallax in shading beyond, so a
  trunk is not a printed cylinder at arm's length (V3). The trunk has its
  own card (bark, flare, ground contact), judged blind like the leaf cards.
- **Age and damage.** Dead limbs, stubs, pruning wounds, lichen, moss and
  bark scars come from the plant's age class and management state, by
  rule. A mature street tree without them reads as new. Built in V4, under
  `--grown-trees`.

### 4.6 The level chain

Every level is made from the same grown graph. That is how a leaf stays
attached at every distance and how an outline survives a hand-over.

| Level | Typical range for a 15 m tree | Wood | Foliage |
| --- | --- | --- | --- |
| L0 | 0-20 m | The welded mesh, twigs included | Every leaf and frond leaflet as its own small mesh on its node. Needles as opaque fascicle meshes, scale leaves as opaque spray meshes, each on its shoot's node |
| L1 | 20 m to the shoot-card size cut (about 70 m for a 15 m tree) | Trunk, limbs, main twigs | Shoot cards: two or three crossed planes per shoot, or one plane turned to the camera about its node's axis (the V3 A/B decides), baked from that shoot and hanging on its node. Never one fixed plane, which goes edge-on as a sliver |
| L2 | 70 m to about 0.1 of screen height (about 155 m for a 15 m tree at the game's 52° vertical view) | Trunk and limbs | Branch cards: each replaces one branch and is baked from it |
| L3 | To about 3 px across, while resident (the Mid ring ends at 1.5 km) | None | An impostor: views from the upper hemisphere baked from the assembled L0 plant. Colour, normal, depth, thickness, sky visibility, and leaf and wood coverage kept apart, so a bare winter crown thins correctly |
| L4 | Below about 3 px across, or beyond the Mid ring | None | No plant: the canopy surface (section 5.6). At 1.5 km a 15 m crown is still about 11 px wide, so beyond the ring the surface stands in for crowns that are still visible as objects, with per-crown relief (section 5.6) and a line of impostors on ridges and edges |

Rules for every hand-over:

1. **The same plant** on both sides.
2. **Covered area and leaf area are conserved.** When leaves are dropped,
   the survivors grow: count x q, linear size / sqrt(q). Neighbouring levels
   are compared at bake time, at the hand-over size, from eight directions:
   coverage within 3 %, mean lightness within 0.02 (Oklab), outline overlap
   at least 0.9. These thresholds are estimates until V3 measures what
   reviewers can see.
3. **The same light model** and the same baked crown values on both sides,
   so brightness matches.
4. **A switch by projected size,** never by distance alone, with a dithered
   cross-fade over a fixed band. The one exception is L0 to L1, which is at
   20 m by distance (already decided).
5. **One level per plant.** A crown is never half leaves and half cards.
   When the frame cap binds, the farthest L0 plants drop to L1 whole.
6. **Thinning is bounded.** Inside L0, leaves are thinned by rank only, and a
   surviving leaf grows at most 1.41 times in size. The enlargement departs
   from 1:1 and needs the owner's acceptance (decision VO10). Grass blades
   are not leaves: their own widening (section 5.7) is part of the same
   decision. Across all
   levels a survivor's enlargement is bounded the same way per level, and
   an exception (a surveyed tree) is never dropped by a rank cut, only
   handed to a coarser level.
7. **Conservation is tested from the whole view set,** not the bake view:
   eight azimuths at three elevations, so a card that keeps its area face-on
   but loses it edge-on fails.
8. **Three known causes of thin distant crowns are each removed:**
   coverage-preserving mips; coverage renormalised over the impostor views
   that cover the pixel before the one alpha test, in the draw and the
   shadow shader (today the three views' coverage is blended and cut at 0.5,
   which keeps 41-60 % of the outline); area conservation.

L1 and L2 are one card pipeline cut at two sizes: one bake, one shader, one
alpha rule. Whether L2 needs its own bake is a measurement of step V3: if a
rank prefix of the shoot cards, enlarged to keep area, reaches the impostor
hand-over inside the budget, the chain loses a level.

### 4.7 What is unique and what is shared

A unique welded tree per record cannot stream: 129,869 list trees at about
1.1 MB of near wood each is about 143 GB (an estimate from the port plan's
mesh sizes). A dozen instanced models give the cloned rows the owner
rejected: one plane mesh stands in about 564 places today. A real tree
repeats only below branch scale, and the plan copies that.

| Unit | What it is | Shared or unique | Size (estimates, measured in V3 and V4) |
| --- | --- | --- | --- |
| **Leaf** | One mesh set and one material row | Shared by a look class | |
| **Shoot and branch module** | A shoot or small branch grown to the leaf, by vigour, light and age class. It holds its leaf list at three densities and its own baked card | Shared by a look class: 16-32 shoots and about 24 branch modules | 10-13 MB per look class, all levels |
| **Frame** | The trunk and scaffold of one plant, with sockets where modules attach. Grown from the plant's own record: seed, trunk diameter, height, crown radius, neighbours and walls, management state | Unique for every plant drawn at L0 to L2 (section 4.11): a few hundred nodes, grown in milliseconds. At L3 a **template**: the same generator run for the middle of a size bin, K templates per bin, varied per instance | Small |
| **Instance** | A frame or a template, a transform, and a seed for module choice, wind phase, leaf drop and tint inside the species' range | Unique per plant, from its plant id | 48 bytes |
| **Impostor** | Baked from an assembled plant | One per template | 0.41 MB today |
| **Landmark** | A flagged exception with every part its own | Unique | |

- **A module joins its socket ring to ring,** at the same radius, with a
  local collar weld, so the joint is closed by construction.
- **Neighbours never share a template.** A plant takes the first template,
  in its own hashed order, that none of its nearest earlier-ranked
  neighbours of the same look class uses. The rule is deterministic because
  the neighbours are.
- **Size classes differ in structure,** not in scale: a sapling is not a
  small veteran. Real size comes from the record, so two neighbours in one
  row often fall in different size classes. Neighbouring size classes
  differ by at most 1.22 in height (about ten classes from a 3 m sapling to
  a 25 m veteran), so an instance is scaled at most about
  10 % from its template and leaves and bark stay near true size. A check
  compares every drawn tree's height and crown with its record.
- **Crowding classes.** A template is also grown for a site: open, one
  side against a wall, in a row, under a canopy. The class comes from the
  plant's occluder grid (walls, neighbours, wires, awnings). A frame or a
  template never puts a branch through a wall; a crown trimmed by a wall is
  grown trimmed, as a pruned street tree is. Built in V4.
- **Repetition inside one crown is measured,** not only across a row: the
  same module seen twice in one crown at street distance counts against
  the repetition score.
- **Species keep their own row.** Species in one look class share parts.
  Each keeps its own size, leaf size and shape, pigments, bark tint and
  season dates. A species that fails its photo check gets its own look
  class.

The design is reached in two stages, and two tests decide how far it goes:

1. **The first tree is cooked whole.** The hero plane of step V3 uses whole
   grown plants (a few in each size class the inventory's planes need) and a
   shoot library, as
   the branch in flight already does. It needs no module above shoot scale.
2. **Branch modules and per-plant frames arrive in step V4,** where 423
   species make whole-plant pools too large.
   - **Pooled against whole, blind, per archetype.** If reviewers pick out
     the tree built from modules, that archetype gets more modules, or keeps
     whole plants.
   - **The hand-over from a plant's own frame to its template.** It must
     pass the tests of section 4.6. If it does not, the hand-over moves
     nearer and the template pool grows. Shrinking the range of a plant's
     own frame below L2 needs the owner's word (decision VO23).

### 4.8 The plant builder

| What | Class | Notes |
| --- | --- | --- |
| Trait table, archetype parameter files, look-class catalogue, ecotope catalogue | Published, in the install | About 8 MB (estimate) |
| A default pack: one coarse template and impostor per archetype and size | Published, in the install | 26 x 3 x 0.41 MB = 32 MB. There is always something to draw |
| Bark and leaf sets | Published through the asset store | Section 4.5 |
| Leaf meshes, modules, templates, cards, impostors | Cooked on the client by workers, in tracked Rust | Keyed per look class, never per cell: format, class digest and the archetype's semantic version. Stored as a `flora` group in the planet plan's cache, with LRU eviction |
| Region packs: the look classes that cover 90 % of a region's plants | Optional, published per region | The same content address as the client's cook, so a pack is only a head start |
| Per-plant frames and instance lists | Generated when a cell enters a ring | Never stored |

- **The key is a semantic version, not a source hash.** The cook cache grew
  to 944 GB because nothing evicted old builds, and source-hash keys made
  every build a new folder. The `flora` group evicts by LRU, and a change
  that does not alter the output must not empty the cache.
- **A golden digest per archetype in CI.** Each archetype's reference
  plant is cooked in CI and its output digest checked. A change that moves
  the digest must raise the archetype's version, so a stale cache cannot
  serve a changed plant.
- **The bake format is fixed once, with room for seasons:** coverage,
  colour, normal, crown depth, directional sky visibility (a few
  coefficients, section 5.4), leaf rank and an organ
  channel (flowers, fruit), plus a season state, so V8 does not rebake
  every form in a new format.
- **Leaf and bark maps are compressed on the client** after the cook, to the
  GPU's block format, before they count against the memory line.
- **Swaps never happen in view near the camera.** A plant that was drawn as
  its archetype's default swaps to its own form only off screen or beyond
  70 m. A plant spawned within 70 m in view waits for its form, up to
  0.5 s (a proposal), before it draws the default.
- **A baker in the engine replaces the offline path-traced bake.** It turns
  an assembled plant into card and impostor atlases, in slices of a fraction
  of a millisecond per frame, or on a worker. Today's impostor bake takes
  60 ms a form.
- **Cook-ahead by level.** When a cell enters the Mid ring its look classes
  are requested, far level first: impostor, then cards, then L0. A plant is
  never missing: until its class is ready it draws its archetype's default
  at the matching level.
- **The paged library replaces today's fixed limits:** the compiled species
  enum, the 15-taxon slot, and the 1,280-mesh library built once at start,
  of which 1,248 are used.
- **Offline tools leave the asset pipeline.** Today the hero tree's cards
  and the leaf maps come from offline scripts. A player's machine cannot run
  them, and a planet cannot wait for them. The path-traced renders stay as
  the judging tool: the reference a game frame is compared with, and the
  ceiling test of experiment VX3.
- **Targets, all estimates until V4 measures them:** 15-20 core-seconds to
  cook a look class; 256 MB of scratch per worker job; uploads inside the
  existing 4 MiB per frame queue.
- **An acceptance test for the builder itself:** cook a street's palette
  from cold inside a stated time under the worker line, then run a scripted
  20 km tour and end it with the cache and the GPU arena under their caps.

### 4.9 Calibration instead of hand-tuning

Today arbor2's 17 growth values per species are set by eye. That does not
reach 423 species, let alone the Earth.

- **Fit** the growth parameters per archetype first, then offsets per
  genus, then per species only where its photographs demand it. The targets
  are open lidar skeletons (three sets, 8,006 trees) and allometry.
- **Invariants** on every generated plant: cross-section conserved at forks
  within a tolerance; no leaf without a node; every card root on drawn wood;
  height and crown radius for its diameter inside the observed range.
- **Look** fitted on texture statistics and Oklab histograms against
  owner-approved photographs, with hard numeric gates.
- **Lidar skeletons are priors, never shipped geometry:** they are leaf-off,
  lose fine twigs and cover few species.

### 4.10 Growth over time

Added 2026-12-05, at the owner's request: trees grow with time, every tree
is its own (section 4.11), and the cost stays bounded.

**What already ships.**

- San Francisco's street-tree list gives many records a planting date.
  `eo-data` reads it as `TreeRow::planted` (yyyymmdd). V0 counts how many
  records carry one.
- The urban tree database's measured young trees, by years since planting
  (quartiles of trunk diameter, height and crown), ship as
  `Young::by_age`, with the nursery years that a 24-inch-box tree has
  already grown. Today they size only the placeholder trunks under
  `--young-trees`.
- No tree's form reads the date.

**A plant's age is a function of the date, not a state.**

- age(t) = t - birth.
  - An inventory tree's birth is its planting date minus the nursery years.
  - A tree with no planting date gets the age at which its species' age
    curve gives its recorded trunk diameter on the survey date. The curve is
    held to its application range, as the sizes already are.
  - A base plant, which has no record, draws its age from its stand's age
    distribution: `hash(plant id, "age")` inside the cohort noise of
    section 3.3. A street never ages in step.
- **The survey anchors the curve.** On the survey date a tree matches its
  record: trunk diameter, height and crown. Away from that date its size
  follows its species' curve, scaled by the tree's own ratio to the curve
  on the survey date, so a fast tree stays fast. The curve's range, the
  site (walls, wires) and the street clearance set the ceiling.
- **Nothing is stored or simulated per plant.** The record gains one birth
  field, about 2 bytes (about 0.3 MB for the inventory's 136,595 trees). A
  plant's form on any date is computed from (plant id, record, date), like
  any frame (section 4.8). Two players on one date see the same tree, and
  winding the date back shrinks a tree along the path it grew.

**Two clocks.**

| Clock | What changes | How often | What it costs |
| --- | --- | --- | --- |
| The structural year | The engine grows one more year (section 4.1): trunk, limbs and shoots extend; shedding, pruning and pollarding happen | Once per plant-year, on a growth day hashed per plant inside its dormant season, so the city never regrows at once | Worker time only, capped as below |
| The season inside a year | This year's shoots extend and its leaves expand, from bud-break to full size, read from `season_at` (section 5.8) | Continuously | One value per instance, read in the vertex shader. No new triangles and no re-cook |

- **The pollarded plane shows it best.** It is cut back to its knuckles in
  winter and pushes new wands through the season. The hero prototype
  grows shoots of 0.3-1.1 m by May. The in-season clock carries that every
  year without a re-cook.
- **Management is scheduled by rule,** as events in the structural year:
  the pollard's cut every winter, or every second one by record; the crown
  raised to the street clearance as the tree grows, with the clearance
  taken from the street standards table; a crown topped under wires.

**A tree never jumps from one year to the next.**

- **The year-n graph is the year-(n-1) graph plus that year's growth,
  minus the year's logged removals** (shedding, pruning, cuts). Nothing
  else changes: no branch moves, no node is re-seeded.
- So every random value of the engine is `hash(plant id, node id, year,
  purpose)`. A node id is its parent's id plus its bud index, so ids are
  stable across years.
- **A bud reads its neighbours as envelopes at their age:** height and
  crown radius from each neighbour's own curve, never its grown graph.
  Walls and wires come from the occluder grid. So no plant's growth needs
  another plant's growth: plants grow independently, in any order, on any
  worker, and a cell's plants never wait on the next cell.
- **A test holds it:** grow a reference plant of each archetype from year 1
  to year 60, and check that each year is the previous one plus growth,
  minus logged removals. The test sits in CI beside the golden digest of
  section 4.8.
- **Regrowing from seed:** a frame is a few hundred nodes, and growing 60
  years of one is estimated at a few milliseconds. V3 measures it. If old
  trees are too slow, the cook keeps one checkpoint per decade per
  template, keyed like any cooked form, and a frame grows on from the
  nearest one.

**How fast time runs.** The calendar is decision VO12: the real date at the
place by default. At real speed a street tree adds about a centimetre of
trunk a year and well under a metre of height. A player returning after a
year sees the change; one session does not. A server may scale the
calendar, and growth then follows it, under the cap below.

**Life and death** (decision VO21). At the real calendar the inventory is
the truth: removals and new plantings arrive as data updates, the deltas
and tombstones of the record (VR21). Under a scaled calendar an optional
lifecycle applies. A tree's death year comes from `hash(plant id)` and its
species' urban mortality, and a sapling of the same species replaces it on
the same site as the plant id's next generation. It is off by default.

**What growth costs.**

- **The frame: nothing new on the render thread.** The in-season value is
  one number per instance. V8b checks that it fits the 48-byte instance.
- **Workers:** only resident plants regrow, and only when they cross a
  growth day.
  - At real speed that is once a year per resident plant, spread over the
    dormant season, which is effectively nothing.
  - Under a scaled calendar regrowth is capped. Proposal: at most 30
    regrows a second, about a tenth of one worker at an estimated 3 ms
    each, nearest and off-screen first. A plant past the cap takes a larger
    step later.
  - A plant in view within 70 m changes only by the dithered cross-fade of
    section 4.8, never by a pop.
- **Far levels:** a template stands for a size bin (section 4.7). A plant
  growing inside its bin rescales, by at most about 10 %. Crossing into the
  next bin, it takes that bin's template off-screen or in the fade. Growth
  moves plants between bins that already exist, so it adds no templates.
- **Memory and disk: nothing per plant.** Checkpoints, if V3 shows they are
  needed, live in the `flora` cache group.

### 4.11 Every tree its own

Section 4.7 gives the nearest few hundred plants their own frame and draws
templates beyond them. The owner's rule is now every tree. Here is what
"its own" means at each level, and what it costs beyond section 4.7:

| Level | What makes a plant its own | Cost beyond section 4.7 |
| --- | --- | --- |
| L0, to 20 m | Its own frame, grown from its record, age and site. Modules chosen per socket by its seed. Leaves thinned, sized and tinted per leaf by hash | None |
| L1 and L2, to about 155 m for a 15 m tree | Its own frame, where section 4.7 had a template past the nearest plants: the trunk and limbs as its own mesh in the plant arena, with cards on its own sockets | Cooking a frame when the plant enters the ring, and arena memory. Estimates below |
| L3, the impostor | Its size bin's and crowding class's template, one of K, plus per-instance values: azimuth (free, because the views cover it), mirror, a height and crown stretch within 10 %, a tint inside the species' range, the leaf-on fraction and a season offset. Neighbours never share the same template, azimuth bucket and mirror | Instance data only |
| L4, the canopy surface | Per-crown relief from its record (section 5.6) | None |

**The honest limit:** beyond L2 a plant is its own in what it shows (its
size, its outline's turn, its colour, its season), not in its geometry. A
crown there is under 0.1 of the screen's height. The repetition score
decides whether that is enough. If reviewers find repeats, K grows per bin.
That costs impostor memory against the 128-atlas line, not frame time.

**Why it is affordable.** The expensive parts stay shared. A frame is the
trunk and scaffold, a few hundred nodes. Leaves, shoots and branch modules
are shared per look class. The 143 GB of section 4.7 is the cost of a
whole welded tree per record. A frame is a small part of that.

All figures here are estimates. V4 measures them.

- **How many plants:** about 100 inside L2's range on a street, and up to
  about 1,000 in a dense park or wood.
- **How fast they arrive:** about 5 frames a second enter the ring at
  walking speed, and up to about 50 a second when driving through a wood.
- **Cook time:** about 3 ms a frame, so driving costs about 0.15 of one
  worker, inside the existing three-job worker line.
- **Memory:** about 20-60 kB for the L1-L2 mesh of a frame, so 20-60 MB for
  1,000 frames, inside the 0.6 GB vegetation line of section 5.9.
- **Draws:** frames share one arena and are drawn by indirect draws, so
  the draw count does not grow with the number of trees.
- **Fallback:** until its frame is cooked a plant draws its template, under
  the swap rules of section 4.8. A late frame costs looks for a moment,
  never a hitch.

**Uniqueness is tested, not asserted.** For every pair of plants of one
species inside 100 m that are drawn at L0 to L2, their silhouettes from
eight directions overlap less than 0.9. The threshold is an estimate, set
in V4. The repetition score on the street-row card checks it by eye.

### 4.12 Whether to change the tree algorithm

| Option | What it is | For | Against |
| --- | --- | --- | --- |
| A. Space colonization (`vegetation/arbor2`) | Branches grow toward points scattered in a crown envelope | In the game today. Cheap. Suits pruned street trees | The envelope sets the shape, not light. A young tree is a prefix of an old one only if the envelopes and points are nested. The owner's verdict on its last round: still fake |
| B. A bud-fate engine driven by light (section 4.1) | Buds live, sleep or die by their light each year; radii from the pipe model | Growth over time is its native form. Mature crowns come from reiteration and shedding. Stable from year to year by construction | More values to calibrate. Slower per year. Nothing of it is built yet |
| C. Architecture rules per archetype (the hero plane's framework in `vegetation/arbor3`) | Scripted knuckles and zig-zag orders | The best look so far (round 11) | No time axis. One script per archetype does not reach 26 archetypes |
| D. Learned from data | A model fitted to lidar skeletons or photographs | It could learn shapes nobody wrote rules for | Open lidar skeletons cover a few dozen species, leaf-off. A new dependency and licence questions. No time axis |

**Recommendation: no wholly new algorithm.**

- B is the engine, as section 4.1 already plans.
- A becomes one of B's drivers. It runs one year at a time with nested
  envelopes and a fixed, ranked point field, so the points of a smaller
  envelope are a subset of a larger one. That makes it stable from year
  to year too.
- C's framework becomes the pollard rule and its modifier. Its welded wood
  stays.
- D stays a calibration source (section 4.9), never shipped geometry.
- The engine's interface is one year step:
  `grow_year(graph, year, inputs) -> (graph, events)`, with a driver chosen
  per archetype.

**V3 settles it by measurement.**

1. Grow the hero plane with A on nested envelopes and with B, at 5, 10,
   20 and 40 years.
2. Run the year test of section 4.10 on both.
3. Time a year of growth with each.
4. Show each beside photographs of planes of those ages, blind.

If neither passes, a new algorithm is the owner's call (decision VO22),
made with that evidence.

## 5. Drawing it

### 5.1 Rings

The rings are those of
`PLANET-SCALE-PLAN.md`, section 2.3.
That plan gives vegetation two phrases: "tree cards" in the Mid ring and
"grass, scatter" in Ground detail. This table fills them in.

| Ring | Distance | Trees and shrubs | Ground | Source |
| --- | --- | --- | --- | --- |
| Ground detail | 0-70 m | L0 to 20 m, L1 beyond | Blades, herbs, seedlings and litter generated on the GPU each frame | Runtime, from the ground field |
| Near | 0-250 m | L1, L2, then L3 by projected size. Colliders. The canopy map | The far ground material from the same fields | Cooked on the client per level-16 cell |
| Mid | 0.25-1.5 km | L3 impostors, as rank prefixes with area kept | The far ground material | Cooked on the client per level-15 cell |
| Far | 1.5-12 km | The canopy surface, with a thin line of impostors on ridges and forest edges | Land-cover colour tinted by season | Published level-12 cells |
| Horizon | 12-400 km | Canopy statistics shade the terrain: cover, height, tint, season | The same | Published levels 6-11 |

Rings decide what is resident. What is drawn is chosen each frame by
projected size: a 12 m crown at 250 m is about 53 pixels tall at 1080p,
which is impostor size, and a 30 m crown at the same distance is not.

### 5.2 From a cell to a draw

1. **A worker answers `plants_in(cell)`** when the cell enters a ring, and
   keeps the list while the cell is resident. The list is small: a plant is
   48 bytes.
2. **Forms are requested from the plant builder,** far level first
   (section 4.8).
3. **Instances go to the GPU per ring,** as a plant id's form, level and
   transform. A compute pass culls them against the frustum and the depth
   pyramid.
4. **Draws are bucketed by part and level.** Metal has no indirect-count
   draw at wgpu 30.0.2, and each indirect command is its own draw call. The
   target is hundreds of commands a frame, never thousands.
5. **Vegetation gets its own draw path:** paged mesh and texture
   allocators, its own instance arenas, a compute cull per cell, level-of-
   detail caps with LRU eviction, and a governor. Today trees share 131,072
   instance slots and a 1,280-mesh library with all street furniture. The
   legacy tree forms are drawn through the new path first and must match the
   old path at the noise floor.

The base path uses only core wgpu features, compute and fixed-count
multi-draw. Mesh shaders and ray queries are experimental at 30.0.2 and stay
switched options. Two facts from the pinned sources rule them out as a base:
the ray scene can only be rebuilt, not refitted, so a crown that moves in
the wind cannot stay in it; and on Metal, ray queries in a render pipeline
cannot be combined with mesh shading.

### 5.3 Near trees

- **Leaves are opaque geometry** inside L0: a few triangles each, folded on
  the midrib, instanced as modules on the scaffold's sockets. No alpha test
  in this level. Opaque draws keep hidden-surface removal working on
  tile-based GPUs; alpha-tested cards and depth-writing impostors break it,
  so they are drawn after all opaque geometry and kept small on screen.
- **Leaf meshes come in three densities:** about 30 triangles inside 6 m,
  about 12 to 12 m and about 6 to 20 m.
- **Leaves are thinned by their size on screen, with area kept,** never
  inside 8 m, and never with a survivor more than 1.41 times its size
  (section 4.6, rule 6). There is no fixed cap per tree: a large natural
  crown carries 20,000-40,000 leaves, and a per-tree cap would thin it at
  arm's length.
- **A governor caps the frame instead.** The starting cap at `high` is about
  96,000 drawn leaves and 1.2 million leaf and wood triangles. It is an
  estimate. Three independent estimates for this plan ranged from 0.7 to 1.8
  million triangles, and the only published figure near it is a 3-million-
  triangle alpha-tested foliage scene at 2.5-2.9 ms on a desktop GPU of
  2016. Nothing has been measured on Apple silicon, where many small
  triangles also cost in tile binning. Experiment VX1 of step V0 measures it
  before any tree is built, and step V3 sets the cap on `tree_street`.
- **Cards (L1, L2)** are two or three crossed planes per shoot or branch, or
  one plane turned toward the camera about its node's axis, chosen by a
  measured A/B in V3. Their normals keep the leaves' spread (normal
  variance stored per texel), so a card does not light as a flat sheet.
  They carry premultiplied coverage and are drawn with hashed alpha under
  the temporal resolve, with motion vectors. Their mips keep coverage, or
  the hashed test compensates, never both: stacking them compensates twice.
- **Every level is judged on its own.** A bench-only switch forces one
  level for the whole frame, so stills of L1, L2 and L3 alone are judged
  against the same photograph as the mixed frame. A level fails when
  reviewers pick its still out against the mixed frame more often than
  chance.
- **Alpha-to-coverage is an A/B, not a plan.** There is no foliage-only
  multisampled pass in wgpu: the sample count belongs to a whole pass and
  there is no depth resolve. The A/B is the renderer's existing whole-frame
  `--msaa 4` plus the alpha-to-coverage flag, and it cannot serve the
  depth-only shadow passes.
- **Impostors (L3) do not write per-pixel depth on Metal.** At 30.0.2 the
  conservative-depth attribute is not available there, so a depth-writing
  impostor always takes the slow late-depth path. They keep single-step
  parallax in shading.

### 5.4 One light model

Today two unrelated leaf paths, a separate lawn path and a far layer each
light foliage their own way. That alone makes a hand-over visible.

- **One two-sided leaf model in every level and for every plant,** grass
  included: a rough dielectric front (index about 1.4-1.5, roughness
  0.08-0.5 by species), a diffuse back, a transmission lobe, and one shadow
  term that knows about transmission.
- **Bounded by measurement.** Albedo and transmission are clamped to the
  measured range of the plant's type (section 4.4).
- **Light inside a crown has a direction and a second bounce.** Crown light
  stores sky visibility as a direction (a few coefficients), not one
  scalar, so the sunlit side, the underside lit by pavement and the
  interior differ. Leaves read the ambient volume's upward light. A
  multiple-scattering gain, from reflectance plus transmittance, returns
  the green fill between leaves: about 25 % in green against 8-11 % in red
  and blue for a green leaf (an estimate from the bounds of section 4.4).
  The coefficients add bytes to every vertex, card texel and impostor texel,
  and shader cost on the L0 line; V3 reports both.
- **Crown light comes from the generator.** For every leaf cluster it stores
  sky visibility and depth in the crown. The same two values travel as
  vertex data in L0, card texels in L1 and L2, an impostor channel in L3 and
  a shader parameter in the canopy surface. That is what makes brightness
  match at each hand-over, and what gives a crown its 2-3 stops between the
  sunlit top and the interior.
- **Place-specific shader code goes.** The discard box at fixed coordinates
  and the palm detection by tint become data in a place pack, or nothing.

### 5.5 Shadows and shade

- **Every plant casts, at every distance.**

| Distance | Caster |
| --- | --- |
| Near cascade | Opaque leaf proxies: half the leaves at 4 triangles each, about a fifth of the visible triangles. No alpha test, so coverage becomes area |
| Mid cascades | L1 and L2 cards as opaque proxies thinned to the same covered area |
| Far sun map | Impostor coverage, as today, for every form |
| Beyond | The canopy surface shadows the terrain by a short march along the sun direction through the canopy height tile |

- **Plants are a cached static layer in the far cascades.** Their caster
  depth is drawn once when the cascade moves, with wind frozen there, and
  moving casters (cars, people) are drawn over it each frame. Free vertex
  offsets from wind would inflate bounds and invalidate the cache every
  frame; rigid per-branch motion does not. Captures reset the phase. This
  is not a frame saving: plant casters cost 0.01-0.32 ms today. It is what
  lets far plants cast at all inside the shadow line.
- **The shade does not step between cascades.** On the bench, the
  lightness of the same shaded ground read through cascades 0, 1 and 2
  matches within 0.05 EV.
- **Shadow shape is specified.** The sun's 0.53° disc blurs about 9 mm per
  metre between blocker and ground: 6-14 cm under a 6-15 m crown, against
  cascade texels of 1.9, 4.2 and 10.4 cm. The penumbra widens with blocker
  distance, so dapple under a crown shows round sun flecks with soft edges.
  V2a and V3 measure fleck size and edge width against photographs.
- **Every overhead occluder casts.** Wires, signal arms, awnings and
  balconies enter the occluder grid with the crowns, so the canopy map does
  not light a sidewalk that a real awning shades.
- **Ray-traced sun visibility.** At the audited commit play's look reads
  sun visibility from rays, in which a crown is a proxy sphere and park
  trees are missing. The 1:1 line took that out of play's defaults. Where it
  is on, the ground under plants takes the darker of the ray and the cascade
  answer, until crowns are in the ray scene as static opaque proxies.
- **The canopy map.** A camera-centred field from `canopy_at`: optical depth
  of the crowns above, crown base and top heights, and how much sky a point
  on the ground sees, by leaf state. The ground, the street, facades, grass
  blades, people and the ambient volume all read it. Today the ground under
  a crown receives 97 % of the open-sky light. One low-resolution fetch per
  pixel: under 0.1 ms (estimate).
- **An earlier attempt changed nothing on screen.** A canopy map on a side
  branch cut the sky term under trees by 29 % and the display did not
  change. Step V2 therefore starts by isolating each light term at fixed
  exposure: metering, white balance and a ground-bounce term counted twice
  (1.33-1.52 times) are checked before anything is built.
- **Grass takes the ground's shadow** at its root or clump, plus a
  height-based self-shadow. It never casts into the cascades. This removes
  the black blades under palms: today the blades and the ground they stand
  on read two different shadow answers.
- **No plant class can be left out of a shadow path,** because every path
  lists its casters through the plant layer. Today the ray-traced sun
  visibility has no park specimens in it. In a ray scene, plants are static
  opaque proxies only.
- **Contact shadows** at the root line of ground cover and at trunk feet,
  where the budget allows.

### 5.6 The far canopy

Past the impostors there is no per-tree draw. Forest and city canopy become
a second height surface over the terrain:

- **Geometry:** a shared grid per level-15 cell, displaced by the canopy
  height tile and cut by cover. Coarser grids with distance.
- **Shading:** an aggregate canopy model from density, crown size, leaf
  values and the sun and view angles: self-shadow from a horizon term,
  brightening toward the anti-sun direction, the same baked crown values as
  the other levels.
- **Tint:** the ecotope's palette times the season state. Never a baked
  photograph: season must not be baked into albedo.
- **Relief per crown.** Where cover is broken, the surface carries crown
  bumps and gaps from the rank pattern, so a hill 2 km away shows crowns,
  not smooth domes. The structure is checked on the hill and aerial cards.
- **Outline:** a thin band of rank-prefix impostors on ridgelines and forest
  edges.
- **In a city** the same surface draws the canopy between buildings, from
  the exception list rasterised at cook time. This is what fills the gaps in
  an aerial view.
- **Cost** sits inside the static-world line, as the planet layer's does.

An aggregate of near-pixel voxels is the known alternative. It rests on a
rasteriser this renderer does not have. It is revisited only if matched
captures show the surface failing.

### 5.7 The ground layer

**One generator replaces seven layers,** in stages, each behind its switch.

- **No stored instances.** A fixed pool of square cells in rings around the
  camera. One compute pass per frame: for each candidate (cell, rank) read
  the fields, accept if the rank is below the density times the distance
  factor, cull, and append to a list per level. Then three or four indirect
  draws.
- **A blade is a fixed strip** bent as a curve in the vertex shader from
  about 16 bytes per instance. 15, 7 and 4 vertices by distance.
- **True widths near the camera.** Real blades are 2-5 mm. At 1080p one
  pixel covers about 1 mm per metre of distance, so a 3 mm blade is
  sub-pixel beyond 3 m. True widths hold inside about 4 m; beyond, blades
  are thinned by rank and widened, at most about four times. That widening
  departs from 1:1 and is part of decision VO10.
- **What shows between the blades is drawn.** At 2,000 blades per m²
  (3 mm by 70 mm) about 78 % of the pixels 1 m ahead show the floor, so the
  floor is a lawn material of its own: thatch, soil and dead blades, from
  the same fields. V6 sets targets for floor visibility at 1 m and 4 m and
  for floor brightness, from photographs, and the blade density that meets
  them.
- **An edge-distance channel.** The ground field stores the distance to the
  nearest edge (kerb, path, bed, wall), so growth thins, lengthens and
  browns toward edges as real turf does.
- **Clumps.** Real turf is clumped. A clump layer sets shared height, lean,
  facing and colour; a per-blade hash adds the rest.
- **Near and far agree by construction.** The far ground material is baked
  from the same generator and the same fields.
- **Other ground plants** (forbs, flowers, ferns, seedlings) come from a few
  shared archetypes: rosette, whorl, frond, umbel, spike, mat, tuft,
  seedling. Each leaf sits on a stalk from a stem node.
- **Anything with wood is a plant, not ground.** Shrubs, hedges, street
  plants and yard plants are records in `plants_in`, made by the plant
  library and drawn on the plant path. The generator draws blades, herbs and
  litter only.
- **Litter, needles, twigs, moss, gravel and mulch** are material layers
  chosen by the same fields, with relief near the camera and sparse 3D
  pieces inside about 6 m.

**The ground field** is the generator's only input: two small camera-centred
textures, at 0.5 m out to 64 m and at 2 m out to 512 m, about 1 MB in all
(estimate), filled on the client from the record, the street cook and the
canopy map. The disk holds only the class shares of the record. The field
replaces the 8 m vertex colour that shaders guess from today.

| Field | Made from |
| --- | --- |
| Cover type: lawn, rough grass, annual grassland, meadow, scrub floor, forest floor, planted bed, bare soil, sand, gravel or mulch, none | Land cover, map polygons, the street cook, yards |
| Density and layer height | Cover type, moisture, light, wear |
| Species-mix id | The ecotope's ground set |
| Moisture | Climate, slope, aspect, irrigation (parks and verges) |
| Light | The canopy map and building shadow |
| Wear | Paths, desire lines, edges, mower stripes |
| Litter load | Crowns above, their species and the season |

Every field is derived by rule from data. None is painted.

**The work in flight is the first stage.** `--turf-sward` built the clumped
narrow-blade lawn and `--natural-ground` the statistical unirrigated ground.
Both are rebased to 1:1, captured in matched pairs and judged before
anything else is built on them (step V6).

**Plants in the built street** come from the street cook, not from decals:

- The tree well is cut into the sidewalk mesh. The root flare sits under the
  soil line. Slabs lift beside old trunks by the species' root habit.
- Planting strips, hedges and front gardens are drawn from the roadside
  zones `eo-streetscape` already computes, and from the yard survey.
- Climbers are walked over walls and fences at cook time.
- Every dimension (basin sizes, clearances, spacing, lift) comes from
  `california-street-standards.json` or from survey data. A departure is a
  deviation the owner approves. The tree-well geometry is a new row in
  that table, not a constant in the cook.
- Rocks and boulders belong to [HILLS-PLAN.md](HILLS-PLAN.md). This plan
  only reads them, as ground cover and as an occluder for growth.

### 5.8 Wind and seasons

- **One wind field** for trees, shrubs, grass, litter and sound, from the
  weather the server already sends. Gusts cross a lawn as a front.
- **Per-branch motion from the plant's own skeleton:** at most four levels,
  rigid transforms per branch, so bounds stay tight. Leaf flutter is a
  rotation at the stalk.
- **Every level moves.** Cards move with their node. Impostors sway and
  shimmer. Animation stops below about 0.1 of screen height.
- **Season is `season_at`,** never a per-city curve:
  - a growing-season index from minimum temperature, vapour pressure deficit
    and day length, as a 21-day mean;
  - a soil-water gate for summer-dry climates, where fog keeps the air
    moist while the soil is dry: annual grass germinates after the first
    autumn rain over about 15 mm and stays cured from early summer.
    Irrigated turf ignores the gate. This is San Francisco's case, and the
    index alone gets it wrong;
  - satellite season dates per 500 m cell as calibration, with an offset
    per species and jitter per plant.
- **A season is a pigment state** (section 4.4), a leaf-on fraction, an
  organ state (buds, blossom, fruit) and a litter load. Litter follows
  fall(t) minus decay. Season, wet and night each get their own judged
  cards: a blossom row in spring, a bare plane in January, a street tree
  after rain, a crown under a street lamp.
- **The world date travels on the wire.** Today no tree reads it.

### 5.9 Budgets

Every number in this section is a proposal or an estimate. Nothing has ever
isolated what vegetation costs. Step V0 measures today's cost per pass, and
its experiment VX1 measures leaf throughput, before any line is fixed.

**The problem, stated plainly:**

- The frame split has no vegetation line. All plants share the 0.6 ms "cars
  and props" line.
- Play's look runs 12-16 ms against the 10 ms rule. That overrun of 2-6 ms
  is lighting and post-processing. Vegetation did not cause it and cannot
  pay it back.
- Filling parks and forests to their measured density is new cost: about
  2 ms on park paths (estimate).
- The city already takes 4.36 GB of GPU memory against the 3.5 GB world
  line of the planet plan.

**The rule for every step,** until the owner sets a line (decision VO2):
each vegetation pass stays inside its line below on its bench path, and no
play-look path rises. A step that replaces a layer costs no more than the
layer did.

**Proposed frame lines, by quality tier:**

| Pass | `medium` (10 ms frame) | `high` (16.6 ms; play's look) |
| --- | ---: | ---: |
| Cull, expand and wind compute | 0.1 | 0.3 |
| Leaves and wood: L0 | 0.5 | 0.8 |
| Cards: L1 and L2 | 0.3 | 0.5 |
| Impostors and the canopy surface | 0.1 | 0.3 |
| Ground | 0.4 | 0.8 |
| **Cap on any one path** | **1.3** | **2.5** |
| Plant casters, inside the 1.5 ms sun-shadow line | 0.4 | 0.5 |

- The pass lines add up to more than the cap because no path peaks all of
  them at once: a street has little ground cover, and a lawn has few near
  trees.
- Leaf geometry reaches 20 m at `high` and in captures, as already decided.
  The proposal for `medium` is 12 m with a smaller frame cap, and for `low`
  none: cards from the trunk outward (decision VO10).
- Three other passes of this plan's design panel put the `high` line
  between 2.0 and 2.9 ms. None had a measurement.

**What pays for it in the 10 ms split.** This is the owner's decision, and
every figure is an estimate:

| From | Today | Proposed | Why |
| --- | ---: | ---: | --- |
| Cars and props | 0.6 | 0.3 | Trees leave this line. The props cull alone is a flat 0.54 ms today |
| Reserve | 1.0 | 0.3 | |
| Post | 1.5 | 1.2 | |
| **Freed** | | **1.3** | |

A saving the new path may bring by itself is measured in step V3: near
alpha-tested cards replaced by opaque leaves (0.3-0.6 ms of overdraw, an
estimate). The cached plant layer in the far cascades is not counted as a
saving: plant casters cost only 0.01-0.32 ms today.

**How cost is measured.** On Apple silicon wgpu can timestamp whole passes
only, and two whole-frame runs of one side have differed by 3.2 ms. So:

- `--veg-timers`, a bench-only mode, draws each vegetation pass by itself
  and times it. The mode reports the cost of the split too.
- Each side runs three times, interleaved, on a quiet machine.
- A whole-frame difference smaller than the spread between two runs of the
  same side is reported as not resolved.
- Every report gives the 99th-percentile and the maximum frame time beside
  the mean: a hitch from a form arriving is invisible in a mean.
- **This plan's own additions press on these lines,** and no line above has
  been raised for them: crossed cards (2-3 times the card fragments and
  more mid-cascade casters) on the card and caster lines; directional crown
  light, needle meshes and bark relief on the L0 line; the lawn floor on
  the ground line; overhead occluders on the caster line. Each is measured
  on its bench paths in the step that builds it, and if one does not fit,
  it is cut or the owner moves a line.
- A kill switch is read once at start-up. A comparison is two runs, never a
  toggle in one run, so caches and arenas match their side.

**Proposed memory and disk lines** for the planet plan's player PC:

| Line | Proposal | Today |
| --- | --- | --- |
| Vegetation on the GPU | 0.6 GB at `high`, 0.4 GB at `medium`, inside the 3.5 GB world line. At most 48 look classes resident | Not counted. One park's optional asset branch alone computes to about 0.67 GB |
| Vegetation on the CPU | 0.3 GB, inside the 3 GB world line | Not counted. 136 MB for lawn chunks prebuilt for the whole city |
| Impostor atlases resident | At most 128, with a fallback to the archetype's default | 0.41 MB a form; 108 forms |
| Plant builder workers | Three jobs of 256 MB, inside the 1 GB worker line | None |
| Own frames for L1 and L2 (section 4.11) | 20-60 MB for about 1,000 frames, inside the vegetation GPU line. About 0.15 of one worker when driving through a wood | None: plants past the nearest few hundred share templates |
| Growth over time (section 4.10) | Nothing per plant. At the real calendar each resident plant regrows once a year; under a scaled calendar at most 30 regrows a second | None: no tree reads the date |
| `flora` cache group | 4 GB of the 40 GB cache, about 300 look classes | One library file is 279-394 MB per build |
| Startup | No whole-city prebuild | About 19 s cold in one run: library 4.9 s, impostors 6.5 s, lawn 7.7 s |

**Targets set from the first measurement,** as the planet plan does for
cook time: seconds to cook a look class per level; milliseconds to answer
`plants_in` for a cell (the whole tile plan takes 43 ms today); the
streaming hitch at the 99th percentile on the new paths; bytes per km² of
published and cached vegetation.

**Counters in the perf log:** plants drawn per level, drawn leaves, leaf and
wood triangles, cards, impostors, blades, draw commands, look classes
resident and waiting, and the vegetation passes above.

## 6. Physical presence

Today a plant is a picture. The player, vehicles and the camera pass through
trunks and hedges; people, dogs and birds do not know a tree is there; grass
underfoot sounds like gravel.

- **Colliders come from the record, not from the mesh.** One capsule per
  trunk (radius from the trunk diameter, height to the first fork), boxes
  for hedges, planters and raised well edges, per 128 m tile. Crowns and
  shrubs are soft sensors: the camera fades foliage instead of clipping
  through it.
- **Because they come from record fields, the server and every client build
  the same colliders** without the growth engine having to match bit for
  bit across processors.
- **`eo-player`, `eo-server`, `eo-sim` and `eo-audio` depend on the plant
  layer,** not on `eo-props`.
- **The plant data's digest joins the handshake,** with the world id the
  planet plan adds in P4. A client with different plant data is refused.
- **Life reads the same queries.** Birds perch in crowns and feed on lawns
  (`canopy_at`, `ground_at`). Dogs go to trees. People prefer shade on a hot
  day. These replace today's coarse habitat grids.
- **Sound.** Leaf rustle from wind, leaf area and species. Footsteps by
  ground cover and litter. Birdsong placed in trees, not at random points.
- **Touch,** later: grass bends under feet and tyres through a small
  displacement field around movers.

## 7. Data

Every source below allows commercial use. Each licence was read on the
publisher's own page on 2026-12-03 and then checked a second time by an
independent pass. Licences change between releases, so each is checked again
at the version we pin, and recorded in its NOTICE and provenance. This table
extends `PLANET-SCALE-PLAN.md`, section 3.1;
it does not replace it.

### 7.1 Where plants are, and how tall

| Field of the record | Global source (tier G) | Licence and duty | Better regional sources (tier R), examples |
| --- | --- | --- | --- |
| Where each kind of plant may grow: tree, shrub, grass, crop, wetland, mangrove, moss, bare, built, water | ESA WorldCover 10 m, 2021 (124 GB) | CC BY 4.0, credit line. Already used for San Francisco | USGS Annual NLCD 30 m (public domain); the Copernicus 10 m layers in Europe |
| Canopy height and canopy cover | The global canopy height map released with the World Resources Institute (Tolan et al. 2024, and its 2026 second version): the ready 10 m mosaics everywhere (813 GB for the 95th-percentile height), and 1 m tiles only for regions being built (16-24 TB for the globe, about 110 MB a tile). The ETH global canopy height 2020 at 10 m, with its uncertainty layer, fills gaps and cross-checks | CC BY 4.0. The credit carries an imagery line that differs between the two versions | USGS 3DEP lidar (public domain, already used); national lidar in France, England, the Netherlands, Switzerland, Canada, New Zealand and Spain |
| Leaf type and habit: broadleaf or needleleaf, evergreen or deciduous. Shrub, grass, moss and bare fractions | Copernicus Global Land Cover 100 m, 2019: forest type and ten cover fractions (41 GB). Where it says "unknown": MODIS plant functional types at 500 m | CC BY 4.0; unrestricted with citation | Copernicus 10 m dominant leaf type and tree cover density in Europe |
| Forest cleared or burned since the other layers were made | Global Forest Change, loss year (Hansen et al.), 30 m | CC BY 4.0 | Annual NLCD |
| Season, as calibration for the computed season of section 5.8: green-up, peak, senescence and dormancy dates, and the amplitude | VIIRS land-surface phenology at 500 m, three-year median (29 GB). It is not shipped per cell. Delivery of the global products has ended, so they are fixed archives: a later year needs another source | Unrestricted, citation requested | Copernicus HR-VPP 10 m in Europe; a 30 m product for North America, 2016-2019 |
| Leaf amount through the year | MODIS or VIIRS leaf area index at 500 m, as a 12-month climatology | Unrestricted, citation requested | |
| Region key: ecoregion and biome | RESOLVE Ecoregions 2017 (0.15 GB) | CC BY 4.0 | |
| Climate: growing-season length, moisture, snow days, wind, climate class | CHELSA V2.1 normals at 1 km, 35 chosen layers (10.8 GB). Its own climate-class layers replace the usual class maps | CC0 | ERA5-Land (CC BY 4.0) for wind and time series |
| Soil: texture, acidity, stoniness | SoilGrids 2.0, 1 km aggregates (about 2.7 GB) | CC BY 4.0 | |
| Crops, orchards and vineyards | ESA WorldCereal 2021 (cereals and maize only); OSM orchard and vineyard polygons | CC BY 4.0; ODbL | USDA Cropland Data Layer (public domain), which also has tree and vine crops |
| Mangroves and wetlands | Global Mangrove Watch v3; the global lakes and wetlands database v2 (33 types at 500 m) | CC BY 4.0 | |
| Colour of ground and canopy by season: classified, de-lit, never shown as a photo | Copernicus quarterly Sentinel-2 mosaics, or the WorldCover annual composites, fetched per region | Copernicus terms with the "modified" credit form; CC BY 4.0 | NAIP (public domain, already used) |
| Where plants must not stand: roads, buildings, water, rail, runways, pitches | The same OSM and Overture vectors that draw those things | ODbL | The region's own survey |
| Mapped vegetation: tree points, tree rows, woods, scrub, hedges, gardens | OpenStreetMap (35.3 M tree points; a species tag on 6 %) | ODbL: kept in separate tables | City tree inventories |

The minimal global stack is eight layers: about **0.41 TB** with 28 m canopy
statistics, or **1.02 TB** with the 10 m canopy mosaic. Colour is fetched
per region.

### 7.2 Which species grow where, and what they look like

| Need | Source | Licence and duty | Limits |
| --- | --- | --- | --- |
| One name key for every table | World Flora Online plant list | CC0 | The Kew and GBIF keys are kept as cross-references |
| Candidate pool per botanical country, with native or introduced status | Kew World Checklist of Vascular Plants, distribution table (1.95 M rows) | CC BY 4.0 | Units are large, often whole countries. The unit polygons state no licence: rebuild them from public-domain boundaries |
| Local evidence that a species is present | GBIF occurrence records, filtered record by record to CC0 and CC BY | Cite the download DOI | 394 M georeferenced plant records pass the filter, 78 % of them in Europe. All of Africa has 0.72 M precise ones |
| Forest composition | United States: the Forest Service species rasters (327 species at 30 m) and its plot-imputation raster. Canada: SCANFI. Europe: EU-Forest and EU-Trees4F, the chorological maps of woody species, the French inventory's raw data | Forest Service: free to use; citing the data publication is a condition. Open Government Licence - Canada. CC0, CC BY 4.0, Licence Ouverte 2.0 (the French raw data may not be used to produce inventory statistics) | Forest land only. Positions are coarse |
| Street and park trees | 5.66 M trees in 63 U.S. city inventories; 49 California cities; each city's own open list; OSM trees that carry a species tag | CC0; U.S. Government-funded; per city; ODbL | Every further city needs its own licence check |
| Traits that drive the generators | TRY public tables, AusTraits, the global woodiness and leaf-phenology tables, a palm trait table (2,557 species) | CC BY, CC BY 4.0, CC0, CC0 | Strong for height, leaf area, growth form and woodiness. Weak for bark, crown shape and leaf shape. Nearly absent for branching angles |
| Sizes: height, crown and trunk from each other | Tallo (498,838 trees, 5,163 species); the Urban Tree Database (171 species, open-grown forms) | CC BY 4.0; free to use, citation is a condition | |
| Leaf outline and venation per family | The cleared-leaf image collection (34,368 images); herbarium sheets marked CC0 or CC BY | CC BY 4.0; per image | Measured, never used as a texture |
| Leaf, needle and bark reflectance | Published measurements and the pigment plate model's equations and coefficient table | Facts and methods, cited. The common code is GPL: we write our own (about 60 lines) | Two classic leaf-spectra sets state no licence and stay out |
| Bark and ground look targets | CC0 scan libraries: 39 bark materials, about 20 tree models | CC0 | Too few to be a species library. They are look targets and calibration, not the source of the world's plants |
| Weeds and naturalised plants | GloNAF 2.0 (16,429 taxa by region) | CC BY 4.0 | |

### 7.3 Excluded

Read and excluded. Each has a substitute in the tables above.

- **Non-commercial:** the most widely used 1 km climate grid (WorldClim 2.1)
  and everything built on it, including the global aridity database. Check
  the ancestry of every climate-derived layer. Also the 300 m land cover
  series of the ESA climate programme, recent cloudless Sentinel-2 mosaics,
  the tropical basemaps, and 82 % of iNaturalist's research-grade records.
- **No derivatives:** the global tree-density raster (CC BY-ND) and the
  global list of about 60,000 tree species (CC BY-NC-ND).
- **Conflicting statements, excluded until confirmed in writing:** BIEN
  (its policy page says non-commercial, no derivatives); TerraClimate (CC0,
  BY-NC-SA and CC BY 4.0 on different pages); the Köppen-Geiger 1 km maps
  (the page's text and its licence link disagree).
- **No licence stated:** the open vegetation-plot subset and the regional
  flora database that would give ground-layer abundance; the 173-crop grid;
  the global urban tree species list; the 2019 forest height at 30 m; the
  2001 ecoregions; two classic leaf-spectra sets; the classic leaf photo
  sets.
- **Share-alike beyond ODbL map data:** the European crop parcels
  (CC BY-SA 4.0).
- **Hosted-platform products:** a layer that is CC BY in its publisher's
  bucket can sit under a vendor licence as a hosted layer. Always download
  from the publisher. The 10 m near-real-time land cover that is served only
  through a hosted analysis platform stays out.
- **Copyleft code and non-commercial tools:** the GPL tree generators and
  leaf-optics packages are read, never copied. Two differentiable-rendering
  tools are non-commercial and stay out of the fitting stack.
- **Google Maps, Google Earth, Street View and their 3D tiles**
  ([AGENTS.md](../AGENTS.md#data-and-provenance)), and tree sets derived
  from street-level imagery of a map company.

### 7.4 Licence and attribution duties

- **Per cell.** Each published cell lists its vegetation sources by id,
  version, digest and licence, as
  `PLANET-SCALE-PLAN.md`, section 3.2
  requires. The credits screen and the notices file are generated from that
  table, never written by hand.
- **New credit lines:** the GBIF download DOI, Kew, World Flora Online, the
  canopy height map with its imagery line, ESA WorldCover, the Copernicus
  notices in their "modified" form, IGN, the Canadian statement, and the
  Forest Service citations.
- **ODbL.** Tables derived from OSM (tree points, woods, hedges, orchards)
  are kept physically separate from the CC0 and CC BY palette tables. This
  extends the planet plan's decision O6 to vegetation.
- **Reference photographs** fall into three buckets:

| Bucket | Licences | May be used to |
| --- | --- | --- |
| Ship | CC0, public domain, CC BY, MIT | Calibrate generators and appear in evidence and reports |
| Measure only | The above plus CC BY-SA | Be measured, and be shown to reviewers beside a game frame. Never shipped, never a texture |
| Excluded | Non-commercial, no-derivatives, unlicensed | Nothing, not even measurement |

  Today two rules are in use: the critic library bans share-alike, while the
  species photo set is 28 % share-alike and keeps 637 non-commercial files.
  Decision VO8 settles one policy, and the ingest tool enforces it.

### 7.5 What San Francisco contributes as tier S

San Francisco's surveyed data enters the record as tier S. None of it stays
in code.

- The two municipal tree lists (PDDL), joined once, with the inventory's own
  tree id as the stable identity.
- The citywide 2 m height-above-ground map (CC BY 4.0): crowns, heights and
  canopy cover for every park, yard and hill, not one polygon.
- USGS lidar crowns (public domain) in the nine hill parks and the yard
  pilot.
- The 423-row species table, as the first rows of the global trait table.
- The hand lists (one park's 262 rows, the beds, the hedge) as a place pack
  (section 3.6).

## 8. Steps, in order

Each step keeps the city playable and stands on its own:

- It is merged behind its own switch, opt-in first. It becomes a default
  only by the pass rule of section 2.2.
- It reports `eo-app --bench --check-max` with the cost per bench path from
  matched runs with and without its switch, on an idle machine, and the A/B
  of the default path with the switch off. Pixel-equal defaults have hidden
  a doubled frame before.
- Vegetation cost is read from vegetation's own passes (`--veg-timers`, a
  bench-only mode that V0 adds), in three interleaved rounds of each side.
  A whole-frame difference counts only when it is larger than the spread
  between two runs of the same side.
- A kill switch is proved against the capture noise floor: 0.04 mean
  absolute difference on a static card today.
- Its report sends the captures, the side-by-sides and the numbers, and
  states REJECT.
- Captures are taken in play's look, with the same pose list in the same
  order before and after, and the capture log is checked for panics and
  unsettled props before a pair is judged.
- Every look step starts on the 1:1 line. Cards are latitude and longitude,
  so they survive the true projection (the planet plan's P1). A before and
  an after are always taken on the same side of P1.
- An old path is deleted only on the owner's word, after the step that
  replaces it has become a default, one commit per path. Until then its
  kill switch restores it.
- While a feature is opt-in its switch has a positive name (`--grown-trees`);
  once it is a default, the `--no-` form restores the old output. The step
  table lists the `--no-` name; until the step is a default, the same name
  without `no-` turns it on. Switches
  are read at start-up.
- Bench reports give the 99th-percentile and maximum frame times, not only
  the mean.
- Captures pin the camera state (exposure, white balance, look version) and
  record it beside the pair. Colour gates are within-frame ratios (leaf
  against sky, grass against sidewalk), never absolute display values: the
  game's frames run about 1.2 EV under the photo library, and other tracks
  are still changing the play camera.
- Each round adds a governor-on capture beside the matched pair, so the
  frame a player sees under the cap is judged too.
- Clips follow one protocol: a fixed path, a fixed speed, the world date
  pinned, the wind seed fixed, and the pop measure computed from frame
  differences along the path.

### 8.1 Three experiments before anything is built

Step V0 holds three small experiments. Each one can change this plan, and
each is cheaper than the step it guards.

| # | Question | What is done | What the answer changes |
| --- | --- | --- | --- |
| **VX1** | What does a real leaf cost on this renderer? | A bench-only probe draws opaque leaf instances at 0.2, 0.6 and 1.6 million triangles, with and without casters in the first shadow cascade, at 1920x1080 on the dev machine, with the lawn on, so tile binning is loaded as in play. A second case draws needle fascicles and scale sprays as opaque meshes. The same probe runs on a base Apple chip and on one immediate-mode GPU under Vulkan, so the cap is not fitted to one machine | The governor's cap, the leaf range per tier (section 5.3, decision VO10), and whether V3 builds real leaves to 20 m or to a shorter range |
| **VX2** | Can global data describe San Francisco? | Nothing is drawn. A script reads San Francisco's tiles of the global layers and tabulates canopy cover, height, stems and species mix per 100 m cell against lidar, the 2 m height map and the tree lists, at 10 m and again at 35 m. It counts trunks that would stand inside masks | The record's tile sizes (section 3.4), the cook's tolerances, and how much of V9 is left to prove |
| **VX3** | Do people take the offline tree for a photograph? | Six path-traced renders of the hero plane and six game frames, each beside openly licensed photographs of the species, shown blind to five people outside the project | Decisive only at the extremes. Of 30 judgements on the offline renders (five people, six pairs; chance is 15), if the render is picked out 24 times or more, the generator changes before V3 ports it: a port cannot look better than its source. At 18 or fewer, the port goes ahead as it is. The owner may set other cut-offs before the round. Anything between is reported, with the faults reviewers named, and the port goes ahead |

VX2 needs the first download of this plan, a few gigabytes (decision VO5),
and VX3 needs reviewers (decision VO3). VX1 needs a quiet machine and nothing
else.

### 8.2 Bench paths

Added in V0 and enforced from then on:

| Path | What it stresses |
| --- | --- |
| `tree_street` | A walk along the densest street-tree block: near trees, the leaf cap |
| `under_crown` | Standing under one large crown, looking up and across: the worst case for leaves and overdraw |
| `park_trail` | A park interior under canopy: layers, shade, ground |
| `forest_walk` | Closed canopy at 400 stems per hectare: about 616 trees within 70 m and about 7,200 between 70 and 250 m, roughly a third of them in view (arithmetic). Until V2c draws a real grove it runs on a synthetic stand of today's meshes, so that a stand's cost is known before the stand exists |
| `hill_scrub` | A scrub and grass slope |
| `lawn_walk` | Open lawn at walking height: the ground generator |
| `canopy_aerial` | 150-300 m over the city and a park: impostors and the canopy surface |

### 8.3 The steps

| Step | What | Switch | Measured |
| --- | --- | --- | --- |
| **V0** Measure first | The vegetation card set as latitude and longitude poses, each with an owner-approved photograph; the photo library rebuilt, one library per subject, with a versioned backup. The seven bench paths. `--veg-baseline` extended (it exists on `main` since 2026-11-29 and turns off an earlier programme's switches; V0 makes it today's vegetation as the "before" side of any pair, on one binary), `--veg-timers` (vegetation in its own timed passes) and the drawn counters. A noise floor per card and per path. The structural tools: canopy cover, height and stems per 100 m cell against lidar, the height map and the inventory; the attachment check; the repetition score. One switch registry that generates the README table and the capture tool's list: the twelve inert switches leave play's look, one name means one feature, and the look digest covers every registered switch. The gate addendum (cards, and a vegetation line in the rubric) drafted for the owner. The species photo review finished (160 of 315 species are not yet reviewed). A neutral-text lint over the plan's tracked files. Bench-only switches that force one shadow cascade and one plant level for the whole frame. The new cards of section 2.2 (trunk, blossom, bare winter, wet, night) posed and photographed. The noise floor stated in EV as well as in mean difference. A table of what retires when: every legacy layer, switch and generator, and the step that retires it. Experiments VX1, VX2 and VX3 | None for the look. `--veg-timers` and the leaf probe exist in the bench only | A baseline for every card, path and metric. What vegetation costs today per path and per pass, for the first time. A test that each card still frames its subject after a world change. The three experiment reports |
| **V1** One epoch: the plant layer, record v1 and stable ids | It lands in the same train as the 1:1 change, so the city's trees reshuffle once. The new crate. The record, with round-trip tests. San Francisco's tree lists, park sources, lidar crowns and the citywide 2 m height map cooked into tier-S cells from the repository. Stable plant ids and seeds, keyed on the inventory's tree id or on the cell and its pattern, never on list order or game metres. Park density held per real hectare as data: left alone, the 14 m lattice thins from 80 to 51 trees per real hectare at 1:1. The four queries (`ground_at` and `season_at` return today's values). `eo-props` draws from `plants_in`. Vegetation's own instance arena | `--no-plant-layer` (the legacy lists and seeds) | With the legacy seeds kept, matched captures are equal at the noise floor. Then the one reshuffle, with per-street tree counts before and after. A test: after a synthetic projection change and a shuffled export, no tree changes species, form, spin or scale. The same cell gives the same digest on two machines and after a re-export. The cook re-runs from the repository with the same digests. Round-trip tests for merged pairs, aliases, tombstones and deltas. The compression bake-off of section 3.8 before the format is frozen. Per-pass `--veg-timers` within the spread of three interleaved same-side runs on every path, with whole-frame p99 reported. The reshuffle lands in a window announced to the other tracks, so no matched pair straddles it |
| **V2a** Repair: light under trees | It starts from the light work already in flight: `--light-balance` on `wip/aaa-bounce-light-2026-12-04`, and the branch `wip/canopy-light`. They are judged at 1:1 first, and V2a builds on what passes. First, each light term under a crown is isolated at fixed exposure, because an earlier canopy-shade attempt changed nothing on screen. Then the canopy map. Every plant class in every sun-visibility path, the ray-traced one included. The near form casts. Blades take the ground's shadow. Tree occluders in the ambient volume. Collar shade and a contact shadow at every trunk. Wires, signal arms, awnings and balconies in the occluder grid | `--no-canopy-shade` | Ground under a crown against open ground: 0.12-0.30 at clear noon (today 0.89-1.01). Blades against the ground under them: about 1 (today 16-30 times darker). Sidewalk in tree shade over sun: 0.09-0.15 (today 0.196). Shaded walls in the same matched round. Fleck diameter and penumbra width within 25 % of the photograph's at a matched sun height (proposals). Shade across cascades 0-2 within 0.05 EV, or within the stated noise floor if that is larger. Cost per path |
| **V2b** Repair: far trees match near trees | Impostors rebaked from each form's full near mesh, with coverage renormalised over the views that cover a pixel before the one alpha test, in the draw and the shadow shader. Impostor size from the record, not from a street model. One leaf tone for cards and impostors | `--no-far-match` | Impostor against near form at the hand-over, from eight directions: outline overlap at least 0.9 (41-60 % of the outline is kept today) and a width ratio of 0.95-1.05 (park trees are at 0.43-0.60 today). The hill and aerial cards. `canopy_aerial` cost |
| **V2c** Repair: parks and hills from measured crowns | Drawn with today's tree meshes, so the data path is proved before the new tree exists. Measured crowns from the 2 m height map, the park survey and the hill lidar replace the 14 m lattice wherever the height map shows canopy in a green, not limited to OSM polygons: a position, a height and a crown radius per tree. The stand budget. Rank-prefix impostors with area kept. The 27 park flags and their coordinate boxes become records. It stays inside today's caps: 262,144 far records and 131,072 arena slots. Crowns are derived again from the height map and the lidar without filtering by OSM polygons, so the crown table carries no ODbL duty | `--no-measured-crowns` | Per 100 m cell: canopy cover within 10 points of the height map in 90 % of park cells, and height quantiles within 2 m (estimates). For one park that means about 60 % cover and a 23 m median, against about 10 % and saplings today. The false-crown rate on a hand-checked sample (crowns that are roofs, poles or shadows). The park-interior and forest-edge cards. `forest_walk`, `park_trail` and `canopy_aerial` costs. Resident records and VRAM |
| **V3** One tree right, in the game | The plant path, version 1: its own arenas, culling and draws, with today's forms drawn through it first, equal at the noise floor. The mesh library has 32 free slots of 1,280, so the paged path comes before any new form. Then the hero, the pollarded London plane (about 9,100 trees across the inventory's plane rows, and the most common tree on the gate's corridor): cooked whole, six plants in each of three size classes, with a shoot library. Welded wood. Leaves on their own twig nodes. The leaf program in the repository. The one light model. L0 to L3 from the in-engine baker. Hashed alpha with motion vectors, and the wind skeleton, in the first bake. Directional crown light with the multiple-scattering gain. Leaf undersides and bark relief for the hero species. The engine's year step for the plane, and the algorithm test of section 4.12 | Four switches, so a fault has one cause: `--grown-trees` (the forms), `--leaf-light` (the light model), `--leaf-hash` (hashed alpha and the card rules) and `--grown-far` (cards and impostors from the grown plant) | Attachment: no leaf stalk beyond 5 mm of drawn wood, every card on its node. Hard edge steps (today 45-49 %; the path-traced reference 4-5 %). Sun-to-shade gap in a crown (today 0.93 EV; photographs 2.2-3.4). The hand-over tests of section 4.6, from the full view set. Forced-level stills of L1, L2 and L3. The trunk card. The crossed-card A/B as card-pass time per path from `--veg-timers`. Bytes and L0 time of the directional crown light. The round is about ten captures, two sessions of both slots The near-leaf, single-tree, street-row and backlight cards, blind, against photographs of the species. `tree_street` and `under_crown` costs against the cap VX1 set. Seconds to cook a form. The walk-through clip's pop measure. The algorithm test of section 4.12: the year test, milliseconds per year of growth for each driver, and the blind pairs at 5, 10, 20 and 40 years. The first human round on game frames (section 8.4) |
| **V4** Every listed species from one grammar | In waves, by what is drawn most. Wave 0: the Canary Island date palm and the Indian laurel fig, which complete the gate's corridor. The corridor's 35 palms are generated-service models today: before wave 0 builds on them they are recorded under the generated-asset policy with their terms, or replaced first. Wave 1: about nine archetypes, which cover about 90 % of the listed trees and the park conifers and eucalypts that V2c made visible. Wave 2: the rest of the city's list. The 423 rows read into the global trait schema; look classes. The plant builder, with its acceptance test. Branch modules and per-plant frames, after the two tests of section 4.7. Every plant drawn at L0 to L2 gets its own frame, and impostors vary per instance (section 4.11). Engine additions one at a time (light competition, sag, shedding, reiteration), each kept only if it wins a blind comparison. Bark classes from scans. Real sizes: placeholder diameters resolved from the height map and allometry. The no-repeat rule. The legacy generator and the generated-service palm models retire behind the switch | `--grown-trees` now covers every species; `--no-grown-trees` once it is a default | The share of listed trees on the grammar after each wave. The repetition score on the street-row card, across the row and inside one crown. No branch inside a wall, on every street-row card. Age and damage on the trunk card. Drawn height and crown against the record for every tree. Blind samples per rung-1 species against its photo set; a species with no photograph is reported as unjudged (57 of 315 today). Library memory against its line. Forms waiting, and the hitch at the 99th percentile at driving speed. The builder's acceptance test. The invariants pass for every form. The uniqueness test of section 4.11. Frames cooked per second and frame-arena memory at walking and driving speed |
| **V5** Stands, understory and the far canopy | Where canopy is measured but no crown was segmented, stems are placed from cover and allometry (section 3.6), with suppressed and young trees, clusters and edges. Understory layers from the ecotope. Shrub archetypes in place of the sphere scrub. Dead wood and a continuous forest floor. The canopy surface and its shadow; the resident far list shrinks to what the impostor ring needs | `--no-stands`, `--no-canopy-surface` | Stems per hectare per 100 m cell inside the range for the stand type from open forest-inventory plots, not from segmented crowns. Crowns segmented from a 1-2 m model merge neighbours, so their 20-39 per hectare is a lower bound, and a stand placed from them would pass by construction (the lattice draws 16, and the code's own comment cites 124-600 stems for the Presidio). Interior darkness against the park photograph. The forest-edge, park-interior, hill and aerial cards. The step in lightness and hue where the canopy surface takes over. `forest_walk`, `hill_scrub` and `canopy_aerial` costs. Resident far records (about 155,000 today) |
| **V6** Ground that reads as ground | Stage 1: the mapped lawn colour that play's look discards today is kept; `--turf-sward` and `--natural-ground` are rebased to 1:1, captured in matched pairs and judged. Stage 2: the ground field and the one generator: blades, herbs, litter, the far material, wear, cure, clumps, mulch rings, soft edges, the lawn floor and the edge-distance channel. Stage 3: the seven old layers retire behind their switches | `--no-ground-gen`, and the two existing switches | Lawn red/green 0.90-1.12 and straw share against photographs. Blade width at 1 m; density at 1 m and 4 m. Floor visibility at 1 m and 4 m and floor brightness against photographs (today's arithmetic: about 78 % of the pixels 1 m ahead show the floor at 2,000 blades per m²). Mid-scale contrast (today 0.087; photograph 0.186). A July hill is cured (red/green at least 1.1). `lawn_walk` and `hill_scrub` inside the line. The 7 s and 136 MB of startup prebuild gone |
| **V7** Plants in the built street | Tree wells cut by the street cook; root flare and slab lift. Planting strips, hedges, planters and front gardens from the roadside zones and the yard survey, as line and polygon records. Climbers. Crack weeds from the ground field | `--no-street-planting` | A standards audit: every dimension traced to the table or to survey data. The trunk-and-ground-contact item of the rubric (1.0 of 5 today). `sidewalk_walk` cost |
| **V8** Alive | One wind field; per-branch motion; every level moves. `season_at` computed from the climate record, with the soil-water gate. Seasons as pigment states (the pigment model of section 4.4): leaf-out, colour, leaf fall and litter; flowers and fruit from the trait table. Wet foliage. The world date on the wire, in the same protocol change as the planet plan's P4 | `--no-veg-wind`, `--no-veg-season` | The wind clip: flicker energy and a blind review of motion. The computed season reproduces today's hand-made coastal grass curve within 14 days (estimate), and that table is then deleted. Season dates against the satellite product at San Francisco and four other latitudes. Deciduous street trees follow their species' dates (28 % of the street trees are deciduous or semi-deciduous): the planes are bare in January. Server and client agree on the date. Flowers, fruit and seed heads as organs. The blossom, bare-winter, wet and night cards |
| **V8b** Growth over time | The birth field in the record: the planting date less the nursery years, or the age that gives the surveyed trunk. The engine's year step made stable for every archetype (section 4.10). The in-season shoot clock. Management by rule: pollard cuts, the crown raised to the clearance, crowns topped under wires. The regrow scheduler and its cap. The optional lifecycle under a scaled calendar (decision VO21) | `--tree-growth`; `--tree-lifecycle`, only with a scaled calendar | The year test for every archetype over 60 years. On the survey date every tree matches its record. Sizes at 5, 10, 20 and 40 years inside the urban tree database's quartiles for the species. A 12-month clip of the corridor on a scaled calendar: no pop within 70 m. Regrows a second and worker time at walking and driving speed under the cap. Frame time equal at the noise floor with the switch on and the date pinned |
| **V9** San Francisco from global data only | It starts only after the legal review of decision VO6. The global trait table from open sources, with provenance. The palette builder. Base placement from tier-G fields. The cook's gates and the validation map. Then the four arms of section 3.7 are drawn: today, G, R and S | `--veg-tier g`, `--veg-tier r` (comparison modes, like the planet plan's `--no-sf-island`) | Per 100 m cell: canopy cover within 5 points, 95th-percentile height within 2 m or 15 % (estimates). Species overlap with the inventory: top-ten overlap, and a Bray-Curtis distance of at most 0.35 where the evidence grade is A (estimate). Zero trunks inside masks. A blind A/B between the arms on the aerial and street cards. Published bytes per km² |
| **V10** Physical presence | Colliders from the record on client and server. The plant-data digest in the handshake, in the same protocol change as the planet plan's P4, so the protocol version moves once. Perches, shade and ground queries for life. Rustle and footsteps | `--no-plant-colliders` | `cargo test -p eo-player -p eo-server`: the same colliders on both sides. A drive into a trunk. Step time unchanged |
| **V11** The Bay Area ring | Tier R around the city, with the planet plan's P7 and P10: lidar crowns, forest inventory rasters, regional land cover. Redwood forest, oak woodland and chaparral. The far canopy on the shores seen from San Francisco. Cards and bench paths generated from data, not chosen by hand | `--planet-detail` (the planet plan's) | The structural gates per cell. The generated cards. Cost on the generated paths. Cook seconds per cell and cache bytes per km² against their targets |
| **V12** A biome proof set | About ten sites drawn from tier G alone, each chosen where open lidar or an open inventory gives an independent check: temperate deciduous forest through four seasons, boreal conifer forest, tropical rainforest, savanna, Mediterranean scrub, desert with stem succulents, a mangrove coast, alpine meadow, farmland with orchards and vineyards, a European city, a tropical city. A biome with no such site is drawn and labelled unverified. The remaining archetypes. Crops. Snow on plants | Per site, opt-in | Per site: the structural gates against the independent data, cards against open photographs of that biome, the evidence grade map, a bench path |
| **V13** The whole-Earth cook | The published vegetation cells for all land, with the planet plan's P7 and P11: stand tiles everywhere, detail tiles where street-level play is published. Validation maps. Credits generated from provenance. Hosting | The planet plan's | Bytes per km² by land class. The share of cells that pass each gate. Cook cost per million km² (estimate today: 0.25-2.6 CPU-seconds per km², 9,000-97,000 CPU-hours for all ice-free land; V11 measures it) |

The order matters for these reasons:

- **V0 first.** Nothing vegetation does today can be costed or judged, and
  three cheap experiments can each change a later step.
- **V1 before any new plant.** Stable ids mean one reshuffle. After V1 a
  place is data, and no later step can make San Francisco a special case in
  code again.
- **V2 is three repairs to what is drawn today,** before the new tree. They
  need no new asset, and their data already ships. They remove the two
  largest measured faults: the ground under a crown at 97 % of open-sky
  light, and a park at 10 % canopy where the survey has 60 %. Each is also
  the first user of an Earth mechanism: the canopy map, levels that agree,
  and plants drawn from a record. The three are independent and merge one
  at a time.
- **V2c does not make a tree look real.** It puts today's trees where real
  crowns stand, at their real size. Every report on it says so, and it
  becomes a default only if the park paths hold their line.
- **V3 before V4.** One species end to end proves the level chain, the leaf
  cap and the cook cost before they are multiplied by 400 species.
- **V4 in waves.** The corridor first, because the gate asks for depth
  before breadth. Then the forms that cover the most canopy.
- **V8b after V4 and V8.** It regrows the frames V4 makes, on the date V8
  puts on the wire. Its rule for the engine is set in V3, so no form is
  built that cannot age.
- **V5 after V4.** Stems placed by rule, an understory and shrubs multiply
  whatever tree exists. Placed before the new forms, they would multiply
  the tree the owner has rejected.
- **V9 before leaving the city.** San Francisco is the one place where
  global data can be checked against a survey.
- **V10 can run at any time after V1.** It depends on the record alone.
- **V11 and later wait for the planet plan:** the bounded cache (P5) and the
  planet terrain (P7).

**What a reader sees, and when.** V2: shade under trees, far trees that
match near ones, and parks with their real canopy. V3: one species that
holds up at arm's length. V4: every street reads as its own trees. V5:
woods with an understory, and canopy to the horizon. V6 and V7: the ground
and the street edge. V8: it moves and has seasons. V8b: it ages with the
date. V9 onward: the same anywhere.

**The corridor first: what the game's AAA milestone needs.** The project's
master plan for an AAA-level game (`AAA-PLAN.md`, a draft not yet on
`main`) asks one walkable corridor at the Ferry Building to pass the gate's
eight cards before coverage widens, and counts this plan's V0, V2, V3 and V6
in its plants track. For vegetation that corridor needs, in order:

| Order | Step | What the corridor gets |
| --- | --- | --- |
| 1 | V0 | Its cards, its bench paths and today's cost, so every later change is measured |
| 2 | V1 | Stable trees at 1:1, so the corridor's 122 trees stop moving between rounds |
| 3 | V2a | Shade under its crowns. The master plan's light track counts the same work as "shade under trees"; V2a is its one implementation |
| 4 | V2b | Far planes up Market Street that match the near ones |
| 5 | V3 | The 77 London planes, grown to the leaf |
| 6 | V4 wave 0 | The 35 date palms and 10 laurel figs |
| 7 | V7, for the corridor only | Tree wells, root flare and planting strips along the Embarcadero |

V2c, V5, V6 and V8 follow in their lanes; the corridor has no lawn, so V6
is not on its path. The human round after V4 wave 0 (section 8.4) is the
corridor's vegetation verdict. Everything from V9 on is the master plan's
last milestone, past the city.

**Relative size.** These are estimates from the design panel, not dates. S
is under two weeks of one track, M is two to four weeks, L is one to three
months.

| Size | Steps |
| --- | --- |
| S | VX1, VX2, VX3, V2b |
| M | V2a, V2c, V7, V8b, V10 |
| L | V0, V1, V3, V4, V5, V6, V8, V9, V11, V12, V13 |

**Lanes.** After V0 and V1 the work splits into lanes that touch different
files and can run side by side:

| Lane | Steps | Meets the others at |
| --- | --- | --- |
| Light | V2a, then V8 | V2a needs only V1 |
| Stands | V2b, V2c, then V5 | V2c needs V1's record. V5 needs the forms of V4 |
| Trees | V3, V4, V8b | V3 needs VX1 and VX3. V4 gives V2c's parks their right forms. V8b needs V8's date |
| Ground | V6, V7 | V6 stage 2 reads the canopy map of V2a |
| Data | VX2, V9, V11, V13 | V9 needs the archetypes of V4 |
| Presence | V10 | V1 only |

Each lane keeps the one-subsystem-per-commit rule, and no two lanes merge a
default in the same week: a default's A/B must have one cause. Captures
share two slots on the dev machine, at about five minutes a card, so at
most two look lanes capture at once. A routine round is six cards or fewer
at 1920x1080, about half an hour of both slots; the plan's rounds are
planned against that capacity, not against the number of lanes. Data cooks
need no captures and run beside them.

### 8.4 Where people judge

Numbers can fail a step and the AI panel can filter one. Neither can pass
it. People judge at four points:

| When | What is shown | What it decides |
| --- | --- | --- |
| VX3, inside V0 | The offline hero tree and today's game frames, against photographs | Whether the generator is worth porting as it is |
| After V3 | The hero plane in the game on the vegetation cards, with V2a's shade | Whether real leaves to 20 m and the level chain hold up. Whether `--grown-trees` may become a default for that species |
| After V4 wave 0, with V6 and V7 on the corridor | The gate's eight cards on the corridor | Vegetation's part of the gate's own next milestone is ready. A full gate round is the owner's to call, because the gate scores buildings, people and vehicles in the same frames |
| After V9 | The four arms of section 3.7, blind | Whether global data may draw places nobody surveyed |

**The stop rule.** Until the round after V3 passes, the Trees lane does not
go past wave 0 of V4: the corridor's three species. The other lanes
continue. Light, measured parks, ground and data do not depend on the new
tree.

## 9. Risks

| # | Risk | Mitigation |
| --- | --- | --- |
| VR1 | **Leaf geometry does not fit the frame.** No figure for it exists on Apple silicon, and the published ones lean on a rasteriser this renderer lacks | VX1 measures it before V3 is built, and V3 measures one species before V4 multiplies it. The governor caps leaves and triangles. `medium` keeps real leaves to 12 m and `low` draws none. The fallback is shoot cards from the trunk outward, which still hang on their own nodes |
| VR2 | **Play's look is already 2-6 ms over the rule.** Vegetation can make it worse and cannot fix it | The owner sets the line and what pays for it (VO2, section 5.9). A step that replaces a layer must cost no more than the layer did. The overrun is reported in every bench, never hidden behind the tier's 16.6 ms |
| VR3 | **Generated trees look regular and young.** Parametric growth does that; mature crowns need reiteration, sag and shedding, and open data on branching angles covers a few dozen species | VX3 asks people before the port. Calibration against lidar skeletons and photo sets (section 4.9). The rung ladder says honestly which species are fitted. The hero species comes first |
| VR4 | **Modules repeat visibly** on one tree or across a row | The hero tree is cooked whole. Modules arrive only after the blind test of section 4.7. Enough module variants per look class, measured by the repetition score. Sun and shade modules differ |
| VR5 | **Forms are not ready when the camera arrives,** at driving or flying speed | Cook-ahead by level. The default pack: one form per archetype and size is always in the install. The planet plan's speed governor draws coarser levels when the cook cannot keep up |
| VR6 | **Global data is wrong often enough to show.** Land cover is about three-quarters accurate. Canopy height has about 2.8 m mean error, misses tall forest, and mixes years. Species evidence is thin outside Europe and the United States | VX2 puts a number on it in the one city we can check, before the record is frozen. Hard masks. Height from measurement. Gates per cell and a grade map. Global detail stays opt-in until a region's report is good |
| VR7 | **Licences.** Per-record licences, share-alike map data, a stack of ten or more credit lines, a frozen season archive, a hosted copy with other terms than its source | An allow-list in the ingest tool. ODbL tables kept apart. Credits generated from provenance. Each licence read again at the pinned version |
| VR8 | **Vegetation work sits on three diverged lines,** with five unmerged tracks | Decision VO4 names the base. The tracks in flight are judged at 1:1 before anything is built on them |
| VR9 | **The gate has no reviewer pool and has never run.** Without a human round every step stays opt-in | Decision VO3. The AI panel's agreement on game images is 0.506; it is a filter, not a verdict |
| VR10 | **A hand-over shows:** brightness, coverage or outline differ between two levels | The conserved quantities are tested at bake time. The walk-through clip measures the pop. One light model |
| VR11 | **Hashed alpha shimmers** under strong wind or when leaves uncover the background | Motion vectors for moving leaves ship with it, not after it. Noise only under minification. The whole-frame multisample A/B as a fallback |
| VR12 | **The dev machine.** It had 44 GB free on 2026-12-03 and 189 GB on 2026-12-04, and the global sources are 0.4-1 TB | Decisions VO7 and VO15. Nothing global is downloaded before them. VX2 needs a few gigabytes |
| VR13 | **Scope.** This is many months of work | Every step stands alone and shows a gain. The plan can stop after any step and leave the game better than before it |
| VR14 | **The work this plan builds on exists on one disk.** Five branches and the leaf generator are not on `origin`, and the disk is nearly full | Decision VO14: push them as they are. Bring the leaf generator into the repository with its provenance |
| VR15 | **A second reshuffle.** The planet plan changes its cell id when it is built, or the true projection lands in the middle of a look step | The identity cell is frozen with a version before V1. The placement version is in every cooked key. The true projection is scheduled between steps, and V1's test covers it |
| VR16 | **Cost cannot be proved on a shared machine.** Whole-frame noise is 3.2 ms, and timing vegetation means splitting passes, which changes what is measured | Per-pass timers with the split's own cost reported, three interleaved rounds, benches run alone on a quiet machine |
| VR17 | **Filled parks multiply the fake tree.** V2c draws several times more of today's trees, each a stretched preset, before V4 replaces them | V2c is a data step and says so. Its cards are judged for canopy, not for the tree. It stays opt-in if reviewers prefer the empty park. V4 wave 1 is ordered to reach the park conifers and eucalypts early. Stems placed by rule wait for V5 |
| VR18 | **Startup and memory are already at their limits.** The cold start cooks for about 19 s, the mesh library is at 1,248 of 1,280, and the city's GPU memory is 4.36 GB against a 3.5 GB line | The plant path pages forms instead of building them at start (V3). Vegetation gets its own memory line (section 5.9). No step may add to the cold start |
| VR19 | **Street planting has no standards source outside California.** A rule-made street tree abroad would be a literal | Decision VO16: no rule-made street plants in a region without a recorded standards table. Survey data only |
| VR20 | **Colour gates chase a moving camera.** Exposure and white balance are still being changed by other tracks, and absolute colour bands were set before two camera changes | Within-frame ratios only. The camera state is pinned and recorded with every pair |
| VR21 | **A record format frozen too early.** A published format is hard to change on a planet | A compression bake-off before v1. Format and placement versions in every key. Deltas and tombstones from the first version |
| VR22 | **Pooled forms do not fit their sites.** A symmetric crown on a 3.7 m walk ends inside a facade, or is shrunk until the street trees are a storey tall | Crowding classes from the occluder grid. No branch through a wall. Drawn size checked against the record |
| VR23 | **A tree jumps when it ages.** A re-seeded node or a moved branch between two years reads as a different tree | The stable year step of section 4.10, keyed on plant, node and year. The year test per archetype in CI. Changes in view within 70 m only through the cross-fade |
| VR24 | **Own frames cost streaming time.** Driving through a wood, about 50 frames a second enter the ring (estimate) | The regrow cap and the template fallback (section 4.11). V4 measures frames a second and the 99th-percentile hitch. If it does not fit, the owner decides whether the range of own frames shrinks (VO23); it is never shrunk silently |
| VR25 | **Growth drifts from the city.** On a scaled calendar trees outgrow wires, walls and clearances, or a whole street ages in step | Growth is clipped by the occluder grid and the management rules every year. Surveyed trees are anchored on their survey date. Base ages come from the stand distribution, never one age per street |

## 10. Decisions needed from the owner

| # | Decision | Recommendation | Why it needs the owner |
| --- | --- | --- | --- |
| VO1 | A new workspace crate for the plant layer, below `eo-props`, `eo-player`, `eo-sim`, `eo-audio` and `eo-server` | Yes (`eo-flora`). The growth engine and the plant builder stay in `eo-props` until V4 shows whether they need their own | New crates need approval ([AGENTS.md](../AGENTS.md#stop-and-ask)) |
| VO2 | The frame line for vegetation, what pays for it, and the total play's look must meet | 1.3 ms at `medium` and 2.5 ms at `high`, with casters inside the shadow line, paid for as section 5.9 lists. Play's look is judged against its tier's 16.6 ms with the distance to 10 ms printed in every report | The rule says 10 ms. Play's look is at 12-16 ms today, the README has no vegetation line, and only the owner can move a line |
| VO3 | Who judges, and on what | The AI panel for opt-in merges. Five people outside the project for the four rounds of section 8.4; name the pool. Adopt or amend the gate addendum that V0 drafts: vegetation cards, a vegetation line in the rubric, and one more judged site (a park with lawn and a residential street), because the gate's corridor has 122 trees of three species and no lawn | The gate and its verdict are the owner's, and it has no reviewers today |
| VO4 | The base line and the tracks in flight | `origin/main` plus the 1:1 change is the base, and 1:1 lands with V1. The integration branch is a source of slices, not a base: the sward and the natural ground are taken from it and judged first (V6). arbor3 becomes the growth engine's starting point. The two park asset branches stay unmerged: they are one-place assets, kept as look targets. The generated-service palms retire at V4. From V1 the tree set is the inventory's 136,595 records, not the compiled list's 129,869, so some streets gain or lose trees | It decides what is built on, and what is set aside |
| VO5 | The data sources of section 7, and the downloads | Approve the tables as listed. First download: only San Francisco's tiles of the global layers (a few GB), for VX2 | Data source policy, and some open sets are served from a bucket of the company whose map products are banned |
| VO6 | How ODbL applies to vegetation tables derived from OSM | The same legal review as the planet plan's O6. Keep them separate meanwhile | Licence and business risk |
| VO7 | Where the global cook runs, and its budget | A cloud machine beside the source buckets, with only the cooked cells brought home. An external volume for regional work | Running cost. The dev machine cannot hold the sources |
| VO8 | One licence policy for reference photographs | The three buckets of section 7.4. Share-alike photographs may be measured and shown to reviewers; the 637 non-commercial files leave the set | Two rules are in use today |
| VO9 | What "every species matters" and "believable" mean beyond a surveyed city | The rung ladder of section 4.3, palette caps of 12 trees, 8 shrubs and 12 ground species per stratum, and the meaning of "believable" in section 3.7 | They are the owner's words, and they bound the look, the data and the budget |
| VO10 | How far real leaves reach per tier, and how far they may be thinned | 20 m at `high` (already decided), 12 m at `medium`, none at `low`, with landmark trees unique. VX1 can shorten these, never lengthen them. Inside that range leaves are thinned by rank with survivors enlarged at most 1.41 times | It sets the near budget on a mid-range machine. The enlargement departs from 1:1 |
| VO11 | Collision | Trunks, hedges and planters are solid for people and vehicles. Shrubs and crowns are soft | It changes play |
| VO12 | The calendar | The real date at the place by default, set by the server; a server setting can pin or scale it | Seasons change the look of every screenshot and every matched pair |
| VO13 | The pilot after San Francisco | The Bay Area ring, as the planet plan's O10 recommends | It decides the first tier-R data work |
| VO14 | Back up the branches of section 1 that exist on one disk | Push each to `origin` as it is, `wip/aaa-bounce-light-2026-12-04` and `wip/canopy-light` included: no merge, no force-push | Pushing publishes work, and some of it belongs to other sessions |
| VO15 | Disk before any re-cook | Prune old cook-cache folders by age, keeping `main` and the current tips, until at least 150 GB is free. The planet plan's bounded cache (P5) is the lasting fix | Deleting cache is the owner's call. The cache was 503 GB on 2026-12-03 with 44 GB free, and 189 GB was free on 2026-12-04 |
| VO16 | Street planting where no standards table exists | No rule-made street plants outside a region with a recorded standards table. Mapped trees, rows and hedges only | The street-standards rule covers every street dimension, and its only table is California's |
| VO17 | Measured crowns as the park default | Once V2c has one matched pair and a bench, measured crowns replace the 14 m lattice in every mapped green, although each crown is a stretched preset until V4. The derived crown table stays under ODbL rules in its own table if any OSM polygon shaped it | It changes every park at once, with a tree the owner has already called fake |
| VO18 | How surveyed trees are stored inside the city | San Francisco's trees live in the region's own 128 m tiles (section 3.4) as exceptions, in the same record as the global cells, and the global cells under the city's outline hold no exceptions of their own | It decides whether a city is a special case in data, and what a second surveyed city does |
| VO19 | What "real leaves to 20 m" means for needles and scale leaves | Opaque fascicle and spray meshes in L0, never alpha cards, at the same 20 m. Decided after VX1's needle case, before V4 wave 1 | The decision was made for broad leaves; conifers and cypresses cost more triangles per metre of shoot |
| VO20 | Test hardware, new standards rows and the palms | A base Apple chip and one Vulkan PC for VX1, and who runs them. A tree-well row added to the street standards table. The corridor's generated palms recorded under the generated-asset policy, or replaced before V4 wave 0 | Hardware access and cost; the standards table and asset terms are the owner's |
| VO21 | Growth over time | Growth follows the world date (VO12), anchored on the survey date, and winding the date back shrinks a tree along its path. No death or replanting at the real calendar: the inventory's updates are the truth. A deterministic lifecycle only under a scaled calendar, off by default | It changes what a returning player sees, and a lifecycle makes the city drift from its survey |
| VO22 | The tree algorithm | No wholly new algorithm: the year-stepped engine of section 4.1, with space colonization as a stable driver and the hero's framework as the pollard rule (section 4.12). V3's test decides; a new algorithm only if neither driver passes | It sets the engine every later step builds on |
| VO23 | How far "every tree its own" reaches in geometry | Every plant drawn at L0 to L2 has its own frame; beyond, per-instance variation and the no-repeat rule (section 4.11). Shrunk to L1 only on the owner's word, if V4's cost does not fit | It is the owner's rule, and it sets the streaming cost |

## 11. The next deliverable

V0, in San Francisco. Nothing in it changes a pixel of the game:

1. The vegetation cards as latitude and longitude poses, a contact sheet of
   candidate photographs for the owner's approval, and the seven bench paths
   with their baselines. This gives the first measured cost of vegetation
   per path and per pass.
2. The three experiment reports: what a real leaf costs (VX1), how well
   global data describes San Francisco (VX2), and whether people take the
   offline tree for a photograph (VX3).
3. The record v1 format with a dry run for one district: the tier-S cook
   from the repository, its bytes and counts, the round-trip tests, and the
   list of every seed and hash the stable ids will change.
4. A verdict, from matched pairs at 1:1, on the tracks in flight: the
   clumped lawn and the natural ground.

Before it starts, five decisions are needed: VO3 (reviewers), VO4 (the base
line), VO5 (the first download), VO14 (backups) and VO15 (disk). VO10 and
VO18 are needed before V1 and V3, VO19 before V4 wave 1, and VO20 before
VX1 runs beyond the dev machine. VO22 is needed before V3, VO23 before V4
and VO21 before V8b.

## 12. Status and handoff

Updated 2026-12-09. This section changes when a step lands. The live task
state changes with every step, so it is kept outside the repository, in
`../vegetation-fix-evidence/HANDOFF.md` beside the main checkout. That file
holds the running jobs and how to resume each, the worktrees, the evidence
and the log.

### 12.1 Start here

An agent taking over reads, in this order:

1. This section.
2. The live handoff `../vegetation-fix-evidence/HANDOFF.md`, sections 0
   ("Right now") and 6 ("Running jobs and how to resume them").
3. `../vegetation-fix-evidence/global-plan.md`: the plan of the generic
   generators (wave 2), with the citywide coverage matrix.
4. [AGENTS.md](../AGENTS.md); in this plan, sections 2.2 (the gate),
   4.3-4.5 (traits, leaves, wood) and 8.3 (the steps).

### 12.2 The owner's instructions for this work

All are from 2026-12-09. Quoted where the owner's words matter.

- The work began with flat, untextured plants at the North Lake bank of
  Golden Gate Park. The task: fix them at the cause, then work across the
  map.
- "Recommend you to execute the entire vegetation plan." The plan's
  recommendations count as approved. Downloads, pushes, pull requests,
  cache deletion and human review rounds still need the owner's word.
- "tree looks very awk too." Trees are in scope.
- "make sure you know it will work globally so it's not only for this type
  of the vegetation":
  - a fix goes into the one generator or material that every plant of its
    kind shares;
  - its numbers sit in species rows with sources, never in per-model
    constants;
  - a census test proves that every model of the kind goes through it;
  - captures come from varied places, not only the place where the fault
    was seen.
- "keep the most updated tasks and context in the plan so we can hand to
  other agent or continue". This section and the live handoff are that
  record.

### 12.3 What is built, by step

These commits are on `claude/vegetation-flat-plants-49f21c`, unless a row
says a lane branch. Base `main` is `46b37bbc`.

| Step | What | Switch | State |
| --- | --- | --- | --- |
| Repair: near plants | The sword fern carries its own pinnae, stipes and croziers, at the published 0.5-1.8 m frond. Its far levels keep the near leaf area. Ivy takes its colour from the ground-plants table. Verge roots and logs draw the scanned bark. Bank ferns and root flares cast shade. | `--no-plant-detail` and its parts `--no-fern-pinnae`, `--no-ivy-albedo`, `--no-verge-bark`, `--no-bank-casters` | On in play. Matched pairs exist at the lake bank. The kill switch matches the before frames within 0.0003 mean difference. A bench found no GPU cost on 10 paths, but five of them still need a clean re-run. |
| Repair: coastal shrub near leaves | Leaves on twigs in place of the photo cards | `--shrub-leaves` | Opt-in. In play it drew as a dark solid mass. |
| T1 | No lidar far card inside the surveyed Golden Gate Park | `--no-park-far-dedupe` | On the branch. A capture from more than 300 m west is owed. |
| T2 | arbor2 street trees fitted to their drawn height, at true leaf size | `--arbor-fit` | Opt-in, on the lane branch `veg/t2-arbor-fit`. Not yet integrated. Planes taller than 11.7 m still exceed the variant pool. |
| T3 | The Dolores palm rows follow their DataSF or OpenStreetMap record. The stout fan palms lose the thatch skirt. | `--no-dolores-palm-records` | On the branch. Two contradicted rows are held for the owner. |
| T4 | Inventory trees the exported list lacks; the tree walk's room on the drawn footway | `--inventory-trees`, `--tree-walk-room` | Opt-in, on the lane branch `veg/t4-valencia-trees`. Not yet integrated. |
| V0 A1 | Switch registry `eo-app/src/switches.rs` with census tests against the three parsers | None (tests only) | On the branch. |
| V0 B1-B3 | `eo-render/src/veg_family.rs`; the seven vegetation bench paths as `--segments veg`; `--one-cascade C` | Bench only | On the branch. |
| V0 C2, C3 | Critic noise tool, vegetation cards v2, `cards_check.py` | Tools | On the branch. The noise floor still needs same-binary captures. |
| V0 D1, D2 | `eo-data` `veg_cells.rs`, the eo-hills cells cook, the arbor attachment census | Tools | On the branch. The attachment census fails as expected until V3. |
| Wave 2: G0-G5, L5 | Generic generators, section 12.5 | One per generator | In flight, each lane on its own branch with an adversarial review. Then integrated onto `veg/wave2`. |

Not started:
- V0 A2 (the look digest over registered switches), B4 (drawn counters),
  B5 (`--veg-level`), B6 (`--veg-timers`), D3 (census), D4 (comparator);
- VX1-VX3;
- the noise floor and the V0 baseline;
- V1 and every later step.

### 12.4 Coverage today

This census was taken in the play look, citywide, at the branch's
`1eb1e96b`. Leaf classes:

- **A:** 3D leaves sized from species data.
- **B:** textured cards.
- **C:** untextured straps, blades or leaf ovals.
- **D:** no leaves.

| Class | Before the branch (`46b37bbc`) | At `1eb1e96b` |
| --- | --- | --- |
| A | 84 | about 35,040 |
| B | about 209,489 | about 209,489 |
| C | about 290,052 (58 %) | about 255,096 (51 %) |

- All of the repairs above reach about 146,000 instances, every one inside
  Golden Gate Park. That is why wave 2 exists.
- The meadows, the ground plants, the bedding and the groves are not
  logged citywide. They are missing from these shares.
- Of the 136,595 DataSF inventory records, 89,349 are placed in the play
  look (65.4 %). The drops by cause are in the T4 lane's tables.

### 12.5 Wave 2: one generic path per plant kind

| Generator | What | Reach (instances) | Switch | Proof |
| --- | --- | --- | --- | --- |
| G0 | Species rows `veg-traits-v1` in `eo-data` (section 4.3's schema; every field carries a value, a tag and a source), built by `scripts/world-data/build-veg-traits.py` | Every generator below | None: pixel-equal | Medium |
| G1 | A leaf venation program on the shared blade material, chosen by leaf type | 227,722 | `--no-leaf-venation` | Large |
| G2 | One shadow rule for plants: a plant casts into cascade 0 when its drawn height reaches a threshold derived from the cascade's texel size (V2a's plant slice) | 247,297 | `--no-plant-cast-rule` | Large |
| G3 | The pinnate frond as a ground-plants form, for every fern | 36,489 ferns, plus the strap ferns inside the verge instances | `--fern-pinnae` | Medium |
| G4 | One procedural wood path (`props_lib2/wood.rs`) | 131,028, plus the hedge | `--plant-bark` | Medium |
| G5 | A ground mat of lobed leaves sized from their rows (ivy, plantain, litter) | 119,350 | `--ground-mat` | Medium |
| G6 | Shrub near leaves from rows | — | — | Held for V5 |
| L5 | A generator census: every props plant model maps to exactly one generator; level cover as a ratchet | All | None | Small |

### 12.6 Findings handed to other tracks

- **Streets.** Survey parking narrows both footways by half a parking
  lane. On Valencia Street that is 2.23 m, below the 2.286 m tree minimum,
  so the furniture walk refuses real trees there. 210 records are lost
  citywide this way.
  - The street work is fixing it on its own branch.
  - Vegetation code does not change street widths.
- **Light.**
  - The sky term for untextured plants exists only under
    `SF_GAME_CINEMATIC` (`props_draw.wgsl`), which the play look does not
    set.
  - The bank meadow reads very yellow in sun. Whether that is a material
    or a light fix is open.
  - Both are written up for the light track, because vegetation does not
    edit the shared lighting shaders.
- **Tests.** `agents::tests::the_play_looks_population_runs_and_draws_as_on_main_with_the_switches_off`
  fails without any vegetation change. It is not checked on `main` yet.

### 12.7 How to take over

1. Compare the branch tip with section 12.3. Read "Right now" in the live
   handoff.
2. To resume a stopped workflow, use its script path and run id from the
   live handoff.
   - First remove any empty lane worktrees it left, and their branches. A
     lane's `git checkout -b` fails while its branch exists.
   - Never delete a lane branch that has commits.
3. Integrate lanes by cherry-pick in the vegetation worktree.
   - On a conflict, keep every lane's switch, registry row, README row and
     `PropLibrary::key_with` entry.
   - Then run `cargo test --release -p eo-app --bins -- switches::` and
     each lane's filtered tests.
4. To prove a look:
   - capture with the play look through the critic's `run-eo.sh`;
   - use the same pose list and order before and after, and split runs
     the same way on both sides;
   - grep the logs for `panicked` and `props settled false`;
   - show matched pairs and their mean difference;
   - show the kill switch's frame matching the before frame.
5. To prove a cost, size the proof by section 2.2 and CLAUDE.md. A large
   change takes a `bench_ab.py` A/B: GPU serial sum and the fastest CPU
   frame, beyond the measured noise.
6. Keep the record current:
   - update the live handoff whenever a step starts or ends;
   - update this section whenever a step lands.
7. Push, open a pull request or merge only on the owner's word.

### 12.8 Open decisions for this work

- **VO8:** the licence buckets for reference photographs. Many vegetation
  cards wait on it.
- **VO3:** the judges for the gate.
- **VO5:** the downloads of global layers.
- **VO14:** backups.
- **The Dolores rows:** the 23 rows with no source, and the two rows whose
  records contradict each other.
- **The Market and Steuart planes:** pollarded or naturally raised crowns.
  A matched photograph is needed before V3 sets the form.
- **The bank meadow's yellow:** a vegetation fix or a light fix.
- **GP_SPECIES from 20 to 32:** it shifts model ids. Recommended inside
  V1's announced window.
