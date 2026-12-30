# Earth Online: the native build

`native/` is a Cargo workspace that builds Earth Online as a desktop
program: a GPU-driven renderer on [wgpu](https://wgpu.rs) that draws the
whole of San Francisco from open data, with streets, buildings, terrain,
water, sky and weather, simulated traffic and people, a walking and driving
player, sound, an interface and an online server.

The project is early and in active development. Many systems are first
versions, some content is missing, and the program changes quickly. Nothing
in this document is a statement about how a frame looks: the project's
recorded visual-quality verdict is REJECT (see
[Docs/VISUAL_QUALITY_GATE.md](../Docs/VISUAL_QUALITY_GATE.md)), and only a
new blind review can change it.

- [Crates](#crates)
- [Requirements](#requirements)
- [Build and run](#build-and-run)
- [Command-line switches](#command-line-switches)
- [Environment variables](#environment-variables)
- [Where the data comes from](#where-the-data-comes-from)
- [Optional assets](#optional-assets)
- [What is drawn](#what-is-drawn)
- [Tests](#tests)
- [Known issues](#known-issues)
- [Performance target](#performance-target)
- [Licences](#licences)

## Crates

| Crate | What it holds |
| --- | --- |
| `eo-data` | Loaders for the city files in `public/data/sf/` (streets, footprints, elevation, land cover, roof colours), the semantic place index (`places`, `--npc-life`), and the street standards / worldwide hierarchical rulebook registry (`us-ca-sf`, `jp-tokyo`, `nl-amsterdam`). No GPU. |
| `eo-assets` | Hash-verified model loading (GLB), the binary model cache, the building kit's material registry and map bake, placement of the hand-built buildings, the scanned surface sets. |
| `eo-kit` | The procedural building planner: classification, facade layout, storeys and bays, shop fronts, roofs, and the mesh emitters for each level of detail. No GPU. |
| `eo-streetscape` | Worldwide parametric street, junction, block-perimeter sidewalk, parking, roadside-zone, 3D elevation, and creator-bound `StreetContract` / `StructuresHandoff` / 32-byte `VertexSemantics` layout engine. No GPU. |
| `eo-street` | The street surface: cross sections, junctions, corners, kerb ramps, crossings, lane paint, tile meshes, opt-in `--streetscape` adapter, and the building floor and foundation rules. No GPU. |
| `eo-look` | The lighting model as pure functions: sun position, analytic sky, fog, the light rig, exposure, tone curve and shadow cascade fitting. No GPU. |
| `eo-sky` | Weather schedule, clouds, marine layer, rain and wetness, moon and stars, street-lamp photometry. No GPU. |
| `eo-water` | The shoreline field, the FFT ocean spectrum, wind, water optics, surf and the open-sea grid. No GPU. |
| `eo-landmarks` | Bridges, the quay wall, piers, seawalls, plazas, landmark towers, the Ferry Building, the corridor's streetcar rails and quay railing, and the open-space ground as plain meshes. No GPU. |
| `eo-farshore` | The land beyond the city out to the horizon, cooked from elevation tiles. No GPU. |
| `eo-structures` | Grade-separated roads (freeways, ramps, road bridges, tunnels): their vertical profiles, deck, support and portal meshes and collision triangles, behind `--structures`; the joins a host builds the street again with (`build_joined`: junction legs, capped, raised and lowered stubs), the tunnels' bores, lights and terrain cuts (`--tunnels`). It reads the street plan and never edits the street surface itself (eo-street draws the joins). No GPU. |
| `eo-props` | Street furniture, traffic and pedestrian signals, signs and sign atlases, street trees, parked cars, placed per tile by rule. No GPU. |
| `eo-sim` | The headless world simulation: traffic, signals, pedestrians, population and level of detail, tile-keyed and multi-threaded; with `--npc-life`, persistent residents (`life`, `routing`, `stalls`, `venues`, `social`). No GPU. Its `traffic_lab` example writes an offline top-down replay of the traffic rules on synthetic junctions ([Docs/TRAFFIC-LAB.md](../Docs/TRAFFIC-LAB.md)). |
| `eo-agents` | Vehicle bodies and people cooked into one GPU-ready library (wheel rigs, lamps, skeletal motion, atlases), the handheld props (`props`, `--npc-life`), the animals (`creatures`: the bulldog, the rock pigeon and the American crow from `public/assets/animals/`, each skinned from a clip set of its own), the near-field hero's live poses, facial blendshapes and controller (`pose_pool`, `morphs`, `--npc-hero`) and the unified digital-human pack (`human_dna`, `--player-dna`), and the feed from the simulation to the renderer. No GPU. |
| `eo-player` | The on-foot controller, walk and drive cameras, the player's car, input mapping and the streamed collision world, on Rapier. No GPU. |
| `eo-render` | Scene build and the wgpu renderer: GPU culling and LOD, occlusion, streaming and uploads, and every render pass; the near-field hero people's own pipelines (`people_hero`, `people_hero_probe`, `people_strands`, `--npc-hero`, `--player-dna`). |
| `eo-ui` | Title screen, menus, settings, map and HUD, drawn with wgpu over the 3D frame. |
| `eo-audio` | Sound bank, real-time 3D mixer, output devices, the city's sound director and the animals' sounds (dogs', pigeons' and crows', from their clips). |
| `eo-net` | Online foundation: UDP transport, handshake, snapshots, client prediction and interpolation. No GPU. |
| `eo-server` | The headless authoritative server binary, scripted bots and network benches. No GPU. |
| `eo-app` | The game binary: window, fly-through, `--play`, `--ui`, `--connect`, and the offscreen bench. |
| `eo-builtin` | The copies of the crates' data tables built into eo-app and eo-server (`eo_data::tables`): the tables the crates read at run time, kept here so a table edit rebuilds this crate and the binaries, not every crate that reads it. No GPU. |

Other folders:

- `assets/` holds small tracked inputs: manifests of the [optional
  assets](#optional-assets), the sound credits, the roof-colour and ground
  tables, the fallback font, and the placement modules of the hand-built
  buildings.
- `tools/` holds the Node scripts that made the optional assets'
  provenance manifests from their sources. Inside the repository they
  download only into `external/<set>`; the manifests they rewrite are the
  tracked ones in `assets/` and `eo-props/data/`.
- `*/data/` folders hold reference answers and tables that the crates and
  their tests read. Some were exported from the earlier browser
  implementation of the game, whose exporters are no longer in this
  repository; treat them as fixed test fixtures.
- `vendor/wgpu-hal/` is wgpu-hal 30.0.2 with one change to its Metal
  backend: a shader module whose label contains `[relaxed-math]` is compiled
  in Metal's relaxed math mode instead of fast math (the agents' draw shader
  with the cinematic look; every other shader as upstream). The workspace
  uses it through `[patch.crates-io]`; its `EARTH-ONLINE.md` records the
  source, the change and how to carry it to a new wgpu.
- `bench-out/`, `cache/` and `target/` are generated per machine and
  ignored by Git.

## Requirements

- A stable Rust toolchain that supports edition 2024 and let chains (Rust
  1.88 or newer), installed with [rustup](https://rustup.rs).
- A GPU and driver that wgpu supports: Vulkan or DirectX 12 on Windows,
  Vulkan on Linux, Metal on macOS. The project is developed and tested on
  Windows. macOS (Metal) builds, runs the bench and runs the tests, but is
  not a reference platform; Linux builds are untested.
- A C/C++ compiler for the crates that build native code (`meshopt` and
  others). On Windows that is the MSVC build tools; on Linux, `gcc` or
  `clang`.
- On Linux, the ALSA development package (for example `libasound2-dev`) for
  the audio output.
- Disk space: the first run cooks models, building tiles and textures into
  `native/cache/`, which grows to several gigabytes.
- Python 3 (its standard library only) for `scripts/setup-assets.py`, the
  one-time download of the [optional assets](#optional-assets) into
  `external/` at the repository root (about 2 GB more disk).
- Node.js only if you use the scripts in `tools/` or the asset-store scripts
  at the repository root.

## Build and run

First-time setup, once, from the repository root: download the optional
assets (people, motions, scanned surfaces, sound, sign art, far-shore
elevation; about 2 GB) into the git-ignored `external/` folder. Run it again
after a pull that changes a manifest; files already present and verified
are skipped, and an interrupted run resumes.

```sh
python3 scripts/setup-assets.py
```

The game runs without them too, with those features off (see
[Optional assets](#optional-assets)). Run every other command from
`native/`.

```sh
cargo build --release
cargo run --release -p eo-app                  # windowed fly-through
cargo run --release -p eo-app -- --play        # walk and drive
cargo run --release -p eo-app -- --ui          # title screen, HUD and pause menu over the fly-through
```

The first start is slow: the city is read, models and building tiles are
cooked and cached, and shaders are built. Later starts read the cache.

The landmark tables (`eo-landmarks/data/*.json`) are read at run time
(`eo_data::tables`), not compiled into the crates that use them. A binary
run from the folder it was built in reads them from there, so an edit shows
on the next run with no build, and its log names each table that differs
from the binary's own copy (`eo-builtin`) with both SHA-256 digests. A copy
run from elsewhere (an evidence `bin/` folder, a packaged build) and
`--no-live-data` use the binary's own copies. Shot manifests list every
table read, its digest and the copy used (`build.tables`). A `cargo build`
after an edit rebuilds `eo-builtin`, `eo-server` and `eo-app` only.

The release profile keeps line-level debug information (`debug = 1`), and
dependencies are optimised in the dev profile too, so a debug build is
usable but a release build is the one to measure.

### Controls

Fly-through (default):

| Input | Action |
| --- | --- |
| Right mouse button | Toggle mouse look |
| W A S D | Move |
| Q / E | Down / up |
| Shift / Ctrl | Faster / slower |
| F | Print the camera position |
| Esc | Release the mouse; press again to quit |

`--play`:

| Input | On foot | Driving |
| --- | --- | --- |
| Click the window | Capture the mouse | Capture the mouse |
| W A S D | Move (camera relative) | W drives forward, S reverses, A/D steer |
| R | Sleep when beside the bed | |
| Shift | Run; held straight ahead, sprint | |
| C or Ctrl | Crouch | Look behind (C) |
| Space | Jump | Handbrake |
| M | | Cycle car radio stations and Off |
| F | Enter a car or board a powered boat within reach | Get out |
| E | At a landmark's lift stop: ride up to its deck, or back down | |
| V | Place a new car ahead (a test helper) | |
| F8 | Save the physics location, nearest named street and player state | Save the location, vehicle state, load and wheel contacts |
| F9 / Shift+F9 | Show or hide the DevLogs drawer / clear it | Show or hide the DevLogs drawer / clear it |
| `[` / `]` | Step the time of day back / forward 30 minutes | Step the time of day back / forward 30 minutes |
| `\` | Sync the clock to current San Francisco local time | Sync the clock to current San Francisco local time |
| K | Cycle weather presets and the dynamic weather schedule | Cycle weather presets and the dynamic weather schedule |
| P | Photo mode (below) | Photo mode |
| O | Fly mode (below) | Fly mode |
| Esc | Open Pause menu (Map, Settings, Resume, Quit) | Open Pause menu (Map, Settings, Resume, Quit) |

Hold W or S to change direction. The car brakes first, then moves in the
requested direction near a stop. Hold W and S together to keep braking.

In local play, use **F** to board a powered boat from the dock or water. At
the helm, **W/S** apply forward or reverse thrust and **A/D** steer. Release
the controls to coast, and press **F** at low speed to disembark. Launch with
`./target/release/eo-app --play --drive-boat` to start at a motor yacht's helm.
This start uses the existing water, boats, and boat motion features.

Local play loads the eight close-view Blender hulls and their
matched collision. **F** boards from a deck access point or takes the helm
when you reach it. Hold **C** or **Ctrl** to pass through low clearances.
Both sailing yachts have a cockpit wheel and an auxiliary diesel. Approach from the stern steps, then use **W/S** for forward or astern thrust. The personal watercraft uses its
aft boarding step for direct access to the riding position.

For local animated boarding and visible drivers, launch with
`./target/release/eo-app --play --vehicle-entry --vehicle-occupants`.
**V** places a car and **F** uses the nearest accessible vehicle. To try
the bicycle, add `--ride-bicycle --bicycle-color blue`. **F** mounts or
dismounts a stopped bicycle, **W** pedals, **S** brakes and **A/D** steer.

After a release build, run `tools/play-traced.sh` from `native/` for High or
`tools/play-traced.sh --quality ultra` for Hyper. Both use path tracing,
ray-traced shadows and reflections, adaptive glass and glass history
reprojection. The launcher enables advanced PBR on builds that offer it.
Dynamic resolution targets 60 FPS with a minimum scale of 75% per dimension
on High and 85% on Hyper. Use `--no-dynamic-res` for fixed resolution.

Every local play tier keeps the same map. Saved graphics presets leave the park,
Ferry Building and its interior, roads and tunnels, garage decks and lights,
parking lots, bridge detail, furnished homes, shops, fuel station, station
interiors, surveyed trees and coastal habitats in place. Explicit command-line
switches still take precedence, including `--no-grove-trees`, `--no-landmark-trim`,
`--no-inventory-trees`, `--no-lot-surface`, `--no-lot-cars`, `--no-garage-structures`
and `--no-garage-lights`. Use `--play-look` for matching captures.

Interactive `--play` enables these features by default:
`--quality high` (with smooth real-time solar progression), virtual geometry
for nearby opaque buildings and landmarks (`--no-virtual-geometry` turns it off), grade-separated
roads and tunnels (`--structures --tunnels`), diveable coastal habitats and
reefs, the furnished 21 Beaver Street terrace house (keeping the downtown
spawn unless `--beaver-house` or a `--house-*` switch is passed), street PBR,
lane traffic wear and surveyed pavement age (`--road-wear --pavement-age`),
tapered plain joints, kerbside bikeways, surveyed kerbside parking and
mid-block crossings (`--street-tapers --bikeways --survey-parking
--midblock-crossings`), Market Street's surveyed brick footways
(`--market-brick`), rear-yard detail (`--yard-detail`), surveyed street
tree keeping, sizing and species (`--tree-keep --tree-sizes --tree-species`),
the SF species table's street forms with the cited allometry overrides and
young-tree sizing (`--species-table --allometry-fix --young-trees`), each
species' own distant forms (`--species-lod`),
kit facade glass/weathering/patina/window depth, indirect light and soft
shadows, wet reflections, vehicle detail, crowds and pedestrian shading,
night photometry, foliage/nature shading, the cinematic camera model, and
camera/post-processing polish (`--taa-polish`, `--rcas`, `--auto-exposure-v2`,
`--dof`, `--motion-blur`, `--bloom-karis`, `--motion-vectors`; `--render-scale` / `--taau` stays
`1.0` native unless set via CLI or Settings), and, since the blind review of 2026-12-05, `--arbor2`,
`--leaf-fall`, `--palm-leaflets`, `--tree-crowns`, `--cinematic-shaders`,
`--night-light`, `--window-glass`, `--rt-refine`, `--kit-relief` and
`--supermarket`, each with its `--no-` form. `--play-round3` also turns on
three that passed round 3 of that review, `--npc-life`, `--pigeons` and
`--pier-piles`; they stay off by default until their cost comes down
(`--no-play-round3`, or each one's `--no-` form, wins when it comes last).
The map's real places are on in the play look since 2026-12-08 (AGENTS.md,
Kill switches): Golden Gate Park with all its layers (`--no-golden-gate-park-all`,
or any one `--no-park-*`) and the underground stations with their art
(`--no-subway`, `--no-subway-art`), lit as `--subway` lights them on the literal
line and as round 3 reviewed them: the interior volumes, the station patina and
the station GI (`--no-interior-volumes`, `--no-station-patina`, `--no-station-gi`).
Optional DataSF and parcel tables degrade
gracefully with a log line when absent. Every feature still honours
`--quality <tier>` and its `--no-<feature>` kill switch; `--bench --play`,
`--bench` (`medium`), and `--connect` stay untouched.

The title bar shows the frame rate, and in `--play` the clock time, weather,
mode, speed and the player step time; at a lift stop it starts with the
lift's prompt (in `--connect` the prompt is the HUD's).

**Photo mode** (`--play` and `--connect`, P; `eo-app/src/photo.rs`). The
player's input is frozen (in `--play` the local world holds still too; in
`--connect` the server's simulation runs on). A free camera flies or orbits
within 30 m of the player, swept as a ball against the collision world: mouse
look, W A S D fly (orbit: W S nearer and farther), Q E down and up, Shift
faster, Ctrl slower, O orbit or fly. The lens runs 14 to 200 mm (35 mm
equivalent: the field of view across the 36 mm width; the wheel), Z X roll.
The panel has three pages (Tab: Camera, Look, Frame; Up and Down choose a
setting, Left and Right change it, H hides it; it fades back while the camera
moves and docks left or right). Camera: focus (on your eyes, at an AF point,
the centre or a rule-of-thirds crossing, F, or a distance; the depth of
field's near and far limits are shown, a reticle marks where the focus is
taken and G turns focus peaking on, never saved), aperture (f/1.4 to f/22,
or off) and the iris (9 rounded blades, 7 or 6 straight blades, an ideal
circle). Look: exposure compensation (plus or minus 3 EV), a look (Neutral;
Warm film, an 81A warming filter; Cool, an 82B cooling filter; Monochrome,
Tri-X 400 through a yellow, deep yellow, orange, red or green contrast
filter) at a strength, fade, vignetting and grain. Frame: a letterbox
(2.39:1, 1.85:1, 4:3, 1:1) whose opening can be moved up or down, the
rule-of-thirds guides, a local time of day (only you see it), the capture
size and the panel's side. Enter saves a PNG at the window's size or rendered
at twice it, with its settings beside it, into the photos folder
(`EO_PHOTOS_DIR`, else `photos` in the application-data folder). The HUD is
hidden while photo mode is on; P or Esc leaves. The game's own keys (E, R,
V, F, U and the rest) do nothing while it is on. The depth of field and finish
are `eo-render/src/photo_mode.rs`; post's display (the filmic display or the
camera look, `--blender-camera`, `--photo-finish`, `--look cinematic`) takes
its output in place of the frame, as before, and the frame's bloom is added
in photo mode's finish instead of in post.

**Shader lab** (`./target/release/eo-app --shader-lab`). The free camera starts
above the city facing three material samples on a glowing plinth. The left
sphere stays matte. Comma and period step through the loaded kit palette.
Opaque finishes replace the centre copper sample and transparent finishes
replace the right glass sample. The title shows the selected finish and
sphere. With `--no-kit` only the initial samples are available.

| Control | Action |
| --- | --- |
| Right click, then move the mouse, or use the arrows | Orbit the model or look around in flight |
| Wheel or W / S | Move closer or farther in orbit. In flight the wheel changes the lens and W / S move the camera |
| A / D and Q / E | Circle and change elevation in orbit, strafe and move vertically in flight |
| O | Switch between orbit and flight. Entering orbit centres on the point ahead at the last orbit distance |
| Tab / Shift+Tab | Tour city views in either direction, including streets, walls, glass, water and landmarks |
| R / Home | Reset the current view or return to the stand |
| 1 / 2 / 3 and [ / ] | Select 13:00, 18:00 or 23:00 and step by half an hour |
| K | Cycle fog, rain, overcast and clear weather |
| M / Space | Cycle light, dense and no smoke, or freeze the smoke motion |

In flight, turning smoke on places a plume four metres ahead. In orbit it
rises around the pivot. This diagnostic volume uses opaque depth and the
key light direction after display mapping. Transparent surfaces do not stop
the plume. Use the city's own views for effects that depend on specific
geometry, animation or render passes. The lab does not enable every optional
pass. `--lab-smoke` starts with light smoke and also works with `--shader-lab
--shots` at a fixed smoke phase. For a repeatable front view with
`--ground-scale 1`, set `eye` to `[1539,120.91,-362.1]` and `look_at` to
`[1539,120,-366]`.

**Planetary flight** is opt-in. From `native/`, run
`./target/release/eo-app --play --planet` or add
`--planet-at 27.35,86.925,7200` for latitude, longitude and ellipsoid
height in metres. The pilot uses zero geoid separation. The flight keys
below still work, with movement accelerated above 10 km. Keys 1 through 5
go to orbit, the Himalayas, the date line, the north pole and central SF.
Outside SF, T lands a first-person controller on walkable dry terrain
or an attached roof. W A S D walk, Shift runs, Space jumps and T resumes
flight. The capsule uses the existing player step count. It waits at a
cell boundary until the next collision island and draw are both ready.
Over water or where landing is refused, T follows the surface at 1.7 m.
O or Escape returns to the parked SF player. O enters flight again.
Vehicles and the fixed-step city simulation stay in their original frame.

The regular SF scene takes over inside the elevation grid below 3.5 km.
Outside that view, the renderer draws an adaptive WGS84 mesh in the
existing far-shore pass. The source is [NOAA relief](../public/data/planet/)
with optional Bay terrain and the SF survey. The half-degree source cannot
supply street detail. Negative heights display as still sea, including low
inland basins. The pilot uses a hard scene cut and resets temporal history.
Remote movement is a local navigation session. City traffic, the dynamic
Bay water simulation, driving and networked avatar travel stay in SF.

At low altitude, `--planet-surface-detail` adds slope-dependent soil and
gravel from the shared 4K CC0 library and a sky reflection on the sea.
The terrain keeps its coarse relief when scans are unavailable.
Use `--no-planet-surface-detail` to restore the plain surface.

With `--planet-ground-albedo`, nearby exposed soil and rock use the linear
colour of the shared park dirt and gravel scans. The relief still controls
slope, shoreline and the distant land colour. Secondary rays use the mean
scan colours at terrain vertices near the cut origin. They omit fine texture
and, by default, surveyed overlays. Missing scans or `--no-planet-ground-albedo`
keep the previous land tint. This option requires `--planet-surface-detail` and CC0.

With CC0 walls enabled, `--planet-roof-laps` changes the regional kit's
opaque raster treatment on near-horizontal upward faces with the
`membrane-roof` finish and a valid building-local metre UV0 chart.
Decks authored with that finish qualify too. The shared scan remains.
Filtered 1.05 m roll seams and staggered 6.2 m end laps replace the
coarse panel grid. Other finishes, including `deck-concrete`, and the SF
city retain their usual treatment. `--no-planet-roof-laps` restores the
previous shader. The launch status reports prerequisites only.

With `--planet-trace-finishes`, rays hitting terrain in the active cut
also test the survey boundaries used by the ground pass. Enable
`--planet-lumen`, `--planet-surface-detail` and at least one of
`--planet-footways`, `--planet-cover` and `--planet-parking`.
The secondary hit uses the available scan's mean linear colour. Fine
texture detail stays in the primary draw. Unavailable surveys or scans
and `--no-planet-trace-finishes` keep the underlying terrain response.
The lighting report records a bound survey and traced frames after
publication. It cannot establish that a ray struck any particular lot.

On a ray-query device, use `--planet-lumen --lumen --rt-gi --rt-reflect`
with `--lumen-radiance-cache --rt-shadows` for local GI, reflections and sun
visibility. The renderer builds a bounded acceleration structure for
the resident surface and buildings. A cut retires the previous region
and its lighting history. Coarse flight and unavailable lighting data
use the raster fallback. `--no-planet-lumen` disables the regional path.
`--no-planet` or `--no-fly-mode` disables it. `--no-planet-cache` skips
planetary disk caching. The
[combined integration checklist](../Docs/COMBINED-INTEGRATION-CHECKLIST.md)
covers the Lumen history reset and supervised SF return checks.

`--planet-clusters` lets the GPU select the visible opaque groups of resident
regional kit buildings with the current camera. Each leaf keeps up to 128
source triangles. The cut allows up to 32,768 groups and 32,768 leaves.
The GPU joins adjacent selected index ranges of the same object and
vertex base before drawing. A gap or rejected leaf ends the draw. Keeping
continuous ranges together preserves the source draw's interpolation.
The extra indirect buffer uses 20 bytes per leaf (640 KiB at capacity).
With `EO_PLANET_CLUSTER_EVIDENCE=1`, the v2 offscreen receipt includes the
selected records and the actual submitted spans after a 112-byte header.
The reader expands the spans against the original leaves and checks both
arrays, including unused slots. Readback is off in ordinary play.
Glass keeps its own draw. Lighting and collision keep the full admitted
geometry. An incompatible cut or device uses direct draws for the whole
cut, as does `--no-planet-clusters` (the default). The
`planet.clusters` status reports the route, memory and encoded draws.
An encoded draw alone does not establish pixel visibility.

`--planet-package <file.json>` mounts a local region. For version 1 supply
`source`, `attribution`, `license`, `version` and a `placements` array.
Each record contains an unsigned numeric `key` unique within the source,
`building` and `sha256` from the registered Blender exterior manifest,
`lat`, `lon`, `offset_m` above the sampled grade and clockwise `yaw_deg`.
Version 2 also accepts `kit:<record-key>` for a surveyed building in the
native city planner. The existing planner generates the exterior at
grade zero. The adapter subtracts its surveyed centroid before applying
the destination placement. Pin `sha256` to the lowercase hex of
`eo_assets::region::generated_revision` on that cooked model. A changed
cook fails verification. Legacy packages and hosts without a kit palette
show material base colours.
The controller uses the producer's collision ranges, excluding glass and
non-colliding details. The original v2 planner remains available for
exact older model hashes. Those and v1 Blender models retain whole-mesh
collision. Interiors and interactive doors are absent.

The [regional cook](eo-app/examples/planet_package.rs) also accepts a
bounded OSM API JSON map. Select `berlin` (default), `canberra` or
`bay-area` after the coordinates. The Bay Area profile uses the existing
San Francisco low-rise height, facade and material priors for regional
surveys. Recorded OSM geometry, heights, levels and supported material
tags retain priority. Untagged buildings receive procedural estimates.
Optional regional footways and road cover use the same pinned survey.
Append `neighborhood` after the profile name to cook the
additional facade detail into a distinct, revision-checked package.
For mapped building parts, append `graded-roofs` after `neighborhood`
to allow upper windows above a lower wing. Each obstructing part must
have its own recorded height or level count, share the outline and match
the exact wall segment. The cook records the range of terrain elevations
possible at each anchor. A placement outside that range requires a fresh
cook. Omit `graded-roofs` to restore full-height blocking. Rebuild both
packages from their attributed extracts after a kit producer change.
Append `footways` to keep path, cycleway and footway surveys from the
same pinned source. Use `--planet-footways --planet-surface-detail`
to show measured, on-grade widths in the active building package. Only
asphalt, concrete, paving stones and gravel with available shared CC0
maps replace the ground finish. Existing terrain supplies collision,
depth and lighting. The grid is bounded to 4,096 segments and 65,536 cell
references. An oversized grid leaves the original ground in place.
Use `--no-planet-footways` to remove the measured paths.

`--planet-cover` also requires surface detail and a footway-enabled
regional survey. It fills closed at-grade primary road outlines with the
shared asphalt scan. Where an outline lacks a surface tag, the cook
requires compatible tagged primary road centrelines with evidence through
the interior. It reports the outline IDs and the source of the inferred
finish in `surveyed_paths`. The Berlin sample uses this inference.
Missing data, unsupported shapes or a full grid leave the terrain finish
in place. Measured paths take priority. `--no-planet-cover` removes the
road finish.

`--planet-parking` adds surveyed surface lots to the same regional
grid. The initial surveys cover South San Francisco and San Bruno. The
package must contain the verified source extract, use the `footways`
recipe and have resident buildings. Enable `--planet-surface-detail`
and supply the shared asphalt scan. The survey must identify closed,
at-grade asphalt parking. The renderer reports admitted way IDs under
`surveyed_paths.asphalt_parking`. It keeps the terrain height and
collision mesh. Existing roads and paths have priority on overflow.
`--no-planet-parking` restores the previous finish. With all three
survey switches off, the grid is unbound.

`--planet-turf` uses the shared clump sward for verified grass in the
Canberra and Berlin footway surveys. Enable `--planet-surface-detail`,
`--planet-footways`, `--planet-cover` and `--clump-sward`. Paths and
paving take precedence. Missing survey coverage or unavailable sward
layers leave the existing ground in place. With `--play-prefetch-materials`,
startup requires a verified lush and worn pair when both surveyed turf and
clump sward are requested. Prefetch reports a missing pair as an error.
Where regional finish tracing is active, a ray uses the same mask with
a linear mean of the two plates.
If that mask does not fit, the ground keeps its prior finish too.
`--no-planet-turf` restores the earlier ground and ray behavior.

Nearby blades also require direct 4096 px sward plates, active regional
tracing and the shared lawn and foliage controls. They use the same
verified survey boundaries and receive traced light in the opaque pass.
The ground stays in place where blades are unavailable. Individual blades
do not enter the regional caster build or provide motion vectors.
`--no-lawn-blades` retains the ground finish. With offscreen
`EO_PLANET_BLADE_EVIDENCE=1`, inspect `rendering.regional_blades_gpu`
for the submitted instance count. Use the frame to check actual visibility.

Append `furniture` to pin the four-seat bench model in the same v2 cook.
Use `--planet-furniture` to load up to 32 public benches beside resident
buildings, within the existing regional mesh and trace limits. The
current cell takes priority, then distance and OSM node ID. In a crowded
cell a change of at least 0.5 m from the last selection may reorder seats.
When the visible set changes, the worker replaces drawing and collision
together, including on a walk within one cell. The source must
specify a surveyed ground-floor node, direction, wooden seat, backrest
and no armrests. The 1.92 m profile and frame finish come from the kit.
The centre and four feet must stand on dry, detailed terrain. A kit
palette is required. When the trace budget fills, the remaining benches
are omitted from both rendering and collision. Resident benches use
regional lighting and the shared wood and painted steel CC0 maps when
loaded. Older packages and `--no-planet-furniture`
leave both the geometry and collision out. `--no-planet-cache` also
bypasses the shared bench model cache.

`--planet-trees` (off by default) draws the package's mapped `natural=tree`
nodes and `natural=tree_row` ways with the same prop system the city uses.
A species or genus the map names chooses the model among the 306 survey
species; otherwise the place's plant list does (`eo-props`
`veg_stand_in.rs`: own name, genus, family, then leaf type and crown shape; a
palm is the library's one palm). The survey models need `--photoreal-trees`;
without it each tree takes its species' street form. Trunks inside a mapped
building, a road outline, a road with a mapped width or a parking stall are
left out, as are trees in a closed water way or off the resident ground (water
mapped only as a relation or coastline excludes nothing); the counts are in
`planet.trees` of the live status, and the `planet_trees_draw` run-time toggle
(0 or 1, default 1) hides them. The trees take the frame's sun and sky. They
cast no sun shadow in the regional view, are not in its ray scene, and have no
far impostors, so each model draws to its own draw distance (the street forms
to 360 m) even with `--tree-impostors`. Their GPU buffers and pipelines are
built after the city's props, and only once a drawn cut has trees.

Keep the attributed
[Berlin extract](https://api.openstreetmap.org/api/0.6/map.json?bbox=13.40480,52.51910,13.40640,52.52060)
and its source notice together outside Git. For the surveyed fixture use
the tangent origin below. From `native/`, the first command writes
`target/berlin-map.region` and its notice beside `target/berlin-map.json`.
It refuses to overwrite either output.

```sh
cargo run --release -p eo-app --example planet_package -- target/berlin-map.json 52.52 13.4055
./target/release/eo-app --play --planet --planet-at 52.51994,13.405,100 --planet-package target/berlin-map.region
```

The [Canberra campus fixture](eo-app/tests/osm-derived/v1/canberra.NOTICE.txt)
contains four OSM ways in three level-16 cells. Copy both files into a
fresh directory so the cooker writes outside the source tree.

```sh
mkdir -p target/campus
cp eo-app/tests/osm-derived/v1/canberra.json eo-app/tests/osm-derived/v1/canberra.NOTICE.txt target/campus/
cargo run --release -p eo-app --example planet_package -- target/campus/canberra.json -35.278 149.1186 canberra
./target/release/eo-app --play --planet --planet-at -35.278,149.1186,895 --planet-package target/campus/canberra.region
```

For a route, pass two to four `--planet-package FILE` arguments. Each
stop needs a distinct version 2 OSM survey and its local extract.
Keys 6 through 9 jump to the stops in order. `--no-planet-package`
disables all of them regardless of argument order.

The camera starts above the coarse relief. Only the sports centre in
the Canberra example has a tagged storey count. Missing heights,
brick finishes and window spacing use procedural estimates. The extract
does not supply streets, detailed elevation or imagery. At detail level
the stream includes diagonal neighbours across parent boundaries to keep
nearby footprints and ground in the same cut.

With the play kit active the OSM path resolves each group against the
world's kit palette. The shared kit atlas and available CC0 maps use the
producer's indexed metre UV0 on opaque regional groups. Their coordinates,
gradients and normal-map basis follow the building across cuts. Material slots
and scene indices are local to that draw. Stable identity comes from the
source, way ID and group, with both model and producer revisions.
Remote draws use the regional mesh stream. Regional ray queries use
the same published geometry when `--planet-lumen` is active.
Each resident building has a local facade record at its terrain anchor.
Glass uses the ordinary glass material. Remote packages lack baked room
dimensions so the frame omits procedural interiors. Secondary effects such
as procedural weathering can still depend on the current local frame.
The placed model fits its plinth and thresholds to resident ground triangles
for drawing and collision. The anchor, roof, source model and package pins
stay fixed. This fits the local mesh to the available coarse elevation data
and cannot recover unsurveyed steps or entrances.

The v2 `osm` block pins the local frame, profile and SHA-256 of the
same-stem `.json` extract. The loader accepts up to 16 MiB and 256 OSM
way footprints within 2 km of the origin. Each placement pins the
producer revision (`producer_sha256`) and serialized model (`sha256`).
The package cook fixes facade detail, doors, paint and bevels on the
cooking thread. Play quality still applies to ordinary city geometry.
A kit source change requires recooking the package even if model bytes
are unchanged. Use a fresh basename for the extract and its notice.
The planner projects the source once, keeps separate building parts and
uses the terrain grade at each surveyed centroid. Heights inferred from
levels and regional finishes are estimates. Keep the extract and its
notice with the derived package. © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
See the [data guide](../Docs/CITY_DATA_PIPELINE.md) for attribution,
distribution and source obligations.

`--no-planet-package` keeps flight and skips the package regardless of
argument order. `--no-planet` restores the ordinary city path. Set
`EO_PLANET_BERLIN` to the absolute path of the cooked `.region` for
`cargo test --release -p eo-app --bin eo-app planet_berlin`. The optional
tests expect the three parts of outline 23853131 in the December 19
extract. An updated map can change the input and expected geometry.
The `planet_canberra_pinned` filter cooks the included fixture offline.
Set `EO_PLANET_CANBERRA` to an absolute package path to test a separate
cook. For the heavier CPU play check set `EO_PLANET_CANBERRA_WORLD` to
the absolute package path and run
`cargo test --release -p eo-app --bin eo-app planet_canberra_full_play_world`.

For the isolated renderer check, set both `EO_PLANET_CANBERRA` and
`EO_PLANET_BERLIN` to the absolute package paths. During a GPU fixture
window run `cargo test --release -p eo-app --bin eo-app planet_registered_regions_gpu -- --nocapture`.
Set `EO_PLANET_TEST_FRAMES` to a directory to keep the paired frames.
This test uses an unjittered diagnostic object/material target and kit bake. It
checks visible opaque and glass IDs, reverse depth, eviction and re-entry.
It does not assess the full play look, 4K detail or frame budget.

To check the full city load, High play settings, flight, grounded walk,
SF return and terrain control without a window, run the CPU test alone.
It builds the entire SF world and can take several minutes.

```sh
EO_PLANET_BERLIN_WORLD="$PWD/target/berlin-map.region" cargo test --release -p eo-app --bin eo-app planet_berlin_full_play_world -- --nocapture --test-threads=1
```

Only the owning level 16 leaf emits a placement. Manifests are limited
to 1 MiB, with at most 256 simultaneous
placements and 3 million indices. The package revision is the SHA-256 of
the file bytes. An `eo-server` started with `--planet` and optionally the
same package sends reliable cell entries and the revision to the client.
The client retains the latest entry. Player simulation and network
snapshots still cover the SF region.

**Fly mode** (`--play`, O; `eo-app/src/fly.rs`). A free camera leaves the
player where they stand and flies anywhere, through anything, as the
windowed fly-through does. Unlike photo mode the world runs on: traffic,
people, the clock and the weather keep moving, and the simulation's focus,
the streamed models and the sound follow the camera, so the city is alive
where it flies. The player holds still (a car is held on its brakes) and
collision stays streamed around them. It starts at the game camera's view
and lens: mouse look, W A S D fly along the view, E or Space up, Q down,
Shift five times faster, Ctrl a fifth, the wheel the cruising speed (12 m/s
at first, 1 to 400 m/s, 25 % a notch, kept for the next flight). `[` `]`, `\`
and K step the clock and the weather as on foot; the game's other keys (E, R,
V, F, P, F8) do nothing while it is on. O or Esc returns to the player's
camera. The title bar shows "flying" and the speed. `--no-fly-mode` takes it
away.

**Teleport** (T in fly mode; `fly::landing`, `fly::teleport`). The player is
stood on the first surface straight below the camera that a body can stand
on (a roof, a deck, a street, the ground), facing the camera's heading, and
fly mode ends there. Over water deeper than 1.22 m with nothing above it the
player swims: at the surface, or at the camera's depth when the camera is
underwater. With the camera under the ground the player stands on the
surface a map arrival takes there. The arrival is the online fast travel's
(eo-net `arrival_state`: still, on foot, off any lift), except that the cars
stay where they were (a driven one held on its brakes) instead of being
parked beside the player, where they could land in a wall. Refused, with the
reason in the title bar: a slope over 45°, a spot inside or under a building
(a building's collision within 80 m overhead), or no headroom for the body.
The collision tiles there are made resident first, so the frame waits for any
still being cooked. The title bar names the nearest street.

**Map teleport** (`--play`, the pause menu's map; eo-ui `Ui::map_teleport`,
`fly::map_landing`). A click on the map that moves no more than 6 px before
its release marks a pin there (a drag still pans); the pin's card names the
nearest street and has "Teleport here". A second click within 0.45 s and
12 px of the first (a double-click) teleports at once. The player lands on the
mapped street or path nearest the pin within 40 m (never a freeway, its ramps
or a road in a tunnel), else at the pin itself, as fly mode's teleport lands
from 1000 m over that point (on a street, or a deck over it; at the pin, the
ground, a roof, or the sea to swim in), keeps their heading, and the game
resumes there. When there is nowhere to land, the card says why and the map
stays open. `--no-map-teleport` gives the map as before; `--capture-ui
map-pin` draws a pin and its card.

Among the map's marks (eo-ui `map::MapPois`: the garages, the stations and
the rail lines, see the kill-switch table), the pause map pins the places the
run builds by hand (`MapPois::places`, eo-ui `pins.rs`, eo-app `map_pois.rs`):
each a badge by kind (landmark, fuel, station) and a name, a fixed size in
pixels at every zoom, at the position the data that places it gives. The
landmark registry's records this run built (the Golden Gate Bridge, the Bay
Bridge's west span, the Transamerica Pyramid, Salesforce Tower, Coit Tower,
Sutro Tower and City Hall) at their anchors; with the second landmark pass,
the Ferry Building at its clock tower and Mission Dolores Park at its
boundary's centre; with `--park-conservatory`, the Conservatory of Flowers on
its building record. The stations are the map's own station marks (with
`--subway`), not pins. A name goes beside its badge where it covers no other
pin, name, mark label, card or control, else it waits for a closer zoom; a
badge under a card or the controls is hidden (and takes no click) until the
map moves it clear. A click on a pin marks that place (its card names it) and
a second click or "Teleport here" goes there through the map teleport above:
to a landmark's viewpoint where `native/assets/landmark-viewpoints.json` names
one, else the walkable street or path at grade nearest the landmark outside
the box it is drawn in, so the player lands beside it on the street, not on
its roof, a tower's deck or under a bridge (the decks are reached by their
lifts). The places are on the pause map only, not the HUD radar.
`--no-map-places` leaves them out (the other marks as they are),
`--no-map-pois` every mark; `--capture-ui map-places` draws the opening view
with its pins, `map-place` a clicked pin and its card.

The map carries the city's rail lines, each in its own colour (BART, the
Muni Metro, the streetcars of the E and F lines, the cable cars and
Caltrain), in the street and under it
(`native/eo-landmarks/data/sf-rail-lines.json`: each running way's line from
the OSM route relations that hold it; no yard, siding, spur or crossover).
They start hidden: the player shows them with the "Transit lines" toggle
(`--no-map-hide-lines` shows them from the start). On the pause map each
station (with `--subway`) is a round train badge, the place pins' size at
every zoom; zoomed in (from 0.9 px/m) each garage is a parking badge; the HUD
radar keeps their dots. A panel under the top bar (top left) has a toggle for
each layer of marks the run has: Landmarks, Stations (their badges, boxes and
entrances), Transit lines (with their key while shown), Parking and Fuel,
each with its badge and how many marks it holds, and the freeways' line under
them all, so the panel is the map's legend. A hidden layer is gone from the
pause map and the radar (a place it holds is unmarked); the choice holds until
the game quits, through closing and opening the map.

The marks' colours are a palette built from the design system's tokens
(`eo-ui` `map_palette.rs`): "harbor" by default, white glyphs on mid-tone
badges (coral landmarks, blue stations, amber fuel, green parking) and the
freeways in a quiet slate in place of the amber; `--map-palette-signal` (dark
glyphs on the tokens' bright colours) and `--map-palette-glass` (dark glass
badges, coloured glyph and rim) are the other two; `--no-map-palette` the
classic colours. Each palette's badges reach WCAG 2.2 AA non-text contrast
(3:1) against the map's land, water, parks and buildings, and their glyphs
against the badge (a test). The map declutters by zoom: place pins whose
badges would overlap merge into one badge with their count, which a click
zooms in on, and a mark's label that would cover another waits for a closer
zoom (`--no-map-declutter`). A pin's card gives the straight-line distance
from the player and the walking time at the California MUTCD's walking speed,
3.5 ft/s (`ped-clearance-walking-speed` in the street standards;
`--no-map-walk-time`). `--no-map-rail-lines` draws only the tunnel ways as
before, `--no-map-station-icons` the stations' dots, `--no-map-layers` no
panel with every mark drawn. `--capture-ui map-lines` draws the opening view
with the transit lines shown, `map-no-stations`, `map-no-landmarks` and
`map-no-parking` with one layer hidden, and `map-fuel` the fuel station's pin
(a fuel pump badge on its canopy's record at 19th Avenue and Lincoln Way) with its card.

### Online

```sh
./target/release/eo-server --bind 127.0.0.1:47800                      # the server
./target/release/eo-app --connect 127.0.0.1:47800 --name ada           # a client (--play controls)
./target/release/eo-app --connect 127.0.0.1:47800 --name bo --spawn 1549,-366,3.14
./target/release/eo-app --connect local                                # a server inside the client process
./target/release/eo-server bots --connect 127.0.0.1:47800 --count 16   # scripted bots
```

`--net-sim RTT,JITTER,LOSS` (round trip in ms, jitter in ms, loss in
percent) impairs a client's link in both directions. `eo-server bench`,
`eo-server bandwidth` and `eo-server predict` measure the server, the
bandwidth on a busy street and client prediction. Clients and bots must
use the server's `--ground-scale` and its `--structures` / `--tunnels`;
the handshake refuses one whose world differs and says why.

### Packaged builds

`scripts/release/package.sh <label> [out-dir]` (after
`cargo build --release -p eo-app -p eo-server`) packs a playable copy into
`dist/EarthOnline-<version>-<label>.zip`: `eo-app`, `eo-server`, the
platform's launcher from `scripts/release/launchers/` (it starts `--play`),
[Docs/PLAYING.md](../Docs/PLAYING.md), and the files tracked at `HEAD` that
the game reads at run time: `public/`, `native/assets/`, each crate's
`data/`, the street-standards table and the licences. The folder keeps the
repository's layout. A packaged build finds its files as a checkout does:
the crates' tables, `native/assets/` and the model cache are under
`eo_data::native_dir()`, which is the `native/` folder the binary was built
in while that folder exists, and otherwise the `native/` folder beside the
data root found from the working directory or the executable. The cache is
`native/cache/` inside the game's folder unless `EO_NATIVE_CACHE` names
another. Optional off-repository assets are never packed.

[`.github/workflows/release.yml`](../.github/workflows/release.yml) builds
and packs Windows x64, macOS arm64 and Linux x64 for every pull request into
`main` that touches the game (the zips are the run's artifacts for a week),
and for a pushed `v*` tag publishes them as a GitHub Release:

```sh
git tag v0.1.0
git push origin v0.1.0
```

The builds are not code-signed; PLAYING.md tells players how to open them.

Presence at landmarks (`eo_net::presence`): the server owns the hour, how
fast it runs and the weather, and every snapshot carries them (a client
eases toward the server's clock, so friends see the same sunset;
`--time-of-day`, `--day-rate` and `--weather` set a local server's).
Other players are drawn as Rocketbox people in their account's body,
moved from their replicated speed and state (walk; stop with the feet
closing together; step through a turn on the spot; emotes), on a smooth
path through the snapshots, and no street person is drawn in a player's
body. The emotes are edited at the bake (`eo_agents::pose_edit`): a
one-arm wave with the forearm swinging, a point with the index finger out
and the head turned along the arm, a selfie with a phone in the hand
(`eo_agents::rig`), and a crouch. The ground under each body darkens
where the body takes light from it (`eo_agents::rig::contacts`): each
shoe, each shin and thigh and a crouch's seat is a box, and a patch on
the ground around it takes away the share of the sky the box hides (its
exact view factor) and, a few centimetres from a sole, the sun it blocks,
out of the light the renderer puts there (eo-render `agents_draw.wgsl`
`ag_contact`, in the agents' glass pass; none in a tunnel's bore, where the
bore's own light draws the body). Name tags hang over each head as it is
drawn, fade with distance (opaque to 12 m, 0.35 at 25 m, gone at 40 m),
hide behind buildings and, from a GPU depth probe of the frame, behind
anything nearer than the head (a passer-by, a pole, another player), and
step aside or up with a leader line rather than cover another tag or a
face. In the window, 1 to 4 wave, point, crouch and take a selfie, 0
stops, and T fast-travels to the next landmark viewpoint
(`assets/landmark-viewpoints.json`; the server checks the request and
lands the player there half a second later).

```sh
./target/release/eo-server bots --connect 127.0.0.1:47800 --count 12 --landmarks   # bots that walk up to the viewpoints, emote, travel on
./target/release/eo-app --connect local --net-shots scenes.json --out DIR --width 1600 --height 900 [--pair-before DIR2]   # landmark captures (eo-app/src/net.rs); DIR2: the same instants with --no-remote-bodies --no-name-tags
```

### Ride a train

From `native/`, run `./target/release/eo-app --play --ride-train BART`. Other
choices are `J`, `K`, `L`, `M`, `N`, `T` and `Caltrain`. The ride camera opens
inside a car. Move the mouse to look around, use Home to face forward, V
to cycle between the car, the outside and the nearest platform, R to change
direction and left or right to switch lines. T switches between the ride
camera and the player on foot. Esc leaves the ride. The player stays at the
starting location. To visit the walkable Embarcadero entrance instead, use
`--play --embarcadero`.

The [rail extract](eo-landmarks/data/sf-trains.NOTICE.txt) covers both
directions of the San Francisco BART trunk, the six Muni Metro lines and
Caltrain through Bayshore. Each service follows a repeating game timetable
on the simulation clock. The OSM relations give the plan, portals and stops.
Grades and depths between portals are inferred. Embarcadero retains its own
deck and art. The [Central Subway](https://www.sfmta.com/projects/central-subway-project)
has a shared platform elevation for each pair of tracks, a vaulted hall at
Chinatown–Rose Pak and distinct finishes at Union Square and Yerba Buena.
At [16th Street Mission](https://www.bart.gov/stations/16th) and
[24th Street Mission](https://www.bart.gov/stations/24th), the island platforms
have different glazed tile patterns, stair flights, recessed lighting and
suspended direction signs. The lifts and stairs in these halls and the
Central Subway are scenery. Other stops use representative station bays,
canopies or a street stop sign. Only Embarcadero has walkable station access.
The doors open on the mapped boarding side where known. A ride selects
another trip when the current trip ends.

With the optional people and motion sets, nearby passengers wait behind
the tactile strip, check their phones, walk, talk in pairs and sit in
the cars. At selected level boarding areas underground, a passenger steps
off before the waiting rider steps on. The car and platform share the
passengers' trip, door and clock, so a camera cut preserves the exchange.
Seated riders shift their weight and standing riders brace as the car brakes.
This is a visual simulation. The player stays in place and passengers do
not cross steps at street stops or Caltrain platforms.

The [BART car](https://www.bart.gov/about/projects/cars) has an onboard
display with a simplified [regional diagram](https://www.bart.gov/system-map).
The marker follows the eight San Francisco calls. The destination, boarding
state and Mission arrival boards use the game timetable. No live service
data is required.

The ride uses `--rail-lighting` and the regular play lens. Use
`--play-look --shots --rail-lighting` for the same lighting and lens. The station look uses
the shared 4K scans for metal, concrete, stone, tactile paving, ballast
and herringbone pavers where available. With the optional sign-art set,
the station names use the verified Overpass face. Without it, the small
bitmap alphabet still works. The gloss of the platforms, the lamp spacing
and the wear around the sign fixings are approximations informed by
[Montgomery Street](https://commons.wikimedia.org/wiki/File:BART_train_at_Montgomery_station,_October_2017.jpg),
[Chinatown](https://commons.wikimedia.org/wiki/File:Shuttle_train_at_Chinatown_station_%281%29,_November_2022.jpg)
and [Glen Park](https://commons.wikimedia.org/wiki/File:Glen_Park_station_platform,_March_2018.JPG).

For close-ups, `--rail-lighting` includes `--rail-finish`. Each cab, passenger
and door window has its own glazing coordinates. Underground reflections
combine the station probe where available, screen reflections and a model
of the platform lights. Above ground the glass uses the city lighting and
sky. To compare finishes under the same lights, pass `--no-rail-finish`.
The [Blender export](../scripts/blender-subway/cabin_light.py) stores the
visibility of the ceiling lights and surrounding cabin in the interior
meshes. Both travel with the car. The renderer samples the shared rubber
and fabric scans and lights each deck from its own pair of strips.
To photograph the doors on foot, start with
`--play --embarcadero --rail-lighting --anamorphic`.

For a repeatable moving shot, use the same time in seconds for
`agent_sim_time_s` in a still and `rail_time_s` at the start of a clip.
The latter advances by the existing simulation frame index, including
the doors, riders and station commuters. The weather clock stays independent.
The six takes start outside Embarcadero, move through the fare gates and
platforms, then visit Chinatown and 4th & King.

```sh
./target/release/eo-app --play-look --rail-lighting --anamorphic \
  --clip tools/critic/cards/sf-rail.clips.json --out bench-out/rail-clips
```

To film onboard, set `"train_car": {"line":"BART","direction":0,"car":1}`
on a clip. Car 0 is the front cab. Both `eye` and `look_at` are metres
relative to the car centre at rail height. Positive Z points toward the
car's nose, positive X right and positive Y up. The camera stays on that
trip. A clip that extends past its terminus returns an error.

```sh
./target/release/eo-app --play-look --subway --trains --rail-riders \
  --rail-lighting --rail-finish --anamorphic --width 3840 --height 2160 \
  --clip tools/critic/cards/sf-rail-interiors.clips.json --out bench-out/rail-interiors
```

For a southbound BART sequence from Embarcadero through the Mission, use
`--clip tools/critic/cards/sf-rail-mission.clips.json --out bench-out/rail-mission`
in the command above. The first trip reaches 16th Street at 332.48 seconds
and 24th Street at 435.03 seconds. Each stop lasts 20 seconds.

The six Embarcadero canopies use the existing stairwell locations, lengths
and street levels. The glass and metal details are inferred from the
[BART canopy project](https://www.bart.gov/about/planning/sfentrances).

At 4th & King the active tracks are 5 and 6. The
[terminal extract](eo-landmarks/data/sf-terminal.NOTICE.txt) adds the five
other islands and their ten tracks to the first switches. These tracks
are scenery. The switches do not move or route trains. The deck width
follows the track spacing through the curve. Overhead supports span the
paired wires above all six islands. Their positions are estimated using
[Caltrain’s typical pole spacing](https://www.caltrain.com/projects/electrification/construction).

The five [original train models](../public/assets/trains/trains.provenance.json)
are made with [Blender](../scripts/blender-subway/build_trains.py). The
[route builder](../scripts/world-data/build-sf-trains.py) reads the pinned
OSM extract. Stations and trains use the shared CC0 material arrays.
Detailed scans require the optional CC0 sets. The covered sections use
local lighting and approximate reflections from the ceiling strips. The
exterior uses the city lighting. In a shot, `"agent_sim_time_s": 5` catches
southbound BART and the outbound N dwelling at Embarcadero.

The cab shapes and door patterns follow [BART's new cars](https://www.bart.gov/about/projects/cars),
[SFMTA's LRV4 delivery photographs](https://www.sfmta.com/blog/your-first-new-muni-train-san-francisco)
and the [Caltrain B and C car elevations](https://www.caltrain.com/media/35388/download)
on page 8. Amber exterior signs follow the direction of service. The BART
trunk uses the Blue Line destinations and Caltrain uses San Francisco and
San Jose. The train simulation covers only the local part of those journeys.
The embedded Muni rails use the Ferry Building corridor's grooved section.
The [BART gauge](https://www.bart.gov/about/history/facts) and Caltrain's
[mainline rail, concrete ties, clips and ballast](https://www.caltrain.com/media/36353/download)
(chapter 2) are modelled separately. Individual fittings, wear, ballast
shoulder slopes and tie spacing through bends are approximations.

## Vehicle registration

From `native/`, build the same checker the Blender exporter calls.

```sh
cargo build --release -p eo-agents --example vehicle_presets
target/release/examples/vehicle_presets > earth_vehicle_presets.json
target/release/examples/vehicle_presets --check VEHICLE_ID /path/to/body.glb
```

Keep the checker in that checkout. Install the JSON and
`scripts/assets/earth_vehicle_export.py` from the repository root together
in Blender's user `scripts/startup` folder. Restart Blender. The exporter
uses `EO_REPO_ROOT` from the environment or the desktop configuration.
Rebuild the checker and regenerate the menu whenever the registry changes.

Assign each surface in Material Properties → Earth Online. Preserve the
base pigment and texture maps for factory finishes. A compatible explicit
preset such as `VehicleLeather@tan-leather` can override a finish.
`@own` (`VehicleInterior@own:dial-mark`) keeps the part's own base colour on
a fleet body, where the slot's standard finish replaces it otherwise.
Use `VehiclePaint`, window glass, `VehicleTyre`, `VehicleHeadlamp` and
`VehicleTaillamp` on the actual parts. Assign each additional lamp and
cover separately. Use triangle geometry with unit normals, finite UV0
and embedded 4096 × 4096 maps. A separate windshield, side glazing, two
door mirrors and a cabin mirror are required on workshop cars. Use
`VehicleMirror@silvered-glass` for mirror faces. Give each side a transparent
`VehicleHeadlampLens`, a `VehicleTaillampLens` and a `VehicleLampReflector`.
Keep the reverse, indicator and brake emitters distinct. The checker inspects
indexed surfaces and decoded map dimensions. Inspect the sightlines and lens
clearances in the game. Local workshop play requests per-pixel car reflections
with `--car-rt --no-car-rt-maps` and `--rt-contact`. Use `--no-car-rt` to disable the
vehicle trace, `--no-coupe-lens-glass` to compare the lamp covers, and
`--no-coupe-metallic` to compare the base paint without the mapped finish.
Keep four wheel hubs with matching spin children,
the driver's seat and door hinge, and hinge extras for moving panels.

File → Export → Earth Online Vehicle runs the engine check before replacing
the active workshop receipt. It reports unresolved materials by node and
primitive. Fix each problem and export again. A new custom finish needs an
explicit compatible mapping in the shared registry and a test. Unused
material entries do not count toward coverage. The game repeats validation
when loading actual mesh data and can fall back to the private coupe after
a rejected manual import. Confirm the expected vehicle in the garage.

`--check` also measures the shape of the outer panels and adds it to the JSON as
`panel_quality`, with a short list on stderr. It reports and never edits. By
default it does not change whether a car registers.

```sh
target/release/examples/vehicle_presets --panels body.glb                       # shape only, any GLB in metres
target/release/examples/vehicle_presets --check ID body.glb --panel-quality off    # the old output
target/release/examples/vehicle_presets --check ID body.glb --panel-quality strict # exit 2 on a fail, or a skin too coarse to tell
```

Each finding names the panel (node/material/index), a plain place such as `left
front door, upper rear`, the position in metres, and the size:

- **Surface ripple**: height in mm and slope in degrees against the smooth surface
  through the neighbours. **Shading ripple**: the same for the normals alone.
  0.25° warns and 0.5° fails, whatever the height. This limit is derived, not a
  car standard: a mirror tilted by 0.25° moves its reflection 0.5°, the width of the
  sun. Makers keep
  [their own limits](https://compositesworld.com/articles/automotive-composites-taking-subjectivity-out-of-class-a-surface-evaluation).
- **Wandering crease or edge**: sideways mm against a smooth curve. 0.58 mm warns
  (one arcminute seen from 2 m, also derived) and 1.16 mm fails.
- `power_per_m` is the roll wave number of
  [ASTM C1651](https://store.astm.org/c1651-11.html), without a verdict.

Paint, glass and any open panel of 0.05 m² or more, veneered doors included, come
first and give the `verdict`. Small trim and parts seen through glass or gaps are
listed after them with their own `other_verdict`.

A finding is a `fail` only when differently built fits agree within a factor of two.
Otherwise it is `check by eye` and shows both numbers (`second_look`). It does not
stop a strict check.

`too coarse` is not a pass: the triangles could hide a 60 mm bump, and
`shortest_wave_mm` says what the panel can show. `not judged` means too small or too
cut up. `judged` is the share of the panel that was fitted. Long smooth forms such as
flares and smooth S-bends in a line are left out, so a dent as long and even as a drawn
form is missed. Look at each place before repairing it. The Blender exporter shows the list as a warning, keeps it in the text
`Earth Online panel shape` and beside the GLB as `<sha256>.panels.json`, and has a
“Stop on bad panel shape” option.

The workshop checker is for a local car. Fleet registration validates each
source detail level during cooking, including factory liveries and dedicated
plate, bus and cargo surfaces. Run
`cargo test --release -p eo-agents --lib automotive_registration` for the
registration tests. Keep private workshop models out of the fleet.

Every fleet-v4 body and studio car has baked wear masks, kept out of the
repository in the asset store ([Docs/ASSET-STORE.md](../Docs/ASSET-STORE.md)).
`native/eo-agents/data/vehicle-masks.json` pins them per body (the GLB's
SHA-256, bytes and SHA-256 per file); a body whose masks are not fetched is
still drawn, without them, and the log says `masks not fetched` once per
body. Masks that are present but wrong (another build's or another body's,
a stale digest, the wrong size, bad coordinates) fail registration: the body
is not drawn. From the repository root,
`EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_masks.py --fetch`
copies and checks them into `external/vehicle-masks/` (or the folder
`EO_VEHICLE_MASKS_ROOT` names), and its push option uploads them. Without the store,
passing Blender 4.5.3 to the baker bakes them again from each shipped LOD0 GLB
without changing it (`build_fleet_v4.py` runs it for fleet-v4; run it with
its set option set to studio-cars after rebuilding the studio cars; its check option verifies
without baking). Per body, `<set>/<body>-lod0.masks.png` is 4096 × 4096 RGBA
at 8 bits, linear, rows top to bottom: R ambient occlusion (1 open, the road
included), G cavity (1 in a panel gap or recess), B edge wear (1 on a sharp
convex edge), A dirt (1 heavy: low on the body, facing the road, creases,
dust on open tops). `<set>/<body>-lod0.mask-uv.bin` holds a unorm16 atlas
coordinate per triangle corner of that GLB, keyed by the GLB's SHA-256.
`native/eo-agents/data/vehicle-masks.provenance.json` records the Blender
version, script digests and fixed bake settings. `--car-wear` reads the
masks in the car shader (occlusion on the finest level; with CM3's age and
dirt layer the cavity, edge-wear and dirt channels where a body has them).

The same bodies have crash cages (Docs/CAR-MATERIALS-PLAN.md, CM11). A cage
is a coarse set of control points; a dent moves them, and each drawn vertex
follows its nearest ones by baked weights. Like the masks, they are kept in
the asset store and pinned by `native/eo-agents/data/vehicle-cages.json`,
every level of detail:
- A body whose cages are not fetched is drawn undented, and the log says
  `cages not fetched`.
- Cages that are present but wrong fail registration.
- `build_cages.py --fetch` copies and checks them into
  `external/vehicle-cages/` (or `EO_VEHICLE_CAGES_ROOT`); its push, check,
  verify and blender options work as for the masks.
- `<set>/<body>-lod<k>.cage.bin` holds the cage points and eight unorm16
  weights per vertex in the GLB's node order. Wheels are rigid (zero
  weights).

The dent maths is `eo-player`'s `crash_marks`: the depth from the hit's
energy through Campbell's crush model, fitted per body class from NHTSA
barrier tests (`native/eo-player/data/crush-stiffness.json`). To test,
run `cargo test --release -p eo-player --lib crash_marks` and
`cargo test --release -p eo-agents --lib cages`. `--car-damage` draws the
dents (and the crash marks) from the cages in the car shader.

The cars' stickers and marks (Docs/CAR-MATERIALS-PLAN.md, CM9) are records in
CM2's shape, `native/eo-agents/data/car-decals.json`: each sticker's size, place,
colours, how common it is and how it ages, every number sourced. Their art is
original SVG (`scripts/assets/car-decals/art/`, drawn by `make_art.py` from the
records with its own stroke font: no seal, agency mark or real number), drawn by
`build_atlas.py --build` (numpy; Blender 4.5.3's Python has it) into a 4096 × 4096
albedo atlas and an aux atlas (R ink, G edge band, B fade class, A coverage), kept
in the asset store and pinned by `car-decals-atlas.json` with provenance beside it;
`EO_ASSET_REMOTE=<store> python3 scripts/assets/car-decals/build_atlas.py --fetch`
copies and checks them into `external/car-decals/` (or `EO_CAR_DECALS_ROOT`).
`car-decal-frames.json` holds, per fleet body, where each sticker goes, found in the
GLBs by `frames.py`. `eo_agents::automotive::decals` reads all three; an atlas not
fetched is a note, a wrong one is refused. `--car-decals` draws the stickers in
the car shader; `cargo test --release -p eo-agents --test integration car_decals`
runs their tests.

Every shipped car's tyres (fleet-v3, fleet-v4 and the studio cars) are
measured, and three generic tyre types (passenger, light truck, bus and
truck) have baked 4K tread and sidewall maps, kept out of the repository in
the same store (Docs/CAR-MATERIALS-PLAN.md, CM7). The wheels' sourced figures
(tread and sidewall designs, wear bars, the rubber new and bloomed, brake
rotors and calipers per body class, and the numbers of the procedural rotor
and caliper textures in `eo-render/src/agents/` with their measured
replacements) are records in
`native/eo-agents/data/car-wheels.json`, in the material record shape.
`native/eo-agents/data/vehicle-treads.json` pins the maps (bytes and SHA-256
per file) and keeps each body's tyres by the URL of its finest GLB: type,
brake record, whether the tread map lies on the tread face, and for LOD0 and
LOD1 each tyre's radii, band, modelled grooves, tiles and knots. A type whose
maps are not fetched leaves its tyres drawn without them, and the log says
`treads not fetched` once per type; maps present but wrong, or tyres measured
on another build, fail registration: the body is not drawn. From the
repository root,
`EO_ASSET_REMOTE=<store> python3 scripts/assets/enhance-vehicles/build_treads.py --fetch`
copies and checks them into `external/vehicle-treads/` (or the folder
`EO_VEHICLE_TREADS_ROOT` names), and its push option uploads them; passing
Blender 4.5.3 to the baker measures and bakes again (the same bytes), and its check option
verifies without baking. Per type, `<type>/tread.normal.png` and
`<type>/sidewall.normal.png` are 4096 × 4096 RGB tangent-space normals and
`<type>/tread.hao.png` and `<type>/sidewall.hao.png` 4096 × 4096 RGBA, linear
(height, occlusion, void or lettering, wear bar or rib); the list's `packing`
says how each is laid. `--car-wheel-master` draws the maps, rubber and brake
records in the car shader (with `--car-materials`). Run
`cargo test --release -p eo-agents --lib treads` for their tests.

## Command-line switches

`--golden-gate-park-all` enables `--golden-gate-park` (at 1:1 human scale) together with all 26 companion `--park-*` layers in a single switch, in both `--play` and standard/bench modes. Any later `--no-park-*` or `--no-golden-gate-park` flag overrides an individual layer (for example, `--play --golden-gate-park-all --no-park-birds`), and `--no-golden-gate-park-all` clears all 28 switches. `--play` and `--play-look` draw the whole park by default since 2026-12-08 (a place in the map, AGENTS.md Kill switches); plain runs, tiers and `--play --bench` without the play look leave it off, so the layer notes below that say opt-in describe those runs.

`--play --golden-gate-park --park-materials --park-trees` starts beside Blue Heron Lake at human scale. The park uses the mapped lakes and footways, the restored footbridges, and the USGS lake relief. Explicit scale arguments override its 1:1 defaults. `--capture-golden-gate-park --golden-gate-park --park-materials --park-trees` renders the overview and standing view. `--no-park-materials` keeps the same geometry and selects the original surface shading for comparison. `--park-trees` places Monterey cypress, Monterey pine and blue gum in stands within the wooded park, with the same crown type and size at both rendering distances. Their stand pattern follows the [Golden Gate Park National Register nomination, section 7](https://npgallery.nps.gov/GetAsset/c1fdf718-784e-42c5-92fd-055bc965e42b/). Individual species assignments are inferred. `--no-park-trees` restores the previous tree selection. The park, its material treatment and its grove selection are opt-in. Add `--park-canopy` to replace inferred woodland positions with crown estimates from SF Planning’s mapped canopy and a 2 m LiDAR height raster. Close trees use each segment’s fitted crown axes and orientation. Distant trees keep its height and equivalent crown area. Mapped street trees retain priority. The matched mapped palms use the game’s palm models. Other individual species and trunk locations are inferred. [Source notice](../public/data/sf/golden-gate-park-canopy.NOTICE.txt)

The Polo Fields cycling oval follows asphalt ways 476283407 and 476283408. The May 18, 2022 USDA aerial gives median road RGB values of about (180, 178, 178) and (173, 172, 172), sampled every metre along each centerline and half a metre to either side. The corresponding pavement-to-lawn luma ratios are 1.30 and 1.26, using turf 12 m inward. These ratios guide the rendered material under the game lighting. The pavement texture and collision remain shared with the park paths. With `--park-polo-track` and `--park-margins`, opt-in `--park-cycle-verge` seats the outside of the drawn and walkable asphalt into the rendered turf. Short clipped blades are rooted just outside both edges. The material carries the existing turf scan to the asphalt, with patches of dry grass and exposed aggregate at their common edge. In the 60 cm USDA aerial the darkest part of the four median shoulder profiles is 0.93–1.01 times the adjacent grass luminance. Fine wear is inferred. `--no-park-cycle-verge` restores the earlier continuous loam shoulder. [Survey inputs and attribution](../public/data/sf/golden-gate-park-surface.NOTICE.txt)

With `--park-polo-track` and park materials enabled, opt-in `--park-cycle-alignment` draws the full OpenStreetMap cycling oval. The paving, walking surface, clipped turf and planting mask share one closed outline through both bends. The existing street plan supplies its width. `--no-park-cycle-alignment` selects the city-scale polyline.

With the cycling verge enabled, `--park-cycle-grade` places the paved oval and its grass shoulders on the USGS 1 m bare-earth survey. The ground, pavement and walker use the same refined terrain triangles. Beyond the shoulders the survey blends into the city grid. Add `--no-park-cycle-grade` to compare the earlier ground profile.

The elevated dirt track around the Polo Fields is used for running and riding. With `--golden-gate-park --park-materials --park-margins`, opt-in `--park-upper-track` applies the mapped dirt surface directly to the existing walkable ground and removes planting inside the track. The two boundaries come from OpenStreetMap relation 7002077. The 2022 USDA aerial supplies metre-scale brightness variation in clear, low-vegetation areas. The lighting and fine grain come from the renderer. Shaded sections use neighbouring soil observations. `--no-park-upper-track` restores the earlier turf. [City description](https://sfrecpark.org/1864/Sports-and-Fitness) · [Data and licence](../public/data/sf/golden-gate-park-upper-track.NOTICE.txt)

Add `--park-upper-wear` to `--park-upper-track` to carry the exposed soil into adjoining grass where the 2022 aerial shows a connected light mineral surface. The height survey excludes tall objects and the red and near-infrared bands distinguish bare ground from turf. The original mapped footprint describes the track. Tall plants are also excluded from visibly bare patches. Short clipped blades remain on the grassier parts of the verge. The same terrain triangles support walking over the dirt and the adjacent turf. `--no-park-upper-wear` restores the mapped-only dirt surface. [Source and licence](../public/data/sf/golden-gate-park-upper-wear.NOTICE.txt)

On the worn upper track and the paved oval’s cycling verge, `--park-turf-fibres` resolves thatch and trapped fines between crushed turf and exposed grit at walking distance. Short folded blades grow together from shared bases in partly worn survey cells, with fewer clusters where mineral cover is greater. On the paved oval the blades follow the local grade. The aerial vegetation response and brightness guide the exposed soil along its grass shoulder. Their distribution below the aerial pixel size is inferred. `--no-park-turf-fibres` restores the preceding two-material blend.

With `--golden-gate-park --park-verge-life`, open, dry path shoulders support short grass, patches of English daisies and white clover, and broadleaf plantain. Close to paths, occasional folded paper and unprinted cups rest on the ground. Brewer’s blackbirds pause and peck on open turf. Enable `--park-trails` for the mapped trail network and the cycling verge for its shorter mown growth. `--no-park-verge-life` disables the layer (the default). Placement and density are inferred from the trail edges and four-metre vegetation survey. The plant forms follow [UC IPM’s English daisy](https://ipm.ucanr.edu/weeds-identification-gallery/english-daisy/), [white clover](https://ipm.ucanr.edu/weeds-identification-gallery/white-clover/) and [broadleaf plantain](https://ipm.ucanr.edu/weeds-identification-gallery/broadleaf-plantain/). Golden Gate Bird Alliance records Brewer’s blackbirds in the park, and the model and feeding motion follow the Cornell Lab’s account. [Golden Gate Bird Alliance](https://goldengatebirdalliance.org/habitatrestoration/) · [Cornell Lab](https://www.allaboutbirds.org/guide/Brewers_Blackbird/id)

With `--golden-gate-park`, opt-in `--park-polo-hedge` draws low foliage outside the Polo Fields running track. The position, height, spread and direction of each patch come from clustered, multi-flight USGS lidar returns over vegetation in the USDA aerial. The park department identifies a tea-tree hedge here. Branch tips and small obovate leaves are inferred. Low returns from multiple flightlines support inferred stems. Outer sprays follow a sampled surface fitted to the connected crowns. The game excludes branches and their dependent foliage over mapped circulation and buildings. `--no-park-polo-hedge` restores the existing perimeter. The `park_polo_hedge` benchmark looks across the north straight from standing height. [Survey inputs and attribution](../public/data/sf/golden-gate-park-polo-hedge.NOTICE.txt)

With `--golden-gate-park`, `--park-conservatory` draws the historic wooden sash, glazed vestibule, planting behind the lower panes, projection kiosks and 25 mapped flowerbeds and the 18-step Valley stair with its central handrail. Flower colours represent an inferred bedding scheme. The stairs and landings follow mapped centerlines and widths estimated from 60 cm USDA imagery. The player capsule follows the slope through the flight and meets the exact landing edges. The central circular handrail has collision and uses dimensions from CBC 11B-505. Other entrance paths use the shipped street-plan widths. The named performance path is `--bench --segments park_conservatory`. [Preservation record](https://commissions.sfplanning.org/hpcpackets/2014.0690A.pdf) · [Garden geometry](../public/data/sf/conservatory-garden.NOTICE.txt)

With the Conservatory enabled, `--park-flower-detail` plants the mapped beds with meter-scale models of gold composite blooms, violet pansy-like flowers and red tubular flower spikes. The display represents an inferred seasonal planting. Use `--no-park-flower-detail` to restore the original bedding. Independently, `--park-birds` adds paired mallards on Blue Heron Lake and North Lake when water is enabled. With the Conservatory enabled it also adds a life-size Anna's hummingbird feeding among the eastern beds. Wing strokes, short feeding flights, paddling and head movements use simulation time. Wildlife locations represent inferred habitat use. Use `--no-park-birds` to disable it. Both are opt-in. Measure the close view with `--bench --segments park_flowerbeds`. [SF Recreation and Parks blooming calendar](https://sfrecpark.org/1873/Golden-Gate-Park-Blooming-Calendar) · [Cornell Lab on Anna’s hummingbird](https://www.allaboutbirds.org/guide/annas_hummingbird/id/) · [Cornell Lab on mallards](https://www.allaboutbirds.org/guide/Mallard/id) · [North Lake field observations, October 2025](https://www.sfnature.org/uploads/1/3/4/9/134999761/oct2025-newsletter-final_1.pdf) · [Scarlet sage morphology](https://plants.ces.ncsu.edu/plants/salvia-splendens/)

With the Conservatory and park materials enabled, `--park-bed-edges` fits each mapped bed to the rendered lawn grade. The cut sod, irregular loam and low leaves follow the same border. Grass fingers use the surrounding lawn’s world-space turf scan, and exposed loam uses the installed park-dirt scan when available. If detailed annuals are enabled, their basal leaves spread over the edge. The widths of individual cuts and the planting density are inferred. `--no-park-bed-edges` restores the previous garden surface and spacing. [Gardens of Golden Gate Park, front garden photograph, page 1](https://gggp.org/wp-content/uploads/2025/08/COF-Social-Story-2025.pdf)

With park materials, water and bank margins enabled, `--park-bank-relief` resolves the terrain beside the twelve mapped naturalistic water bodies at the existing fine terrain step (2 m at 1:1). The height profile comes from the existing water level, mapped shores and islands, and the terrain survey. Underwater depths between these observations are inferred. Lake and island boundaries use the same floor for vegetation contact and the player. `--no-park-bank-relief` restores the original terrain tessellation. Compare the North Lake shoreline with `--bench --segments park_north_bank`.

With the park and its water enabled, `--park-bank-flowers` grows seep monkeyflower and rush in discontinuous colonies along North Lake’s mainland shore. The mapped outline and the rendered water level constrain their placement. Spring bloom, individual locations and stand density are inferred. The three monkeyflower forms have opposite toothed leaves, buds and two-lipped yellow flowers with throat markings. Stems use the existing wind animation. `--no-park-bank-flowers` removes this planting. [North Lake restoration plant list](https://goldengatebirdalliance.org/habitatrestoration/) · [North Lake photograph, page 5](https://goldengatebirdalliance.org/wp-content/uploads/2024/07/TheGull_Fall_2023_v2.pdf) · [Botanical description](https://linnet.geog.ubc.ca/Atlas/Atlas.aspx?sciname=Erythranthe+guttata)

`--park-trails` restores at-grade pedestrian ways with a mapped finish and a width in the shipped street plan. The six finishes are asphalt, concrete, earth, gravel, woodchips and unit paving. The game draws the same terrain-aligned triangles used for the player’s floor and uses a one-metre mask to keep trunks and shrubs clear. [Trail geometry and method](../public/data/sf/golden-gate-park-trails.NOTICE.txt)

Use `--park-widths` with `--golden-gate-park` for mapped midblock carriageway widths. Add `--park-trails` to apply the measured left and right edges to walkable paths and their planting mask. Both measurements use the active ground scale. Junctions, occluded verges and unsigned paths can retain estimated widths. [Survey method and attribution](../public/data/sf/golden-gate-park-widths.NOTICE.txt)

Use `./target/release/eo-app --play --water-waves --water-profiles --clear-water --cinematic-reflections`
to preview the lake surface with the natural lens.
The optional `--cinematic-reflections` uses the sky pass’s daylight calibration for
the ocean and for rays that reach the sky from water, glass and other reflective
surfaces. It removes the extra daytime blue tint and cloud gain from those rays.
The existing weather, surface roughness and direct sun still drive the highlights.

Add `--wave-optics` to the preview to filter the wind waves by their projected
pixel footprint. At a grazing angle the shader limits slopes that would reflect
the view back through the lake. For tagged inland water, visible banks beyond
the local ray tracing range can still appear in the reflection through the
previous frame's depth pyramid. Off-screen reflections still depend on which
banks are present in the local ray tracing scene.
With both switches enabled, the reflected clear sky uses the same horizon
brightness limit as the visible sky. Add `--photoreal --cinematic-surfaces`
to use the daylight response and the smaller daytime camera aperture.

Lakes and the ocean account for the angular size of the sun in their glints.
At sea, `--wave-optics` spreads foam along the wind while preserving the
coverage in the simulation. At the beach, a shallow sheet moving onto the
sand carries fresh bubbles that fade as it drains. The shader filters the
foam by its projected area and blends the reflection as the water recedes. Under water it
filters the transition between the visible sky and total internal reflection.
With `--kelp-forest`, the blades bend from each float as the current moves.
For a Pacific dive, try

```sh
./target/release/eo-app --play --dive-site kelp --underwater-habitats --kelp-forest --reef-life --fish-life --bed-ripples --sea-clarity --dive-meter --dive-shafts --water-profiles --clear-water --wave-optics --cinematic-reflections --anamorphic
```

Use `--water-life` with the people models and motion library installed to see
visitors talking, looking out over the water and taking photographs. Walkers
follow short routes on dry sand and turn when they stop. All visitors use
the existing animation clock. Placement samples nearby sand, trails and
walkable decks. For park views include `--golden-gate-park --park-trails`.
The `water_visitors` field in a capture lists the nearby actors submitted to
the renderer. They may be behind the camera or hidden behind scenery.

For a daytime walk from West Bluff at Crissy Field, run

```sh
./target/release/eo-app --play --beach-life --spawn -4102,-3022,-2.13 --time 15.75
```

`--beach-life` adds walking pairs, joggers and leashed dogs on dry sand.
At Crissy Field, Baker Beach and Aquatic Park, small groups sit or lie on
draped blankets above the wash. Visitors need the people models and motion
library. Use `--no-npc-dogs` to leave dogs out. With boats enabled, visiting
boats ride at anchor off Crissy Field and sailboats sit in Aquatic Park Cove.
These boats use the same waves and player interactions as the marina fleet.
Daily life includes visitors on inland trails and waterfront decks. `--no-water-life` disables them.

The natural lens is standard for first person, third person, photo mode
and cinematic captures. It keeps the existing framing, metering and bloom.
Selecting `--cine-camera` alone keeps the natural optics.

For an anamorphic photo session or film, add `--anamorphic` for oval
defocus and shaped lens ghosts. Add `--anamorphic-lens` for the cylindrical
response to bright highlights. The separate `--lens-streaks` option replaces
short lamp spikes with long horizontal lines under `--anamorphic`.
Use `--no-anamorphic --no-anamorphic-lens` to override an older preset.
Reflections and the camera's field of view are independent of this choice.

Use `./target/release/eo-app --play --water-waves --water-profiles --clear-water`
for wind-driven lakes, the shared water optics and a grain-free camera.
`--water-waves` alone requests the inland littoral mesh, water profiles and
plane-aware reflections for mapped lakes. It leaves the ocean and camera
settings alone. Four bands of travelling gravity-capillary waves perturb the
surface normal used for reflection and refraction. Basin area estimates
wind exposure, and distance to shore shelters the short ripples. The
regional breeze drives the waves even on a clear afternoon.

With `--wave-optics`, each component travels downwind along a fixed
axis. Longer crests persist in lulls while gusts roughen the finer scales.
The wind response uses the same surface slopes above and below mapped
lakes. `--no-lake-gusts` restores the previous directional weights and
shared gust response. The existing liquid simulation can still add wakes.
These waves do not displace the shoreline or change buoyancy. Depth and
suspended sediment are inferred.

Use `--clear-water` with `--play --water-profiles` to test calm lake reflections.
At grazing angles the reflection pass checks whether neighbouring samples
lie on the same water plane. The cinematic camera skips film grain across
the whole frame and retains display dither. When both switches are on,
the submerged camera also accounts for forward scattering on short sightlines
using the dive radiance model. Suspended sediment still limits visibility.

With `--water-profiles`, the sea and inland water use the same optical coefficients
(`eo-water/src/profiles.rs`). The renderer mixes the contents of
the water before calculating reflected colour and how much light reaches the bed
and returns along the refracted view. The sea uses exposure, shore distance,
surveyed depth where available and local suspended sand. The existing seasonal
coastal model supplies both the surface and the submerged camera when active.

For inland water the wetted area gives an approximate wind exposure and a
fallback mixture between sheltered organic pond and clear lake. Disturbed
shallows carry additional sediment. Water quality and bed depth here are
estimates. The switch requests littoral meshes for the park when its water is
enabled. It does not require enabling the other park materials.

With `--park-materials`, add `--park-lake-optics` for wind-driven gravity-capillary ripple packets and a shallow-water transition on all 29 mapped water surfaces. Bank distance includes island shores. Bed colour and optical depth are inferred. [Lake geometry](../public/data/sf/golden-gate-park-lakes.NOTICE.txt)




`eo-app --help` prints the main bench and streaming options. The most useful
switches are below; each mode (`--play`, `--ui`, `--connect`) rejects a
switch it does not take.

The switch registry (`native/tools/registry/switches.json`, built by
`python3 native/tools/switch_registry.py build`) lists every switch the
crates name, which parser takes it and whether the play look turns it on;
`inert-census.md` beside it lists the switches every parser refuses and the
ones nothing reads. `eo-app --switch-census IN OUT` is the registry's own
probe of the parsers (no window). The registry is built from committed code
(`build` refuses uncommitted crate sources) and stores no line numbers;
after adding, removing or re-wiring a switch, commit the code, run `build`
and commit the registry. CI runs `switch_registry.py check` (static), and
eo-app's test `switch_census_registry_matches_the_parsers` fails when a
parser's verdict or a play-look default differs from the recorded one.
`--switch-report` (off unless given, taken by every mode) prints one
`switch report:` line at start: the switches given, how many the registry
holds, and which of them its census lists as read by nothing. It says what
the registry records, not that a switch's code ran.

### Modes

| Switch | What |
| --- | --- |
| (none) | Windowed fly-through |
| `--start-underwater` | Start the fly camera just beneath the Bay, looking up toward the skyline |
| `--beaver-house` / `--no-beaver-house` | Opt in to the furnished three-storey terrace at 21 Beaver Street (off by default). With `--play --beaver-house`, start outside the shut front door. Press E at the handle to open or close it from either side. Walk up the stairs to the bedroom and press R beside the bed to wake at 07:00. The top floor is a workroom. The [Blender builder](../scripts/blender-buildings/build_beaver_terrace.py) accepts `-- --blend PATH --parts DIR` to save the editable scene and individual house and furniture GLBs outside the checkout. |
| `--house-finishes` / `--no-house-finishes` | With `--beaver-house`, use the Southern California courtyard design at the same Beaver Street address. It has a private path with clay-tiled steps and a planted gravel bed, a deep arched entry, a rounded stair bay, clay-tile roofs, pale photographed floorboards and locally reflected kitchen lighting. The architectural reference is the [SurveyLA Mediterranean and Indigenous Revival survey](https://planning.lacity.gov/odocument/097f6db5-feee-43f5-a448-fd140763de90/MediterraneanandIndigenousRevivalArchitecture_1893-1948.pdf). Rebuild the [floor scan atlas](../scripts/blender-buildings/prepare_beaver_floor.py), run the Blender builder with `-- --house-finishes` and the desired scene/component output paths, then run [the Blender reflection baker](../scripts/blender-buildings/bake_beaver_reflections.py) against the exported house. |
| `--house-patina` / `--no-house-patina` | With `--beaver-house`, opt in to the furnished courtyard with scan-derived plaster, gravel, fired clay, painted timber and linen. Adds a trained bougainvillea, a wrought-iron stair rail, casement sashes, projecting sills and rainwater fittings. The front glass reflects day and night captures of the actual block. The upstairs linen quilt is settled against a mattress in Blender and exported at rest. Turning it off with `--house-finishes` keeps the previous courtyard. The [surface builder](../scripts/blender-buildings/prepare_beaver_surfaces.py) verifies its photographic inputs from an external cache. Pass `-- --house-patina` to the Blender house builder and kitchen reflection baker. The [glazing baker](../scripts/blender-buildings/bake_beaver_glazing.py) takes an external capture directory and `--capture` to regenerate the two street panoramas. |
| `--house-furniture` / `--no-house-furniture` | Opt in to the furnished 21 Beaver house with sewn sofa cushions, a wool carpet, a six-seat dining table, a sideboard, and a wood coffee table. Furniture and its collision use physical metres inside the surveyed footprint. The indoor camera follows the standing or crouching character’s eye height in play mode. Use `--no-house-eye-camera` to retain the chase camera. An `EO_CAPTURE_POSES` entry can include `"player": {"feet": [x, y, z], "yaw": 0}` to pose the loaded game avatar as a scale reference. Reuse the previous sitting room with `--house-patina --no-house-furniture`. The [material builder](../scripts/blender-buildings/prepare_beaver_furniture.py) verifies the rug photograph and timber scans. Pass `-- --house-furniture` to the house builder and kitchen reflection baker. Run [the furniture exporter](../scripts/blender-buildings/export_beaver_furniture_parts.py) against the saved Blender file to export the fifteen loose furniture and prop GLBs and the hinge-pivoted front door with embedded materials. The closed door measures 0.96 × 2.05 m on site and opens with E from the recessed landing or hall. |
| `--house-photo` / `--no-house-photo` | Load the furnished 21 Beaver reference house with interlocking tile, the surveyed frontage tree, a 285 mm stair going, garden beds, sewn bedding and waxed boards. The camera meters the glazing on the occupied floor. For comparison with a shifted architectural lens, an `EO_CAPTURE_POSES` camera may specify `projection_shift_ndc: [x, y]`. Zero centres the optical axis. The courtyard includes the source scene’s citrus and grasses. Run the [planting exporter](../scripts/blender-buildings/export_beaver_planting.py) in Blender with the finished editable scene open to rebuild its portable meshes. The terrace, kitchen reflection, surface and floor builders accept `--house-photo`. After building the terrace and kitchen reflections, run the [glazing baker](../scripts/blender-buildings/bake_beaver_glazing.py) with an external capture directory and `--capture --house-photo`, once for the street and again with `--rear`. The baker uses `--no-house-glazing` to exclude reflections of the probe being baked. |
| `--house-table-light` / `--no-house-table-light` | Opt in to the measured pendant on the dining table, fruit and crockery. Rebuild from the packed house with the [table light baker](../scripts/blender-buildings/bake_beaver_table.py). A separate receiver just above the wood resolves dish shadows. The place settings carry light measurements on both sides of their surfaces. |
| `--house-oak-finish` / `--no-house-oak-finish` | Use the packed dining boards’ grain relief, scanned roughness, thin wax and measured room reflections. [Blender bake](../scripts/blender-buildings/bake_beaver_oak.py). |
| `--house-oak-joinery` / `--no-house-oak-joinery` | Use the Blender cut-face material at both ends of each dining plank and the installed fixtures measured on its rounded edges. Combine with `--house-oak-finish` for the waxed tops and `--house-table-light` for the place settings. [Source bake](../scripts/blender-buildings/bake_beaver_table.py). |
| `--house-front-daylight` / `--no-house-front-daylight` | Light the fitted front garden with directional sky and reflected sunlight measured in the editable house. Six positions follow the sloping bed. Daytime fields follow the city clock and blend toward a separately measured overcast response. The game still calculates direct solar shadows. This option selects the street garden. Generate solar samples with `cargo run --release -p eo-look --example site_daylight`, run the [Blender survey](../scripts/blender-buildings/survey_beaver_front_daylight.py) on the packed garden house, then run the [daylight cook](../scripts/blender-buildings/cook_beaver_front_daylight.py). |
| `--house-fired-stoop` / `--no-house-fired-stoop` | Use the individually modeled terracotta landing and stair at 21 Beaver Street. Six clay courses follow the installed stair height. The two arch piers extend to the local grade. With the fitted porch lamp, the clay receives the [measured light on the steps](../scripts/blender-buildings/bake_beaver_stoop_light.py) under the current sky. [Blender build](../scripts/blender-buildings/build_beaver_stoop.py) · [Surface preparation](../scripts/blender-buildings/prepare_beaver_stoop.py) · [Runtime cooker](../scripts/blender-buildings/cook_beaver_stoop.py). Disabled by default. |
| `--house-porch-lamp` / `--no-house-porch-lamp` | Light the entrance from the fitted six-watt opal shade. The measured field includes the fixture hood, bracket and arch. Five surface charts carry diffuse light on the plaster. The swinging door casts a live shadow. With the site and Blender cameras, the approach uses the source exposure and retains the lamp color at night. Rebuild from the editable house with the [visibility survey](../scripts/blender-buildings/bake_beaver_porch_light.py), [surface bake](../scripts/blender-buildings/bake_beaver_porch_surfaces.py) and [atlas cooker](../scripts/blender-buildings/cook_beaver_porch_light.py). Time the approach with `--bench --segments house_porch`. |
| `--house-joinery-light` / `--no-house-joinery-light` | Use the measured diffuse light on the actual casement timber, putty, ironwork and painted entrance. The live material supplies the specular highlight. |
| `--house-window-optics` / `--no-house-window-optics` | Trace reflections from either side of the front and rear windows through the furnished Blender scene. This enables the photo house and uses its glazing. Measure the moving reflection with `--bench --segments house_windows`. |
| `--house-wall-daylight` / `--no-house-wall-daylight` | Opt into the Cycles diffuse light measured on the 21 Beaver street and yard walls, both returns, round stair bay and porch. The sun and its shadows follow the live city. Measure the approach with `--bench --segments house_frontage`. |
| `--house-site-camera` / `--no-house-site-camera` | With `--blender-camera`, use the packed scene’s daylight exposure near the house exterior. The approach and entrance blend into the city and room meters. |
| `--house-street-garden` / `--no-house-street-garden` | Fit the sloped street planter with separate agaves, deergrass, mineral mulch and weathered render. The native materials use the UV surfaces from the [editable Blender garden](../scripts/blender-buildings/build_beaver_street_garden.py). Measure the approach with `--bench --segments house_garden`. |
| `--house-window-linen` / `--no-house-window-linen` | Fit the editable five-pleat flax blind, woven lift tapes, cords and brass rings at the rear dining window. The cloth uses separate Cycles measurements for its indoor and outdoor faces under the current lamps, sky and sun. [Blender assembly](../scripts/blender-buildings/build_beaver_window_linen.py) · [Light bake and portable export](../scripts/blender-buildings/bake_beaver_window_linen.py) · [Native cooker](../scripts/blender-buildings/cook_beaver_window_linen.py). |
| `--house-kitchen-light` / `--no-house-kitchen-light` | Use measured room reflections on the fitted kitchen, light from the two hood spots on the backsplash, and the authored oak on the chopping board. With `--blender-camera`, the source lens blends in at the ground-floor entrance. Bake the [kitchen lighting](../scripts/blender-buildings/bake_beaver_kitchen_light.py) and [six board faces](../scripts/blender-buildings/bake_beaver_kitchen_board.py) in the packed fitted scene, both with `-- PORTABLE_DIR EXTERNAL_SURVEY_DIR`. Run the [kitchen cooker](../scripts/blender-buildings/cook_beaver_kitchen_light.py) with `EXTERNAL_SURVEY_DIR/kitchen-light-survey.npz PORTABLE_DIR/fitted-room.glb`. |
| `--house-fitted-finishes` / `--no-house-fitted-finishes` | Opt into the fitted dining room with the source walnut varnish, ceramic glaze, chair and table finishes. Full-sphere Cycles measurements supply local reflections. Dedicated diffuse charts preserve the lighting on the bowl, folded linen and individual boards. The negative switch restores the fitted room’s previous material response. Rebuild in the packed fitted scene using the [surface baker](../scripts/blender-buildings/bake_beaver_fitted_finishes.py) with `-- PORTABLE_DIR EXTERNAL_SURVEY_DIR`, then the [finish cooker](../scripts/blender-buildings/cook_beaver_fitted_finishes.py) with `SURVEY.npz PORTABLE_DIR/fitted-room.glb`. |
| `--house-fitted-dining` / `--no-house-fitted-dining` | Fit the Blender dining table, six chairs, kitchen, stair, and rear window at 21 Beaver. Uses their authored UVs and matching collision. For the calibrated daytime view, also enable the dining meter, Blender camera, downstairs light, dining light and floor reflections. From the fitted scene, run the [room baker](../scripts/blender-buildings/bake_beaver_bedroom.py) with `-- meter --scene "Dining · site daylight" --exterior-blend ORIGINAL.blend --output-dir LIGHTS`. Install the portable meshes and measured lighting using the [fitted room cooker](../scripts/blender-buildings/cook_beaver_fitted_room.py) with `PORTABLE --lighting LIGHTS`. Opt-in. |
| `--house-floor-reflections` / `--no-house-floor-reflections` | Reproduce the ground-storey oak strips and sample the furnished room's directional reflections under the current sky, sun and installed lights. [Source bake](../scripts/blender-buildings/bake_beaver_floor_gloss.py). |
| `--house-dining-meter` / `--no-house-dining-meter` | Meter daylight on the ground floor using its measured sky return and visible window area. It corrects the dome-estimate meter; with the scene meter on (the default) the frame's own reading sets the exposure, and `--no-scene-meter` selects this meter. With `--blender-camera`, the furnished source camera and the calibrated white card set the interior exposure ceiling. [Dining measurements](../public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo/downstairs-daylight.provenance.json). |
| `--house-downstairs-light` / `--no-house-downstairs-light` | Opt in to the furnished ground-floor lighting survey. The ceiling, stairs and furniture share the Cycles window and fixture measurements. Rebuild with the [room baker](../scripts/blender-buildings/bake_beaver_bedroom.py) and the `downstairs` product. Combine with `--house-dining-light` to resolve chair shadows on the oak. |
| `--house-dining-light` / `--no-house-dining-light` | Opt in to the furnished house with Cycles lighting on the ground-floor boards. The 19 W pendant casts the shadows of the installed chairs. Window light follows the city sky and sun. Bake the two pages in the packed house with the [floor light baker](../scripts/blender-buildings/bake_beaver_dining.py), passing an external output directory, `--install` and `--reference-key R G B` from a clear-noon capture. Measure with `--bench --segments house_dining`. |
| `--house-mission-roof` / `--no-house-mission-roof` | Fit scanned, two-piece clay tiles to the gable and rounded stair bay at 21 Beaver. This opts into the photo house. Rebuild the mesh and material pages with the [Blender roof builder](../scripts/blender-buildings/build_beaver_mission_roof.py) on the staged house, passing an external output directory, the verified source-scan directory and `--runtime`. The roof timing path is `--bench --segments house_roof`. Disabled by default. |
| `--blender-camera` / `--no-blender-camera` | Display scene-linear light through the measured sRGB response of the furnished house’s Blender camera. Applies to the full view in play and captures, including water optics, in place of the filmic display and the camera look (the `--look cinematic` and `--photo-finish` passes keep their own). The existing exposure meter and night adaptation remain active. Its shader code is compiled out without it (`SF_BLENDER_CAMERA`). Calibrate with the [camera chart](../scripts/blender-buildings/calibrate_beaver_camera.py). Disabled by default. |
| `--house-blender-bedroom` / `--no-house-blender-bedroom` | Opt in to the Blender bedroom on the photo house. Its quilt uses the cutting pattern and baked wrinkle normals. The upstairs diffuse light uses six hemispheres per probe under a unit sky and four solar directions. The game keeps the sun, weather, fixtures and shadows live. Rebuild both pages with the [bedroom baker](../scripts/blender-buildings/bake_beaver_bedroom.py) on the editable scene, once with `-- quilt` and once with `-- light`. Measure the occupied room with `--bench --segments house_bedroom` and the photo house loaded. Disabled by default. |
| `--house-photo-lod` / `--no-house-photo-lod` | With the optional furnished house enabled, use a reduced mesh for material parts more than 120 m from the camera. Foliage and architectural detail retain their full geometry at the house. Disabled by default. |
| `--no-interior-lighting` | Disable the baked window and pendant light contribution in the Beaver Street house. |
| `--play` | The player instead of the free camera |
| `--embarcadero` / `--spawn-subway` | In `--play` or `--connect`, start on the Market Street sidewalk right outside Embarcadero Station's central entrance facing the descending stair (use with `--subway --subway-art`; omitted leaves the default downtown spawn untouched) |
| `--spawn X,Z[,YAW]` | In `--play` or `--connect`, start at world coordinates `(X, Z)` and optional heading `YAW` (radians) |
| `--play-look` | With `--shots`, `--scene-cards`, `--clip`, `--bench` or `--play --bench`: the frame interactive `--play` draws (its High tier, structures, tunnels, Real-Time GI (`--realtime-gi`), near-field hero people (`--npc-hero`), and every default it promotes, each `--no-<feature>` still honoured), so a capture or a timing is of the look the player sees. A shot's JSON records `play_look` and a `look_digest` (SHA-256 of every switch that decides the frame, the run's size, output, hour and timing left out). Without it the run is as before |
| `--test-character ID` / `--no-test-character` | Opt in to a demo avatar in `--play`, or restore the standard avatar. See [Demo characters](#demo-characters). |
| `--test-clip NAME`, `--list-test-clips` | Preview a named animation on the selected demo avatar, or print the roster and clip names. |
| `--car-door-animation` / `--no-car-door-animation` | In local play with a main demo avatar, use the paired entry and exit clips and the sedan's driver-door hinge when pressing F. |
| `--ui` | The interface shell: title, loading, HUD, pause menu |
| `--connect ADDR\|local` | Online client (with `--name`, `--spawn x,z,heading`) |
| `--bench` | Offscreen timing run over scripted camera paths; prints and writes JSON to `bench-out/` |
| `--bench --play` | Scripted walk and drive paths with the player |
| `--vehicle sedan\|emerald-luxe\|hatchback\|metro-sport\|van\|catalogue-sedan` | Vehicle body and handling for `--play` and `--connect`. The default is the sedan. Use `./target/release/eo-app --play --vehicle metro-sport` for the orange Studio 02 hatchback with hatchback handling, or `--vehicle emerald-luxe` for the green Studio 07 sedan with sedan handling. Press V on foot to spawn the selected car ahead. The catalogue keys `compactHatchSport` and `sedanLuxe` also work. `--no-studio-cars` restores the previous mesh. |
| `--vehicle-materials` / `--no-vehicle-materials` | Opt in to shared vehicle finishes. In local play press **Y** in your car or within 4 m of it. Left/right cycle colors, up/down change metallic, gloss, pearl or satin finish. Type six RGB hex digits for any color. Tab or [ and ] cycle through clear coat, flakes, orange peel, a second color, projected stripes, wear, sun strip, lamps and the parts this model exposes. Use the arrows to adjust, Backspace to reset a control or R on the main paint page to restore the whole car. Esc cancels. Enter saves the car’s color, finish and part choices in `vehicle-finishes.json` next to user settings. Garage cars use model and same-model spawn order, transferred cars use their traffic ID and body. Set `EO_VEHICLE_MATERIALS=1` in the local environment file for automatic interactive play. Benchmarks ignore this preference. `--vehicle-paint pearl-snow` or `--vehicle-paint 235DBA` sets the initial player car. `--vehicle-instance VehicleSeatInsert=seat-sand` assigns a compatible part preset across the fleet. Both options opt in. A final `--no-vehicle-materials` restores normal rendering and input. See `eo-agents/src/automotive.rs` for preset names and compatible slots. |
| `--caliper-pbr` / `--no-caliper-pbr` | With vehicle materials enabled, apply a shared 4K cast enamel finish to `VehicleCaliper` parts. The desktop vehicle preference enables it. Paint colour follows each vehicle’s material. |
| `--rotor-pbr` / `--no-rotor-pbr` | With vehicle materials enabled, use a shared 4K polar steel texture for brake discs. Enabled by the desktop vehicle preference. Independent of rim and caliper shading. |
| `--wheel-finish` / `--no-wheel-finish` | With `--vehicle-materials`, shade turned brake discs, painted calipers and the recess behind the alloy spokes in the wheel frame. Local desktop play with the saved vehicle materials preference enables this automatically. `--no-wheel-finish` retains the other materials. |
| `--workshop-cockpit` / `--no-workshop-cockpit` | Start in the driver's seat view when driving an offline workshop car. F5 toggles the cockpit and chase views. |
| `--workshop-instruments` / `--no-workshop-instruments` | Offline workshop only. An active export with DashboardControls uses live MPH, geared RPM, simulated fuel and coolant, rack steering and four independent wheel poses. Disable to restore the fixed dashboard and shared wheel motion. |
| `--clear-starter-parking` / `--no-clear-starter-parking` | On a fresh on-foot start, check the intended car against parked vehicles before spawning. If the spot is occupied, use the nearest verified empty street stall in the loaded collision area. This can be over a block away. The existing spot remains the fallback when the survey is unavailable or no alternative is verified. The log reports the decision and actual pose. A temporary planning map adds startup work. An NPC cannot claim overlapping stalls while the starter remains there. The option requires props, agents and full-size vehicles, and leaves saves and physics replays alone. |
| `--vehicle-workshop` / `--no-vehicle-workshop` | Preview the active Blender export in the local player slot. With the local material and coupe preferences enabled, desktop play discovers `external/vehicle-workshop/active.json` automatically. Install the [vehicle registration](#vehicle-registration) checker and exporter before using File → Export → Earth Online Vehicle. Workshop play loads embedded material maps with the vehicle. `--no-pbr-maps` selects the fallback finishes. Reuse its ID for later exports. The optional preset suffix works on ordinary fleet GLBs too, e.g. `VehicleLeather@tan-leather`. Use the fleet rig in metres with +Z forward in glTF, four wheel hubs and spin children, a driver seat, door hinge extras and UV0 for texture maps. Hood, trunk and passenger door hinge extras drive their own animations. The workshop uses local coupe physics, retains the previous private car and never replaces fleet files. |
| `--play --vehicle local-coupe` / `--no-local-coupe` | Private, offline player car. From the repository root, run `python3 scripts/assets/prepare-local-coupe.py /path/to/Coupe-Smooth-Glass.glb` once. The car and SHA-256 receipt stay in ignored `external/local-coupe` (or point `EO_LOCAL_COUPE_ROOT` at a prepared copy). From `native/`, run `./target/release/eo-app --play --vehicle local-coupe --vehicle-entry --vehicle-occupants`. V spawns the coupe and F enters or exits. Add `--drive-golden-gate` to start behind the wheel. The coupe runs a fictional 405 hp rear-drive tune with an eight-speed automatic. From the seat or within 4 m on foot, press H for the hood, B for the trunk or J for the passenger door. Press again to close. Pulling away closes all three. Use `--no-coupe-panels` to disable these controls. The local import includes the Blender panel animations and 4K base colour, normal and ORM maps. Rerun the preparation command for older copies. Use `--no-coupe-textures` for the original flat finishes. Add `--coupe-optics` for continuous light guides, individual projector lenses and segmented rear lamps. `--no-coupe-optics` restores the original lamp meshes and shading. The off switch restores the sedan and skips the local files. |
| `EO_AUTO_LOCAL_COUPE=1` / `--play --no-local-coupe` | After preparing the private car, set `"EO_AUTO_LOCAL_COUPE": "1"` in `environment.json` beside your settings file. Opening `eo-app` without arguments or with `--play` starts you driving the coupe on the Golden Gate Bridge. It includes the 4K maps, lamps, working panels, vehicle entry, occupants and paint reflections. Explicit vehicle choices, multiplayer and benchmarks keep their own settings. Set `EO_AUTO_LOCAL_COUPE=0` to restore ordinary startup. |
| `--play --no-play-look` | Keep the selected quality tier without the additional play effects. For a Mac where the combined play shaders fail to compile, set `"EO_LOCAL_COUPE_TIER": "high"` in `environment.json` to use High with the coupe’s materials, structures, tunnels, stable car shadows, screen GI and wet surfaces. Pass `--play-look` or an explicit quality tier to override this preference. |
| `--coupe-lens-glass` / `--no-coupe-lens-glass` | Shade the transparent covers over the private coupe’s `--coupe-optics` lamps as thin glass. Automatic coupe startup enables it. Switch it off to restore the original covers without changing the light guides. |
| `--coupe-metallic` / `--no-coupe-metallic` | Use the private coupe’s 4K metallic and roughness maps under clear lacquer with `--car-finish`. Automatic coupe startup enables it. The off switch restores the fleet paint treatment. |
| `--coupe-reflections` / `--no-coupe-reflections` | In `--play`, use smooth normals and filter the reflected horizon on the private coupe’s textured paint. Enabled by the local startup preference. Turn it off to restore the original highlights while keeping the car. |
| `--occupants-kg N`, `--cargo-kg N` | Occupant and cargo mass on the selected car, in whole kilograms. |
| `--physics-location FILE` | Reopen an F8 location in local play and restore the saved collision-world settings. |
| `--record-physics`, `--replay-physics FILE` | Record or verify each fixed-step input, weather sample, wheel contact and body position on a scripted walk or drive with `--play --bench`. |
| `--no-contact-physics` | In local play, use scripted nearby traffic colliders and disable on-foot collision with rendered pedestrians. `--contact-physics` enables dynamic traffic and on-foot contacts. |
| `--no-traffic-lane-openings` | Leave a lane that opens beside a through lane (one lane becoming two where one way meets the next) with no way in, as before: the link builder gave an incoming lane a merge only to its own nearest exit, so the new lane was reachable only by spawning on it (1,449 lanes on the shipped map with the OSM way table). By default the nearest through lane enters it on the merge curve a lane dropping into its neighbour takes (eo-sim `Network::open_added_lanes`). Read by the game and `eo-server`. |
| `--no-osm-way-tags` | Use the packed files' own road directions and lanes (`sf-city.json.gz`, `street-city.json.gz`) instead of eo-data's OSM way table (`sf-way-traffic.json.gz`). The packed files carry 292 ways the wrong way round against the pinned OSM extract (one-way streets drawn two-way, two-way streets one-way, one-way streets against their direction) and split a two-way street's lanes (n + 1) / 2 forward. Not with `--connect`: the server always uses the table. |
| `--no-traffic-recycle-spread` | Put recycled cars down with the original rule: the point of the lane nearest the focus, nearest lane first, among the lanes ending in the tiles round the focus. That rule sent nearly every recycled car down one lane, away from the player. By default the recycler takes each lane passing near the focus in turn, alternating lanes heading toward and away from the player, at the nearest point with room to stop before the junction (eo-sim `RegionConfig::recycle_spread`). Read by the game and `eo-server`. |
| `--traffic-bend-braking`, `--no-traffic-bend-braking` | Preview earlier braking for mapped lane bends in the game and server. Off by default while city flow is being verified. |
| `--traffic-contact`, `--no-traffic-contact` | Opt-in preview for `eo-server` and `eo-app --connect local`. A collision moves both the player's vehicle and the fleet car. The server sends the resulting pose to every client. Off by default. |
| Imported cars' kits (no switch) | `python3 scripts/assets/enhance-vehicles/build_kit.py --workshop` (or `--glb CAR.glb`, with `--tyre-type` and `--brake`) makes, once at import, the wear masks, crash cage, sticker frames and tyre measurements of any imported car, with the fleet's own bakes and the pinned Blender (2 to 3 minutes). They go in `external/vehicle-kits/<the GLB's SHA-256>/` (or `EO_VEHICLE_KITS_ROOT`), outside the repository, and are found by that digest alone (eo-agents `automotive/kit.rs`), so a private car is named nowhere. A kit is never written over. `--check` checks the files. The player's workshop car and local coupe look their kit up as they load; `--car-wear`, `--car-damage`, `--car-decals` and `--car-wheel-master` then draw it as they draw a fleet body (not with the coupe's separate lamp optics, which cut the body the kit was made for). A car with no kit draws without them, as before. |
| `--car-full`, `--no-car-full` | On in play through the measured defaults, off in plain runs and in the play look. Turns the car look switches on together (eo-app `car_full.rs`): `--car-paint-master`, `--car-glass-master`, `--car-day-glass`, `--car-fleet-finish`, `--car-lamp-master`, `--car-wheel-master`, `--car-wear`, `--car-damage`, `--car-decals` and `--car-sharp-reflections` (dark cabins read as flat black glass without it). A switch of its own wins wherever it stands on the line, so `--car-full --no-car-decals` is all the others. Each part keeps what it needs: the cars' own materials (`--car-materials`) and the fetched masks, treads and sticker atlas. Online, a separate `eo-server` still needs its own `--car-damage`. |
| `--car-day-glass`, `--no-car-day-glass` | Opt-in, off by default and in the play look; with `--car-materials`. A cabin is lit only by what comes in through its windows (records `car-glass/cabin/light` and `car-glass/cabin/space` in `eo-agents/data/car-glass.json`): the share of the street a cabin's surfaces see, 0.23, measured over 21 bodies, times the glass's own light-through, so side windows look dark by day while the glass passes what the law asks. The sun still lights what it reaches. The seats, the shell's inside and a driver count as cabin, on any body whose materials name its glass. From a seat the glass colours the cabin once, from the street twice. The traced passes leave a cabin's light alone: the windows are solid to their rays. A window whose ray met a person, a car or a building shows it with no open sky mixed over it, full to 40 m and back to the plain sky by 60 m; the rays themselves are `--car-rt`'s, one a pixel with `--car-sharp-reflections`. It includes the pane law of `--car-glass-master`. In a tunnel the same share and glass law scale the tunnel's own light. `open_share` is live with `--car-live-look`. Off: the shader source as before, byte for byte. |
| `--car-fleet-finish`, `--no-car-fleet-finish` | Opt-in, off by default and in the play look; with `--car-materials`. How many cars have metallic paint and how much flake each colour gets come from the record `car/paint/fleet-flakes` (`eo-agents/data/car-paint.json`): `cars` 1 makes every car metallic, 0 none, live with `--car-live-look`. A finish set on a car, a body or the world (`car/body.finish`, [earth_perf README](tools/earth_perf/README.md)) then holds on any fleet car of any colour. Off: the shader source as before. |
| `--crash-sound`, `--no-crash-sound` | On in play through the measured defaults, off in plain runs and in the play look; local play. What the cars strike and scrape is heard: each blow's impulse and closing speed, read from the physics contacts (eo-player `impacts.rs`), makes its own sound (eo-audio `crash.rs`: the shell's low modes, the panels' high ones, buckling, and glass over 9 m/s), and a body that slides on scrapes at the pitch of its speed. No recording is used. Tyres squeal by their own slip where `--car-tyre-slip` is on. Nobody has tuned it by ear yet, and a tunnel or a room does not change it (the mixer has no such stage). Tune it live with `crash/sound.*` and `crash/contacts.*` at `at.world` ([earth_perf README](tools/earth_perf/README.md)). |
| `--breakaway-props`, `--no-breakaway-props` | On in play through the measured defaults, off in plain runs and in the play look; local play (a server does not have it). Street furniture gives way to a car that hits it hard enough: it comes loose with its own weight, takes speed from the car, falls or slides, and stands again once the player is 400 m away (eo-player `breakaway.rs`). `eo-player/data/breakaway.json` holds each kind by its catalogue name, in any city: its mass, the force that breaks it, what breaking takes, and the source of each number or the word estimate. Bollards, lamp, signal and utility poles, shelters and thick trees hold. The table is live: `breakaway.<name>` ([earth_perf README](tools/earth_perf/README.md)). At most 64 loose props move at once. A hydrant does not spray, people cannot push a loose prop, and a fallen prop leaves the traced reflections. Off: the physics step is the same bit for bit and the prop shaders' text is as before. |
| `--solid-traffic`, `--no-solid-traffic` | On in play through the measured defaults, off in plain runs and in the play look; local play. A car can hit the trains (each car's drawn box, moving as it is drawn), the cyclists (90 kg with the bicycle; they fall, get up and ride on; only with `--ride-bicycle`, which loads the bicycle) and the yard fences (eo-player `moving_solids.rs`, eo-app `yards.rs`). People on foot still pass through trains and cyclists, scripted traffic ignores both, and a fence does not break. A cyclist's weight, fall and friction are live, `traffic/solid.*` at `at.world`. |
| `--car-damage`, `--no-car-damage` | On in the play look (`--play`, `--play-look`) since 2026-12-24, for the cars to fold in a crash (`--crash-crumple`), and so in a `--connect` window (for the server it hosts) and in `eo-server`; opt-in elsewhere (CM11 of `Docs/CAR-MATERIALS-PLAN.md`). `--no-car-full` turns it off with the group. The authoritative side keeps each car's crash record (eo-player `damage.rs`): the energy each contact between cars, or between a car's body and the fixed world (walls, poles, props, building faces), takes, read from the solver's impulses without changing them; one entry per car for a hit over the 49 CFR 581.5 bumper speeds (2.5 mph front and rear, 1.5 mph at the corners); and the dents `crash_marks` settles. It keeps at most 8 entries and 6 dents a car and 1024 cars. Local play keeps it in its own world. `eo-server` and `--connect local` keep it on the server and send each car's record to the players who hold that car (eo-net `car_damage`, one reliable message). Each frame the record becomes the drawn cars' side list (`eo_agents::feed::DamageMark`). The dents are drawn. The library is cooked with each caged body's four strongest cage weights a vertex (eo-agents `dent_stream`, about 24 MB of GPU memory for the High set). The nearest 16 dented cars get a block of cage offsets (eo-app `agents/dents.rs`, drawn at most 0.55 of its crush zone deep, 0.35 from the side, and never past 0.45 m, the first quarter of the zone going back whole; at launch each caged body's two finer levels have their triangles over 0.30 m long cut, `dent_stream::split_long`, so the parts inside bend with the panels in front of them): traffic by its slot, the player's own cars by `PLAYER_KEY` and index, online and other players' cars by network id. Every agent vertex stage (colour, depth pre-pass, velocity, sun and light shadows) moves those vertices and turns their normals before posing, held off the tyres (eo-render `agents_dents.wgsl`, group 2 bindings 15 and 16). The ray-traced copy, the far level and the impostors stay undented. The colour stage draws the marks in the block (eo-render `agents_marks.wgsl`, binding 16 seen by the fragment stage too): each entry's scuff, a band as wide as the hit's contact, its clear coat a little dulled, scraped in thin lines along the slide the record keeps, in sets turned a few degrees off it that bunch and cross (light where the coat is cut, the deeper ones through to primer or a bumper's plastic, a set finer than the pixel drawn as its mean), with the other car's paint (as drawn) in thin streaks and, where it is lighter than the paint under it, laid on the coat in opaque, matte bands 1 to 3 cm wide; a bumper's paint off the crushed face in big hard-edged chips; lamps in a dent's crush cracked, then dark; with `--car-glass-master`, a windscreen cracked in a web (its cracks lit only by the light round the glass, by day their faces mirroring the sky and the sun in glints) after a front hit of 15 kJ a car or more (whole by 35 kJ, about 50 km/h between sedans) and tempered side or rear panes in a deep crush gone. Scuffed cars without a dent or a cage get a block of marks alone. Online cars draw their scuffs without the other car's paint (the wire does not carry whom). A parked car that was hit is drawn with its dents too. Repair, live: `earth_apply` with `{"car.repair":"player"}`, `"all"` or a car's id from `earth_status` `player.cars` drops the car's record between two physics steps, so its dents, scuffs, broken lamps and glass go and, with `--crash-drive`, its power and straight steering return and a wreck drives on; the cars it hit keep their own damage (`DamageBook::repair`). The live editor's drawer (F2) has both on its page "My car". Off, no dent weights are cooked and every shader and layout is as before. `--no-car-damage` measures, keeps and sends nothing. |
| `--bus-livery NAME`, `--bus-livery mixed`, `--no-bus-livery` | Opt-in, off by default and in the play look; with `--sf-city-bus` (or a workshop vehicle whose id is `city-bus`); it turns `--car-materials` on. The new city bus in its paint schemes: a base colour, up to four more, and up to eight zones that follow the body (eo-agents `data/bus-liveries.json`, eo-render `agents_draw.wgsl` `ag_livery`). `mixed` gives every traffic bus one of its own by how many wear each, always the same one; a name puts all of them in it: `silver-red`, `silver-red-nose`, `red-white-2026`, and the older `sunset`, `maroon-gold`, `wings`, `blue-gold`, `grey-red`, which no bus in the mix wears. The live settings `car/bus` change the scheme and its colours as the game runs ([earth_perf README](tools/earth_perf/README.md)). In the paint editor (**Y**) the first page is the base colour and the last page, Livery, cycles the schemes; both are saved with the car. The older bus body keeps its paint: the zones were measured on the new one, and the log says so. It wins over `--muni-livery` on the new body. Rewrite the data with `scripts/assets/bus-liveries.py SOURCE.json`. Off: the shader source as before. |
| `--car-wear`, `--no-car-wear` | Opt-in, off by default and in the play look (CM8's shader half of `Docs/CAR-MATERIALS-PLAN.md`). Puts the fleet bodies' baked masks (fleet-v4 and the studio cars; `external/vehicle-masks/`, fetched by `scripts/assets/enhance-vehicles/build_masks.py --fetch`) in the car shader (eo-render `car_wear.rs`, `car_wear.wgsl`). A body's masks load the first time one of its cars comes within its second level of detail's range. They are block-compressed to BC7 with mips and cached in `native/cache/vehicle-masks/`. On the GPU from 2048 x 2048, a body takes 5.6 MB, plus 16 bytes for each of its finest triangles; the play look's 10 bodies take 75.7 MB. The occlusion (R) darkens the car's ambient light, specular and clear coat on its finest level, faded out from 60% to 100% of that level's range; CM3's age and dirt layer (car-age.json, all levels) reads the cavity, edge-wear and dirt channels where the bake is trusted. Needs a device with primitive index and barycentrics (wgpu `PRIMITIVE_INDEX`, `SHADER_BARYCENTRICS`); without them, or without the masks fetched, the cars draw as before. `--no-car-wear` draws exactly as before. Live, for the city or the world: `car/wear.dirt` (0 just washed, 1 each car's own, up to 3) and `car/wear.age` (0 as new); the car state is made again once for an edit, nothing per frame. For one car: the same two at `at.object/car/player` (the car the player drives, else the nearest of their own) or `at.object/car/<id>` (`earth_status` `player.cars` lists the ids), at most 63 cars; that car gets its own row in the state table, found by its instance (eo-app `agents/one_car.rs`), and keeps it when the player takes it. |
| `--car-body-shape`, `--no-car-body-shape` | On in play through the measured defaults, off in plain runs and in the play look; local play, with `--car-materials`. A car collides as two parts, its lower body and its cabin (eo-player `vehicle/body.rs`), in place of one box up to the roof: a walker can stand on a bonnet, a person whom the car hits goes onto it, and nothing solid stands in the air over it, a boot or a pickup bed. The cabin is measured on each drawn body when the cars load (eo-agents `cabin.rs`: where the side glass begins, the roof's ends and width, how high the bonnet's front edge is), so every car in the library has its own; a truck's box and a van's body count as cabins. The box's outside, the mass and the wheels stay. The game logs how many bodies have one. Online every car is still one box: the server's scale report does not carry the cabin. |
| `--car-tyre-slip`, `--no-car-tyre-slip` | On in play through the measured defaults, off in plain runs and in the play look. Tyres past their grip (eo-player `vehicle/slip.rs`): grip falls a little with load and past the peak slip angle; a wheel whose brake or drive force passes its grip locks or spins, holds the car less and steers less, and the engine turns with a spinning wheel. ABS and traction control keep a wheel at its peak, so only a car whose settings turn them off (`abs`, `traction_control` in `eo-player/data/vehicles.json`), or the parking brake, slides that way. One car can have it alone (`tyre_slip` 1 in its record, live). Read by the game, `--connect local` and its server; the wheels' slip is not on the wire. Off, every wheel is held at its peak and the drives are the same bit for bit (`tests/vehicle_settings.rs`). |
| `--car-own-drive`, `--no-car-own-drive` | On in play through the measured defaults, off in plain runs and in the play look. Each car drives as itself (eo-player `vehicle/settings.rs`, `data/vehicles.json`): its own published power, torque, gears, final drive and drag, and its maker's speed limiter (`governed_mph`: the pull falls to none over the last mile an hour). A car the player takes from the street also stands on its own wheels, at its own wheelbase and tyre size; without the switch it has those of the sedan or the van. All of it is live: `vehicle.<name>` `power_hp`, `governed_mph` and the rest, `vehicle.all` `own_drive`. Read by the game, `--connect local` and its server. Off: a car that uses another's record has that car's engine and no limiter works, bit for bit (`tests/vehicle_settings.rs`); an edit of its own counts either way. |
| `--crash-drive`, `--no-crash-drive` | On in play through the measured defaults, off in plain runs and in the play look; local play, with `--car-damage`. A crash changes how the car drives (eo-player `vehicle/wreck.rs`), read from the dents its crash record keeps. The engine loses power as the end it sits in is crushed: none is left at the crush where the class's NHTSA 56 km/h barrier tests begin (`eo-player/data/crush-stiffness.json`), and it starts to fall at half of that (an estimate, `crash_power_crush` of `vehicle.all`, live). A front corner pushed back turns the front wheels toward that side, by the angle of how far one tyre moved behind the other. A traffic car with no power left stops where it is with its hazards flashing, while the player is within 25 m; past that it goes back to its route. While driving, `earth_status` `player.driving.crash` has the power left and the pull. There is no repair but another car. Off, every car drives as before, bit for bit. |
| `--struck-people`, `--no-struck-people` | On. A person whom a car hits slides over the ground and is thrown as far as published for a braking sedan (`Docs/VEHICLE-PHYSICS.md`). The inner edges of the ground's triangles no longer catch a sliding body (eo-player `world.rs` `ground_edges`), and contacts are foreseen only for people who walk (`people_contact.rs`). Nobody gets their balance back while a car still pushes them or they slide faster than they can walk. Feet and wheels are unchanged. A car whose body scrapes the ground is jolted less: flat out over 30% hills by at most 3.0 m/s in a step instead of 7.1. Off: a struck person can fly metres up, as before. |
| `--struck-joints`, `--no-struck-joints` | On in the play look (`--play`, `--play-look`) since 2026-12-25; opt-in elsewhere. Local play only, with `--pedestrian-physics` (`--npc-interact` brings it). A person whom a car knocks off their feet falls as thirteen parts on joints (eo-player `people_joints.rs`), with segment masses after Dempster and Winter and the ranges of motion of the AAOS. They start in the pose they are drawn in, take the bumper at the legs, tip onto the bonnet, slide off, lie as they come to rest, and get up over sitting or hands and knees when they could stand up before. The bones of their live pose are turned to the parts (eo-agents `pose_pool/struck.rs`, eo-app `agents/struck.rs`): struck people get a live pose before anyone nearer, up to 36 m from the camera. Farther away, and past six at once, a person falls in one piece, as before. What they hold stays in the hand; a shopping cart stays where they let go of it. A person costs about 0.1 ms of processor time a step; nobody down costs nothing. `Docs/VEHICLE-PHYSICS.md` has the numbers. |
| `--crash-crumple`, `--no-crash-crumple` | On in the play look (`--play`, `--play-look`) since 2026-12-24, in a `--connect` window (for the server it hosts) and in `eo-server`; opt-in elsewhere. With `--car-damage`: without it nothing folds. A car folds up against what it hits (eo-player `crumple.rs`): the contact lets the body in as far as its metal folds and takes that energy from its speed, by the class's NHTSA barrier tests (`eo-player/data/crush-stiffness.json`), the line its dents come from. The dent shows as it forms, not a second later. Then the car springs back by `crash_bounce` of `vehicle.all` (pairs of closing speed and share, live): 0.31 at 9 to 21 km/h, 0.15 from 48 km/h. The push is level and at bumper height (49 CFR 581.5), so one car does not climb another, and a folded front gives way again only past its dent. No two dents are alike: `crash_uneven` is the spread of the crush profiles of 96 NHTSA sedan tests. People, dogs, loose props and the ground are left as they were. `eo-player/examples/crash_sandbox.rs` runs crashes without the game. Online the server decides. It folds a player's car against the fixed world as local play does, and against another player's or a traffic car (`--traffic-contact`) between their two worlds, by the same line (`crumple.rs` `Between`). It tells each client that its cars fold (`eo_net::proto::Accept::folds`), and the client predicts its own car's crash against the fixed world with it. Repair is refused online. Off, a car stops in one step as a box, as before, bit for bit. |
| `--car-live-look`, `--no-car-live-look` | On in play through the measured defaults, off in plain runs and in the play look. The car shader reads its look constants (the coat, flakes, glass transmission, tyre and brake colours that eo-agents' `data/car-finishes.json`, `car-paint.json`, `car-glass.json`, `car-wheels.json` and `car-calipers.json` name) from rows of the agents' material buffer in place of compiled constants, so the live editor changes them with no compile (eo-render `car_records.rs` `live_source`, `materials_live.rs`; [earth_perf README](tools/earth_perf/README.md)). Off: the shader source and the buffer as before, byte for byte. On, the shader compiler no longer folds these values, so the picture is not promised bit-equal. The finishes themselves (`material.car/finish/...`) are live without it. |
| `--settings-layer <file>` | None by default. Start with settings for one placed thing, one asset or material, one place (building, block, drawn area, city, climate) or the world, from the file the live editor's `settings.save` writes (eo-data `scoped.rs`, eo-app `scoped_settings.rs`; the settings are in `eo-assets/data/settings.json`; [earth_perf README](tools/earth_perf/README.md)). The narrowest scope that sets a value wins. A map or a city can ship such a file. Without one, and with no live edit, each thing keeps its own value and nothing is resolved. |
| `--car-decals`, `--no-car-decals` | On in the play look (`--play`, `--play-look`) since 2026-12-25; opt-in elsewhere, a `--connect` window included (CM9's shader pass of `Docs/CAR-MATERIALS-PLAN.md`). `--no-car-full` turns it off with the group. Draws the stickers an SF car carries in the car shader (eo-render `car_decals.rs`, `car_decals.wgsl`), from the sticker atlas (`external/car-decals/`, fetched by `scripts/assets/car-decals/build_atlas.py --fetch`) and the records in `eo-agents/data/car-decals.json`. The rear plate gets its month and year stickers in place of the old coloured box, with last year's sticker stacked beneath or a lapsed car's old one. Within 60 m a car may carry an old SF permit, a toll tag and a service reminder inside the windscreen, clean-air decals and a bumper sticker. Taxis carry their scheme, number and words, and vans a trade or delivery livery, out to 160 m. Each car's stickers and their ages come from its own hash and the records' shares, so nothing per car is uploaded. The bodies' places come from `data/car-decal-frames.json`, matched to the library's finest meshes. Bodies with no matching frames get the plate stickers alone. The stickers blend into the surface before the light, with no discard. The atlas is block-compressed to BC7 from its 2048 level with mips, made on a thread of its own and cached in `native/cache/car-decals/`. It takes 11.2 MB on the GPU, plus a table of 2.5 KB per model. `--no-car-decals` draws exactly as before. |
| `--pedestrian-physics`, `--no-pedestrian-physics` | In local play, allow nearby vehicles to displace a supported pedestrian and show the resulting fall and recovery. Requires contact physics. Off by default. The `pedestrian_crossing` play bench includes a repeatable car and pedestrian contact. |
| `--dog-physics`, `--no-dog-physics` | In local play with `--npc-life` and contact physics, simulate nearby companion dogs as dynamic 11.5 kg French bulldog rigid bodies (`eo-player` `dog_contact::DogBodies`) with quadruped slope alignment, paw traction, realistic player/vehicle momentum transfer, knockdown recovery, and taut-leash tension at the collar. On by default in `--play`; `--no-dog-physics` restores kinematic-only dogs. |
| `--capture-ui SCREEN` | Writes an offscreen PNG (at `--width`/`--height`, default 1920 x 1080) of one screen: `title`, `loading`, `settings`, `pause`, `map`, `hud`, `hud-drive` or `all`; also (not in `all`) `settings-hyper`, `settings-max`, `settings-lighting`, `settings-world`, `settings-nature`, `settings-life`, `settings-audio`, `settings-experimental`, `pause-settings`, `pause-settings-lighting`, `pause-settings-world`, `pause-settings-experimental`, `photo` (photo mode's Camera page with focus peaking on), `photo-look` (Look page, monochrome) and `map-pin` (`--play`'s map with a pin marked and its teleport card) |
| `--ui-bench` | Interface cost over the street walk and each full-screen menu |
| `--devlogs [PATH]`, `--devlogs-filter CSV` | DevLogs mode (off by default; `--no-devlogs` turns it off, also Settings > Interface > DevLogs Mode, F9 in play): tagged `[DEV:*]` and `[PERF:*]` lines from the renderer, streaming, assets, world load, sim, interface, audio, network and app, in a drawer at the top left of the HUD and on stderr, appended to PATH when given. The filter takes channel names (`perf`, `gpu`, `stream`, `assets`, `world`, `sim`, `ui`, `audio`, `net`, `app`, `all`) and `-name` exclusions. Turning it on also turns on `--perf-log` with every tag and a 10 ms hitch threshold |
| `--devlogs-hud`, `--no-devlogs-hud` | Show (default) or hide the DevLogs drawer for this run. Logging, filters, live log access and saved settings are independent of this switch. |
| `--perf-log [PATH]`, `--perf-tags CSV`, `--perf-hitch-ms MS`, `--perf-interval-ms MS` | Tagged performance log on stderr, appended to PATH when given (`--no-perf-log` turns it off): `CONFIG`, `SHADER` (compile time and each shader's size, `SF_*` features and `look_light` calls; on Metal one `build` line per render or compute pipeline: its build time, its time queued for a worker and the thread that built it), `WINDOW`, `GPU` and `CPU` pass times, `DRAWS` (counted draw bounds), `SYNC` (blocking GPU waits), `STREAM`, `HITCH` (frames over MS, default 16.6), `ALL`; GPU and CPU summaries every interval (default 1000 ms, at least 100) |
| `--slow-spots`, `--slow-spots-ms MS`, `--no-slow-spots` | Off by default; play only. When 30 frames in a row take more than MS (default 10) of graphics or processor time, one `[PERF:SLOW]` record goes to the performance log: where the camera was, hour, weather, size, commit, switches, processor phases, stamped graphics passes (graphics times only when the run takes stamps: `--perf-log` with the `GPU` tag) and counts. Then nothing until the eye has moved 40 m or turned 45 degrees, and at most one in 10 s. Live: `earth_apply` `slow_spots` (false, true or ms); on stamps the passes, off keeps nothing. `eye` and `target` are in the city plan (x east, z south, metres), as `earth_ab.py --eye` takes them. `tools/slow_spots.py` reads them. `tools/stutter.py LOG` sorts a log's long frames by what the player was doing and by the step that grew |
| `--audio-render all --out DIR` | Offline sound mixes; no GPU, no audio device |

**Plant settings, live** (`eo-render/src/plant_settings.rs`, records in
`eo-assets/data/settings.json`; `earth_apply` field `at.<scope>`, listed by `earth_assets`
prefix `setting.`): `plant/wind.sway` (city, world), `plant/placed.height_scale` and `.moves`
(plants placed by hand only), `grass/stand.height_scale`, `grass/wild.cured` and
`weeds/joints.amount` (place, world; the near ground is planted again). Unset, each plant keeps
its own. With `--planted-areas`, the field `planting.<id>` adds, changes and removes a planted
area (`eo_props::ground_plants::areas::Planting`), with undo; only the fine cells it touches are
planted again. `earth_assets` lists surveyed tree models as `plant/<species>`, `-2`, `-3` for
further shapes.

### World and view

Core world, view, and quality switches:

| Switch | What |
| --- | --- |
| `--time-of-day H` | Hour of the day, 0 to 24 (default 12) |
| `--weather KIND` | `clear`, `marine` (`marine-layer`), `overcast`, `fog`, `drizzle`, `light-rain` (`little-rain`), `sun-rain` (`sunshower`), `rain` (`medium-rain`), `heavy-rain` (`big-rain`, `downpour`), `storm`, `damp`, `snow` (`snowfall`, explicit-only; never emitted by the San Francisco weather schedule), or `schedule` for changing weather |
| `--weather-seed N`, `--world-time S` | Seed and clock of the weather schedule |
| `--moon-day D` | Day of the lunar cycle |
| `--sky-quality low\|medium\|high` | Cloud and atmosphere quality |
| `--fair-cumulus`, `--no-fair-cumulus` | (Sky track; on in the play look, off elsewhere unless asked) The clear day's volumetric cumulus as San Francisco's fair-weather cumulus (eo-sky `clouds::volumetric_decks_with`, `FAIR_CUMULUS_SLAB_M`, `FAIR_CUMULUS_COVER`; eo-render `SkyOptions::fair_cumulus`): the clear rung's slab is the clear deck's own 900-2100 m (a flat base at the lifting condensation level, about 125 m per kelvin of the dew-point depression, Lawrence 2005, BAMS 86; tops held by the stable layer over it: cumulus humilis "some tens to hundreds of metres" deep, WMO International Cloud Atlas) instead of 1620-3550 m, so the shader's clouds grow ~400 m (humilis) to ~1.1 km (mediocris) where they grew 0.6-1.9 km towers; and the clear cover 0.30 instead of 0.40, calibrated so the drawn sky's cloud share is a KSFO fair day's 2.5 oktas (SCT in two or more midday reports, FEW or none in the rest; INFERRED), 0.31: measured as the mean cloud share of the sky in eight play-look views on the lower slab, 0.22 drew 0.21 (1.7 oktas), 0.30 drew 0.36 (2.9 oktas) and 0.40 drew 0.41 (`EO_FAIR_CUMULUS_COVER` overrides it for a sweep). CPU only: the volume pass reads the slab and cover from the uniform. `--no-fair-cumulus` restores the 1620-3550 m slab and the 0.40 cover |
| `--haze-medium`, `--no-haze-medium` | (Sky track; on in the play look) The cinematic look's haze (sky_volume.wgsl `vol_cine_*`: the aerial perspective on the city, its shade, and the clouds' and wires' haze, `atmo3.y`) in the medium the sky is drawn with (eo-render `SkyOptions::haze_medium`): the atmosphere tables' aerosol extinction at the ground (the measured clear day's 0.087 / km, `--measured-aerosol`) and their 1 km scale height, by the physical daylight's weight as the tables' own medium, instead of the photo finish's IMPROVE afternoon value (0.068 / km) x the skyline aerial's 0.58 over a 600 m law (0.039 / km): the sky's horizon was drawn in air 2.2 x hazier than the city in front of it, so far hills and the skyline stood crisp and dark against a pale low sky. The night keeps its haze. `--no-haze-medium` restores it |
| `--far-haze`, `--no-far-haze` | (Sky track; on in the play look, off elsewhere unless asked) The far city in the air's own haze away from the sun (eo-render `LookOptions::far_haze`; sky_resolve.wgsl `rs_aaa_vol`, `// sf:FAR_HAZE`): the skyline aerial's day pull-back (`AAA_AERIAL`: the volume's in-scatter x0.44, its transmittance raised to T^0.54 and tinted blue, full to 2.2 km and gone by 8.2 km) is kept only toward the sun. Away from the sun it left the city 0.5-5 km off in the haze of about 100 km visibility (an in-scatter probe: 0.079 of the horizon sky at 2.25 km, 0.22 at 4.37 km), clearer than the measured clear day's 39 km (`--haze-medium`'s column, AERONET 0.087), so near hills stood crisp and saturated in front of a haze wall at 5-8 km; there the medium is now drawn as it is (its in-scatter, extinction and colour). Toward the sun, where the pulled-back haze already sat at 17-34 km (0.09-0.18 of the sky beside a tower 0.84 km off at 17:00), the frame is as before. Measured with it: 0.184 at 2.25 km, 0.364 at 4.37 km and 0.461 at 5.9 km (37-43 km), the city's in-scatter a little whiter than the sky (blue/red 1.34 against 1.48), not bluer (1.71-1.89). `--no-far-haze` restores it (its code compiled out) |
| `--far-filter`, `--no-far-filter` | (Far city; on in the play look, off elsewhere unless asked) Far glass filtered by its pixel footprint (eo-render `LookOptions::far_filter`; far_box.wgsl, hlod_draw.wgsl `// sf:FAR_FILTER`): the pane-by-pane tilt the far box and the far layer fade out once a pane is under a pixel comes back as the glass's roughness (GGX alpha'^2 = alpha^2 + the lost slope variance, the tilts' width^2 / 12 a slope axis: Toksvig 2005, Kaplanyan et al. 2016), so a far tower face reflects as its many panes do (roughness 0.044 rising to 0.13-0.15) instead of one sharp mirror whose glints switch on and off pixel by pixel in motion. A near pane keeps its roughness. `--no-far-filter` restores it (its code compiled out) |
| `--far-roofs`, `--no-far-roofs` | (On in play through the measured defaults, off in plain runs; eo-render `far_wear.rs`, hlod_draw.wgsl) The far layer's flat roofs keep their own measured colour, dark, grey or pale by building, and carry rooftop plant with height: the sides the eye sees and the shade under the key light |
| `--far-walls`, `--no-far-walls` | (On in play through the measured defaults, off in plain runs; eo-render `far_wear.rs`, hlod_draw.wgsl) The far layer's windows one by one: each its own blind, room and night lamp; stone and precast windows darker than the wall; rain streaks under parapets and sills |
| `--window-rule`, `--no-window-rule` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl `wl_window`) One rule for lit windows at every distance: offices by the floor (full, a few runs or dark), homes by the room, stair and core columns, blinds part down, warm and uneven lamps; `WL_LEVEL` sets the overall level |
| `--far-lamp-light`, `--no-far-lamp-light` | (On in play through the measured defaults, off in plain runs; eo-render `far_wear.rs`; lab toggle `far_lamp_light`, read at start) At night, walls and other surfaces past the reach of the nearby lamps still take the street lamps' light, and the city's glow lies on what faces up. Cost not measured. Lower storeys take a fifth of the street's light |
| `--eave-lamps`, `--no-eave-lamps` | (On in play through the measured defaults, off in plain runs; eo-landmarks `lights.rs` `eave_lamps`) Warm lamps under landmark eaves after dusk; the Chinatown gate carries them on all three roofs |
| `--wall-weather`, `--no-wall-weather` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl `ww_wall`) Walls marked by one rule near and far: runs below parapets and sills, panels a little apart, each building its own cast |
| `--shop-interiors`, `--no-shop-interiors` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl `si_shade`) A lit shop falls in pools with dim floor and corners, each shop its own level and lamp, capped at a display's luminance; `SI_LEVEL` sets the level |
| `--evening-shops`, `--no-evening-shops` | (On in play through the measured defaults, off in plain runs; eo-sky `shops.rs`, acts with `--shop-light`) Most shops but bars stay open to about 21:00 and at least half of the closed ones keep a night light, so windows are lit and light the pavement |
| `--shop-signs-lit`, `--no-shop-signs-lit` | (On in play through the measured defaults, off in plain runs; eo-sky `shops.rs` `sign_colour`, acts with `--shop-light` and `--neon-lights`) Each shop's light takes a colour drawn from its trade's shares; box signs shine at 200 to 600 cd/m2 and neon tubes at 500 to 1,500 (both inferred), and their lights carry that over their faces; with `--facade-clutter` 1 or 2 more shop windows hang a small neon sign (OPEN or the trade's word), where one fits |
| `--night-balance`, `--no-night-balance` | (On in play through the measured defaults, off in plain runs; eo-landmarks `night_balance.rs`) Plaza, canopy, arcade, gallery and floodlit-stone lights held to a luminance ratio of the street's: 1.5, 3, 4, 20 and 10 times the road (the Golden Gate and Bay Bridge keep their own) |
| `--victorian-fronts`, `--no-victorian-fronts` | (On in play through the measured defaults, off in plain runs; eo-kit `victorian_row.rs`) Victorian rows: a narrower, deeper bay with belt and sill bands at each floor, porch columns under an entablature, shingle courses in the gable and a sashed attic window. Cost not measured |
| `--tower-variety`, `--no-tower-variety` | (On in play through the measured defaults, off in plain runs; eo-kit `downtown_tower.rs`) Each kit downtown tower takes its own bay, floor height, spandrel, reveal, glass and stone inside the rules of its years (masonry to 1930, curtain wall to 1969, ribbed or dark to 1999, clear glass after); the authored landmark towers keep their own. Cost not measured |
| `--cable-fittings`, `--no-cable-fittings` | (On in play through the measured defaults, off in plain runs; eo-landmarks `golden_gate/cables.rs`) The Golden Gate's main cables carry two hand ropes each on posts, the suspender loops sit on their bands, the spacing clamps are slim and the far cable is 1.2 times its true thickness, not twice |
| `--night-tenants`, `--no-night-tenants` | (On in play through the measured defaults, off in plain runs; eo-render `rooms.wgsl` `nt_tenant`, acts with `--window-rule` at night; lab toggle `night_tenants`) Each tenant of one to three floors has its own lamp colour (offices 2700 to 5000 K, homes 2700 to 3200 K) and level; one office floor in seven is nearly dark and one in seven brighter, near and far alike |
| `--night-occupancy`, `--no-night-occupancy` | (On in play through the measured defaults, off in plain runs; eo-render `rooms.wgsl` `wl_floor_share`, with `--window-rule`; lab toggle `night_occupancy`) Office windows lit about 0.40 soon after sunset on a weekday, 0.26 at 20:00 (counted by hand on dated photographs), 0.11 at midnight (INFERRED), homes about a third; no December floor of 0.75; near windows and far floor means share the figure |
| `--night-steady`, `--no-night-steady` | (On in play through the measured defaults, off in plain runs; eo-render `rooms.wgsl`, `landmarks_surface.wgsl`; lab toggle `night_steady`) Lit bands, lines, piers and floor levels are filtered over two pixels or more, and the video crown shows its mean from far off |
| `--true-crowns`, `--no-true-crowns` | (On in play through the measured defaults, off in plain runs; eo-landmarks `towers3.rs`) The tallest tower's crown by day is a darker open rounded lantern. Its storey lines, fins and rings are bands of the screen, not members thinner than a pixel that crawl. Cost not measured |
| `--true-layers`, `--no-true-layers` | (On in play through the measured defaults, off in plain runs; eo-landmarks `skyline.rs` `close_faces`) Where two tower surfaces of unlike colour face the same way within 5 mm of one plane, the smaller is moved 12 mm out |
| `--train-boarding`, `--no-train-boarding` | (Off by default; eo-player `train_cab.rs`; local play) Walk into a standing train, ride it and walk out; riders within a step move aside; no new key. Not seen in the game; cost not measured |
| `--pole-lamps`, `--no-pole-lamps` | (On by default, `--no-pole-lamps` restores dark heads; eo-app `props.rs`; with the utility poles and their luminaires) The lamp heads on utility poles give light and their lens glows, so streets lit from poles are not dark at night. Frame cost not measured |
| `--carried-history`, `--no-carried-history` | (On in play through the measured defaults, off in plain runs; lab toggle `carried_history`.) What moves with the camera (the player's car from the chase camera, its driver, a train alongside) keeps its temporal history: a surface counts as moving only if it moves on the screen as well as through the world. A surface carried this way keeps a box of 1.25 standard deviations, so sliding reflections do not trail. |
| `--history-sharp`, `--no-history-sharp` | (Off by default, also in play; eo-render `history_sharp.rs`; lab toggle `history_sharp`) The picture stays sharp while the camera moves: a history read between two pixels counts for less. A still camera is as before. Left off because fine detail flashes with it: with its repaired weight still 1.08 against 0.69 per cent of the picture in the daytime city from the air. Cost not measured |
| `--stable-light-list`, `--no-stable-light-list` | (On by default; eo-render `light_list.rs`; lab toggle `stable_lights`, at start) Where there are more lights than a list holds, which ones are kept no longer depends on arrival order: kept by distance, fading at the far end, so lamp pools stop flashing. Cost not measured |
| `--lamp-top-shadows`, `--no-lamp-top-shadows` | (On in play through the measured defaults, off in plain runs; eo-render `restir_di/penumbra.rs`; lab toggle `lamp_top_shadows`; needs `--lamp-pick-fresh`) The three strongest lamps each cast a traced shadow, and a still pixel averages up to 64 frames. Four shadow rays a half-size pixel in place of two; frame cost not measured |
| `--still-settle`, `--no-still-settle` | (Part of `--interior-light`, so on in play through the room base; eo-render `room_light_frames.rs`; lab toggle `still_settle`) While the view barely moves and the sun holds, every surface, rooms and streets, averages up to 240 frames, so traced light stops crawling. Cost not measured |
| `--lamps-once-mirrors`, `--no-lamps-once-mirrors` | (Part of `--interior-light`, so on in play through the room base; eo-render `lamps_once.rs`; lab toggle `lamps_once_mirrors`) A rough floor's reflection ray does not see a listed lamp's face, so white spots that came and went are gone. Cost not measured |
| `--thin-fade`, `--no-thin-fade` | (On in play through the measured defaults, off in plain runs; eo-landmarks `skyline.rs` `thin_parts`, eo-render `cull.wgsl`) A skyline tower's parts whose every face is under 0.3 m wide are drawn only while 0.3 m covers a pixel of 1080 lines |
| `--ground-floors`, `--no-ground-floors` | (On in play through the measured defaults, off in plain runs; eo-render `landmarks_surface.wgsl` `lm_shopfront`, with `--shop-depth`; lab toggle `ground_floors`) After dark a tower's lobby is a dim stone hall (lift wall, desk, guard); its shops close by the hour, half keeping a night light; a tower with no record has no shop |
| `--office-panes`, `--no-office-panes` | (On in play through the measured defaults, off in plain runs; eo-render `landmarks_surface.wgsl` `lm_office_pane`, with `--window-rule`; lab toggle `office_panes`) A lit tower window seen near shows a room: strip lamps on the ceiling, a darker back wall and floor, a monitor or two, a blind; no window near white and the stair core dim |
| `--home-evenings`, `--no-home-evenings` | (On in play through the measured defaults, off in plain runs; eo-render `rooms.wgsl`, with `--window-rule`; lab toggle `home_evenings`) Home windows by room and the hour's share of homes awake: living rooms and kitchens mostly lit, bedrooms mostly dark, curtains, a television's changing light |
| `--one-window-rule`, `--no-one-window-rule` | (On in play through the measured defaults, off in plain runs; eo-render `window_lit.rs`, `rooms.wgsl` `ow_lit`; lab toggle `one_window_rule`) One answer to whether a window is lit, by building group, facing, storey, bay, use and hour, in every layer and on the CPU; turns `--window-rule` on |
| `--porch-lamps`, `--no-porch-lamps` | (On in play through the measured defaults, off in plain runs; eo-render `rooms.wgsl`, `shop_lights.rs` `porch_lamps`) About a third of the porch sconces are lit; with `--shop-light` each is a 50 cd lamp on its steps from 17:00 to 07:00 |
| `--filtered-joints`, `--no-filtered-joints` | (On in play through the measured defaults, off in plain runs; eo-render `landmarks_surface.wgsl`; lab toggle `filtered_joints`) Stone joints on towers filtered over the pixel, and the stone's relief kept off the glass |
| `--true-sources`, `--no-true-sources` | (Off by default, not in play; eo-render `true_sources.rs`; lab toggle `true_sources`) Nothing glows by itself: constant ambient, light floors, fills and painted glows are taken out, so a surface shows only the light that reaches it, plus its own where it is a real source. Lab toggle `lights_out` puts every source out, for [the test](../Docs/LIGHT-SOURCES.md). Street ground shaders are not changed yet. Not seen in the game; cost not measured |
| `--true-floods`, `--no-true-floods` | (On in play through the measured defaults, off in plain runs) Each floodlight of a lit landmark is powered for its level on the stone (about 8 cd/m2 on pale stone, inferred), so towers are not several times too bright. Seen in the game on 2026-12-28; cost not measured alone |
| `--true-wet-streaks`, `--no-true-wet-streaks` | (On in play through the measured defaults, off in plain runs; eo-render `true_streaks.rs`; lab toggle `true_streaks`) Lamp streaks on a wet road as water reflects them: no extra gains, and the road mirrors in patches where water covers its texture. Seen in the game on 2026-12-28; cost not measured alone |
| `--true-sources` (landmarks and windows) | (See `--true-sources`) eo-render `landmarks_surface.wgsl` drops the fills, painted glows and floors under light; `lights_out` puts out the lit windows, floods, screens and lamps of these files |
| `--wavy-glass`, `--no-wavy-glass` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl) Kit panes are tilted and bent a little more, pane by pane, so a reflection breaks as old glass breaks it; uncoated panes reflect about 8 % face on, not 18-25 % |
| `--ferry-dark-doors`, `--no-ferry-dark-doors` | (On in play through the measured defaults, off in plain runs; eo-landmarks `ferry_building.rs`) The Ferry Building ground-floor doors and shop glass read dark by day, not as warm tan panels |
| `--real-crowns`, `--no-real-crowns` | (On in play through the measured defaults, off in plain runs; eo-render `far_wear.rs`, `assets/sf-lit-crowns.json`) The far layer lights only tower tops that a published source names, in place of the invented share of `--tower-crowns` |
| `--house-paints`, `--no-house-paints` | (On in play through the measured defaults, off in plain runs; eo-kit `wall_paint.rs`) Every timber row house (Victorian rows, Edwardian flats) takes its own body paint and trim from a wider, deeper range, and the Postcard Row at 710-722 Steiner the run of paints its photographs show; the kit tiles cook into their own cache folder |
| `--victorian-detail`, `--no-victorian-detail` | (On in play through the measured defaults, off in plain runs; eo-kit `archetypes/victorian_ornament.rs`) Every Victorian row house gets an accent paint on its frieze, panels and gable, a pedimented porch with joinery, casings round its bay windows and curtains, by its own proportions; the kit tiles cook into their own cache folder |
| `--facade-orders`, `--no-facade-orders` | (On in play through the measured defaults, off in plain runs; eo-kit `facade_orders.rs`) Blocks take the parts their age gave them: pre-war a stone base, belt and attic courses, corner piers and a cornice; 1955-90 precast slab edges and a set-back penthouse; the kit tiles cook into their own cache folder |
| `--shed-walls`, `--no-shed-walls` | (On in play through the measured defaults, off in plain runs; eo-kit `sheds_roofs.rs`) Industrial sheds take painted ribbed cladding (no bare mirror metal), a concrete foot, 6.5 m bays with downpipes, roll-up doors and steel-sash windows; the kit tiles cook into their own cache folder |
| `--tower-roofs`, `--no-tower-roofs` | (On in play through the measured defaults, off in plain runs; eo-kit `sheds_roofs.rs`) Tower roofs get window-washing rails and a carriage, a louvred plant screen, cooling towers and vents; larger blocks the rails |
| `--open-crown`, `--no-open-crown` | (On in play through the measured defaults, off in plain runs; eo-landmarks `towers3.rs`) The Salesforce crown reads as a darker perforated screen with a joint each storey, not a pale solid band |
| `--wall-variance`, `--no-wall-variance` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl `wv_wall`) Near and far walls differ floor by floor, bay run by run and panel by panel, with slab joints, plant floors, a base storey, a bleached south side and a lintel shadow on far windows |
| `--true-glass`, `--no-true-glass` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl `TG_ON`) Panes on landmark and far towers reflect 5 % (masonry, precast) or 15 % (curtain walls) face on, not 16-36 %; punched landmark grids count their shadowed reveal as dark; landmark towers get their own floors and plant floors |
| `--city-lights`, `--no-city-lights` | (On in play through the measured defaults, off in plain runs; eo-render rooms.wgsl `cl_light`, `assets/sf-night-lights.json`) By night: listed towers and landmarks lit from outside in colours that turn with the date, a few LED lines, strips and crowns on other tall towers, neon on the streets that have it, red aviation lights |
| `--light-calendar plain\|holiday\|auto` | (With `--city-lights`; auto by default) Which evening the city is lit for: holiday (late November to 11 January, or asked) puts on the Embarcadero outlines, the violet and blue Salesforce and Transamerica and a red-pink City Hall |
| `--deep-fins`, `--no-deep-fins` | (On in play through the measured defaults, off in plain runs; eo-landmarks `skyline.rs`) Landmark towers with fins 0.6 m or deeper (the Embarcadero Center) keep every fin at full size in the far mesh |
| `--tower-records`, `--no-tower-records` | (On in play through the measured defaults, off in plain runs; eo-kit `typology.rs`, `assets/sf-tower-records.json`) Recorded towers take their sourced system, wall colour and glass; every other tower draws from a mix by family with about a third dark; the kit tiles cook into their own cache folder; towers end in setbacks, screens, open corners or stepped pyramids |
| `--tower-heights`, `--no-tower-heights` | (On in play through the measured defaults, off in plain runs; eo-data) A record the tower table matches surely takes the published height (collision, roofs and every distance follow); the kit tiles cook into their own cache folder; towers the city file has no outline of come from `assets/sf-tower-outlines.json` (OpenStreetMap) |
| `--pane-grid`, `--no-pane-grid` | (Glass; off everywhere unless asked) Every glass path on one pane model (eo-render `LookOptions::pane_grid`; look_common.wgsl `glass_pane_slope`, `// sf:PANE_GRID` in rooms.wgsl, landmarks_surface.wgsl, hlod_draw.wgsl, far_box.wgsl): kit, authored (Blender), landmark, far-layer and far-box panes tilt as glazing is set (~0.13 degree each, a sealed unit's pillow bow, a 0.3 m roller wave; the `--window-glass` values) instead of 0.7-1.4 degrees each, so a facade reflects its street as one picture broken at the joints, not pane-sized pieces at different heights. Authored buildings' panes follow their own storeys and structural bays (rooms.wgsl `rm_authored_pane`) instead of a fixed 1.35 x 1.85 m world grid. Off: its code compiled out, the frame as before. |
| `--window-depth`, `--no-window-depth` | (Off in plain runs, on in the play look and with `--aaa-buildings`; eo-render `facade.rs`, eo-kit `kit.rs`) Every kit window sits in a reveal: the head and jambs shade the pane, the room sees less sky and the glass reflects the reveal; ribbons of glass behind piers and floor bands are cut into single windows. Cooks into its own kit cache folder |
| `--sky-ground-light`, `--no-sky-ground-light` | (Sky track; on in the play look) The air's multiple scattering takes the sunlight the ground reflects (eo-look `atmosphere::Tables::with_ground`, `phys::regional_albedo`; sky_atmo_luts.wgsl `at_ms_main`'s ground term; eo-render `SkyOptions::sky_ground_light`), as Hillaire 2020's multiple-scattering table does (section 5.5; Bruneton and Neyret 2008 integrate it as the ground's irradiance): a direction of the table that meets the ground gathers albedo x the sun's transmittance x its cosine / pi. The albedo is the land cover's mean within 20 km of the world's origin (the city, the bay and the ocean; ESA WorldCover classes, `class_albedo`), the same on the CPU's tables (the city's sky light) and the GPU's (the sky and the aerial perspective). At a 72 deg sun and an albedo of 0.12 the low sky brightens 28 % at 3 deg up, 18 % at 20 deg and 13 % at 45 deg, and pales (Oklab chroma 0.045 to 0.032 at the horizon); the diffuse light on the ground rises ~10 %. `--no-sky-ground-light` leaves the ground's light out as before |
| `--overcast-sky-light`, `--no-overcast-sky-light` | (Opt-in) Under cloud by day the physical daylight gives way to the browser rig's hemisphere, ambient and rim lights, whose colours are not the sky's (the hemisphere's sky colour has blue over green 3.1). With the switch they keep their brightness and take the colour of the sky the frame draws (eo-look `drawn_sky_colour`, eo-sky `frame::apply_overcast_sky_light`): under a full deck at 19:30 the light an open road gathers goes from blue over green 1.38 to the drawn sky's 1.12 at the same level. A clear frame and the night are unchanged. Off by default |
| `--wave-reflections`, `--no-wave-reflections` | (On in play through the measured defaults, off in plain runs; eo-render `bay_water.rs`) On the bay a building's reflection is looked for along the tilted waves too, so it breaks into dashes instead of ending in a straight edge. Not yet seen in the game when committed |
| `--bay-colour`, `--no-bay-colour` | (On in play through the measured defaults, off in plain runs; eo-render `bay_water.rs`) The bay takes the colour of a silty estuary (about 20 g/m3 of suspended matter; red from a published relation, green and blue inferred). Not yet seen in the game when committed |
| `--sea-patches`, `--no-sea-patches` | (On in play through the measured defaults, off in plain runs; eo-render `bay_water.rs`) Ripples on the bay vary in patches of gusts and slicks, 20 to 200 m across. Not yet seen in the game when committed |
| `--foam-lace`, `--no-foam-lace` | (On in play through the measured defaults, off in plain runs; eo-render `bay_water.rs`; lab toggle `foam_lace`) Within about 20 m, sea foam is an irregular lace of thin strands round holes that grow as it thins, with ripples of 2 to 5 cm added |
| `--water-line`, `--no-water-line` | (On in play through the measured defaults, off in plain runs; eo-render `water_line.rs`) When the camera crosses the surface of sea, bay or lake: the split follows the drawn waves, the underwater exposure starts at the air's and opens with depth, and on coming out a sheet of water and a few drops run off the lens. Acts within 2 m of the surface. Not yet seen in the game when committed |
| `--surf-strip`, `--no-surf-strip` | (On in play through the measured defaults, off in plain runs; eo-render `surf.rs`) Breaking waves along the mapped beaches as real geometry: breaking face, lip, bore, lace and wet sand. An earlier paired comparison preferred the sea's own surf |
| `--break-peel`, `--no-break-peel` | (On in play through the measured defaults, off in plain runs; eo-render `surf.wgsl`; with `--surf-strip`) The breakers peel along the crest in sections, with a face, torn foam and self-shade, and backlit foam is grey, not a white wall. Timing is inferred from photographs. Not seen in the game; cost not measured |
| `--still-water`, `--no-still-water` | (On in play through the measured defaults, off in plain runs; eo-render `still_water.rs`) The Palace lagoon is shaded as every other park lake: the same waves and reflections in place of its own. Not yet seen in the game when committed |
| `--long-reflections`, `--no-long-reflections` | (On in play through the measured defaults, off in plain runs; eo-render `long_reflections.rs`) Every lamp over the water throws its broken column of light, bridge and necklace lamps included. Not yet seen in the game when committed |
| `--wind-slopes`, `--no-wind-slopes` | (Off by default, not in play; eo-render `long_reflections.rs`; with `--long-reflections`; lab toggle `wind_slopes`) The lamp columns' spread follows the wind the bay is drawn with: narrow in a near calm, a published wind relation from 5 m/s up. The calm end is inferred. Not seen in the game; cost not measured |
| `--lit-rain`, `--no-lit-rain` | (On in play through the measured defaults, off in plain runs; eo-render `lit_rain.rs`) In rain, falling drops are lit by the lamps and headlamps near them in place of one even lamp tint. Not yet seen in the game when committed |
| `--rain-beads`, `--no-rain-beads` | (On in play through the measured defaults, off in plain runs; eo-render `rain_beads.rs`) Water stands in drops on wet car paint, seen up to about 9 m. Not yet seen in the game when committed |
| `--standing-water`, `--no-standing-water` | (On in play through the measured defaults, off in plain runs; eo-render `pbr_pipeline.rs`; works on the wet road) Water levels over the road surface and mirrors there, street-lamp trails lie on the wet asphalt with coloured signals and signs standing out, and gutter drains take water only while water has built up |
| `--wet-optics`, `--no-wet-optics` | (On in play through the measured defaults, off in plain runs; eo-render `pbr_pipeline.rs`; works in wet weather) Water flows over the surveyed street drains, headlamp streaks follow the low beam, wet ground and rain rings are reshaded, and puddle reflections stay sharp |
| `--puddle-shore`, `--no-puddle-shore` | (On in play through the measured defaults, off in plain runs; eo-render `pbr_pipeline.rs`; works in wet weather, its reflection fade with `--game-cinematic`) Puddle edges are soft: depth, roughness and mirror fade in across the waterline, and rings fade as the puddle does |
| `--clean-puddles`, `--no-clean-puddles` | (On in play through the measured defaults, off in plain runs; eo-render `pbr_pipeline.rs`; works in wet weather) Puddles join their hollows into one shoreline, stay smooth far off without sparkle, and the rainbow oil film is kept to fuel spills |
| `--agent-density N` | Multiply the traffic and pedestrian population (1 to 64) |
| `--fleet-v4`, `--no-fleet-v4` | The nine car bodies in `public/assets/vehicles/fleet-v4` (the saloon, the luxury saloon, the three compact hatchbacks, the compact SUV, the coupe, the patrol SUV and the delivery van) draw from those files instead of fleet-v3's, moving, parked and driven: the same hand-built bodies with photoreal detail added in Blender (grilles and intakes, multi-part lamps, alloy wheels with discs and calipers, arch liners, mirrors, handles, wipers, seats and dash), each in the same catalogue slot, footprint numbers and rig (the wheels, the driver's door and the rear lamps where fleet-v3's are). Built by `scripts/assets/enhance-vehicles/build_fleet_v4.py`: every body rebuilt headless and deterministically with the pinned Blender 4.5.3 from the scripts beside it, their digests per body in `fleet-v4/fleet-v4.provenance.json`; the eleven other bodies, the exotic coupe among them, stay fleet-v3's. On in `--play` and `--play-look` (every tier) since the gated merge of 2026-11-30 (blind A/B against fleet-v3: preferred 6, fleet-v3 1, the same 2; no frame cost on any bench path); off in plain runs and plain `--quality` tiers; off (`--no-fleet-v4`), no fleet-v4 file is read and the agent library and its cache key are as before (eo-agents `CookOptions::fleet_v4`, `catalog::AgentsJs::apply_fleet_v4`). On, it changes no shader and adds no pass: its frame cost is the bodies' own geometry (LOD 0 3 to 40 % fewer triangles than fleet-v3's, LOD 1 and LOD 2 up to 9 % more, within the tiers' 147,000 / 22,000 / 6,000 caps) |
| `--studio-cars`, `--no-studio-cars` | Lagoon replaces `compactHatch` in the shared vehicle library. Select it with `--play --vehicle hatchback`. Blue Coupe, Metro Sport and Emerald Luxe replace `coupe`, `compactHatchSport` and `sedanLuxe` respectively. A panel van replaces `deliveryVan`: plain white, or in the colours of three made-up parcel brands (`car/livery/parcel-brands`, drawn with `--car-decals`). Enabled in `--play` and `--play-look` on every tier. Use `--no-studio-cars` for the previous fleet or `--no-fleet-v4` for the original bodies. Plain runs can opt in with `--studio-cars`. The game supplies instance paint, spins the wheels, switches the lamp zones and animates the driver door. Blender light rigs and other closure drivers stay in the masters. Rebuild with `uv run scripts/assets/studio-cars/build.py MASTERS --blender BLENDER` from the repository root. Use Blender 5.3.0 and the source folders listed in `public/assets/vehicles/studio-cars/studio-cars.provenance.json`. Add the `build.py --verify` flag to compare all output bytes without installing. Run `uv run scripts/assets/studio-cars/check_profiles.py` to check the descent and changes of slope over adjacent 100 mm spans on all three detail levels. |
| `--fleet-v5`, `--no-fleet-v5` | Off in plain runs, on in the play look (follows `--studio-cars`; `--no-fleet-v5` draws the older `sedan`, in the place of `sedanSport` too: that one has no older model any more). The next road cars, each from its own files, length and wheels over the studio cars (`public/assets/vehicles/fleet-v5/`, eo-agents `data/fleet-v5.json`, read at run time, so a new version of a car needs no build). Holds `sedanSport`: a sport sedan whose outside began as an AI-generated body (Tripo) and whose panels, lamps, glass, cabin and wheels were rebuilt in Blender, and `sedan`: a mid-size saloon made the same way (464,000 triangles close up, 22,000 from 22 m, 6,000 from 60 m). `python3 scripts/assets/pin-fleet-v5.py` measures the files and writes their sizes and digests. |
| `--sf-city-bus`, `--no-sf-city-bus` | Off in plain runs, on in the play look (the owner's word, 2026-12-25; follows `--studio-cars`). The city bus draws from `public/assets/vehicles/city-bus/cityBus-lod0..2.glb`, a 40 ft low-floor bus built from photographs, in place of the fleet's, in traffic and driven: 12.24 m of body, 12.49 m between the bumpers' faces, 7.207 m between the axles, tyres of 0.499 m radius (eo-agents `data/city-bus.json`). Its collision box, wheels and driver's seat are measured on the model. The build refuses the switch, with a plain message, until `python3 scripts/assets/pin-city-bus.py` has measured the files and written their digests. Its paint schemes are `--bus-livery`. |
| `--sf-patrol-sedan`, `--no-sf-patrol-sedan` | The new patrol sedan's body in place of the fleet's `patrolSedan`. Off in plain runs, on in the play look (the owner's word, 2026-12-25): the files are provisional and not approved. Files in `public/assets/vehicles/patrol-sedan/`; `python3 scripts/assets/pin-patrol-sedan.py --from LOD0 LOD1 LOD2` replaces and pins them, then bake the tread list, masks, cages and decal frames again (it prints the commands). |
| `--car-street-mix`, `--no-car-street-mix` | (On in play through the measured defaults, off in plain runs; eo-agents `car_mix.rs`) Moving and parked civilian cars take counted on-street colour shares (mostly white, black, grey and silver), each with its own dust, road film and fade. Colour only; gloss is unchanged |
| `--far-car-lights`, `--no-far-car-lights` | (On in play through the measured defaults, off in plain runs; eo-render `far_cars.rs`) At dusk and night every road in the far city, both big bridges included, carries moving headlamps and tail lamps. Traffic by road class and hour is a model value |
| `--car-light-trails`, `--no-car-light-trails` | (Off by default; eo-render `far_cars.rs`; with `--far-car-lights`) Each far head and tail lamp is drawn out over a 2.5 s shutter, as a long exposure records it. Cost not measured |
| `--bridge-flow`, `--no-bridge-flow` | (On in play through the measured defaults, off in plain runs; needs `--structures`) The Golden Gate Bridge carries its counted traffic again where its deck joins the local streets |
| `--wheel-travel`, `--no-wheel-travel` | (On in play through the measured defaults, off in plain runs; eo-app `agents.rs`) Each wheel of the driven car moves on its spring, in play and in clips |
| `--skid-marks`, `--no-skid-marks` | (On in play through the measured defaults, off in plain runs; eo-player `car_fx.rs`) Sliding tyres of the driven car leave marks, from the physics' own slip |
| `--tyre-smoke`, `--no-tyre-smoke` | (On in play through the measured defaults, off in plain runs; eo-player `car_fx.rs`) Sliding tyres of the driven car smoke |
| `--road-dust`, `--no-road-dust` | (On in play through the measured defaults, off in plain runs; eo-player `car_fx.rs`) The driven car raises dust off unpaved ground |
| `--impact-sparks`, `--no-impact-sparks` | (On in play through the measured defaults, off in plain runs; eo-player `car_fx.rs`) Sparks fly where the driven car's metal drags or strikes |
| `--glass-pieces`, `--no-glass-pieces` | (On in play through the measured defaults, off in plain runs; eo-player `car_fx.rs`) Broken window glass of the driven car falls as small cubes |
| `--people-variety`, `--no-people-variety` | (On in play through the measured defaults, off in plain runs; eo-agents `people_variety.rs`; for the generated crowd, `--human-generator`) Heights spread as adults' do, mostly black and brown hair, mostly dark, navy, blue and white clothes, and twins do not stand together |
| `--hair-break`, `--no-hair-break` | (On in play through the measured defaults, off in plain runs; with `--people-variety`) The crowd's hair is drawn in locks, not one smooth cap |
| `--shared-skeleton`, `--no-shared-skeleton` | (On in play through the measured defaults, off in plain runs; with `--human-generator`; needs `external/people`, `people-motions` and `people-styles`) The generated people stand on the crowd's own skeletons and move with the crowd's clips and walks |
| `--people-city-light`, `--no-people-city-light` | (On in play through the measured defaults, off in plain runs; eo-render `agents.rs`) People take the same light as the ground and walls beside them: no extra lamp, bounce or station light of their own |
| `--people-alive`, `--no-people-alive` | (On in play through the measured defaults, off in plain runs; eo-agents `alive.rs`; for the generated crowd) Standing people are never still: they look about, shift weight, glance at a wrist, step aside and turn to a near train. Cost not measured |
| `--people-surface`, `--no-people-surface` | (On in play through the measured defaults, off in plain runs; eo-render `people_surface.rs`; with `--people-variety`) Clothes read as cloth: no black holes or lamp-bright whites, and in rain what faces the sky darkens and turns glossy. Cost not measured |
| `--camera-stops-cars`, `--no-camera-stops-cars` | (On in play through the measured defaults, off in plain runs; eo-sim `region.rs`) Cars stop for a film or free camera in their lane as they do for a person on foot. Cost not measured |
| `--people-loose`, `--no-people-loose` | (On in play through the measured defaults, off in plain runs; with `--crowd`) Groups and walkers are looser: own lanes across the pavement, uneven places in a group, some already standing, and standing people look about |
| `--busy-streets`, `--no-busy-streets` | (On in play through the measured defaults, off in plain runs; with `--crowd`) More people on shop streets in their hours and at listed sights, riders in the surveyed bikeways, and a queue on the crooked block |
| `--platform-riders`, `--no-platform-riders` | (On in play through the measured defaults, off in plain runs; with stations or trains) More riders wait along station platforms, unevenly spaced, alone or in small parties, thinned by the hour. The level is a model value |
| `--umbrella-hold`, `--no-umbrella-hold` | (On in play through the measured defaults, off in plain runs; eo-agents `props.rs`; seen when people carry umbrellas) An umbrella is held close before the shoulder and leans over its holder's head |
| `--animal-coats`, `--no-animal-coats` | (On in play through the measured defaults, off in plain runs; eo-render `animal_coats.rs`) Animals' fur and feathers are matte, with no mirror highlights; warm coats are more fawn and grey feathers less blue |
| `--plate-blur`, `--no-plate-blur` | (Off by default; eo-render `plate_blur.rs`) No number plate can be read at any distance; a plate still looks like a plate |
| `--width W --height H` | Frame size (default 1920 x 1080) |
| `--msaa 1\|4` | Multisampling |
| `--no-vsync` | Present without vertical sync |
| `--hdr` / `--no-hdr` | Override [HDR output](#hdr-output) for this run. Interactive windows use saved calibration. Captures and benchmarks use SDR unless given `--hdr`. |
| `--blur-even`, `--no-blur-even` | (On by default; eo-render `motion_blur.rs`; needs `--motion-blur`) Motion blur takes about one sample per pixel of blur (4 to 24 a side), so long blurs are not stippled or doubled. More samples cost more; no frame time is stated |
| `--far M` | Camera far plane in metres (default 4200) |
| `--shadow-map N` | Sun shadow map size (default 3072) |
| `--quality low\|medium\|high\|hyper` | Quality tier (default `medium`, the street look: `--grime 1`, `--stand-ins`, `--surveyed-furniture`, `--tree-basins`); see [Quality tiers](#quality-tiers). Any explicit feature switch wins over the tier |
| `--arbor` | The six most planted hero street-tree species by genus class (London plane, water gum, NZ Christmas tree, Indian laurel fig, Brisbane box, southern magnolia) draw as trees grown by the in-repo generator (eo-props `arbor`) instead of their ez street form: a trunk that flares into buttress lobes where it meets the ground and runs 0.35 m under it, each species' own branching (the plane's pollard knuckles, the Brisbane box's whorled leader, the magnolia's spiral leader, the low forks of the gum, the Christmas tree and the fig) inside its own crown outline, every tree its own shape (a pool of 16 seeded variants a species: height, spread, outline, lean and sweep, stems, limbs, gaps and tints; a tree takes one by its position hash that no tree of its species within 12 m has, `arbor::assign_variants`, plus its own scale and tint jitter), leaf-cluster cards baked per species by `scripts/vegetation/bake-twig-cards.py` (Blender 4.5.3, fixed seed, procedural, CC0; `public/assets/vegetation/arbor/`, digests checked at load) and folded along their stems at the near level; at most 6,000 triangles near, 900 mid, 320 far (a far form shared by four variants). A tree keeps the height its street form would draw, its crown toward that form's width within 1.25 of the height's scale (eo-app `ArborFacts::place`). A tree's trunk follows its surveyed diameter: the pool spans the species' trunk slenderness (DataSF medians per genus, 0.55-1.7 of them) and a tree takes the free variant nearest its own diameter over height where the DataSF join gives it. The crown search and the cook cache are the ez cook's (`<cache>/props/arbor-<key>.bin`). With `--arbor2` the variants are grown and sized by that switch's rules, and with `--arbor-fit` (opt-in) by that one's. On in the play look (`--play`, `--play-look`), off in every other run and in no tier; `--no-arbor` gives the street forms as before |
| `--arbor2` | (with `--arbor`; on in `--play` / `--play-look` since the blind review of 2026-12-05, `--no-arbor2` turns it off) The arbor trees grown, so no two are alike and their wood joins up (eo-props `arbor::grow2`, `mesh.rs` `wood2`). Each species' 16 pool variants are planned as 5 young, 6 established and 5 mature trees (a trunk of 3.5-6, 7-11 or 12-18 in at breast height, the species' height and spread in proportion), each with a maintenance history in the species' shares: left natural and raised over the walk, pollarded (a candelabra of stout limbs to knuckles, a fist of 10-20 wands on each, arching out and swaying a few centimetres either way, in leaf along their length, the crown growing on only along them; the plane), cut back on one side for clearance, or sheared into a dome (the fig). A tree: a trunk leaning and sweeping a little, scaffold limbs leaving it at staggered heights (none under 1.6 m) and curving, not straight: each turns up as it goes (10-30 degrees over its length), its heading sways slowly and steps a little either way every metre or so where a year's tip was lost (sympodial growth; a pollard's limbs short and steep to their knuckles), a lobed, lumpy crown off its axis with foliage clumps and hollows, its shoots grown into it by space colonization; its girth by the pipe model with the exponent solved to the plan's diameter, the surveyed girth's excess tapering out by the fork. A branch carries on through the child that turns least of those about as thick as its thickest (the trunk into its leader, else its most upright limb: no trunk ends where its limbs start, and a fork's turn falls at a collar, not as an elbow in one tube); the smoothing rounds a junction along its main child; a child leaves its parent through a collar a third wider than it, drawn out along the parent by the angle it leaves at; every tip closes; the bark goes once round a branch and as far up it, from the parent's at the fork. A child starts on its parent's drawn axis (the points the parent is drawn round), so no join stands beside its parent; a branch steps its sides down as it thins (12, 9, 7, 5, 4, 3). The wood takes the level's wood share, at the near level three times the approved share with the cap raised by the extra so the leaves keep their room (owner approved 2026-12-02; `veg-budget.json` `arbor2`): there the branch that brings the leaves nearest home for its triangles goes first (thickest first at the mid and far levels), a shoot under 2.5 cm is a twig (3 or 4 sides, drawn along the path it grew within 5 cm and 2 % of a run and in runs of at most 1 m, its bark stretched, no collar under 3 sides; drawn as one chord with one bend, long shoots ran 6-8 m dead straight and 0.6 m off their leaves, and a pollard's wands drew as a broom of rods), no wood drawn under 5 mm of radius (a 3 mm tip broke into dashes in game), each branch charged the triangles it draws (its bark's wraps where its v passes a whole period: charged a wrap a run, the budget drew a third to a half fewer shoots), and every card hangs on the drawn wood (`mesh.rs` `rehome`): one whose shoot is drawn is carried onto the drawn axis, one whose shoot is not hangs from where its undrawn limb leaves the drawn wood, within 0.35 m of the bark (a clump's reach). Left where they grew, half the near cards hung 0.8-1.4 m from any drawn wood (leaves in the air over bare limbs and pollard stumps); now none hangs past 0.39 m and the crowns keep 90-98 % of their spread (`tests_arbor2::connect_probe`, `every_near_card_hangs_on_drawn_wood`). The leaves: the cards v2 (`public/assets/vegetation/arbor/arbor-cards-*-v2.png`, baked by `scripts/vegetation/bake-twig-cards.py --v2`: clumps at 0.7 of v1's size with all its leaves, each leaf turned on its own so the normal map carries its turn, its tone +-20 %, one in seven older or sun-yellowed), drawn flat (two triangles) at the shoots' ends, about 2,600 stems a tree, facing out of their own clump; the crown's light at each card from the crown's own leaves (their area on a 0.45 m grid, Beer-Lambert over 16 directions of the sky: exposed clumps brighter, the depths and a clump's underside darker, mapped onto today's tones (0.77 + 0.36 of the sky seen, so the crowns' mean tone is today's 0.86-0.89, not 0.56-0.61: the leaf shader reads the tone as the ambient's occlusion and the sun in the crown)), its shading normal bent out of its own clump, not one ellipsoid's. The mid and far budgets as `--arbor`'s (900 / 320 triangles). A list tree takes a variant of its own recorded diameter's size class (`arbor::assign_variants_sized`), still unlike its neighbours of its species within 12 m. With `--arbor-fit` (opt-in) the pool's sizes and the walk follow that switch's rules instead. Off by default, on in the play look; `--no-arbor2` gives the arbor trees as before (the same forms and placement) |
| `--far-canopy`, `--no-far-canopy` | (With `--hill-cover`; on in play through the measured defaults, off in plain runs everywhere, also in the play look; eo-render `far_canopy.rs`, farshore.wgsl `fc:` blocks) The trees that stand past the camera's far plane, where the far cards are clipped: the far trees' own list is baked at load into a map (8 m texels over the city grid: crown cover, height, radius, leaf colour), and the far terrain draws that cover with its Li-Strahler crown model in place of its guessed woods, raised by the mean canopy height and lit by the canopy surface's slope. No draw, pass or triangle is added. Past the map (outside the city grid) and with no tree list the far terrain is as before. Not yet seen drawn. Live: `vegetation/canopy.shown` (0 or 1), `vegetation/canopy.lift` (0..1). |
| `--arbor-fit` | (with `--arbor --arbor2`; off by default and in the play look until matched captures and a blind review: `--play --arbor-fit` / `--play-look --arbor-fit` turn it on, `--no-arbor-fit` off) Each arbor taxon's 16 grown variants planned from the inventory's trees of their size class, and each placed arbor tree drawn by a variant of its own size class grown to about the height it draws at, at true leaf size (eo-props `arbor::fit`). The same rules and the same data for every taxon: no species has a case of its own. **The plan.** `native/eo-props/data/arbor-fit-plan.json` (and its NOTICE: inputs by digest, the DataSF and USDA licences; written by `cargo run --release -p eo-props --example arbor_fit -- --plan native/eo-props/data/arbor-fit-plan.json`, never by hand; the integration test `arbor_fit` rebuilds it from today's inputs and fails on a difference; its digest is in the arbor cook key) holds, per taxon and size class (by each list tree's sizing diameter: a recorded DBH over the 3.0 in placeholder or the one `--young-trees` gives; small under 6.5 in, medium under 12, large from 12), the drawn height, sizing diameter and drawn crown at 21 places among the play look's 41,108 arbor list trees of that class (`fit::class_places`: a tree's height and diameter ranks together). Each variant keeps `--arbor2`'s size class and maintenance history, the histories in the same shares, and is grown at its class's sizes at its place, each history spread over the class (`grow2::plan_fit`, `fit_position`): the plane's large variants 12.8-16.5 m, its medium 10.0-12.3 m, its small 7.5-9.2 m, where `--arbor2` grew 5.2-12.9 m for all; a fitted pollard is grown to its class's height, not cut down from it. **The walk.** A tree takes a variant of its own sizing diameter's size class first (as `--arbor2`), of those one grown within 0.82-1.22 of the height it is estimated to draw at (`fit::fitting_variants`: with the walk's and the placement's own +-5 % to spare where three are, else the nearest make three), of those the one planned nearest its own place in its class first, its neighbours of its species within 12 m still unlike it (`arbor::assign_variants_fit`). The placement keeps the tagged variant, so near, mid, far and the far impostor draw the same one, stretches it from the height it stands for to the tree's (`fit::planned_heights`, `fit::place`) and holds every axis inside 0.82-1.22, so a variant draws at its own grown height against the trees it stands for: every history's within 0.92-1.06 of its plan, the plane's pollards 0.65-0.96 (a pollarded head stands lower than an unpruned crown on the same trunk; `tests_fit::report_fit`). The falling leaves and the canopy-light map take the tree's drawn size from it (eo-app `ArborFacts::drawn_dims`). **Measured** on the play look's list trees against `--arbor2`'s rule (integration test `arbor_fit`, every taxon): every classed tree drawn by its own size class (100 %, was 69-97 %); the three most drawn variants 23.8-42.4 % of a taxon's trees (was 22.7-40.5 %; a class's trees spread evenly over its variants would give 22.5-38.5 %), no variant over 1.27 times its class's even share (`--arbor2` 1.22); the plane's pollards 37.1 % (the pool's classes 37.7 %), the fig's sheared domes 59.6 % (61.7 %); the grown trunk under 0.6 of the tree's sizing diameter for 0.4-3.4 % (was 2.4-7.7 %) and outside 0.6-1/0.6 for 1.7-9.9 % (was 9.1-33.8 %); 98.2-99.9 % drawn within 5 % of their estimated height once held. The near level's cards are never drawn larger than the species' longest true leaf (`sf-tree-species-v1.json` `leaf.lengthCm` over the cards' baked `leafLengthM`, `fit::true_leaf_scale`): drawn card mean / max of its baked size, the plane and the water gum 0.96 / 1.00, the fig 0.75 / 0.75, the NZ Christmas tree 1.06-1.16 / 1.20, the Brisbane box 1.00-1.16 / 1.20, the magnolia 1.02-1.20 / 1.25 (`--arbor2` up to 1.72), so with the stretch every drawn near leaf is at most 1.22 x the table's longest. At the same near budget (at most 9,600 triangles, about 2,100 cards) the near crowns are thinner where the crown search had scaled cards up (mean near cover, small / medium / large variants, `--arbor2` -> fit: plane 4.91 -> 3.56, 4.87 -> 2.85, 4.42 -> 2.40; water gum 4.96 -> 3.41, 4.89 -> 2.16, 3.26 -> 1.41; fig 5.39 -> 3.49, 3.39 -> 2.20, 2.29 -> 1.21; NZ Christmas tree 5.37 -> 5.29, 3.88 -> 3.88, 2.20 -> 1.90; Brisbane box 6.28 -> 5.72, 5.09 -> 4.97, 4.36 -> 4.04; magnolia 5.60 -> 5.57, 5.47 -> 4.77, 4.94 -> 2.71; `tests_fit::report_fit`), and the plane's, the water gum's and the fig's near crowns now cover less than their mid level's (near / mid 0.60-0.91), which the hand-over may show. Off: the variants, sizes, stretch and near cards as before, exactly |
| `--grown-trees` | (with `--arbor --arbor2`; off by default and in the play look until matched captures and a blind review: `--play --grown-trees` / `--play-look --grown-trees` turn it on, `--no-grown-trees` off) V3's first tree in the game: within 20 m (the hero port plan's close level, `arbor_hero::HERO_RANGE_M`) each pollarded London plane (the pool variants the plane's plan pollards, 6 of 16) is drawn as its hero level (eo-props `arbor::hero3`), cross-faded into its grown near form past it. Its old wood is one welded surface (`weld3`, simplified to 30,000 triangles) and this year's shoots grow out of their knuckles as thin tubes; every leaf (911-5,843 a tree, 19,064 over the six) is its own mesh on a bud of its shoot, its painted stalk drawn from the leaf's foot on the shoot's bark, so it is attached by construction: no stalk over 5 mm from drawn wood (V0's attachment check on the drawn mesh, worst 3.8-4.7 mm; the near cards' was 541 mm), each blade at its grown width, folded, curled and twisted. The leaves are the plane's leaf maps (`public/assets/vegetation/arbor/leaves/`, CC0, digests checked at load) in the leaf pipeline with the plane card's optics, their red and blue over green brought to the plane card's measured upper face (ColorChecker foliage, LOPEX93), so past 20 m the cards carry on in the same colour; the wood the grown trees' bark (the atlas's bark cell, 1.2 m a period, projected on each triangle's facing plane) times the plane's tint and mottle. The six heroes are grown once (about 11 s) and cached under a hash of their sources (`<cache>/props/arbor3-<key>.bin`); the library's key hashes them only when on. Off: no hero level, the library and the frame as before |
| `--palm-leaf-albedo` | (off by default and in the play look until matched captures and a blind review: `--play-look --palm-leaf-albedo` turns it on, `--no-palm-leaf-albedo` off) The corridor's Canary Island date palms (eo-landmarks `palms.rs`): the live leaflets at a measured leaf's reflectance, LOPEX93's fresh-leaf luminance range's middle (0.09; 0.07-0.11, as the far crowns' `hlod_trees::LEAF_LUM`) in the red and blue over green measured on the corridor's palms in four SF photographs (Appendix A, Phoenix canariensis: r/g 0.913, b/g 0.418, green leaflet pixels between their 25th and 90th luminance percentiles), the older yellowing leaflets the same photographs' (r/g 1.09, b/g 0.458) at the old colour's luminance over the live one's, and the crown's shade (a tier's, the inner crown's, a leaflet root's) no longer baked into their colour: the shadow maps and the screen occlusion draw it. Before it the leaflets drew at an INFERRED colour of luminance 0.036 with that shade baked in, 0.015-0.035 on screen (near black). The dead fronds and the trunks are unchanged. Off: as before |
| `--leaf-fall` | (on in `--play` / `--play-look` since the blind review of 2026-12-05, `--no-leaf-fall` turns it off) Now and then a leaf falls from a street tree near the camera (eo-render props_leaf_fall.wgsl; eo-app props.rs `fall_tree`, `fall_trees`). The game lists the 64 trees nearest the camera within 55 m each frame (their foot, height and crown from the street species' card dimensions at their scale, the terrain's slope under them, their arbor species, their rate); 2,048 stateless slots each carry at most one leaf a 14-26 s cycle, drawing a listed tree (the nearer the likelier: the nearest has the slots for about 12 leaves a second, the 64th for 0.8) and carrying its leaf with the share its rate asks. A leaf lets go in the outer, lower crown (never under 2.4 m), falls at 0.8-1.5 m/s, drifts with the wind (0.25-2.6 m/s with the props' wind speed) and falls one of three ways: it flutters (swinging side to side, tipped into each swing, sinking fastest at its bottom), tumbles end over end, or spins about the upright; it lies on the ground 6-14 s and fades. The blade is drawn, not sampled: the plane's five-lobed leaf, the others' elliptic to lanceolate ones at their species' sizes, a midrib, a petiole; its colour one of its species' shed colours (torn off green, yellowing, brown), lit as the crowns' leaves are (the sun and its cascades, the sky, the light through the blade). Rates at midsummer: a plane 0.5 leaves a second for a 3 m crown, the evergreens 0.25-0.35, by crown area; the plane's autumn fall six times that in November, the gum's and box's summer shed half as many again. Off by default and in the play look; `--no-leaf-fall` builds no pipeline, list or draw |
| `--leaf-pbr` | (with `--arbor`) The arbor trees' leaves draw in a pipeline of their own (eo-render props_leaf_pbr.wgsl; the props colour shader stands at Apple's compiler limit): each card two-faced (from behind, each leaf's other face: paler; white-felted on the Christmas tree, rust-felted on the magnolia), the cuticle's own roughness from the card (0.3-0.45 on the glossy evergreens, widened where a pixel spans many leaves), the card's normal map, light through the leaf by LOPEX93's band ratios times the species' transmission (its blade's thickness in it), falling only where the texel is thicker than the blade (the veins); the crown's light baked at each card occluding the sky's light, its reflection in the cuticle and the sky through the leaf, not the sun (the cascades shadow that leaf by leaf); no hashed leaf palette. The cull sends the arbor meshes' alpha-tested parts in the camera views to it (props_cull.wgsl `lp:` blocks, compiled only with the switch). A card turning edge-on keeps only its densest leaves and is gone edge-on (no smeared sprays). On in the play look, off in every other run and in no tier; `--no-leaf-pbr` gives the props' regular leaf shading |
| `--crown-v2` | (reserved: the AAA vegetation programme's W1-CROWN; parsed, carried to eo-props as the arbor cook's `crown_v2` flag, and inert in the base until its package lands: on and off draw the same frame and read the same cook) The six hero species' crowns rebuilt from their clumps (crown structure v2) inside the size class's fixed leaf budget (`eo-props/data/veg-budget.json`). On in the play look, off elsewhere; `--no-crown-v2` |
| `--crown-bake` | (reserved: W1-CROWN; parsed, carried as the cook's `crown_bake` flag, inert in the base) The crown's light baked per card through the tree's own leaf area: its sky visibility into the leaf vertices' normal w, the ground's and the bent crown normal into the form's side channels; the colour keeps tint x tone in the legacy range. On in the play look; `--no-crown-bake` |
| `--leaf-cards2` | (reserved: W1-CARDS; parsed, carried as the cook's `cards_v2` flag and eo-render's `VEG_LEAF_CARDS2`, inert in the base) The hero species' leaf cards v2 on their own layers, read through the card accessor (`arbor::CardOptics`). On in the play look; `--no-leaf-cards2` |
| `--leaf-decorrelate` | (reserved: W1-LEAF; parsed, carried as eo-render's `VEG_LEAF_DECORRELATE`, inert in the base) Each leaf card's coverage threshold seeded by its card id (the vertex colour's alpha). On in the play look; `--no-leaf-decorrelate` |
| `--leaf-near-casters` | (reserved: W1-LEAF; `VEG_LEAF_NEAR_CASTERS`, inert in the base) The arbor near forms cast in cascade 0. On in the play look; `--no-leaf-near-casters` |
| `--leaf-shadow-hash` | (reserved: W1-LEAF; `VEG_LEAF_SHADOW_HASH`, inert in the base) Hashed alpha in the leaves' shadow pass. On in the play look; `--no-leaf-shadow-hash` |
| `--leaf-crown-terms` | (reserved: W1-LEAF; `VEG_LEAF_CROWN_TERMS`, inert in the base) The leaves' crown-scale terms on the crown's own normal. On in the play look; `--no-leaf-crown-terms` |
| `--trunk-base` | (reserved: W1-TRUNK; parsed, carried as the cook's `trunk_base` flag, inert in the base) Branch collars, surface roots and crotch occlusion at the arbor trunks, from the level's trunk allowance (never the leaf room). On in the play look; `--no-trunk-base` |
| `--basin-contact` | (reserved: W1-TRUNK; `VEG_BASIN_CONTACT`, inert in the base) A tree basin's surface by site and the contact ring at its trunk. On in the play look; `--no-basin-contact` |
| `--tree-variety` | (reserved: W1-VARIETY; parsed, carried to eo-props `arbor::variety` and as `VEG_TREE_VARIETY`, inert in the base) Free yaw for the street trees, a model-space mirror for the legacy forms (`eo_props::veg_instance`), the wider neighbour rule. On in the play look; `--no-tree-variety` |
| `--tree-taxa` | (reserved: W1-VARIETY; parsed, carried to `arbor::variety`, inert in the base) A surveyed tree routed to a hero species by its full taxon (`arbor::taxon_for`), not its genus alone. On in the play look; `--no-tree-taxa` |
| `--legacy-leaf-hue` | (reserved: W1-HUE; carried as eo-render's `VEG_LEGACY_LEAF_HUE`, which selects props_leaf_legacy.wgsl's `llh:on+` block; in the base that block holds the same chroma, so it is inert) The legacy leaves' `--crown-light` chroma moved toward the measured leaf albedo. On in the play look; `--no-legacy-leaf-hue` |
| `--veg-baseline` | Every AAA vegetation programme switch above off (with the play look too): the programme's frame cost is the difference against it (`VegSwitches::resolved`). Off by default |
| `--leaf-diag <mode>` | (with `--arbor --leaf-pbr`; a debug path, in no look) One term taken out of the arbor leaves (eo-render props_leaf_pbr.wgsl `ld:` blocks, compiled in only with a mode): 1 no cuticle reflection (the same light on a black leaf taken out), 2 no light through the leaf, 3 diffuse only, 4 a neutral grey leaf (albedo 0.08), 5 the card's flat colour (its layer's mean); 0 off |
| `--drip-grime` | The kit walls' rain-carried grime only where the water runs (eo-render facade.rs `drip_grime_from_args`, facade_age.wgsl `fa_weather`, `fa_kit` behind the generated `FP_DRIP_GRIME`; off by default and in no tier, on in the play look with the facades' defaults; it acts with `--facade-patina` and `--facade-weather`). The patina's grime field (two value noises stretched upright, about 1.1 x 6 m and 2 x 8 m, on the wall's 2.2 m warp, thresholded) drew meandering dark bands down every wall and pier with no source above them, like wood grain or marble, the same down every bay (a blind critic's defect on the Dolores Street tower, mirrored in the vans beside it). With the switch a kit wall whose run-off is drawn (`fw_apply`: the sill's ends and front edge, the sill's wash, the parapet's streaks and the coping's plumes) takes the field's mean instead (`FP_GRIME_MEAN` 0.451, sampled), so its mean tone is kept and its streaks are the ones that hang from a sill or the coping. `--no-drip-grime` restores the frame |
| `--lawn-pattern` | A park lawn's pattern as the city's parks are photographed (eo-render landmarks_surface.wgsl `nt_lawn_pattern`, with `--turf`; off by default, on in the play look; its code compiled out while off: the `// sf:TURF&LAWN_PATTERN` and `// sf:TURF&!LAWN_PATTERN` blocks, `sf_select`, so with it off the shader text is as before). The turf's own pattern (`--turf`) drew the mower's 1.6 m passes as an even 14 % square wave across every lawn in the city and its tones as thresholded value noise on the world's axes; blind critics read Dolores Park, the Presidio's lawns and the Sunset's medians as a striped, tiled carpet with hard-edged dry patches. With the switch the stripes are faint (at most 4.5 %, a sine across the pass), only where a pass is fresh (a 47 m field: most of a lawn faint or none), each pair of passes its own strength, their line wandering 0.8 m either way over 19 m; every tone rides a slow 14 m warp on lattices turned off the axes; the irrigation patches (38 and 14 m) swing half as much (7 %); clover lies in darker, bluer clumps a metre or two across; and the dry and worn patches (23 and 8.5 m) grade into the green over metres with a ragged 1.3 m foot (60 % straw at most). INFERRED sizes and strengths (`NT_LP_*`). `--no-lawn-pattern` restores the frame |
| `--lawn-tone` | A mown lawn's colour held to a turf canopy's (eo-render landmarks_surface.wgsl `nt_lawn_tone`, with `--turf`; off by default, on in the play look; its code compiled out while off: the `// sf:TURF&LAWN_TONE` blocks). Green turf reflects about 0.11 at its 550 nm peak (Trenholm, Carrow and Duncan 1999) and about 0.05 in the red and 0.04 in the blue where chlorophyll absorbs (INFERRED from the canopy's spectral shape): linear sRGB r/g 0.55, b/g 0.35. The tone reaching the turf ran grey (the scans' olive pull and the aerial survey's colour: at Dolores Park the lawn measured Oklab C 0.032 and linear b/g 0.62 in the frame against the photo's 0.069 and 0.36). Three quarters of a mown lawn's hue is the turf's, its luminance kept. `--no-lawn-tone` restores the frame |
| `--lawn-keep` | An irrigated mapped lawn keeps its tone where the aerial survey's image is not green turf (eo-render draw.wgsl, landmarks_surface.wgsl `nt_lawn_keep`, with `--turf`; off by default, on in the play look; its code compiled out while off: the `// sf:TURF&LAWN_KEEP` blocks). The aerial colour (`--no-aerial-ground`) is a summer image: a park lawn worn, covered in picnics or browned by the dry season reads cured or bare in it, and Dolores Park's lawn drew as a pale sandy patch where the photos of late May show it green. Where the terrain's own tone is a mapped lawn (ground_tone.rs keeps an irrigated one's tone on a slope with `--mown-grass`) the image's colour is taken only as far as it is green turf itself. `--no-lawn-keep` restores the frame |
| `--turf-sward`, `--no-turf-sward` | The mapped lawns as a mown sward (eo-render lawn_blades_sward.rs, lawn_blades_sward_cull.wgsl, lawn_blades_sward_draw.wgsl, turf_sward.wgsl, data/turf-presets.json; with `--turf`; on in play through the measured defaults, off in plain runs, in every tier and the play look, last flag wins; its shader code compiled out while off: turf_sward.wgsl is appended to no shader and the `// sf:TURF_SWARD` blocks of landmarks_surface.wgsl `nt_turf` and `nt_lawn_keep` keep today's text, and no chunk is built and no pass made). In place of the 4-blade tufts (`--no-lawn-blades`, never both): over the lawns eo-landmarks `tended_lawn_at` maps (OSM `landuse=grass`, gardens, tended parks such as Dolores; not the hills' green floor), clumps of up to 32 narrow blades (3.8 mm, 2,500 blades/m2 near: botany and the SFSU close-up) on a world-locked lattice, thinned by a stable per-blade rank with distance (survivors widened, coverage kept, never under a pixel) and faded into the ground's material by 21 m; lit as a canopy (the sun and sky through the leaves above, exp(-k L (1 - t)^2), Monsi and Saeki 1953, Campbell and Norman 1998; the shadow map at the blade; the green light through the leaf from the sun behind it, PR_LEAF_T_OVER_R; a GGX sheen) over a thatch floor at the canopy floor's light. One field (`ts_field`: cure, wear, clover, vigour) colours blades and ground alike: the aerial survey's dry and worn share as a mask, never its colour (`nt_lawn_keep`), and a worn band of shorter, sparser, straw blades along paths, kerbs and beds. On the mapped lawn the ground's turf optics lose the gold glow toward the sun and the blue shade tint (`ts_canopy_tint`). Reuse: the `ts_*` material, the presets (`irrigated-park`, `residential-lawn`, `dry-verge`, each value with its source) and the `LawnPatch` API (`GroundCover::upsert_lawn_patches` / `remove_lawn_patches`) serve any flat lawn (a 1:1 front yard), every caller inside a `// sf:TURF_SWARD` block (lawn_blades_sward.rs module doc). `--no-turf-sward` restores the frame |
| `--sward-light` / `--no-sward-light` | Off by default. With `--turf-sward`: the sun and the sky reach down each blade by the leaf area above the point (leaf area index 24 x mown height, FAO-56 Box 5; Campbell's leaf angles fitted to Brougham's 1958 ryegrass measure; Beer-Lambert), in place of the blade shader's hand-set root shading. Each term's mean over the blades seen is 1, and the blades, the ground between them and the lawn past them take one albedo and roughness, so the hand-over does not show. Live: `grass/canopy.lai_per_m`. The other lawns (`--clump-sward`, `--lawn-blades`) are not changed |
| `--one-lawn` / `--no-one-lawn` | On in play through the measured defaults, off in plain runs. With `--clump-sward`: the clump lawn and its ground are one canopy (eo-render `one_lawn.rs`, `one_lawn.wgsl`). Blades and ground take one albedo of the place, the measured turf colour with the straw share of the lawn's use (`eo-render/data/lawn-care.json`; the drawn lawn takes the `park` row), and soil shows only where the lawn field finds wear. The blades take sun and sky by the sward-light canopy model in place of the hand-set root shading (from 2 to 9 m the factors go to their mean, so the drawn stand holds the ground's mean), the light through the leaves goes to blades and ground alike, and the blades cast into no sun map (the model holds their own shade). Blades are mown to 5.1 cm (UC IPM, 2 in), wall feet keep their unmown height, and rosettes, clover and wall stalks their own colours; tufts a square metre thin as 1/d^2 past 5.5 m by a rank of their own over both of the cull's lattices, the survivors widened up to 3 px, and sink into the ground from 30 to 44 m. The blades take no screen-space contact shadow; the screen-space ambient occlusion still falls on them (not measured). Live, read at the eye: `grass/lawn.height_m`, `.cover`, `.dryness`. The surveyed cut's lawn (`--planet-turf` outside the city), the sward (`--turf-sward`) and the wild grassland are not changed |
| `--natural-grass` / `--no-natural-grass` | Off by default. Mapped lawns share patches of growth, mowing direction and wear across nearby blades and the ground beneath and beyond them. Works with `--turf-sward`. The switch enables the existing turf pass for standalone captures. |
| `--clump-sward` / `--no-clump-sward` | On by default in `--play` and `--play-look`; off on default `medium` and standalone captures without `--play-look` (last flag wins). Global multi-scale 4K clumped turf across every park lawn, Golden Gate Park's surveyed open lawn, Palace of Fine Arts lawns, residential rear yards (`yards.wgsl` class `1`), residential front lawns (`front_yard::Finish::Lawn`), and `:grass` / `:park` surfaces in `CITY_GENERAL` (`eo-render`: `clump_sward.wgsl`, `lawn_blades_clump_draw.wgsl`, `lawn_blades_cull.wgsl`, `draw.wgsl` `cs_apply_ground`, `cc0.wgsl` `cc0_clump_sward_tap` / `cc0_clump_sward_cover` / `cc0_clump_sward_apply`, `yards.wgsl`, plus harmonized tree/palm foliage calibration in `props_draw.wgsl`, `props_leaf_pbr.wgsl`, `hlod_trees.wgsl`, and `tree_impostors.wgsl`; `eo-app`: `cc0_runtime::clump_sward_uv4k_specs`; `eo-landmarks`: `park_verge_life::set_turf_sward` unless `--no-sward-park-map`). Cooks and binds three SHA-256-verified 4K (`4096x4096`) seamless ground PBR sets from `public/assets/ground/clump-sward/` (`clump-sward-lush`, `clump-sward-worn`, and `clump-sward-mulch`, built by `scripts/assets/build_clump_sward_pbr4k.py`) into the shared opt-in BC7/BC5 UV4K arrays (respects `--no-cc0-4k` / `--cc0-res 2048`) AND binds the resident albedo/RHM arrays directly into `lawn_blades_cull.wgsl` (`--clump-sward` only) for 4-substrate 1:1 PBR-to-3D volumetization (`live` fine green tufts, `broadleaf` rounded 3-leaflet clover pads & serrated dandelion rosettes, `yellow` golden sun-cured dry grass tufts even inside worn patches, clean unobstructed `dirt` with sun-aligned clump cast shadows, and dark weathered bark mulch under tree canopies and drip-line shade turf). Includes view-angle-aware near-to-far exposure matching, footprint-filtered granular far-hillside micro-detail (`cs_far_turf_detail`), matched shaded canopy multi-scatter, weather-coupled traveling 2D wind gusts with arc-length-preserving blade bend and phase-locked hillside wave ripples (strictly frozen when `world_time_s == 0`), and live radial grass parting around nearby people and vehicles (`LbBendU`). Enables `NATURE_TURF` for standalone captures unless `--no-turf` or `--no-foliage-light` is passed. `--no-clump-sward` skips loading the three 4K sets, compiles all clump-sward shaders and extra cull bindings out, and restores the previous frame and shader text |
| `--natural-ground` | Unbuilt, unirrigated ground (the hills, coastal scrub, wild grassland, trails) drawn as a statistical canopy over its floor (eo-render terrain_cover.rs, terrain_cover.wgsl `ng_ground`, draw.wgsl's `// sf:NATURAL_GROUND+` hook; off by default in every run, tier and the play look; the last of it and `--no-natural-ground` wins). The class shares come from data: the aerial macro map's texel decoded against the cook's own class palette (the map's header), the vertex tone where it has none, the material patches' substrate and grass byte; the aerial is a mask, never an albedo, and colour comes from the class and the season (`look.tone2.w`, the one season curve). Annual grass is a sward of tufts over thatch, coastal scrub mounds and wood crowns stand over it (Li and Strahler's geometric-optical shares with the hotspot, resolved crowns where a pixel resolves them, their shadows along the sun), lit by the sun's share at the pixel; trails and slips keep their soil with a worn edge; the material patches' sward is not cut on 39-50 degree faces and the scrub share is no longer a flat dark paint under a leaf-litter scan. Mapped lawns and yards (their green tones), paving, bare fill and the second flora pass's coded ground are left alone. Off, terrain_cover.wgsl is not appended and the hook is compiled out: the shader text, the frame and its cost are as before; no texture, buffer, pass or vertex change either way |
| `--ground-contact-blend`, `--no-ground-contact-blend` | Where the scanned rock stands on soil or lawn, its foot takes the ground (eo-render ground_contact.rs, groundcover/rock_draw.wgsl's `// sf:GROUND_CONTACT+` block; off by default in every run, tier and the play look; the last of the pair wins). Each piece carries the drawn detail ground over its bounding square (a 7 x 7 grid; its scan's bed plane where there is none), its band and the mapped ground's tone: a 5 cm join in that tone, over it splashed soil (the Tamalpais series' A horizon; on a mapped green half way to its tone) with a ragged, speckled top thickest lowest, and a damp foot (Lekner and Dorf's wet ratio, half way) with a trace of algae. The band's height follows four photographs of the city's chert outcrops (Corona Heights, Glen Canyon): 12.5 cm on a 1 m rock to 40 cm on a 10 m face; the damp foot 0.6 of it. Shading only: no seat, vertex or street moves; a shore piece wet through keeps its wet look. Off, the block is compiled out and no buffer or binding is made: the shader text, the frame and its cost are as before |
| `--mown-grass` | The city's mapped grass as OSM tags it (eo-landmarks ground_cover.rs `mown_grass`, `GroundCover::meadow_at`; eo-app props/vegetation.rs `site`, ground_tone.rs; off by default, on in the play look). OSM's `landuse=grass` (1,662 of the greens in sf-lots-parks.json.gz, among them Dolores Park's lawns and the Sunset's and Dolores Street's medians) is mown, tended grass, but the planting rule lumped it with `landuse=meadow` and `natural=grassland` (tree class 7) and planted all of it as wild grassland: shrubs, coyote-brush mounds, straw meadow and cured seed stalks, cut off along the polygon's edge where the park's own ground between the polygons stayed lawn. With the switch only a meadow or grassland is wild by its tag; `landuse=grass` meets the park's own rules (too steep to mow, the Presidio's land cover, or cured and bare in the summer NAIP image: `wild_park`) or is a lawn; and on a slope a mapped lawn the image shows irrigated keeps its lawn tone (the city planting map over 12 m, `irrigated_at`), where the 16 m vegetation share the slope rule reads counted the paths through it as open ground and ran it to straw and scrub. No data file changes. `--no-mown-grass` restores the frame |
| `--tree-impostors` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. The distant trees as octahedral impostors of the near tier's own forms (eo-render `impostor_bake`, `tree_impostors`): each ez street species (which the park and measured trees draw as too) and, with `--arbor`, each arbor variant (6 x 16) baked from the props' far level (the ez distant form, each arbor variant's own far level: fewer, larger cards that keep a crown's cover) into a hemi-octahedral grid of 8 x 8 orthographic views (64 px a view for albedo and coverage, coverage-keeping levels that fill toward the crown's footprint from the second level on, as alpha-tested cards and a real crown read at a distance; 32 px for the view-frame normal, depth and leaf code with the normals' coherence; BC7 texture arrays, 4 and 3 levels; 0.41 MB a form, 44.7 MB for the 108 forms with arbor), on the CPU, deterministic, cached in `<cache>/props/impostors-<key>.bin` (the key covers the bake's code and constants, every form's mesh and the maps' provenance). A far tree draws one quad facing the eye; the three views nearest the eye's direction in the form's own frame, blended by their barycentric weights, each read after one parallax step through its depth, so a crown neither swims nor ghosts; the depth it writes is the blend's, so impostors sort and cut through the city; lit by the far layer's light with the stored normals (the key as the props' leaves take it on average: a texel's normals' incoherent share lit as leaves facing every way), a leaf's light through it as the leaf pipeline's, the arbor tint jitter. The street trees' props leave the camera where their mid level ends (200 m to the bounding sphere, props_lib2.rs `TREE_MID_END_M`: props_cull.wgsl `ti:` blocks, compiled only with the switch), fading out over the 24 m band before it as the impostor fades in with the complementary dither; their sun casters stay. Each far tree at the near tier's own place, size, yaw and tint once a tile holding it is planned (eo-app props.rs `far_patches`; a list tree the walk refused is hidden), estimated before (eo-props `Furniture::tree_estimate`). The impostors cast into the far sun map (tree_impostors_shadow.wgsl: the coverage of the views nearest the sun's direction; `--no-tree-impostor-shadow`: not). Needs BC7 (without it the cards draw). On in the play look, off in every other run and in no tier; `--no-tree-impostors` gives the far cards as before (the card and cull shaders' text then byte for byte as before) |
| `--grown-palms` / `--no-grown-palms` | On in play through the measured defaults, off in plain runs. Every palm grown by one grower from a record of its kind (eo-props `data/sf-palm-kinds-v1.json`: 11 kinds with their sources; a new kind is a new record, no code): frond count, length and curve, leaflets a side, their length, width and planes, the fan kinds' segments and hanging thatch, trunk thickness and scars, the boss and its cut leaf bases, fruit stalks on the female variants, and the variants' heights (at least four a kind). It stands where the palms stand today, turned as before and as tall as drawn before: the street list's palms and the park survey's (their kind from the DataSF species at that point), Dolores Park's palm specimens and the Embarcadero corridor's surveyed palms (planted by the props, their tree wells as before; a walk palm of the same list record, or at its point, is that tree). A Dolores row takes the species its palm record names (four are Chilean wine palms). Leaflets start on the frond's stem and fronds inside the trunk's boss, and in weather wind only a leaflet's free end flutters; the three levels carry the same leaf area and, seen from the side, cover within 10 % of the near level's (the same leaflets, fewer and wider): near to 30 m, middle to 130 m, far mesh beyond. The corridor's palms stay resident and are drawn at any distance, as the meshes they replace; with the tree impostors they get no far card. Other palms leave with their props tile (load 300 m, drop 360 m) and the far trees' cards take them as before; grown palms have no far picture of their own. Living leaves are leaf material (lit through as other leaves); the trunk takes the park palms' bark maps over relief geometry. A palm is solid as far as its trunk rises 2.2 m. Off: the library, the scene's buffers and the shaders' text as before |
| `--plant-pictures`, `--no-plant-pictures` | On in play through the measured defaults, off in plain runs, with `--tree-impostors`. A far picture for every plant of the props library that has none (eo-render `tree_impostors::plant_pictures`), chosen by size and never by name: its larger side still covers more than 8 px (one view at the bake's coarsest level) at 1080 lines where its mesh ends, its own draw distance. Same octahedral bake as the trees' (colour and coverage, normal, depth, leaf or bark; a leaf passes light by the form's transmission; no sun or sky baked), from the mesh on screen at that distance, baked on the library's build thread and cached in `<cache>/props/plant-pictures-<key>.bin`; 434,224 bytes a plant on the GPU. Each view is rescaled so its covered share is the mesh's, and a plant's pixel passes with the three views' weighted share. **Drawn today only for plants placed by hand** (the live editor's `plant/` objects): they hand over over the last 12 % of the draw distance, and placed street and survey trees hand over to the trees' own pictures instead of keeping their mesh to the horizon. Not yet: plants the city's tiles plant, the regional view (`--planet-trees`), and a cast shadow from a placed thing's picture. Live: `plant_pictures_draw` (0 or 1) puts the plants' pictures away. Off: the draw's shader text, buffers and the trees' cache as before. |
| `--park-tree-pictures`, `--no-park-tree-pictures` | On in play through the measured defaults, off in plain runs, with `--tree-impostors`. Past its mesh a hill, park or woodland tree (the lidar and measured-canopy trees, the groves, the mapped woods) draws as a picture of its own coastal model, at the near tier's place, turn and size, in place of a card drawn in the shader (eo-render `tree_impostors::park_pictures`). The 17 models join the trees' own set (`impostor_bake.rs` `Layout::coastal`), each baked from the level its mesh ends on, its species' leaf tint in the bake and the tree's own light in its record; no sun or sky baked. The picture fades in over the last 12 % of the coastal trees' draw distance (317 to 360 m), as the mesh fades out. Not covered: a tree's lean (up to a few pixels there), its ±6 % hue, Golden Gate Park's surveyed crowns (their own views) and palms. Off: the cards, the shader's text and the set as before. |
| `--tree-forms`, `--no-tree-forms` | On in play through the measured defaults, off in plain runs, with `--photoreal-trees --natural-leaves`. Each surveyed species in its own height, crown width and trunk, in one of several shapes for the common ones (381 shapes of 306 species; eo-props `survey_models::forms`, `data/survey-forms-v1.json.gz`, built by `scripts/vegetation/build-survey-forms.py`; sizes from the city's tree list, growth habits in `data/survey-forms-v1.habits.json`, whose outline values were set by eye). A placed tree takes the shape nearest its own size and is stretched by at most 1.25. Live: `plant/<species>`, `-2`, `-3` place a shape by hand. Off: one shape a species, stretched to the tree |
| `--measured-leaves`, `--no-measured-leaves` | On in play through the measured defaults, off in plain runs, with `--natural-leaves`. One leaf rule for every surveyed species at every level (eo-props `foliage/canopy/measured.rs`, table by `scripts/vegetation/build-measured-leaves.py`): a blade as long as the species' own (published for 95 of the 306 rows, the kind's guess for the other 211) and the leaf area measured on city trees of its kind (USDA Urban Tree Database RDS-2016-0005 where San Francisco has too few). Near leaf cards fold along their stem and turn. Off: the sprays of `--natural-leaves` |
| `--full-crowns`, `--no-full-crowns` | On in play through the measured defaults, off in plain runs, with `--measured-leaves`. Volume for every surveyed species (eo-props `foliage/canopy/ramify.rs`): each leafy shoot hangs on a limb or on another shoot (minimum spanning tree with a cost for the way back, Cuntz et al. 2010) instead of running straight to the nearest limb, so no fan of bare sticks leaves one point; the shoots that carry the most become limbs of the skeleton, welded by `--species-bark`; every limb is as thick as the shoots it carries ask (pipe model, solved to the listed trunk diameter); no crown holds less leaf than fills a side view as measured street trees do (McPherson et al. 2018). A street crown is as deep as it is wide up to the building wall it stands before; off, every tree of a street form is squeezed to the narrowest sidewalk's 2.45 m. Same models, draws and triangle caps. Off: straight twigs and the measured leaf area alone |
| `--species-bark`, `--no-species-bark` | On in play through the measured defaults, off in plain runs, with `--leaf-geometry`. The close level's wood as one swept surface a limb, welded to its parent with a fillet, flared to the ground (Raile 1982), in the scanned bark of the species' class (`public/assets/vegetation/bark/`, CC0 Poly Haven; eo-props `survey_models/stem.rs`). Middle and far levels keep the atlas bark |
| `--leaf-light`, `--no-leaf-light` | On in play through the measured defaults, off in plain runs, with `--natural-leaves`. The leaf of a surveyed street tree, or of a park, hill, forked or yard tree (props_lib2/woodland_light.rs), takes the sky and the ground it can see from its place in the crown (Beer-Lambert through the tree's own leaf area, one 8 x 8 x 8 table a tree, eo-props `crown_light.rs`) and a leaf's measured reflectance and transmittance. Where the screen's occlusion also darkens a leaf, the darker of the two is taken (leaf_light.wgsl `ll_beside`), so a crown's own leaves are not counted twice. Near levels and the far picture read the same table, so shade and colour do not change where one takes over. Not covered: `--arbor` and ez trees, the older street models (`TREE_BASE`), Golden Gate Park's surveyed crowns, the yards' conifer (its tip holds too many leaf cards, woodland_light.rs `NOT_COVERED`), the far cards (`hlod_trees.wgsl`; `--park-tree-pictures` replaces them for park and hill trees), light passed between crowns |
| Leaf card highlight (on in play through the measured defaults) | `--leaf-glint` (with `--leaf-light`): a printed leaf card's sun highlight is that of its many leaves, F(v·h) p(h) / (4 (G(l) n·v + G(v) n·l)) with a planophile leaf angle distribution p about the vertical, in place of a rough mirror lying in the card, which seen nearly edge-on was many times brighter than the leaf. The card returns about a quarter of the highlight energy it did. Drawn leaves, bark and the sky's reflection are untouched. `--no-leaf-glint` (default outside play). Lab toggle `leaf_glint`. |
| `--tree-screen-size`, `--no-tree-screen-size` | On in play through the measured defaults, off in plain runs, with `--tree-impostors`. A street tree changes level, and hands over to its far picture, by its size on the screen (eo-render `tree_size.wgsl`): where its bounding sphere covers as many pixels as one view of the picture holds at 1080 lines, never nearer than 45 m nor farther than 270 m. A long lens keeps the tree longer. Trees placed by hand keep their own levels. Off: one distance for all |
| `--full-far-crowns`, `--no-full-far-crowns` | On in play through the measured defaults, off in plain runs, with `--tree-impostors`. The outline of a far picture keeps the mean coverage of the three views it blends, in the camera and in the far shadow map, so distant crowns do not thin (eo-render `tree_impostors_common.wgsl` `ti_cover_pass`). The bake and its cache are the same either way |
| `--steady-far-trees`, `--no-steady-far-trees` | On in play through the measured defaults, off in plain runs. A list tree's look (street form, scale, height, yaw, survey row) comes from the tree alone, not from where the walk seats it, so the distant estimate is the tree its tile later plants and nothing swaps as the tile loads (eo-props `furniture::set_steady_far_trees`) |
| `--leaves-for-every-tree`, `--no-leaves-for-every-tree` | On in play through the measured defaults, off in plain runs, read at launch. The store of traced leaf cards takes every tree's near mesh first, then the far meshes a ray can meet, then the close ones, and a mesh without room is answered by the tree's next best one; before, some forty close meshes filled it and most trees stood in mirrors and leaf shadows as their stand-in (eo-render `rt_leaf::every_tree`) |
| `--pane-ray-on-line`, `--pane-leaves` (each with `--no-...`) | On in play through the measured defaults, off in plain runs, live in the lab as `pane_ray_on_line` and `pane_leaves`. What a see-through pane mirrors: a mirror ray that meets its window recess goes on along its own line instead of starting again 0.68 m out; and it meets the trees by their own leaves (needs `--glass-detail` and the traced leaf shadows, one more ray a pixel of such glass) (eo-render `pane_mirror`) |
| `--pane-hit-light`, `--no-pane-hit-light` | On in play through the measured defaults, off in plain runs, live in the lab as `pane_hit_light`; needs `--source-lighting`. What a pane mirrors is lit as the same surface is where the eye sees it: a see-through pane's hit takes the ambient volume and the sunlit ground's light at its own place instead of 0.72 of the open sky, and a facade window it meets mirrors its own street once (one ray and its sun more). With `--pane-leaves` a mirrored leaf is lit on both faces and through (LOPEX93 broadleaf ratios), its sun hidden by leaves and walls and not by its tree's closed stand-in; the opaque panes' pass gives a leaf the same light from the light cache (needs `--glass-detail`). Water, and trees without leaves of their own, keep the light they had. Not yet judged in the game, cost not measured (eo-render `pane_mirror`) |
| `--pane-hit-scan`, `--no-pane-hit-scan` | On in play through the measured defaults, off in plain runs, live in the lab as `pane_hit_scan`; see-through panes only. A building's wall or roof in the mirror wears the scan the eye sees on it, filtered to the ray's footprint, instead of the small baked layer under it. No ray more. A finish that has a worn state shows its first one, since a ray does not know which building it met. Not yet judged in the game, cost not measured (eo-render `pane_mirror`) |
| `--pane-past-stand-ins`, `--no-pane-past-stand-ins` | On by default with `--glass-detail`, live in the lab as `pane_past_stand_ins`; every pane, see-through or not. The mirror ray passes over the closed low stand-in of a tree whose own leaves it looks for. `--glass-detail` was meant to do so and did only together with `--photoreal`; without it the smooth lobes of the stand-in stood before the leaves as a flat grey tree. No ray more, though the leaf ray may reach further. Not yet judged in the game, cost not measured (eo-render `pane_mirror`, rt_scene.wgsl `rt_stands_in`) |
| Mirrored leaves in their crown (on with `--pane-leaves` and `--pane-hit-light`; lab toggle `pane_leaf_depth`) | `--no-pane-leaf-depth` / `--pane-leaf-depth` (eo-render `pane_mirror`): a leaf in a pane is as shaded as the same leaf in the street, by the light its own crown leaves it (the cards' baked tone) and by its height in the tree. Every mirrored leaf had one average share of the sky, so the inside of a mirrored tree was one flat tone. The tone rides in the 4 lowest bits of the traced cards' u and v, packed at the start. No ray, no texture, no cook. Not yet seen in the game |
| `--tree-shadow-detail`, `--no-tree-shadow-detail` | On in play through the measured defaults, off in plain runs, with `--tree-impostors`. Past 10 m a street tree casts into the two nearer sun cascades from its middle level instead of its coarsest (a dozen cards up to 3.4 m across, in cascades whose texels are 2 and 5 cm); traced leaf shadows follow. Live: lab toggle `tree_shadow_detail` (0 or 1). Costs shadow triangles on tree-lined streets, not measured in the game yet |
| `--caused-weeds`, `--no-caused-weeds` | On in play through the measured defaults, off in plain runs; goes with `--ground-plants`. Weeds stand only where the map gives a cause (kerb, wall, fence, tree well, slab joint, vacant land), in place of the random joint weeds (eo-props `ground_plants::placement`). Cover by position: Melander et al. 2009, Table 6 (five North European towns, used for San Francisco because no count was found there); vacant land uses the paper's industrial pavement mean, not a measurement. Species and weights by region in `urban_flora.rs`: a new city is a new row, a place with no row gets no weeds. Counted within 120 m: downtown 1,244 to 4,194 plants, Golden Gate Park 587 to 697, the Mission 3,401 to 7,082. Live: `weeds/joints.amount` |
| `--planted-areas`, `--no-planted-areas` | On in play through the measured defaults, off in plain runs; goes with `--ground-plants`. Ground plants inside outlines and along lines given as data: a yard, a verge, a roof bed, a joint, or ground kept bare (eo-props `ground_plants::areas`). Live: `planting.<id>` adds, changes and removes one, with undo |
| `--plane-crowns` / `--no-plane-crowns` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. With geometry impostors, use finer views for magnified California sycamore and London plane crowns when the adapter has space. This leaves their survey placements and close meshes alone. |
| `--tree-tone` / `--no-tree-tone` | Off by default. Apply a daylight luminance curve to lit tree foliage and wood, including far crowns and impostors. It holds middle grey, fades at dusk and leaves the camera settings alone. |
| `--street-tree-pack` / `--no-street-tree-pack` | Local play option. With survey trees and natural leaves, use the ZIP's branch and shoot layout for the exact Monterey cypress and lemon-scented gum records the game already accepts. The other two source forms stay in the nursery. Run `python3 ../scripts/vegetation/build-tree-collection.py <archive> <generator-checkout>` from native with NumPy to install the two checked packs under `external/tree-nursery/`. Requires the generator version pinned in [the survey notice](eo-props/data/survey-models-v1.json.NOTICE.txt). |
| `--tree-collection` / `--no-tree-collection` | Temporary in-game collection of 427 plant profiles, in catalogue order in two banks at the Polo Fields. The display requires the same compact packs and the play look. Run `./target/release/eo-app --play --street-tree-pack --tree-collection --spawn -6455.476,1098,3.14159265`. Add `--tree-nursery` to include the four full source models after the separate texture and mesh bake below. |
| `--tree-nursery` / `--no-tree-nursery` | Opt-in local model inspection at the centre of the Polo Fields. Four temporary specimens share the normal prop and botanical material passes. The display uses the full meshes within 160 m, adds no survey records and is off in ordinary play. From the repository root run Blender with `-b --factory-startup --python scripts/vegetation/photoreal-export.py -- --source-pack --addon /path/to/photoreal-trees-codex.zip --out tmp/nursery/export` then `python3 scripts/vegetation/bake-tree-nursery.py /path/to/photoreal-trees-codex.zip tmp/nursery/export` with NumPy and Pillow. The optional binaries stay under `external/tree-nursery`. |
| `--box-growth` / `--no-box-growth` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. Add to `--photoreal-trees --natural-leaves --leaf-geometry --botanical-box` for a curved Brisbane box stem, asymmetric shoots and softer leaf reflections. Add `--tree-impostors --photoreal-impostors --geometry-impostors` for the finer distant crown when supported. Disable growth alone to compare with the previous species mesh. |
| `--botanical-box` / `--no-botanical-box` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. With `--photoreal-trees --natural-leaves --leaf-geometry`, use the species-specific Brisbane box on confirmed Lophostemon confertus placements. A blade keeps its dimensions when the survey scales a crown to its site. Branch tips carry four or five folded leaves with a dark upper cuticle and a paler underside. Projection controls the detail levels. With `--tree-impostors --photoreal-impostors --geometry-impostors`, the matching distant bake hands over at 200–270 m from the bounds, depending on projected size. `--no-photoreal-trees-cache` bypasses the caches. Optional `EO_BOX_POSE=x,z` prints transforms within 20 m of a local map point for offline comparisons. |
| `--leaf-geometry` / `--no-leaf-geometry` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. Requires `--photoreal-trees --natural-leaves`. On the 306 survey models, the camera draws tapered twigs and individual folded blades out to 12 m from the padded tree bounds. The last 12% blends into the regular spray mesh. Sun shadows keep the cheaper caster. Adds about 389 MiB to the shared mesh buffers. `--no-photoreal-trees-cache` forces a rebuild. |
| `--leaf-shapes` / `--no-leaf-shapes` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. Needs `--photoreal-trees --natural-leaves --leaf-geometry`. Each close blade polygon of the 306 survey models (not the Brisbane box's own leaves under `--botanical-box`) becomes a canvas the draw shader cuts its species kind's leaves out of (eo-render props_leaf_shapes.wgsl): a short shoot of several leaves on a stem, or one palmate leaf for the planes, maples and sweetgums. Fifteen kinds in the survey atlas's order (eo-props `survey_models::leaf_shapes::SHAPES`: outline, teeth, veins, petiole, arrangement, from the floras' descriptions). A leaf has its own length, angle, tilt, tone, two faces (one alike all round for the needles and scale leaves) and veined transmission. Edges are dithered coverage for the temporal resolve. A blade is drawn at least 0.8 pixel wide; leaves sharing a pixel cover their union, and a partly covered pixel counts the polygon as two shoots deep, so needles and fine leaflets past a few metres read as foliage, not haze, while a leaf seen whole keeps its outline. No texture, vertex attribute, draw or pass is added. Every plain bud keeps its polygon, which takes its kind's width; a kind whose leaves cover less of the polygon sets 1.15 to 2.2 polygons a bud (`fill`), so the close crown keeps its mass. Off, the meshes and the shader text are as before. The 12 m hand-over to the spray mesh and the distant impostors are unchanged. `--no-photoreal-trees-cache` forces a rebuild. |
| `--leaf-relief` / `--no-leaf-relief` | On in play through the measured defaults, off in plain runs. Needs `--leaf-shapes`. A drawn leaf within a few metres gets, from its own coordinates and no texture: its cup and margin waves, its fold rounded into the midrib, midrib and side veins as ridges (sunk above, standing below) and a fine vein net in the normal; its kind's roughness for each face (eo-props `survey_models::leaf_relief::RELIEF`: bare faces within the range measured by Bousquet et al. 2005, hairy lower faces mixed towards 0.85, past it; where a kind stands in the range is inferred), in place of the plant cards' roughness floor, the backlit glare still held down; its own age, a share of yellow leaves (colour measured, ANGERS and LOPEX93) and of insect-marked ones (dead tissue's colour from the same sets), the kind's mean colour kept. What a pixel does not resolve goes into roughness; past a few pixels a leaf, or 10.5 m from the eye (before the close crown hands over at 12 m), the surface is as without the switch, so farther trees have no yellow or marked leaves of their own. Outline, depth, shadows, motion and rays are unchanged. |
| `--geometry-impostors` / `--no-geometry-impostors` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. With `--leaf-geometry` active and `--tree-impostors --photoreal-impostors`, bake 64 views with depth and normals per supported survey model from the close geometry. Each additional layer uses about 424 KiB including mips. The number of layers is capped by the device. Unavailable rows use the previous distant forms. `--no-photoreal-trees-cache` bypasses this bake cache too. |
| `--natural-leaves` / `--no-natural-leaves` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. With `--photoreal-trees`, draw curved sprays rooted on the retained branches and individual blades with a raised midrib on the closest level. The two coarser levels use fewer curved sprays. The survey model supplies species colour. A separate verified 2048 px atlas provides fifteen kinds of sprays and a blade surface. Stem radius and species influence bark tint. Branch height and tree size influence translucency and ageing. The atlas adds 21.3 MiB of RGBA8 GPU storage including mips. For other ez trees the paired sprays fork at the stem. Large prop libraries use a parallel prefix sum if workgroup storage permits. `--no-natural-leaves` restores the original geometry and offset path on the same build. |
| `--prop-room-light` / `--no-prop-room-light` | On in play through the measured defaults, off in plain runs. With `--interior-volumes`, plants and other props take the registered rooms' light as walls do (`InteriorVolume`: sky sealed by the room, open toward its portals, its bounce; the sun by the shadow maps unless the volume seals it). A room with no registered volume still lights a prop as out of doors. |
| `--photoreal-trees` / `--no-photoreal-trees` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. Draws compact Photoreal Trees meshes at accepted San Francisco street-tree placements. Requires one list ID, one matching survey record at the same decimetre coordinate and an identified tree species or cultivar compatible with the inventory. The 306 models use the generator's branch graph and sprig centres, with native bark, foliage, wind and three mesh levels (at most 2452, 420 and 80 triangles). Placements, yaw and height still come from the walk. Preserves pollards, palms, ambiguous sites, park trees and overlays on their existing paths. Suppresses 37 confirmed empty sites. Enables the two identified distant views below. `--no-photoreal-trees-cache` rebuilds the shared prop library. |
| `--photoreal-impostors` / `--no-photoreal-impostors` | On in `--play` and the play look (`--play-look` captures and benches too); off in other runs. With `--tree-impostors`, use the stored Monterey cypress and lemon-scented gum impostors only where the walk placed the corresponding species. Other distant trees keep their existing layers. A later `--no-photoreal-impostors` keeps just the generated meshes. |
| `--roof-bitumen`, `--no-roof-bitumen` | (CC0 set A) The kit's flat roofs (`asphalt-roof`) as Poly Haven's `bitumen` scan while the building's paint is fresh and its `tarred_gravel` once the paint has aged, by the per-building paint driver and threshold (eo-render cc0.rs `SET_A_ROOF_BITUMEN`, `kit_class`); a bitumen roof keeps the flat roofs' seams, mastic, ballast and ponding (cc0.wgsl `sf:ROOF_BITUMEN`). On in play through the measured defaults, off in plain runs in every run, `--play`, the play look and every tier; the last of it and its `--no-` form wins; off, the set is not loaded and the CC0 arrays, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: one more 2048 px layer in the material arrays (16.8 MB), no draw or pass |
| `--stucco-wear`, `--no-stucco-wear` | (CC0 set A) The kit's stucco (`painted-stucco`, `float-finish-stucco`, `scanned-painted-plaster`) on worn buildings as the luminance of Poly Haven's `plastered_wall_02` under the building's paint, by the per-building wear driver (eo-render cc0.rs `SET_A_STUCCO_WEAR`, `kit_class`); the worn plaster keeps the stucco's control joints and tooth and the roof caps' detail (cc0.wgsl `sf:STUCCO_WEAR`). Off by default in every run, `--play`, the play look and every tier; the last of it and its `--no-` form wins; off, the set is not loaded and the CC0 arrays, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: one more 2048 px layer (16.8 MB), no draw or pass |
| `--asphalt-cracks`, `--no-asphalt-cracks` | (CC0 set A) The carriageway's cracked patches (cc0.wgsl `cc0_street_asphalt`, within half the decals' reach) as Poly Haven's `asphalt_04` in place of `road_damaged` (eo-render cc0.rs `SET_A_ASPHALT_CRACKS`, `sf:ASPHALT_CRACKS`). On in `--play` and `--play-look` since the gated merge of 2026-11-30 (blind A/B against main in matched play-look captures: preferred 1, the same 2; eo-render cc0.rs `SET_A_PLAY_LOOK`), off in plain runs and every tier; the last of it and its `--no-` form wins; off, the set is not loaded and the CC0 arrays, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: one more 2048 px layer (16.8 MB), the same taps |
| `--leaf-litter`, `--no-leaf-litter` | (CC0 set A) The ground's understorey class (cc0.wgsl `cc0_ground_sets`: a dark green tone, the mapped woods' and scrub's ground2 `GROVE` tone, or the aerial survey's dark ground where its map is cooked) and the Golden Gate terrain's litter under the scrub (`gg3_terrain`) as Poly Haven's `forest_leaves_04` in place of `forest_floor` (eo-render cc0.rs `SET_A_LEAF_LITTER`, `sf:LEAF_LITTER`); the yards' beds keep theirs. On in `--play` and `--play-look` since the gated merge of 2026-11-30 (blind A/B against main in matched play-look captures: preferred 3, the same 1; eo-render cc0.rs `SET_A_PLAY_LOOK`), off in plain runs and every tier; the last of it and its `--no-` form wins; off, the set is not loaded and the CC0 arrays, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: one more 2048 px layer (16.8 MB), the same taps |
| `--trail-ground`, `--no-trail-ground` | (CC0 set A) The worn-dirt class's second set (cc0.wgsl `cc0_ground_sets`: a warm brown tone, the sand of bunkers, infields and sand areas, or the aerial survey's bare soil; the bare ground `--bare-ground` marks draws its own) as Poly Haven's `rocky_trail` in place of `gravel_floor_03` (eo-render cc0.rs `SET_A_TRAIL_GROUND`, `sf:TRAIL_GROUND`). Off by default in every run, `--play`, the play look and every tier; the last of it and its `--no-` form wins; off, the set is not loaded and the CC0 arrays, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: one more 2048 px layer (16.8 MB), the same taps |
| `--room-plaster`, `--no-room-plaster` | (CC0 set A) The painted walls and ceilings of walk-in rooms (`interior-smooth-plaster`, `--house-cycles-pbr`) as Poly Haven's `beige_wall_001`, a roller-painted wall 3.0 m across, in place of the outdoor `white_stucco` with its relief nearly off (eo-render cc0.rs `SET_A_ROOM_PLASTER`, `kit_class`). The colour stays the room's paint; the scan gives the stipple (relief 0.40 of the scan's; 0.3 to 0.6 fits the photographs it was set beside), its own fine tone and a roughness of 0.62 in place of 0.88, and the `--detail-layer` pits of stucco and concrete stay off it (cc0.wgsl `sf:DETAIL_LAYER&ROOM_PLASTER`). Any building's walk-in rooms take it, not one house. Made for `--indoor-finish`, which keeps joints, trim courses and ageing out of rooms. On in play through the measured defaults, off in plain runs in every run, `--play`, the play look and every tier; the last of it and its `--no-` form wins; read at start, not live; off, the set is not loaded and the CC0 arrays, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: one more 4096 px layer (67 MB with its three maps, or pages of the shared atlas with virtual textures), no draw, pass or tap |
| `--smooth-trim`, `--no-smooth-trim` | (CC0 set A) Painted trim (`painted-white`: door leaves, casings, sashes, sills, guards and rails; `cast-stone-trim`: ledges, garage and window heads, caps, front steps in a terrazzo finish; on every kit building, not on landmarks) as Poly Haven's `beige_wall_001`, the scanned smooth paint `--room-plaster` gives rooms, in place of the outdoor `white_stucco`. With the stucco set the trim also took what cc0.wgsl does to a stucco wall: a dark joint every 3.15 m, sand-float tooth, hairline cracks and a stone foot's patina; the ledges were drawn from a site-cast wall, with its scratches and pits. The colour and roughness stay the finish's own; the relief is 0.25 of the scan's, chosen by eye beside photographs of painted windows, not measured. On in play through the measured defaults, off in plain runs in every run, `--play`, the play look and every tier; the last of it and its `--no-` form wins; read at start, not live, and no kit tile changes. Off, the material table and the shader text are as before (eo-render `tests/cc0_set_a.rs`). On: the one 4096 px layer of `--room-plaster` (67 MB, or pages of the shared atlas with virtual textures), loaded once for both, no draw, pass or tap |
| `--rock-variety`, `--no-rock-variety` | (CC0 set A) Four more Poly Haven rock scans in the survey set's `S1` (`coast_rocks_03`, `coast_land_rocks_04`, `mountainside`, `coastal_cliff_04`; eo-landmarks `rocks::scan::EXTRA_KINDS`) after the seven: in the cliff band (`place::slopes`) and the hill outcrops (`hills::outcrops`) 40 % of the faces, cliffs and patches draw as the other scan of their kind (`scan::vary`), scaled by the ratio of the two scans' extents so they cover the same ground; the shore's intertidal and riprap pieces are unchanged. An extra scan missing leaves the seven. Off by default in every run, `--play`, the play look and every tier; the last of it and `--no-rock-variety` wins; off (or with `--no-scan-rocks`), the extra scans are not loaded and the library, every placement, the rock renderer's buffers and its shader text are as before (eo-render groundcover `rock.rs`: the per-scan tables widen to 16 only with more than eight scans). On: 4 more scans (their four levels, 20k to 300 triangles a piece), 179 MB more map arrays on the GPU, and 16 more indirect draws per view (11 x 4 levels in place of 7 x 4), the pieces' count unchanged |
| `--tree-individual`, `--no-tree-individual` | (On in play through the measured defaults, off in plain runs; with `--photoreal-trees`) No two street trees of a row alike: own crown width, height, form and (with `--leaf-light`) leaf tone, one in twelve small and thin; the Palace gallery screen becomes Monterey cypresses |
| `--tree-stature`, `--no-tree-stature` | (On in play through the measured defaults, off in plain runs; with `--photoreal-trees`) Street trees of one trunk diameter stand 0.78 to 1.2 times the estimated height, each with its own crown width |
| `--twig-groups`, `--no-twig-groups` | (On in play through the measured defaults, off in plain runs; eo-render `twig_groups.rs`) Near leaf cards of park, hill and street trees become twigs carrying four half-size cards, in place of `--leaf-size` where both are on. A card goes from 2 triangles to 12 (8 leaf, 4 wood) |
| `--leaf-size`, `--no-leaf-size` | (On in play through the measured defaults, off in plain runs; eo-render `leaf_size.rs`) Close up, park and hill trees' leaves are half as large: each big card is drawn as four. Four times the leaf triangles of the near mesh |
| `--crown-rim`, `--no-crown-rim` | (On in play through the measured defaults, off in plain runs; eo-render `crown_rim.rs`) Park and hill tree crowns open at their edges and in gaps between masses, by kind of tree |
| `--crown-form`, `--no-crown-form` | (On in play through the measured defaults, off in plain runs; with `--leaf-light`) A crown reads as masses of leaves: the sun side and top lit, the far side and underside not, and neighbouring clumps differ |
| `--crown-gaps`, `--no-crown-gaps` | (On in play through the measured defaults, off in plain runs; with `--leaf-light`) More sky light reaches the leaves inside a crown, so shaded crowns are less black |
| `--crown-shade`, `--no-crown-shade` | (On in play through the measured defaults, off in plain runs; with `--leaf-light`; lab toggle `crown_shade`) A crown against the sun is dark inside and lit at its rim, and the limbs in it stand in its shade |
| `--leaf-glow`, `--no-leaf-glow` | (On in play through the measured defaults, off in plain runs; with `--leaf-light`) Leaves between the eye and the sun are lit through, with yellow-green rims against a low sun |
| `--lamp-leaves`, `--no-lamp-leaves` | (On in play through the measured defaults, off in plain runs; with `--leaf-light`) A tree under a street lamp is mostly in its own shade and a dull leaf olive, not glowing bright green |
| `--scattered-undersides`, `--no-scattered-undersides` | (On in play through the measured defaults, off in plain runs; with `--leaf-pbr`) Rusty leaf undersides show here and there (about one place in five), not over whole cards |
| `--wild-slopes`, `--no-wild-slopes` | (On in play through the measured defaults, off in plain runs; eo-render `wild_slopes.rs`) From 60 m out, wild hills break into scrub, grass, soil and rock by slope and facing, with soft edges |
| `--bluff-relief`, `--no-bluff-relief` | (On in play through the measured defaults, off in plain runs; eo-render `bluff_relief.rs`; lab toggle `bluff_relief`) Steep wild slopes seen from 200 m to a kilometre have erosion gullies, sandy gully beds and bushes that take the sun from one side and cast shade. The outline against the sky is unchanged. Cost not measured |
| `--hill-relief`, `--no-hill-relief` | (Off in plain runs unless asked, also set by `--foliage-light`; on by default in `--play` and `--play-look`; eo-render `farshore.wgsl`) The far hills show gullies and spurs |
| `--headland-scrub`, `--no-headland-scrub` | (On in play through the measured defaults, off in plain runs; eo-landmarks `headland.rs`) Coastal headlands seen from far off, those across the strait included, keep clumps of scrub to about 800 m, broken soil and patches of rock on steep faces |
| `--bluff-plants`, `--no-bluff-plants` | (On in play through the measured defaults, off in plain runs; eo-landmarks `headland.rs`; with `--headland-scrub`) Headland bushes and rocks stand to about 1.5 km (else 825 m), and steep coast that no map classes gets them too. Cost not measured |
| `--bed-variety`, `--no-bed-variety` | (On in play through the measured defaults, off in plain runs; eo-props `bed_variety.rs`) Planted flower beds have gaps, mixed sizes, green among the bloom, patches of one colour and some brown heads |
| `--lawn-patches`, `--no-lawn-patches` | (On in play through the measured defaults, off in plain runs; with `--one-lawn`) Park lawns show faint mowing stripes, clover, dry patches and a worn path |
| `--park-soil-tone`, `--no-park-soil-tone` | (On in play through the measured defaults, off in plain runs; eo-render `park_soil_tone.rs`) Bare park ground that drew brick red is grey-brown with patches of green |
| `--ground-banks`, `--no-ground-banks` | (On in play through the measured defaults, off in plain runs; eo-street `ground.rs`) Where the street surface's open edge stands above what is beside it, a bank closes the gap so the camera does not see under the street |
| `--interior-light`, `--no-interior-light` | (On by default in play, its captures and `--bench`, not at `--quality low` or `medium`; eo-render `room_base.rs`; [adding an interior](../Docs/INTERIORS.md)) One light for every interior: the rooms take the stucco home's traced-light rules and lamps on the daylight's scale, and open houses without a fixed plan get rooms. Not yet seen in the game when committed |
| `--room-smooth`, `--no-room-smooth` | (On in play through the room base, off in plain runs; on with `--interior-light`; works on traced light) The room filter averages diffuse light on the same plane. At a viewport edge only visible samples count toward plane coverage. When a turn reveals a wall, the filter narrows across the clipped axis and limits the influence of older samples on the visible side. It keeps its full width along the edge. No extra rays or passes. |
| `--room-edge-light`, `--no-room-edge-light` | (On in play through the room base, off in plain runs; on with `--interior-light`; works on traced light) Thin things and edges in a room (chair rails, spindles, shelf edges) take traced light, not bright specks. Not yet seen in the game when committed |
| `--room-lamp-limit`, `--no-room-lamp-limit` | (On in play through the room base, off in plain runs; on with `--interior-light`; works on traced light) A lamp met by one ray no longer leaves a pale disc on the wall. Not yet seen in the game when committed |
| `--room-lamp-body`, `--no-room-lamp-body` | (On in play through the room base, off in plain runs, on with `--interior-light`; lab toggle `room_lamp_body`; works on traced light) A bulb, globe or lit strip that a lamp of the list stands for no longer leaves a round pale spot on the wall. The eye and mirrors see it as before. Cost not measured |
| `--room-cell-blend`, `--no-room-cell-blend` | (On in play through the room base, off in plain runs, on with `--interior-light`; lab toggle `room_cell_blend`; works on traced light) Light under a lamp or on the sun's patch in a room is smooth, not in blocks: small cells, read blended over frames. Frame cost not measured |
| `--room-local-exposure`, `--no-room-local-exposure` | (On in play through the room base, off in plain runs, on with `--interior-light`; lab toggle `room_local`; in `hyper_tonemap.wgsl`) In a room, very bright areas such as a window come down and very dark ones lift a little, toward what an eye sees; colours are kept. Cost not measured |
| `--ray-true-albedo`, `--no-ray-true-albedo` | (On in play through the room base, off in plain runs, on with `--interior-light`; lab toggle `ray_true_albedo`) Traced rays see a street in the colour it is drawn with, so a sunlit street no longer over-lights the ceilings and walls that look down on it. Not yet seen in the game when committed |
| `--room-cell-memory`, `--no-room-cell-memory` | (On in play through the room base, off in plain runs, on with `--interior-light`; works on `--room-bounce-mean`) A room's stored traced light takes up to 120 samples, one a frame, so it is steadier around small bright places. More rays in the first two seconds; cost not measured |
| `--room-sun-patch`, `--no-room-sun-patch` | (On in play through the room base, off in plain runs, on with `--interior-light`; works on `--bounce-by-ray`) A room's traced light looks for the sun's patch through the window, so walls lose soft stains. Up to four rays more a sample in a sunlit room; cost not measured. Not yet seen in the game when committed |
| `--cache DIR`, `--no-cache` | Cache folder, or cook everything fresh |
| `--no-street-world-cache` | Build the street world (eo-street `StreetWorld::from_plan`, about 9 s on the whole city) even when the cache holds it, and write it again. Without it a launch reads `<cache>/street-world/<key>.bin` (eo-street `world_cache`) when its key matches: a digest of the options, the street city and the plan, the terrain's heights and the building footprints by value, eo-street's switches, the data files the build reads at run time (the standards tables, the bike network, the street survey, the parking census, the car parks) and the code the build can run (eo-street, eo-data, eo-streetscape and the files they compile in), so a change elsewhere keeps the entry. A missing, corrupt or old-format entry is built again and written; the world read is the one the build makes, to the bit. `--no-cache` neither reads nor writes it |
| `--no-shop-light-cache` | Place the shop windows' and neon signs' lights afresh (`--shop-light`, `--neon-lights`; about a minute on 4 threads in the play look) instead of reading the placement from `<cache>/shop-lights/<key>.eosl` (eo-render `shop_light_cache.rs`), and write it there as a placement into an empty cache does. The key covers what the placement reads: the kit planner's inputs key (its sources and rules, the city files, the street world's sources and the switches that move its surface), the facade clutter level, the kit detail rule, the kit buildings' groups and bases, the level, the neon switch and the stage's own sources (shop_lights.rs, shop_light_cache.rs, eo-sky shops.rs); nothing else, so another feature's change keeps the entry. A missing, corrupt or older entry is placed again; the lights are the same either way |
| `--no-structures-cache` | Solve the structures and their street joins (eo-structures `build_joined`, stage A6: 55 s to about 3 min on the whole city in the play look, by the machine's load) even when the cache holds them, and write them again. Without it a launch reads `<cache>/structures/<key>.bin` (the structure world: chains, decks, sweeps, the clear index, tunnels, cuts, tile references) and the joined street beside it in `<cache>/structures/street-world/<key>.bin` (eo-street `world_cache`), when its key matches: a digest of the first street world's key (eo-street `world_cache::key`), the city's roads by value, the options, the ground scale, the toll-plaza and landing switches, every command-line switch and `EO_` variable that eo-structures, eo-landmarks or eo-data name (build.rs finds them; their values are in the key) and the code the solve can run (eo-structures, eo-landmarks with its tables, and eo-street's digest), so a change to any other feature keeps the entry. The meshes are still built per tile on asking. A missing, corrupt or old-format entry is solved again and written; what is read is what the solve made, to the bit. The dedicated server reads the same entries. `--no-cache` neither reads nor writes them |
| `--no-lawn-blades-cache` | Extract the lawn blades' park lawn chunks, hardscape masks and tree rings from the static scene (eo-render `LawnBladesData`, 3.2 to 4.6 s on the render thread in the play look) even when the cache holds them, and write them again. Without it the renderer reads `<cache>/lawn-blades/<key>.bin` (eo-render `lawn_blades::cache`) when its key matches: a digest of what the build reads of the static scene (the terrain chunks with their vertices, and the corners of the hardscape objects it rasterizes, not where they sit in the buffers), the ground cover as loaded, the lawn, vegetation and ground-scale switches, and the code the build can run (build.rs). A missing or corrupt entry is built again and written. `--no-cache` neither reads nor writes it |

### Wind in traced leaf shadows

Add `--rt-wind-leaf-shadows` to `--rt-shadows --rt-leaf-shadows` with prop
wind active. Up to eight eligible trees within 16 m can reuse the
uploaded prop pose in primary sun rays. Trees whose crowns or projected
shadows could enter the camera view get first choice of slots, ordered by
distance. The estimate uses the camera before temporal jitter. Traced
cards can use a coarser crown than the camera. Each slot accepts one alpha mask
and at most 8192 vertices and 4096 triangles. Larger and mixed crowns
keep their rest geometry. Posed figs have their own allocation.

`rendering.wind_leaf_shadows.scheduled` counts work submitted for the
frame. A slot whose transform or model changed before dispatch still
uses its rest shape. Check moving shadow edges at a fixed pose to verify
motion. `--no-rt-wind-leaf-shadows` restores rest cards without changing
the visible trees, secondary rays or mapped sun and lamp shadows.

For a single tree, set `EO_WIND_TREE_LIST_ID` to the zero-based native tree
list index. The `wind_inventory_high_street_selector` ignored test reports
the survey ID, placed position and model after the High street cook. The
same variable logs the selection when the game cooks the tile. These
coordinates can differ from the survey point.

Pass the resulting `x,z,tolerance_m,model,variant` selector in
`EO_RT_WIND_WITNESS` on both sides of a comparison. The offscreen
`rendering` report includes the prop wind clock and the last asynchronous
card probe under `wind_leaf_shadows.witness`. Match the current TLAS
frame and build, check the owner and compare multiple presentation
poses against the rest control. Preparation builds can reuse a frame
number. A verified card intersection checks the selected geometry and
mask sample. Inspect the resulting sun shadow separately.

With that selector, `EO_RT_WIND_SUN_WITNESS=1` also counts actual primary
sun rays blocked by this tree. Check the frame, revision, camera and TLAS
owner against the current presentation before reading `witness.primary_sun`.
This measures blocking before filtering and contact refinement. It does
not certify the final shadow on the ground. The counters add contention,
so leave them off for timing.

`EO_GROVE_FRAME_EVIDENCE=1` adds at most six submitted frames of grove,
caster and mapped sun history to the offscreen report.

### Rebuilding the surveyed tree forms

The game ships compact growth data. Rebuilding it requires a sibling checkout
of Photoreal Trees with `generate(..., structure_only=True)` and a Python
interpreter with NumPy. Run these commands in `native/`. The example uses
the same eligibility filter as the street walk.

```sh
cargo run --release -q -p eo-props --example survey_rows > target/survey-rows.json
cargo run --release -q -p eo-props --example survey_rows -- --vacant > target/survey-vacant.json
python3 ../scripts/vegetation/build-survey-models.py ../../photoreal-trees target/survey-rows.json target/survey-vacant.json
python3 ../scripts/vegetation/build-survey-foliage.py ../../photoreal-trees
python3 ../scripts/vegetation/bake-survey-sprays.py  # requires NumPy
cargo test --release -p eo-props --lib survey_models
cargo test --release -p eo-props --lib natural_leaves_
```

The cook pins the generator files, catalogue, placement list, survey and
compressed data in `eo-props/data/survey-models-v1.json.NOTICE.txt`.
The second script recovers shoot orientation, support and blade geometry
for each sampled centre, checking that the generated centres still match.
`eo-props/data/survey-foliage-v1.json.NOTICE.txt` pins that additional
payload and its source growth records. Both modes share the original
survey IDs and placement logic. The game checks the embedded data,
placement list and catalogue before use.
The species count measures eligible profiles. The street walk still decides
which trees stand in each tile.

### Canonical feature groups

Every major visual and world feature is organized into **26 canonical feature groups** matching the Settings menu in `eo-ui`. Each group has a `--<group>` enable switch and a `--no-<group>` kill switch that restores the previous output; interactive `--play` enables the full Metal-safe set by default while honoring every `--no-<group>` override.

| # | Tab | Canonical switch (`--<g>` / `--no-<g>`) | What it controls (and test/tier sub-switches) |
| --- | --- | --- | --- |
| 1 | Lighting & Sky | `--soft-shadows` / `--no-soft-shadows` | Physical sun penumbra (PCSS) and distant shadow refinements (pairs with `--shadow-slope-bias`, `--cascade-blend`, `--far-shadows [1\|2]`, `--no-contact-shadows`) |
| 2 | Lighting & Sky | `--screen-gi` / `--no-screen-gi` | Screen-space visibility-bitmask GI, sun bounce (`--sun-bounce-reach`), albedo multi-bounce AO, canyon occluder light, and painted sky dome environment (pairs with `--ambient-volume [1\|2]`, `--ground-bounce`, `--probe-grid [1\|2]`) |
| 3 | Lighting & Sky | `--volumetric-clouds` / `--no-volumetric-clouds` | Deep volumetric cloudscape raymarch, cloud shadows, and cloud depth haze (with default-on `--cloud-sculpt` / `--no-cloud-sculpt`) |
| 4 | Lighting & Sky | `--weather-fx` / `--no-weather-fx` | Physical raindrop splashes, standing puddles, weather-coupled foliage wind sway, and wet driving physics (shared with `eo-server`) |
| 5 | Lighting & Sky | `--wet-surfaces` / `--no-wet-surfaces` | Porosity rain darkening, carriageway rut ponding (`--wet-relief`), Hi-Z GGX screen reflections (`--screen-reflect`), probe sky fill (`--probe-sky`), wet rear-lamp streaks (`--lamp-streaks`), and explicit wetness override (`--wet [0..1]` / `--no-wet`) |
| 6 | Lighting & Sky | `--night-photometry` / `--no-night-photometry` | Photometric night scale, lamp ground bounce (`--lamp-bounce`), urban skyglow/stars (`--urban-sky`), open-plan office floors (`--office-floors`), room depth (`--room-depth`), lamp units (`--lamp-units`), district luminaires (`--luminaires`), decoupled rear-lamp lights (`--rear-lamps`), lit homes (`--lit-rooms`), wire lighting (`--wire-light`), and headlamp glare cut-off (pairs with `--shop-light [1\|2]`, `--neon-lights` / `--no-neon-lights`, `--vehicle-signal-lights` / `--no-vehicle-signal-lights`, `--light-shadows [N]`, `--light-shadow-moving`, `--headlight-shadows [N]`, `--lit-fog [1\|2]`) |
| 7 | Lighting & Sky | `--phys-sky` / `--no-phys-sky` | Physical coastal atmosphere, 12-band spectral sky LUTs (`--spectral-sky` / `--no-spectral-sky`), aerial-perspective LUT, and canyon sky visibility (pairs with `--no-sky`, `--no-cirrus`) |
| 8 | World & Streets | `--structures` / `--no-structures` | Grade-separated roads (`eo-structures`: freeways, ramps, road bridges, joined street legs, barrier luminaires). World switch: client and server must agree |
| 9 | World & Streets | `--tunnels` / `--no-tunnels` | Tunnel bores, approach cuts, portal headwalls, tiled vaults, and bore lighting (with `--structures`; world switch: client and server must agree; pairs with `--yerba-buena-section` and bridge/tunnel review switches) |
| 10 | World & Streets | `--bridge-detail` / `--no-bridge-detail` | Golden Gate and Bay Bridge architectural detail preview (pairs with highway/bridge review switches and `suspension::SWITCHES`) |
| 11 | World & Streets | `--aaa-buildings` / `--no-aaa-buildings` | AAA building and skyline shaders, facade glass/weather/patina/canyon reflections/window depth (pairs with `--kit-detail`, `--facade-clutter [1\|2]`, `--facade-glass`, `--skyline-{aerial,bounce,brdf,detail,field}`, `--no-shade-fill`, `--no-night-indigo`, `--no-leaf-tint`, `--no-leaf-sky-wrap`, `--building-clouds`) |
| 12 | World & Streets | `--street-pbr` / `--no-street-pbr` | Physically based street surface, distress cracks, polished aggregate glare, coarse stones, plaza setts, walk/kerb relief, matte wheel paths, and aged aggregate (pairs with `--road-wear`, `--pavement-age`, `--streetscape`, `--streetscape-look`, `--aged-signs`, `--structure-weather`, `--grime [1\|2]`, `--street-life [1\|2]`, `--no-cc0`) |
| 13 | World & Streets | `--street-survey` / `--no-street-survey` | Expands to the four surveyed street geometry switches: `--street-tapers`, `--bikeways`, `--survey-parking`, and `--midblock-crossings` (world switches shared with `eo-server`; pairs with `--no-pavement-repairs`, `--no-surveyed-junction`) |
| 14 | World & Streets | `--signals` / `--no-signals` | Modelled traffic signal heads, Caltrans mast-arm poles, arm name signs, push buttons, MSF60 cabinets, pull boxes, SFMTA sign models, signal light optics, and signal spill (pairs with `--signal-light`, `--pole-lamps`, `--surveyed-furniture`, `--stand-ins`, `--poster-hoardings`, `--no-props2`) |
| 15 | World & Streets | `--beaver-house [basic\|furnished\|photo\|fitted]` / `--no-beaver-house` | Walkable three-storey terrace house at 21 Beaver Street (`--house-*` build/baking stages, `--no-house-glazing`, `--no-interior-lighting`) |
| 16 | Nature & Yards | `--foliage-light` / `--no-foliage-light` | Subsurface leaf transmittance, temporal LOD fade, grass turf RPV, Canary Island palm detail/variety, hillside cover/relief, far crown light, far palms, prop far shadows, leaf shade, wet foliage, and calibrated lawn albedo |
| 17 | Nature & Yards | `--street-trees` / `--no-street-trees` | Expands to surveyed street tree placement, DBH allometry sizing, species forms, and SF Public Works basins (`--tree-keep`, `--tree-sizes`, `--tree-species`, `--tree-basins`, and in play `--inventory-trees`; opt-in `--species-table`, `--allometry-fix`, `--young-trees`, `--species-lod`, `--tree-walk-room`; `--no-street-trees` also turns `--inventory-trees` and `--tree-walk-room` off) |
| 18 | Nature & Yards | `--yard-detail` / `--no-yard-detail` | Measured rear-yard fences, ground classes, garden trees/shrubs, yard items, and wooden back stairs (requires `EO_PARCELS_DIR`) |
| 19 | Nature & Yards | `--water-detail` / `--no-water-detail` | Ocean cat's-paw wind texture, anisotropic cascade lean, and waterfront quay apron fill (`--water-wind-texture`, `--water-lean`, `--no-water-glint`, `--no-farshore`, `--no-floating-docks`) |
| 20 | Nature & Yards | `--underwater-habitats` / `--no-underwater-habitats` | Coastal and Bay seabed habitats, kelp reefs, rocky reef materials, Aquatic Park Cove beach/canopy/sediment/daylight/pile contact, Black Point intertidal rockweed, water optics, and dive exposure (pairs with `--dive-site`, `--start-underwater`; opt-in parts, off unless asked for: `--pier-piles`, `--kelp-variety`, `--fish-flight`, `--bed-ripples`, `--fish-life`, `--harbor-seals`) |
| 21 | Nature & Yards | `--landmark-access` / `--no-landmark-access` | Walkable landmark decks, observation towers, and lifts |
| 22 | Life & Camera | `--crowd` / `--no-crowd` | Place-and-hour crowd density, social groups, zebra crosswalks, shop window stops, staggered pairs, evening footfall, Fruin personal space, skin/cloth/hair shading, ground bounce, 13-capsule sky/lamp occlusion, steady heads, standing idle repertoire, and realistic character/NPC gait (`--people-gait`; pairs with `--no-rocketbox`, `--no-rocketbox-motions`) |
| 23 | Life & Camera | `--car-finish` / `--no-car-finish` | Vehicle clearcoat/glass/plate materials, body contact occlusion, far-light reflections, flake/grime/rain-bead finish, smoothed panels/badges, and street-class traffic density (pairs with `--car-detail [1\|2]`, `--car-door-animation`, `--contact-physics`, `--pedestrian-physics`, `--car-signals`, `--traffic-incidents`, `--traffic-emergencies`, `--injury-fx`, `--traffic-*`) |
| 24 | Life & Camera | `--cine-camera` / `--no-cine-camera` | Cinematic camera histogram meter, local exposure, open tone curve, grey-world white balance, weather halation, camera sharpen, aperture diffraction flare, unjittered temporal resolve, and daylight print toe (pairs with `--look default\|cinematic`, `--photo-finish [1\|2]`, `--camera-hue`, `--blender-camera`, `--no-photo-mode`, `--taa` / `--no-taa`, `--taa-polish` / `--no-taa-polish`, `--render-scale <0.5..1.0>` / `--taau` / `--no-taau`, `--rcas` / `--no-rcas`, `--auto-exposure-v2` / `--no-auto-exposure-v2`, `--dof` / `--no-dof`, `--motion-blur` / `--no-motion-blur`, `--bloom` / `--no-bloom`, `--bloom-karis` / `--no-bloom-karis`) |
| 25 | Experimental | `--rt-gi` / `--no-rt-gi`, `--rt-reflect` / `--no-rt-reflect`, `--rt-shadows` / `--no-rt-shadows`, `--path-trace` / `--no-path-trace`, `--restir-di` / `--no-restir-di` (`--megalights` / `--no-megalights`) | Inline ray-traced one-bounce diffuse GI, GGX reflections, primary hardware RT sun shadows, a multi-bounce SVGF-denoised diffuse path tracer that takes `--rt-gi`'s place when both are on, and ReSTIR DI / MegaLights stochastic many-light shadowing, over the full traced scene (Metal with `EXPERIMENTAL_RAY_QUERY` only; off in all presets) |
| 26 | Experimental | `--far-facades` / `--no-far-facades`, `--tree-crowns` / `--no-tree-crowns`, `--car-lamps` / `--no-car-lamps`, `--car-wet` / `--no-car-wet` | Experimental opt-in features kept off in all presets: HLOD far facades (Metal compiler caution on High/Hyper), distant tree crown hulls past 70 m (on in `--play` / `--play-look` since the blind review of 2026-12-05), and dynamic car lamps / wet reflection cuts (Apple Metal compiler caution with `--tunnels`) |

### Bench

| Switch | What |
| --- | --- |
| `--frames N`, `--warmup N` | Measured and warm-up frames per path (720 and 60) |
| `--segments a,b,...` | Which camera paths to run, for example `street_walk`, `elevated_sweep`, `city_overview`, `authored_street`, `kit_street`, `drive`, `turn_around`, `waterfront`, `bay`, `bay_dive`; with `--structures` and built decks also `freeway_drive` and `under_viaduct` |
| `--segments veg` | The seven vegetation paths of [the vegetation plan](../Docs/VEGETATION-PLAN.md) (section 8.2), each placed by latitude and longitude ([`bench/veg_bench.rs`](eo-app/src/bench/veg_bench.rs) says where and why; [`tools/check_veg_bench_paths.py`](tools/check_veg_bench_paths.py) checks every place fact against the repository's data); `veg` can be mixed with other names, or a path named alone. None of them runs by default or counts in `--check-budget`. Run them with `--play-look`: without it each path's description starts `NOT THE PLAY LOOK`, and the park's paths (`park_trail`, `lawn_walk`, `canopy_aerial`) start `PARK OFF` when Golden Gate Park is not drawn. `tree_street`: 150 m of Octavia Boulevard on its drawn sidewalk, from 35 m south of Page Street across Haight Street to 38 m short of Market Street (142 inventory trees within 20 m); `under_crown`: a 3 m circle under DataSF tree 13461, a 50 in London plane at Drumm and California, looking up; `park_trail`: Golden Gate Park's North Creek Trail, out and back; `forest_walk`: 150 m through Mount Sutro's forest (pending: the plan's 400 stems per hectare stand is not built, so it walks what is drawn there); `hill_scrub`: 150 m down Twin Peaks' mapped scrub; `lawn_walk`: 150 m west to east across the Polo Field; `canopy_aerial`: a 600 m ring 200 m over Golden Gate Park, looking at its middle |
| `--one-cascade C` | (bench only; refused with `--capture`, `--shots`, `--clip`, `--scene-cards`, `--scale-card`, `--capture-golden-gate-park`, `--check-budget`, `--check-max` and in play) every frame after the first refreshes sun cascade `C` (0, 1 or 2) and no other, camera jumps included, so a path's shadow cost is that one cascade's every frame. It is not a vegetation switch: every caster (buildings, cars, people, props and plants) draws into cascade `C` alone, and the other cascades keep the first frame's maps (their shadows go stale). Recorded as `settings.one_cascade` in the bench JSON. Without it the refresh rotates as before |
| `--capture` | Also write PNGs of each path to `bench-out/` |
| `--out DIR`, `--label NAME` | Output folder and run label |
| `--check-budget` | Exit 1 if a path's median frame reaches the budget (10 ms; the `--quality` tier's when one is given) |
| `--check-max` | Exit 1 if any path's median, p95 or worst frame reaches the budget |
| `--photo-bench` | Every path through photo mode at the depth of field's heaviest (f/1.4 focused at 0.5 m); writes `photo-cost-<label>.json` |
| `--worst-frames N` | How many of the worst frames to report |
| `--pace realtime\|60hz\|all-60hz\|none` | How the bench paces its frames |
| `--shots FILE.json --out DIR` | Offscreen stills instead of the timing: one PNG per shot of the file, and `DIR/<name>.json` beside it (below). A shot indoors takes `near` (m), and `"walker": 1.59, "open": ["front_door"]` for a person's eye in a walk-in house and what stands open (`bench/shots.rs`) |
| `--scene-cards --out DIR` | The eight scene cards of [the visual gate](../Docs/VISUAL_QUALITY_GATE.md) at the Ferry Building and The Embarcadero, 2560 x 1440 unless `--width`/`--height` are given (below) |
| `--clip FILE.json --out DIR` | Moving clips along camera paths: every frame drawn at 60 Hz of wall time, every `60 / fps`-th written as `DIR/<name>/NNNN.png` with `DIR/<name>.json`; each clip is `{"name", "seconds", "fps", "time_of_day", "fov", "keys": [{"t", "eye", "look_at"}]}` in game metres, with optional `"weather"` (a preset or `"schedule"`, clear without it) and `"world_time_s"` (the world clock at the first frame; it runs at 1 s a second, so a schedule's gusts move the sea as in play). `"near"` is the near plane (m; a shot takes it too), for a camera indoors. With `"walker": true` (or the eye's height, m) the eye is a person's on foot: walk-in houses open round them and the front door swings as they reach it, and `"moves": [{"at_s", "part", "open"}]` opens or shuts the nearest part of that id on the way; the front door, named as `front_door`, waits for its times instead (`bench/clip.rs`) |
| `--shots-only a,b` | Only the shots or cards whose name contains `a` or `b` |
| `--settle-timeout S` | The most a shot waits for streaming to settle (600 s) |
| `--no-settle-pace` | A settle (shots and bench paths) pumps every millisecond throughout, as before; by default it pumps once a frame (60 Hz) while only worker threads are left to wait on, and every millisecond while it has uploads, evictions or the ambient volume to land |
| `--card8-seconds S`, `--card8-fps N`, `--card8-speed M` | Card 8's length (30 s), frames written per second (10) and speed (the player's run, 5.6 m/s) |
| `--scale-card --out DIR` | The scale check card: six stills with the player at a garage door, a front door, on a stoop, beside a parked car, in the 21 Beaver Street bedroom and on the street in front of the garage door's stucco row, each size measured from the geometry and drawn as a ruler against its real target (below); `--shots-only f-street` takes one pose; it wins over `--scene-cards` |
| `--scale-card-at LAT,LON`, `--scale-card-tolerance F` | Where the scale card looks for its buildings and cars, nearest first (37.75245, -122.4959, the Sunset's 37th Avenue), and the pass band (0.03, 3 %) |
| `--scale-card-pin a=ID,b=ID,c=ID` | The building the scale card's garage, front-door and stoop poses try first (a record id from a card's manifest), so a run on another plan stands at the same doors |

The cost of a change comes from [`tools/bench_ab.py`](tools/bench_ab.py),
which runs the bench with and without it and compares the paths on a busy
machine:

```sh
python3 tools/bench_ab.py run --out bench-out/ab --rounds 2 \
  --base "./target/release/eo-app --bench --play-look --no-<feature>" \
  --new  "./target/release/eo-app --bench --play-look"
python3 tools/bench_ab.py compare --base A1.json A2.json --new B1.json B2.json --md
```

Per path it gives the GPU frame (the sum of `gpu_serial_ms`, each pass's
serial share), the fastest render-thread CPU frame (encode + submit, plus the
streaming pump), the pass that moved most, and a verdict against the spread
between runs of one side (never under 0.2 ms GPU and 0.35 ms CPU, the largest
same-build differences measured). Other work on the CPU leaves these numbers
alone; another process drawing on the GPU at the same time does not (1.1 to
1.9 ms added, 2026-12-08), so a run more than 0.5 ms above its side's lowest
is set aside and `run` repeats just those paths. `EO_RUN_WRAPPER` names a
command to start each run with, such as a local queue. A wrapper that hands
out the GPU sets `EO_GPU_GATE=<program>` (eo-render `gpu_turn.rs`): eo-app
runs `<program>` to take a turn on the GPU and `<program> --release` to hand
it back. A bench builds its world and renderer without a turn, takes one for
its first frame and first path, then releases it between paths while the next
path's CPU/streaming settle runs (`EO_GPU_GATE_HOLD_SETTLE=1` holds the gate
across inter-segment settles, as before) and takes a turn again for RT builds
and measured frames, so benches started together load and settle together, take
turns path by path and never draw at the same time (`load_ms.gpu_turn_wait` in
the JSON is the time it waited). Setting `EO_GPU_LOCK_FILE=<path>` (or
`EO_GPU_GATE_RW=1` alongside `EO_GPU_GATE`, deriving `<gate_dir>/.gpu-rw`)
adds a writer-priority POSIX `flock` readers-writer turn lock across `perf`
benches (exclusive) and `free`-class captures (`--shots`, `--capture-golden-gate-park`,
`EO_CAPTURE_POSES`) / GPU tests (shared, held only around GPU work so CPU world
loads overlap and `free` jobs stay concurrent with each other while yielding
briefly for active `perf` paths); when a GPU gate is active, `eo-app --bench`
also retries a single contended segment in-process (`EO_BENCH_IN_PROCESS_RETRY`)
before exiting. With a wrapper, `run` starts every run at once
(`--no-overlap`: one by one). `EO_BENCH_POSES` adds
held cameras at the poses of a `--shots` file as paths `pose-<name>`. Its
tests, and those of `tools/cargo_test_summary.py`:
`python3 -I -m unittest discover -s tools/tests`.

Neither needs `--bench`. Every world switch and kill switch applies, and
`--time-of-day` and `--weather` set the hour and weather of a shot that
does not give its own.

**San Francisco in widescreen.** From `native/` after a release build, run
[render_sf.py](tools/critic/render_sf.py) to render the
[city and neighborhood stills](tools/critic/cards/sf-cinematic.shots.json)
or the [moving cameras](tools/critic/cards/sf-cinematic.clips.json).
Use `details` for the 3840 × 1608 widescreen views.

```sh
python3 tools/critic/render_sf.py stills
python3 tools/critic/render_sf.py stills --out target/previous \
  --match target/sf-cinematic/stills/07-union.json -- --no-surveyed-frontages
python3 tools/critic/render_sf.py details
python3 tools/critic/render_sf.py motion
```

The `stills` cameras follow the street creator's sidewalk grade and use 2560 × 1072
frames. The `details` cameras use the play street layout with additional
surface weathering and indirect light. The moving cameras use fixed positions on the standard play streets
and write 1920 × 804 PNG sequences at 30 fps. All three request the shared 4K
materials. The outputs go to `target/sf-cinematic/{stills,details,motion}`.
Use `render_sf.py ... --dry-run` to see the full command. Pass game switches after `--`.
To compare sidewalk grades, `render_sf.py ... --match` takes one or more shot manifests.
It fixes the eye in game coordinates so a change in pavement height cannot
move the camera. Use a separate `--out` folder. To check the optics,
pass `--no-anamorphic --no-anamorphic-lens` in any mode.
The JSON beside each shot records the active lens and ray reflection path
under `optics`. A live lens may leave a frame without streaks when the
scene contains no bright source.

**Shots.** The file is a JSON array; each shot has a `name` (letters,
digits, `-`, `_`, `.`; it names the files) and one pose:

```json
[
  { "name": "transamerica_oblique",
    "geo": { "lat": 37.7952, "lon": -122.4028, "alt": 110, "range": 800, "heading": 30, "tilt": 75, "fov": 35 },
    "time_of_day": 13, "weather": "clear" },
  { "name": "embarcadero", "eye": [2830.9, 4.5, -2366.9], "yaw": 314, "pitch": -2, "fov": 52 },
  { "name": "salesforce", "eye": [2830.9, 4.5, -2366.9], "look_at": [2475.1, 160.0, -1627.9] }
]
```

- `geo` is the look-at pose of the common web-globe URL convention:
  (`lat`, `lon`, `alt`) is the target, `alt` in metres above mean sea level;
  the camera stands `range` metres from it; `heading` is the compass bearing
  the camera faces (0 north, 90 east); `tilt` is the angle from straight down
  (0 looks straight down, 90 at the horizon); `fov` is the vertical field of
  view in degrees. The camera is `target - range * forward` on the WGS84
  ellipsoid, `forward = (sin tilt sin heading, sin tilt cos heading, -cos tilt)`
  (east, north, up). The same keys at the top level of a shot are read as a
  `geo` pose too.
- `eye` with `yaw` and `pitch` (degrees; yaw 0 looks north, -z, and 90 east,
  +x; pitch up positive), or `eye` with `look_at`, are game metres (x east,
  y up, z south).
- `geo_eye` (`{"lat", "lon", "height_m", "heading", "pitch", "fov"}`) is a
  photographer's stand, as a reference photo's EXIF gives it: the eye
  `height_m` metres (times the people's scale) above the drawn street surface
  (or the ground off the streets), facing compass `heading`, `pitch` degrees up
  (default 0). The JSON records the drawn surface's height there.
- Optional: `fov` (degrees, default 52, the game camera's), `far` (metres;
  default `--far` if given, else 20000 m so a view across the city is not
  cut short), `time_of_day`, `weather` (`clear`, `overcast`, `fog`,
  `drizzle`, `rain`, `storm`), `what`, `photo`, `subject` (below), `person`
  (`{"feet": [x, y, z], "heading": degrees}`: the player's body standing
  there, the simulated people beside it hidden; `eo-landmarks`'
  `access_shots` example writes one such shot per landmark deck), and keys
  starting with `_` (comments).
- `photo` renders the shot through photo mode's pipeline: `focal_mm` (35 mm
  equivalent; it sets the field of view), `f_number` (none: everything
  sharp), `focus` (metres, `"look_at"` or `"subject"`), `grade` (`neutral`,
  `warm-film`, `cool`, `monochrome`), `strength` (0 to 2 of the grade),
  `filter` (monochrome's contrast filter: `none`, `yellow`, `deep-yellow`,
  the default, `orange`, `red`, `green`), `fade`, `ev`, `vignette` and
  `grain` (0 to 1), `letterbox` (an aspect), `frame_offset` (-1 to 1: the
  letterbox opening from the top to the bottom), `roll` (degrees), `blades`
  (0: a circle, else 3 to 16; default 9), `rounded` (default true), `cat_eye`
  (default true) and `peaking`. `subject` stands the player's
  body in the shot: `at` [x, z] game metres on the drawn street, `facing`
  (compass degrees; default toward the camera), `model` (an index into the
  people models), `walking`. Add `"lineup": 6` inside `subject` to centre
  the player and five pedestrians there. The count can be 1 to 12. The
  shot JSON records each model, clothing code and position for a row.
  With `--no-photo-mode` a shot keeps the lens's
  field of view and the subject and nothing else of photo mode.
  Any other key is an error.

Latitude, longitude and height go to game coordinates through
`eo_data::geo`: the city's projection (`sf-city.json` `meta`: centre and
metres per degree) times the ground-plan scale (below), and the height as
height above the surveyed ground kept over the drawn ground (the elevation
grid is NAVD88; mean sea level is game y -0.55; the drawn ground lifts
heights above mean sea level by the height scale, and buildings and
landmarks stand on it at their real size). Both the target and the camera
are converted and the game camera looks at the target, so the bearing is
kept and the tilt and distance change with the plan scale; the manifest
records both.

Before each PNG is written the hour and weather are set with the cloud and
water clocks held still, the traffic is rebuilt round the shot from the
simulation's seeded warm-up and stepped 2 s, streaming settles for that view
(the upload queue empty and every tile, model, far cell and prop the view
wants resident, up to `--settle-timeout`), and the temporal resolve is drawn
to convergence under the still camera (two frames one jitter cycle apart
under 0.5 RMS in 8-bit levels, or a difference that has stopped changing
over three comparisons: what is left changes every frame, such as the post
pass's display dither; 48 to 320 frames). `DIR/<name>.json` records
the input, the resolved eye and orientation in game coordinates (and the
eye's latitude, longitude and height), the commit the binary was built from
and the checkout's state, the full command line, the size, the hour, the
weather, every switch, the traffic, how the settle and the convergence went,
and notes (an eye inside a building or under the ground, a view against a
wall, a settle that timed out).

**Scene cards.** `--scene-cards` takes the gate's eight cards at the Ferry
Building / Embarcadero corridor, each placed from the data (the street
plan's runs and junctions by name, the shore field, the Ferry Building's
anchor): 1 Market Street's footway at noon; 2 the painted junction on The
Embarcadero where Market Street meets it, across the crosswalk; 3 California
Street among the towers at 18.5 h; 4 the Embarcadero promenade over the bay;
5 The Embarcadero by the Ferry Building in drizzle at 16 h; 6 card 1's
street at 21 h; 7 a third-person character standing, walking toward and
stopped at The Embarcadero's kerb (7a, 7b, 7c) with the on-foot camera rig;
8 the promenade south-east of the Ferry Building at the player's run,
rendered every frame at 60 Hz of wall time with streaming and traffic
running, written as `DIR/card8-traversal/0000.png`, ... and placed so a
128 m tile boundary is crossed halfway (the frames that cross it are in
`card8-traversal.json`). Each card's manifest is the shots manifest plus
the card's number, category and place, and `honoured: false` with the
reason when the run cannot give what the card needs (no people without the
optional people assets, so no pedestrians and no character; no traffic with
`--no-agents`).

```sh
EO_NATIVE_CACHE=... ./target/release/eo-app --shots views.json --out shots-out --width 1600 --height 900 --time-of-day 13 --weather clear
EO_NATIVE_CACHE=... ./target/release/eo-app --scene-cards --out cards-out
```

**Scale card.** `--scale-card` is the acceptance test for the 1:1 world:
six stills at 12.5 h in clear weather, 1920 x 1080 unless a size is given,
each with the player's body standing at a known spot: `a-garage-door`
beside the roller garage door of the stucco row nearest the anchor whose
front stands on flat ground; `b-front-door` beside the nearest home's front
door at grade that the camera sees; `c-stoop` on the top step of the nearest
Victorian stoop, at its door; `d-parked-car` on the footway beside the
nearest parked sedan, with a man beside her; `e-bedroom` in the 21 Beaver
Street house (`--beaver-house`, furnished) beside the bed, its doorway in
view; `f-street` the street in front of pose a's stucco row, looked along
from its centreline at a plain section of it: the station nearest the row's
front where both walks have no ramp across them, are as wide as the
street's minimum, end at their own back edge (the frontage paving, a bank,
the ground: not a wall standing in the walk) and stay the same 0.5 m either
way along the street, a facade on each side preferred; when the row's own
run of the street has none, the street's other runs within 150 m.
`--shots-only <pose>,...` takes some of the poses (pose a is still placed
when d or f is asked for). Each place is found from the data: the kit buildings
planned exactly as their tiles cook them (eo-kit `plan_building` on
eo-render's `kit_floor`), the parked cars the props place, the house's own
collision boxes, the street world's drawn layers.

What is judged, and against what:

- Heights from the geometry: the door leaf, the garage opening, the upper
  storey, the car's roof, the bed's top, the bedroom doorway. Targets: an
  entry leaf 2.03 m, a garage opening 2.13 m, a Sunset upper storey 2.67 m,
  a sedan's roof 1.45 m, a mattress top 0.60 m, an interior door 2.03 x
  0.81 m.
- The bed against a queen (1.52 x 2.03 m), the size the owner asked for;
  the nearest standard (the Beaver bed is a king) is recorded beside it.
  The bedroom door leaf fails when no door assembly stands in the doorway.
- Horizontal sizes the ground plan changes, against the records as
  surveyed, before the plan scales them: the stucco row's front against
  the same record's footprint (eo-data `City::load_at(.., 1.0)`); in
  `f-street` the street kerb to kerb against the street record's width
  (`street-city.json.gz` as the file carries it), each sidewalk (kerb face
  to the walk's back edge, where the frontage paving stands proud of it)
  against the record's sidewalk (or SF Better Streets' recommended width
  for its street type, through eo-data `standards.rs`, where it has none),
  the right of way (walk's back to walk's back) against the record's right
  of way (its width plus its sidewalks where it carries none), and facade to
  facade against the surveyed footprints along the surveyed centreline's
  normal at the same place (the right of way plus the surveyed facades'
  setbacks), judged only where a facade stands on each side (not where one
  side is open ground, as the Sunset Boulevard greenbelt across 37th Avenue
  is). A `--ground-scale 1.25` run fails all of these.
- Each person from the frame: after each still the frame is drawn twice
  more with its depth kept, with the people and without them, and the
  difference is the drawn bodies. Her height is her crown over the drawn
  ground round her soles (a woman 1.64 m, a man 1.78 m in shoes), and her
  soles must be on that ground within 3 cm: floating, sunk (the drawn
  ground over her soles) or hidden fails. The model's own height (bind
  pose times drawn scale) is recorded beside it, not judged.
- What is in view: the same depth says whether a measured thing is in the
  frame and not behind something nearer. A door is judged only when the
  camera sees its leaf (`UNSEEN` otherwise; pose b passes over a home
  whose door is not in view), and no ruler is drawn over anything out of
  view.

Beside each `DIR/<pose>.png` its manifest's `scale_card` entry lists every
size with its source, target, difference, share in view and PASS / FAIL
within the tolerance (INFO: recorded, not judged); `DIR/<pose>-ruler.png`
draws each size in view as a ruler projected through the shot's camera
with the real size ticked in yellow; `DIR/scale-card.json` sums them up and
`DIR/scale-card-sheet.png` sets the ruler frames side by side. The traffic,
the people and the parked cars (but the one measured) between the camera
and what it measures are left out of the frame. Each pose records its
camera in the frame of its subject (`camera_local`: a door's sill, the
car, the bed, the street's centreline); `--scale-card-match FILE` takes
every pose's camera from an earlier run's `scale-card.json` (the same lens
and pitch, at the same place relative to the subject), so a before/after
pair, or a run on the withdrawn wider plan (`--ground-scale 1.25` with
`--scale-card-pin` naming the first run's buildings), is camera-matched.

```sh
./target/release/eo-app --scale-card --play-look --out scale-card
./target/release/eo-app --scale-card --play-look --ground-scale 1.25 \
  --scale-card-pin a=sf-building-ds91422,b=sf-building-ds68108,c=sf-building-162470893 \
  --scale-card-match scale-card/scale-card.json --out scale-card-125
```

### Swim the Pacific and San Francisco Bay

See the [coast and Bay reference swims](../Docs/SF-OCEAN-PRODUCTION-PLAN.md) for three visual routes and their frame-time checks.

Start the single-player game at Aquatic Park:

```sh
./target/release/eo-app --play --dive-site bay
```

Other starts are `black-point`, `pacific` (Ocean Beach), `channel` (Golden Gate),
`east-bay`, `south-bay`, `shelf` and the Mile Rocks entries `reef` and `kelp`. In interactive `--play`, `--underwater-habitats` is enabled by default (pass `--no-underwater-habitats` to disable); in bench/capture modes pass `--underwater-habitats` (or `--dive-site`) to enable the coastal and Bay habitats, kelp reefs, Aquatic Park cove, Black Point intertidal rockweed, water optics and dive exposure. Swim with the movement keys and mouse, hold
Space to rise, C or Ctrl to descend, and Shift for a faster stroke. Shallow
water returns to walking. The dive uses the single-player fixed physics step.

Single-player `--play` and its scripted routes enable water physics by default.
Use `--no-water-physics` for the previous behavior. Individual switches can
override that choice. The last switch wins.

The marine simulation uses the existing 60 Hz player step. A 16 × 16 window
with 2 m cells follows the player in the water. Its overlap retains wake
momentum and suspended sediment as it moves. The ocean spectrum and tides
continue outside the window. These effects are on by default. Use
`--no-water-transport` to compare with the previous local physics.

- `--no-wave-depth` restores the single decay length for orbital motion.
  Normally the short chop dies out first and vertical motion stops at the bed.
- `--no-wave-action` removes the tidal change in displacement and body forces,
  retaining the earlier shading of the tidal jet.
- `--no-wind-history` makes weather changes select the target spectrum
  immediately. Fixed sea presets always use their requested state.
- `--no-coastal-waves` removes local travel time, shoaling and the breaking
  height limit over the seabed.
- `--no-coastal-flow` removes wave drift, the alongshore current and undertow.
- `--no-wake-feedback` stops strokes, hulls and cars sending waves to other
  bodies. The separate rendering effects keep their own settings.
- `--no-sediment` disables transport and settling of suspended material and
  the effect of local turbulence on underwater visibility.

Wind adjustment times are compressed for play. Coastal propagation uses
the dominant wave band and a short ray through the local bed. Sediment
values describe relative cloudiness. These approximations apply to the
ocean and Bay in local play. Inland water retains its own model.

- `--real-tide` makes the sea level follow the game's day and hour.
  Inland lakes retain their own levels. Use `--no-real-tide` to hold mean sea level.
- `--water-forces` gives boats and cars the same marine waves, surf and current
  as the swimmer. Boats sample six points and steer relative to the flow.
  Cars sample four corners, lose throttle when the intake is submerged and
  lose buoyancy as they flood. Use `--no-water-forces` for the previous rigid-body response.
- `--swim-motion` slows wading as the legs submerge. In deeper water each arm
  pull accelerates the body, which glides and slows when input stops. The
  avatar treads water at rest, turns to breathe in a surface crawl and keeps
  the recovering arm closer underwater. F5 switches to the swimmer's eye.
  The stroke cadence, water resistance and pose are approximations.

- `--swim-entry`: whether the body swims is kept from step to step with
  hysteresis (it starts swimming in still water deeper than 1.22 m, as before,
  and stands up where it is shallower than 1.05 m, so a wader at the
  threshold no longer flips between swimming and walking), a wader who starts
  swimming floats up to the surface (a body that starts deeper, as at a dive
  site, hangs where it is, as before), the walk's camera starts afresh at the
  feet when the body walks out (it held the place it walked in at), and the
  camera blends between the walk's and the swimmer's over 0.6 s instead of
  cutting.
- `--swim-waves`: the body floats on the drawn sea, the same deterministic CPU
  twin of the water's wave cascades the moored boats float on (eo-player
  `harbour::Sea`, eo-water `sea`), on the water's clock: at the surface its
  feet follow the drawn height under it less the float's draft as a damped
  spring (natural period 1.2 s, damping ratio 0.7: a prone swimmer's
  waterplane, INFERRED), it rides the drawn surface's horizontal displacement
  (an idle swimmer stays with its water), and its head pitches and rolls half
  the surface's slope (at most 8 degrees). Looking down past 10 degrees while
  swimming on dives; less keeps the body on the surface.
- `--swim-current`: the Golden Gate's tidal current carries the body (eo-water
  `current`): NOAA current station SFB1203's harmonic prediction on the game's
  clock (eo-water `climate::tidal_current`: on the game's default day +1.53 m/s
  at the flood's peak, -1.21 m/s at the ebb's; +1.68 and -1.74 m/s over the
  year) along the station's axis (72.8 degrees, the flood into the bay), where
  the water draws the current's jet (water.wgsl `w_tidal`'s mask, without its
  wandering edge), with Soulsby's 1/7 power law of a tidal current over the
  depth and, INFERRED, Manning's h^(2/3) under 10 m of water. Elsewhere the
  water is still. The ordinary stroke (1.35 m/s) makes way against a weak
  tide; against the peak flood only Shift's (2.3 m/s) does.
- `--swim-surge`: in a beach's breaking surf a body at the surface rides the
  drawn surf's height and is carried toward the beach by each broken wave's
  bore (eo-water `beach_surf`: the CPU twin of the water's analytic surf,
  water_surf.wgsl `surf_at` with the beach profiles' compression as the
  water draws it, the surf drawn at Ocean Beach and the bay's beaches; the
  water behind a bore of height H on depth d moves at
  c H / (d + H), c the bore's speed; the push decays over 1.5 s after the
  crest, INFERRED). Its timing is the drawn surf's; a wave's height may differ
  from the drawn one by up to a tenth (the shader's per-wave hash in f32 on
  the GPU). Where the measured bed's surf is drawn (with `EO_SURVEY_ROOT`) the
  twin gives none. The force uses the depth over the collision bed to
  decide whether a crest breaks. Waders feel a fraction of the push.
- `--swim-rocks`: the habitat's drawn stones (the seabed stones, reef blocks
  and outcrops, ledges and boulders that `ocean_life` places round the camera)
  are solid for a body in the water: those of the 6 m tiles within 14 m of it
  become static colliders, each an ellipsoid's hull round its stone's mesh
  bounds at the drawn place, scale and yaw (eo-render
  `ocean_life::stones`, eo-player `swim::SwimRocks`; INFERRED shape), so the
  swimmer slides round a boulder instead of swimming through it and the eye
  stays outside the stone. Stones under 0.25 m across are left out.

`--play --bench --segments swim_cove,swim_kelp,swim_surf,swim_channel,swim_reef`
(with `--dive-site` or `--underwater-habitats`) runs the scripted swims
(eo-app `play/swim_bench.rs`): walk in at Aquatic Park, dive, swim along the
bed, rise and walk out; hover, swim over the Mile Rocks reef and float; walk
out through Ocean Beach's surf and swim back in; float, cross and swim against
the tide in the Golden Gate; swim among the Mile Rocks outcrops a hand's
breadth over the bed. The same inputs every run (lockstep collision
streaming, the world clock held while the route settles), the player's
camera; `--capture --capture-every N` writes every N-th frame
(`<out>/<route>/NNNNN.png`) and every route writes a per-step log
(`<out>/<route>.swim.json`: the mode, the feet, the eye, the water read, the
eye's and the body's clearance from the drawn stones, the step's time); with
`--no-render` the routes float on the sea the water would draw, on the CPU.
The route report in `play.json` records the seven transport switches, the
number of steps with a local water grid and the setup time. For rendered
swims, `--check-max` requires a complete set of GPU timestamps and checks
the CPU and GPU sum for every frame after warmup. The budget section
includes the full run as well as the measured frames. A CPU-only route
reports no GPU budget verdict.

The terrain uses the city's NOAA CUDEM soundings and NOAA ETOPO 2022 regional
relief. Small-scale ridges, rock shapes, patches of eelgrass, macroalgae, fish
schools and soft-bottom animals are procedural habitat suggestions. Outside
the city, the relief represents a grid roughly 400 m across. The habitat window
follows the diver. The start locations are bookmarks throughout the same sea.

Seven opt-in parts, each off unless its switch is given (`--no-<part>`
turns it back off), add to the habitats while they await review:

- `--pier-piles` (`--play-round3` turns it on in `--play` / `--play-look`): the piles under the piers within 2.2 km of the Ferry
  Building (eo-landmarks `waterfront::pier_piles`: the waterfront's edge rows
  and bents every 4.2 m under each deck) stand from the seabed to the deck,
  wherever the drawn bed lies under the sea, with the fouling zones of Pacific
  coast wharf piling against NOAA's tidal datums at San Francisco: pale
  barnacles from mean higher high water to mid-tide, a lumpy band of mussels
  to mean lower low water, sea lettuce and red algae at the lowest tides, and
  plumose anemones and sponges below. The deck takes the sun and most of the
  sky from the piles and the bed beneath it (eo-render `ocean_life::piles`).
- `--kelp-variety`: each kelp plant carries its own share of its mesh's
  blades, each blade its own length; crowns stand at their own heights below
  the canopy; stipes lean down the tidal current (eo-water `climate`, half the
  Gate's speed outside it) and crowns turn their blades down it. It acts on
  the older kelp forms only: with `--kelp-forest` they are not drawn and it
  changes nothing.
- `--kelp-forest`: a bull-kelp (Nereocystis luetkeana) forest on the exposed
  Pacific rock (Mile Rocks, Lands End) in place of the older kelp forms (the
  reef's kelp column and the four crowns): plants of one holdfast, one stipe
  widening to a single float and up to 48 strap blades to 4 m long (eo-render
  `ocean_life::kelp_forest`, the templates in `public/assets/ocean/kelp-forest.glb`
  built by `scripts/blender-ocean/build_kelp_forest.py`), on the bed or on the
  reef rocks' tops between 2 and 19 m, in clumps within patches about 26 m
  across with clearings between them: 2.7 plants per square metre in a bed's
  core, about 1.5 over the rocky bottom (a healthy late-summer bed, before the
  post-2014 decline; the sources are in `kelp_forest.rs`). Most stipes reach
  the canopy, where the slack stipe, the float and the blades lie 0.8 m under
  the mean surface (the habitat cannot follow the drawn waves; at the surface
  the clear day's swell would lift them into the air in its troughs; from
  above the surface the canopy is not drawn, as the water paints contact foam
  over anything within 2.5 m under it); some plants stand below it and some
  are juveniles.
  Each plant leans down the tidal current until its slack is spent and sways
  with the swell's surge (linear-wave orbital excursion at its depth, each
  plant on its own phase and lag, the mid-stipe lagging its top), its blades
  streaming down the flow from the float, from a holdfast that does not move;
  a blade or stipe within 0.7 m of the eye thins out. Plants carry on past the habitat's
  window to about 42 m in three templates by distance with dithered
  hand-overs, and the far ring's reef rocks stand beyond the window as cheap
  copies that fill in where the window's own rocks dissolve. The canopy's
  blade area goes into the kelp cover the water reads for the light under it
  (`ocean_life::canopy`). `--connect` accepts it.
- `--fish-flight`: schools keep their own pace and turning sense, and every
  fish gives way to the diver (the swimmer's body in play, the camera in the
  benches and captures) within about 2.6 m, a school splitting either side of
  the diver's path and closing behind; flatfish and sculpins dart off when
  nearly touched.
- `--bed-ripples`: the sediment's ripples take their length from the near-bed
  orbital diameter of the formative swell and bay sea (0.62 d0, up to 535
  median grain diameters; coarse shell-sand patches carry longer ripples),
  their crests turned by refraction toward the shore and their troughs darker
  with coarse lag, and fade where the waves no longer move the sand or wash
  it flat (eo-render `ocean_life::ripples`).
- `--fish-life`: the fish of a Northern California rocky reef and bull-kelp
  bed over the Pacific's reef, wherever a tile or its neighbours hold rock
  (eo-render `ocean_life::fish`, meshes in `public/assets/ocean/fish-life.glb`
  from `scripts/blender-ocean/build_fish_life.py`): blue rockfish (some groups
  mixed with black rockfish) in mid-water aggregations of 4 to 20 that hover
  or mill slowly over the reef, schools of the year's juvenile rockfish, kelp
  rockfish hovering beside the rock, gopher, black-and-yellow rockfish,
  painted greenling, lingcod and cabezon resting on it, striped seaperch, pile
  perch and kelp greenling foraging over it in loose groups that stop to pick
  at the rock; in the Bay a few pile perch and striped seaperch circle the
  piles (`--pier-piles`) and rocks. Densities follow Bodkin's 1986
  kelp-forest belt transects off central California (blue rockfish 15 per
  100 m^2, his giant-kelp mean; bottom fish 0.1 to 1.8 per 100 m^2, the larger
  of his two forests' means), gathered on the rock. Every fish swims on its
  own clock: a body wave about one length long whose tail-beat frequency
  follows its speed (Bainbridge 1958), glides, pectoral rowing for perch,
  heads that turn and wander within a school; resting fish twitch and turn now
  and then. The habitat's own fish (shiner perch, topsmelt, sculpins,
  sanddabs) keep their places and move onto the same swimming; its reef
  baitfish swim the smelt mesh. Fish fade out between 11 and 15 m, keep 0.9 m
  from the eye, and take `--fish-flight` as the habitat's fish do. Off: the
  habitat's fish as before.
- `--harbor-seals` (with `--fish-life`): now and then a harbor seal (Point
  Bonita Cove, across the Gate, is a haul-out) passes a diver at the Pacific
  sites: in each 150 s of the water's clock a pass with even odds, about one
  every five minutes (INFERRED), a 1.5-1.8 m seal at 1.3 m/s on a course
  across the diver's view 3-7 m away, beating its hind flippers side to side.
  Its course is laid where the diver is when it begins. Off: no seal.

Two more opt-in parts dress the rock and the bed (eo-render
`ocean_life::reef_life` and `reef_life.wgsl`; the meshes in
`public/assets/ocean/reef-life.glb`, built with its provenance by
`blender -b --python-exit-code 1 --python scripts/blender-ocean/export_reef_life.py`),
each off unless its switch is given (`--no-<part>` turns it back off):

- `--reef-life`: on the Pacific side the habitat's stones keep their places,
  sizes and collision but are drawn as Franciscan Complex rock families
  (jointed greenstone blocks, pillow basalt, bedded and tilted greywacke with
  recessed shale partings, ribbed chert, boulder piles, a slab over a hollow;
  each with a coarse level for the window's outer ring), fitted to the
  stone's footprint with its crown where the habitat's kelp and algae stand.
  Where the bottom is rocky reef, outcrops 1.4-3.8 m across are added (solid
  to `--swim-rocks` too) with cobble and broken-shell aprons at their feet.
  The rock is covered by facing, shelter and depth: crustose coralline over
  most faces, red algal turf and foliose reds on lit tops, strawberry anemone
  carpets and encrusting sponges on walls and under ledges, sand on flat tops
  and round the foot; urchin-barren patches (about a third) trade turf for
  grazed crust and many more purple urchins. On it, as instances on the
  surface sampled from each mesh: purple and red urchins (most in crevices),
  bat and ochre stars, plumose anemones on walls below 6 m, strawberry
  anemone clumps, sponge cushions, articulated coralline and red algal tufts,
  and the understory kelps Pterygophora and Laminaria on lit tops (densities
  from the north coast's surveys; see the module's comments). Small life
  draws within the inner 3 x 3 tiles and fades out by its size (polyp
  clumps, mussels and barnacles by 3.5 m, shells by 4.5 m, algal tufts by
  5 m, the rest by 6 m; past that the vertex shader drops it), urchins hand
  over to a coarse level at 2.5 m, and a rock draws its coarse level when its
  nearest edge is over 10 m from the window's centre.
- `--bay-bed-life`: in the Bay the same stones carry acorn barnacles, bay
  mussels near the surface and silt on their upper faces, and shell and the
  odd cobble lie on the bed near the shore, within the murk's metre or so.

Run `./target/release/eo-app --play --dive-site kelp` to enter the
Pacific kelp habitat. The additional rock outcrops, colonies and schooling fish
use the licensed procedural mesh generators credited in the third-party notices.
The kelp grows on the modeled hard bottom within the lit coastal depth range.
These are habitat reconstructions. To rebuild the seven source forms and the
detailed coastal variants using the pinned sources and original plant models, run `node scripts/blender-ocean/cook-reef.mjs` at the repository root.

The marine library comes from the original Blender habitat study. Restore the
locked source with `npm run assets:pull -- ocean/sf-habitats` at the repository
root, then rebuild the game mesh and its digest with the following command:

```sh
blender -b artifacts/ocean/sf-habitats.blend --python-exit-code 1 --python scripts/blender-ocean/export_habitat.py
```

### HDR output

The renderer meters and processes the scene in linear HDR. The standard
camera, Hyper camera and photo paths share one native AgX view. On an HDR
target the renderer uses the original exposed energy to extend highlights
above the AgX SDR base up to the calibrated peak. SDR keeps the usual
sRGB transfer and dither. Display settings do not change light intensities.

Choose **Settings → Display → HDR Output** in the title or pause menu.
New and existing profiles without a saved choice start in **Auto**.
Restart to change modes. Auto checks the screen at launch. **On**
requests a linear extended sRGB surface with 16-bit floating-point channels
even when the system cannot report the panel's potential. **Off** keeps
the original SDR surface. Play, the interface and multiplayer share the
saved choice. `--hdr` and `--no-hdr` override it for a single launch.
Unsupported formats or color spaces fall back to SDR.

The three HDR sliders take effect live. Set **Peak Brightness** to Auto
for the available range or cap highlights in multiples of SDR white.
**Paper White** controls ordinary white surfaces from 50% to 150% of
SDR white, capped at the current peak. **UI Brightness** sets the HUD
and menu white independently from 50% to 100% of SDR white.

The camera uses exposed scene light to distinguish bright reflections and
light sources even when their SDR values match. It checks the display's
current headroom four times per second. If the system reports no extra
range or gives no reading, the camera stays within SDR white. The HUD
and menus stay within that white level while highlights can exceed it.

Offscreen `--hdr` runs use a fixed peak of four times SDR white so results
do not depend on monitor settings. Stills from `--shots`, `--capture-ui`
and photo mode include a linear RGB `.pfm` next to the SDR preview PNG.
In that float map, 1.0 means SDR white. The PNG rolls luminance above 0.75 into
the top quarter of the SDR range and reduces saturation where needed
to fit those highlights into the preview.

For matched daylight, night and reflection stills, a tunnel exit and a
waterfront pan, follow the paired capture commands in
[`hdr_audit.py`](tools/critic/hdr_audit.py). Motion measurements identify
frames to inspect. Moving water, traffic and exposure changes can also
affect the numbers.

### Kill switches

* `EO_VEHICLE_GROUND_EVIDENCE=1` reports accepted CPU upload rows and
  wheel support estimates in offscreen vehicle observations. When driving,
  a single live frame request also checks the driver's exact upload slot,
  post-upload controller pose, cooked material ranges and selected headlamp
  map. This reads the local atlas after submission and can stall the frame.
  Keep it off for timings. Check the returned status and compare the actual
  image before drawing conclusions about visible materials or lamp coverage.
* `--play-prefetch-materials` is an optional loading mode for local
  `--play`. It defers player input and simulation while the shared upload
  queue fills kit maps, requested CC0 layers and any required pinned VT
  pages. During this wait each pump uses the configured upload budget up
  to 4 MiB. With `--no-view-detail`, the authored building workers start
  when play can consume their results. The window processes events
  between batches. Close it or press Escape to cancel. The normal
  `--no-play-prefetch-materials` path streams during play.
  Fine pages still need camera feedback. Inspect the VT registration and
  deferred sources for the actual catalog. A completed kit upload can
  include procedural cells if an authored façade atlas was unavailable.
  A missing requested CC0 layer, an incomplete turf set or an upload
  failure stops this opt-in launch. The material wait also fails after
  180 seconds without progress, 420 seconds in this phase or 540 seconds
  since native startup, whichever comes first. The startup log reports
  the elapsed material time.
  This mode excludes `--play --bench` and `--texture-stream`. On a
  supervised restart it places the saved on-foot player before the first
  camera update and honors a saved editor pause on editable hosts. A
  conflicting vehicle start or incomplete resume snapshot fails explicitly.
  The supervisor restores the other live settings after the game responds.

* `--virtual-texturing` opts into feedback-driven 4K CC0 pages for
  `WoodSiding009`, `WoodSiding011`, `brick_wall_006` and `yellow_bricks`.
  `--no-virtual-texturing` restores full layers (default). Requires the CC0
  pack, BC textures, writable fragment storage and room for one page and
  table after the kit upload reserve. At 2K or with `--texture-stream`
  the existing path takes precedence. Missing scans keep the kit fallback.
  The renderer shares one physical slice across the four scans and pins
  mips 5–10. A miss samples a resident ancestor. The page reader checks
  all three maps together before upload, using up to 1 MiB of the remaining
  frame budget. `--no-virtual-texturing-cache` rebuilds the page packs in
  `<cache>/cc0/vt`. Bench, shot and rendering status report
  `virtual_texturing` with sample counts, misses, residency and upload costs.
* `--virtual-texturing-city` extends `--virtual-texturing` to the base
  scans used only by the city material path. The three atlas layers cover
  27 scans, including asphalt, pavers, walls, roofs, grass and sand. The
  pool pins 162 coarse pages before admitting finer ones. Weighted feedback
  prioritizes frequent requests and protects the ancestors serving misses.
  Shared prop and character scans retain their original 4K layers.
  `--no-virtual-texturing-city`
  returns to the four facade scans. Both modes require `--virtual-texturing`.
* `--vt-expanded-sources` opts into a single page table for the active
  repeatable 4K scans with `--virtual-texturing --virtual-texturing-city`.
  These include shared prop and character scans, regional soil and gravel,
  and optional site scans when loaded. Authored UV4K layers keep their own
  storage. Four atlas slices reserve six coarse pages per scan. The
  shared path uses 2,500 slots at physical mip 0 and 576 more in the
  same slices at mip 1. Both store full 128 px tiles with 16 px borders.
  Up to 48 reads can be pending. When the bulk queue is idle, filling
  empty or cold fine slots can use up to 3 MiB of the remaining upload
  budget and the unused queue time up to 1 ms. Pinning and replacement
  of hot pages keep the 1 MiB cap. The registration report lists admitted
  and deferred scans. Smaller device
  or per-frame upload limits can reduce the admitted set.
  `--no-vt-expanded-sources` restores the 27-scan city.
* `--vt-split-feedback` opts into a separate feedback draw for six early
  opaque city lists on the full-size Metal G-buffer path. It needs
  active `--virtual-texturing`, class and volume lists, single-sample depth
  and the ordinary compact occlusion path. The writer uses the original
  material and coverage tests before the color draw. Streets near volumes,
  late passes and glass drawn after water keep their original shaders.
  Reloaded, unsupported and unready paths use the original draw.
  `--no-vt-split-feedback` (default) restores the original VT path.
  The live `vt_split_feedback` counters distinguish a request from actual
  split submissions.
* `--lamp-pick-fresh`, `--lamp-shadow-history`, `--lamp-tube-shadows` (off;
  on in normal play, `eo-app/src/measured.rs`; each has a `--no-` form and a lab
  toggle of its name with underscores) work on the lamp shadows of `--restir-di --restir-split-direct`. The first takes each
  pixel's second lamp from blue noise stepped each frame and reuses no pick from
  neighbours or the last frame. The second (with the first) keeps a history of
  the share shadowed / unshadowed light, at most 16 frames, only the current one
  where a ray stops at a moving person or vehicle. The third steps the shadow
  ray along a tube lamp's length, for soft edges. Without them the pass's shaders
  are unchanged. Known gap: doors and gates move and are lit by these lamps, but
  only people, vehicles and posed figures shorten the history, so a swinging
  door's shadow trails.
* `--vt-visible-feedback` takes page requests from visible pixels only. With
  `--virtual-texturing` and a traced G-buffer, each opaque pixel writes one of
  its page lookups to an extra attachment and a compute pass adds them to the
  counters. The opaque shaders then write no buffer, so the GPU can skip
  surfaces behind the front one. The pick takes the pixel and the frame, so each
  of a pixel's first 64 lookups is picked once in every 64 frames. The cache
  ranks pages over the last eight frames and keeps a resident page for at least
  72 feedback frames, longer for one asked for rarely, 16 for one behind many
  pixels. With too few slots, pages a pixel asks for load first, and a parent
  that only stands in for missing pages, once it has given its slot to one of
  them, takes no slot from a page a pixel asks for, so a still view comes to
  rest. It replaces the split draw. Glass, cut-out leaves and views without
  the G-buffer still count in their shaders, as does a device with no room for
  the attachment. `--no-vt-visible-feedback` (default) restores those counters.
* `--local-ray-structures` builds each traced body, grove, moving leaf, street
  tile, building and room round a whole-metre origin near its centre, and the
  instance puts it back. Far from the map origin a dense mesh stored in world
  coordinates makes single rays take milliseconds, and a shop full of small
  goods more than doubles the frame. The vertex buffers stay in world space, so
  shading reads the same data. `--no-local-ray-structures` (default) builds
  them in world coordinates.
* `--refit-ray-bodies` keeps the box tree of a posed person, grove or moving
  leaf while its slot holds the same mesh and only moves the boxes. Every slot
  is built in full once every 64 updates and when its mesh changes. It is a
  Metal refit asked for through the vendored `wgpu-hal`.
  `--no-refit-ray-bodies` (default) builds every body every frame.
* `--order-ray-structures` (default) makes ray passes wait for the structure
  builds before them, and builds for the ray passes before them. Metal only
  tracks the scene's structure, not the bodies it points to, and rays that
  enter a body during a refit can hang the GPU. `--no-order-ray-structures`
  leaves the order open, and then no body is refitted.
* `--rays-in-turn` lets no two passes that trace rays run at the same time.
  Side by side they share the card's ray units badly: on an M5 Ultra two such
  passes took 2.4 to 3 times as long as one after the other. The picture is the
  same. `--no-rays-in-turn` (default) lets them overlap.
* `--parallel-ray-builds` lets the ray structures of people, cars and moving
  leaves be built or refitted side by side. They used to share one piece of
  scratch memory, which made each wait for the one before. The picture is the
  same. `--no-parallel-ray-builds` (default) keeps them one after the other.
* `--settled-uniforms` builds a second pipeline from each shader in use, on
  worker threads, with the settings that have held still written in as
  constants. The city, light and glass shaders carry hundreds of switches that
  stay the same for minutes, and Metal's compiler has to keep registers for
  every value they could take. A draw takes the second pipeline only while its
  uniform buffers hold exactly those values, so a changed setting acts from
  the next frame. Whole numbers go in after a second and a half, other values
  once they have not changed for 20 seconds since the start. It works in the
  vendored `wgpu-hal`. The vertex stages stay as they are, so the geometry is
  the same; colours can differ by the rounding of constant arithmetic.
  What the pipelines in use had built in is kept in
  `native/cache/settled-uniforms.txt`, and the next start builds those first.
  Deleting the file is safe: the values settle again as in a first run.
  `--no-settled-uniforms` (default) builds none.

* `--pcg-city-infill` adds upper-floor window bays to exposed blank
  secondary walls on eligible two- to eight-storey SF kit buildings.
  The planner checks neighbour clearance and retains the original floor
  stack, entrances, existing openings and kit materials. The launch
  switch selects a separate cook cache. `--no-pcg-city-infill` restores
  the standard kit. The regional cooker uses its own `neighborhood`
  argument.
* `--pcg-opening-trim` uses the building's floor heights and fitted
  windows to place narrow relief bands on nearby infill walls. It requires
  `--pcg-city-infill` and `--trim-sheets`. Painted windows, mismatched
  openings and distant envelopes retain the original wall treatment.
  If existing ledges or shop signs rule out all otherwise clear courses,
  only the generic middle bands are suppressed. The building probe reports
  eligible heights and the newly planned stamp separately from visibility.
  `--no-pcg-opening-trim` restores the previous courses and cook key.
* The offscreen `pcg_buildings` example can compare the regional PCG
  planner with the original SF planner. See its [example-specific
  command line](eo-render/examples/pcg_buildings.rs) and
  [the regional building fixture](#regional-building-fixture).

* `--sf-street-profiles` reads local survey cells. Build them once from the
  repository root with `python3 scripts/world-data/build-sf-street-profiles.py`
  (see the script’s help for cache controls). The local
  cache records source URLs, digests and attribution. Keep it local.
  `--no-sf-street-profiles` restores the original material selection (default).
  The 11 primary [SF street types](https://sfbetterstreets.org/design-guidelines/street-types/index.html)
  come from SFMTA's block layer. Special designations cover Park Presidio
  Boulevard, Fulton along Golden Gate Park, Octavia Boulevard, lower Market
  and the shared block of Linden. Other blocks can have further designations.
  Tagged roads and paths use the shared 4K CC0 sets for asphalt, concrete,
  concrete pavers, brick, setts, cobblestone, gravel, earth, sand and timber.
  The renderer uses each set's repeat scale and reads its albedo, tangent
  normal, occlusion and roughness together. The alternate real paving
  resolver also reads explicit OSM tags. Profiles request the play look's
  asphalt scan even outside play. Use `--no-asphalt-cracks` to unload it.
  Use `--no-cc0-4k` to compare the same materials at 2K. A street type or
  a generic "paved" tag does not imply a specific material. Without survey
  cells, the normal placement rules remain in effect.
* Combine `--sf-street-profiles --pavement-distress` to preview damage on
  qualifying near street spans. The offline join uses open 311 cases filed
  Jan 1 through Dec 14, 2026. Rebuilding reflects subsequent case closures.
  A generic pavement report on mapped asphalt can produce a **modeled**
  pothole. It does not verify a hole. Lifted and collapsed sidewalk reports
  produce opposite offsets. The dimensions are illustrative severity bands.
  Points outside the matching quad, ramps and unsupported geometry are skipped.
  No profile data means no cuts. The alternate streetscape mesh receives
  the surface tags only. The preview omits procedural gutter gaps and weeds.
* Alone, `--pavement-distress` cuts up to eight potholes and eight settled panels
  into each near street tile. The renderer and wheel suspension use the same
  triangles. Damage locations are procedural. The sidewalk uses one scoring
  grid over scanned concrete. `--crack-weeds` permits single plants in broken
  gutter seams and at wall feet. `--no-pavement-distress` restores the
  original geometry, shading and planting rules (default). The effect enables
  street PBR unless explicitly disabled. Keep `--street-pbr --crack-weeds`
  on both sides of a comparison.

The twelve light transport options are off in every preset. Try them together
with `./target/release/eo-app --play --light-transport` or compare any single
option with `--play-look --shots`. Switches apply in order. For example,
`--light-transport --no-contact-hardening` keeps the other eleven enabled.
`--no-light-transport` clears the group. The group leaves the choice of
render passes alone. The GI options need `--screen-gi` or `--global-gi`.
To isolate one option per view in a `--shots` file, add a field such as
`"transport_only": "gi-stability"` to that view. This filters the options
enabled on the command line. Run the same file with `--no-light-transport`
and `--light-transport` to get matched pairs. Each JSON sidecar lists the
active options under `light_transport`.

To compare the optimized implementation, keep the same lighting options on
both runs and toggle `--transport-fast` / `--no-transport-fast`. This switch
defaults off. It shares shading and GI filter work without changing the
render resolution, sample counts or pass selection. Shot sidecars record
the selection in `transport_fast`.

| Lighting option | Effect |
| --- | --- |
| `--conserve-energy` / `--no-conserve-energy` | Account for the light reflected at entry and exit from opaque diffuse surfaces. |
| `--integrated-skylight` / `--no-integrated-skylight` | Keep the clear sky’s horizontal irradiance when projecting to spherical harmonics. Integrate the overcast gradient on tilted surfaces. |
| `--directional-visibility` / `--no-directional-visibility` | Use the direction of local openings and the sky’s colour distribution in the ambient volume during physical daylight. |
| `--calibrate-reflectance` / `--no-calibrate-reflectance` | Roll off dark and bright diffuse pigments into the linear 0.03–0.85 range. |
| `--exposure-rolloff` / `--no-exposure-rolloff` | Protect broad highlights and map luminance with a hue-preserving shoulder in the cinematic camera with `--hyper-tonemap`. The one-camera meter keeps its own exposure. |
| `--gi-leak-guard` / `--no-gi-leak-guard` | Test two points between a surface and its screen-space light sample for intervening geometry. |
| `--virtual-shadow-maps` / `--no-virtual-shadow-maps` | Launch-only, off in every tier, on in play through the measured defaults. Single-sample readable depth and a shadow map of at least 2048 px enable up to eight pairs of near sun pages. Current opaque depth requests 6 m and 12 m pages for the next available frame. Cold, missed and unrefreshed pages retain cascades. By default a projected fig in the nearest sun cascade keeps the whole view on cascades. On macOS, agent, prop and groundcover-rock materials normally receive cascades to stay within the Metal shader compiler limit. They still cast into the pages sampled by city surfaces, including roads and buildings. The extra Depth16 layer costs 18 MiB at 3072 px. Local lamp and headlight maps stay independent. Primary traced sun visibility can replace raster visibility. Use `--no-rt-shadows` on both sides to isolate raster quality. The city cull accepts 512 commands per page. Overflow uses the cascade immediately. Bench timers are `vsm_requests`, `vsm_cull` and `vsm_depth`. |
| `--vsm-compact-receivers` / `--no-vsm-compact-receivers` | Launch-only. With `--virtual-shadow-maps`, eligible object shaders sample a single fine sun page, fading to cascades between 7 and 9 m. Missing pages keep the cascade. City surfaces still use both page levels. A possible projected fig draw reserves only the pages that overlap its swept shadow, including filter margins. These pages use the nearest cascade. An invalid projection falls back to cascades throughout the view. `--no-vsm-compact-receivers` restores the whole-view fallback for a projected fig. Portrait skin keeps its own cascade and optional inset shadow. Lamp and headlight projections remain separate from the sun atlas. |
| `--contact-hardening` / `--no-contact-hardening` | Resolve the solar disc from the nearest blocker, down to one bilinear comparison at contact. Requires `--soft-shadows`. |
| `--gi-color-bleed` / `--no-gi-color-bleed` | Use gathered light and local diffuse reflectance to estimate the colour of successive cavity bounces. |
| `--marine-scattering` / `--no-marine-scattering` | Mix aerosol and atmospheric scattering by optical depth and integrate the marine layer with `--marine-fog`. |
| `--reflection-response` / `--no-reflection-response` | Use a roughness-dependent reflection ray above the geometric horizon and integrated GGX weights on glass and opaque surfaces. |
| `--gi-stability` / `--no-gi-stability` | Reproject the actual half-resolution sample centres and reject history at depth discontinuities. |
| `--night-irradiance` / `--no-night-irradiance` | Use finite-area shop windows, lamp intensity and fog extinction for local illumination at night. |

Every visual feature has a `--no-<feature>` kill switch that restores the
previous output for A/B comparisons and fault isolation. Most visual and world
subsystems are toggled via the **26 canonical feature groups** above; the table
below summarizes the content, canonical-group, highway/bridge review, hardware,
online, and crate-level kill switches.

| Area | Switches |
| --- | --- |
| Display | `--no-hdr` restores the original SDR surface, camera output and capture format. |
| Live play editor and local socket | `--no-live-editor` overrides `EO_LIVE` and restores normal play |
| PBR lighting | `--pbr-lighting` / `--no-pbr-lighting` controls shared material lighting. Combine with `--advanced-pbr` for imported maps and optical factors. The preset requests foliage transmission, soft and contact shadows, material-aware ambient and specular occlusion, ground and lamp bounce, lit fog and sun shafts. Explicit effect opt-outs still apply. Add `--rt-shadows` for hardware sun shadows on ray-query adapters. The existing `--rt-gi --rt-emissive-bounce` path can replace the local emission approximation. |
| Local material lighting | The shared shader receives up to four nearby glass triangles and four emitter samples from static and streamed scene geometry. Tint uses material factors and slab absorption. This approximation covers the nearest filter, has no texture or moving-caster lookup, and does not test visibility between an emitter and a receiver. Its selection fades from 12 to 16 metres from the camera. Opaque shells retain their existing shadow rules. |
| Advanced PBR | `--advanced-pbr` enables `--gltf-materials`, `--pbr-specular-aa`, `--rough-diffuse` and `--ms-ggx`. `--no-advanced-pbr` resets the group. All tiers and play leave it off. Switches apply in command order. |
| Native material maps | `--gltf-materials` / `--no-gltf-materials` controls material import for the authored building and fleet paths. The shared cook reads base colour and alpha, metallic-roughness, normal, occlusion and emissive maps plus 16 extension slots. Colour is filtered in linear space. Use `TEXCOORD_0` or `TEXCOORD_1` per slot, including `KHR_texture_transform` overrides. `--no-pbr-maps` keeps the factors alone. `--pbr-maps` restores sampling. |
| Image sources | Embed PNG or baseline JPEG in a GLB buffer view or data URI. For a file beside a verified GLB, use a relative URI and put its SHA-256 hex digest in that image's `extras.sha256`. The file loader checks the pin again on cache hits. Network paths, symlinks and parent traversal are refused. Byte-only cooks require self-contained images. A custom loader with its own core atlas can use `cook_glb_extensions_only` to avoid applying it twice. |
| Texture storage | `--pbr-compression` uses BC7 on supported adapters with block-aligned atlas dimensions. `--no-pbr-compression` uses RGBA16F, also the automatic fallback. `--no-pbr-maps-cache` disables the cooked mip cache under `--cache`. `--no-cache` disables all cache I/O. |
| Material finishes | `--pbr-specular` uses IOR, colour and strength. `--pbr-anisotropy` stretches direct and environment highlights along the tangent, falling back to the vehicle axis on unparameterized metals. `--pbr-coat` supplies clearcoat and `--pbr-sheen` adds fabric sheen. `--pbr-specular-aa` filters highlights using geometric normal variance. Each has a `--no-` form. |
| Transmissive materials | `--pbr-transmission` / `--no-pbr-transmission` sends panes through the blend pass. Tint and thick-slab refraction use valid previous-frame colour and depth. Cuts and missing history fall back to scalar transmission. `--pbr-dispersion` separates RGB refraction for nonzero thickness and dispersion. `--pbr-iridescence` approximates thin films. `--pbr-diffuse-transmission` lights the rear face of thin layers. Each has a `--no-` form. |
| Scattering | `--pbr-subsurface` / `--no-pbr-subsurface` enables an approximate single-pass scattering response on transmissive materials. The draft `KHR_materials_scatter` fields are `scatterStrengthFactor`, `multiscatterColorFactor`, their textures and `scatterAnisotropy`. Use nonzero transmission and scatter strength. Solids also need volume attenuation to scatter light. |
| Surface scattering | `--rough-diffuse` / `--no-rough-diffuse` uses Oren–Nayar diffuse response for sunlight on opaque materials. `--ms-ggx` / `--no-ms-ggx` compensates GGX energy loss on rough surfaces. |
| Buffered cycle tracks | `--bike-separators` / `--no-bike-separators` (off by default). With `--streetscape --surveyed-frontages --bikeways`, add tubular markers and diagonal paint to surveyed Class IV buffers where the SFMTA network records posts. The survey identifies the barrier type. California MUTCD §§3I.02, 3B.16 and 9E.07 supply dimensions and spacing. The mesh follows the asphalt slope and leaves openings at mapped driveways and crossings. Ambiguous merged roads, tapers and compressed buffers are excluded. |
| Continuous finishes | `--continuous-surfaces` anchors curved plaster, metal, cast concrete and sloped cladding in world space. It keeps unpanelled precast free of artificial joints, closes seams on round props and pipes, and corrects normal mapping on mirrored or stretched UVs for buildings, props, people and vehicles. `--no-continuous-surfaces` restores the original meshes, projections and normals (default). |
| Coit Tower openings | `--coit-openings` follows the concrete facets with the gallery and lantern panels. `--no-coit-openings` retains the original panels (default). |
| City Hall entrance | `--civic-entrance` adds a photo-referenced east portico and stairs. `--no-civic-entrance` keeps the standard facade (default). |
| City Hall | `--dome-cladding` joins the gilded ribs and smooths the shell. `--no-dome-cladding` retains the standard model (default). |
| Cladding finish | `--cladding-finish` gives the grey sheet on the civic dome its own weathering and rain response, independent of gilding and of `--continuous-surfaces`. `--no-cladding-finish` restores the registry finish and generic wetting (default). `--no-cladding-flood` isolates the grey sheet by suppressing its projectors only. `--cladding-flood` keeps them on (default). For diagnostics, read the linear raster RGB in `--light-samples`. `EO_LOOK_DEBUG=19` reports metallic fraction, roughness and local emission luminance. Mode 20 gives direct diffuse, indirect diffuse and environment specular luminance. Mode 21 gives normal deviation, direct specular luminance and standing water weight. |
| Pedestrian clearance | `--crowd-walls` uses the closed ground wall of authored round pavilions for walker clearance with `--crowd`. It leaves paths, street geometry, doors and upper overhangs alone. `--no-crowd-walls` uses the survey polygon only (default). |
| Capture timing | `--sync-capture` waits for the existing simulation thread to publish each positive time step in `--shots` and `--clip` before submitting another. This avoids dropping warm-up steps when rendering faster than real time. It also sorts tied kit requests and evictions. The sidecar records resident kit and street packs, including decal ownership. Parallel workers can still finish in different orders. Use `--kit-threads 1` on both sides for a separate scheduling control. `--no-sync-capture` keeps normal asynchronous posting (default). This diagnostic is excluded from frame costs. |
| Tunnel approach curbs | `--no-tunnel-curb-alignment` restores the original unrounded approach cuts for comparison. By default the cuts share the street mesh precision so the vertical curb stays intact. |
| Lighting readback | `--light-samples` captures normalized UV patches through the ordinary render passes and records camera gain. Set `EO_LIGHT_SAMPLES` to a JSON file of up to 32 [u,v] pairs. Stills and clips carry a `light_samples` field. Play prints a sample once a second. A patch covers 31 × 31 raster pixels. A half-resolution pass samples 16 × 16 pixels around the corresponding UV, clipped inward at an edge. The `lighting_state` record contains the active camera, history, outdoor exposure prior, bore depth and lamp energy. `--no-tunnel-lamps` and `--no-tunnel-portal-sky` independently remove the bore luminaires and explicit portal daylight while preserving the exposure prior. `--stockton-side-lighting` places paired wall fixtures along the Stockton bore and divides each station’s modeled lamp weight between them. Mount height follows the existing wall and arch junction. `--no-stockton-side-lighting` restores the continuous crown luminaire. `--physical-portal-sky` uses the physical sky irradiance admitted through the modeled opening. `--no-physical-portal-sky` keeps the original hemisphere alone. `--tunnel-mouth-lighting` blends outdoor lighting into the road and paint at the entrance, weighting reflection and shadow corrections by the same fraction. The lining retains the aperture and lamp model. RGB is linear before display, and decoded from sRGB for the display patch. A missing target is omitted. Mapping stalls the GPU, so use `--no-light-samples` (default) for timing. |
| Reflection neighbors | `--lumen-reflection-hemisphere` rejects neighboring reflected contacts below the receiving surface in the opaque Lumen reflection resolve. Regional sea uses the local curved horizon. The central ray and the separate glass and city water paths are unchanged. `--no-lumen-reflection-hemisphere` restores the previous reconstruction. |
| Isolated GI receivers | `--lumen-isolated-gather` uses eight stratified proposals where the guarded screen-probe gather would trace one. It requires hardware ray queries, RT GI, screen probes and probe visibility, without path tracing. Valid black hits count toward the average. The extra proposals cost time at silhouettes and in detailed or occluded views. The option is on in play through the measured defaults, off in plain runs, including under `--lumen`. Use `--no-lumen-isolated-gather` for the original single proposal. |
| Traced shadow overlap | `--rt-map-hold` keeps the city sun map’s occlusion where two distinct samples of distant blockers overlap a nearby contact in the traced shadow filter. It restricts positive sun corrections there. Once the contact moves away, two current distant hits keep a previous contact distance from overriding the city map. When a near blocker returns, its actual hit takes precedence over a distant history sample. The contact ray, foliage coverage, and regional sun path stay intact. Requires `--rt-shadows`. On in play through the measured defaults, off in plain runs. `--no-rt-map-hold` restores the ordinary distance handoff. |
| Opaque person receivers | `--rt-people-receivers` draws eligible opaque people into the shared GI and reflection buffers with their current posed normals and material response. Requires the full split agent pipeline, physical materials, `--rt-gi`, `--rt-reflect`, ray queries, single sampling and no debug IDs or path tracing. Mixed or unrecognized command ranges, dedicated heroes, glass and tunnel bores retain their original paths. Passengers with an early cabin-lighting return keep that shading even if their depth draws early. A missing receiver keeps the full forward draw. `--no-rt-people-receivers` restores forward people (default). |
| Posed forward receivers | `--light-field-posed-receivers` additionally requires `--light-field-receivers` and the native field. When the traced skin shell lies just outside a raster garment, an outward hit within 12 mm along the ray and 6 mm along the winding normal must agree with a short camera ray on that same posed instance and plane. Only then is the rest of the visibility segment traced again, starting one representable step past the hit. Another blocker still counts. This geometric test cannot separate coincident triangles. On in play through the measured defaults, off in plain runs. `--no-light-field-posed-receivers` restores ordinary single-segment visibility. |
| Posed surface coverage | `--light-field-pose-coverage` distinguishes a measured, nearby inward obstruction from an unavailable probe on a continuous depth patch. Requires `--light-field-posed-receivers`. With at least two contributing corners it conditions the final forward blend on the remaining support, bounded to twice the original coverage per cascade. Ray visibility, cascade colors and contact shading stay separate. `--no-light-field-pose-coverage` restores the original blend (default). |
| Forward receiver experiments | `--light-field-receivers` offsets only the starting point of the visibility ray by 1 mm for the native radiance cache in the forward light field. `--lumen-motion-refresh` spends 64 of the 1,024 scheduled updates on the nearest cascade around the eye when motion requires revalidation. Motion rejection and scene resets still apply. Both default off. Use `--no-light-field-receivers` and `--no-lumen-motion-refresh` to restore the regular sampling and schedule. |
| Forward link history (opt-in) | `--light-field-link-history` keeps the light field feed's answers to "does this point see that probe" from one frame to the next, so a still view does not shoot the same rays again. Each frame one pixel in eight shoots all of its rays anew, in turn, so a moved door or car is seen within 8 frames; a reused answer was traced at most one full-resolution pixel from where it is used, so a moving camera traces more; static geometry the renderer reports as changed is seen at once, and a posed body's part in an answer is traced every frame. A door or lift is reported only when it first moves, so while it moves (and after it stops) this light can be up to 8 frames behind it, as it can behind cars, people and leaves. It needs the native radiance cache (`--lumen-radiance-cache`); the evidence recorder keeps it off. `--no-light-field-link-history` (default) shoots every ray every frame. |
| Dedicated close characters | `--hero-light-field-receivers` uses the previous producer's stamped coordinates and depth-tested contributors for hero skin, clothing and opaque eyes. It requires `--lf-phase-correct` and `--gi-visibility` in the native GI view. At close range it filters only supported neighbours around a valid centre. Depth agreement alone cannot prove actor identity. The transparent cornea, groom and scattering passes keep their own paths. `--no-hero-light-field-receivers` restores ordinary sampling (default). |
| Indirect light on near people | `--hero-bounce-light` reads the radiance cache at the feet, hip and head of each near person along six axes, once a frame, and the hero skin, hair, eyes, cloth, fur and strands take that in place of the rig's indirect (volume floor, sky, hemisphere, screen bounce) wherever a probe answers; the screen's ambient occlusion stays on it. Probes behind a wall do not count; people's own traced proxies are stepped past. It lacks the gather's own occlusion at contacts. The log reports the floor's remaining share. Needs `--lumen-radiance-cache`. `--no-hero-bounce-light` (default outside play) keeps the rig's indirect. Lab toggle `hero_bounce_light`. |
| Even light on near people | `--hero-bounce-even` (with `--hero-bounce-light` where it reads the hit cache's cells, `--one-light-cache` bit 8): each of the 64 rays brings no more than a ray of the gather does, the directions turn through 16 sets (1024 in all), the last 16 frames' answers stay with the person as they walk (what is shown goes a quarter of the way to their mean a frame), and a ray that leaves a room finds what the gather's rays find. No ray more; 0.6 MB of buffers. A change of light reaches a near person over about 20 frames. `--no-hero-bounce-even` (default outside play). Lab toggle `hero_bounce_even`. |
| Forward receiver phase | `--lf-phase-correct` aligns shared forward AO and indirect lighting with the top-left full-resolution pixel used by the previous half-resolution producer. It uses the active image extent stored with that camera, including odd sizes and resolution changes. It requires the light-field RT GI and radiance-cache configuration. It still corrects AO when the previous GI feed is unavailable. The option defaults off. `--no-lf-phase-correct` restores the previous interpolation. |
| Runtime indirect light | `--light-field` gives indirect light one runtime path with nothing baked per place. It needs ray queries and brings the traced gather (`--rt-gi`), the radiance cache with `--dynamic-lighting`'s light, `--rt-local-lights` and `--rt-refine`; each part's own `--no-` switch still wins. A ray that leaves the traced scene takes the sky's radiance along it, so in an alley or under a deck the sky arrives only through the openings the rays find, and the light bounces through the cache. Inside the traced fade the city's indirect light is the gathered light alone, with no screen occlusion or multi-bounce estimate on top. Props, people, leaves and water take the cache's light through the occlusion target: the screen's visibility times the cache's share of the open sky, with the cache's surplus as the bounce. It turns the ambient volume off (and with it `--ground-bounce`, the occluder light and `--sky-transport`'s volume terms) unless `--ambient-volume` is given. `EO_LIGHT_FIELD_FEED` (0 to 1) scales the forward feed for comparisons. With `--light-samples` and `EO_LIGHT_FIELD_EVIDENCE=1`, `EO_LIGHT_FIELD_PLAY_FRAMES=N` records up to 240 play frames outside fly, photo and pause views. Each record pairs the current light samples with the cache and forward feed produced for the following frame. The next sample can show the lighting outcome but does not establish a surface’s exact acceptance of a tap. This synchronous GPU readback is for diagnosis only. Leave it unset for timing. `--no-light-field` restores the play look's indirect light (default). |
| Dynamic indirect light | `--dynamic-lighting` uses the world-space irradiance cache on secondary opaque and glass reflection hits. It requests bounded probe updates, visibility for local lights, screen GI and hybrid reflections. Without ray queries the screen paths remain available. `--no-dynamic-lighting` (default) leaves individual options in control. |
| Virtual geometry | `--play`, `--play-look` and interactive `--connect` enable virtual geometry automatically. In other modes, `--virtual-geometry` enables it. The renderer refines the same opaque buildings and landmarks as `--cluster-geometry`. Up to four neighbouring clusters form a group and two groups can form a coarser root. The GPU refines above one projected pixel once the complete sibling page is resident. A miss keeps the parent visible. The GPU packs the visible ranges into one existing camera draw per parent. The 128 detail slots admit up to four 16 KiB pages per frame. `--no-cluster-cache` forces a rebuild. `--no-virtual-geometry` restores ordinary draws. Explicit `--cluster-geometry` selects the two-level path unless `--virtual-geometry` is explicitly enabled. |
| Shared geometry | With virtual geometry, `--shared-geometry` is on by default where the city index buffer fits one storage binding. The camera reuses the same city vertices and original triangles as shadows and reflections. Each full-detail triangle needs one source offset. Simplified triangles keep their own indices and can add hard-edge corners to a streamed building. The camera still needs an output index range. `--no-shared-geometry` restores independent vertex and index packets, also used on devices with smaller binding limits. `--cluster-view` reports the active mode, vertex and index uploads, assembly capacity and allocated GPU bytes. The renderer total already includes the geometry buffers. |
| Nanite static pages | `--nanite-pages` opts into virtual geometry and orders static shared refinement packets by mip level and alternating Morton order. Requires opaque geometry, shared indices and a single scene copy. Single-set glTF UV0 gradients can simplify within a chart. Split seams and UV pair references stay locked. Unsupported inputs and layouts that need extra pages keep the original layout. `--no-nanite-pages` restores ordinary page assignment (default). `--no-cluster-cache` forces a cold cook. See `--cluster-view` for placement and residency. |
| Nanite rigid LOD | `--nanite-lod` with `--nanite-pages` selects static detail using the projected LOD sphere and a one-pixel error budget. Requires an applied layout. Streamed kit geometry keeps its original test. `--no-nanite-lod` restores the projected box test (default). |
| Posed fig | `--fig-assembly` with photoreal trees enables the optional fig at DataSF TreeID 190157 in play and capture. The installed set must match `assets/fig-manifest.json`. `--no-fig-assembly` (default outside play) or missing assets retain the ordinary tree. With both `--nanite-pages` and `--nanite-lod`, a single shared scene can select posed triangles or 0.125 m bricks by projected size. Bricks require all pages and a matching owner and pose. Either Nanite kill switch restores the close assembly and ordinary distant model. The terminal fade and outer shadow cascades stay on the existing path. For file-based `--shots` with current brick views, `fig_assembly.brick_counters` records the camera and nearest sun cascade in that order. A cut of 2 with a positive `indirect` count identifies an issued point draw. Check `commands_valid` and `error` first. Above 8,192 combined candidates the shot skips the full sample check and retains the command receipt. A draw alone cannot establish visible coverage. |
| Fig surface normals | `--fig-visible-normals` opts into a visible normal sampled from the cooked distribution for camera brick hits on the paired fig. The renderer preserves the signed UV tangent and accounts for the site's nonuniform scale. `--no-fig-visible-normals` (default outside play) keeps the original mapped frame. Both settings use the same depth, motion, material assignments and shadow casters. |
| Posed fig rays | `--fig-trace` opts into tracing the full posed tree. Requires the paired fig, `--rt-scene-match` with its skin part, a traced pass and a supported hardware ray-query device. The optional pool needs 132,821,216 bytes including the ordinary reservations. A single ranked resident owner within 160 m can replace the original ray proxy once every joint group is ready. The traced triangles keep source face IDs even when the camera draws bricks. Ray shading interpolates vertex samples of the registered albedo and ORM maps. It does not reproduce pixel-level texture or normal filtering. `--no-fig-trace` (default outside play) retains the ordinary ray representation. |
| Clustered building geometry | `--cluster-geometry` selects opaque static buildings and landmark parts near the initial camera and up to 16 opaque near-kit buildings from resident tiles. Each tile offers up to four buildings, each with at most 128 clusters of up to 128 triangles. One new kit fallback can be pinned per frame. The shared detail pool accepts four 16 KiB pages per frame into 32 slots. Kit uploads append copies of coarse corners to preserve hard edges. Doors, split glass, Tier A and split materials keep their original draws, as do shadows and probes. `--cluster-view` records bake IDs, bank addresses, selected bounds and projected errors. `--no-cluster-cache` forces a fresh cook. `--no-cluster-geometry` disables the two-level path. Use `--no-virtual-geometry` to disable virtual geometry in play. |
| Daylight highlights | `--daylight-highlights` keeps the same highlight knee, target and expansion limit on clear, shade-dominated views as on bright views. It applies to the photographic camera path only. `--no-daylight-highlights` restores the default shade-dependent expansion. |
| Shade tone | `--shade-tone` changes the photographic camera's daylight shadow response, as a gain on the finished display (after the grain, before the dither). From 0.2 stop over middle grey, where the curve starts to fall faster than one display stop a scene stop, down to the clear-sky shade's level (2.5 stops under grey, from the 2014 Market Street photo's shade at 0.15 of its sunlit asphalt) the display falls one stop a scene stop (the curve alone falls 1.0 to 2.1 there); deeper it keeps the curve's own shape, so tyres, trim, paint and the texture of dark surfaces keep their stops (the Geary tyre is predicted 3.9 stops under its shaded road, 4.1 without it). Under grey each channel takes the gain at its own level, so a shade's chroma falls as its channel curves do (Stockton's shaded asphalt blue over red is predicted 1.6, 2.2 without it). Shade over sunlit is predicted to rise from 0.03 to 0.05 to 0.08 to 0.13 (0.06 to 0.13 with the sky transport), short of the photos' 0.15 to 0.19. The shortfall is in the scene, not the curve: the captures put the shade 3.0 to 3.4 stops under the sun, where the photo's 0.15 at one stop a stop is 2.7. Sunlit surfaces, night, a covered sky, bores from 10 m in, lifts, garages, stations and frames the meter already exposes for their shade (its largest lift, 2.5 EV) are unchanged. Lighting and the meter are not touched. It needs the sunlit meter (on in play). Not yet built or captured. `--no-shade-tone` (default) restores the previous display. |
| Stable shadows | `--stable-shadows` anchors the soft shadow filter and matches the next cascade at a split. `--no-stable-shadows` restores the screen-space sampling pattern and legacy handoff. |
| Cache precision | With standalone `--radiance-cache` or `--dynamic-lighting`, `--cache-precision` encodes each 10-bit diffuse channel separately in scene units. It adjusts the raster contribution to match the value later subtracted, even with partial cache coverage. The attachment size stays the same. `--no-cache-precision` restores exposure-dependent packing (default). |
| Cache visibility | In the same half-resolution cache pass, `--cache-visibility` aligns the probes with their source pixels, checks both tangent planes, and reconstructs irradiance weighted by confidence. Unsupported pixels query the cache directly. `--no-cache-visibility` restores the original upsampling (default). Neither switch enables ray queries. |
| Indirect light visibility | `--gi-visibility` checks the depth of all four samples when reading screen-space indirect light and contact occlusion, including temporal history. `--no-gi-visibility` restores the nearest-depth check and ordinary linear sampling. |
| Ground transport | `--ground-transport` combines `--ground-bounce`, `--sky-transport` and `--visible-bounce`. It requests ambient volume 1 when the tier has none. Explicit component switches take precedence. Use `--play --ground-transport` for physical daylight and building shading. `--no-ground-transport` restores the tier and individual switches. |
| Sky and ground light | `--sky-transport` applies sky visibility to the sky and the measured ground visibility to the daylight reflected from below. The sunlit ground is then counted once, at the street's albedo, so open shade is darker than the default, which adds the ground bounce to the daylight's own ground. An underside keeps at least the ground light under the street's sky. Props, far models (trees included) and the play look's cars and people hold no measured ground: they keep the default, and under a deck take its underside and the sky over their own point. `--no-sky-transport` restores the default combined estimate. |
| Shadow grain | `--shadow-grain` sets the cinematic camera's grain from the camera's own gain. By day the camera is at its base ISO and the grain has one amplitude over the whole tonal range, from its rise out of black to its fade-out in the highlights: the calibrated stock, at most one 8-bit code, with no boost from the meter's gain. By night the exposure needs sensor gain (the lens at f/5.6, a 1/48 s shutter, the night meter's exposure, up to ISO 25600), and the grain with the display dither makes the noise a full-frame camera's own night picture carries at that ISO (measured at ISO 12800 at 1920 pixels across: 1.1 to 1.6 codes at codes 10 to 40). It is applied after exposure, tone mapping and the grade, and the display dither stays. It has no effect with `--clear-water`, which draws no grain, or with `--photoreal` and `--game-cinematic`, which keep their own. On in the High and Hyper tiers, Max Cinematic and the play look (eo-ui `light_switches.rs`; passed a visual review on same-build captures, B39, 13 December 2026; night colour noise is still cleaner than a real camera's). `--no-shadow-grain` restores the original amplitude. |
| Visible bounce | `--visible-bounce` uses the ground volume to limit the extra facade bounce estimate where street light already contributes. `--no-visible-bounce` restores the additive estimate. |
| Source lighting | `--source-lighting` moves the unshadowed rim into the sky seen by the ambient volume. The camera gain does not supply a night sky floor or light fictitious windows in reflection fallbacks. Traced surfaces share the raster lamp scale and continuous cloud deck transmission. Disabling shadow queries leaves direct light on exposed surfaces and preserves registered roof occlusion in the path tracer. Secondary rays lack local broken-cloud shadows. Registered emitters retain separate color, power and schedules. Screen bounce limits follow the outdoor lighting reference during adaptation. At capacity, lighting clusters retain strong contributors using power and distance to the cell. Street receivers blend from nearby lamps into the distant pool map before the cluster limit. Only procedural road lights yield to incoming district tiles. Registered spots and points retain their authored cones and color. A lit shop bay lights what stands in front of it by its window's luminance and glazed area (a disc's form factor), in place of the two shaped storefront lobes; this change is not yet captured. A completed tile upload replaces the distant ground pools with the actual socket positions, power shares and post seeds. An empty tile removes the fallback and eviction restores it. The map excludes elevated decks and tunnel lamps and switches between nominal and per-unit full-night output without a new upload. The `--light-samples` sidecars record tile ownership, uploaded bytes and mapped cluster candidates separately from pixel radiance. With lamp units compiled in, the active map uses 36 MiB instead of 18 MiB. Distant lighting retains population-wide dusk timing and a shared tint. `--no-source-lighting` restores the original rig and material response. |
| Interior lights in ray hits (on in play through the measured defaults) | With `--rt-interior-emitters` and `--source-lighting`, primary ReSTIR DI and secondary ray hits outside PT modes use the same diffuser half-length and near falloff as the shop and service station raster lights. The `--interior-pbr` fallback keeps the authored beam when a fixture leaves the frame light list. Requires registered luminaires, ray queries and `--rt-local-lights`. Path tracing, PT ReSTIR DI, SHARC, ReSTIR GI, PT specular and PT reference modes keep their original emitters, including `--realtime-pt`. `--no-rt-interior-emitters` restores the original point falloff and fallback cones. |
| Lamp ownership | `--lamp-ownership` works with `--source-lighting`. Each static street lamp shows its lens in one draw: the one that showed more of the lamp before the switch. The far sprite shows the lamp's intensity times its fade-in (450 m to 650 m); the near lens shows 0.648 of the intensity toward the eye, which for a cut-off head under `--night-photometry` is 3 % outside its beam. So the near lens draws a cut-off head to about 466 m and any other source to about 570 m, the far sprite draws it beyond, and the two are equal where the lamp changes hands. The light gather decides per lamp and frame, marks the lamps its lens draws, and the far draw skips them. The lamp's ground light, glare and glitter are unchanged; a lamp left to the far sprite loses its near lens and that lens's air light. Not yet captured since this rule replaced the first one, which gave every lamp inside the 4,000 m lens reach to the near lens and dimmed mid-range lamps seen from a hill by 3.5 stops. It adds 8 KiB to the light counter and one vertex-stage buffer binding to the far lamp draw. A frame whose depth the near lens pass cannot read (MSAA) keeps every far sprite, and so do lamps past the 65,536 the gather holds; with no far lamp sprites attached every near lens draws. Where a district's real lamps are resident past the change-over, their own lenses and the far sprite both draw, as before the switch. Without `--source-lighting` it does nothing. `--no-lamp-ownership` restores both draws' lenses (default). |
| Far lamp brightness | `--far-lamp-photometry` is parsed and reported but changes nothing. Its first law gave a far sprite the near lens's brightness (about 1/50 for a cut-off head), which faded the far city's lamp strings and was taken out. The far sprite still shows a cut-off head's full nadir intensity toward every eye, and the near lens 3 % of it outside the beam; night photographs from an overlook show lit streets as continuous ribbons, which neither draw produces. |
| Pool return | `--pool-return` works with `--source-lighting`. Past the near lamps' bounce lights (which fade out from 40 m to 80 m of the eye) a surface takes the street's return of its lamps' pools from the lamp pool map: the ground's reflectance (0.15) of the map's lux one texel in front of the surface, times the share of the surface's hemisphere the ground fills (half for a wall, all for a soffit, none for level ground), under the surface's occlusion and not in a sealed volume. It needs the far street light's map. Not yet captured. Known limits: level pavement between pools gains nothing; a wall takes no light from the lit wall across the street; pipelines without interior volumes do not know a sealed volume. `--no-pool-return` restores the default. |
| Light cell fit | `--cluster-fit` works with `--source-lighting`. A light enters only the light cells its field reaches: its sphere against the cell's own side planes instead of the cell's box, a low beam's sideways wedge and a prop spot's cone against the cell. A full cell (32 lights) ranks a low beam by the share of its peak that reaches the cell, so 20,000 cd of low beam no longer puts out the lamps of cells its stray light alone reaches. Cells under the limit draw the same pixels as without it. Not yet captured or benched. `--no-cluster-fit` restores the default. |
| True lamp colour | `--true-lamp-colour` works with `--source-lighting`. Street lamps, shop lights, the cinematic lamp tints and the lamp units' colour bins are written at their own chromaticity (3000 K street lamps: blue over red 0.15 on the D65 output, 0.60 without the switch) instead of the colour a night-adapted observer sees; the camera's white balance, unchanged, is the only adaptation. Not yet captured. `--no-true-lamp-colour` restores the default. |
| Shop luminance | `--shop-luminance` works with `--hybrid-rooms` (on in the play look). A lit shop's room behind the glass takes the light that gives its window its own luminance: the window's radiance from the trade table (eo-sky `shops::luminance` times the hour's level), no longer compressed toward 60 cd/m2 window by window, over the share of the window's mean luminance its lit surfaces carry (rooms.wgsl `RM_SHOP_ROOM_MEAN`, the rule the plain rooms already hold). Without the switch the hybrid room's surfaces take 0.07 to 0.29 of that radiance, 2.5 to 4.6 stops less. The pane's soft shoulder is unchanged, so the brightest trades roll off there. A shop closed with no light on and a vacant one are unchanged, and so are the shop rooms drawn without the hybrid rooms. Not yet built or captured. `--no-shop-luminance` restores the default. |
| Night sky | `--night-sky` draws the clear night sky from its sources, in the lamps' units (eo-sky `night_sky.rs`, eo-render `night_sky.wgsl`, `// sf:NIGHT_SKY` in `look_sky.wgsl`, `probe_sky.wgsl` and `sky_resolve.wgsl`). The natural sky is 22.0 mag/arcsec2 at the zenith (Falchi et al. 2016) with the airglow's rise toward the horizon. The moonlit sky follows Krisciunas and Schaefer (1991), coloured by the frame's own air. The city's glow comes from the street lamp inventory: the lamps' flux, centre and spread, over 0.32 for the street lamps' share of a city's upward light (no local reference), reflected by the ground's albedo and scattered back by the frame's air, falling with distance to the power 2.5 (Walker 1977). It is integrated along each ray, over the ground as well as the sky, and replaces the hand-placed glow. Stars carry their own flux; the zero point (2.54e-6 lux at magnitude 0) is quoted from memory, not from a local source. At astronomical night under a clear sky, the dome's blue cast and indigo are not applied, and neither is the resolve's indigo regrade with its floor. As cloud cover grows they return, because the city's light on cloud is not modelled here. Exposure, white balance and the camera are unchanged. Still the same as before: the clouds' city light, which stars are visible, reflections, the frame's fill light and the moon's key. Not yet built or captured. `--no-night-sky` restores the default. |
| Lit windows | `--lit-windows` lights homes by the room at night. The room drive's occupancy (homes with someone awake) is multiplied by 0.6 for lit rooms (eo-render `rooms::LIT_ROOM_SHARE`: the counted facades of one evening photograph average about 0.35 lit where the drive gives 0.59; weakly referenced), in the one uniform the near rooms, the far layer, the far boxes, the landmarks and the reflections read, so near and far agree. On the far layer a low building or a residential tower lights by the room as the near ones do: one choice per room (the whole bays nearest 3 m), each at its own level (2.5 stops wide, the near pane's spread) and lamp colour (the near homes' three bands: 2825 K, 3450 K and 4050 K at 62, 26 and 12 %). A pixel that covers several rooms carries the sum of their light, and gives way to the mean past four rooms or a storey a pixel. Office floors are unchanged. The 3 m room is inferred, not surveyed. Not yet built or captured; the far layer's shader grows with it and has not been compiled on Metal. `--no-lit-windows` restores the default. |
| Portal metering | `--tunnel-portal-exposure` meters bright daylight openings against the outdoor reference. Local exposure and the meter apply portal recovery once. Over the last half stop of adaptation, the meter fades back to the outdoor photo response. `--no-tunnel-portal-exposure` restores the ordinary camera. |
| Enclosed lighting | `--enclosed-light` removes the minimum wall and agent fill where the volume sees no sky, attenuates estimated facade bounce and rim light below the canyon model’s sky range, removes the estimated outdoor reflection where resident daylight samples see neither sky nor open ground (preserving grid and local probes), respects blocked daylight in raster shading and uses specified interior light sources for diffuse and reflected light. `--no-enclosed-light` restores the original fill (default). It works independently of tracing. |
| Physical materials | Every mode uses `--physical-materials` by default. Secondary rays share metallic and roughness maps with the camera. Tagged metals weather according to exposure. `--no-physical-materials` restores the legacy workflow, including its lighting and reflections, unless lighting is explicitly overridden. |
| Reflection stability | `--stable-reflections` runs with physical materials by default. `--no-stable-reflections` restores the previous reflection sampling while keeping the material response. |
| Brushed metal | `--brushed-metal` adds directional grain and highlights to brushed finishes by default with physical materials. `--no-brushed-metal` restores the previous finish and leaves reflection stabilization unchanged. |
| Metal and traced lighting | `--surface-lighting` preserves metal roughness on upward-facing surfaces, restores microfacet scattering under indirect light, follows metal normal maps in traced reflections and corrects traced normals on stretched instances. When both GI and reflection rays run, the broad reflection estimate uses the final roughness in the G-buffer and the existing diffuse samples. `--path-trace` checks direct sun at each bounce and sky visibility at the final hit. Lighting follows physical materials by default. `--surface-lighting` and `--no-surface-lighting` override that choice independently. |
| Bay reflections in motion | `--water-reprojection` samples the previous frame at the reprojected reflection hit and rejects invalid history. `--no-water-reprojection` restores the original sampling (default). |
| Street and building edges | With `--streetscape`, opt in with `--surveyed-frontages` or restore the previous layout with `--no-surveyed-frontages`. The creator fits feasible curb-to-curb widths, uses each side’s width to the back of the public walk (curb included), and keeps an explicit zero distinct from a missing measurement. The local rulebook supplies missing widths, curb height and cross slope. Near buildings the native mesh extends paving to unobstructed footprint edges. A footprint gives no door threshold height. Use `--streetscape-look --real-paving --street-pbr --cc0-4k` with the installed scan sets for textured comparisons. |
| Shader lab | `--no-shader-lab` removes the samples, lights and controls. `--no-lab-smoke` starts with smoke off. Both features are opt-in. |
| Content | `--no-models`, `--no-kit`, `--no-streets`, `--no-props`, `--no-agents`, `--no-landmarks`, `--no-landmarks2`, `--no-water`, `--no-farshore`, `--no-sky`, `--no-cc0`, `--cc0-4k` / `--no-cc0-4k`, `--cc0-res 2048\|4096` (selects 4K 4096 px CC0 PBR material arrays by default; `--no-cc0-4k` / `--cc0-res 2048` restores 2048 px), `--no-floating-docks` |
| Data tables | `--no-live-data` (every table read through eo-data `tables`, the landmark tables in `eo-landmarks/data/`, from the copy built into the binary, `eo-builtin`, as before they were read at run time; also `EO_LIVE_DATA=0`) |
| People's height | `--no-real-stature` (the Rocketbox adults at their authored 1.72-1.87 m instead of the mean US adult height of their sex) |
| Doors and storeys (the 1:1 world) | `--no-real-doors` (door leaves as drawn before, down to 1.52 m, and base plinths across ground doors, garages and shop fronts), `--no-stucco-storey-heights` (the stucco rows' previous storey stack) |
| One ground (`--one-ground`, opt-in until its captures and gate, S16; Docs/EARTH-ENGINE-PLAN.md TE1) | `--no-one-ground` (the street datum 0.45 m over the survey on a 0.34 m fill over the open ground, the carpet dug that far under it, the street ground held down to that carpet round buildings, seats on the carpet, the landmarks at the old datum, as before). On: the street datum on the open ground (`openGroundLiftM` over the survey), the walk the standard kerb section over it (gutter, kerb face, kerb top fall), the 8 m carpet held under the gutter's invert (and a pad's safety under a junction) and fitted under the walks and the frontage past them (eo-street `roadbed`: a carpet triangle crossing them is lowered under them), the street ground round a building held no lower than the walk it is seated on (no moat), building seats on the drawn ground (`StreetWorld::ground_at`), the piers, quay, bridges' abutments and stations' stairwells lowered with the street (eo-data `one_ground::on_street`), the baked Embarcadero station art moved down with them (`one_ground::street_drop`), the 2 m relief not masked where the street only holds the carpet under its gutter (eo-render `terrain_detail`, `one_ground::carpet_hold`); multiplayer: a world switch the handshake compares (eo-net `STREET_ONE_GROUND`, `eo-server --one-ground`) |
| Street geometry (on by default; eo-street) | `--no-road-seams` (every run drawn whole at its own datum, `seams`), `--no-walk-yield-strict` (junction walks yield as before, `plan`), `--no-junction-ground` (junction pads and corners level between their mouths, `mesh`), `--no-wall-coping` (retaining walls behind walks without their coping, `mesh`), `--no-street-ground` (no 2 m street ground: the 8 m carpet only, `ground`), `--no-street-islands` (no kerbed islands in road rings, `ground`), `--no-cut-slopes` (no graded cut slope behind a walk cut into a hill, `ground`); each also as its `--` form; eo-app `street_geometry_switch` |
| Measured ground behind walks (`--street-relief`, opt-in, S16; acts with `--one-ground`; Docs/EARTH-ENGINE-PLAN.md TE1) | `--no-street-relief` (the ground behind a walk cut into a hill graded down to the inferred 1V:1.5H cut slope, as before). On: within the cut band past a walk the street ground stands on the 8 m survey, lowered only where the cooked 2 m relief of the USGS 3DEP 1 m DEM (eo-hills `relief`, `relief::street_sampler`) falls under it, faded back to the survey over the band's last two lattice steps; ground standing over the walk meets it at the walk's retaining face and coping (`mesh`, `--wall-coping`). No relief file, or `--no-city-relief`: nothing measured is read and the cut slope stands as before. Keyed in the street world (`STREET_RELIEF`, the relief file's id) and the seats (`grounding::cache_tag`); eo-street `ground::set_street_relief`, eo-app `street_geometry_switch` |
| Street-to-house frontage planner (off by default; no eo-app flag yet) | eo-frontage `switches`: `set_frontage` (the master switch, off until gates G1-G17 pass), and under it `set_ground`, `set_datum`, `set_grade`, `set_stoops`, `set_drives`, `set_walls`, `set_planting`, `set_plinth`, `set_collision`, `set_ring`, `set_props`, `set_lot_joints`, `set_cache` (all on) and `set_split_storey` (off), plus the decision policies `set_survey_over_rows`, `set_encroach`, `set_abe3` (all off). The `--frontage` / `--no-frontage-*` flags come with the eo-app wiring (frontage design v2, J1). Nothing reads a plan yet, so every switch restores today's output; each one's cache tag is empty when it is off. Off parts of a plan: `--no-frontage-stoops` leaves the archetype's stoops, `--no-frontage-drives` no garage chain, `--no-frontage-walls` no walls, terraces or guards, `--no-frontage-planting` soft areas as paving, `--no-frontage-plinth` no base band, `--no-frontage-datum` no fit (the kit's own base and floor) and no floor-bound element |
| Victorian porch posts (on by default) | `EO_VICTORIAN_POST_FIX=off` (eo-kit `victorian_row::set_post_fix`; the `--no-victorian-post-fix` flag comes with the frontage switches): the porch posts of a Victorian stoop lifted twice by the building's base height, as before, so on any ground above 0 they ran up to the roof line. On: they stand from the stoop top to the hood over the door (frontage design v2, D1) |
| Victorian raised basement in the wall finish (on by default) | `EO_VICTORIAN_CLAD_BASEMENT=off` (eo-kit `victorian_row::set_clad_basement`; the `--no-victorian-clad-basement` flag comes with the frontage switches): the plinth under a Victorian's street fronts, from the ground up to the main floor, in the bare cast-stone base, as before. On: the raised basement is clad in the house's own wall finish and paint, as in open photographs of SF Victorians (1239-1245 Scott St, Noe Valley, HABS CA-2218-1); only the slot changes (frontage before frames, defect 2) |
| Houses on their walks (on by default) | `--no-row-front-floor` (a stucco row's front looked up by the chooser's outline index, as before), `--no-front-walk-floor` (kit floors as before PR #54), `--no-front-yards` (the frontage stops at the property line again; no driveways, paths, beds or lawns) |
| Real front fittings (`--front-fittings`, on in play through the measured defaults, off in plain runs) | `--no-front-fittings` (the box parts, as before: the same meshes, keys and shaders). On: near kit packs draw library items (`public/assets/items/`) where `eo-kit/data/fittings.json` fits them, a garage door, porch light (lit 18:00 to 06:30), dryer vent, entry gate, stair rail and posts, front parapet coping, downpipe, gable vent, number plate (an invented number), front door (it turns with the leaf) with its casing, and the front steps' tops and noses instead of the boxes; runs are whole pieces at true size with a cut end piece; a number plate that would hang past the end of its wall moves onto it by up to 0.35 m, or stays off where the wall is too short (`clear_m` of a rule: the wall it needs to each side); a rule that does not fit keeps the boxes, as do the mid rung and the far layer |
| Houses that meet their street (`--ground-level`, off by default) | `--no-ground-level` (the 1:1 base as it was: the frontage run on into the outlines, the kit's yard slabs, kerb boxes and lawns, stucco storeys stretched to the record). On: the frontage stops at the outline; a house's own yard (past its property line) is drawn from its planned front, the walk's concrete before its garage doors, entrances and stoops and planted ground (a lawn and a bed, or a strip planter) elsewhere at the walk's level, drawn by the terrain's grass and understorey scans; nothing before a shop; the foundation slab in smooth cast stone just under the floor; stucco rows' upper storeys within 2.44-3.05 m and window heads a header under the next floor. The yards need `--front-walk-floor` and `--front-yards` |
| Smooth paint on doors (`--smooth-doors`, on in play through the measured defaults, off in plain runs) | `--no-smooth-doors` (as before). On: an entrance door whose finish is a siding's scan (lapped boards 0.15 m high, as on most stucco rows) is drawn in smooth paint of the same colour, in every archetype; walls keep their siding. A tag in the kit tile cache key (`smooth-doors-v1`) |
| A plan's yard ground (on in play through the measured defaults) | `--plan-yard-ground` / `--no-plan-yard-ground` (the last wins; on in play through the measured defaults, off in plain runs in every run and tier). With `--house-plans` and `--yard-detail`, a `fixed` plan's area may list its `ground`: shapes of `lawn`, `soil`, `paving` or `deck` in plan metres, a later one over an earlier one, each with a `tone` (a factor on the kind's own colour per linear channel, 0.4 to 2, default 1). They are drawn as a surveyed yard's ground is (eo-render `yards.wgsl`): the same scans, one more map in the same buffer (12.5 cm cells), for the four yards nearest to the player, in any place and without `EO_PARCELS_DIR`. Lab toggle `plan_yard_ground` hides them in a running game that was started with the switch. A plan's paving has no pale edging, which a surveyed walkway beside planting keeps. Off: the buffer and the picture are as before |
| Buildings on their lower street (`--low-frontage-floor`, off by default) | `--no-low-frontage-floor` (each kit building fronts and floors where the plan-only chooser puts it, as before). On: a building that also meets a street a storey or more below its chosen front's floor stands on that lower street (front, floor, shop ground and entrance) where its OSM address names that street, or, with no address on the upper street, where the lidar's lowest ground lies within half a storey of it. 189 kit buildings in play; see "Buildings on their lower street" below |
| Street dress (off everywhere) | `--street-dress` / `--no-street-dress` (eo-street `street_dress`, eo-render `kerb_cuts`): a kerb cut and driveway apron at every storey-0 roller door the building kit plans on a wall facing a street (a garage, or a loading door on a commercial or industrial archetype), on the kerb the door's normal reaches within the walk plus the front-yard reach: the kerb lowered to the gutter flow line plus the 1 in lip, the apron 36 in across the walk in the walk's own tint, 18 in flares, 7 ft lowered for a one-car door (`driveway-width-sf-bsp`, `driveway-apron-sf`; a two-car door keeps its width to 18 ft, INFERRED), cuts whose flares meet within 6 in merged; parked cars keep off every cut (eo-props `parking::kerb_mouths`). The doors come from planning every kit record once, cached in `<cache>/street-dress/` (about 11 s cold on 8 threads, 12 ms warm). Off by default, in every tier, `--play` and `--play-look`; off, no table is built or read, the street plan, the kit tile key and the frame are as before |
| The Ferry Building frontage (on by default) | `--no-ferry-photo-frontage` (eo-landmarks `features::ferry_photo_frontage`): the sandstone and the clock tower in #94's tints again (a slate blue-grey body under an off-white tower) and the forecourt apron 10 mm under the walk where it meets it. By default both are one warm beige, fitted to two open-licence photographs of the west front (ferry-building.json sources `commons-ferry-2024`, `commons-ferry-2022`), and the apron meets the walk flush, inside CBC 11B-303.2's 1/4 in (`level-change-vertical-max`) |
| The foot-of-Market plaza's granite slabs (on by default) | `--no-plaza-surveys` (the plaza paved in the stone style its OSM id hashes to, drawn as setts, as before; the slabs are measured from a Commons photograph, eo-landmarks `data/plaza-surveys.json`) |
| The corridor's streetcar rails | `--no-rail-tunnel-filter` (the rail ways that run underground, the Central Subway and the Muni Metro under Market Street and The Embarcadero, drawn in the street with the surface tracks, as before) |
| Passenger rail (with `--subway` and agents) | `--trains` / `--no-trains` includes or removes the services, rail modules and extra map badges. `--no-trains-cache` rebuilds the train meshes and sign alphabet. `--no-train-patina` removes the chipped enamel, streaks and grime. |
| Textured Muni car (on in play through the measured defaults, off in plain runs, with trains) | `--muni-lrv4` / `--no-muni-lrv4` draws the Muni Metro lines with the detailed car in `public/assets/trains/muni_lrv4.glb`: shape from that file, every colour, finish, pane and lamp from the engine by material name, its printed signs from `muni_lrv4_signs.png` beside it, up to four levels by distance, coarser shadow casters, doors and seats in their real places, turning wheels and separate tail lamps. The printed signs need the texture maps: with `--no-pbr-maps` they draw as plain white plates, so do not judge the car with that switch. Off reads none of these files and draws the plain car as before. |
| Passengers (with trains and people) | `--rail-riders` / `--no-rail-riders` toggles the car occupants and platform groups. Embarcadero's original commuters have their own controls. |
| Train and platform lighting (on for `--ride-train`) | `--rail-lighting` / `--no-rail-lighting` switches between the detailed reflections, saloon lighting and proportional station type and the simpler strip lights and bitmap signs. `--no-anamorphic` keeps the standard lens on a ride. |
| Train surfaces (with rail lighting) | `--rail-finish` / `--no-rail-finish` toggles the layered glass, scene reflections, brushed finishes and localized wear while keeping the same lamps, signs and passenger motion. |
| Cabin lighting (with rail finish) | `--rail-cabin` / `--no-rail-cabin` toggles the deck-specific lights, baked visibility and aisle wear. The seats and fittings remain in the car. |
| Train destination signs | `--rail-destinations` / `--no-rail-destinations` switches between route destinations and generic service labels. |
| Central Subway | `--central-subway` / `--no-central-subway` switches between the three T Line halls with shared platforms and the generic bays and grades. |
| Mission Street | `--mission-stations` / `--no-mission-stations` switches the 16th and 24th Street stations between their shared islands and the generic platforms. |
| Passenger information | `--rail-information` / `--no-rail-information` toggles the onboard displays, door notices and Mission platform directions and countdowns. |
| Train glazing (with rail finish) | `--rail-glazing` / `--no-rail-glazing` toggles the ceramic edge dots, inner pane lighting and secondary reflections. |
| Rider movement (with passengers) | `--rail-gestures` / `--no-rail-gestures` toggles the passenger poses, placements and reactions to the moving train. |
| Embarcadero entrances (with trains) | `--rail-entrances` / `--no-rail-entrances` adds or removes the glass canopies above the existing stairwells. |
| Caltrain at 4th & King (with trains) | `--rail-terminal` / `--no-rail-terminal` adds or removes the ten additional platform tracks and five islands in the OSM extract. The scheduled pair remains on tracks 5 and 6. |
| Underground stations (on in `--play` / `--play-look` since 2026-12-08; else opt-in) | `--subway` / `--no-subway` (Embarcadero station's walkable blockout: concourse, Muni Metro and BART platforms at their derived depths, stairs and escalators, the stairwells opened in the sidewalk and the terrain, an eye-level camera inside; a world switch accepted in every mode — `--play`, `--ui`, `--connect`, `--bench`, `--shots` and free-fly — that the server and its clients must share; off by default in every mode and quality tier except the play look; use `--play --subway --subway-art --embarcadero` or `--spawn-subway` to spawn on Market Street right outside the entrance; off: no station and the street as before) |
| Station art (with `--subway`; on in `--play` / `--play-look` since 2026-12-08; else opt-in) | `--subway-art` / `--no-subway-art` (Embarcadero drawn as its Blender art, `public/assets/stations/embarcadero/`: hash-verified, checked against the deck's layout, lit by its Cycles-baked vertex light alone (draw.wgsl `st_baked_light`, `// sf:STATION`), the camera exposing for it below the street (sky.rs `StationZone`); the deck keeps its walk and barriers and draws only the street entrances; its marble, plaster and concrete from the CC0 sets in the station's frame (the recipes in `embarcadero-station.textures.json`, Marble012 and the track walls' plaster loaded only with it; `--no-station-textures`: flat, as before); bench path `subway_walk`; off: the blockout as before) |
| Street wells' daylight (with `--subway`) | `--no-well-daylight` (each street entrance is built as the references show it, `eo-landmarks/src/subway_well.rs`: an escalator and a stair side by side in a stadium-shaped well, a granite coping and bronze railing at the street, a portal head over the covered run; every surface under the street takes the sky it sees through the opening, baked per vertex by the deck's sky bake (`access_sky.rs`), the sun through the shadow cascades; off: no bake, the wells lit as open ground) |
| Running escalators (with `--subway`) | `--no-running-escalators` (each street well's escalator runs up at `escalatorSpeed`, 0.5 m/s: a body standing on its belt is carried along it in the player's step (eo-landmarks `Conveyor`, eo-player `Character::ride`), and the city's vertex shader runs its steps along the belt on the sky clock (eo-render `escalators.rs`, draw.wgsl `esc_move`, `// sf:ESCALATORS`); a running step keeps its authored colour, without the world-space decals or the station's world-space texture that would slide across it, and the TAA resolve moves a point on a running belt one frame back along it (`esc_prev_point`) before reprojecting, so its edges do not smear; off: still, as before) |
| Play's world clock on the real frame time (in `--play`) | `--no-real-time-clock` (the world clock that runs water, clouds and the escalators' steps advances by each frame's world time, zero while paused, the time the player's fixed steps run on; captures and benches keep their pinned clocks; off: 1/60 s a frame as before, which lagged the steps behind the belt below 60 fps) |
| The map's marks (the pause map and the HUD radar) | `--no-map-pois` (the map as before, without the marks of `eo-ui` `map::MapPois`, which the host fills from the switches that draw the same things in the world, eo-app `map_pois`: with `--garage-structures` a dot at every garage of `sf-garages.json.gz` (all 154, every kind) at its footprint, the named ones labelled on the pause map from 0.9 px/m; with `--subway` each station's box under the street, its mark and its street entrances; every running way of the city's rail lines in its line's colour, `--no-map-rail-lines` below; and on the pause map the places built by hand and the layer toggles, `--no-map-places` and `--no-map-layers` below; the title vista never draws them) |
| Lift car interiors | `--no-lift-interior` (every lift car, the landmark towers' and the stations', is finished inside as a transit lift's is, `eo-landmarks/src/lift_car.rs`: brushed stainless wall panels with open reveals, a kick base, round handrails on standoffs, a car operating panel with ADA reach heights, the operating permit, a powder-coated ceiling with four LED downlights, a vent and a camera dome, studded rubber floor and an aluminium sill; the city shader draws each finish in its car's own frame from the car's pose each frame and lights the inside with the downlights alone, and the camera adapts to the car's light while the eye is in it (eo-render `lift_car.rs`, `lift_car.wgsl`, `// sf:LIFT_CAR`); off: the plain car, as before) |
| Lift rides | (always) every lift is ridden in its car (eo-player `lift.rs`): interact at a stop opens the doors, the body steps in, the doors close, the car travels on its rated speed and acceleration with the acceleration eased in and out (`Travel`), the doors open and the body steps out; interact again while the doors are open chooses another floor the car serves (a station's lift: three lifts sharing its stops). The car and its doors are deck parts moved in the scene's vertices on a ride (eo-app `lifts.rs`, `Renderer::write_vertices`); the ride is seen from the eye. With `--subway`, Embarcadero's lift core is a shaft from the lowest platform to the roof with its doors on the lobby face at each level. A clip can ride one: `"ride": {"lift": "<id>", "up": true, "after_s": 1.0}` (bench/clip.rs) |
| The sea's plans | `--no-sea-ease` (a new sea plan drawn from its first frame instead of eased in over about 15 s) |
| Unified liquid physics & phases | `--no-liquid-physics` (disables the camera-local 2D GPU shallow-water solver, 4-channel liquid phase memory `wet/film/foam/strand`, interactive shoe/boat/tire wakes, shallow calm damping, and PPR reflection fixes across ocean/beaches, wet sand, park lakes, and street puddles; restores the previous water and wet-sand output) |
| The weather schedule | `--no-continuous-weather` (the schedule's state taken at the whole world second and held for it, so the gust, severity, rain and wetness step once a second; the low cloud deck at the drift in force times the clock; the gust in the GPU's wind phases, the props' sway rate and the sea's plan) |
| Anamorphic lens (opt in at launch) | `--anamorphic` shapes defocused lights into vertical ovals. With lens flare on, bright lamps show short spikes; `--lens-streaks` (off; in the shared engine, lab toggle `lens_streaks`) draws a long horizontal line through each instead. `--no-anamorphic` restores the standard aperture and diffraction. `--anamorphic-lens` independently enables cylindrical glare. |
| Walking camera (on in `--play`, including player captures with `--play --bench --play-look`) | `--close-camera` follows at 2.9 m outdoors with a 50° vertical field of view. It eases out to 3.3 m running and 3.7 m sprinting. Inside an open building it uses the tighter indoor shoulder rig, with a nominal 2.25 m boom and 56° walking field of view. The first-person lens stays at 50° as the chase rig adjusts. `--head-bob` scales sway with walking pace. `--no-head-bob` disables it. `--no-close-camera` restores the previous framing and scene autofocus. Both views use the natural lens by default. |
| Walking focus | `--player-focus` follows the visible player's shoulders with a slight bias toward the path. Ordinary gameplay keeps depth of field off. Explicit `--dof`, `--player-focus` or `--portrait-dof` enables intentional cinematic focus. `--no-dof` disables depth of field. |
| Reflected daylight (on in play through the measured defaults) | `--cinematic-reflections` matches reflected light to the sky’s spectral scale. `--no-cinematic-reflections` restores the previous reflection grading. |
| Wave optics (on in play through the measured defaults) | `--wave-optics` filters ocean glints and the submerged light field. With `--water-waves` it also adjusts ripple energy, suspended sediment and reflection filtering. `--no-wave-optics` restores the previous shading. |
| Surface and seabed filtering (with `--wave-optics`) | `--no-capillary-filter` restores the shared cutoff for the two fine ripple bands and the previous minimum glint roughness. `--no-sediment-blend` restores the patchy transition from sand to terrain at 7–15 m. `--no-inland-dive` disables the submerged camera at mapped inland waters. |
| Beach gatherings and anchorages (on in play through the measured defaults) | `--beach-life` / `--no-beach-life` adds or removes beach groups, picnic gear and visiting boats. The separate `--water-life` setting still applies. |
| Shoreline visitors (included in daily life) | `--water-life` adds animated visitors on nearby supported shore surfaces during the day. `--no-water-life` removes them without changing the simulated crowd. |
| Lake wind response (with `--wave-optics`) | `--no-lake-gusts` restores the earlier ripple pattern. `--lake-gusts` re-enables the scale-dependent response. The ocean spectrum is independent. |
| Inland wind waves (on in play through the measured defaults) | `--water-waves` adds wind-driven lake ripples with shelter, refraction and sediment. `--no-water-waves` restores the surface selected by the other water switches. |
| Water reflections and camera grain (on in play through the measured defaults) | `--clear-water` resolves calm lake reflections and removes film grain across the frame. `--no-clear-water` restores grain. Both this and `--water-waves` must be off to restore the previous lake reflection filter. |
| Water clarity and colour (on in play through the measured defaults) | `--water-profiles` shares absorption, scattering and backscatter between the sea, submerged camera and mapped inland water. `--no-water-profiles` restores the previous optics and wind response. |
| Projected Bay reflections | `--water-ppr` projects scene geometry using the active sea pass and opaque depth (default on). `--no-water-ppr` skips projection and leaves screen marching and sky reflections available. The pass needs an active sea copy within fog range. `--no-water-ppr-blur` only changes filtering. Diffuse water lighting and opaque Lumen reflections have separate controls. |
| Indirect light on Bay water | `--water-gi` uses the active radiance cache for diffuse water and foam lighting with `--lumen-radiance-cache`, `--radiance-cache` and `--rt-gi`. Uncovered areas retain sky lighting. `--no-water-gi` restores the default lighting path. |
| Close-up whitecap bubbles | `--water-bubbles` adds curved bubble caps and gaps to surface foam in play and captures. Requires foam lace (on by default). `--no-water-bubbles` restores the original foam (default). |
| The sea and the moored boats | `--no-basin-chop` (no waves within 50 m of any shore, as before: the chop under 7 m no longer runs up to walls), `--no-dry-hulls` (the sea drawn inside the floating hulls, as before), `--no-water-foam-lit` (use the earlier whitecap edge model, leaving the surf atlas and foam simulation in place), `--no-water-foam-lace` (previous ocean foam & surf lace, subsurface scatter and foam relief lighting), `--no-aerial-ocean` (previous aerial & multi-weather ocean whitecap cascades, surf crests, foreshore wet-sand contours, surf-zone silt, glint sampling, and horizon-only night columns), `--no-sea-exact-height` (the boats' physics reads the sea's height over a point to first order, as before) |
| Sidewalk scoring (opt-in) | `--walk-scoring` draws joints along the recorded kerb at the SF standard pitch and carries damp stains across slabs. Concrete with no kerb frame keeps its scanned finish. `--no-walk-scoring` restores the previous paving. |
| Corridor palm leaflets (on in `--play` / `--play-look`) | (since the blind review of 2026-12-05) `--palm-leaflets` opens the gaps between tapered leaflets on the surveyed waterfront date palms. `--no-palm-leaflets` restores the existing fronds. |
| Walkable boats (on in play) | `--boat-interiors` loads the close-view Blender models and matching collision in local play. `--no-boat-interiors` restores the standard boats and direct helm access. Requires water, floating docks, boats, and boat motion. |
| Vehicle entry (default in local play) | `--vehicle-entry` walks the player to a stopped car's driver door, animates entry and exit, and animates docking and helm transfers. It includes the authored boat interiors unless `--no-boat-interiors` is set. `--no-vehicle-entry` restores instant transfers. |
| Map-aware daily life (default) | The shared population routes exterior pedestrians around registered ground openings, favors routes near open businesses and transit stops, and enables resident routines, player contact, vehicle occupants and door animations. Press F beside a stopped occupied car to take it over. The driver steps out before the player gets in. Street, station, train, park and waterfront visitors use the same local citizen simulation, identity, motions and social interactions. Press 1 on foot to wave to someone in front of you. A nearby person on your level can wave back. Locations still require their own map features, such as `--subway`. The existing limit of eight nearby traffic drivers within 32 m applies. `--no-npc-daily` restores the preset and individually selected features. |
| Vehicle occupants (default) | `--vehicle-occupants` draws the local driver or helmsman and up to eight NPC drivers within 32 m of the camera. The nearby driver's body uses a cached seated pose. `--npc-life` supplies resident identities. `--no-vehicle-occupants` removes the new occupant draws and cabin glazing. The main people pack supplies the driver meshes. |
| Commuter bicycle (opt-in, local play) | `--ride-bicycle` starts beside the bicycle. `--bicycle-color` accepts teal, red, blue, ivory, gold, or quoted `'#rrggbb'`. `--no-bicycle` or `--no-ride-bicycle` disables it. |
| Jump assist (opt-in; the game lane, `eo-app/src/game_lane.rs`, GA2 F4) | `--jump-assist` / `--no-jump-assist` (eo-player `Character::jump_assist`, windows in `tuning::jump_assist`, counted in fixed steps): coyote time, a Jump still starting on the first 6 steps (100 ms) in the air after walking off a kerb, a stair edge or a ledge without jumping, and a jump buffer, a Jump pressed in the air up to 7 steps (117 ms) before landing starting on the landing step; a jump closes both windows, so no second jump starts in the air. Off by default in every mode and tier; off, a Jump starts only from the ground on the step it is pressed, as before, step for step. `--connect` takes it and leaves it off (the server steps every player without it); play's `play-counters.json` counts `player.jumps_from_coyote` and `player.jumps_from_buffer`. Tests: eo-player `tests/jump_assist.rs` |
| Ocean transport (on in local play) | `--no-water-transport`, `--no-wave-depth`, `--no-wave-action`, `--no-wind-history`, `--no-coastal-waves`, `--no-coastal-flow`, `--no-wake-feedback`, `--no-sediment` (see [Swim the Pacific and San Francisco Bay](#swim-the-pacific-and-san-francisco-bay)) |
| Swimming and water physics (on in local play) | `--water-physics` / `--no-water-physics`, `--real-tide` / `--no-real-tide`, `--water-forces` / `--no-water-forces`, `--swim-motion` / `--no-swim-motion`, `--swim-entry` / `--no-swim-entry`, `--swim-waves` / `--no-swim-waves`, `--swim-current` / `--no-swim-current`, `--swim-surge` / `--no-swim-surge`, `--swim-rocks` / `--no-swim-rocks` (see [Swim the Pacific and San Francisco Bay](#swim-the-pacific-and-san-francisco-bay)) |
| Under water | `--no-dive-shade` (sun shadow and sky cover taken above the eye only), `--no-dive-cloud-shadow` (the cloud shadow likewise; the beds keep the open sun under an overcast deck), `--no-caustic-detile` (caustics from the ripple cascade alone, repeating every 9.7 m), `--no-waterline-meniscus` (a hard waterline across the lens); opt-in `--silt-patches` (grains and near haze in drifting patches) |
| Under water: the water's look (opt-in, under review) | `--dive-radiance` / `--no-dive-radiance` (the bay's measured murk and the light by view direction), `--dive-meter` / `--no-dive-meter` (the dive's exposure from the modelled light, not the scene meter's reading of the frame before the water), `--dive-motes` / `--no-dive-motes` (flocs and marine snow near the eye, in place of the grains), `--dive-shafts` / `--no-dive-shafts` (the sun's shafts from the wave focus and the canopy's gaps), `--sea-clarity` / `--no-sea-clarity` (the open Pacific's water by the season and the sea state); eo-water `dive`, eo-render underwater.wgsl `UW_RADIANCE`, `UW_METER`, `UW_MOTES`, `UW_SHAFTS`; each off unless given, its `--no-` form wins. See [What is drawn](#what-is-drawn), "The water's look under the surface" |
| Lighting & Sky groups | `--no-soft-shadows`, `--no-screen-gi`, `--no-sun-bounce-reach`, `--no-volumetric-clouds`, `--cloud-sculpt` / `--no-cloud-sculpt` (on by default across all modes with `--volumetric-clouds` unless `--no-sky` or `--no-cloud-sculpt` is set; enables physical coastal Rayleigh/Mie/Chappuis-ozone sky atmosphere LUTs, closed-form analytical exponential height fog and froxel basin coupling, shadow-carved clear-air volumetric light shafts and sunlit canyon dust/sea-spray haze, signed macro-to-micro boundary-cascaded cumulus and storm-deck sculpting with a camera-centered 96×40×96 4-mip 3D radiance and multi-lobe indirect-bounce cache in `eo-render` `clouds.rs` / `sky_clouds.wgsl`, gossamer jet-stream cirrus and twilight altocumulus, Planckian starfield/Milky Way and lunar maria/22° halo photometry, wind-driven rain/snow particle shading, telephoto convective heat shimmer, and seamless far-horizon volume reconstruction; `--no-cloud-sculpt` restores the previous volumetric cloud output), `--spectral-sky` / `--no-spectral-sky` (on by default across all modes unless `--no-sky` or `--no-spectral-sky` is set; upgrades `--phys-sky` to 12-band broadband spectral LUT integration across 380–710 nm converted via CIE 1931 XYZ to linear sRGB in `eo-render` `sky_atmo_luts.wgsl` / `eo-look` `atmosphere.rs`, with refracted solar-limb visibility for continuous civil/nautical twilight Earth shadow and Belt of Venus, plus curved-horizon sky-view LUT parameterization for high-altitude limb rendering; `--no-spectral-sky` restores the 3-band atmosphere LUTs), `--god-rays` / `--no-god-rays`, `--marine-fog` / `--no-marine-fog`, `--fog` / `--no-fog`, `--shafts` / `--no-shafts`, `--no-weather-fx`, `--no-wet-surfaces`, `--wet [0..1]` / `--no-wet`, `--no-wet-relief`, `--no-screen-reflect`, `--no-lamp-streaks`, `--no-probe-sky`, `--no-night-photometry`, `--neon-lights` / `--no-neon-lights`, `--no-lit-rooms`, `--no-room-depth`, `--no-office-floors`, `--no-lamp-bounce`, `--no-lamp-units`, `--no-luminaires`, `--no-urban-sky`, `--no-wire-light`, `--no-rear-lamps`, `--no-signal-spill`, `--vehicle-signal-lights` / `--no-vehicle-signal-lights`, `--no-phys-sky`, `--no-shadows`, `--no-ao`, `--no-ssr`, `--no-contact-shadows`, `--no-bloom`, `--no-lamp-spread`, `--no-far-street-light`, `--no-fair-cumulus`, `--no-haze-medium`, `--no-far-haze`, `--no-far-filter`, `--no-sky-ground-light` |
| Quality-tier & lighting overrides | `--no-cascade-blend`, `--no-far-shadows`, `--no-ambient-volume`, `--no-ground-bounce`, `--no-probe-grid`, `--no-light-shadows`, `--no-light-shadow-moving`, `--no-headlight-shadows`, `--no-lit-fog`, `--no-smooth-time`, `--no-shadow-slope-bias`, `--stable-car-shadows` / `--no-stable-car-shadows` (stabilised near-cascade depth, 60 Hz C0 refresh, slope bias, geometric vehicle shadow normals, and steered-tyre contact exclusion; `--no-stable-car-shadows` restores the prior staggered cascade behaviour), `--no-grime`, `--no-street-life`, `--no-stand-ins`, `--no-surveyed-furniture`, `--no-tree-basins`, `--no-photo-finish`, `--no-facade-clutter`, `--no-kit-detail`, `--no-stucco-variety`, `--no-wall-palette-v2`, `--no-stucco-storey-heights`, `--no-front-walk-floor`, `--enterable-houses` / `--no-enterable-houses`, `--house-plans` / `--no-house-plans`, `--skirt-normals` / `--no-skirt-normals`, `--no-shop-light`, `--no-car-detail`, `--no-look`, `--no-water-wind-texture`, `--no-water-lean`, `--no-water-glint`, `--no-aaa-buildings`, `--no-skyline-{aerial,bounce,brdf,detail,field}`, `--no-shade-fill`, `--no-night-indigo`, `--no-leaf-tint`, `--no-leaf-sky-wrap`, `--no-building-clouds`, `--no-facade-glass` |
| World & Streets groups | `--no-structures`, `--no-tunnels`, `--no-bridge-detail`, `--no-street-pbr`, `--streetscape` / `--no-streetscape`, `--auto-merge` / `--no-auto-merge`, `--procedural-signs` / `--no-procedural-signs`, `--streetscape-traffic-laws` / `--no-streetscape-traffic-laws`, `--streetscape-look` / `--no-streetscape-look`, `--aged-signs` / `--no-aged-signs`, `--streetscape-far-lod` / `--no-streetscape-far-lod`, `--structure-weather` / `--no-structure-weather`, `--no-road-wear`, `--no-pavement-age`, `--no-street-survey`, `--no-street-tapers`, `--no-bikeways`, `--no-survey-parking`, `--no-midblock-crossings`, `--market-brick` / `--no-market-brick` (Market Street's footways from The Embarcadero to Octavia Boulevard in the surveyed red brick herringbone, standards entry `sidewalk-paving-sf-market-street`; on in the play look; off: scored concrete, as before), `--market-corridor-look` / `--no-market-corridor-look` (opt-in, off by default, in every quality tier, and in `--play` / `--play-look`; 1:1 vlog-referenced Market Street corridor lookdev across Embarcadero–3rd St: edge-aligned skyline building frames in `eo-landmarks::skyline` fixing collinear-vertex PCA twists on Federal Reserve Bank / Southern Pacific / One Market Plaza, two-tone limestone-colonnade and salmon-terracotta Southern Pacific Building and precast-fin reflective curtain-wall Hyatt Regency, pale poured-concrete F-Market tramway trackbed, hunter-green enamel and metallic-brass JCDecaux Morris kiosk with backlit poster drum and curved glass vitrine, terrain-conformed Market-aligned 4K honed granite forecourt plazas with 1.25 m sage-slate border runner in `eo-landmarks::market_street_detail` (leaving `CITY_GENERAL` / `cc0_ground` folded out for 0.00 ms city-wide shader cost), removal of empty concrete tree-well rings and downtown granite-plaza crack weeds in `eo-props`, dusty rose-terracotta 4K herringbone brick, weathered cool blue-grey SF asphalt, and grazing Beaux-Arts window reveals / Fresnel curtain-wall clarity behind `SF_MARKET_CORRIDOR_LOOK`; `--no-market-corridor-look` restores the previous output), `--lot-surface` / `--no-lot-surface` (opt-in: the open-air car parks' paving, stall rows and CBC accessible spaces, eo-street `lots`), `--no-lot-oil` (with `--lot-surface`: no oil drips under the stalls), `--lot-cars` / `--no-lot-cars` (opt-in, with `--lot-surface`: parked cars in the lots' stalls at the kerbs' occupancy, eo-props `lots`), `--kerb-stalls` / `--no-kerb-stalls` (opt-in, parking plan P10: the metered kerbs' parallel stalls marked, a stall per single-space meter of the SFMTA inventory, T and L marks at CA MUTCD 3B.27's sizes on the parking lane's line, eo-street `kerb_stalls`; the kerb's parked cars in them, eo-props `parking`), `--garage-structures` / `--no-garage-structures` (opt-in: the registry's multi-storey garages as open-deck parking structures, eo-kit `garages` and archetype `parking-structure`: ramps between the decks at the approved 15 % grade, aprons and driveways from the street to each portal's deck, a hill garage's upper streets entering on upper decks (through a throat in the storey below where the street stands under the deck) and its bays walled up to the hillside, the ground deck moved up to a storey where that lets more portals in, eo-render `kit::plan_kit_building`; the terrain inside each garage's footprint cut out of the drawn terrain and the collision heightfield, `--no-garage-excavation` to leave it, eo-render `kit::garage_terrain_cuts`; `--garage-lights` (opt-in) the decks' luminaires, lit at all hours and sized to the CBC's least egress light (1 fc, `garage-egress-illumination`), their lenses glowing and, near the eye, their light on the storey under them, and past their reach (the eye's own deck far off, the decks seen from the street) each storey's deck fill, an even ceiling of their mean light (their flux over the deck, eo-kit `parking_structure::deck_fills`) with the deck's bounce onto the soffit, `--no-garage-deck-fill` to leave the far decks dark, and inside a garage storey the outdoor ambient (sky, ground lobe, bounce) is scaled by the open sides' share (`gl_enclosure`), `--no-garage-enclosure` to leave the outdoor ambient unattenuated, `--garage-cinematic` / `--no-garage-cinematic` (on with `--garage-structures` / `--garage-lights`: directional open-bay raking sidelight, motivated ceiling LED pools and soffit wash, burnished concrete roughness and saw-cut slab joints, 4 mm near-field contact AO, and unlifted indoor glare; `--no-garage-cinematic` restores the pre-lookdev output), `--garage-grime` / `--no-garage-grime` (on with `--garage-structures`: aged concrete cracks, mortar patches, rust/efflorescence leaks, seepage puddles, floor drain grates, flaking traffic paint, lobby chewing gum, weathered bollards/bins, 3D wind-trap litter, column corner guards, fire cabinets, clearance bars, and convex ramp mirrors; eo-render `garage_clutter`), eo-render `garage_lights`; the decks and the roof deck in bare cast-in-place concrete (`deck-concrete`, on the `dirty_concrete` scan in painted mode `#9a968f` with cure mottle, directional aisle tyre tracks and stall-centered oil drips from `garage_stalls::layouts` via `cc0_decals`, `--no-garage-floor-decals` for cell-grid oil pools alone, `--no-garage-patina` to disable interior painted-concrete patina (column base grime, bumper scuffs, soffit formwork mottling, worn stall paint, and suppression of exterior precast V-grooves on interior beams/columns), `--no-garage-floor` to restore the earlier `concrete_floor_worn_001` `#8f8b84` scan and flat-roof seams, eo-render `cc0` & `cc0_decals`) with every stall the cars use painted, 4 in white (`lot-stall-line-width`), the street's marking white, `--no-garage-deck-finish` for the membrane and no paint, eo-render `garage_stalls`; with the finish each drive aisle's direction arrows, CA MUTCD's 18 ft Type I lane-use arrow on the aisle's centre line, one each way near its upstream end (`garage-aisle-arrows`, approved for use off the road), `--no-garage-arrows` to leave them out; the columns along both edges of every drive aisle at the stall lines, a column bay (three stalls) apart, never in an aisle, and where a garage's paint is photographed (`scripts/world-data/sources/sf-garage-survey.json`: 833 Mission St) its stall lines and arrows in the photographed colour (yellow) and each level's columns in its colour over a white base, `--no-garage-pillars` for the plan's own column grid and white paint, eo-render `garage_stalls::place_pillars`; a surveyed garage's car-share and reserved bays (833 Mission St: four car-share bays by the main entrance filled in the coloured-pavement green, twelve reserved bays on decks 1 and 2 by the entrances; counts and places INFERRED: SFMTA lists the uses, not the bays), their words (CAR SHARE in white, RESERVED in the lines' colour) cut as a stencil from the sign art's Overpass Bold at 12 in (`garage-bay-stencil-height`, approved), `--no-garage-bays` to leave every stall alike, eo-render `garage_stalls::paint_bays`, eo-props `stencil`; a garage's decks from what is recorded where its height is only the area's guess (any footprint over 2,600 m2 had become 9 decks): a surveyed count first (833 Mission St: 6 storeys and the roof, from its builder's account and photographs), then the registry's levels, a measured height, the assessor's storeys (at most 10), `--no-garage-recorded-levels` for the guess, eo-kit `garages::deck_count`; each garage's stair and elevator cores, towers set in its longest wall (one near each end, at most 60 m apart; the lift cores nearest the middle: 833 Mission St's three from its six elevators, else one from three storeys up), block walls from the ground to a headhouse over the roof, on every deck a face with its doors (a lift core's two lift doors and a stair door) painted in the level's colour where surveyed, the cores and their doors' aprons kept clear of parked cars, the column grid and the luminaires, each lift core's lobby kept 3 m deep with steel pipe bollards in the level's colour along it, an ELEVATORS sign over its lift doors (white Overpass letters raised off a teal plate, eo-render `garage_stalls::letter_signs`), a bin between them and a green exit sign over the stair door, as the garage's photographed lobby has, and over the middle lift core's roof door the aerial photograph's curved canopy on two posts; `--no-garage-cores` to leave them out, eo-kit `parking_structure::{place_cores, build_cores}`; each storey's ceiling as built: the soffit in its own concrete under every slab, ramp and the roof (painted white where photographed, `painted-concrete`: 833 Mission St), not the deck's worn floor drawn upside down; a downstand beam at every column, square to its aisle, across the stall rows behind it to the column back to back with it (or a wall, a core or the ramp strip), reaching past the column's aisle face (833 Mission St: 1.2 m, photographed) and stopping there, the aisle's middle flat, its underside at the garage's posted clearance where surveyed (833 Mission St: 6'-8", SFMTA's page), else the facade slab edge's depth; along one side of every aisle a run of 6, 4 and 2 in pipe and two 1 in conduits on strut trapezes hung on rods every 12 ft, the 6 in pipe's couplings every 21 ft; each row of luminaires joined by 3/4 in conduit with a box at each turn, and any luminaire under a beam or a run moved the least that clears it; the services leave the meshes past 65 m and the beams past 170 m (833 Mission St's near mesh: 99k to 204k triangles); `--no-garage-ceiling` for the bare slab, eo-render `garage_ceiling`; (a kit material painted after its `@`, `painted-white@c9a03a`, is drawn as its base material in that colour: eo-kit `pipeline::material_tint`; before, the game drew every such paint as the fallback material, white; the garages' paint is laid on `painted-concrete`, the columns', lines', bays' and lobby walls' alike, and the bollards' on painted steel, each tint divided by its base's own colour so the surveyed colour is what draws: on `painted-white`, the timber trim's paint, the columns drew as painted wood); in play, single player only, the decks, ramps and aprons are driven on and the walls, guards and columns stop the car, eo-app `garage_decks`; with `--lot-cars` cars on their decks clear of the ramps and aprons, eo-app `garage_cars`), `--no-pavement-repairs`, `--gutter-pan` (opt-in: the gutter pan from the standards table, `gutter-pan-state-highway` 2 ft at 8.33 %, in place of the options file's 0.45 m and 10 mm; the kerb face stays 6 in over the invert, the walk follows it down 41 mm; eo-street `options::set_gutter_pan`), `--no-surveyed-junction`, `--no-signals`, `--no-signal-light`, `--pole-lamps` / `--no-pole-lamps` (on by default: the cobra heads on the utility poles light the street and their lens is lit; they are the only lamps on a street whose lines run overhead, where the walk stands none, eo-props `overhead::OverheadPole::lamp`; off draws the heads dark), `--no-props2`, `--poster-hoardings` / `--no-poster-hoardings`, `--wall-meter-model` / `--no-wall-meter-model`, `--no-beaver-house`, `--no-house-*`, `--no-house-glazing`, `--no-interior-lighting` |
| Material micro-shadowing (opt-in, off in every tier and the play look) | `--micro-shadow` / `--no-micro-shadow` (eo-render `micro_shadow.rs`, `look_light.wgsl` `// sf:MICRO_SHADOW+`): the scanned surfaces' occlusion, the same factor each already applies to its indirect light (the scan over its set's mean), narrows the sun's and moon's direct light, diffuse and specular, by `saturate(abs(n.l) + 2 ao^2 - 1)` (D. Chan, SIGGRAPH 2018 Advances in Real-Time Rendering), so mortar joints, paver gaps and stone pits lose the low sun; the city's near pipelines only (the walls, the ground and street scans, the landmark and park scans, the structures' formwork). Off, no line of it is in any shader |
| Streetscape (opt-in) | `--streetscape` / `--no-streetscape` (off by default; opt-in worldwide `eo-streetscape` Phase I topology, Phase II per-tile street/junction/sidewalk meshes, `StreetContract`, and roadside zones). Sub-switches under `--streetscape`: `--auto-merge` / `--no-auto-merge` (Phase I safe near-miss endpoint snapping; on by default under `--streetscape`, `--no-auto-merge` disables), `--procedural-signs` / `--no-procedural-signs` (S7 procedural traffic sign generation & `eo-props` fill behind SF's surveyed inventory; on by default under `--streetscape`, `--no-procedural-signs` disables), `--streetscape-traffic-laws` / `--no-streetscape-traffic-laws` (streams full `StreetContract` approach controls, signs, signal heads, rail crossings, keep-clear boxes, ramp meters, and crossbikes into `eo-sim`; on by default under `--streetscape`, `--no-streetscape-traffic-laws` disables), `--streetscape-look` / `--no-streetscape-look` (auto-enables layout-driven AAA street/sidewalk PBR, physical seam-contact shading, Embarcadero verdigris-teal signal mast arms, `--aged-signs`, `--real-paving`, `--matte-lane-paint`, `--market-brick`, lit trolley wires, and wet taillight streaks under `--streetscape`; `--no-streetscape-look` restores prior shading), `--aged-signs` / `--no-aged-signs` (compile-time shader guard `SF_AGED_SIGNS` + `eo-props` `signs::set_aged_signs`: physically grounded weathered traffic, street-name, and storefront signage — deterministic per-instance seed, chalky matte aluminum edge oxidation, steel bolt/clamp downward iron-oxide rust streaks, directional UV/coastal solar fade preserving CA MUTCD legibility, top-rim rain-drip soot, reach-height `< 3.0 m` stickers/scuffs, roughness-first PBR & wear-modulated night retroreflection, brushed aluminum backs with mounting-channel shadow & city inspection decals, galvanized post patina, and subtle deterministic standalone sign-post lean `<= 1.5°`; auto-enabled under `--streetscape` with `--streetscape-look` unless `--no-aged-signs` is passed; also usable standalone via `--aged-signs`; off by default on `medium` so `SF_AGED_SIGNS` compiles completely out with `0.0 ms` overhead), `--streetscape-far-lod` / `--no-streetscape-far-lod` (off by default: static far/coarse street tiles and city-wide far startup sweeps — HLOD far districts/cells, distant trees, corridor tram/palm seating, hill outcrops, and shop lights — use the fast default street builder while near street meshes, near/mid buildings, near props/signs/signals, collision, and `StreetContract` stay 100% `eo-streetscape`; `--streetscape-far-lod` forces full `eo-streetscape` solves on far/coarse tiles and city-wide far sweeps) |
| Nature & Yards groups | `--no-foliage-light`, `--no-street-trees`, `--no-arbor`, `--arbor2` / `--no-arbor2`, `--arbor-fit` / `--no-arbor-fit`, `--grown-trees` / `--no-grown-trees` (opt-in), `--palm-leaf-albedo` / `--no-palm-leaf-albedo` (opt-in), `--leaf-fall` / `--no-leaf-fall`, `--no-leaf-pbr`, `--no-tree-impostors`, `--no-tree-impostor-shadow`, `--photoreal-impostors` / `--no-photoreal-impostors`, `--no-tree-keep`, `--no-tree-sizes`, `--no-tree-species`, `--inventory-trees` / `--no-inventory-trees` (opt-in in every mode, the play look's included, until its play-look captures and bench are taken; `--no-street-trees` turns it off too: the 5,008 DataSF inventory trees the 2026-10-20 list export lacks, most planted since 2023, appended to the list after the export's own, which keep their ids and take their walk seats first; the names the export skipped in whole, Cordyline australis and its 84 unnamed records, are left out; eo-props `inventory_trees`), `--tree-walk-room` / `--no-tree-walk-room` (opt-in in every mode, the play look's included, until its play-look captures and bench are taken; `--no-street-trees` turns it off too: a list tree whose seat leaves the tree kind's 0.95 m through route short of the band's outer edge, on a walk narrower than SF's minimum sidewalk for a street tree, `street-tree-basin-sf.minSidewalkForTrees` 2.286 m, takes its through route on the walk paving the street draws behind that edge, to the first building footprint, at most out to that minimum; with `--survey-parking` it places the Valencia Street row between 20th and 21st; eo-props `furniture::set_tree_walk_room`), `--species-table` / `--no-species-table`, `--allometry-fix` / `--no-allometry-fix`, `--young-trees` / `--no-young-trees`, `--species-lod` / `--no-species-lod`, `--no-ground-plants`, `--no-basin-plants`, `--no-kerb-plantings`, `--no-crack-weeds`, `--no-wall-ivy`, `--no-yard-detail`, `--no-water-detail`, `--no-underwater-habitats`, `--no-landmark-access` |
| Golden Gate Park | `--no-golden-gate-park` disables the site. `--no-park-materials` disables the park turf, forest-floor, asphalt footway, lake and bridge-stone shaders. `--no-park-trees` restores the previous woodland tree selection. `--no-park-canopy` disables the measured crown placement independently. Opt-in `--park-habitat` fits overlapping crowns with `--park-canopy` and streams emergent plants, bank thickets and woodland undergrowth with ground cover enabled. `--no-park-habitat` restores the previous planting. Opt-in `--park-polo-track` with `--park-materials` selects the measured pale asphalt finish on the two Polo Fields cycling-track ways. `--no-park-polo-track` restores the earlier asphalt finish. Opt-in `--park-aerial-ground` with `--park-materials` shades lawns and trail interiors at aerial pixel sizes using the one-metre ground material observations and their filtered lower resolutions. `--no-park-aerial-ground` selects the previous shading. Opt-in `--park-margins` samples the same trail edge on the tread and surrounding ground, grades natural banks against lake levels, and varies crown growth along the measured canopy axes. `--no-park-margins` restores the previous surfaces and crowns. Opt-in `--park-crown-views` draws the distant surveyed woodland from side, oblique and overhead views of the near meshes, aligned with each measured crown. `--no-park-crown-views` restores the original distant canopy. With the measured crowns (`--park-canopy`), the hill parks' lidar trees draw no distant card inside the surveyed park outline, as the near tier and the lattice's cards already leave them out, so past 270 m the west end draws the surveyed crowns' far cards alone (`eo-app` `props/lidar_trees.rs` `far_cards`; at most the 5,190 ggp-west lidar trees' cards, of 16,187 placed, left out, by the measured-trees test with nothing blocked; the load prints how many it leaves out; `--no-tree-variety`'s broadleaf keeps its card, as the near tier keeps its model). `--no-park-far-dedupe` keeps them, as before: up to 5,190 lidar far cards inside the outline among the surveyed crowns' own, 4,826 of those trees within 15 m of a surveyed crown. Opt-in `--park-ground-cover` with `--park-materials` uses the mapped overhead cover and open-ground vegetation index for turf, litter and understory. With `--park-trails` it also dresses the exposed trail margins. `--no-park-ground-cover` restores the former terrain and trails. `--no-park-conservatory` restores the earlier Conservatory, kiosks and garden. `--no-park-trails` disables the additional mapped paths. `--no-park-widths` selects the original street and path widths. `--no-park-lake-optics` restores the original water surface. |
| Native street grass | `--native-street-grass` is on in play and `--play-look`. Red fescue grows in tree basins, planting strips and open verges. California oatgrass joins it on open verges. Each clump reserves room across cell boundaries. `--no-native-street-grass` restores annual bluegrass and curb-joint weeds. The ground plant switches still control which sites are populated. |
| Ground plants (stage V8; on in the play look) | `--basin-plants`, `--kerb-plantings`, `--crack-weeds`, `--wall-ivy` (all four with `--ground-plants`; eo-props `ground_plants`, eo-render `props_lib2/ground_plant_models.rs`, eo-app `props/ground_plants.rs`): the street's ground plants, each grown by a seeded plant generator (one growth rule per form: trifoliate, rosette, tuft, cushion, litter, mat, upright, strap, spikes, mound, succulent, vine) from the species table `eo-props/data/sf-ground-plants-v1.json` (built by `scripts/world-data/build-sf-ground-plants.py` from the SF Plant Finder export, PDDL, and cited descriptions; NOTICE beside it), a pool of up to 12 variants a species (stem, leaf and flower counts, branching, lean, size, bloom, colour), each instance its variant from a lattice colouring so no two neighbouring plants of a species are one mesh, plus its own scale, turn, lean and leaf tint. Basins: Bermuda buttercup (flowers January to April), dandelion and plantain rosettes, annual bluegrass, fallen leaves. Kerb plantings: the trees the DataSF list sites `Sidewalk: Curb side : Yard` or `Property side : Yard` stand in a soil bed as wide as the walk leaves beside its clear path and frontage zone (`sidewalk-throughway-zone-sf`, `sidewalk-frontage-zone-sf`, `sidewalk-furnishing-zone-sf`), planted with agapanthus, Mexican bush sage, rosemary, lavender, ceanothus, red valerian, aeonium and alyssum. Crack weeds: moss, annual bluegrass, dandelion, sow-thistle, alyssum, plantain and valerian in the gutter's joint, the curb's back joint and at the wall's foot, denser where the street's PCI (`sf-pavement`) is poor. Wall ivy: patches on a share of the facades along the walks, leaves to 70 m, a mask sheet to 100 m. Bloom follows `day_of_year`. Planted in the props' 32 m fine cells (to 104 m); geometry only (no alpha test), the meadow's materials, so the props shader is unchanged when off. On in the play look (`--play`, `--play-look`; the owner's word of 2026-11-29), off elsewhere unless asked and in no quality tier (the default `medium` frame is unchanged); each `--no-<part>` and `--no-ground-plants` (in the play look; elsewhere the last word wins) restore the frame before |
| Life & Camera groups | `--no-crowd`, `--people-gait` / `--no-people-gait`, `--hero-locomotion` / `--no-hero-locomotion` (on in `--play` and `--play-look` when `external/hero-motions` is present, falling back gracefully when absent; off in plain `medium` and `--play --bench` without `--play-look`; 6-layer continuous 60 fps motion-matching player locomotion retargeted from 120 Hz HOLD Vicon mocap with calibrated heel/toe sole bones + CMU jump supplement, 8-regime 36-D bucketed pose search, distance-matched braking stops, C1 spring inertialization, gait-aware hand/finger articulation, orientation warping, spine-distributed banking/pivot lean/SF hill posture/gaze lead, and single-pass soft-knee + two-phase heel/toe-ball world foot-locking IK on a live 55-joint player bone palette; wired across Rocketbox, `--player-dna`, `--human-generator --shared-skeleton`, and `--connect`; `--no-hero-motions-cache` forces a rebuild of its disk cache), `--npc-hero-gait` / `--no-npc-hero-gait` (on in `--play`, `--play-look`, and `--crowd` when `external/hero-motions` is present; off in plain `medium` and `--play --bench` without `--play-look`; 4 distinct walking types — `HoldWalkStroll`, `HoldWalkEveryday`, `HoldWalkConfident`, `HoldWalkBrisk` — and 4 distinct running types — `HoldRunEasyJog`, `HoldRunTempoJog`, `HoldRunUrgent`, `HoldRunSprint` — extracted from multi-performer 120 Hz HOLD Vicon mocap in `external/hero-motions` with exact C1 loop closure, medial-palm finger articulation, and soft-knee stance grounding baked into slot 0 for street NPCs and the player's baked fallback at 0.000 ms extra GPU cost), `--no-rocketbox`, `--no-rocketbox-motions`, `--lounge` / `--no-lounge` (on by default; `eo-agents` `CookOptions::lounge_motions` / `motion::LOUNGE_ROLES`, `eo-net` `Emote::{LieBack,LieSide,LieStomach,SitLounge}`, `eo-app` `play.rs`/`net.rs`/`dolores_visitors.rs`: baked ground-lounging loops, `L`/`5..8` player lounging controls, and slope-aligned Dolores Park lounging visitors; `--no-lounge` restores the pre-lounge cook/cache key and upright visitor fallback), `--no-car-finish`, `--no-cine-camera`, `--camera-hue` / `--no-camera-hue`, `--no-blender-camera`, `--no-test-character`, `--no-car-door-animation`, `--no-contact-physics`, `--no-pedestrian-physics`, `--dog-physics` / `--no-dog-physics`, `--no-traffic-street-plan`, `--no-traffic-passing`, `--no-traffic-model-footprints`, `--no-traffic-recycle-spread`, `--no-osm-way-tags`, `--no-traffic-lane-openings`, `--no-traffic-bend-braking`, `--no-traffic-contact`, `--car-signals` / `--no-car-signals`, `--traffic-incidents` / `--no-traffic-incidents`, `--traffic-emergencies` / `--no-traffic-emergencies`, `--injury-fx` / `--no-injury-fx`, `--fleet-v4` / `--no-fleet-v4` |
| NPC life (included in daily life) | `--npc-life` / `--no-npc-life`: persistent residents round the camera (eo-sim `life`), each with a home, a job and errands from the semantic place index (eo-data `places`: every building's ground-floor use, the parks and lots, the landmark viewpoints), walking footway A* routes and driving lane A* routes that obey the signals (`routing`), owning a car of a body class by wealth and work that parks in a legal kerb stall planned by eo-props (`stalls`, every dimension and setback from the California standards table; the props' parked car in a held stall is left out), entering venues with slots and queues (`venues`; 21 Beaver St. when the house is loaded), and meeting others through a relationship graph with sight and hearing: greetings, chats, conflicts, bystanders (`social`), children and companion dogs among them; off-sight and around-the-corner sidewalk spawning with inward flow bias and smooth curved corner paths (`eo-sim`); handheld props in their hands (the bag, basket, cart, cup, briefcase, phone and umbrella of `public/assets/props/handheld/`, built by `scripts/assets/build-handheld-props-v1.py` and the unbranded smartphone by `scripts/assets/build-smartphone-blender.py`, hash-verified at load), their clips from the Rocketbox repertoire (angry talk, laughing, holding a bag, pushing a trolley, drinking, sitting, doors, umbrellas) and an angry walk. Companion kill switch `--npc-fade` / `--no-npc-fade` (defaults to `--npc-life`; compiled out behind `SF_NPC_FADE` in `agents_draw.wgsl` and `agents_shadow.wgsl` when off): screen-space Interleaved Gradient Noise dither fade-in for live spawns and doorway exits/entries (`eo-agents` `feed.rs`, `eo-render` `agents.rs`). Use `--no-npc-life` to disable resident simulation independently of vehicle visuals |
| Leashed dogs (with `--npc-life`) | `--npc-dogs` / `--no-npc-dogs`: with `--npc-life`, the residents' companion dogs are the skinned French bulldog (eo-agents `creatures::BULLDOG`, cooked from `public/assets/animals/bulldog-lod*.glb`, each hash-verified at load) instead of the box dog: walking, running or standing in its idle by the leash-follow's speed (it breaks into the run 10 % above the geometric mean of its two clips' own speeds and drops back 10 % under it: 0.85 and 0.69 m/s for the bulldog, so it trots beside a walking owner), its loop advanced by the ground it covers over the clip's own stride, and always on a 1.8 m leash from its owner's right hand to its collar, hanging in a parabola of the leash's length (eo-agents `feed::leash_points`; eight stretched segments, eo-render `AG_CREATURE_STRETCH`); a dog whose owner is not drawn is not drawn. Animals are eo-render's third agent class (`CLASS_CREATURE`): culled in tiers of their own (8/25/60/90 m for a 0.2 m body, scaled by body size; caps 8/32/96/160), casting into the nearest cascade only, never shaded or lit as a car. Without the bulldog's files the box dog is drawn as before. `--no-npc-dogs` keeps the box dog whatever its place on the line; without `--npc-life` it does nothing. Not in any tier, `--play` or `--play-look` (they leave `--npc-life` off); `--connect` accepts it and does nothing |
| Dog rigid-body physics (`--play`) | `--dog-physics` / `--no-dog-physics` (interactive `--play` with `--npc-life`; on by default when dogs are drawn, `--no-dog-physics` restores kinematic leash placement): simulates nearby companion French bulldogs (`eo-player::dog_contact::DogBodies`) as dynamic rigid bodies with realistic mass (`11.5 kg`), capsule/box inertia, ground friction, player/vehicle/pedestrian collision impulses, and taut elastic leash springs attached to the owner's hand (`eo-agents::feed::DogSlot`) |
| Rock pigeons (off everywhere; `--play-round3` turns it on in `--play` / `--play-look`) | `--pigeons` / `--no-pigeons`: rock-pigeon flocks only where rock pigeons live. eo-app `fauna.rs` builds a 32 m habitat grid on a load thread (piers and wharves, BART/Muni stations, plazas and pedestrian ways, food-dense frontage, park lawns; none in woodland; the terms checked offline against iNaturalist sightings by `scripts/fauna/check-pigeon-habitat.py`, whose data is never shipped), and eo-sim `fauna::Pigeons` runs the flocks on the world clock: 4 to 30 birds a flock within 360 m of the focus (200 at most), walking and pecking on the ground by day, walking off when the player on foot comes within 6 m and flying up within 4.5 m (2.5 m in busy places), perching on eaves 20-90 s and coming back; none on the ground at night, fewer in rain. The feed draws each bird as the rock pigeon of `public/assets/animals/` (eo-agents `creatures::PIGEON_CLOSED` on the ground, `PIGEON_OPEN` taking off, flying and landing), stood on the drawn ground. Off by default, in every quality tier, in `--play` and in `--play-look`; off, no habitat is built, no layer runs and the simulation's and feed's output is as before; `--connect` accepts it and does nothing |
| American crows (off everywhere) | `--crows` / `--no-crows`: American crow (*Corvus brachyrhynchos*) family groups strictly where crows forage, nest and roost in San Francisco. eo-app `fauna.rs::build_crow` builds a dedicated 32 m crow habitat grid covering only unpaved vegetated park lawns, meadows, athletic fields, golf courses, cemeteries and gardens (≥ 2,000 m²) within ~96 m of tall trees or woodland-edge canopy (Golden Gate Park, the Presidio, Lake Merced, Dolores Park, the Panhandle, Alamo Square, McLaren Park, etc.; excluding piers, paved plazas, treeless residential streets and deep unbroken forest interiors), with home/roost perches placed high in actually drawn tall tree crowns (`PERCH_TREE`: drawn `eztree` park trees, hill-park LiDAR trees, DataSF mature street/park trees ≥ 6.5 m, and Golden Gate Park's LiDAR canopy `golden-gate-park-canopy.bin.gz` when `--park-canopy` is enabled). eo-sim `fauna::Pigeons::new_with_species` runs small family groups (2 to 7 crows) on the world clock: ~65 % foraging on open turf and ~35 % sentinel-perched in their home trees by day, naturally flying patrols between lawns and home trees (`10-12.8 m/s`, `3.8 Hz` flap rate), walking off at `8.5 m` and flushing into home trees at `6.5 m` (`4.2 m` in busy parks), and roosting entirely in tall trees at night. The feed draws each bird as the American crow of `public/assets/animals/` (eo-agents `creatures::CROW_CLOSED` grounded/perched, `CROW_OPEN` taking off, flying and landing, built by `scripts/assets/animals/run-crow-v1.py`), and `eo-audio::animals` plays spatialised CC0 crow caws (`fsd-182090-bird`, `fsd-348192-bird`, `fsd-389609-bird`) and deeper wingbeats. Off by default, in every quality tier, in `--play` and in `--play-look`; off, no crow habitat is built and the simulation, feed and audio are as before; `--connect` accepts it and does nothing |
| Animal sounds (with the animals) | `--animal-sounds` / `--no-animal-sounds`: while dogs (`--npc-life`), pigeons (`--pigeons`) or crows (`--crows`) are drawn, their sounds play from their clips (eo-audio `animals`). A dog's paws tap on each touchdown of its walk and run (four and six strides a loop, at any pace: the cue is where it is in its stride), its barks, sniffs, the Pee stream and spurts, the Poop strains, drops and back-kicks, the Flip whoosh and landing and the SlideDown slide, landing and shake at the times its clips were animated to (eo-agents `feed::DogSound` carries each drawn dog's clip and time; a dog first heard part-way through a clip plays only what follows); the nearest three within 10 m breathe (pant while running). A flock going up claps its wings once together (louder with more birds), whirrs while it flies (the nearest two flocks), flutters landing, and coos (pigeons) or caws (crows, plus an alarm caw on takeoff) from the ground or tree perches; with `--pigeons` the unseen pigeon calls drop to a quarter. The dog's CC0 clips ship in `public/assets/animals/sfx` (`native/assets/animal-sounds.json`); its paw steps, landings, slide and claw scrapes are the owner's own clips, made with a sound generator whose terms forbid handing them out as loose files, so they are never in this repository: they are read from `external/animal-sfx` (`EO_ANIMAL_SFX_ROOT`; `native/assets/animal-sounds-owner.json`), which `python3 scripts/assets/animals/build-animal-sounds-v1.py --fetch` fills from the private asset store (`EO_ASSET_REMOTE`, a folder or an rclone remote such as an S3 bucket). Without them the steps tap with the shipped running paws and the landings, slide and scrapes are silent. Every clip is checked by size and SHA-256 and joined to the bank only while an animal is drawn; the pigeons' and crows' are the bank's CC0 bird recordings. Off, or with no animal drawn: the bank, the director and the mix are as before |
| Taking cars (on in interactive single-player) | `--car-theft` / `--no-car-theft`. On foot, press F within 2.5 m of the body of a parked or slow vehicle. This includes curb spaces, lots, filling stations and traffic. The car keeps its body and paint. F exits and lets you get back in. Vehicles already under player control, bicycles and boats have priority. Traffic must be moving at most 4.5 m/s, or 0.5 m/s with `--vehicle-entry` for the walk to the driver’s door. The path must be clear. This does not transfer server vehicles in `--connect`. |
| Player and NPCs (default in local play) | `--npc-interact` / `--no-npc-interact`. In interactive `--play` the 24 nearest walkers within 14 m get dynamic bodies. Bumps go to the simulation so residents can react with `--npc-life`. Enables `--pedestrian-physics` unless overridden later with `--no-pedestrian-physics`. |
| Near-field hero people (on in `--play` / `--play-look`; opt-in in quality tiers) | `--npc-hero` / `--no-npc-hero`: the people within 16 m of the camera (12 closest in-frustum slots; 22 m / 64 slots on `--quality hyper`) posed live each frame (eo-agents `pose_pool`: foot IK on the slope, upper-body layers for a held prop with the props' hands after the IK, look-at and gaze, getting into and out of a car through its door hinge, and with `--npc-life`'s residents' cars a driver seated at the wheel under the roof), with the 67 ARKit and viseme blendshapes and a facial controller (`morphs`: blinks, saccades, speech, the sim's emotions), their LOD 0 cooked with 1024 px head, hair and body maps (2048 px on hyper), tangents, skin thickness and material roles (the library's cook and cache key change only with it), and drawn by their own pipelines (eo-render `people_hero`: skin with a viewport-bounded two-pass separable subsurface blur skipped when no hero stands within 12 m, wet cornea and iris, Marschner hair (R, TT and TRT lobes), wrinkles, fuzz and stubble shells, per-hero precomputed street ground bounce, and a 64 px street reflection and SH9 bounce probe round the nearest hero within 8 m); granular kill switches `--no-people-live-pose`, `--no-people-hd-head`, `--no-people-morphs`, `--no-people-sss`, `--no-people-eyes`, `--no-people-hair-hq`, `--no-people-hero-cast`, `--no-people-wrinkles`, `--no-people-fur`, and `--no-hero-probe` (and their positive forms) override individual parts; `--portrait-dof` / `--no-portrait-dof` adds, with it or `--player-dna` and under the camera model, the depth of field focused on the nearest hero's eyes (a camera choice that blurs the frame behind the hero, so never part of `--npc-hero`, off everywhere); the crowd leaves those people out of the camera view and the first cascade (`AGENT_HERO_CLAIMED`, compiled in only with it). The residents the sim marks as hero candidates draw a close-up cast of avatars with HD heads and morphs. The textures and heads of `public/assets/characters/hero/` are original procedural work built by `scripts/assets/build-hero-head-v1.py` (MIT, digests in their provenance). On by default in `--play` and `--play-look` (`--no-npc-hero` disables it); off by default in plain runs (`medium`), every `--quality` tier, `--bench`, `--play --bench`, `--ui`, and `--connect`; off, no hero shader, buffer or pass is made, nothing of it loads and the frame is as before |
| Local cast (opt-in) | Add `--metahuman-actor [DIR]` to `--human-generator --human-body`. Supply a licensed collection in DIR, `EO_METAHUMAN_ACTOR` or `external/metahuman-actor`. Supply one to eight distinct heads, each with one assembled look, a verified 4K head, 2K body, eye surfaces and measured scalp. Each model goes to a different eligible adult in view and stays with that walker as the camera moves. `--no-metahuman-actor` restores the ordinary population. |
| Fitted crowd (opt-in) | Add `--metahuman-crowd [DIR]` to `--human-generator --human-body`. Supply a verified 1K collection in DIR, `EO_METAHUMAN_CROWD` or `external/metahuman-crowd`. The native loader checks all parts and keeps one outfit per head. If the default directory is absent, generated walkers remain available. An explicit path, a broken link or a partial installation still fails validation. With the same library and seed, the walker key selects a matching body and appearance independently of camera and join order. The player, children and assigned citizens keep their own models. When `--metahuman-actor` is also installed, the generator reserves matching reference heads for it. Check `rendering.agents.metahuman_crowd` for installed models and live slots. `--no-metahuman-crowd` restores generated walkers. |
| Character recipes (opt-in) | With `--human-generator [SEED]`, `--human-recipes` cycles compatible bodies and garments across 24 faces while preserving the player slot. It also fits face proportions to the seed for the optional resident collection. In local play, named roles follow the first surviving spawn IDs in order. Explicit portrait shots can select a nearby subject by camera. With `--npc-hero --people-wardrobe`, the fitted residents use the same top, sleeve and trouser dye at every raster detail level. Ray hits use the same dye on supported hardware. Shoes and trim keep their authored colours. With `--human-closeup`, generated bystanders use the same three distance budgets as fitted residents. The player keeps the original tiers. `--no-people-wardrobe` disables the dyes. `--no-human-recipes` restores the authored pairings and disables the network birth key. |
| Adult proportions (opt-in) | Add `--human-proportions` to `--human-generator SEED --human-body` to vary adult height, frame, chest, waist, hips, seat, shoes, muscle, fat and definition. Body and face shapes are cooked on the existing binds. The player slot keeps its authored shape. For an installed `--people-portrait` actor, set `npc/portrait.actor_height_m` (1.48–2.05 m), `actor_frame` (−1 masculine to +1 feminine), `actor_chest`, `actor_waist`, `actor_hips`, `actor_seat`, `actor_shoe` (−1 to +1) and `actor_muscle`, `actor_fat`, `actor_definition` (0–1, artistic controls). Restart to recook. Use the same settings and seed across clients. `--no-human-proportions` restores the generator's original shapes. |
| Fitted resident variants (opt-in) | With the optional resident pack, use `--human-generator SEED --human-body --human-recipes --human-proportions --npc-hero --people-portrait --resident-variants`. Fit a second frame and garment where the pack supplies both outfits. The two versions share their face maps and motion library. Both occupy mesh memory. The principal actor keeps a separate role. `--no-resident-variants` retains one frame per head. Match the seed, packs and these launch flags across clients. |
| Generated motion library (opt-in) | Use `--human-generator --human-motions` to retarget the installed walks and standing actions to the generator's 55 joints when cooking the library. The fitted actor and generated cast keep their original binds. Missing packs use the generated cycles. `--no-human-motions` restores those cycles. `--shared-skeleton` takes precedence and changes the bind. |
| Network residents | Use `--human-recipes` on the server and on each `--connect` client. Use the same generator seed, assets and hair settings on every client. A local server inherits the switch. The region, birth page and ordinal identify a walker independently of the server's transport ID range. Older servers fall back to the transport ID. The first births on the original spawn page can use `--metahuman-actor` in cast order. A role stays absent while that birth is out of view. With `--npc-hero --people-portrait`, connected clients can pose nearby walkers locally. Gameplay stays on the server. |
| Generated clothing in ray hits (opt-in at launch) | Add `--rt-wardrobe` to original generated people and a traced pass on ray-query hardware. Both baked and current poses use the raster top, trouser and shoe dyes. Rays retain the compact atlas on skin and hair. Patterned shirts use their base dye because ray hits lack bind coordinates. `--no-rt-wardrobe` restores the legacy RGB tint. |
| Live fitted pose for ray tracing (opt-in at launch) | Add `--metahuman-trace-pose` to the fitted actor with `--npc-hero --rt-scene-match`, the skin part enabled and a traced pass on supported hardware. The first reduced triangle mesh gathers its retained vertices from the same live, morphed skin the camera uses. `trace_skin_dispatch.live_vertices` counts those vertices. A missing pose, source map or binding uses the existing animation fallback. This path keeps the reduced topology and baked colours, and does not trace individual hair strands. `--no-metahuman-trace-pose` restores the baked pose. |
| Live hand contact (opt-in) | With live poses and handheld props active, `--npc-carry-grip` seats the groceries below the handles and aligns the right hand with the loops or the cup sleeve after animation blending. This covers nearby residents and ambient walkers, including the selected actor. Distant walkers retain baked poses. `--no-npc-carry-grip` restores the original prop and pose. |
| Measured actor proportions (opt-in) | Add `--metahuman-fit [DIR]` to the single-actor profile to load matching rest measurements from DIR, `EO_METAHUMAN_FIT` or `external/metahuman-fit`. A mismatched cast, surface or licence digest fails the import. The same 55 joints drive the body, clothes and groom. Check `fit_sha256` and `stature_m` in actor status. `--no-metahuman-fit` restores the original cast. |
| Fitted face (opt-in) | With `--metahuman-actor --people-portrait`, add `--portrait-sculpt` to soften the jaw and chin, round the cheeks and narrow the individual brow fibres on compatible heads. Set `npc/portrait.actor_contour` from 0 to 1 and `npc/portrait.actor_brow_width` from 0.5 to 1, then save and restart. The preset uses 1 and 0.60 respectively. `--no-portrait-sculpt` leaves the original face and brows untouched. This setting is independent of hair and resident body recipes. |
| Lip stain (opt-in) | Add `--portrait-tint` to a measured `--metahuman-actor` with `--people-portrait`. Set `npc/portrait.actor_lip_tint` live between 0 (original material) and 1 (full strength). Pigment and gloss follow the fitted skin, wetness and expression in the close view. `--no-portrait-tint` disables the treatment regardless of the layer. |
| Hairstyles (opt-in) | With `--human-generator`, `--portrait-hair` selects a stable mix of original hair, a bun, a side-part bob, a short crop and a ponytail. Set `npc/portrait.hair` to `source` (default), `bun`, `side-part`, `crop`, `ponytail`, `waves`, `lob`, `varied` or `all` for the cast. Use `all` or `--portrait-hair-all` to include the wavy bob and side-swept long bob in the mix. `--no-portrait-hair-all` restores the earlier mix when a layer requests `all`. An explicit cut still wins. `npc/portrait.actor_hair` overrides just the `--metahuman-actor` walkers, with or without `--metahuman-fit`. The cuts follow measured scalp guides for portrait actors. Fitted residents use the same shapes bound to the crown, temples and forehead of each head. City overrides world. For example, use `earth_apply` with `{"at.city/sf":{"npc/portrait.hair":"varied","npc/portrait.actor_hair":"bun"}}`, then call `earth_restart`. Use `settings.save` and `--settings-layer <file>` to keep the selection across launches. `--no-portrait-hair` forces the original styles even with overrides. |
| Checking the cast | Inspect `rendering_status.agents.metahuman_actor.members` for each model, selected cut, reduced mesh, speech rig and current `uploaded` record. A null `uploaded` means the live pass has no instance of that actor. The top-level fields describe the first model, used by `"frame":{"npc":"portrait"}` captures. Check `trace_skin_dispatch` separately for the selected ray mesh and pose. For another pedestrian, use `"frame":{"npc":"face","walker_id":7}` with the full numeric ID from the crowd capture, keeping the starting camera, time and step count. Drop the count limit for framing. The receipt records the final model, outfit, scale and whether that walker received a live pose. |
| Close-up hair | `--strand-hair` enables the nearest eligible live head's strand groom when the collection includes one. `--no-strand-hair` disables the strand pass. |
| Transparent strands | With `--strand-hair`, `--strand-depth-order` sorts the measured scalp from back to front in the single-sample resolved pass. `--no-strand-depth-order` restores file order. |
| Close-up shadows | `--people-inset-shadows` adds a local shadow map for live high-detail heads. `--no-people-inset-shadows` leaves only the ordinary scene shadow path. |
| Live portraits (opt-in) | Add `--people-portrait` to `--npc-hero` with live poses, HD heads and high-quality hair. Verified heads can use extra speech controls with morphs. Measured bodies shift weight at rest. The closest visible groom shares a projected fibre limit with `--strand-hair`. With `--human-closeup`, original generated walkers can use live eyelids, skin detail and smaller meshes as their heads recede. With `--human-generator`, `npc/portrait.live_poses` limits live poses to two by default. Adjust this live from 1 to 64 people, capped by the active tier. Other walkers keep their baked motion. `--no-people-portrait` restores the original controls, mesh selection and strand budget. Changing this setting requires a restart. |
| Close-up eyes | `--people-eye-chart` reads iris placement from the authored globe UVs on heads with the eye occlusion mesh. `--no-people-eye-chart` uses the packed optical axes. Both use the current eye pose. |
| Generated player and people (on in play through the measured defaults) | `--human-generator [SEED]` uses original skinned figures for the player and crowd. The default seed is 42. `--no-human-generator` restores the previous cast. `--no-human-generator-cache` forces a fresh cook. See [Generated people](#generated-people). |
| Close-up anatomy (opt-in) | Add `--human-closeup` to `--human-generator 42 --human-training --human-sculpt` or use `--human-body` for daily clothing. It refines the eyelids, hairline, complexion and finger bends. `--no-human-closeup` restores the prior sculpt. The `original_human` example accepts both switches. |
| Sculpted anatomy (opt-in) | Add `--human-sculpt` to `--human-generator 42 --human-training` or `--human-generator 42 --human-body` to change the skull, jaw, neck, shoulders, hands and legs on the same skeleton. `--no-human-sculpt` restores the previous geometry in that outfit. The `original_human` example accepts the same sculpt switches for the editable export. |
| Body shape (on in play through the measured defaults) | With `--human-generator`, add `--human-body` for fitted street clothing, or `--human-training` for a close-fitting sports kit. `--no-human-training` returns the fitted cast to street clothes. `--no-human-body` restores the original proportions and wardrobe. |
| Digital-human player and people (off everywhere) | `--player-dna [ID]` / `--no-player-dna`: the people cooked from the unified digital-human pack (`external/human-dna/generated`, `EO_HUMAN_DNA_ROOT`; inputs fetched by `scripts/setup-assets.py --only human-dna`, the pack built by `scripts/blender-humans/build_all.py` in Blender), with its own `HUM1` cache, the player one of them through the same live poses (`ID`: a preset's name or index, or a seed in decimal or 0x hex; none, the first preset), their 4K skins, wardrobe and `.eohair` strand hair (eo-render `people_strands`). The Rocketbox people when the pack is absent or does not verify. Meant with `--npc-hero` (alone it draws the pack through the hero renderer's strand and skin parts only). On in play through the measured defaults, off in plain runs, in every quality tier, in `--play` and in `--play-look`; off, the library's cook, its cache and the player's body are as before |
| Walkable Bay Market (on in `--play` / `--play-look` since the blind review of 2026-12-05) | `--supermarket` / `--no-supermarket` (eo-app `supermarket.rs`): the walkable supermarket at 182 2nd Street (SF building 79377222, 2nd and Howard) on its footprint, its floor flush with the Howard Street walk: the shell and its doors, 46 fixture and goods GLBs placed 3,592 times (gondolas, coolers, produce islands, deli, checkouts, carts, signs and the goods on them; about 3 million triangles) with 512 px UV0-mapped albedo, normal and ORM maps (`authored::F_UV0_MAPS`: their layers after the shore rock's and before the house's in the kit texture array; draw.wgsl reads the model's material in `vs` for its UV0 and samples the maps in `shade`), its 37 practicals as tube lights in the light gather (shop_lights.rs `INTERIOR_TUBE_*_KIND`, lit day and night without `--shop-light`; sky_lights.wgsl `lt_interior_shop`), sliding doors that open for the player and the walkers within 6 m, its own floor, walls and fixtures as collision, the street props off its floor and doorway, its opaque meshes in the traced scene with `--rt-gi` or `--rt-reflect` (rt_scene.rs `set_traced_models`), and with `--npc-life` the residents shopping in it (eo-sim `venues::bay_market_layout`). Every file is hash-verified at load against `public/assets/buildings/supermarket/*.provenance.json` (MIT, built by `scripts/blender-buildings/supermarket/` and `scripts/assets/build-supermarket-v1.py`). Its shader code sits behind `// sf:SUPERMARKET` and `ShaderFeatures::supermarket` (the world's: on only with the market loaded); off, every shader, uniform and buffer is as before and nothing loads. Off by default, in every quality tier, in `--play` and in `--play-look`; `--connect` accepts it and does nothing |
| Fuel station on 19th Avenue (on in play) | `--gas-station` / `--no-gas-station` (eo-app `gas_station.rs`): the hand-built fuel station on the 45.5 x 38.2 m lot at 19th Avenue and Lincoln Way, in place of the two records the city data carries there (the canopy `267730627` and the shop `267730623`, claimed from the kit and the far layer): a 12.3 x 16.2 m canopy (12.3 m along 19th Avenue, 16.2 m east-west) with a white, yellow and red fascia and its posted 16 ft clearance, square grey columns with double-sided bay-number plaques and an Emergency Fuel Shut-Off station, two north-south islands with U-shaped crash hoops, yellow bullnose curbs and full squeegee/towel valets, four double-sided 1:1 commercial California fuel dispensers (`asset_fuel_dispenser.py`), a 23.5 x 8.5 m, 6.0 m-tall convenience store with stocked interior, an attached drive-through car wash over OSM tunnel `1357099403` (`parts_carwash.py` & `asset_carwash_machine.py`), an 8.2 m price pylon at the 19th Avenue and Lincoln Way corner, a kerbed planter with clipped hedge and vent risers along Lincoln Way, south parking bays with EV chargers, and a two-surface California forecourt (poured 4K concrete fueling/UST pads vs seamless 4K weathered asphalt driving apron). It stands on the canopy record's own outline, the phantom assessor footprint `ds16949` is left out, the lot's terrain and lot-internal service ribbons are clipped cleanly (`eo_street::set_site_openings`), and every exterior surface routes through 4K CC0 PBR scans (`eo_render::cc0::kit_class()`, including opt-in ambientCG 4K machinery/clutter sets in `GAS_STATION_SETS`, plus 4K BC7/BC5 UV0 signage/graphics via `eo_assets::cc0::cook_uv4k_cached`). The GLB is hash-verified at load against `public/assets/buildings/gas-station/gas-station.provenance.json` (MIT, built by `scripts/blender-buildings/gas-station/build_gas_station.py`). Off by default, in every quality tier, in `--play` and in `--play-look`; `--connect` accepts it and does nothing |
| Aged coastal signage shader (active with `--gas-station`; off otherwise) | `--aged-signs` / `--no-aged-signs` (eo-render `look.rs` `SF_COASTAL_AGED_SIGNS`, `draw.wgsl` `// sf:UV0_MAPS+`): directional San Francisco coastal sign-aging pass on vertical UV0 signs when `--gas-station` is active (sun-side UV chalking on south/west faces, north-side damp runoff patina, world-space salt/mineral grazing-angle roughness breakup & micro-bump, and uneven aged fluorescent/LED acrylic diffuser falloff at night). Compiled out completely (`const SF_COASTAL_AGED_SIGNS: bool = false;`) when `--no-aged-signs` is passed or `--gas-station` is off. The same `--aged-signs` / `--no-aged-signs` switch also drives the streetscape's weathered signage (`SF_AGED_SIGNS`, row Streetscape) |
| Surveyed commercial site driveways (active with `--gas-station`; off otherwise) | `--site-driveways` / `--no-site-driveways` (eo-street `SiteDriveway`, `set_site_driveways`, `driveway.rs`, `mesh.rs`; eo-app `gas_station::surveyed_driveways`): global SF DPW Standard Plan 87,171 commercial driveway curb-cut, concrete crossing with curved two-way tire-track wear and saw-cut expansion joints, flush sidewalk frontage apron, overlapping narrow service-stub yielding, driveway-throat prop exclusions, and adjacent SFMTA red bus-zone curb + concrete bus pad (read from `CaStandards`). Disabled with `--no-site-driveways` for matched A/B comparisons; no-op when no site registers driveways |
| Procedural sound cues (off everywhere) | `--audio-cues` / `--no-audio-cues` (eo-audio `synth.rs` and `cues.rs`, eo-app `audio.rs`): 14 short clips synthesised in memory when the sound starts, with no file and no download: a key fob's lock chirp, a car door opening and shutting, the market's sliding doors, a checkout scanner's beep, a trolley's rumble, the market's room tone, and voices for chat, laughs, scoffs and arguments (a breathy buzz through two moving vowel formants, heard but not made out). Each is made at a -3 dBFS peak and given the bank's gain rule (write-audio-manifest.mjs): one-shots at -22 LUFS, the trolley loop -24, the room tone -28, within +-18 dB and never past -1 dBFS (`synth::LEVELS`, measured again by the tests). They play where they happen: the `AUDIO_EVENT_*` flags of `--npc-life`'s residents and their cars, read once per simulation step, a source's repeats waiting 0.9-2.4 s (`HORN_ANGRY` plays nothing: the traffic already sounds that car's horn); with `--supermarket`, its sliding doors starting to move (`--play`) and its room tone round a listener inside. Without `--npc-life` or `--supermarket` nothing sounds: main's crowd and traffic set no flag. Off by default, in every quality tier, in `--play` and in `--play-look`; off, no clip is made, the director holds no cue state and the mix is as before; `--connect` accepts it and does nothing |
| Market interior shading (on in play through the measured defaults, off in plain runs) | `--interior-pbr` / `--no-interior-pbr` (with `--supermarket`; inert without it): inside the market's enclosure (`look::InteriorEnclosure`, nine lanes of the look uniform no shader read before) the outdoor sky, rim and wet film sealed out, the store as the reflection environment, the practicals as linear tubes (representative point) with a screen-space contact shadow, a clearcoat on the honed terrazzo and glossy goods with anisotropic streaks, the bottles' rim thickness and sparkle, 4 mm..45 cm contact occlusion within 10 m (inside the enclosure only), and with `--rt-gi`/`--rt-reflect` the traced enclosure and practicals (rt_scene.wgsl `rt_in_interior_*`, its 1.95x diffuse lift, the honed floor's mirror lobe). Its code sits behind `// sf:INTERIOR_PBR` and `LK_INTERIOR_PBR` (the city's general class and blend pass only); off, the frame as before. On in play through the measured defaults, off in plain runs, in every tier and the play look |
| 7th & Harrison underpass (off everywhere) | `--underpass-dressing` / `--no-underpass-dressing` (eo-props `underpass`, eo-app `underpass.rs`, eo-render `props_lib2/chain_link_models.rs`): the first dressing slice of one hero site, the lots under the I-80 viaduct at 7th and Harrison Streets. The OSM fence ways along the three lots under the deck (`native/eo-props/data/underpass-7th-harrison.json`, built by `scripts/world-data/build-underpass-site.py` from the bbbike OSM snapshot of 2026-11-29; ODbL, NOTICE beside it; a fence without OSM's `fence_type` is INFERRED chain link) are drawn as Caltrans Type CL-6 chain link from the street-standards table (`chain-link-fence-cl6`: Standard Plan A85, 2026; `chain-link-fabric`: Daly City Section 02445, secondary): galvanised round-pipe line posts at no more than 10 ft, gate posts either side of each OSM gate's 12 ft opening (the leaves not drawn), and fabric panels between the posts that follow the ground at the 2 in clearance. The 2 in diamond mesh and the top and bottom tension wires are the props shader's (`pr_chain_fabric`, compiled in only with the switch: its `// cl:` block): each pixel kept by the share of it the wires cover, against a dither the temporal anti-aliasing resolves. Black windscreen hangs on the fence's segments along the southwest side of 7th Street (the site file's `windscreen`, from 2025 street imagery; the fabric and the screen on the street's face there, elsewhere on the side away from the lot): a gridded panel whose sag is geometry (props_instance.wgsl `pr_ws_sag`: a belly between the posts and scallops between 24 in grommets, INFERRED product sizes), with tie wrinkles, faded patches and road dust in `pr_windscreen`. Each piece carries the sky it sees past the viaduct's decks (eo-app `sky_visibility`: 32 cosine-weighted rays against `level_envelopes_at`, about 1.5 s on the props loader thread) in its instance `pad`, on its ambient light, since the props' shading has no occlusion of its own from a deck overhead. The posts and the screen cast into two sun cascades, the bare fabric casts none, and none of it is in the traced scene. Drawn in the yards' off-street props block. Off by default, in every quality tier, in `--play` and in `--play-look`; off, the library, the shaders and the instance block are as before |
| Traced light refinements (on in `--play` / `--play-look` since the blind review of 2026-12-05) | `--rt-refine` / `--no-rt-refine` (with `--rt-gi` or `--rt-reflect`; inert without them): near-camera ray offsets, shadow-ray starts (6 mm) and history and filter tolerances that keep shelves, sills and kerb lips; emissive materials lighting (0.55, with a soft knee) and in the reflections; a GI firefly cap of 18 (was 14); a rough reflection's cap by its roughness and a smooth surface's emissive contrast kept; no reflection filtering below roughness 0.11; a normal-aware composite upsample; a cool sky floor in the traced shade outdoors. General, not the market's: its code sits behind `// sf:RT_REFINE` in rt_scene, rt_gi, rt_reflect and rt_composite; off, the traced frame as before. Off by default, in every tier and the play look |
| Unified reflections (on in `--play` / `--play-look` with `--glass-rt`; off elsewhere) | `--unified-reflect` / `--no-unified-reflect`: classifies all reflective surfaces from physical roughness, metalness, glazing, clearcoat and wetness (`lk_refl_class`) and routes off-screen specular through a shared sky + volumetric-cloud + 2.5D skyline-field + sharp local-probe resolver (`lk_unified_env`); removes the `0.152` glazing roughness blur floor (`fa_glazing`, glass clearcoat); lifts the `n.y < 0.6` vertical-surface ban in SSR (`sky_ssr`, `sky_ssr_cine`, `sky_sr_ssr`); adds off-screen skyline heightfield reflections to Bay water (`w_skyline_reflect`), aligns car glass/paint reflections (`agents_draw.wgsl`), and adds analytic sea-level water hits + directional glass hit reflections in `--rt-reflect`. Its code sits behind `// sf:UNIFIED_REFLECT` / `// sf:UNIFIED_REFLECT_ALL` and `SF_UNIFIED_REFLECT`; off, every shader and the default frame stay as before. Off by default, in every tier and the play look |
| Window sunlight & dielectric glass (on in `--play` / `--play-look` with `--glass-rt` or `--hybrid-rooms`; off elsewhere) | `--window-sunlight` / `--no-window-sunlight`: projects real exterior sunlight (`look.key_dir`, gated by exterior `lk_shadow` and cloud transmittance) through each 3D window aperture onto interior room floors, walls, mid-cards, curtains and blinds (`rm_ws_eval_point` across `rm_atlas_room`, `rm_room`, `rm_office_floor`, `rm_shop_pane`) with solid-angle sky fill and warm sunlit room bounce; switches clean window glass to pure dielectric transmission (`s.albedo = 0`, single double-pane `F0`, no duplicate `0.152` clearcoat halo) with transmitted daylight radiance in `rm_emit`. Its code sits behind `// sf:WINDOW_SUNLIGHT` and `SF_WINDOW_SUNLIGHT`; off, the frame is as before. Off by default, in every tier and the play look |
| True 3D glass reflections (on in `--play` / `--play-look`; opt-in in tiers) | `--glass-rt` / `--no-glass-rt`: upgrades hardware ray-traced reflections (`rt_scene`, `rt_reflect`, `rt_composite`) and transparent building glass (`blend_pipeline`) for crisp full-resolution architectural glass reflections of real 3D opposing facades, near streets, trees, vehicles, clouds, Bay water and distant >420 m skyline silhouettes from any viewing angle: writes per-pane bowed glass normals and glass classification into `GSlot::N`, dispatches a full-res tile-culled glass ray trace (`rr_trace_glass`) with 1:1 compositing, traces transparent (`F_BLEND`) building glass inline via `@group(2)` ray queries with Fresnel alpha compensation, fixes FiDi curtain-wall & Victorian/Blender glass optics, and removes `PG_GLAZING_FLOOR` in `probe_grid.wgsl`. Automatically activates `--rt-reflect`, `--unified-reflect` and `--window-sunlight` (plus `--rt-refine` when explicitly passed on the CLI; never forces `--rt-gi`). Sits behind `// sf:GLASS_RT` / `SF_GLASS_RT` (folded out of props, agents, far layer and streets); off, every shader and the `medium` default frame stay unchanged. On by default in `--play` and `--play-look` (`--no-glass-rt` disables it); off in plain runs and `--quality` tiers unless passed |
| Hybrid 3D interiors (on in `--play` / `--play-look`; opt-in in tiers) | `--hybrid-rooms` / `--no-hybrid-rooms`: two-tier citywide architectural interior system pairing real instanced 3D Tier A rooms behind ground-floor and lower-storey openings within 56 m with an upgraded 24-room Cycles-baked dual BC7 parallax Tier B atlas (`rm_atlas` @ binding 30 + `rm_atlas_nrd` @ binding 37) across upper storeys and distance. Tier A (`eo-kit::interiors`, `eo-assets::interiors`, `eo-render::hybrid_rooms`) partitions qualified `RUNG_NEAR` openings into `ObjectKind::Kit | BLEND_BIT` glass (keeping full index slices in `rt_pending` for opposing-building RT reflections), GPU-culls rooms in `hzb+cull-late` (frustum + `< 56 m` + HZB), renders parametric inward-facing architectural shells plus 8 unstretched Blender 3D furniture cluster GLBs (`public/assets/interiors/kits/*.glb`, hash-verified via `hybrid-rooms-v1.provenance.json`) lit by real cascaded sun shadows (`lk_shadow`), sky fill, sunlit floor bounce GI, `lk_ao`, `sky_local_lights_ao`, and per-room practical lamps, and crossfades smoothly into Tier B over 44–56 m (combinable with `--glass-rt` for inline hardware RT reflections over real 3D interiors). Sits behind `// sf:HYBRID_ROOMS` / `SF_HYBRID_ROOMS` and a dedicated `|hybrid-rooms-v2` kit tile cache tag; off, every shader, cache key and the `medium` default frame stay unchanged. On by default in `--play` and `--play-look` (`--no-hybrid-rooms` disables it); off in plain runs and `--quality` tiers unless passed |
| Windows: glass, rooms and night light (on in `--play` / `--play-look` since the blind review of 2026-12-05) | `--window-glass` / `--no-window-glass`: each kit, authored and skyline-tower pane (landmarks_surface.wgsl `LM_PANE_*`; off, the towers' panes tilt 0.8-1.26 degree at random and the traced mirror breaks their picture into pane-sized pieces) sits within ~0.13 degree of its neighbours with a sealed unit's pillow bow and a tempered sheet's roller wave (`rm_pane_normal`, `rm_blender_pane_normal`), so a curtain wall reflects its street as one picture broken at the joints instead of a pane-sized checker; old glass carries a film (grime held along the bottom rail and corners, faint run-off, some panes cleaned) that weakens and hazes its reflection (`wg_film`, two hunks in `look_light.wgsl`'s glass branch); homes' sashes reflect as single glazing; an office floor's rooms, depth, blinds and lamps run by tenant zone, not by 3 m cell; lamps are 2700-4000 K by use, not saturated panels; by day a lit room's walls no longer glow; by night rooms spread over about 2.5 stops, and homes and shops show a lamp's shade and its pool (`rm_hybrid_room`). Compiled in only with the switch (`ShaderFeatures::window_glass`, `// sf:WINDOW_GLASS` in `rooms.wgsl` and `look_light.wgsl`; `eo_render::hybrid_rooms::window_glass_from_args`); off, every shader's text, pass and the frame are as before. Off by default, in every tier and the play look |
| Clear pane reflectance (on everywhere; acts with `--glass-rt`) | `--pane-reflectance` / `--no-pane-reflectance` (eo-render `rooms::RoomFixes`, rooms.rs `pane_igu_reflectance`, rooms.wgsl `rm_pane_igu`): a clear, uncoated kit pane (a home's or a shop's room, no metal coat, clear Tv or none: `glass-clear`, `glass-door`, `glass-shop*`) reflects as a clear insulating unit of float glass: each surface by Fresnel on n 1.52 (F0 0.0426), each 6 mm lite with its own back-and-forth light at Tv 0.89, then the two lites, 0.1425 head-on (Cardinal Glass Industries, bulletin CG09 12-2024: clear/clear 14-15 % visible reflectance outside). Transparent panes (Tier A, `draw-blend-rt`) had put the traced windows' own F0 0.098-0.108 through the two-surface sum, about 0.195 head-on for a shop, and now reflect less; opaque kit panes (the city glass) had taken 0.098-0.108 as the whole unit's head-on value and now reflect more. The opaque path keeps Schlick's curve on the head-on value, so at oblique angles it stays under the unit's (0.21 against 0.33 at 66 degrees from the normal). Tinted, low-e and coated glass keep their values. Off, the shader constant `RM_PANE_PHYS` is false and the frame is as before |
| Adaptive window reflections (opt-in with `--glass-rt`) | `--adaptive-glass` / `--no-adaptive-glass` lets four neighboring pixels share a mirror ray on a flat pane beyond 56 m when a pixel spans at least 5 cm. Nearby glass, transparent panes, frame edges, depth breaks and changes of normal keep independent samples. `lighting_passes_ms.rt_glass` times the architectural mirror compute pass separately from `rt_reflect`. Transparent panes still trace in the pass shared with water. |
| Glass history reprojection (opt-in everywhere; acts with `--glass-rt`) | `--glass-reproject` / `--no-glass-reproject` (eo-render `rt_reflect::glass_reproject_from_args`, sky_resolve.wgsl `rs_glass_prev_uv` / `rs_glass_history`, look.rs `BLEND_GLASS_RT_HOOK`, lib.rs `GlassHit`): the temporal anti-aliasing reads a glass pixel's history where its traced reflection was last frame as well as where the pane was. A pane mirrors the point it reflects to an image on the eye's ray, the hit's distance past the pane, so the reflection moves as that image does, not as the pane or the room behind it. The transparent panes store that distance (R32F, group 3 of `draw-blend-rt`; the storage write loses early depth, so the entry discards hidden fragments against the read-only depth first), the opaque glass reads it from its full-resolution trace, and the resolve weights the two histories by closeness to the current sample. The resolve skips the extra lookup for negligible parallax, samples the reflection once with bilinear filtering and rejects stale colour when both histories disagree with the current frame. Motion of the reflected object itself is still estimated from colour. Use `--no-glass-reproject` for the original temporal resolve. |
| Traced windows across the street (off everywhere, the play look too) | `--traced-windows` / `--no-traced-windows` (eo-render `rt_reflect.wgsl` `wg_window_hit`, `rt_reflect::traced_windows_from_args`; with `--glass-rt`, inert without it): in the traced glass reflection (`rr_trace_glass`) a window across the street is its own reflection of the street (traced once more within 110-150 m, a glint where it sees the sun) over its room (by day a 3-11 % daylight factor, a third with a blind or curtain at its own drop, some ceiling lights, lit shops at the street; by night floors lit in runs of rooms over ~2.3 stops and 2700-4000 K), not dark glass under the open sky's gradient or a 3 m hash of lit tiles, and a recessed shop front sees past its own building's outer plane (up to 3.5 m in front, `WG_SHELL_M`) to the street. Independent of `--window-glass`. Compiled in only with the switch (`ShaderFeatures::traced_windows`, `// sf:TRACED_WINDOWS` in `rt_reflect.wgsl`); off, the pass's shader text and the frame are as before. Off by default, in every tier and the play look; under review, no visual claim |
| City geometry (on in play through the measured defaults) | `--nanite-city` starts at the shot or resolved player position and admits resident buildings, model parts, generated kits and rigid landmark chunks from camera feedback with `--nanite-pages --nanite-lod`. Newly visible static chunks replay their exact source indices in the same 16 banks. They consume no fine pages. Moving lifts, clock hands, escalators, grove replacements, transparent and unsupported surfaces keep their own paths. `--no-nanite-city` restores the startup selection and the previous kit path without changing foliage. |
| Low grove plants (on in play through the measured defaults) | Add `--nanite-groves` to `--grove-trees --nanite-foliage --nanite-pages --nanite-lod`. A crown and trunk transfer together when their replacement is resident. `--no-nanite-groves` keeps the original near landmark draws. |
| Understory leaf shape (on in play through the measured defaults) | With `--nanite-groves`, `--grove-ovate` cooks folded, tapered blades on the native stems for the camera, shadow maps and ray queries. `--no-grove-ovate` keeps the original diamond leaves. Both shapes use the same residency and upload limits. |
| Modeled grove leaves (on in play through the measured defaults) | Add `--grove-transmission` with `--nanite-groves` and `--foliage-light` for diffuse transmission through resident tea-tree and understory blades. The sun uses the forward virtual page or cascade shadow. `--no-grove-transmission` restores opaque shading. Wind, geometry, bark and fallback crowns stay unchanged. |
| Native plant pages (on in play through the measured defaults) | `--nanite-foliage --nanite-pages --nanite-lod` uses virtual geometry at 1× world scale. `--no-nanite-foliage` restores the original prop and grass paths. Explicitly disabling shared or virtual geometry, pages or projected LOD also disables plant pages. The existing prop library supplies the models. Resident levels keep the original material and vertex addresses. While a detail group loads, each placement draws its own pinned parent. The distant impostor handoff and optional `--fig-assembly` keep their own controls. Lawn and mown grass share the current pose with the nearest sun cascade. Admitted plant pages also enable the existing plant height rule unless `--no-plant-cast-rule` or `--no-plant-detail` disables it. Eligible clumps must clear receiver bias and two near-cascade texels. Local and traced shadows retain their own caster policies. Shot JSON records `nanite_foliage` with inventory, sampled camera and shadow counts, misses and fallback status. |
| Wind motion in temporal history (on in play through the measured defaults) | `--foliage-velocity` / `--no-foliage-velocity` uses the existing prop velocity pass. TAA follows swaying leaves without treating them as newly visible objects. Motion blur uses camera motion for those pixels. The velocity target grows from four to eight bytes per pixel for a wind marker. The wider target is allocated only with this option. With `--motion-coverage` at native resolution, TSR uses the wind marker to distinguish subpixel leaf coverage from surfaces moving apart. Fast wind, parallax, reactive pixels and velocity disagreement limit history reuse. |
| Colored sunlight bounce (opt-in) | `--bounce-color` / `--no-bounce-color` uses diffuse surface color from the first far shadow ring. Requires sun bounce, ambient occlusion and far shadows, as in `--play-look`. Off restores the constant wall color and depth-only shadow map. |
| Traced leaf shadows (on in play through the measured defaults) | With `--rt-shadows`, `--rt-leaf-shadows` tests leaf texture alpha along primary sun rays. Reflections and secondary rays keep their coarse canopy shapes. `--no-rt-leaf-shadows` restores proxy shadows and avoids allocating the leaf geometry and masks. |
| Wind in traced leaf shadows (on in play through the measured defaults) | With `--rt-shadows --rt-leaf-shadows` and prop wind on a ray-query device, `--rt-wind-leaf-shadows` poses up to eight nearby single-mask leaf meshes within 16 m from their uploaded prop instances. Each fits 8192 vertices and 4096 triangles. Upload, model or build budget misses keep traced rest cards. `--no-rt-wind-leaf-shadows` restores all rest cards. Posed figs, opaque blockers, secondary rays and mapped sun and lamp shadows retain their own paths. |
| Real windows, in every region (on in play through the measured defaults, off in plain runs, the play look too) | `--real-windows` / `--no-real-windows` (eo-render `rooms::real_windows`, rooms.wgsl `rw_*`): by day a room is lit by the light its glass lets in and by its lamps in lux, blinds are set window by window (40 % of an office's glass on average), and the glass is as clean as city windows measure. What each kind of glass (home, shop, office, tinted, mirror) lets through and mirrors is data, the `glass/` records of `eo-assets/data/materials.json`, edited in the running game as `material.glass/home`; a copy of that table named by `EO_LAB_GLASS_TYPES`, or by an A/B job's `glass_types` toggle, is read again whenever it is saved, with no compile. Brings `--glass-detail`, `--window-daylight`, `--traced-windows` and `--pane-grid` (their `--no-` forms for the last two still leave them out), 8 % reflectance on far homes' glass, and rooms behind the glass of planet packages (planet/buildings.rs `window_frames`), which without it draw none. A package's frames are built as it loads, so a live toggle cannot add them. |
| Detailed window reflections (on in play through the measured defaults, off in plain runs, `--real-windows` brings them) | `--glass-detail` / `--no-glass-detail` (eo-render `rt_reflect::glass_detail_from_args`, rt_reflect.wgsl `rr_leaf_hit`; needs `--glass-rt` and `--rt-leaf-shadows`): the traced glass reflection shows the trees' own leaves instead of their closed stand-ins, and the walls' relief, and a pane's direction keeps three more bits an axis (look_common.wgsl `lk_pane_pack`), so a bowed pane no longer breaks its reflection into steps. |
| Open windows (on in play through the measured defaults, off in plain runs; lab toggle `open_windows`) | `--open-windows` / `--no-open-windows` (eo-render `window_openings`): with `--real-windows`, some windows stand open, by how each kind opens. How many follows the outdoor temperature, the hour and the building's use (homes: Rijal et al. 2018, equation 11; offices: Nicol 2001); which ones is a draw of the window and the day |
| Insect screens (on in play through the measured defaults, off in plain runs; lab toggle `insect_screens`) | `--insect-screens` / `--no-insect-screens` (eo-render `window_openings`): with `--real-windows`, many homes' windows have a screen, which changes what the pane passes and mirrors |
| Window frames (on in play through the measured defaults, off in plain runs; lab toggle `window_joinery`) | `--window-joinery` / `--no-window-joinery` (eo-render `window_joinery`): the sash or mullion round a pane, its putty or gasket line, its depth over the glass and its paint, for kit, region and authored windows. A pixel takes the exact share of its footprint the frame covers, so thin bars neither vanish nor break into dots with distance |
| Weather on glass (on in play through the measured defaults, off in plain runs; lab toggle `pane_weather`) | `--pane-weather` / `--no-pane-weather` (eo-render `pane_weather`): rain drops, runs and trails on the outer face by wind-driven rain on that wall (ISO 15927-3), drying from the top down; condensation on the inner face where it is colder than the room's dew point (ISO 13788) |
| Tower glass in its own grid (on in play through the measured defaults, off in plain runs, read at launch; the lab's `tower_glass` can then turn it off) | `--tower-glass` / `--no-tower-glass` (eo-render `tower_glass`): ceilings, blinds and the breaks between reflections follow the storeys and mullions measured from the facade's own geometry as it loads, not steps of 3.6 m and 1.5 m from the world's origin. A sheet without floor bands stays as it was |
| Far city in reflections (on in play through the measured defaults, off in plain runs, read at launch; the lab's `reflected_city` can then turn it off) | `--reflected-city` / `--no-reflected-city` (eo-render `reflected_city`): a mirror ray that leaves the detailed traced scene (420 m round the eye, 380 m along the ray) meets the far boxes of the real buildings, with storeys, bays and glass, instead of the 9 m height field. No other ray looks for them |
| Sun thrown by glass facades (on in play through the measured defaults, off in plain runs, read at launch; the lab's `facade_sun` can then turn it off) | `--facade-sun` / `--no-facade-sun` (eo-render `facade_sun`): with `--tower-glass` and `--real-windows`, tall glass facades throw sunlight onto the street and the buildings opposite, from the sun, the facade's plane and its measured reflectance. Nothing is baked or traced; a map of 16 m cells keeps the cost to pixels under a beam |
| Furnished rooms (on in play through the measured defaults, off in plain runs, read at launch) | `--furnished-rooms` / `--no-furnished-rooms` (eo-render `furnished_rooms`): the lived-in room set behind windows at twice the first set's detail; a home's room at its own size, and at night lit as its own lamps lit it when it was baked |
| People in the rooms (on in play through the measured defaults, off in plain runs; lab toggle `room_people`) | `--room-people` / `--no-room-people` (eo-render `room_people`): people behind the windows of homes, offices and shops, drawn beforehand from the engine's own street people and lit by the room. How many follows the hour. Seen from outside only |
| Window habits (on in play through the measured defaults, off in plain runs; lab toggle `window_habits`) | `--window-habits` / `--no-window-habits` (eo-render `window_habits`): lit rooms by the hour, lamp colours, blinds, curtains, shades and televisions from counted and published data (ASHRAE 90.1, the U.S. Department of Energy's survey of 2,100 households, the American Time Use Survey) in place of even draws. The far homes keep their three colour bands |
| Shades with folds (off; lab toggle `covering_relief`) | `--covering-relief` / `--no-covering-relief`, with `--window-habits` (eo-render `window_habits`): a shade in a home's window is cellular, pleated, a roller or Roman by the survey's installed shares (5, 5, 4 and 2 of 16), with its cells or folds, a round bar at its lower edge and the gaps at its sides, in place of one flat tone. The folds are lit by the pane's own sky, ground and sun on cloth that leans that way. Cell sizes are those sold; pleat, fold, bar, gap and lean are estimates. Past the distance where a fold is under a pixel it is its mean. Not yet seen in the game, cost not measured |
| Coated aluminium (off; lab toggle `coated_aluminium`) | `--coated-aluminium` / `--no-coated-aluminium` (eo-render `finish`): a dark aluminium keeps the colour of its anodic coat. The weathering gave every aluminium light grey oxide spots about 4 cm wide; on the near-black frames, posts and tower piers of the city they looked like flaking paint, by day and by night, in the picture and in its reflections. Bare and clear-coated metal weathers as before. AAMA 611 allows an architectural coat 5 Delta E of change in ten years; the reflectances between which a metal counts as coated (0.3 to 0.5) are estimates. No ray, no texture. Not yet seen in the game |
| View out of a window (on in play through the measured defaults, off in plain runs; lab toggle `window_view`) | `--window-view` / `--no-window-view` (eo-render `window_view`): with `--hyper-tonemap`, by day in a room: the sunlit street in the window keeps its contrast at a lower exposure instead of a white hole. A step of the display; no light is added |
| White balance indoors (on in play through the measured defaults, off in plain runs; lab toggle `indoor_white`) | `--indoor-white` / `--no-indoor-white` (eo-render `indoor_white`): with `--white-balance`, an eye inside a room is adapted to the room's lamps as far as CIECAM02 says for 300 lx, so a warm lamp stays 0.3 to 0.5 stops warm |
| Small glass in a room (on in play through the measured defaults, off in plain runs; lab toggle `room_glass`) | `--room-glass` / `--no-room-glass` (eo-render `room_glass`): a clock's face, a picture's pane or a glass on a table, in a room with windows, mirrors that room by a traced ray instead of the open sky |
| Rooms filtered for their pixel (on in play through the measured defaults, off in plain runs; lab toggle `room_pixels`) | `--room-pixels` / `--no-room-pixels` (eo-render `room_pixels`): the rooms behind glass take their picture level from the real angle of a pixel, so they stay sharp at 4K and through a long lens |
| Whole panes (on with `--window-joinery`; lab toggle `whole_panes`) | `--no-whole-panes` / `--whole-panes` (eo-render `whole_panes`): with `--pane-grid`, a window's glass is one smooth sheet. The shader does not know where a kit window's bars are and cut the glass by its size, so 32 % of the windows (7,533 measured) broke a mirrored line where no bar stands; now a pane's tilt changes from window to window and never in a step inside one. A tower's measured grid keeps its joints. The roller wave is left to offices and shops and no longer folds the picture beyond 22 m, and the rays that far panes share move with the frame. No ray more. Seen in the game on 2026-12-25 at castro, mission, SoMa, fidi, market and sunset: broken mirrored lines join up, the wide view hardly changes; no cost measurable at 1080p High (castro 25.8 and 24.8 ms, market 44.8 and 44.9, fidi 27.3 and 27.3, off and on, on a busy computer) |
| Even slats (on with `--room-pixels`; lab toggle `even_slats`) | `--no-even-slats` / `--even-slats` (eo-render `room_pixels`): a blind's slats are averaged over the pixel. Each frame tested one point of slats whose gaps are thinner than a pixel; the resolve then kept them only in the soft shade beside a window's frame, as a comb of dark teeth, and left the middle of the blind too bright. Slats of two pixels and less are an even tone, slats of five and more keep their lines. No ray, no texture. Not yet seen in the game |
| Lamp faces (on by default; lab toggle `lamp_glow`) | `--lamp-glow` / `--no-lamp-glow` (eo-render `lamp_glow`): a lamp's glowing face is as bright at night as the light its lamp gives, and shows in mirrors, panes and car paint. Off, a lamp's face is dark in every mirror |
| Shops people walk into (on in play through the measured defaults, off in plain runs) | `--walk-in-shops` / `--no-walk-in-shops`, `--cafe-life` / `--no-cafe-life` (eo-app `shops`, eo-sim `cafe`, `cafe_life`): with `--enterable-houses --house-plans` and `--npc-life`, a floor plan with a record of where its staff and guests go (`public/data/<place>/<plan id>.json`) is staffed by the residents' simulation. `--cafe-life` (lab toggle `cafe_life`) adds what guests do besides queueing and drinking |
| Glass pane alignment (opt-in) | `--pane-grid` applies common pane slopes across near and far buildings. `--no-pane-grid` restores the previous reflections. |
| Foundation panels (opt-in) | `--skirt-panels` shades recessed concrete panels on tall foundation walls with skyline detail. `--no-skirt-panels` restores the original bays. Independent of `--skirt-normals`. |
| Primary RT sun shadows (on in play through the measured defaults) | `--rt-shadows` / `--no-rt-shadows`: primary hardware ray-traced sun shadows over the full traced scene (`rt_scene`, `rt_shadow`, `rt_composite`, Metal with `EXPERIMENTAL_RAY_QUERY` only): exports unshadowed direct sun irradiance and raster CSM/contact visibility into `GSlot::K` (`Rgba16Float`, keeping combined RT MRT tile memory `<= 52 B/px <= 64 B/px`), traces a half-resolution 0.5334 deg physical solar-disc ray query against static city/streets/landmarks plus moving/parked vehicles, 5-pose pre-skinned pedestrians, expanded street props/signs/boats/fences, and dappled tree canopies (with every-frame dynamic TLAS refresh), denoises via velocity-aware temporal accumulation and 2-pass edge-aware a-trous filtering, and composites the exact energy-preserving shadow delta onto HDR color without double-shadowing. Reports `rt_shadow` in `lighting_passes_ms` and `rt.shadows` in bench JSON. Sits behind `// sf:RT_SHADOWS` / `SF_RT_SHADOWS` (folded out of props, agents, far layer and blend); off, every shader, G-buffer layout and the `medium` default frame stay unchanged. On in play through the measured defaults since 2026-12-03 (`--rt-shadows` turns it on): it had been on in `--play` and `--play-look`, where the traced sun lit pixels the raster map has in leaf shadow and cut straight-edged sunlit blocks into the tree shadows on the road (PR #49's street regression; `EO_RT_SHADOW_DEBUG=3` shows it); its proper fix is its own track |
| Shade fix (off everywhere) | `--shade-fix` / `--no-shade-fix` (`eo-render/src/shade_fix.rs`): the traced sun shadow (`--rt-shadows`) only darkens: `rt_composite.wgsl` clamps the traced visibility to the raster shadow map's (`// sf:SHADE_FIX`, one `min`, no new pass), so a crown missing from the traced scene or larger than its stand-in keeps its lacy raster leaf shadow instead of a straight-edged sunlit block, and the lawn under the Dolores palms keeps the shadow its blades already draw. With `--rt-shadows` the near city pipelines leave the screen-space contact term out of the sun and its raster floor (`// sf:SHADE_FIX&RT_SHADOWS`, `look_light.wgsl`): the traced pass draws contact-scale shadows, so the contact march's halo behind a walker's legs does not come back as a ghost. Also adds the park specimens (fan and date palms, plum, hedge, flax, weeping eucalyptus) to the traced scene, their leaves as foliage (the palms' fronds verbatim, as `Model::Palm`'s): traced trunk shadows and glass reflections. The forked park trees and tea trees stay out (the traced dynamic pool is full; test `pool_budget`). Off, both shader blocks are compiled out and the traced set is unchanged. Without `--rt-shadows` only the traced membership acts. On in play through the measured defaults, off in plain runs, in every tier and the play look |
| Generated walker clothing in live poses (on in play through the measured defaults) | With `--human-generator --npc-hero`, `--people-wardrobe` carries the accepted walker's outfit from the crowd onto the posed cloth. The optional fitted actor and source-authored wardrobe keep their own maps. `--no-people-wardrobe` restores the original live material. `rendering.agents.people_wardrobe_upload` reports assignments for accepted poses. `--rt-wardrobe` controls the separate ray-hit path. |
| Generated player in traced shadows and reflections (on in play through the measured defaults) | With `--human-generator`, a live player rig, `--rt-scene-match` skin and active rays, `--rt-player-lod` traces the close player's camera mesh using the same live palette. The nearest sun cascade and its virtual pages use that player's camera tier independently of traced slot pressure. The crowd, fitted heroes, farther cascades and local lights keep their caster tiers. Tracing pairs a vacant hero slot with the player's near slot inside the 24 MiB skin pool. A full hero tier, oversize mesh or insufficient triangle budget keeps the usual reduced mesh. `--no-rt-player-lod` restores the previous choice. Set `EO_RT_PLAYER_WITNESS=1` at launch on either side to sample the GPU camera assignment, scatter entry and opaque command alongside the trace job in `rendering.agents.player_trace_sample`. Only a current sample reports mesh agreement. The source frame, upload and palette identifiers distinguish delayed or retired work. Mesh agreement does not establish pixel visibility or facial expression agreement. |
| Traced scene matches the raster (on in play through the measured defaults, off in plain runs) | `--rt-scene-match` / `--no-rt-scene-match` (`eo-render/src/rt_match.rs`, `rt_skin.wgsl`): every traced pass (`--rt-shadows`, `--rt-gi`, `--rt-reflect`, `--rt-contact`, `--path-trace`) tests against what the raster draws. Part 1 (kit): under `--glass-rt` the traced scene stepped every kit tile down to its mid rung while the raster draws the near one, so a ray from a drawn pier or window recess started beside or behind its flatter traced copy (far windows traced black); the part traces the near rung where it is resident, as without `--glass-rt`. Part 4 (structures): the grade-separated roads (`--structures`) were traced at their static far level only while the raster draws the near level round the camera, so a drawn near column stood inside the far level's coarser one and its traced sun shadow covered it (the Stockton approach column); the part traces each near pack once its upload lands and leaves that LOD group's far level out while it is built. Part 2 (people): the traced people were one of five pre-skinned LOD3 poses and animals were not traced; the part poses the people within the skinned band (34 m) and the animals within theirs each frame with the raster's own `ag_pose`, at the level the sun shadow map draws them at, into 32 slots past the shared dynamic pool, each slot's BLAS rebuilt every frame with an identity transform (wgpu 30 has no refit). `EO_RT_MATCH_PARTS` picks the parts (1 kit, 2 people, 4 structures; default all). Off, the pool, the geometry table, the kit rung, the static cells and every pass are unchanged. No tier turns it on; on in play through the measured defaults |
| Light balance (off everywhere) | `--light-balance` / `--no-light-balance` (eo-render `light_balance.rs`): indirect light of the right amount and kind. Under the physical daylight the environment SH already holds the sunlit ground below the horizon (at the daylight's own albedo) and the ambient volume's ground bounce added the open ground's sun exitance a second time, so shaded walls, car flanks and soffits took 1.3-1.5x the indirect light an open field gives; with the switch the SH's own ground lobe's sun part leaves the share of the lower hemisphere the volume knows (as far as the volume kept the SH there) and comes back over the open ground's share (ambient.wgsl `amb_bounce`, eo-look `bounce::added_irradiance_balanced`): an open field's wall takes exactly the daylight's ground light, covered ground keeps only its sky-lit part, and only as far as the geometry itself faces down (up-facing ground whose shading normal tilts, asphalt's relief, keeps the light it had); and the ray-traced reflection is kept off the wet film on the ground (its single lobe at half resolution washed the drizzle-wet road light grey), which keeps its screen-space reflection, unified environment and streaks; near-mirror puddles stay traced. `EO_LIGHT_BALANCE_PARTS` (bitmask: 1 ground, 2 wet film; default all) picks parts for diagnosis. Inert without the physical daylight, the ground bounce, `--glass-rt` or a wet weather; off, nothing is compiled in (`// sf:LIGHT_BALANCE`) and every shader and frame are as before. Off by default in every tier, in `--play` and in `--play-look` |
| Tree crowns over the ground (off everywhere) | `--canopy-light` / `--no-canopy-light` (eo-render `canopy.rs`, eo-app `props/canopy_feed.rs`; the last of the pair wins): a 256 m map round the eye of the tree props' crowns (each crown a disc at its underside, its view factor at its leaves' opacity, Campbell & Norman 1998 ch. 15 with weathering.rs's leaf optics), rastered on a thread from the cooked props tiles as the eye crosses a 32 m grid; the occlusion pass and the screen-GI gather take the sky the crowns hide off an up-facing surface under them (the stronger of it and the screen-space occlusion) and add the sun their leaves scatter down, by day only. The screen-space occlusion finds a crown only where it is on screen and within its reach. Acts only where the occlusion pass runs (`--no-ao` leaves it out); the map is a 512 KiB texture and a 16-byte uniform. An earlier check of the first cut (PR #73) found no visible gain on the tree shade, so it is unjudged and stays off. Off by default in every tier, in `--play` and in `--play-look`; off, nothing is compiled in (`// sf:CANOPY_LIGHT`) and every shader and frame are as before |
| Traced car reflections (on in `--play` / `--play-look`; opt-in in tiers) | `--car-rt` / `--no-car-rt` (eo-render `agents_rt.wgsl`, `agents.rs` `car_rt_source` / `AgentsGpu::enable_car_rt`; with the traced scene, `--glass-rt` or another RT switch, and the cars' own pipelines, `--car-finish`; inert without them): on in `--play` and `--play-look` paired with `--car-rt-maps`, opt-in in every quality tier. In play the dog's ground marks (`--npc-daily`) sit after the people in the library, so the cars get their own pipelines, and trace, only with `--car-split` or `--car-sharp-reflections` (`marks_split`). Without `--car-rt-maps`, near cars (full within 30 m, none past 46 m) trace one ray per pixel from the paint's lacquer, thin glass and smooth bare metal against the traced scene with `ag_rt_coat_occ` / polyurethane Fresnel `F0 = 0.054` and `AG_RT_CROWN_GAP = 0.35`; `--no-car-rt` disables both `--car-rt` and `--car-rt-maps` so nothing is compiled or drawn |
| Starter car placement before spawning | `--clear-starter-parking` / `--no-clear-starter-parking` |
| Car pipelines per list (on in play through the measured defaults; CM1 of `Docs/CAR-MATERIALS-PLAN.md`) | `--car-split` / `--no-car-split` (eo-render `agents_car_split.rs`, agents_draw.wgsl `AG_FAM_*`): at attach the agent meshes' opaque and blended index ranges are scanned for the materials they draw, and each colour pipeline is compiled with constants saying which kinds (paint, lamp, glass, thin glass, blended, opaque, each role) its draws hold; code for a kind it never draws compiles out (lamps, paint and the role cases out of the glass list; glass and blending out of the opaque list, `look_light`'s flag tests included). With the cars' own module (`--car-finish` and a library whose vehicle meshes come before the people) that is `agent-opaque`, `agent-car-receiver`, `agent-opaque-car-rt` (opaque list) and `agent-glass`, `agent-glass-car-rt` (glass list), byte-equal (eo-render test `car_split`); without it (the play look's city library today) the mixed module's `agent-opaque` and `agent-glass`, where the opaque list moves at most 2 of 57,600 test pixels by one f16 step (quad-edge pixels, Metal's code shape; the glass list is byte-equal). Velocity, contact and bore pipelines keep the one module. `--no-car-split` (default outside play) compiles one module as before |
| Car glass by window position and body type (opt-in everywhere; CM5 of `Docs/CAR-MATERIALS-PLAN.md`) | `--car-glass-master` / `--no-car-glass-master` (eo-render agents_draw.wgsl `// sf:CAR_GLASS+`, `ag_cg_pane`; eo-agents `automotive/glass.rs`; records `eo-agents/data/car-glass.json`; with `--car-materials`, inert without it): each window passes its sourced light-through by position (windscreen 73 %, front side windows 75 %, glass behind the front doors 75 %; FMVSS 205, NHTSA 63 FR 37821, owner tint-meter readings), and behind the front doors a multipurpose vehicle (glass top over 1.5 m: SUVs, minivans, vans, pickups) carries privacy glass with CARB's 65 % share at 16-29 %, any other car but a bus aftermarket film with a 12 % share (an estimate) at 32 % (Virginia RD375). The B-pillar, the glass's top and whether a body draws each pane as two faces come per model from its mesh (group 2 binding 21, a 256-wide `Rgba32Float` texture bound with `--car-materials`). Light-through falls with the angle seen (Fresnel of both faces, the path 1 / cos of the refracted angle: 73 % head-on is 65 % at a 60 degree rake, NHTSA's example); a pane drawn as one face takes its second face's reflection, a pane drawn as two takes the glass on the face toward the eye; the cabin's light is scaled by the glass it comes through; a per-car days-since-wash draw adds an organic film's roughness and dried water spots' haze (estimates until CM3's wear layer). A hook (`ag_cg_damage`) is left for CM11's broken glass. Off (the default), nothing is compiled in and the frame is as before |
| Dark cabins and windows that show what is beside the car (opt-in everywhere) | `--car-day-glass` / `--no-car-day-glass` (eo-render agents_draw.wgsl `// sf:CAR_DAY_GLASS+`; records `eo-agents/data/car-glass.json`): off, compiled out, as before |
| Metallic paint on the fleet by record (opt-in everywhere) | `--car-fleet-finish` / `--no-car-fleet-finish` (record `car/paint/fleet-flakes`, `eo-agents/data/car-paint.json`): off, compiled out, as before |
| Crashes and scrapes heard (on in play through the measured defaults) | `--crash-sound` / `--no-crash-sound` (eo-player `impacts.rs`, eo-audio `crash.rs`): off, a crash is silent and the physics step the same bit for bit |
| Street furniture that gives way to a car (on in play through the measured defaults) | `--breakaway-props` / `--no-breakaway-props` (eo-player `breakaway.rs`, eo-render props_types.wgsl `lo:` blocks): off, every prop stops a car dead, as before |
| Trains, cyclists and yard fences a car can hit (on in play through the measured defaults) | `--solid-traffic` / `--no-solid-traffic` (eo-player `moving_solids.rs`): off, cars pass through them, as before. `--house-plans <id>` also makes the yard fences solid, as that plan's yard can be walked in |
| Cars that collide as a lower body and a cabin (on in play through the measured defaults) | `--car-body-shape` / `--no-car-body-shape` (eo-player `vehicle/body.rs`): off, one rounded box to the roof, as before |
| Sliding, locking and spinning tyres (on in play through the measured defaults) | `--car-tyre-slip` / `--no-car-tyre-slip` (eo-player `vehicle/slip.rs`): off, every wheel is held at its peak grip, as before |
| Each car's own power, gears, drag, top speed limiter and, once taken, wheels (on in play through the measured defaults) | `--car-own-drive` / `--no-car-own-drive` (eo-player `vehicle/settings.rs`): off, cars share the sedan's or the van's, as before |
| Crashed cars that lose power, pull to one side and stop as wrecks (on in play through the measured defaults) | `--crash-drive` / `--no-crash-drive` (eo-player `vehicle/wreck.rs`; reads the record of `--car-damage`): off, a crash marks the car and changes nothing in how it drives, as before |
| People thrown by a car as far as measured (on) | `--struck-people` / `--no-struck-people` (eo-player `people_contact.rs`, `world.rs`): off, a struck person can catch on the ground's inner edges and fly metres up, as before |
| People struck by a car who fall as a body with joints (on in the play look, local play) | `--struck-joints` / `--no-struck-joints` (eo-player `people_joints.rs`; drawn through the live pose, eo-app `agents/struck.rs`): off, a struck person tumbles as one stiff shape, as before |
| Cars that fold up in a crash and spring back (on in the play look and online) | `--crash-crumple` / `--no-crash-crumple` (eo-player `crumple.rs`; with `--car-damage`): off, a crash stops a car in one step and its dent shows a second later, as before |
| Car look constants in the live editor (on in play through the measured defaults) | `--car-live-look` / `--no-car-live-look` (eo-render `car_records.rs`): the car shader's look constants read from the agents' material buffer in place of compiled constants. Off: the source and the buffer as before |
| Car lamps from their records (on in play through the measured defaults; CM6 of `Docs/CAR-MATERIALS-PLAN.md`, section 7.1) | `--car-lamp-master` / `--no-car-lamp-master` (eo-render `car_lamp_master.rs`, `// sf:CAR_LAMP_MASTER` in agents_draw.wgsl; records eo-agents `data/car-lamps.json`, read at run time and live-reloaded): the cars' lamps from their FMVSS 108 records. One set of rear-lamp numbers (tail 8 cd, stop 100 cd, lens 0.0125 m^2, the records') for the `--car-lamps` light list, `--rear-lamps`, the traced dynamic lights and `--lamp-streaks`; red and amber drawn inside Rec. 709 at their measured Oklab hue (the records' `chromaticity_xy_rec709`); every signal lens at its table's intensity toward the eye over its lit lens, measured from each body's mesh (group 2 binding 17 with `--car-materials`); the high-mounted stop lamp lit with the stop only, its lens a tail or a stop lens on the centre line, and one of the least size FMVSS 108 allows (2903 mm^2) put at the top of the rear window, or the end of the roof, of each body that has none, up to 2.2 m wide (past the rule's 2032 mm, for the coarser levels of the pickup and the cargo van) (eo-agents `automotive/high_stop.rs`, cooked in at launch); a patrol car's roof bar at California's Class C (13 CCR 817 and 818: red 600 cd, yellow 1500, blue 300, two flashes a second, the sides in turn; the blue's hue is an estimate), its two lights ahead and behind in the light list; the plate at 16 lx; the light list's turn, hazard and reversing lights from the records; the headlamp covers' light through by build year (CM3's car state with `--car-wear`). In the shared engine, lab toggle `car_lamp_master`. Off (the default) every shader text and light is as before, byte for byte (eo-render test `car_lamp_master`) |
| Car wheels from their records (opt-in everywhere; CM7 of `Docs/CAR-MATERIALS-PLAN.md`, section 7.2) | `--car-wheel-master` / `--no-car-wheel-master` (eo-render `car_wheel_master.rs`, `// sf:CAR_WHEEL_MASTER` in agents_draw.wgsl, `agents/rotor.rs` `bake_with`; records eo-agents `data/car-wheels.json` and `data/car-calipers.json`, live-reloaded; maps `external/vehicle-treads/`, see `data/vehicle-treads.json`): the tyres of every body the tread list measured take their type's sidewall map, and the 12 bodies with `tread_face` on their tread map too, projected per pixel in the wheel's frame (no UV0) from the measured radii, band and knots; level of detail 0 the normal (fading out 15 to 22 m) and the occlusion, level 1 the occlusion only, level 2 and the box nothing. The maps bind at group 2, 23 (12 layers from the 4096 bake's mip 2, 1024 x 1024 and 9 levels, BC7 where the device has it, about 17 MB, kept in `cache/vehicle-treads/`) and 24 (the tyre table). The rubber is the record's new colour (0.0376) at roughness 0.7, the sidewall browned toward the bloom with the car's age; the rotor's swept track runs from 0.57 R in front and 0.653 R behind to 0.984 R, its rust the record's colour at roughness 1, and a car parked in the wet rusts its ring; floating calipers (every rear one, and the front where the brake class is not `front_fixed`) are plated or black cast iron with no enamel, the plate whitening with age; fixed calipers keep the enamel. A type whose maps are not fetched draws its tyres without them, with one line saying so. Off (the default) every shader text, binding and bake is as before, byte for byte (eo-render test `car_wheel_master`) |
| Layered car paint (opt-in everywhere; CM4 of `Docs/CAR-MATERIALS-PLAN.md`) | `--car-paint-master` / `--no-car-paint-master` (eo-render `agents_car_paint.rs` and `.wgsl`, agents_draw.wgsl `ag_cp_paint`, records eo-agents `data/car-paint.json`): the cars' paint as a lacquer over a base coat of pigment and flakes. The flakes take the place of the mixed metalness (share 0.7, roughness 0.42, from a fit to EPFL RGL entry 37). The lacquer takes its own directional albedo out of the base, so a white base returns 1.0000 of what it gets where it returned up to 1.0139. The flakes glint from the sun, the sky and the probes and the street lamps, averaging to the plain lobe and showing their mean past a 6 mm pixel. Orange peel tilts the lacquer's normal near the camera. The moving fleet draws its civilian colours by on-street shares (LA parking citations 2025) instead of agents-js.json's weights. The lobes are spliced into the cars' copy of look_light and sky_light only; the city's, props' and people's modules never hold them. Read when the pipelines are built. Off (the default): look_light.wgsl and sky_light.wgsl are untouched and the cars' frames are byte-equal to the build before (eo-render tests `car_paint`, `car_records`) |
| Traced car maps (on in `--play` / `--play-look`; opt-in in tiers) | `--car-rt-maps` / `--no-car-rt-maps` (eo-render `agents_car_rt.rs`, `agents_rt_probe.wgsl`, `agents_rt_maps.wgsl`, `agents.rs` `car_rt_maps_source`; with `--car-rt` and what it needs, inert without it): each frame the nearest 48 cars within 60 m trace their own surroundings from the middle of their body into an octahedral map (64 x 64 texels, about 3 degrees each, and its 4 x 4 means) in one coherent compute pass (`agent-car-rt-maps`). The vehicle fragment shaders (`agent-opaque-car-rt` / `agent-glass-car-rt`) sample paint lacquer, metallic base coat, thin glass (front faces) and smooth bare metal purely from those pre-traced maps with zero fragment-shader ray queries (`+0.14 ms` GPU on M5 Ultra 1080p vs `+4.8–8.2 ms` with inline fragment rays). On by default in `--play` / `--play-look` (`--no-car-rt-maps` falls back to per-pixel `--car-rt`, `--no-car-rt` disables both); off in all quality tiers |
| Ray-traced contact grounding (on in `--play` / `--play-look`; opt-in in tiers) | `--rt-contact` / `--no-rt-contact`: on in `--play` / `--play-look`, opt-in in quality tiers. With a traced scene (`--rt-shadows`, on in the play look, or `--glass-rt`, `--rt-gi`, `--rt-reflect`), two parts. (1) The near-field occlusion (`rt_contact.rs`, `rt_contact.wgsl`): after the screen-space occlusion pass, a half-resolution compute pass traces 2 cosine-distributed rays a texel over a 2 m near field (a hit at t occludes by (1 - t / 2 m)^2; canopy proxies stepped past; a walker's or a LOD1 stand-in's back face is not an occluder), accumulates them over up to 12 frames with depth- and normal-tested reprojection and a neighbourhood clamp, filters them with a 2-pass edge-stopping a-trous, and multiplies them into the occlusion target's sky visibility and bounce (faded out 110-150 m), so the next frame's lit passes (city, props, leaves, agents, landmarks, rooms) see the dark under cars and at tyres, feet, bollards, pole feet, roof units and in reveals. `EO_RT_CONTACT_DEBUG=1` puts the traced visibility alone in the target (see it with `EO_AO_DEBUG=1`), `=2` leaves the target untouched; `EO_RT_CONTACT_RAYS`, `EO_RT_CONTACT_STRENGTH`, `EO_RT_CONTACT_REACH` tune it. (2) Contact-true primary RT sun shadows (`// sf:RT_CONTACT` in `rt_shadow.wgsl`, `rs_refine`): where the half-resolution shadow changes round a texel near its blocker (< 4 m) or the texel lies in a close blocker's shade (< 1.5 m), the 2 x 2 quad's other three pixels are traced too and the texel keeps their coverage, so thin poles are not missed and the composite's upsample reads an anti-aliased edge. Off (`--no-rt-contact`), the pass is not made, the occlusion target keeps its usages and `rt_shadow.wgsl` compiles as before |
| Contact visibility (off everywhere, the play look included) | `--contact-visibility` / `--no-contact-visibility` (the last of the pair wins; eo-render `rt_contact.rs`, `// sf:CONTACT_VISIBILITY` in `rt_contact.wgsl`, eo-look `contact.rs`): with a traced scene (the play look's traced reflections make one; inert without ray queries), the near-field pass above is made as a visibility and without its sun shadow part. Each ray is hidden or open inside 0.7 m, with no exponent and no floor, so the traced value is the share of the cosine-weighted sky the geometry within 0.7 m leaves; the fold keeps the lesser of it and the screen-space occlusion's visibility in place of their product, and the gathered bounce keeps the share still open. A wall or pillar the screen-space pass resolves is therefore not darkened twice, and what the camera cannot see (the underside of a car, the back of a pole's foot) is taken by the trace. Only the sky, the ambient light and the bounce are scaled: the sun and its cast shadows are untouched. The 0.7 m is the least-squares fit to the ground beside two parked cars in open shade in two street photographs (0.60-0.65 of the open shaded ground at 0.2 m, 0.74-0.78 at 0.3-0.35 m, 0.85-0.91 at 0.5 m; `contact::VISIBILITY_REACH_M`). Cost: the pass's four half-resolution compute stages and one copy, 2 rays a half-resolution texel, 72 bytes a half-resolution texel. Off, nothing is compiled in and `rt_contact.wgsl` is the text it was |
| Multi-bounce path tracer (off everywhere, the play look included) | `--path-trace` / `--no-path-trace` (last one wins; Metal with `EXPERIMENTAL_RAY_QUERY` only, otherwise one line says it is off): asks for the traced scene and the city's G-buffer, and in place of `--rt-gi`'s one bounce (the one-bounce pass is not made with it) a half-resolution compute pass (`rt_path_trace.rs`, `rt_path_trace.wgsl`) traces one diffuse cosine path a texel of up to 2 bounces (next-event sun on the first hit with a shadow ray, the analytic sky on a miss, Russian roulette), accumulates it over up to 24 frames moving and 256 stationary with plane-distance reprojection and a variance clamp, filters it with a 3-pass edge-stopping a-trous, and the composite (`// sf:PATH_TRACE` in `rt_composite.wgsl`) upsamples it with a plane-distance joint-bilateral filter and puts it in the rig's indirect light's place (faded out 260-360 m). The bench report carries its stats under `rt_path_trace`, the RT report under `path_trace`. Off, the pass is not made and every shader compiles as before |
| Analytical neon lights & wet-night controls | `--neon-lights` / `--no-neon-lights` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play-look`): records `SignLightRecord`s for kit glowing neon fascia, dual-sided projecting neon blade signs, window neon, and backlit lightboxes (`eo-kit::clutter`), concatenates them into the existing `sky-shop-lights` GPU buffer (`NEON_LIGHT_KIND = 9`, zero new bind-group slots), shades them with soft rect/line area lobes + SSAO occlusion (`sky_light.wgsl`), and stretches saturated colored reflections across wet asphalt (`STREAK_CAP = 48`). `--wet [0..1]` / `--no-wet` (opt-in override, no tier sets it; bare `--wet` uses `0.75`): overrides ground wetness and puddle fill without forcing rainfall so damp/wet coastal nights work cleanly under clear or foggy skies (`--no-wet` forces dry streets even in rain). `--rt-local-lights` / `--no-rt-local-lights` (default ON when RT is active, inert when RT is off): binds `SkyGpu`'s per-frame `lt_frame` + `lt_count` buffers into `RtScene` so night RT reflections on wet asphalt and architectural glass reflect real streetlamps, storefronts, neon signs, and moving car lights instead of the legacy 28 m procedural streetlamp grid (`--no-rt-local-lights` restores the legacy fallback). `--vehicle-signal-lights` / `--no-vehicle-signal-lights` (ON in `high`/`hyper`/`--play-look`; `--no-car-signals` also disables it): runs decoupled compute-only turn/hazard/reverse/emergency-strobe ground lights (`sky_lights.wgsl` / `agents_lamps.wgsl`) without touching `agents_draw.wgsl` fragment register pressure |
| Volumetrics, god rays & SF marine layer | `--god-rays` / `--no-god-rays` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): runs 3D shadow-occluded daytime sun shafts inside the `lit_fog` froxel volume (`0.5–300 m`, cascaded + far + cloud shadows with dual-lobe Mie scattering) seamlessly handed off to `300–900 m` far shafts in `sky_volume.wgsl`; `--no-god-rays` skips daytime froxel dispatch (`0 ms`) while keeping nighttime lamp mist halos intact. `--marine-fog` / `--no-marine-fog` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): replaces the legacy 1D offshore fog bank with a 2D San Francisco geographic coastal advection field (Pacific -> Ocean Beach -> Golden Gate Strait funnel tongue -> Twin Peaks / Marin Headlands pooling, matched 1:1 between `sky_volume.wgsl` and `lit_fog.wgsl`), 16-step shadowed marine march, 10-step cloud-gap shafts, and anti-triple-stacking weather veil coordination. `--weather marine` (`marine-layer`, `eo_sky::Kind::Marine`): bright downtown/Bay sky with a low coastal Pacific marine advection bank (`top ~185 m ± 55 m`). `--fog` / `--no-fog` and `--shafts` / `--no-shafts` work symmetrically across every parser (`main`, `--play`, `--ui`, `--connect`) |
| Haze lit by the traced light (on in play through the measured defaults) | `--lumen-haze` (`--no-lumen-haze`, default), in the lit fog's froxels (`--lit-fog`, `--god-rays`). The air holds a thin street haze over the clear air's aerosol, by the weather: 80 Mm^-1 more on a clear day (25 km of visual range in all; inferred, not measured on a street), where the eye hardly sees it, 530 Mm^-1 in drizzle (6.4 km, the median of KSFO's 382 dry hours of reported mist from 2020-12 to 2025-11) and 1,540 Mm^-1 in fog weather (2.4 km, the thickest tenth of those hours). In the marine layer the mist is not one amount: each spell of 315 s draws its range from those hours (eo-sky `weather::mist_spell_range_km`: the first their median 6.4 km, then 2.4 to 16 km as often as recorded, none thicker than the thickest tenth, turning into the next over 52 s by the world clock and seed; lab toggle `lumen_haze_range`, in 100 m, pins it for pictures; status `rendering.lumen_haze.mist_range_km`). It hides as much as it scatters, but makes no sky darker. The sun lights it from the eye on through the lit fog's shadow maps, where clear weather had none within 32 m, and the strips of extra haze at 24 to 260 m are not drawn. The bounced light fills it from the two grids of `--one-light-cache` bit 128, through a volume of 80 x 45 x 32 (0.9 MB) and without a ray of its own: a tunnel's haze is as dark as the tunnel. Lamps, signals and headlights light it as they light the fog, with the wider and fainter halo of haze. Needs `--one-light-cache` with `--bounce-by-ray` and `--light-field`; in a frame whose grids were not filled the fog is as without the switch. While the feed does not read the grids they are filled for the haze alone. Three parts, each with a lab toggle (on): `lumen_haze_beams` marches the sun's light in the first 150 m through its shadow maps for each half-resolution pixel (above 1080 lines the image stops at 540), 24 steps, so a beam between leaves is not spread over a froxel's 8 pixels (the amount of light is the froxels' own; 16 MB at 1920 x 1080); `lumen_haze_far` goes on with the haze past the froxels' 300 m by day and night, by the same height law, and fades far hills, the city and its lamps into it; `lumen_haze_walls` lets a cell of the grids light only the haze it can see (a table of 100 directions a cell, 39 MB), so a street's light does not stand in a closed room. Lamps with no shadow map still light the haze through walls. The cost of the three is not measured. Lab toggles `lumen_haze` (0: the old sum) and `lumen_haze_density` (per cent of the street haze, 100). Status `rendering.lumen_haze`. |
| Camera, TAA/TSR/MetalFX/CMAA2/SSAA/DRS & post-processing | `--taa` / `--no-taa` (temporal anti-aliasing resolve; ON by default). `--metalfx` / `--no-metalfx` (strictly OFF by default in all tiers, presets, `--play`, and `--play-look`; selectable live under Settings -> Display `Anti-Aliasing: MetalFX` on Apple Silicon when `tsr`/`taa_polish`/`metalfx` is compiled, gracefully omitted and falling back to `TSR` on non-Apple / unsupported adapters): native Apple MetalFX Temporal Scaler (`metalfx.rs` + `metalfx_prep.wgsl`, zero new crates, `0 B` VRAM when off via lazy `OnceLock`, hardware temporal upscaling & native AA for `render_scale <= 1.0`, seamless live DRS `inputContentWidth`/`inputContentHeight` updates with zero reallocations, reactive water/rain mask, and MetalFX-calibrated gentle RCAS; mutually exclusive with `--cmaa2`, overrides `--tsr`/`--taa`, `--no-metalfx` restores TSR/TAA). `--tsr` / `--no-tsr` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`/`--play-look`; also wired live to Settings -> Display `Anti-Aliasing` (`MetalFX` / `TSR` / `TAA` / `CMAA2` / `Off`)): pure-WGSL Temporal Super Resolution with unified 3x3 Blackman-Harris Karis reconstruction, per-pixel accumulated sample confidence & thin-detail lock (`Rg8Unorm` ping-pong), disocclusion rejection, and global negative MIP bias across walls, streets, props, agents, HLOD and impostors (`SF_TSR`). `--cmaa2` / `--no-cmaa2` (strictly OFF by default in all tiers, presets, `--play`, and `--play-look`; also selectable live from any tier under Settings -> Display `Anti-Aliasing: CMAA2`): pure-WGSL 2-dispatch compute Conservative Morphological Anti-Aliasing 2 (`cmaa2.rs` + `cmaa2.wgsl`, portable `R32Uint` edge mask, perceptual HDR Local Contrast Adaptation, 1-px stroke/dot & U-shape preservation, Z-shape analytical trapezoid and L-shape blending with zero temporal ghosting; passing `--cmaa2` without explicit `--taa`/`--tsr` disables temporal AA automatically). `--aniso-16x` / `--no-aniso-16x` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`/`--play-look`): upgrades all remaining `4x`/`8x` texture samplers (facades, hybrid rooms, street props, HLOD, groundcover rock, hero people, farshore, ocean life) to `16x` anisotropic filtering (`--no-aniso-16x` restores exact legacy clamps). `--procedural-aa` / `--no-procedural-aa` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`/`--play-look`): analytic `fwidth`-driven box-filtered step/stripe/line/grid/sine procedural anti-aliasing (`SF_PROCEDURAL_AA`, `look_common.wgsl`) across high-frequency architectural mullions/louvres/dentils, crosswalk & curb paint, sidewalk scoring joints, interior tile/plank/ceiling grids, and viaduct fluting. `--z-stabilize` / `--no-z-stabilize` (ON by default across all modes and every quality tier `low`/`medium`/`high`/`hyper`/`--play`/`--play-look`; never turned off by quality presets): engine-level Z-fighting and shadow stabilization (`SF_Z_STABILIZE`, `camera.rs`, `look_common.wgsl`, `look_light.wgsl`) combining `f64`-built camera-relative (Relative-To-Eye) vertex projection across all world, prop, agent, hero NPC, HLOD, wire, rock, and lawn passes, deterministic reversed-Z layer priority (`HLOD/sea/seabed < terrain < skirt < street/kerb < structure < building < paint < props/foliage < flat overlays/agents`) with 32 spatially-stable per-object tie-break slots, sloped shadow caster bias across all casters including props, groundcover rocks, and hero NPCs, and `Depth16Unorm` grazing quantization guard (`--no-z-stabilize` restores the legacy path for A/B comparison). `--taa-polish` / `--no-taa-polish` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): unjittered agent velocity, 3x3 closest-depth velocity dilation, sub-pixel post-resolve tent-CDF wire AA on a non-history HDR target, and curb/window grazing-angle specular AA (`SF_TAA_POLISH`). `--render-scale <0.5..=2.0>` / `--taau [0.5..=1.0]` / `--no-taau` / `--ssaa [1.0..=2.0]` / `--no-ssaa` (default `1.0` = OFF in all tiers; bare `--taau` sets `0.75`, bare `--ssaa` sets `1.5`, `--no-taau`/`--no-ssaa` restore `1.0`; also wired live to Settings -> Display `Render Scale` `50%..200%` & `Resolution`): values `< 1.0` render at sub-native dimensions and upscale temporally (`SF_TAAU`), while values `> 1.0` render supersampled (aspect-clamped to `max_texture_dimension_2d`) and downsample with a ringing-free Karis-space Mitchell-Netravali kernel + reverse-Z closest-depth downsample (`SF_SSAA`, works with TSR, TAA, CMAA2, and Off). `--dynamic-res [fps]` / `--no-dynamic-res` and `--drs-min <0.5..1.0>` (strictly OFF by default in all tiers, presets, `--play`, `--play-look`, and benches; bare `--dynamic-res` targets `60` fps, accepted range `20..=240` fps; `--drs-min` defaults to `0.50`; DRS `max_scale` stays `<= 1.0`; also opt-in under Settings -> Display `Dynamic Resolution`): zero-allocation viewport-scaled Dynamic Resolution Scaling driven by GPU frame timestamps with asymmetric hysteresis. The GPU budget reserves the median CPU render time over five frames and excludes display waits (`SF_DRS`, `0` bind-group/texture reallocations across scale transitions). `--rcas` / `--no-rcas` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): standalone post-TAA Robust Contrast-Adaptive Sharpening (`SF_RCAS`). `--auto-exposure-v2` / `--no-auto-exposure-v2` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): percentile log-average metering, asymmetric eye adaptation, daytime stop-down, and tunnel mouth stabilization (`SF_AUTO_EXP_V2`). `--dof` / `--no-dof` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`; also in Settings -> Display): subtle real-time half-res separated Near/Far gameplay depth of field (`SF_DOF`); `--no-dof` disables both live gameplay DoF and Photo Mode DoF. `--motion-blur` / `--no-motion-blur` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`; also in Settings -> Display): per-pixel camera and object motion blur with 180° shutter clamped to 20 px at 1080p (9-tap `high` / 13-tap `hyper`, `SF_MOTION_BLUR`). `--bloom` / `--no-bloom` (symmetric bloom toggle, overrides `low`'s default off) and `--bloom-karis` / `--no-bloom-karis` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): Karis-averaged firefly-free bloom prefilter synchronized with camera exposure (`SF_BLOOM_KARIS`). `--motion-vectors` / `--no-motion-vectors` (OFF in `low`/`medium`, ON in `high`/`hyper`/`--play`): analytical screen-space motion vectors for wind-swaying tree canopies, palm fronds, street/park foliage, falling leaves, lawn blades and turf swards, plus reactive TAA masks for moving water waves and falling rain streaks (`SF_MOTION_VECTORS`; `EO_VEL_DEBUG=1` renders a live velocity/reactive false-color overlay) |
| Real-Time GI (on in `--play` / `--play-look`) | `--realtime-gi` / `--no-realtime-gi` (ON by default in interactive `--play` and `--play-look`, OFF on plain runs, `--bench`, `--connect`, and every `--quality` tier): enables the Lumen-style hybrid real-time GI bundle (`--unified-gi` + `--rt-gi`: per-pixel 1st-bounce RTGI + 3-cascade world-space DDGI `--radiance-cache` + `--hybrid-reflect` + `--underwater-gi-atten` + `--rt-local-lights` + `--rail-lighting`, plus `--rt-canopy`, `--rt-underground`, and `--rt-dynamic-lights`). On adapters without hardware inline ray queries (`!ctx.ray_query`), `eo-render` degrades cleanly to `--screen-gi` + `--ambient-volume` + SSR with one diagnostic line and no panic. `--no-realtime-gi` restores the previous `--play-look` without RTGI/DDGI; every sub-switch (`--no-unified-gi`, `--no-rt-gi`, `--no-radiance-cache`, `--no-hybrid-reflect`, `--no-underwater-gi-atten`, `--no-rt-local-lights`, `--no-rail-lighting`, `--no-rt-canopy`, `--no-rt-underground`, `--no-rt-dynamic-lights`) overrides cleanly |
| Real-Time Path Tracing (opt-in everywhere) | `--realtime-pt` / `--no-realtime-pt` (OFF in all presets, tiers, `--play`, and `--play-look`; Metal with `EXPERIMENTAL_RAY_QUERY` only, degrading gracefully when unavailable): unified NVIDIA-style real-time path tracing bundle combining `--path-trace`, `--pt-restir-di` (`rt_restir_di.rs`/`wgsl`: Bitterli et al. 2020 spatiotemporal reservoir resampling using exact per-froxel cluster RIS over `sky_clusters` with instant unlit daytime/roof early-out, temporal reuse with RTXDI froxel-local light-index remapping, 4-neighbor unbiased pairwise-MIS spatial reuse, area-jittered shadow rays, `PHOTOREAL_CITY` night photometry, and NRD-style temporal radiance + 2-pass variance-guided a-trous denoiser across all active local lights & interior fixtures; skips clustered raster local lights inside 140 m directly in `look_light.wgsl`, supersedes standalone `--restir-di` while active, and shares compact 40 B/px / 7-attachment MRT parity with `--play-look`), `--sharc` (`rt_sharc.rs`/`wgsl`: distance-adaptive, 6-face normal-partitioned 524k-cell world-space Spatial Hash Radiance Cache closing infinite diffuse multi-bounce on terminal hits with zero wall leaking), `--restir-gi` (`rt_path_trace.wgsl`: Ouyang et al. 2021 spatiotemporal path reservoir reuse with exact solid-angle Jacobian + visibility check), `--pt-specular` (unified multi-bounce GGX VNDF specular path tracer across all roughnesses `0..1` with NRD ReBLUR-style virtual-motion hit-distance reprojection and contact-hardening edge-stopping denoiser replacing half-res `rt_reflect`), a pre-composite moving-agent velocity pass (`sky.rs` `rt_pre_vel`, feeding 9-tap dilated dynamic reactive clamping into all PT & DI temporal stages), `--rt-shadows` (with automatic zero-cost nighttime skip when the sun key is inactive), `--rt-local-lights`, and `--rt-refine`. `--pt-reference` / `--no-pt-reference` enables an unbiased 4-bounce stationary Monte Carlo reference accumulator (up to 1,024 spp, zero spatial blur/clamp shortcuts) for ground-truth lighting verification. Every sub-switch (`--no-pt-restir-di`, `--no-sharc`, `--no-restir-gi`, `--no-pt-specular`, `--no-rt-shadows`, `--no-rt-local-lights`) overrides cleanly; off, zero buffers are allocated and every shader compiles byte-identically to baseline |
| Lamp shadow casters | `--light-shadow-lamp-props-capacity` reserves 16,384 prop records for lamp shadow redraws. It adds 256 KiB when the device can bind the larger list. Headlights and other caster lists keep their own limits. `--no-light-shadow-lamp-props-capacity` restores 8,192. The launch status reports the installed capacity. |
| Dominant local light | `--restir-split-direct` needs `--restir-ordered-proposals` and `--restir-final-visibility`. It lights each receiver with the strongest emitter plus a sample from the others, with a fresh shadow ray for each. All overlapping emitters are evaluated, up to 1,024 when the 64-entry tile overflows. The spatial pass also reads the existing initial samples. `--no-restir-split-direct` restores single-winner sampling. |
| Local-light order | `--restir-ordered-proposals` sorts the active local lights and each admitted tile by emitter data before ReSTIR DI samples them. A temporal sample can only retain its rank if its emitter still matches. The pass needs a compatible GPU, one extra compute dispatch and a 72 KiB buffer. `--no-restir-ordered-proposals` restores append order and the prior temporal check. |
| Reused local-light visibility | `--restir-final-visibility` checks the final ReSTIR DI light at the current receiver, including reused samples from another frame or pixel. It needs active ReSTIR DI, local lights and ray queries. It can cost one additional ray per valid half-resolution receiver. `--no-restir-final-visibility` restores the prior winner checks. |
| ReSTIR DI / MegaLights (default in `--play` / `--play-look`) | `--restir-di` / `--no-restir-di` (aliases `--megalights` / `--no-megalights`, last switch wins; ON by default in `--play` and `--play-look`, OFF by default in `low`/`medium`/`high`/`hyper`, `--bench`, `--play --bench`, `--ui`, and `--connect`): stochastic many-light RT shadowing over `RtScene` (`eo-render/src/restir_di.rs`, `restir_di.wgsl`, `// sf:RESTIR_DI`). Automatically enables `--rt-local-lights` unless `--no-rt-local-lights` is given, requests hardware ray queries (`rt_scene::set_wanted(true)`), and reports `restir_di` in `lighting` JSON. On adapters without inline ray queries (`!ctx.ray_query`), degrades cleanly to raster local lighting with one diagnostic line and no panic |
| Experimental | `--no-rt-gi`, `--no-rt-reflect`, `--no-path-trace`, `--no-realtime-pt`, `--no-pt-restir-di`, `--no-sharc`, `--no-restir-gi`, `--no-pt-specular`, `--no-pt-reference`, `--no-rt-local-lights`, `--no-glass-rt`, `--no-rt-shadows`, `--no-restir-di`, `--no-megalights`, `--no-hybrid-rooms`, `--no-far-facades`, `--no-hlod`, `--no-tree-crowns`, `--no-car-lamps`, `--no-car-wet` |
| Highway & bridge review | `--golden-gate-{finish,surfaces,net,floorbeams,pylons,pylon-silhouette,pavement,wheel-wear}`, `--distant-bridge-decks`, `--bridge-deck-markings`, `--bay-bridge-pavement`, `--east-span-{lighting,pavement}`, `--bridge-wire-joints`, `--yerba-buena-{section,lighting,vault-finish}`, `--tunnel-{mouth-lighting,portal-exposure,rock-clearance,lamps,portal-sky}`, `--presidio-tunnel-finish` (each with `--no-*`), `--no-tunnel-relief-cuts`, `--no-tunnel-plant-clearance`. For a full surveyed Golden Gate crossing: `./target/release/eo-app --play --drive-golden-gate --golden-gate-surfaces --golden-gate-net --golden-gate-floorbeams --golden-gate-pylons --golden-gate-pylon-silhouette --distant-bridge-decks --tunnel-rock-clearance --yerba-buena-section --golden-gate-pavement --golden-gate-wheel-wear --bridge-wire-joints --tunnel-portal-exposure --presidio-tunnel-finish` |
| Surface wear | `--deck-wear` (grey aged deck asphalt, wheel paths, drip lines, sealed cracks, repairs, chipped lane paint, stained footway), `--steel-plates` (riveted plates, splice bands and run-off on painted bridge steel), `--station-wear` (station concrete without the scan's repeated clouds: form panels, run-off, stains, gum, a trodden platform edge), `--pave-wear` (footways and plazas grey not tan, a tone per slab, repairs, stains, gum, dirty joints, walking line), `--dry-ground` (city ground with no lidar return is land, not the sea bed's dark green), `--bridge-chamfers` (Golden Gate tower openings with clipped corners, not stacked boxes), `--true-shutter` (motion blur spans the stated shutter, not twice it), `--road-age` (city carriageways: wheel paths, oil, sealed cracks, patches, worn paint, manholes and drains), `--zip-barrier` (the Golden Gate's movable median as hinged 1 m units), `--garage-aprons` (street dress's kerb cuts at house garages, the apron darker with tyre streaks and oil; SF Public Works Standard Plan 87,171), `--kerb-marks` (painted kerb zones by CVC 21458 colour from hydrants, stops, buildings and driveways, stencilled house numbers, sewer vent lids; gone by 60 m), `--true-roofs` (every roof its measured colour as reflectance, no tint by seed, coating patches, drain stains, pale parapet cap), `--side-walls` (side and rear faces in their own older, duller board, brick or stucco), `--far-shore-lights` (lamps, freeway streams, port and beacon lights on the far land outside San Francisco; placement inferred from the terrain), `--beach-marks` (beach sand: a glossy wet band with a lobed edge, drier sand above, strand lines, patches, footprints, tyre tracks), `--iron-covers` (manholes 0.8 m in dark worn iron, not 1.6 m; the white centre-line mesh covers left out), `--paint-weather` (painted steel bleached on sunny faces, fresh patches, run-off, rust, deck soot), `--stucco-age` (near stucco walls: patching, base dirt, run-off, cracks), `--palace-tones` (the Palace dome a dull orange); all on in play through the measured defaults, off in plain runs. Cost not measured |
| The hills ([Docs/HILLS-PLAN.md](../Docs/HILLS-PLAN.md)) | `--no-deck-ground`, `--no-aerial-ground`, `--no-city-relief`, `--no-city-planting`, `--no-city-canopy-trees`, `--no-lidar-trees` (`EO_HILLS_TREES`), `--no-tree-variety`, opt-in `--measured-canopy` (`EO_PARK_TREES`: every other mapped green's trees as measured from the height map, `public/data/sf/sf-park-trees.bin.gz`, in the park-tree lattice's place in both tiers; `--no-measured-canopy`, the default, keeps the lattice), `--no-city-grass`, `--no-hill-outcrops` (`--no-outcrop-cache`: their drawn ground read again, not from `<cache>/hill-outcrops`, and that entry written again), `--no-city-lithology` |
| Near-plant detail (every part opt-in until its captures and gate, S16) | `--fern-pinnae`, `--ivy-albedo`, `--verge-bark`, `--bank-casters`, `--plant-cast-rule`, `--shrub-leaves`, `--plant-bark`, each part's `--no-` form, and `--no-plant-detail` (all of it off, as drawn before 2026-12-09) (`eo-landmarks` `vegetation.rs` `PlantDetail`, read by `eo-render` `props_lib2` and hashed into `PropLibrary::key_with`, but the cast rule, which the props cull reads each frame). Fern pinnae: the bank and woodland sword fern (`BankForm::Fern`) carries the species' own pinnae (size, pair count and outline from Flora of North America), slim stipes and rachises, curled croziers, mid and far levels as abutting runs that keep the near fern's leaf area, and every fern stands at the published 0.5-1.8 m frond length (`sword_fern_scale`); off, broad grass-blade pinnae on 2.7x instances. Ivy albedo: woodland ivy takes the ivy row of `sf-ground-plants-v1.json` and a tint centred on 1; off, near-black hand-set greens. Verge bark: verge roots and fallen logs draw the atlas bark on tapered limbs; off, pale flat tubes. Bank casters: bank ferns and mossy root flares cast into the near sun cascade; off, no shadow. Plant cast rule (G2): every plant model whose own table casts into no sun cascade (ivy, verge grasses and herbs, the tea-tree hedge, turf, grass bunches, tufts, wildflowers, meadows, ground plants, leaf litter) casts into the near cascade once its drawn height (the model's top times the instance's largest scale) reaches two near-cascade texels over the height the cascade's receiver bias hides (`props_lib2::plant_cast_h0`: 7.35 cm for the 60-degree play camera's 2.22 cm near texel at a 52.7-degree sun, 8.9 cm at 70 degrees); the cattail and rush, standing in water, never; off, each model casts as its own table says. Shrub leaves (opt-in): coyote brush's near level as leaves on twigs instead of the photo cards; held back because it drew as a dark solid mass in play. |
| Leaf venation (opt-in until its captures and gate, S16) | `--leaf-venation` / `--no-leaf-venation` (`eo-render` `props_leaf_vein.rs`, props_draw.wgsl `lv:` blocks and props_leaf_vein.wgsl; off, the props shader is the one before, byte for byte, and the library's meshes never change): each leafy plant model on the shared blade material and the park verge carries a program word from its row's leaf type (the street ground plants' `leaf_shape` and `form` in `sf-ground-plants-v1.json`, the bank plants, the verge forms): parallel (monocot blades, Plantago), pinnate (one midrib, arching secondaries: the dicot ground plants, the bank willow and the sword fern's pinnae) or palmate (Hedera's five primaries from the base), drawn as a pale groove that fades by distance and pixel footprint (Ellis et al. 2009, Manual of Leaf Architecture); a pinnate leaf on the blade material keeps the blade's V fold at its midrib without the parallel ribs. The parallel class on the blade material and models with no program (moss, litter, succulents, beds, meadow grass) keep the shading as before. No gloss: the ivy's glossy cuticle drew the shaded ground ivy white with the unoccluded sky's reflection, so the roughness stays as before. |
| Chinatown | `--no-chinatown` restores the generic Grant Avenue buildings, lamps, original lantern runs and simplified road line at Bush, and removes Dragon Gate from the local scene. The network server keeps the gate and the surveyed bend. Start at Bush with `--play --spawn 1216.2,-1374,-3.079`. For a 4K review use `--play-look --quality hyper --photoreal --width 3840 --height 2160 --render-scale 1 --cc0-res 4096 --shadow-map 4096 --taa --taa-polish --shots tools/critic/cards/chinatown.shots.json`. |
| Palace of Fine Arts | `--no-palace-of-fine-arts` restores the previous building models and their solid footprints. With the Palace on, the rotunda and colonnades cast sun shadows and the player can walk between the supports in single-player mode. `--no-palace-cache` rebuilds the Palace geometry. |
| Palace lawn layers (opt-in) | Use `--palace-lawn-layers` with `--palace-garden` or `--palace-verge`. Soil and dry thatch show through thinner patches of grass at the Palace. `--no-palace-lawn-layers` restores the original lawn and takes precedence in either order. |
| Palace turf cover (opt-in) | Add `--palace-turf-cover` to the Palace lawn layers above. Soil and dry straw show between living blades. Ground and tuft growth share a wear pattern. As blade density drops with distance, the surface represents the missing foliage while exposed soil retains its colour. `--no-palace-turf-cover` restores the previous lawn layers and takes precedence in either order. |
| Palace lagoon verge (opt-in) | `--palace-verge` includes the garden look and adds the east lookout, planting, 4K footpath and worn grass margins. `--no-palace-verge` restores the previous walk. Use `--palace-garden` on both sides to compare the verge alone. |
| Cinematic surfaces (opt-in) | `--cinematic-surfaces` adjusts scanned turf, blades, glossy reflection filtering, daylight depth of field and the camera response citywide. It also adjusts lagoon ripples, stone weathering and the Palace east walk where those materials are active. `--no-cinematic-surfaces` restores the original response. The lens switch is independent. |
| Palace east approach | `--no-palace-approach` leaves out the asphalt lagoon walk and its connection to the sidewalk on Baker Street. |
| Palace exhibition center | The exhibition hall opens in play and with `--play-look`. `--palace-event-hall` opens it in other captures. `--no-palace-event-hall` restores the closed building and its solid footprint. |
| Garden palette and Palace planting (opt-in) | `--palace-garden` adjusts turf, foliage, pedestrian paving and overcast daylight across the map. It includes `--palace-cinematic` at the Palace, with clipped verges, planted shorelines and weathered stone. `--no-palace-garden` restores the previous palette and planting. Pass `--palace-cinematic` separately to keep the lagoon look in both runs. |
| Palace lagoon and weathering (on in play through the measured defaults) | `--palace-cinematic` adds the detailed banks, mature trees, windblown leaf fragments, weathered stone with wrapped column textures, sheltered ripples and a local daylight camera response. `--no-palace-cinematic` restores the standard Palace view. |
| Mission Dolores Park | `--no-dolores-park` (`eo-landmarks` `dolores_park.rs`: surveyed walkways, curbs, red pedestrian footbridge, Helen Diller Playground, terrace walls, benches, park lamps, sports courts, and restroom pavilion), `--no-dolores-landmarks` (`eo-landmarks` `dolores_landmarks.rs`: Mission High School, 601 Dolores St., and 651 Dolores St. landmark meshes, restoring the kit buildings on those footprints), `--no-dolores-foliage` (`eo-landmarks` `vegetation.rs`, `eo-render` `props_lib2/park_botanical_atlas.rs` and `vegetation_models.rs`, `eo-app` `props/vegetation.rs` and `props/lidar_trees.rs`; also off under `--no-grass3`: curated park palms, weeping eucalyptus, blossom trees, Mediterranean shrubs, flax drifts, and live oaks on alpha-cutout PBR botanical cards and bark maps, restoring the prior park-tree placement), `--no-dolores-palm-records` (`eo-landmarks` `vegetation.rs` `DOLORES_PALM_RECORDS`, `eo-render` `props_lib2/vegetation_models.rs`, `props_lib.rs` and `lawn_blades_cache.rs` keys; only with the curated foliage: nine curated rows that a DataSF record or OSM node within 1 m contradicts follow it: the five Dolores St median Canary Island date palms drawn as 31 m fan palms become the date palm, at the median scale of their DataSF planting series' other date-palm rows (1.24, a 14.3 m top; INFERRED, no height is recorded), and the four young Chilean wine palms stand at their OSM `height` (8-9 m, were 12.2-12.7 m); two contradicted rows are held as drawn for the owner (`DOLORES_PALM_RECORDS_HELD`: a Guadalupe palm record with a date palm's trunk, and a broadleaf curb node beside a street-list magnolia); the park's three stout fan palm forms lose their dry-thatch skirt, as the open 2025 and 2026 photographs show the grove, a small change in the side view, since the skirt sits inside the crown's hanging dry fronds, which stay; restores the hand-set rows and the skirts), `--no-lawn-blades` (`eo-render` `lawn_blades.rs`, `lawn_blades_cull.wgsl`, `lawn_blades_draw.wgsl`; active only with `NATURE_TURF` and also off under `--no-turf`: GPU near-field 3D manicured lawn blades pass over tended park turf; default `medium` is unchanged), `--no-dolores-life` (`eo-landmarks` `dolores_life.rs`, `eo-app` `dolores_visitors.rs`: terrain-draped picnic blankets, sun-shades, bicycles, and distance-scoped rigged park visitors within 420 m), `--dolores-optics` / `--no-dolores-optics` (`eo-render` `look.rs`, `cc0.rs`, `draw.wgsl`, `sky_atmo.wgsl`, `props_draw.wgsl`, `props_leaf_pbr.wgsl`; on with `--play` or `--play-look`, off on plain `medium` runs unless asked, last flag wins: daytime sky and coastal aerial perspective, park surface PBR detail, and botanical foliage light transport) |
| Bridges & Golden Gate crate roll-ups | `--no-bridges2`, `--no-bridges3`, `--no-bridges4`, `--no-bridges5` (`--no-gg3-bridge`), `--no-gg-aging`, `--no-gg2-{camera,daylight,water,ground,far,vegetation}`, `--no-corridor-traffic`, `--no-deck-walkers`, `--no-gg3`, `--no-gg3-{perf,sky,colour,ground,rock,vegetation,water}`, `--no-grass2`, `--no-grass3`, `--no-flora`, `--no-flora2` |
| Load | `--no-join-warm` (stage A6's street joins: each solve builds its street tiles one by one as it reads them, within the play tile budgets; by default the street worlds the joins solve on keep every tile while loading and build the last solve's tiles on every core first. The joined streets and structures are the same either way; at 1:1 the joins took about 10 min of the play look's load). `--no-first-solve-warm` (the joins' first solve builds its street tiles one by one as it reads them; by default the tiles round the separated roads are built on every core first, 2026-12-08: 34 s to 3.4 s). `--no-driveway-groups` (eo-street `fit_driveways`: each driveway apron builds its receiving road's paving again, one drive at a time; by default the aprons are fitted a receiving road and tile at a time on every core). `--no-load-tile-hold` (eo-app `startup.rs`: the joined street world takes the play tile budgets at the joins' hand-over, and the load's city-wide sweeps (plazas and streetcar rails, shop lights, outcrops, distant trees) build its tiles again for every sweep; by default it keeps the loading budgets until streaming first settles or 600 s pass, about 3-4 GB more peak footprint for the load; the release cuts the caches on its own thread, about 170 ms of freeing that no frame waits for). `--no-lawn-mask-threads` (eo-render `lawn_blades.rs`: the lawn's hardscape masks are rasterized on the render thread alone; by default on every core). `--no-pipeline-threads` (eo-render `pipeline_threads.rs` and the vendored wgpu-hal, see `vendor/wgpu-hal/EARTH-ONLINE.md`: the renderer's, the props' and the rocks' pipelines are built one at a time where they are made, each waiting for Metal's compiler; by default their threads hand them to 12 worker threads (`EO_PIPELINE_THREADS`) and wait for them all before going on, and the `shader` perf tag logs each one's build. 2026-12-09, play look, medians: when the system's shader cache misses (a new build, or other builds' shaders pushed ours out), `startup: gpu: renderer` 133 s to 34 s and the first frame 145 s to 45 s, the slowest pipeline, about 27 s, now setting it; on a hit 4.9 s to 3.7 s and 15.1 s to 13.2 s). Each gives the same streets, structures, masks, pipelines and pictures; only the time to the first frame changes. Every launch logs its start-up phases as `startup:` lines, and the bench report keeps them under `load_ms.phases` (milliseconds and when each ended after process start) |
| Shader compilation | `--no-agents-relaxed-math` (see `vendor/wgpu-hal/EARTH-ONLINE.md`); `--no-pipeline-threads` (pipelines built one at a time, see Load) |
| Loop counters left out (opt-in) | `--trusted-loops` builds every shader without naga's added loop counters, so that Metal's compiler can unroll short loops and keep small arrays in registers. The other checks stay (indices, division, ray queries). `--no-trusted-loops` (default) keeps the counters. See `vendor/wgpu-hal/EARTH-ONLINE.md`. |
| Traced structures for tracing speed (opt-in) | `--fast-ray-structures` asks Metal to build the structures marked `PREFER_FAST_TRACE` for tracing speed instead of build time (macOS 26 and later). `--no-fast-ray-structures` (default) leaves the choice to Metal. |
| Command buffers made late (on in play through the measured defaults) | `--lazy-command-buffers` / `--no-lazy-command-buffers` (vendored wgpu-hal, `EARTH-ONLINE.md`): a Metal command buffer is made at its first command, so the empty one wgpu keeps for every pass's barriers is never made. The same commands go in the same order. Lab toggle `lazy_command_buffers`. |
| Kept residency set (on in play through the measured defaults) | `--keep-residency-set` / `--no-keep-residency-set` (vendored wgpu-hal `metal::residency_kept`): the Metal residency set that names the ray structures is made again only when their list changes, not at every submit. Same commands, same pictures. Lab toggle `keep_residency_set`. |
| Indirect command buffers (on in play through the measured defaults) | `--icb-draws` / `--no-icb-draws` (eo-render `icb_draws.rs`, vendored wgpu-hal `metal::indirect_commands`): long indexed multi-draws go through one Metal indirect command buffer instead of one call per slot; the same draws in the same order. Needs a second build of every render pipeline, so it is read when the device is made. `--icb-ray-draws` also takes the pipelines that trace rays. Lab toggle `icb_draws`. |
| Split frame finish (on in play through the measured defaults) | `--split-finish` / `--no-split-finish` (eo-render `split_finish.rs`): the bench's, the captures', play's and the window's frame is cut into four parts at pass boundaries, and three workers finish the first three while the render thread records the rest (lab toggle `split_cuts`: the places to cut at, as bits, 255 for all eight; with `--settled-uniforms` the parts go to the workers together after the frame's last uniform write). The same commands go in the same order, so the pictures are the same. It frees about 1.1 ms of render-thread CPU on the hyper play look but costs GPU time (wall +0.07 to +0.49 ms on street_walk, kit_street and city_overview), and it lowers the bench's frame total (render-thread CPU plus GPU, summed) while fps drops, so it stays off; off: one command buffer a frame, finished on the render thread |
| Front-wheel steering pace (on everywhere) | `--steer-slew` / `--no-steer-slew` (eo-app `agents.rs` `steer_follow`): the player car's front wheels are drawn easing towards the physics steering angle (time constant 0.08 s) and never faster than 120 degrees a second. The road rack swings to full lock in 0.10 s on keys and in one step on a stick (400-2,000 degrees a second), which read as wheels snapping and lagging; a real road wheel turns about 25-65 degrees a second. Handling is unchanged; the drawn wheels trail a fast flick by up to ~0.3 s. Off: the raw rack angle, as before |
| Camera feel (on in the play look, without shake; else opt-in; local play) | `--camera-feel` / `--no-camera-feel`, and with it `--no-camera-shake` / `--camera-shake` (eo-player `camera::feel`, `DriveCamera::pose_feel`, `Player::camera_feel`). The car, bicycle and boat camera's boom follows the heading through a critically damped spring (exact closed-form step, T. Lowe, Game Programming Gems 4, 2004; omega 6/s: a 90-degree turn is within 2 % in 0.98 s and never overshoots) and hangs from an anchor sprung to the vehicle (omega 8/s: no lag at a steady speed, a/omega² back under acceleration, up to 0.6 m run-on at a crash stop); it aims up to 4 m ahead of the vehicle by speed (full at the fast-lens speed, 28 m/s) and up to 0.5 rad into the turn by the path's curvature. Trauma screen shake (Eiserloh, GDC 2016: trauma 0-1, shake = trauma², smooth gradient noise, rotation only, up to 2.5 degrees yaw and pitch and 3.5 degrees roll, decays in 0.8 s) from hard landings on foot (from a 1 m drop to full at 6.1 m, the CDC field-triage fall height), vehicle impacts (a speed change in one step past 2 g of tyre braking, full at 40 km/h, the FMVSS No. 208 barrier speed), jolts and kerbs struck (a quarter at most). Frame-rate independent (30, 60 and 144 fps within 1 cm and 0.01 degrees). Not online (`--connect` accepts both and ignores them). Off: the cameras as before, bit for bit. In the play look it is on with shake off unless one of the four forms is given; play also eases between the chase view and the eye over 0.55 s. `--no-camera-shake` keeps the lag and look-ahead and turns off only the shake |
| Motion at the display time (on everywhere) | `--motion-interp` / `--no-motion-interp` (both parts), `--agent-interp` / `--no-agent-interp`, `--player-interp` / `--no-player-interp`: the simulation's traffic and people and the player's body and cars step in whole 1/60 s steps, and a frame used to draw the newest step. At frame times that are not whole steps (13.9 ms at the hyper look's ~72 fps, 8.3 ms at 120 Hz) a frame showed 0, 1 or 2 steps of motion: about one frame in five repeated the last pose or jumped two, so the traffic and the world round the player's car moved in a stop-go beat, and a repeated frame gave the previous-pose tracker no motion, so the motion blur dropped out and the wheels' spokes popped sharp. The agent part (eo-agents `interp.rs`, eo-app `agents.rs` `AGENT_INTERP`) keeps the feed's last four builds with their simulation times and draws each instance between the two around a clock that runs on the frame time 1.5 steps (25 ms) behind the newest build: position, speed, steer and scale linearly, orientation by the shorter arc, a wheel's spin by the shorter arc of a turn, a walk or standing loop only forward (its wrap held); paired build to build by index or the nearest same body; a held frame (time stopped) draws the newest build exactly. Off with `--npc-hero`'s live poses and online (the client blends the server's frames). The player part (eo-player `Player::step_blend`, `PLAYER_INTERP`) draws the body, the cars, their cameras and the contact-physics traffic between their poses before and after the newest fixed step by the accumulator's remainder, up to one step (16.7 ms) behind the physics; handling is unchanged. Each drawn frame then moves by its own time (tests: within +-3.5 % at the hyper, 120 Hz and 60 Hz frame times, against 19 % repeated and 4 % doubled frames before). Off: the newest whole step, as before |
| Visibility and streaming | `--no-occlusion`, `--no-view-detail`, `--no-upload-ring`, `--no-submit-pacing`, `--no-indirect-count`, `--no-count-emulation`, `--no-bounded-draws` (wins over `--bounded-draws`), `--no-city-classes`, `--no-city-glass`, `--no-volume-classes`, `--no-motion-bounds`, `--no-probe-face-counts`, `--no-cut-window`, `--no-turn-memory`, `--no-recovery-cascades`, `--no-overflow-window`, `--no-vm-blocks` (macOS VM block cache janitor idle wait defaults to 10 s; `EO_VM_CACHE_IDLE_S=S` overrides, 0 keeps every block) |
| Interface and sound | `--no-hud`, `--no-audio`, `--audio-null`, `--no-settings-apply` |
| Optional assets | `--no-external` (read each set only from its `EO_*_ROOT` env var, not `external/`) |
| Online (`--connect`) | `--no-remote-bodies`, `--no-name-tags`, `--no-player-contact`, `--no-shared-sky` |
| Photo mode | `--no-photo-mode`, `--no-dof` |
| Fly mode (`--play`) | `--no-fly-mode` |
| Planetary flight (`--play --planet`) | `--no-planet`, `--no-planet-cache` |
| Regional exteriors (`--play --planet --planet-package FILE`) | `--no-planet-package` |
| Regional ground and sea (`--planet-surface-detail`) | `--no-planet-surface-detail` |
| Regional soil and rock colour (`--planet-ground-albedo`) | `--no-planet-ground-albedo` |
| Regional kit membrane laps (`--planet-roof-laps`) | `--no-planet-roof-laps` |
| Regional survey colours on secondary hits (`--planet-trace-finishes`) | `--no-planet-trace-finishes` |
| Surveyed regional paths (`--planet-footways`) | `--no-planet-footways` |
| Mapped regional road outlines (`--planet-cover`) | `--no-planet-cover` |
| Surveyed regional asphalt parking (`--planet-parking`) | `--no-planet-parking` |
| Surveyed regional grass (`--planet-turf`) | `--no-planet-turf` |
| Surveyed regional benches (`--planet-furniture`) | `--no-planet-furniture` |
| Mapped regional trees (`--planet-trees`) | `--no-planet-trees` |
| Regional lighting (`--planet-lumen`) | `--no-planet-lumen` |
| Regional kit clusters (`--planet-clusters`) | `--no-planet-clusters` |
| Secondary kit walls (`--pcg-city-infill`) | `--no-pcg-city-infill` |
| Floor trim on fitted kit walls (`--pcg-opening-trim`) | `--no-pcg-opening-trim` |
| Compact sun receivers (`--vsm-compact-receivers`) | `--no-vsm-compact-receivers` |
| Map teleport (`--play`) | `--no-map-teleport` |
| The map's places (the pause map's pins of the landmarks and a fuel station, `--play`, `--ui`, `--capture-ui`) | `--no-map-places` (the map's other marks as they are; `--no-map-pois` leaves out every mark) |
| The map's rail lines (every running way of BART, the Muni Metro, the streetcars, the cable cars and Caltrain, each line in its colour, `sf-rail-lines.json`) | `--no-map-rail-lines` (only the tunnel ways of `sf-rail-tunnels.json`, with `--subway`, BART's blue and the rest the Muni's red, as before) |
| The pause map's station badges (a round train badge, a fixed size in pixels) and, zoomed in, garage badges | `--no-map-station-icons` (each station's and garage's dot, as before; the HUD radar always draws the dots) |
| The pause map's layer toggles (Landmarks, Stations, Transit lines, Parking, Fuel, each with its count, and the lines' key: the map's legend) | `--no-map-layers` (no panel; every mark drawn) |
| The map's transit lines hidden until the player shows them | `--no-map-hide-lines` (the lines shown from the start) |
| The map marks' palette (`map_palette.rs`: "harbor", the freeways a quiet slate; `--map-palette-signal`, `--map-palette-glass`) | `--no-map-palette` (the classic colours: pink, blue and green badges, white garage dots, amber freeways) |
| The map's declutter (nearby place pins cluster into a count badge, a click zooms in; labels that would overlap wait) | `--no-map-declutter` (every pin and label drawn) |
| A map pin's card: distance and walking time (California MUTCD 3.5 ft/s) | `--no-map-walk-time` (the card without them) |
| DevLogs drawer (opt-in) | `--no-devlogs` |
| Daylight shoulder (on in play through the measured defaults) | `--daylight-shoulder` reduces bright midtones by at most 0.85 stops when the Hyper camera and photo meter lift a clear daytime view. The scene tone curve and one-camera mode bypass it. Deep shade and intense peaks keep their existing response. The meter, lighting and material maps stay unchanged. `--no-daylight-shoulder` restores the original display shader. |
| Outdoor shade exposure (on in play through the measured defaults) | `--shade-exposure` / `--no-shade-exposure` recovers outdoor daylight shadow detail below middle grey. The hyper camera uses a global luminance response with a smooth taper below middle grey and protection for bright colour channels. The legacy camera uses its existing local exposure meter, with up to half a stop more recovery at four stops below grey under cloud. Both keep the global exposure target and highlight response. Fades in between sunrise and 15° sun altitude and fades out inside garages, lifts, stations and tunnels. Disabled by default in play and captures. |
| Camera balance and meter (play look) | `--wb-luma-weight` / `--no-wb-luma-weight`, `--sunlit-meter` / `--no-sunlit-meter`, `--shade-balance` / `--no-shade-balance` (on in `--play` and `--play-look`, opt-in elsewhere; all act only under `--cine-camera`, cine_post.rs `CAM_BIT_WB_LUMA`, `CAM_BIT_SUNLIT`, `CAM_BIT_SHADE_BAL`): the grey-world white balance weighs each surface block by the light it sends, not by its area, so a half-shaded frame's sunlit ground sets the balance; by day the meter never exposes a frame brighter than its sunlit surfaces call for (as far as its surfaces are sunlit, `CAM_SUNLIT_SHARE`), and the local exposure gives the shade back what that took (`CAM_SUNLIT_SHADE_EV`). The shade's balance takes half the shade's sky-blue cast off (its colour measured against the sunlit surfaces' in the frame, by day, `CAM_SHADE_BAL_DEGREE`), moving only the light's colour, not a shaded surface's own chroma. A half-shaded street's sunlit asphalt stays where a sunlit street's is instead of washing out; a sunlit frame, a frame under a cloud's shadow or down a shaded canyon, and the night are metered as before. Each `--no-` form restores main's frame |
| Bike lane green (play look) | `--bike-lane-green` / `--no-bike-lane-green` (on in `--play` and `--play-look`, opt-in elsewhere; acts only with `--bikeways`, eo-street `bikeway::srgb_bytes`): the bike lane's green colored pavement is drawn at the standards' colour (inside the 23 CFR 655 green box, luminance `GREEN_LUMINANCE` 0.18). Its linear albedo is written as the sRGB bytes the street shader decodes; before, the linear values went in as they were and were decoded a second time, so the lane drew a near-black green at about a fifth of that luminance. `--no-bike-lane-green` restores main's frame |
| Bike lane posts and matte lane paint (opt-in, under review) | `--white-posts` / `--no-white-posts`, `--matte-lane-paint` / `--no-matte-lane-paint` (off by default in plain runs, `--play`, `--play-look` and every `--quality` tier; read when the shaders are built, eo-render `weathering::white_posts`, `weathering::matte_lane_paint`, `WX_WHITE_POSTS` / `WX_MATTE_LANE_PAINT` compile-time constants in `draw.wgsl`'s `street_paint_surface`): `--white-posts` keeps a tubular marker's upright side (eo-street `tubular_marker`, the only upright street paint) free of the road paint's wear (the scanned bare mask, `--grime`'s `wx_paint`, `--street-pbr`'s `sp_paint_wear` and `--streetscape-look`'s `ssl_paint`), which is drawn by the road's plan coordinates and so smeared up the post; `--matte-lane-paint` gives a wide coloured surfacing (`--area-paint`'s areas, a green bike lane) the carriageway's roughness and reflection class (`ST_ASPHALT_ROUGHNESS`, `ENV_ASPHALT`) instead of a line's, INFERRED from the surfacing's anti-skid aggregate. Off, the constants are `false` and the frame is as before |
| Opt-in vegetation, camera & streetscape switches | `--species-table` (`eo-props/data/sf-tree-species-v1.json` archetype/form table), `--allometry-fix` (cited DBH overrides with `--tree-sizes`), `--young-trees` (3.0 in placeholder sizing rule with `--tree-sizes`), `--species-lod` (`eo_props::eztree::species_lod_enabled`: per-species window/far tree forms), `--camera-hue` (Oklab hue-preserving luminance curve under `--cine-camera`), `--streetscape` (`eo-streetscape` welded tile pass), `--streetscape-look` (layout-driven street/sidewalk PBR), `--aged-signs` (physically grounded weathered traffic, street-name & storefront signage, `SF_AGED_SIGNS`), `--structure-weather` (bridge/viaduct/tunnel weathering), `--car-signals` (live vehicle turn/brake/emergency lamps), `--traffic-incidents` / `--traffic-emergencies` / `--injury-fx` (each off by default except `--injury-fx`, each with its `--no-*` kill switch) |
| Shop patrons by the hour (opt-in, under review) | `--shop-patrons` / `--no-shop-patrons` (off by default in plain runs, `--play`, `--play-look` and every `--quality` tier; acts only with `--shop-light`'s shop rooms): who stands behind a shop's window follows its trade's opening hours (cafes 06:30-19:30, bars 15:00-02:00, restaurants 11:00-23:00, markets and shelved shops 06:00-22:30, laundromats and gyms 06:00-23:00, other retail 09:00-20:30; the hour from the cinematic look's clock, every trade open without it) and, only after dusk (weighed by the windows' dusk, `rooms_env.x`), the shops' evening occupancy (`rooms_env.z`): by day an open trade has the people it has without the switch scaled by its hours alone (staff 62 %, a customer 42 %, each times the trade's open share; a shut trade empty), after dusk times the occupancy as well (x 0.88 from about 19:30); a busy trade's room 3.4 m wide or more may hold a second patron; the cards sway and stroll slowly by the world clock. Its code is compiled out when off (`// sf:SHOP_PATRONS` blocks in rooms.wgsl and shop_rooms.wgsl, `ShaderFeatures::shop_patrons`): the shader text is main's |
| Underwater environment (opt-in, under review) | `--pier-piles` / `--no-pier-piles`, `--kelp-variety` / `--no-kelp-variety`, `--fish-flight` / `--no-fish-flight`, `--bed-ripples` / `--no-bed-ripples`, `--kelp-forest` / `--no-kelp-forest`, `--fish-life` / `--no-fish-life`, `--harbor-seals` / `--no-harbor-seals` (eo-render `ocean_life::ENV_*`; off by default in plain runs, `--play` and `--play-look`, drawn where the group-20 habitats are; the last form of each wins): fouled piles from the bed to the deck under the Ferry Building's and The Embarcadero's piers, kelp that varies blade by blade and plant by plant and leans with the tidal current, fish that give way to the diver, ripples sized and turned by the waves working the bed, a bull-kelp forest with a surface canopy, surge motion and a far layer to about 42 m in place of the older kelp forms (off: the older kelp, the window's 15 m reach), the reef's and kelp bed's fish species with their own swimming, and (with `--fish-life`) a harbor seal passing the diver now and then. See [Swim the Pacific and San Francisco Bay](#swim-the-pacific-and-san-francisco-bay) |
| Reef rock and life (on in play through the measured defaults) | `--reef-life` / `--no-reef-life`, `--bay-bed-life` / `--no-bay-bed-life` (eo-render `ocean_life::ENV_REEF_LIFE`, `ENV_BAY_BED_LIFE`; on in play through the measured defaults, off in plain runs in plain runs, `--play` and `--play-look`, drawn where the group-20 habitats are; the last form of each wins): the Pacific stones drawn as Franciscan rock families with outcrops, aprons and the life on the rock, and the Bay's stones and bed with barnacles, mussels, silt and shell; off, the habitat draws its stones as before. See [Swim the Pacific and San Francisco Bay](#swim-the-pacific-and-san-francisco-bay) |
| Cinematic grade retune (opt-in, under review) | `--grade-retune` / `--no-grade-retune` (off by default in plain runs, `--play`, `--play-look` and every `--quality` tier; acts only under `--look cinematic`): the grade's day and golden-hour keys are replaced by retuned ones, the night, blue-hour and overcast keys kept. Without the camera model (eo-look `RETUNE_GRADE_KEYS`): day contrast 1.06 -> 1.12 about pivot 0.45 -> 0.42, saturation 1.0/1.03 -> 1.02/1.12 (shadows/highlights); evening golden hour contrast 1.08 -> 1.14 about 0.42 -> 0.40, saturation 0.96/1.10 -> 0.99/1.18, shadow balance [0.95, 1.0, 1.06] -> [0.92, 0.992, 1.095], highlight balance [1.05, 1.0, 0.92] -> [1.075, 1.004, 0.885]; morning golden hour contrast 1.08 -> 1.11 about 0.42 -> 0.41, saturation 0.97/1.07 -> 0.99/1.12, a wider warm/cool split: more contrast, saturation and split than main's. Under `--cine-camera` (cine_post.rs `CAM_GRADE_KEYS_RETUNE`, and the `--white-balance` preset taken from them): golden hours' contrast 1.14/1.16 -> 1.13/1.15 (am/pm), highlight saturation 1.15/1.20/1.12 -> 1.12/1.15/1.10 (am/pm/day), the golden hours' and the day's warm cast milder (the day's preset blue/red 0.953 -> 0.990, the evening's 0.875 -> 0.926): under the camera model, which the play look draws, the retune is gentler than main's, not stronger. The keys are chosen when the grade's tables are baked at start (`ShaderFeatures::grade_retune`); off, the tables are main's |
| Kit roof relief (on in `--play` / `--play-look` since the blind review of 2026-12-05) | `--kit-relief` / `--no-kit-relief` (eo-kit `relief.rs`, set in eo-app `kit_look_switch`; no shader code): each flat roof's packaged units and condensers stand on a membrane-wrapped curb or steel rails in a painted steel casing (painted white or light grey by use and age), with a louvred coil section (a dark coil behind slats), fans with shrouds and grilles on top or a fan grille on a split condenser's front, service panels with seams and handles, a disconnect box, and a line set or conduit on supports to a pipe portal by the roof edge; exhaust fans become mushroom fans on curbs, vent stacks and flues round pipes with boots and a rain cap, raised ducts stand on struts with flanged joints, hatches and skylights get hinges, handles and frames, bulkheads a steel door; the roof membrane runs up the inside of parapets and round bulkhead bases with a termination bar; domed drains and walkway pads from the roof access to the units; flat copings take a weathered top, a drip lip under the street-side overhang and a 2 cm chamfer whose normals blend into the faces beside it. Existing finishes only. Copings, flashing, curbs, rails, the coil section and the fan discs keep to rung 2; the sub-decimetre parts are `roof-plant-detail` (dropped at rung 2). Its tag (`kit-relief-v1`) joins the kit tile cache key (and the far layer's, which keys on it); off, the cook is byte-identical (`eo-kit/tests/kit_relief.rs`, `cargo run --release -p eo-kit --example relief_census -- [step] [--kit-relief]`). On a 1 in 41 sample of the city: rung 0 +20 % triangles, rung 2 +6 %. |
| Far city canyons and lit storeys (on in play through the measured defaults) | `--far-city` / `--no-far-city` (on in play through the measured defaults, off in plain runs everywhere, also in the play look; eo-render `facade::far_city_from_args`, hlod.rs `FC_*`, hlod_draw.wgsl `SF_FAR_CITY`): each district's roofs are rastered at load into a 4 m height field over the city (R16Float, 4480 x 4608 texels, 41 MB on the GPU and its 41 MB CPU copy); the far walls and roofs (cells and districts, past 300-480 m) keep the sky their street canyon leaves them (darker toward a wall's foot, a roof under a taller neighbour) and lose the key light where the roofs toward the sun rise over the ray; a low building's lit windows by night come in households along its storeys (each its own lamp, 2,400-4,500 K, and level over two stops); interactive `--play` draws to `camera::FAR_CITY_FAR_M` (13 km) instead of 4.2 km. Off: the code compiled out, no field made, the frame as before |
| The air and the lens (opt-in, under review) | `--air-lens` / `--no-air-lens` (off by default in plain runs, `--play`, `--play-look` and every `--quality` tier; acts only under `--look cinematic`; its shader code compiled out without it, `SF_AIR_LENS`): the cinematic haze takes the aerial-perspective table (the sky tables' own medium and `--haze-medium`'s aerosol: the Mie phase toward the sun, the planet's shadow, the multiple scattering) with the city's own aerosol layer (0.08/km at the ground, 500 m scale height, INFERRED: a ~22 km visual range with the tables' column) and the golden hour's marine air as deltas, the resolve carries the air's colour through the transmittance (a far sunlit face warmer, its shade lifted toward the sky's blue), no longer pulls the skyline's haze back (`AAA_AERIAL`) and gives thin geometry the same layer, and past the table's 40 km the path relaxes to the sky drawn at the horizon, so the sea and the far land meet the sky with no step (sky_volume.wgsl `vol_air_aerial`, sky_resolve.wgsl `rs_air_chroma`); under a nautical twilight (sun 6.5-16 deg down, where the tables' half floats underflow into flat terraces) an analytic twilight sky stands in for the tables: the natural twilight's zenith on the city glow's photometric scale (held under 0.18 of the hour's grey), deep blue overhead, paler toward the horizon, a warm glow over the set sun (`vol_air_twi_sky`); under a deck (the beam through it under 1) the haze's and the clear sky's sunward glow go by the beam and the clouds under a veil take no forward lobe from its scattered light, so a drizzle deck shows no disc round a hidden sun; the camera's highlights' room by day goes from 2.5 to 3.6 EV over grey, a sunlit frame whose brightest 0.1 % fall short is expanded over 1 EV (at most x1.6) until they sit 3.8 EV over grey (sRGB ~241: six SF street photographs read 246-255 at the 99.9th percentile, the play look's sunlit cards 205-222), the day's chroma x1.08 (with `--white-balance`), the night's key and the meter's lift rise 0.55 EV, and the `--camera-sharpen` band takes no overshoot and fades out across silhouettes (no ring round a pole or a palm against the sky; texture keeps its gain) (cine_post.rs `air_lens_terms`, `CAM_AIR_*`). Off, the frame and its cost are main's |
| Night practicals (on in `--play` / `--play-look`) | `--night-light` / `--no-night-light` (on in `--play` and `--play-look` since the blind review of 2026-12-05, off in plain runs and every `--quality` tier; the last form wins; eo-sky `night::night_light`): at night the unlit fill stands for the city's skyglow and the spill no light record carries (`night::NIGHT_LIGHT_UNLIT_LUX`, 0.4 lux, against the 0.8 lux `--night-photometry` gives it: the lamps' own inter-reflection is `--lamp-bounce`'s), the lamps' lux scale and the exposure's meter unchanged; under the cinematic look a cobra head's pool is drawn as RP-8 draws it (eo-sky `cine_lamps::nl_cobra_shape`: the batwing's gain 2.2 -> 1.0, its roll-offs along 50-80 deg and across 40-72 deg, the nadir kept at the 30 lux RP-8 peak: on a 35 m spacing an average of ~17 lux and 4:1 to the minimum where the batwing gave a flat 21 lux slab at 3:1), so each lamp shows its inverse square and the pools overlap, the far lamps' pool decals the same shape; the street lamps take their street's own palette (eo-sky `cine_lamps::street_tint`: SFPUC's 3000 K on most streets, the 4000 K and sodium heads its streets keep) in place of the per-pole mix, an append-only hunk in sky_lights.wgsl; the lamp glare is a soft core and a faint halo (two Gaussians, the rays' energy and length kept, sized by the frame's height) in place of the six-ray starburst, and a lamp's lens a soft core; a low beam's cut-off fades on the road over 1.2 deg (a car's pitch and the road's grade), its foreground joins the hot spot without a knee and its cone's outer edge opens 1.5 x (FMVSS 108's 4D-20L/R spread); a dry road's sheen under a street lamp or a low beam stays within the CIE R3 table's luminance coefficient (1.5); a props street light's cone softens over most of its angle; past the lamps' clusters the far streets' lamp map is read through a cubic B-spline with each pool's contrast over the street's mean restored. Its shader code sits behind `// sf:NIGHT_LIGHT` and `ShaderFeatures::night_light` (`SF_NIGHT_LIGHT`); off, every shader, uniform and frame term is main's. By day nothing changes |
| Golden Gate Park AAA assets (opt-in) | `--park-aaa-assets` / `--no-park-aaa-assets` (off by default in plain runs, `--play`, `--play-look` and every `--quality` tier; enabled by `--golden-gate-park-all`; eo-app `park_aaa_assets`, eo-render `ShaderFeatures::park_aaa`, `// sf:PARK_AAA`, `// sf:UV0_MAPS`): loads the Cycles-baked Golden Gate Park hero GLBs (`public/assets/park-aaa/`, hash-verified) and optional Poly Haven CC0 park models (`external/park-cc0/` via `setup-assets.py`) with Metal-safe UV0 PBR maps and alpha-cutout foliage (`F_ALPHA_MASK`), suppressing only the procedural stand-ins whose GLBs actually loaded. Off: its shader code is compiled out (`SF_PARK_AAA` / `F_ALPHA_MASK` absent) and the park draws procedurally as before |
| Cinematic photoreal shaders (on in `--play` / `--play-look`) | `--cinematic-shaders` / `--no-cinematic-shaders` (on in `--play` and `--play-look` since the blind review of 2026-12-05, off in plain runs and every `--quality` tier; acts only under `--look cinematic`; eo-render `LookOptions::cinematic_shaders`, `ShaderFeatures::cinematic_shaders`, `SF_CINEMATIC_SHADERS`): enables the Phase 5/6 cinematic daylight warm sun scaling & rim (`look_light.wgsl`), Mie sky aureole, quadratic IGN micro-contact shadow (`sky_light.wgsl`), strictly forward-scattered crepuscular shafts & coastal Mie glow (`lit_fog.wgsl`), filmic halation/finish, 4K resolution-independent grain & micro-clarity sharpen (`look_cine.wgsl`, `look_cine_camera.wgsl`), and cinema-lens bloom octave weights (`cine_post.rs`). Off: restores prior output with zero cost on `medium` |
| Physical high-sun color (on in play through the measured defaults) | `--neutral-sun-key` / `--no-neutral-sun-key` (on in play through the measured defaults, off in plain runs): in the near-city physical daylight shader, fade the extra cinematic sun tint toward the physical sun's chromaticity from 30 to 50 degrees in clear weather, preserving direct luminance. Night, low sun, indoor light, and forward props retain their usual source response. |
| Game-cinematic lookdev (opt-in) | `--game-cinematic` / `--no-game-cinematic` (off by default in plain runs, `--play`, `--play-look` and every `--quality` tier; eo-render `LookOptions::game_cinematic`, `ShaderFeatures::game_cinematic`, `SF_GAME_CINEMATIC`): zeroes unshadowed world rim fill, synthetic wall grazing rims, night-indigo lift, and veiling-glare black-floor lift (`look_light.wgsl`, `look_cine_camera.wgsl`); adds outdoor/rain/night crevice negative fill and routes steep wet hills + wet non-mirror road films away from mirror puddles and half-res RT sky-miss glare (`sky_light.wgsl`, `look_light.wgsl`); tightens near-field GTAO/SSGI tangent bias (`surfaces_ao.wgsl`, `surfaces_ao_gi.wgsl`); adds anthropogenic stair tread/riser wear, 26 mm micro-beveled chipped nosings, weathered retaining-wall rain drips & mossy footing, burnished handrails, and vertical retaining-wall rain runs (`street_pbr.wgsl`, `draw.wgsl`); adds 3D micro-floret breakup, backlit/oblique petal translucency, and rain sheen to switchback botanicals (`props_draw.wgsl`); and upgrades post-TAA film grain to 2-octave C/M/Y dye-cloud grain at all resolutions (`look_cine_camera.wgsl`). Off: compiled out (`SF_GAME_CINEMATIC = false`), 0 ms overhead |
| Real-world reference lookdev pass (opt-in, under review) | `--ref-lookdev` / `--no-ref-lookdev` (off by default everywhere, including plain runs, `--play`, `--play-look` and every `--quality` tier; `eo_render::garage_lights::set_ref_lookdev`, `SF_REF_LOOKDEV`, `// sf:REF_LOOKDEV_CITY+`; see `Docs/GAME-REF-AUDIT.md`): cuts unlocalized night garage ceiling fill in favour of localized radial LED soffit halos and moody night covered-deck exposure (`sky_light.wgsl`, `cine_post.rs`), adds view-elongated anisotropic 4-ft LED grazing floor streaks and open-perimeter horizon Fresnel sheen (`sky_light.wgsl`, `look_light.wgsl`), renders bright garage lift doors and bins as true brushed metallic stainless steel and red fire cabinets as glossy enamel (`cc0.wgsl`), adds substrate-accurate `$aged-sign` weathering on garage & street signs (`cc0.wgsl`, `props_draw.wgsl`), warms weathered concrete decks and exterior California precast concrete + midday outdoor headroom (`cc0.wgsl`, `cine_post.rs`), and tightens near-field contact AO (`surfaces_ao.wgsl`). Off: compiled out (`0.000 ms`, bit-identical baseline) |
| Unified hyper-real camera & tone mapper (on in `--play` / `--play-look`) | `--hyper-tonemap` / `--no-hyper-tonemap` (on by default in `--play` and `--play-look` after matched outdoor, subway, rain, and underwater captures; off in plain runs and every `--quality` tier; acts under `--cine-camera`; eo-render `hyper_tonemap.rs`, `hyper_tonemap.wgsl`, `LookOptions::hyper_tonemap`, `ShaderFeatures::hyper_tonemap`, `// sf:HYPER_TONEMAP+`): replaces the stacked local bilateral shadow lift (`cam_local`), filmic finish S-curve, red film halation, 3D LUT grade, and colored grain with one global physical exposure, strict `f(0) = 0` black anchor, daylight-anchored WB (preserving golden-hour warmth and night tungsten/LED split), C¹ sensitometric AgX inset/outset tone curve with smooth night specular lift, neutral-safe bimodal Oklab color rendering, edge-guarded non-ringing micro-clarity, restrained coated-prime `cos^4` falloff (`0.14`), full `--anamorphic-lens` HDR streak compatibility, and physical ISO-coupled luminance sensor noise (`-33%` GPU `post` pass time). Off (`--no-hyper-tonemap`): compiled out completely (`0.000 ms`, bit-identical baseline) |
| Whole-scene tone mapping (opt-in) | `--play --scene-tonemap` or `--play-look --scene-tonemap` uses one luminance curve for the full HDR scene, including the sky, sun, water, lights and lens effects. It reserves color in bright surfaces, keeps more shadow detail at night and limits how much bright windows darken a street. Ocean and inland dives use the same curve after depth exposure. The HUD is drawn separately. Requires the cinematic camera and `--hyper-tonemap`. This curve takes precedence over `--natural-grade` and `--exposure-rolloff`. The separate `--one-camera` path bypasses it. `--no-scene-tonemap` restores the previous curve and metering. The last switch wins. |
| Natural color grade (opt-in) | `--play --natural-grade` or `--play-look --natural-grade` limits the extra Oklab chroma gain to 8% and removes the separate blue boost for sky, fabric and paint. It uses the existing cinematic `--hyper-tonemap` curve and leaves exposure, white balance and neutral greys unchanged. `--no-natural-grade` restores the usual gain. The last switch wins. For a separate comparison, `--exposure-rolloff` or `--one-camera` uses its own curve and bypasses this grade. |
| Transient eye-adaptation glare (on in `--play` / `--play-look`) | `--adapt-glare` / `--no-adapt-glare` (on by default in `--play` and `--play-look`; off in plain runs, every `--quality` tier, `--bench`, `--play --bench`, `--ui`, and `--connect`; acts under `--cine-camera`; eo-render `adapt_glare.rs`, `look_cine_adapt_glare.wgsl`, `CAM_BIT_ADAPT_GLARE`, `SF_CAM_ADAPT_GLARE`): GPU temporal dark-adaptation state machine inside `cam_adapt` (`cine_camera.wgsl`) driving a brief, intense optical dazzle burst (velvety tear-meniscus horizontal streak + shimmering 6+12-ray ciliary corona starburst + localized HDR bloom halo + tunnel-exit bloom veil, strict `f(0) = 0`) when dark-adapted eyes suddenly turn onto bright light sources (streetlamps, headlights, neon, or sunlight exiting a tunnel/shade), smoothly decaying to exact zero over ~0.6–1.6 s as the eye adapts so steady viewing stays crisp with zero permanent lines. Re-arms cleanly after returning to darkness. Off (`--no-adapt-glare`): compiled out completely (`0.000 ms`, stubbed) |
| Material parallax (opt-in) | `--advanced-pbr` includes `--material-parallax`. Use `--no-material-parallax` to disable it independently. The shared height trace works for scanned surfaces, paving, park materials and opaque height-bearing UV0 maps. Off restores the existing surface and plaza relief paths. |
| Wall condition (on in play through the measured defaults) | `--wall-condition` / `--no-wall-condition` (the last wins; on in play through the measured defaults, off in plain runs, read at launch). Wear on the street walls of every kit building, each mark with its cause on the building's plan (eo-kit `condition.rs`, `wall_marks.rs`): a dirt run under a sill end, a vent, a pipe or a hose bib; rust below metal fixed to the wall; 0 to 3 repaint patches on a front; a torn peel beside at most one window; a dirt line at the wall's foot. Each mark is a polygon a few millimetres off the wall in the wall's own material with its paint changed, so it takes that material's roughness and normal and is lit as the wall; no new shader, texture or pass. Near rung: all marks; mid rung: patches, peel and foot line at half contrast; far: none. With `--street-life`, graffiti, posters, buffed patches and heaps are placed per building by that building's own land use, over its own width; homes and civic buildings get none. With `--yard-detail`, the rear fences age span by span (eo-props `yards.rs` `wear`): missing, slipped and replaced boards, uneven tops and a darker foot. Tunables, with unit, range and default, are `condition::KNOBS`. On, the kit tile cache key changes; off, meshes, decals and keys are as before |
| Kit walls on slopes (on in play through the measured defaults) | `--kit-wall-datum` anchors trim, age-model runoff and scanned leak bands to the kit floor. Damp follows the ambient ground estimate (8 m cells) where valid and falls back to the floor. `--no-kit-wall-datum` restores the shared height. Used by `--age-model`, `--trim-sheets` or `--decals-by-cause`. Scanned leaks also need CC0 decals. |
| Virtual paving feedback (opt-in) | `--vt-paving-feedback` resolves each active paving chart once per tap and shares the requested pages across its three PBR maps. Height marches keep their independent samples. This reduces the weight of surviving charts relative to other page requests. `--no-vt-paving-feedback` restores per-map feedback. |
| Visible page requests (on in play through the measured defaults) | `--vt-visible-feedback` takes virtual texture page requests from visible opaque pixels, one lookup per pixel and frame, and judges demand over eight frames. The opaque G-buffer shaders then write no buffer. Pages wanted only by hidden surfaces are no longer requested. It needs `--virtual-texturing`, a traced G-buffer and room for one more colour attachment, and takes the place of `--vt-split-feedback`. `--no-vt-visible-feedback` restores the counters in the shaders. |
| Resolved page table (on in play through the measured defaults) | `--vt-resolved-table` publishes virtual textures' page table with the search for a resident ancestor already done: one read finds the page that serves a lookup. The shaders then look up and sample both mips of a tap together, two anisotropic samples at a time. The samples and the page requests stay the same. `--no-vt-resolved-table` (default outside play) searches in the shader. |
| Local ray structures (on in play through the measured defaults) | `--local-ray-structures` builds every traced body, grove, moving leaf, street tile, building and room round its own whole-metre origin and places it with its instance. Rays return the same hits; a static mesh's distances can round by at most the spacing of its own positions. `--no-local-ray-structures` builds everything there. |
| Refitted ray bodies (on in play through the measured defaults) | `--refit-ray-bodies` moves the ray structure of a posed person, grove or moving leaf to its new pose instead of building it again, as long as its slot keeps the same mesh. Each slot is still built in full once every 64 updates. Rays meet the same triangles. `--no-refit-ray-bodies` (default outside play) builds them every frame. |
| Refitted moved geometry (on in play through the measured defaults) | `--refit-moved-ray-vertices` refits the ray structure that holds vertices rewritten in place (lifts, doors) in the same frame, at most 4 structures and 200,000 triangles a frame, without restarting the radiance field. Parts known to move (lift cars and doors, the Ferry Building hands, station gate leaves and beacons, market doors) get structures of their own at launch, so the parts around them are not refitted and lose no light; no rewritten structure loses its surface card. Off, a rewritten authored chunk is built again as before. `--no-refit-moved-ray-vertices` (default outside play). |
| Ordered ray structures | `--order-ray-structures` (default) makes ray passes and structure builds wait for each other. Metal does not order them by itself for bodies reached through the scene's structure. `--no-order-ray-structures` leaves the order open, and then no body is refitted. |
| Ray passes in turn (on in play through the measured defaults) | `--rays-in-turn` runs the passes that trace rays one after the other instead of side by side, where they slow each other down. The picture stays the same. It needs `--order-ray-structures`. `--no-rays-in-turn` (default outside play) lets them overlap. |
| Ray structures side by side (opt-in) | `--parallel-ray-builds` builds and refits the ray structures of moving bodies side by side, each with scratch memory of its own. The picture stays the same. It needs `--order-ray-structures`. `--no-parallel-ray-builds` (default) builds them one after the other. |
| Refitted ray scene (on in play through the measured defaults) | `--refit-ray-scene` moves the boxes of the structure that holds all ray-traced objects instead of building it again, as long as the same static objects and as many objects are in it. Every eighth time it is built in full. Rays hit the same triangles. It needs `--order-ray-structures`. Lab toggle `rt_refit_scene`. `--no-refit-ray-scene` (default outside play) builds it every frame. |
| Indoor lamp table (on in play through the measured defaults) | `--indoor-lamp-table` lets a ray hit inside the market look up which indoor lamp one of the frame's lamps is, instead of comparing it with the whole list. Every hit is lit by the same lamps, so the picture stays the same. Lab toggle `lamp_table` (it can only turn it off). `--no-indoor-lamp-table` (default outside play) compares. |
| Quiet probe faces (on in play through the measured defaults) | `--quiet-probe-faces` draws the faces of the reflection probes without asking for texture pages. Asking made the GPU shade every hidden layer of the city behind a face: 51 ms for one face in a saved underground frame, 1.5 ms without. The colour is the same for the same loaded textures; a fine page that only a probe looks at, from about a metre away, is no longer loaded for it. `--no-quiet-probe-faces` (default outside play) keeps asking. In a lab both face shaders are built and the toggle `quiet_probe_faces` (0 or 1) picks, at twice the face shader's build time at launch. |
| Far shade by ray (on in play through the measured defaults) | `--far-shade-by-ray` keeps the traced sun's soft answer where the blocker stands more than 85 m away. Without it the shadow map took over there, by a distance averaged over the denoiser's reach: hard dark islands in the sun flecks under street trees beside a tower's shade (Financial District, 10:32), and a tower's shade ending in a line instead of the metre or two the sun's disc blurs it over. People and cars read the shadow map as before. Needs `--rt-shadows`. Live as `far_shade_by_ray`; `--no-far-shade-by-ray` restores the text before, byte for byte. |
| Sun by footprint (on in play through the measured defaults) | `--sun-footprint` chooses the traced sun by how large a thing is on screen, so distance and lens count together. Its rays hold still in screen space, so a still camera gets the same shadow each frame. Where the sun's disc blurs an edge under 2 pixels, each full-resolution pixel traces its own 4 rays. The ray starts at most half a pixel off the surface, and the traced answer reaches as far as the traced scene holds the casters for that sun. Needs `--rt-shadows`. Lab toggle `sun_footprint`. `--no-sun-footprint` (default outside play) is the half-resolution pass with its fade at 140 to 180 m. |
| One sun answer (on in play through the measured defaults) | `--sun-one-answer` lets one blocker darken a pixel once. Under the far shadow rings the skyline field's march and `--far-sun-shade`'s sweep stand down, and the screen's contact shadow is compared with the shadow map (the darker) instead of multiplied. Lab toggle `sun_one_answer`. `--no-sun-one-answer` (default outside play) restores the text before. |
| Rays leave stand-ins (on in play through the measured defaults) | `--rays-leave-stand-ins` lets a light ray out of the simpler mesh it begins in. The rays see a tree's middle mesh while the near one is drawn, so a point in a fork can lie inside the traced wood; every ray from there ended at once and the fork drew hard black. A first hit nearer than 0.3 m on the inner side of a tree, prop, car or person is passed over, once. Buildings and streets are not touched. In play through the measured defaults. Lab toggle `rays_leave_stand_ins`. `--no-rays-leave-stand-ins` keeps the former text. |
| Keep the open probes (on in play through the measured defaults) | `--probe-share-rest` changes which pixels take their indirect light from the screen probes. Today one blocked ray to any of a pixel's four probes refuses the pixel, which then traces eight rays of its own; with the switch a blocked probe drops out alone, and the pixel keeps the open ones, renormalised, when they hold half of the weight. A probe under a millionth of the weight gets no ray. No blocked probe is read. The picture changes: those pixels take probe light in place of their own rays. In a lab the toggle `probe_share_rest` picks 0 (as before), 1 (only the millionth probes left out) or 2 (also the blocked ones), and `probe_rest_min` the share (0 to 1). `--no-probe-share-rest` (default outside play). |
| Rooms reflect rooms (on in play through the measured defaults) | `--rooms-reflect-rooms`: in an interior volume with no probe slot (a home's room), a rough wall or ceiling takes its reflected light from what the room has gathered at that pixel, not from the outdoor sky. Today the sky keeps a share of `1 - seal_sky` there and the ray stops at 0.5, which draws a hard line on walls and ceilings and adds light behind it. No ray is added. Volumes with a probe slot (stations), glass and floors are unchanged. Needs the traced reflections. In a lab the toggle `rooms_reflect_rooms` turns it on and off. `--no-rooms-reflect-rooms` (default outside play). |
| Rooms by traced light (on in play through the room base) | `--rooms-by-traced-light`: a room is lit by what the rays bring into it (sun, sky, lamps and their bounces) and by nothing else. Today a ray's hit in an interior volume also gets the volume's fixed light, which stood in for bounced light before the traced light carried it: 645 lux in a furnished house, the same from every side and strongest under a ceiling. In a lab the toggle `rooms_by_traced_light` is a sum of bits: 1 no fixed light at a gathering ray's hit, 2 no 1.45 gain on what a face in a room receives, 4 no fixed light at a mirror ray's hit, which asks the world's probes where the gather has no cell, 8 a mirror ray that leaves through a window finds the sky and the city. 15 with the switch, 0 without. Interior volumes only, stations and shops included; a face set back in an opening that looks out of it, as a garage door does, keeps the light from outdoors it had; what people, props and panes take from a volume's fixed light is unchanged. No ray or pass is added. `--no-rooms-by-traced-light` (default outside play). |
| Steadier bounced light in rooms (on in play through the room base) | `--room-bounce-mean` (with `--lumen-hit-cache` and `--bounce-by-ray`): the light kept for a small patch of a room's wall, floor or furniture is the mean of 64 samples of 4 bounce rays each, not of 8 single rays. A window fills a tenth of what a wall sees or less, so 8 rays meet it by chance and plain walls show faint dots and pale squares. A new patch takes its first 24 samples in successive frames, and then one every 8 frames as before; switching a lamp starts it again. Patches outside interior volumes keep their 8 samples and their rays. More rays near new patches while the camera moves. In a lab the toggles are `room_bounce_mean` (samples, 0 to 120, 0 as without) and `room_bounce_rays` (1 to 8, default 4). Not with `--hit-cache-regions`. `--no-room-bounce-mean` (default outside play). |
| Bulbs at their stated strength (on in play through the room base) | `--bulb-light` / `--no-bulb-light` (default outside play): a house plan's lamp with `true_lux` gives the candela the plan states, in every direction. Without it they are multiplied by the lamp's colour (0.52 bright at 2700 K) and only a twentieth goes straight up. The rays to such a lamp end at its own glass, `out_to` metres from its middle, read from its item's mesh; before, a globe stood in the way of every ray to the lamp in it and it lit nothing. Its light falls with the distance squared alone (0.33 m2 and more was added to that). Named at launch, it also gives each such glass a lit copy as bright as the lamp's candela over the glass's mean face, drawn while the lamp is on. Lamps with an `aim` keep it. Lab toggle `bulb_light`; `eo-render/src/bulb_light.rs` |
| Longer light average in rooms (on in play through the room base) | `--room-light-frames` (with `--rt-gi`, the screen probes and `--surface-lighting`): surfaces inside interior volumes average the probes' light over 64 frames, not 16, and the average is held to what the last 12 frames say, not to the newest one. For enclosed surfaces the room diagonal plus its boundary fade limits which changed geometry can reset the average. This keeps distant streaming from clearing indoor history. Ray travel, reflections and the outdoor test keep their full range. A window seen through one or two doorways is far smaller than one of a probe's 64 directions, so a probe meets it in few frames; each such frame pulled the average up to it, and the wall opposite showed sharp-edged coloured patches that changed from second to second. The frames are kept along the edges of walls too, where the guard on the history gave them up and a room's corner carried a ragged line. No ray and no pass more. Surfaces outside the volumes keep their history; near a changed lamp or thing, and while the sun or sky moves fast, the history is short as before. Light that changes unannounced (somebody passing the window) follows more slowly. In a lab the toggle is `room_light_frames` (frames, 0 to 240, 0 as without). `--no-room-light-frames` (default outside play). |
| Shared probe cells weighed as shared, in rooms (on in play through the room base) | `--room-shared-weights` (with `--rt-gi`, the screen probes, `--probe-direction-jitter`, `--probe-even-classes` and `--probe-spatial-filter`): a surface inside an interior volume weighs each cell of a probe by the mean cosine of the four classes' directions, the weight the 3 x 3 sharing gave it, not by the cosine of that one probe's direction, and cells that lie under a probe's surface are filled from its neighbours. Without it a wall that takes a window's light at a low angle shows pale spots in rows 32 px apart. No ray and no pass more; surfaces outside the volumes and thin cloth are as before. Lab toggle `room_shared_weights`. `--no-room-shared-weights` (default outside play) is the previous gather; not seen in the game yet |
| Adaptive GI contacts (opt in at launch) | `--gi-contact` requires hardware ray queries, `--rt-gi --light-field --lumen-screen-probes --probe-spatial-filter`. The gather compares nearby probe hits with adaptive depth samples at the receiver, before temporal filtering. It skips the separate room contact correction. `--no-gi-contact` restores the selected previous path. The alternate child-probe atlas lacks hit distances and retains that path. |
| Contact shade in rooms (on in play through the room base) | `--room-contact-shade` (with `--rt-contact`, `--rt-gi`, `--light-field` and the interior volumes): a pot, a shoe or a chair leg shades the floor at its foot. The screen probes spread their light over some 30 pixels (10 cm across and 25 cm along a floor 3 m away), so such shade was drawn half as deep as it is; `--rt-contact` traces the near field every frame, but with `--light-field` the composite left it out. With the switch the probes' light inside interior volumes is multiplied by the near field's openness at the pixel over its mean as far as the probes spread, held between 0.3 and 1.3: shade wider than the spread is not counted twice, and light that had bled into the shade's edge is taken back. No ray more; three filter passes at half resolution. Nothing outside the volumes changes. In a lab the toggle is `room_contact_shade` (per cent, 0 to 200, 0 as without). `--no-room-contact-shade` (default outside play). |
| Neutral agx (opt in at launch) | `--neutral-agx` requires the Hyper camera with AgX enabled. Keeps the existing daylight meter and passes linear RGB to AgX. `--no-neutral-agx` restores the camera’s additional daylight colour matrix and blue boost. |
| Canopy bounce (opt in at launch) | `--canopy-bounce` requires leaf lighting on near and distant trees. Scatters incident light from neighbouring leaves into the crown. `--no-canopy-bounce` restores the previous crown shading. |
| Night adaptation (opt in at launch) | `--night-adaptation` requires calibrated night with night photometry and automatic metering. Allows up to one stop of metered lift after dusk. Daylight and manual exposure stay unchanged. `--no-night-adaptation` restores the calibrated night limit. |
| Shade transport (opt in at launch) | `--shade-transport` requires bulb lighting with fabric shades on physical lamps. Uses mesh dimensions to integrate lamp flux over a shade and retains its authored fabric. `--no-shade-transport` restores the original uniform lit material. |
| Motion coverage (opt in at launch) | `--motion-coverage` requires native TSR with stable edges and edge coverage. Reconstructs moving edges with validated reprojected samples. With room air active indoors, even the first frame of a newly visible surface resolves its current jittered samples. Thin features can retain validated history when jitter briefly misses them. Motion, visibility and large changes in light limit reuse. With room air active, street wires seen from indoors enter the temporal resolve with their occluders. Exterior views keep the wire overlay. `--no-motion-coverage` restores the previous history clipping and reconstruction. |
| Calibrated night (opt in at launch) | `--calibrated-night` with `--night-photometry` bounds diffuse spill in lamp lux. With `--agx` the meter solves for the scene-linear grey card. Automatic gain above this exposure fades out between solar altitudes −3° and −9° after room and doorway metering. Manual room exposure, highlight protection and daylight are preserved. `--no-calibrated-night` restores the previous meter and fill. |
| Edge coverage (opt in at launch) | `--edge-coverage` with `--stable-edges` includes faint directional shadow boundaries in native TSR reconstruction and uses symmetric sample pairs along shallow edges in the RCAS and camera passes. The pairs stop when they leave the local luminance range. `--no-edge-coverage` restores the previous thresholds and sharpening. |
| Edge stability (opt in at launch) | `--stable-edges` reconstructs coverage from the jittered samples in native TSR and preserves validated history on coherent edges. The base RCAS, cinematic and hyper sharpeners reduce gain across a single edge. The coverage filter leaves upscaling and supersampling alone. Use `--no-stable-edges` to compare. |
| Indirect light stability (opt in at launch) | `--stable-indirect` limits sudden increases in traced diffuse light on interior surfaces with valid history. It needs `--rt-gi` and interior volumes. A new surface, a history reset or a loss of light bypasses the limit. With `--light-field`, the diffuse pass also checks full-resolution normals along thin edges, indoors and outside. It takes additional nearby GI samples on those edges without tracing extra rays. As opaque surfaces enter a sealed room, the shader fades out the previous camera’s ambient occlusion mask. This keeps the edge of the previous view out of reflected light and local lamps. Material occlusion and traced contacts remain active. A sustained increase can take several frames to settle. Use `--no-stable-indirect` to compare. |
| AgX (on by default) | One native transform processes the linear Rec.709 image for the base, photo and cinematic cameras, including Hyper. Run `python3 tools/import_agx.py <Blender datafiles/colormanagement>` from `native/` to install the verified 57³ Blender 5.3 AgX Base sRGB table (Look None) under `external/agx/`. `EO_AGX_ROOT` may point to the same table elsewhere. A missing or invalid table selects the built-in analytic fit. `earth_features` reports `agx.active` and `agx.reference_table`. `--no-agx` selects the legacy response for comparisons. |
| Room diffuse return (opt in at launch) | `--room-diffuse` lets `--bounce-by-ray` trace another cosine-weighted diffuse sample at an indoor hit with no usable Lumen hit-cache cell. Cached returns and exterior hits keep their existing treatment. Requires interior volumes and `--lumen-hit-cache`. `--no-room-diffuse` restores the previous miss path. |
| Interior daylight (opt in at launch) | `--interior-daylight` uses the existing interior volumes. With the ray-traced sun footprint, sharp interior shadow edges sample the solar disc in 16 opposite pairs. Half-resolution indirect lighting reprojects onto the original sample centres and rejects history on other planes. With the light field and `--thin-cloth-light`, ray hits on tagged fabric also return transmitted daylight, limited by the material’s remaining energy. Paint facing a sealed room keeps its scan without per-tile colour or roughness shifts. With `--room-air`, the sun footprint traces lit air up to the surface. With `--agx` off, the hyper camera with `--room-exposure` uses a fit to Blender 5.3 AgX Base for room surfaces and keeps the existing view beyond the windows. `--no-interior-daylight` restores the previous paths. The renderer reports `interior_daylight` and requires a restart to change it. |
| Daylight through curtains (on in play through the room base) | `--thin-cloth-light` (with `--lumen` and its isolated gather, `--rt-gi` and the surface lighting): a sheet of cloth takes light from behind and lets a measured share of it through. The screen probes look the whole way round a point, but their rays behind a sheet started before it and met the sheet itself; with the switch they start behind it, and the gather adds the irradiance on the sheet's back times its diffuse transmittance over its reflectance. A pixel that refuses its probes sends every second of its eight rays behind the sheet. No ray more, but one towards the sun where it stands behind the sheet. Which materials are thin cloth is data: an item's provenance names them under `thinCloth` with `through` and `back` (shares of the light, 0 to 1) and their source; the home's two curtains hold a measured pair, 0.20 and 0.37. Other surfaces keep their light to the bit. Use `--interior-daylight` for the light the cloth sends into the room. Untagged cloth stays opaque. In a lab the toggle is `thin_cloth_light` (per cent of the measured share, 0 to 200, default 100 with the switch); at 0 the cloth still reads as fully rough. `--no-thin-cloth-light`: as before. |
| Coats keep the room's light (on in play through the room base) | `--coat-ledger` / `--no-coat-ledger` (off; lab toggle `coat_ledger`): `--house-cycles-pbr` lays a glaze over smooth things in an interior volume and a sheen over cloth, after the G-buffer's record of the stand-in light was fixed. The composite then took out more light than was there (3 cd/m2 on a bath tub whose room gives it 0.3) and drew the tub's side black. With it the record holds what the two layers made of the stand-in, and the traced light passes through them alike. Interior volumes only; no pass, ray or sample. |
| Lawns in the rays (on in play through the room base) | `--ray-turf-tone` / `--no-ray-turf-tone` (off; with `--one-lawn`): a ray that ends on turf has the drawn lawn's mean colour (data/lawn-care.json, luminance 0.08). Without it the ray takes the terrain's tone, 0.15 to 0.19 and greener, so a sunlit lawn threw twice the light it shows and left a green band high on a wall facing a window. Only for the gather's rays that start in a room (interior volumes): the light outdoors is unchanged, and such a lawn has cells of its own in the hit cache. No pass and no ray; a lookup of the volumes at a terrain hit. Lab toggle `ray_turf_tone`; `eo-render/src/ray_turf.rs` |
| Camera in dim rooms by day (on in play through the room base) | `--indoor-reach` / `--no-indoor-reach` (off; with `--indoor-meter`): how far the camera opens for an eye in a room by day. Without it a room has the covered parking deck's limit, 6.6 EV over the hour's exposure, which ends near an average of 50 cd/m2 on a clear afternoon: a dining room of 5 cd/m2 is drawn some three stops under. With it the limit is a brightness, 5 cd/m2, where day vision ends (CIE 191:2010); a darker room looks as dim as it is. Brighter rooms, nights, decks, stations and the street are unchanged. No pass; one number of the camera's uniform. The display opens as far as the meter (hyper_tonemap.wgsl stops at 7 EV without it). Lab toggle `indoor_reach`; `eo-render/src/indoor_meter.rs` |
| Air in rooms (on in play through the room base) | `--room-air` / `--no-room-air` (default outside play): the outdoor air's own light and haze (the sky's volume) start at the walls and windows of the room the camera is in. Without it that air lay between the eye and a wall 4 m off: a white patch towards the sun and a grey veil over the room (4 of the 9 cd/m2 a dining room had at half past four). The resolve walks each pixel's ray through the interior volumes about the eye that keep the sky out, eight at most and from one into the next, and keeps the air of the rest of the way. A window's view keeps its air; the sky, and every picture from outdoors, is unchanged. No pass; one uniform of 400 bytes and a few box tests a pixel for an eye in a room. Lab toggle `room_air`; `eo-render/src/room_air.rs` |
| Rays at a room's windows (on in play through the room base) | `--room-window-rays` (with `--lumen`, `--probe-spatial-filter`, `--rt-gi`, the surface lighting and the interior volumes): in a room, each screen probe sends one ray more, at a point of a window or an open door that it faces. A probe looks 64 ways, each a fifth of a steradian wide, and a window at the far end of a home fills a tenth of one: it was met by chance, and walls carried patches that changed from second to second. What the aimed ray brings is kept with its direction in rows below the probes in their atlas, and the gather adds it for each pixel's own normal; the other rays that leave through the same opening bring nothing, so no light counts twice. Openings larger than 1.2 sr are left to the other rays. Worked out for a wall that sees the front window through two doorways: off by 4.7 cd/m2 before, 2.0 with it, 1.0 with `--room-light-frames` too. Where the openings are comes from the floor plan (`eo-app/src/house_light.rs`) for the homes within 24 m, and Beaver Street, which is no floor plan, publishes its own windows from its glass; the nearest 16 are used. One ray for each 64, one small pass. `--no-room-window-rays` (default outside play) leaves the shaders and the atlas as they were. Lab: `room_window_rays` 0/1 (`eo-render/src/room_window_rays.rs`) On in play through the room base, off in plain runs, on with `--interior-light`. Frame cost not measured. |
| Seamless detail (on in play through the measured defaults) | `--seamless-detail` (with `--detail-layer`) cooks every close-range grain tile so that it runs on into itself, as `--periodic-road-detail` does for asphalt alone. The original tiles fade out at their border, which draws a faint light grid on near walls, floors and trim (0.40 m apart on stucco). Read at the start: the tiles are cooked once and cached. Same size, no draw or pass. `--no-seamless-detail` (default outside play) keeps the original tiles and their cache entries. |
| Sun page levels (opt-in) | `--sun-clipmap` picks the sun's page by the size of a pixel, so distance and lens count together: six levels of 1.5 to 48 m pages, each finer than cascade 0 where it is used. A missing page gives way to the next coarser one, then to the cascade. Casters and reach are those of `--virtual-shadow-maps` (cascade 0), with 8 pages; on macOS, objects that sample one compact page keep the cascade. Needs `--virtual-shadow-maps`. Lab toggle `sun_clipmap`. `--no-sun-clipmap` (the default) keeps the 6 and 12 m pages near the eye. |
| Stucco front profile (opt-in) | `--stucco-front-profile` draws what stands out of a stucco row house's front as photographs show it. It ends its canted or barrel bay over the street wall in a moulded band instead of a plain slab: a lip, a 75 mm fascia, a 25 mm groove that keeps a line of shade, a 40 mm band under it and a 60 mm strip where the underside meets the wall (eo-kit `front_profile.rs`). The heights are read off a photograph of such a bay, scaled by its garage opening; how far each stands out is judged. No band passes the building's line. The three small bands and the strip are drawn to about 170 m; past that the fascia alone. Up to 4 parts more a house. The stub piers with caps on each side of an open front stair are left out: none of 19 photographed fronts has them. Kit tiles are cooked with it, in a cache folder of their own; not a live toggle. `--no-stucco-front-profile` (default) keeps the tiles as they were. |
| Bevel free edges (on in play through the measured defaults) | `--bevel-free-edges` (with `--edge-bevel`) rounds only the edges of a building's boxes that nothing touches. A wall is drawn from many boxes, piers, spandrels, one course per storey, and `--edge-bevel` alone cuts all twelve edges of each one that is thick enough, so every place where two boxes meet in one flat wall shows a groove 4 to 7 cm wide, pale on both sides and black at its foot. An edge counts as touched when another part of the same building runs along it for more than 4 cm: beside it, on it, or across the corner. Such an edge stays sharp along its whole length, also where only a part of it is touched. A box whose hidden faces are left out now runs on to its end instead of stopping a bevel short of it. Kit tiles are cooked with it, in a cache folder of their own; not a live toggle. `--no-bevel-free-edges` (default outside play) keeps the tiles as they were. |
| Full bay openings (opt-in) | `--full-bay-openings` (with `--enterable-houses`) opens the wall behind a stucco row's bay window from the sill to the head of the bay's own glass. Without it the opening stops at 2.46 m in every storey, and its sill and head move with the building's window sizes, so a strip of the outside wall can stand behind the glass in sight of the room. Its width still follows the window sizes: in 8 of 40 houses tested 0.1 to 1.0 m of wall stays beside it. Read when kit tiles are cooked, which then have their own cache folder; not a live toggle. `--no-full-bay-openings` (default) keeps the tiles as they were. |
| Plain front paths (on in play through the measured defaults) | `--plain-front-paths` (with `--frontage-paths`) lays the path to a house's door and its driveway as poured concrete in the walk's own tone, level with the ground beside it, in one piece from the wall to the walk's own line; a brick path stays brick. Without it a path may be dry-laid wall stone or painted block between raised kerbs, and driveways wear a parking garage's floor (`deck-concrete`: dark, with its stalls' oil and tyre marks). Read when kit tiles are cooked, which then have their own cache folder; not a live toggle. `--no-plain-front-paths` (default outside play) keeps the tiles as they were. |
| Fronts fitted to a sloping street (on in play through the measured defaults) | `--fit-front-to-slope` (with `--front-yards`) takes up in the concrete what a walk rises along a house's front. A driveway starts at one level line along its garage door, at the highest paving there and at most a 25 % slope from the walk (chosen, not measured), and its wings fall to the paving beside it; without it the paving hides one end of the door's foot, which also stays where the yard is too short for a level line within that slope or the paving before the door has a step in it. A stair whose first riser over the paving is higher than a dwelling's may be (California Residential Code R311.7.5) gets one to three steps more, in its own riser and tread, that can be walked on. Houses only, and only on their own ground: a stair at the property line keeps its high riser. Read when kit tiles are cooked, which then have their own cache folder; not a live toggle; the far models keep the fronts as they were. `--no-fit-front-to-slope` (default outside play) keeps the tiles as they were. |
| Own detail (on in play through the measured defaults) | `--own-detail` (with `--house-cycles-pbr`) leaves the made-up close-up detail (cloth weave, glaze waves, wood pores; within 9 m) off every model material that brings a normal map of its own. The made-up detail lies along the axes of the world, so it ran across the grain of upright doors and boards and gave scanned surfaces a second, wrong grain. Materials without a normal map keep it. Lab toggle `own_detail`. No new texture, tap or pass; pixels that skip it do less. `--no-own-detail` (default outside play) puts it on all of them. |
| Fence boards vary (opt-in) | `--fence-boards-vary` (with `--yard-detail`) gives the boards of every wooden yard fence the spread of shade that nine photographs of old board fences show (150 boards: 0.79 to 1.21 of the fence's mean between the 10th and the 90th of a hundred; it was 0.85 to 1.16), and each joint its own width (1.8, 3.5 and 7.5 % of a board at the 10th, 50th and 90th; it was one dark line for all). The fence as a whole keeps its brightness. No fence photographed is known to be Californian, and their colour was not measured. Two more hashes a pixel of a fence's face. The whole city's rear fences change. Lab toggle `fence_boards_vary`. `--no-fence-boards-vary` (default) keeps the shader text as it was. |
| Plain stucco (opt-in) | `--plain-stucco`: a stucco wall is one coat. Without it the plain stucco scan draws a dark joint across every wall at each 3.15 m above its foot, whatever stands there; none of the 19 row house fronts photographed in the Sunset has one. The coat's tooth, stains and cracks stay. Outdoors only, no other finish changes. Lab toggle `plain_stucco`. `--no-plain-stucco` (default) compares. |
| Thin edges keep light (on in play through the measured defaults) | `--thin-edges-keep-light` (with `--rt-gi` or `--rt-shadows`) gives a surface one pixel wide the traced light of the surface beside it. The bounce light and the sun's shadow are traced for every second pixel each way; an edge that lies between the samples has none at its own depth, so the first guess stayed on it, a whole open sky and the shadow map's sun, also in a room. That drew the bright dashes along casings, joints, rails, leaves and clothes, one for every two pixels an edge moves across. The pixel now takes the sample nearest in depth that faces its own side: at any distance in a room (`--interior-volumes`), within 0.3 m and a tenth of the distance outdoors. In a room, with only faces turned from the sun round it, it gets no sun. Reflections are unchanged. Up to nine depth and normal reads (eighteen where both are missing), only on pixels whose four samples were all refused. Lab toggle `thin_edges_keep_light`. `--no-thin-edges-keep-light` (default outside play) keeps the shader text as it was. |
| Probe handover (on in play through the measured defaults) | `--probe-handover` (with the unified reflections or `--glass-rt`) lets a surface's soft reflection pass from the scene probe to the sky's coefficients over roughness 0.5 to 0.7 outdoors, and keeps the probe at every roughness in a room open to the sun (`--interior-volumes`, a volume without a sun seal). Without it the source changes in one step at 0.5, and a scan whose roughness wavers there breaks into pale flakes. One more probe read for surfaces between 0.5 and 0.7, and for rough ones in such rooms. Lab toggle `probe_handover`. `--no-probe-handover` (default outside play) keeps the shader text as it was. |
| One exposure meter (on in play) | `--one-exposure-meter` (with `--cine-camera`) lets the drawn picture alone set the outdoor exposure. Without it a second estimate, made from the open sky in fifteen directions before the frame is drawn, first takes up to 1.5 EV away; it cannot see buildings, and the camera's limits (`--photo-meter`: 2.5 EV up; 1 EV down by day) count from that lower start, so a shaded front seen looking up at the open sky or toward a low sun stays too dark. Views that take in little bright sky do not change (none at 3rd Street or Castro along the street, 2026-12-25). Stations, tunnel bores past their first 20 m, lift cars, the rooms of a landmark deck, the photographed house (whole up to 20 m from it, fading out by 35 m) and the night do not change either. Lab toggle `one_exposure_meter` (0 or 1). No pass, texture or shader changes. Normal play turns it on (`eo-app/src/measured.rs`); `--no-one-exposure-meter` keeps both. |
| Trim on masonry (on in play through the measured defaults) | `--trim-on-masonry` (with `--trim-sheets`) keeps the granite base, the stone courses and the cast coping off walls of painted stucco or plaster and of wood siding or shingles, and off doors, casings, hoods and steps. Stone, brick and concrete walls 3.65 m high or more keep them. The same rule holds for the grooves between precast cladding panels (every 1.8 m by 3.2 m). Lab toggle `trim_on_masonry`. `--no-trim-on-masonry` (default outside play) puts them on every city wall. |
| One foot of dirt (on in play through the measured defaults) | `--one-foot-dirt` draws the dirt at the foot of a wall once, as photographs show it: a thin film that takes 20 to 50 % of the light at the pavement and half of that 4 to 17 cm up, different from building to building; about a quarter of the walls are clean. Measured on 25 walls in 20 photographs (23 walls in San Francisco), each to 0.15 at best: 8 of painted stucco, 3 of painted boards, 6 of brick, 6 of concrete, which agree within that and share one film. It stands in for four effects that each had a height of their own: the weathering graph's soot and base soil, the age model's splash and moss (`--age-model`), the decals' plinth (`--decals-by-cause`) and the facade's splash zone; cut stone (one building photographed, twice as dark), glazed tile and metal keep those four, so it saves no time until every finish has a profile. Painted trim and bare concrete take the film with hardly a photograph of their own. Of the bands that read the ground's height from the ambient plane it leaves those of walls that are not kit buildings: Blender buildings and their skirts, landmarks, kerbs, and the street's own retaining and stair walls. The height counts from the drawn pavement, read once per building while its near tile is loaded; there is no dirt where that pavement has a step or a stair or rises more than 12 % along the front, where a building has no street front, and on walls 5 m or more behind the front. Of the buildings around 37th Avenue in the Sunset 91 % have both a measured finish and an even pavement, 76 % in the Castro and 54 % at 7th and Harrison in SoMa. Together with `--drawn-ground-plane`, which lifts those bands out of the pavement they lay under, those walls lose their contact shades and keep a third of the silt and damp (a judgement, not a measurement); the drawn ground without this switch darkens every wall's foot. Lab toggle `one_foot_dirt`. `--no-one-foot-dirt` (default outside play) keeps the shader text as it was. |
| Runs from sills (on in play through the measured defaults) | `--runs-from-sills` leaves out the run-off streaks that hang at the rhythm of the storeys whether anything sheds water there or not: the age model's under every 3.65 m, the decals' scanned leaks in cells of 1.85 m, and the wash under every 3.25 m on unmarked walls and on the Blender buildings. The runs under recorded sills, below the coping and at metal fixings stay (`--facade-weather`, `--facade-patina`). Every finish. Lab toggle `runs_from_sills`. `--no-runs-from-sills` (default outside play) keeps them all. |
| Indoor finish (on in play through the measured defaults) | `--indoor-finish` keeps the weather, the street's dirt, the rain's run-off under storey lines, sills and parapets, the stone trim and an outer wall's joints, board laps and roof seams off surfaces that face the inside of a room, and lets a smooth paint fill the pits of its scan there: a point 5 cm off the surface lies in an interior volume sealed from the sky (`--interior-volumes`), or, for an upright face that looks into the room from inside the wall (a door leaf, a sash, a casing), one 35 cm off it. It holds for any building. Out in the street the picture stays the same. Lab toggle `indoor_finish`. `--no-indoor-finish` (default outside play) ages indoor walls like outdoor ones. |
| Frontage walk tone (on in play through the measured defaults) | `--frontage-walk-tone` (with `--grime`) gives the poured concrete of a sidewalk's inner slabs and of a driveway's apron the walk's aged tone; without it they keep the scan's cool cast beside a warm walk. A plaza's pavers and laid paving keep their own colour. Lab toggle `frontage_walk_tone`. `--no-frontage-walk-tone` (default outside play) tones only the slabs along a kerb. |
| Lamp kinds (on in play through the measured defaults) | `--lamp-kinds` lights surfaces with a smaller shader while the only lamps in reach are indoor tubes without a shadow map, as inside the market: the code of street lamps, headlamps, signals, shop windows and neon is left out. The same lamps add the same light, so the picture stays the same. With any other lamp in reach the shader is the usual one. Lab toggle `lamp_kinds`. `--no-lamp-kinds` (default outside play) always uses the usual shader. |
| Natural twilight (on in play through the measured defaults) | `--natural-twilight` keeps more of the weather's aerosol in the sky tables while the sun is low and fades the tables' sunset and blue-hour colour grades, for the pale pink-to-blue-grey evening of photographs (no yellow or violet band). The haze and greying act from 1 to 5 degrees up and are gone 2 degrees down; through twilight only the red band is calmed and the upper sky kept blue. The deep-blue band of the earth's shadow is drawn as a soft slate blue (lab toggle `earth_shadow`). Sun above about 17 degrees: unchanged. Lab toggle `natural_twilight` (percent). `--no-natural-twilight` (default outside play). |
| Cloud form (on in play through the measured defaults) | `--cloud-form` shapes cumulus: uneven sizes, a flat base, a torn lower half, soft rims, translucent by day. At night the clouds take the drawn sky with a warm, mottled, capped glow from the street lamps below and a fading rim, and a still view holds them. Lab toggle `cloud_form`. `--no-cloud-form` (default outside play). Not seen in the game after the last change; frame cost not measured. |
| True lamp air (on in play through the measured defaults) | `--true-lamp-air` lets the lamps light only the air that is there: the weather's veil counts as droplets in fog, drizzle and rain, not in damp or sun-and-rain air, whose own street haze remains. The picture's distance haze is unchanged. Lab toggle `true_lamp_air` (percent). `--no-true-lamp-air` (default outside play). |
| Edge history (on in play through the measured defaults) | `--edge-history` lets silhouettes against sky or far things keep their temporal history while the camera moves, so they stop standing as one-pixel stairs. Lab toggle `edge_history`. `--no-edge-history` (default outside play). Frame cost not measured. |
| Dusk clouds (on in play through the measured defaults) | `--dusk-clouds` keeps a cloud after sunset no darker than the twilight round it lights it: half the sky overhead and low in its direction, plus the city's glow from below. Fades out from 1 degree under to 5 degrees up. Lab toggle `dusk_clouds`. `--no-dusk-clouds` (default outside play). Frame cost not measured. |
| Fog sea (on in play through the measured defaults) | `--fog-sea` draws the marine layer, for an eye that looks down on it, as a dense sea of billows (swells of 1.8 km, domes of 500, 250 and 125 m that drift and change) lit by the sun on their own slopes with their neighbours' shadow and by the sky; it takes over from the layer's march from about 70 m under the mean top up, so street level is unchanged. Lab toggle `fog_sea` (percent). `--no-fog-sea` (default outside play). Frame cost not measured. |
| Fog billows (on in play through the measured defaults) | `--fog-billows` gives the marine layer a top of rounded cells that roll with the clock and shade each other, whitens its sunlit side, and marches it in 56 steps; thin far things in the bank take their neighbours' fog (lab toggle `thin_fog`) (10 or 16 without). Lab toggle `fog_billows` (percent). `--no-fog-billows` (default outside play). Frame cost not measured. |
| True sky level (on in play through the measured defaults) | `--true-sky-level` takes the 1.6 - 1.8 x lift out of the day sky tables, keeps their whitening and rolls off the glow round the sun, so a clear sky stands below a sunlit wall instead of clipping. Lab toggle `true_sky_level` (percent). `--no-true-sky-level` (default outside play). |
| Lamp white balance (on in play through the measured defaults) | `--lamp-white-balance` balances the street lamps' light further toward white, as a night camera does (0.55 of the 3000 K lamp's remaining tint), each lamp keeping its luminance, so sodium, 2700 K and 4000 K stay apart. Lab toggle `lamp_white` (percent). `--no-lamp-white-balance` (default outside play). |
| Dusk contrast (on in play through the measured defaults) | `--dusk-contrast` from sunset to full night lets the rig's fill fall with the twilight (to the 0.6 power) and holds the meter's lift to 1.4 EV in early twilight, 1.0 from 6 degrees under. Day and full night are unchanged. Lab toggles `dusk_contrast` (percent) and `dusk_lift_centi`. `--no-dusk-contrast` (default outside play). |
| Low-sun balance (on in play through the measured defaults) | `--low-sun-balance` sets the camera to its sunny preset (5200 K) on every surface while the sun is low (3 to 30 degrees up, fading out by 2 down and 50 up), in place of the hour's warm grade preset; the sky keeps its own. Lab toggles `low_sun_balance` (percent) and `low_sun_kelvin`. `--no-low-sun-balance` (default outside play). |
| Station rider light (on in play through the measured defaults) | `--station-rider-light` raises the dim light of anyone below ground (4 x; what is already as bright as a lit floor is left), as a stand-in for the station's ceiling luminaires, and lights a waiting rider inside a light volume by it. Lab toggles `station_rider_light` and `station_people_gain` (percent). `--no-station-rider-light` (default outside play). |
| Lamp pool gaps (on in play through the measured defaults) | `--lamp-pool-gaps` cuts each cobra head's and props street spot's pool off faster away from its nadir, so a street shows pools and darker gaps (near lamps only; the far lamp map is as before). Lab toggle `lamp_pool_gaps` (percent, up to 200). `--no-lamp-pool-gaps` (default outside play). |
| Real low beam (on in play through the measured defaults) | `--real-low-beam` takes each headlamp's low-beam peak from 20,000 to 12,000 cd. Lab toggle `low_beam_cd` (the candela itself; 0 puts the beams out). `--no-real-low-beam` (default outside play). |
| Lamp lens spill (on in play through the measured defaults) | `--lamp-lens-spill` sends a turn lamp's light back and down from behind its lens, not all round from inside the car. Lab toggle `lamp_lens_spill`. `--no-lamp-lens-spill` (default outside play). |
| Lamp optics (on in play through the measured defaults) | `--lamp-optics` compresses a street lamp's lens and lit glass past 1.2 bloom thresholds, holds the street lamps' pools to a quarter at dusk (sky_common.wgsl `sky_dusk_lamp_share`) so it keeps its colour and farther lamps draw dimmer, gives the near lens sprite a smaller core with a soft glow, and darkens a lit glass toward its rim. The far HLOD sprites (past 450 m) are compressed the same way and drawn a little larger when brighter. Lab toggle `lamp_optics` (percent). `--no-lamp-optics` (default outside play). |
| Lamps come on (on in play through the measured defaults) | `--lamps-come-on` (with `--lamp-units`, on in the high presets) switches each street lamp on by its own photocell level: ANSI C136.10 1.5 fc +- 0.5 fc, down to a tenth of the sky in deep shade (inferred), on the AMS twilight anchors and the weather; a unit fades up instead of popping. `--no-lamps-come-on` restores. |
| Night colours (on in play through the measured defaults) | `--night-colors` gives lit windows a lamp type per building, tenant floor and run (2800 K to 6500 K, green-cast fluorescent, television blue), street lamps and the road under them a type per district (sodium, 3000 K, 4000 K, metal halide), and the far cars two headlamp colours and brake lamps. Shares inferred. `--no-night-colors` restores. |
| Room exposure (on in play through the room base) | `--room-exposure` for an eye in a room meters the room's own surfaces (not its window) and prints them on a soft film curve: the window goes gently to near white, the balance follows the cast of the light. Fast adaptation starts when the eye crosses the midpoint of the indoor blend. Turning past a lamp or window in the same room uses the normal slow response. Clips warm the camera at their initial pose before frame zero. Outdoors unchanged. `--no-room-exposure` restores. |
| Far sun shade (on in play through the measured defaults) | `--far-sun-shade` sweeps a height map of the city (ground and buildings, the far hills round it) along the sun, so hills and buildings shade each other past the shadow cascades; towers keep the last light. `--no-far-sun-shade` restores. |
| Night exposure (on in play through the measured defaults) | `--night-exposure` meters the night for the lamplit street (the 20th to 80th percentile, lit windows not counted, less from high over the city) and keeps coloured signs' colour over white. `--no-night-exposure` restores. By a lit street the meter now exposes for the lamp-lit ground and takes no second lift |
| True sunset (on in play through the measured defaults) | `--true-sunset` gives the direct sun its own curve to the horizon (no hand-over to the rig's gold), limits the sunset exposure, spreads home lights over the hour before sunset and keeps green out of evening clouds. `--no-true-sunset` restores. |
| Sun exposure (on in play through the measured defaults) | `--sun-exposure` with the sun up holds the meter's lift to about a quarter stop, so a frame mostly in shade does not burn its sky; an interior's lift stays. `--no-sun-exposure` restores. |
| Sealed rooms (on in play through the measured defaults) | `--sealed-rooms` (with `--glass-by-material`) draws a plain pane that lies wholly inside a room sealed from sun and sky with a smaller shader: the sun, the sky's reflection and ambient light, and the traced reflection are left out, which the usual shader skips there too, so the picture stays the same within rounding. The rooms are the interior volumes; a pane near a door or an open front keeps the usual shader. Lab toggle `sealed_rooms`. `--no-sealed-rooms` (default outside play) never uses it. |
| Strand core skip (on in play through the measured defaults) | `--strand-core-skip` leaves out the opaque core draw of a measured scalp while every strand is too thin to pass its alpha test. The picture stays the same. `--no-strand-core-skip` (default outside play) always draws it. |
| Strand stacks (on in play through the measured defaults) | `--strand-stacks` records the measured scalp's fragments, puts each pixel's in draw order and shades them over the whole GPU, then blends with the blend unit's arithmetic. The picture stays the same. It holds about 200 MB; a frame with more fragments than its lists hold uses the ordered draw. `--no-strand-stacks` (default outside play) always blends in order. |
| Strand records early (on in play through the measured defaults) | `--strand-record-early` records those fragments right after the opaque scene, against a copy of its depth, so the traced passes run beside them. What later draws hide is left out when the records are shaded. The picture stays the same. It needs `--strand-stacks` and a traced G-buffer. `--no-strand-record-early` (default outside play) records them at the end of the frame. |
| Strand records in layers (on in play through the measured defaults) | `--strand-spread` draws those fragments' triangles in turn into up to eight layers of one target. A head that is small on the screen covers few tiles, so few GPU cores record its fragments; the layers give it that many times as many. The picture stays the same. It needs `--strand-stacks` and holds a depth for each layer (66 MB at 1080p). `--no-strand-spread` (default outside play) records in one layer. |
| Small tiles (on in play through the measured defaults) | `--small-tiles` draws the passes whose work falls on few tiles (hair, skin, fur, glass, the late city, contact shadows) in tiles of 16 by 16 pixels instead of 32 by 32. One GPU core takes a tile, so small ones share the work over more cores. The picture stays the same. `--no-small-tiles` (default outside play) keeps the usual size. |
| Steady rooms (on in play through the measured defaults) | `--steady-rooms` draws each window's room, blinds and lamp from whole numbers. The sine draws turn over with the last bit of their argument, so a window could change its room when its shader was compiled another way, as `--settled-uniforms` does while the game runs. The shares of rooms, blinds and lit windows stay; which window gets which changes. `--no-steady-rooms` (default outside play) keeps the sine draws. |
| Lumen probe cull (on in play through the measured defaults) | `--lumen-probe-cull` traces only the screen probe directions that some receiver of the probe reads. The gathered light stays the same. `--no-lumen-probe-cull` (default outside play) traces all 64. |
| Lumen fallback list (on in play through the measured defaults) | `--lumen-fallback-list` gathers the receivers that no screen probe serves in an indirect dispatch of their own, with the same rays and seeds. `--no-lumen-fallback-list` (default outside play) gathers them among the others. |
| Lumen adaptive probes (opt-in) | `--lumen-adaptive-probes`, with `--lumen-fallback-list`, puts one more screen probe in a 16 px tile whose receivers the uniform probe grid refuses, on one of those receivers, before they trace rays of their own. A refused receiver reads the up to four such probes around it that lie on its plane and that it can see (the grid's own weights and visibility ray, the unseen ones left out); only the rest trace their own eight rays. It changes the picture a little: those receivers get 64 probe directions blended across tiles in place of eight rays of their own. It adds an atlas of the uniform probes' size and, with `--ray-waves`, about 50 MB of ray stores at 1080p. `--no-lumen-adaptive-probes` (default) keeps each refused receiver's own rays. |
| Lumen list once (on in play through the measured defaults) | `--lumen-list-once`, with `--ray-waves` and `--lumen-fallback-list`, asks the radiance cache for a listed receiver's guide lobe once and keeps it for the receiver's eight rays, which asked one each. The picture stays the same. The record takes 4 MB at 1080p and holds half the receivers; the rest ask for themselves. `--no-lumen-list-once` (default outside play) asks ray by ray. |
| Lumen probe share (on in play through the measured defaults) | `--lumen-probe-share`, with `--lumen-fallback-list`, has each 8x8 group of the listing pass read the probes its receivers can use (at most nine) once: their atlas texels, positions and ray origins. The picture stays the same. `--no-lumen-probe-share` (default outside play) has each receiver read its own four. |
| Moving probe directions (on in play through the measured defaults) | `--probe-direction-jitter` moves each of a screen probe's 64 directions inside its cell over 16 frames, differently for the four probes a pixel blends, so a window no longer prints its shape on the walls. It changes the picture. `--no-probe-direction-jitter` (default outside play) traces the same 64 directions every frame. |
| R2 probe directions (on in play through the measured defaults) | `--probe-direction-r2`, with `--probe-direction-jitter`, takes the moving directions' points from one long R2 sequence in place of 16 points that sit on a lattice. `--no-probe-direction-r2` (default outside play). |
| Probe spatial filter (on in play through the measured defaults) | `--probe-spatial-filter` shares each screen probe's radiance with its four neighbours before the gather, direction by direction, where the neighbour is on the same plane and saw the same thing. No ray. It changes the picture. `--no-probe-spatial-filter` (default outside play) has each probe alone. |
| Probe even classes (on in play through the measured defaults) | `--probe-even-classes` (`--no-probe-even-classes`, default) takes the pale spots in rows 32 px apart off room walls: the gather divides by the sum of the cosines, so the four classes of screen probes agree under even light, and with `--probe-direction-r2` each class takes one point of the sequence a frame. No ray more. It changes the picture's noise and pattern, not its mean under even light. Lab toggle `probe_even_classes` 0 or 1, with the switch. |
| Probe class turns (on in play through the measured defaults) | `--probe-class-turns` (`--no-probe-class-turns`, default) turns each screen probe's direction class every fourth frame, so a pixel's history holds all four and what one class saw does not stay as a 32 px pattern. No ray more. Lab toggle `probe_class_turns`: 0 off, 1 a turn every frame (not with `--probe-even-classes`: the model carried more pattern), 2 every fourth frame (the switch's). Needs `--probe-direction-jitter`. |
| Probe aimed rays (opt-in) | `--probe-aim-rays` (needs `--ray-waves`) has each screen probe trace no more rays than before, but where its last frame was bright: a dim 2 x 2 block of directions shares one ray and the brightest directions take the saved ones, at most four each. Every block a receiver reads keeps a ray. It changes the picture's noise, not its mean. Counts: `rendering.probe_aim`. `--no-probe-aim-rays` (default) traces one ray a direction. |
| Radiance motion guard over moving instances (on in play through the measured defaults) | `--radiance-motion-moving-only`, with the Lumen radiance cache, checks its probes after a change of the moving set against the moving instances only, up to each stored depth, instead of tracing the whole world again. Static instances lose one instance-mask bit that no other ray asks for alone. The verdicts stay the same. `--no-radiance-motion-moving-only` (default outside play) traces whole. |
| Ray waves (on in play through the measured defaults) | `--ray-waves` runs Lumen's probe rays, and with `--lumen-fallback-list` the listed receivers' rays, in stages: all rays first, each with its hit stored, then the light at the hits, then the gather. The gathered light stays the same. It holds about 450 MB at 1080p. `--no-ray-waves` (default outside play) traces, lights and gathers in one kernel. |
| Lumen hit cache (on in play through the room base) | `--lumen-hit-cache` keeps the light that leaves the hits of Lumen's gather rays in small cells of the world, each for one facing and one material, and gives a hit its cell's light. A cell is filled by the full lighting of rays that end in it: eight samples in successive frames, then one every eight frames. What leaves metal depends on where it is seen from, so metal has a cell for each of nine directions. A cell also holds what the world cache sends to it, asked in four frames and then every 32. It is given up after 64 frames without a ray. Misses, water, rays that cross the sea's plane and hits without a cell are lit in full. The picture changes a little. It needs `--ray-waves` and the light field. `--no-lumen-hit-cache` (default outside play) lights every hit in full. |
| Hit cache regions (opt-in) | `--hit-cache-regions`, with `--lumen-hit-cache`: cubes of 4 m gather how far each relit cell's new sample is from its mean. A cube whose differences do not cancel, one beside changed geometry, and every cube after a lamp switch or a jump of the sun or the camera is awake for 24 frames: its cells are lit every frame and keep 3 samples. A calm cube's cells rest 32 frames instead of 8, but only if the cube had samples enough to be judged in its last window and its record is its own (8 otherwise, and while the sun turns). Reflections' own cells are as before. Lab toggle `hit_cache_regions`; counts under `hit_regions` in the lab's cache events. The picture changes a little. `--no-hit-cache-regions` (default) |
| Reflection waves (opt-in) | `--reflect-waves` runs the opaque surfaces' reflection rays in stages: all rays first, each with its hit stored, then the light of the hits, then the sky of the misses. Water, lakes and glass keep one kernel. The picture stays the same. It needs Lumen's reflections and holds about 54 MB at 1080p. `--no-reflect-waves` (default) traces and lights in one kernel. |
| Reflection hit cache (opt-in) | `--reflect-hit-cache` lights what the opaque surfaces' reflection rays hit from the cells of `--lumen-hit-cache`, with keys of their own. A ray from a surface of roughness 0.25 or more takes its cell's light. The cell is no wider than the patch the lobe sees there or a hundredth of the distance from the eye. Metal, glass and lacquer have a cell for each of 36 directions. A ray from a smoother surface is lit in full, and only what the world cache sends to its hit comes from a cell. Water, lakes, glass receivers, misses and what is found on the screen are as before. The picture changes a little. It needs `--lumen-hit-cache` and Lumen's reflections. `--no-reflect-hit-cache` (default) lights every hit in full. |
| Car maps in view (on in play through the measured defaults) | `--car-rt-maps-in-view` traces the reflection maps of the near cars only for cars inside the camera's view. The others keep their places in the list, so the picture stays the same. It needs `--car-rt-maps`. `--no-car-rt-maps-in-view` (default outside play) traces all of them. |
| Car maps under a station (on in play through the measured defaults) | `--car-rt-maps-sealed` traces no reflection map for a car above the station's roof slab while the camera is below the concourse floor (the cut the city's own cull takes there): no pixel of it can be seen, and only a car's own pixels read its map. Such cars keep their places; their maps are traced again in the frame the camera rises past the cut, which is still under the ceiling. `--no-car-rt-maps-sealed` (default outside play). Lab toggle `car_rt_maps_sealed`. |
| Sharp car reflections (opt-in) | `--car-sharp-reflections` traces one exact mirror ray per pixel for near, smooth, opaque surfaces: car lacquer and chrome first, and anything else as smooth. Full to 30 m and roughness 0.08, gone at 45 m and 0.13, where the half-resolution reflection takes over. At most 262,144 rays a frame; past that the reach shortens. With `--car-rt-maps`, a near car's windows trace a ray a pixel too, outside that cap, fading to their maps' range at 40 to 60 m. It also skips a ray's own coarser copy of the car, keeps the cars' own shader when dogs are in the library, shows street lamps and headlamps in the lacquer (with tunnels and garages on, as in play, the cars' shader left them out near and far), and traces the cars' maps only for cars in view. It needs `--glass-rt`. `--no-car-sharp-reflections` (default) restores the earlier shaders and passes. In the shared engine, launched with the switch: `car_sharp_reflections=0` leaves it out, `car_glass_rays=0` puts the windows back on their maps, `mirror_skip=0` stops the skip, `mirror_cap` sets the cap, `mirror_view` draws what the rays met (1), how far (2), their light (3) or the skips (4), `mirror_stats=1` logs the shares, `mirror_probe=0xYYYYXXXX` logs one pixel's ray. A window's normals are those of one smooth sheet through its own vertices, made when the cars load (eo-agents `glass.rs` `smooth_sheets`, record `car-glass/sheet`), so a straight wall stays straight in it. |
| Wheels in the motion blur (on in play through the measured defaults) | `--wheel-blur` smears a turning wheel along the arc its points run while the shutter is open, with the car's own travel. The plain blur takes one straight line of at most 20 pixels, and at 30 m/s a wheel turns some 86 degrees in a sixtieth of a second. A wheel is a disc with the radius and width of the tyre on the car's mesh. The body in front of it and the ground beside it keep the plain blur. The 48 largest wheels in view, four a car. It adds no pass and no texture, and needs `--motion-blur`. Bicycles and trains keep the plain blur; a shadow on a wheel smears with it. `--no-wheel-blur` (default outside play) restores the earlier shader. In the shared engine a job's side can set `wheel_blur`. |
| A film's shutter (opt-in) | `--film-shutter` opens the motion blur's shutter for half of a written frame in a `--clip` that keeps only some of the frames it draws: at 60 Hz written at 30 the stated shutter is 1/60 s in place of 1/120 s. The blur's kernel runs the same way forward and back, so what it draws is twice the stated time: 360 degrees of the written frame in place of 180. Ask for `--true-shutter` with it for a true 180 degrees. The 20 pixel limit (at 1080p) stays. Play and stills are unchanged, and it needs `--motion-blur`. `--no-film-shutter` (default) restores the earlier blur. |
| Dented cars' traced copies (on in play through the measured defaults) | `--dented-car-rays`, with `--car-damage` and a traced scene, gives the four nearest dented cars a traced copy that is dented as the drawn car is (eo-render `agents_dents_rays.rs`, `rt_scene/dented.rs`). Without it the copy stays whole: a front pushed in lies inside it, so its grille and plate go black, and mirrors show an undented car. A copy is the model's traced mesh with its vertices moved on the processor, by the cage words and the block the drawn vertices use, and one bottom level from the ordinary budget, once for each change of the car's damage; until that is built the car keeps the copy it had. No ray, no pass and no shader text is added, and nothing is made without a dented car. A copy's vertices go where a traced model's would: in the pool, or in the second stretch of `--whole-traced-props` once the pool is full. A body without a crash cage, the dented cars past the nearest four, and a car neither has room for keep the whole copy; the status's `dented_cars_and_with_copies` counts the cars that want one and those that have one. `--no-dented-car-rays` (default outside play). In the shared engine a job's side can set `dented_car_rays`. |
| City depth first (on in play through the measured defaults) | `--city-depth-first` draws the opaque city's depth before its materials, so hidden surfaces are not shaded. The picture stays the same. It needs a traced G-buffer, the city's classes, one sample per pixel and, with `--virtual-texturing`, `--vt-visible-feedback`. `--no-city-depth-first` (default outside play) restores the single draw. |
| City by material (on in play through the measured defaults) | `--city-bins` draws the opaque city in two steps: first its depth and which face each pixel shows, then each face with a shader made for its material, so a pixel runs only its own surface's code and keeps less in memory. The picture stays the same. It needs `--city-depth-first`, the city's classes, a traced G-buffer, occlusion culling, one sample per pixel and, with virtual textures, `--vt-visible-feedback`; without them, and until its first shaders are built, the city is drawn by class. `--no-city-bins` turns it off. |
| City by surface (on in play through the measured defaults) | `--city-surface-shaders`, with `--city-bins`, gives a street's asphalt, gutter, kerb, footway and verge, and plain ground, a shader each, as a wall has one for its material: the surface is read from the triangle's corners and is a constant of its shader where the three agree. The picture stays the same but for rounding. Lab toggle `city_surfaces`. `--no-city-surface-shaders` (default outside play) sorts by object kind and material only. |
| Hex weight skip (on in play through the measured defaults) | `--hex-weight-skip` (`--no-hex-weight-skip`) does not read a cell of the hex tiling that has no share of the blend whatever its heights: the cell of the largest weight is read first, the others only if the scan's largest height could still bring them in. Lab toggle `hex_weight_skip` 0 or 1, with the switch. |
| Measured defaults (normal play) | `--no-measured-defaults` turns them all off, `--no-<name>` one of them. The features that were seen in the running game, timed on against off, and give the old picture back when off, listed in `eo-app/src/measured.rs`. They are on there even where their own row says off by default. Speed: `hex-weight-skip`, `posed-page-cull`, `sealed-rooms`, `glass-by-material`, `lamp-kinds`, `lazy-command-buffers`, `keep-residency-set`, `tile-release-steps`, `glass-early-tests`, `cutout-early-tests`, `small-tiles`, `receivers-first`, `indoor-lamp-table`, `frame-order`. Windows: `real-windows`, `glass-detail`, `open-windows`, `insect-screens`, `window-joinery`, `pane-weather`, `room-people`, `window-habits`, `tower-glass`, `facade-sun`, `reflected-city`, `room-glass`, `room-pixels`, `furnished-rooms`, `indoor-white`, `indoor-meter`, `window-view`, `walk-in-shops`, `cafe-life`, `pane-ray-on-line`. Plants: `tree-forms`, `measured-leaves`, `species-bark`, `leaf-light`, `measured-canopy`, `steady-far-trees`, `plant-pictures`, `caused-weeds`, `planted-areas`, `park-tree-pictures`, `tree-screen-size`, `full-far-crowns`, `tree-shadow-detail`, `far-canopy`, `prop-room-light`, `full-crowns`, `leaf-relief`, `leaves-for-every-tree`, `whole-traced-props`, `one-lawn`, `grown-palms`. Cars: `car-full`, `car-live-look`, `car-body-shape`, `car-tyre-slip`, `car-own-drive`, `car-lamp-master`, `wheel-blur`, `crash-drive`, `crash-sound`, `solid-traffic`, `breakaway-props`, `dented-car-rays`. Camera: `one-exposure-meter`. On 2026-12-24 the owner had the finished windows, plants and cars turned on together; some of these still have no frame time of their own. Play starts itself again in place with their words (`--measured-defaults` marks the completed line), because many crates read the command line themselves; `--play --bench` stays as it is without `--play-look`. |
| World defaults (normal play) | `--no-world-defaults` leaves out this list alone; `--no-<name>` one of them. The film's look, added to the command line by the same start as the measured defaults (`WORLD` in `eo-app/src/measured.rs`, 166 switches): in `--play` and `--play-look`, not with `--connect`, `--no-measured-defaults`, `--no-play-look`, or `--quality low` or `medium`. Frame cost is not measured for most of them. The switches: `cc0-4k`, `cinematic-reflections`, `water-waves`, `water-profiles`, `clear-water`, `wave-optics`, `night-sky`, `palace-cinematic`, `muni-lrv4`, `rail-riders`, `rail-finish`, `rail-lighting`, `vehicle-occupants`, `still-water`, `lit-rain`, `standing-water`, `clean-puddles`, `puddle-shore`, `wet-optics`, `long-reflections`, `rain-beads`, `deck-wear`, `steel-plates`, `station-wear`, `pave-wear`, `dry-ground`, `bridge-chamfers`, `road-age`, `natural-twilight`, `fog-billows`, `true-sky-level`, `lamp-white-balance`, `dusk-contrast`, `low-sun-balance`, `station-rider-light`, `lamp-pool-gaps`, `real-low-beam`, `lamp-lens-spill`, `far-roofs`, `far-walls`, `house-paints`, `window-rule`, `eave-lamps`, `shop-interiors`, `wall-weather`, `real-crowns`, `victorian-detail`, `ground-banks`, `headland-scrub`, `bed-variety`, `crown-gaps`, `crown-form`, `people-loose`, `car-street-mix`, `far-car-lights`, `platform-riders`, `people-variety`, `busy-streets`, `facade-orders`, `lamp-optics`, `turf-sward`, `scattered-undersides`, `crown-rim`, `park-soil-tone`, `tree-stature`, `evening-shops`, `zip-barrier`, `wavy-glass`, `ferry-dark-doors`, `window-depth`, `gutter-pan`, `leaf-size`, `garage-aprons`, `bridge-flow`, `leaf-glow`, `lawn-patches`, `kerb-marks`, `wave-reflections`, `bay-colour`, `sea-patches`, `shed-walls`, `tower-roofs`, `roof-bitumen`, `open-crown`, `true-glass`, `far-city`, `tower-records`, `tower-heights`, `true-roofs`, `wall-palette-v2`, `wall-variance`, `side-walls`, `deep-fins`, `night-colors`, `city-lights`, `far-shore-lights`, `animal-coats`, `umbrella-hold`, `people-city-light`, `beach-life`, `water-life`, `shared-skeleton`, `car-damage`, `skid-marks`, `tyre-smoke`, `road-dust`, `impact-sparks`, `glass-pieces`, `wheel-travel`, `water-line`, `lamps-come-on`, `lamp-leaves`, `twig-groups`, `underwater-habitats`, `kelp-forest`, `reef-life`, `fish-life`, `bed-ripples`, `sea-clarity`, `dive-meter`, `dive-shafts`, `blur-even`, `surf-strip`, `beach-marks`, `wild-slopes`, `hill-cover`, `hill-relief`, `hair-break`, `sun-exposure`, `true-sunset`, `tree-individual`, `night-exposure`, `far-sun-shade`, `shop-signs-lit`, `night-balance`, `fog-sea`, `foam-lace`, `iron-covers`, `crown-shade`, `people-alive`, `people-surface`, `camera-stops-cars`, `victorian-fronts`, `tower-variety`, `far-lamp-light`, `dusk-clouds`, `paint-weather`, `stucco-age`, `palace-tones`, `bluff-relief`, `bluff-plants`, `edge-history`, `true-lamp-air`, `break-peel`, `cloud-form`, `cable-fittings`, `night-tenants`, `night-occupancy`, `night-steady`, `history-sharp`, `sun-footprint`, `sun-one-answer`, `lamp-top-shadows`, `true-crowns`, `lens-detail`, `city-clusters`. |
| Room base in normal play | `--interior-light` is named for play, its captures and `--bench` (`room_base.rs` `by_default`), with what its members stand on. Not where the line names or refuses it (`--no-interior-light`), nor with `--no-measured-defaults`, `--connect` or `--quality low` or `medium`. Frame cost not measured. |
| One joint pattern (on in play through the measured defaults) | `--one-joint-pattern` (`--no-one-joint-pattern`, default) draws no map-aligned 1.6 m grooves on a street's walk that has a kerb coordinate, so only the slabs' own joints show; its wear and grit stay. Plazas and pads without a coordinate keep their squares. Lab toggle `one_joint_pattern` 0 or 1, with the switch. |
| One kit room (on in play through the measured defaults) | `--shared-kit-room` (`--no-shared-kit-room`, default), read at start, keeps the near and the mid kit tiles in one room of the same size instead of a part each, so a full mid part can use what the near part leaves free. A waiting tile may put out mid tiles that are both farther and ranked below it; near tiles are never put out. |
| Welded kit vertices (on in play through the measured defaults) | `--weld-kit-vertices` (`--no-weld-kit-vertices`, default), read at cook, makes one of each set of byte-equal vertices inside a building of a kit tile. Same triangles in the same order, so the same picture; the tiles take about a third less vertex room and cook into their own cache folder. |
| City by cluster (on in play through the measured defaults) | `--city-clusters`, with `--city-bins`, cuts the solid city into clusters of at most 128 triangles and draws only those inside the view and not behind what is already drawn, with every triangle of the full meshes. The picture stays the same. Lab toggle `city_clusters`: 1 (the switch's own) the kit's walls, 2 the streets too, 3 the landmarks, elevated structures and skirts too, 0 none. Terrain, glass, cut-outs and street paint keep their lists; shadows and rays do not use it yet. `--no-city-clusters` (default outside play) makes no records. |
| Models by cluster (on in play through the measured defaults) | `--cluster-models` (`--no-cluster-models`, default), with `--city-clusters`, draws the scene's still solid Model objects by clusters that have their own vertex list and 8-bit corners; a kernel writes each drawn cluster's indices into a buffer that grows with what a frame wants, and what does not fit keeps its list. The picture should stay the same (card test owed). Lab toggle `cluster_models` 0 or 1, with the switch. Glass, cut-outs and streamed models keep their lists. |
| Detail by lens (on in play through the measured defaults) | `--lens-detail` keeps a building's detail for as long as it is large in the picture. The distances where the kit's full and simple models, the Blender buildings, the landmarks' near parts and the far layer's cells change were set for 1,080 lines through a 60 degree lens; the switch multiplies them all by one number a frame, `lines / 1080 x tan(30) / tan(lens / 2)`, from 1 (a wide lens or a small picture: as without it) to 2.5. **Changes the picture** and costs memory: the kit's and the far layer's arenas are larger, and past the old distances only what is in view is loaded. Lab toggle `lens_detail`: the gain in hundredths, 0 off. `--no-lens-detail` (default outside play) keeps the fixed distances. |
| Model levels (opt-in) | `--model-lods` draws small and distant Model objects with fewer triangles: up to three coarser index ranges over the same vertices are made when the city loads (meshoptimizer, kept beside the cluster cache), and the cull takes the coarsest whose measured error covers at most 1 pixel (1 shadow texel in the sun maps). **Changes the picture**: outlines move by about a pixel. Lab toggle `model_lods`: the limit in quarters of a pixel, 0 the full meshes. Rays and lamp shadows keep the full meshes. The items of a walk-in house (`--house-plans`) have such levels too: made with the items at start, copied into the house's own index range by its worker. `--no-model-lods` (default) builds nothing. |
| Moving things first (on in play through the measured defaults) | `--receivers-first` draws the props, cars and people that take traced light before the city's materials instead of after them, so the street behind a car is not lit first and then covered. The picture stays the same but for single pixels where a thing touches the city within microns. It acts with `--city-bins`. `--no-receivers-first` (default outside play) keeps the old order. |
| Solid agents (opt-in) | `--agents-depth-first` draws solid car surfaces before shading. It also draws the verified opaque layers of fitted pedestrians in mixed lists and in the separate lighting pass with `--metahuman-crowd`. This can save shading work in overlapping traffic and crowds. Fades, cutouts, masked materials, compressed atlases and the separate portrait pass keep their existing depth handling. The lab toggle `agent_solid` selects off (0), cars (1), people (2) or both (3) for separate passes. Any nonzero value enables a mixed pass. `--no-agents-depth-first` (the default) skips this depth draw. |
| Shadow draw bounds (opt-in) | `--shadow-draw-bounds` draws the sun's cascade, page, far-shadow and street-prop shadow lists no further than their culls can fill them, counted from the processor's copy of the object table, and keeps the static sun pages when only texture bytes stream in. The picture is the same. In such a launch the lab toggles `shadow_draw_bounds` and `shadow_texture_keep` turn each part off and on. Without the switch no copy is made, so only `shadow_texture_keep` can be turned on. The lab's `shadow_draw_bounds` status row counts the draw commands left out. `--no-shadow-draw-bounds` (the default) draws as before. |
| Kept sun pages (opt-in) | `--keep-sun-pages` keeps the static halves of the virtual sun pages while the camera moves, and redraws one only when its matrix, its casters or their level of detail can have changed. The picture is the same. It needs `--virtual-shadow-maps` and nothing else: it makes its own copy of the object and group tables. Lab toggle `keep_sun_pages` (only in a launch with the switch); the lab's `keep_sun_pages` status row counts pages kept and redrawn. `--no-keep-sun-pages` (the default) redraws them after any camera motion. |
| Posed page cull (on in play through the measured defaults) | `--posed-page-cull` draws into each virtual sun page only the trees, park plants and street furniture that can reach it, and the clump grass of the lawns, found on the GPU with a bound on how far the wind and a step move them; other props and grasses are drawn into every page as before. The picture is the same. It needs `--virtual-shadow-maps`. Lab toggle `posed_page_cull` (only in a launch with the switch). `--no-posed-page-cull` (default outside play) draws every prop caster into every page. |
| Local shadow updates (on in play through the measured defaults) | `--local-shadow-updates` drops only the virtual sun pages whose casters a write can change: textures, prop records and colour-only rewrites keep them all, moved doors, lifts and gates drop the pages within the part's own size of their old and new places, and every other change of the city drops all eight. The picture is the same. It needs `--virtual-shadow-maps`; a moving camera still draws every page again unless `--keep-sun-pages` is on. Lab toggle `local_shadow_updates`. `--no-local-shadow-updates` (default outside play) drops all pages on every write. |
| Reflection rays somebody reads (on in play through the measured defaults) | `--reflect-read-only` with `--lumen-reflections` skips the reflection ray of a rough wall under a roof, whose traced value the composite never reads. Not the same picture: the resolve lends those rays to floor pixels near the wall. Lab toggle `reflect_read_only` (0 off, 2 on; only in a launch with the switch). `--no-reflect-read-only` (default outside play) traces them. |
| Ground from the drawn street (on in play through the measured defaults) | `--drawn-ground-plane` gives the shaders' "ground here" (`amb_plane(..).z`: contact shade, damp, splash, silt, moss, hand-height wear, course and runoff bases, reach heights) the drawn street's height on the 8 m plane instead of the survey's, which lies 0.4 to 0.9 m under the pavement at the foot of walls. A street tile writes its cells when first shown and they stay; far tiles keep the survey. The ambient volume keeps reading the survey it was baked on. Left over: a stepped street (Castro, about 0.4 m median on 8 m cells). The plane texture is twice as tall (42 MB more). Lab toggle `drawn_ground_plane` (0: the survey again; needs the launch switch). `--no-drawn-ground-plane` (default outside play) is as before. |
| Street tile release in steps (on in play through the measured defaults) | `--tile-release-steps` cuts the street tile caches from their loading budgets back to the play budgets (once, when streaming settles or after 600 s) one cache after the other, 64 tiles at a time with 2 ms between, so no frame waits on a cache lock or on gigabytes being freed at once. The same tiles go. `--no-tile-release-steps` (default outside play) cuts each cache in one go. |
| Late shell test for mirror rays (opt-in) | `--mirror-shell-late` with `--car-sharp-reflections` (or `--car-full`) traces a smooth, near reflection ray first and asks for the ray's own copy of a car only when it met something within 0.6 m, then traces again from past it. The same picture. Lab toggle `mirror_shell_late` (0 or 1; needs the lab or the switch). `--no-mirror-shell-late` (the default) asks first. |
| Leaf query over leaf cards alone (opt-in) | `--leaf-query-cards-only` with `--glass-detail` takes the leaf cards' mask bit off solid instances, so the window glass's second ray walks the card trees only. One difference: a surface the glass ray stepped past through a canopy gap no longer hides a leaf behind it. Lab toggle `leaf_query_cards_only` (0 or 1). `--no-leaf-query-cards-only` (the default) keeps the bit. |
| Near sea patches tested finer (on in play through the measured defaults) | `--sea-near-fine` tests a sea patch within 1500 m that the depth pyramid keeps once more over finer texels (up to 8 x 8 for its rectangle). Such a patch alone runs the sea's FFT and the frame copy. The patches drawn there have no visible pixel less; with the FFT then at rest the far sea is as it is wherever no near patch passes. Lab toggle `sea_near_fine` (0 or 1; needs the lab or the switch). `--no-sea-near-fine` (default outside play) keeps the coarse test alone. |
| Glass by material (on in play through the measured defaults) | `--glass-by-material` draws plain window glass with a shader that knows nothing else, and the few other panes with the one made for them all, in the order of the city's object table, so what lies behind a pane still shows through it. The picture stays the same within rounding; where panes overlap, the order no longer changes from frame to frame. It needs traced glass and occlusion culling; until its shader is built, the panes are drawn as before. `--no-glass-by-material` (default outside play) draws them all with one shader. |
| Light by cause (on in play through the measured defaults) | `--light-by-cause` (with `--lumen-hit-cache`, without `--hit-cache-regions`): the engine notes where light can have changed (lamp records written, the sun turning, static structures coming and going, doors, moving cars and people and their sun shadows) and stamps cubes of 4 m. Lab toggle `light_by_cause`: `1` (default with the switch) only counts, in `rendering.light_by_cause`, how many of the full hit cells lit again lie in a stamped cube, and changes no light; `2` lights those at once with their means started again and lets the rest wait up to 256 frames (headlamps, street and signal lamps, flicker and weather are not noted yet, so they arrive late); `0` off. `--no-light-by-cause` (default outside play) builds none of it. |
| Bounce by ray (on in play through the measured defaults) | `--bounce-by-ray` (with `--lumen-hit-cache`): what a lit hit of the hit cache asks for its bounced light. Lab toggle `bounce_by_ray`: `1` (default with the switch) sends one cosine-weighted ray from the hit and reads the light of what it reaches from that place's cell (sky on a miss; where there is no cell, only the sun and emission of that hit, so lamps are missing there), counted in `rendering.bounce_by_ray`; `2` asks the world probes as before, from 2 cm before the face; `0` as without. `--no-bounce-by-ray` (default outside play) builds none of it. |
| One light cache (on in play through the measured defaults) | `--one-light-cache` (with `--bounce-by-ray`): readers of the old light caches that are not needed. Lab toggle `one_light_cache`, a sum of bits, 47 (1+2+4+8+32) by default with the switch (16, 64 and 128 by the toggle alone): `1` the composite does not ask the world probes (its answer was zero there), `2` a gather ray that missed everything does not ask them (it has the sky), `4` the reflection rays' hits take the light of the gather's cell there, `8` the floor bounce on close people reads cells along 64 fixed directions, `32` the cell lookup tries two more sizes and refuses coarse cells past a metre, `64` the light field's feed does not ask the world probes (with `128` off it does not run: the occlusion target keeps the screen's own visibility), `128` the feed takes the probes' place from two grids round the eye (2 m cells to 64 m, 8 m to 256 m, 3.9 MB) holding the irradiance along six axes: 128 rays a cell, each hit lit from the hit cache's cell, the sun or the sky, cells cast again where static geometry changes and 64 a frame in turn (`rendering.sky_visibility`), `16` with `2`, `4`, `8` and `64` on and no sea near, the world probes, surface cards and radiosity stop (`rendering.one_light_cache` counts those frames; they need about 16 frames to fill again); while `2` is off, what the probes did to those rays is counted in `rendering.bounce_by_ray` (`missed_rays`, `probes_answered`, `sky_light_64`, `probe_light_64`). `--no-one-light-cache` (default outside play) builds none of it. |
| Listed lamps once (on in play through the room base) | `--listed-lamps-once`: every lamp is lit once, as a lamp. A glowing face on which a lamp of the list lies is dark to rays that gather light; a lamp face (radiance 10 or more) that the list has no lamp for gets one, made at load from the face (place, length, colour, radiance x area x pi, reach by power) and is dark as well. To the eye and in mirrors the faces glow as before; signs, posters and LEDs keep their light. Today the station's. Lab toggle `listed_lamps_once`: `2` (default with the switch) all of it, `1` only the faces the list already stands for, `0` as without. Underground, with 1 or 2, every interior lamp is in the list, not only those near and in view. `--no-listed-lamps-once` (default outside play) changes nothing. |
| Lamps stay on their storey (on in play through the measured defaults) | `--lamps-stay-on-their-storey`: a station lamp lights nothing more than 0.2 m under the floor of the storey it hangs in (lamps cast no shadow, so a concourse lamp lit the platform under the concourse floor). A stair shaft's upright tube is not cut. Lab toggle `lamps_stay_on_their_storey`; `--no-lamps-stay-on-their-storey` is the default |
| Local light updates (on in play through the measured defaults) | `--local-light-updates` (with `--lumen-radiance-cache`): when tiles or structures come, go or are replaced, the world probes keep what they hold instead of all starting over. Each held probe's rays are traced once against the new scene, and only those that hit something else are dropped. The dropped ones are traced before the others (256 or 512 a frame), then probes near the change. Light bounced off a surface whose shape did not change follows at the probe's next turn: within 15, 17 and 25 frames for the near, middle and far probes at 1,024 probes a frame (30, 33 and 49 at 512), a few frames more while dropped probes take room. The status of the probe cache counts them (`holes`). Lab toggle `local_light_updates`. `--no-local-light-updates` (default outside play) starts every probe over. |
| Drop replaced light (opt-in) | `--drop-replaced-light` draws the city's triangles within 275 m with shaders that leave out the indirect light the ray-traced passes replace, and adds back after the composite what the composite kept, in a small pass over only those pixels. It needs `--city-bins`; porch lamps, panes, water, wet weather and debug views keep their whole shaders. The picture stays the same within rounding. The lab toggle `drop_replaced_light` at 0 turns it off in a running game. `--no-drop-replaced-light` (default) makes none of it. Lab toggle `drop_replaced_light`: 0 off, 1 as launched, 2 also the special list (the station, the house, structures, tunnels, the seabed, cut-out leaves), its diffuse light only. |
| Agent shaders by kind (opt-in) | `--agent-shaders-by-kind` compiles the cars' and the people's opaque receivers once more for the bodies their own draws hold: paths their materials and skeletons can never take (rail stock and car materials in the people's, unused material families in the cars') are left out of the source. The picture stays the same within rounding. A library the draws cannot be proven for keeps the whole shader. `--no-agent-shaders-by-kind` (default) draws with the whole shaders. |
| Merge caster passes (on in play through the measured defaults) | `--merge-caster-passes` draws the agents' and props' casters at the end of the city's pass for each sun cascade, not in two more passes that load and store the layer again. The draws, their order and the picture stay the same. `--no-merge-caster-passes` (default outside play) keeps three passes a cascade. |
| Draw argument check | `--indirect-validation` (default) has wgpu copy and check the arguments of every indirect draw before its pass. The copies share buffers, so Metal runs those passes one after another. `--no-indirect-validation` draws from the renderer's own arguments, which are ranges checked at upload; `EO_CHECK_INDIRECT=1` looks at every one of them as it is drawn. The picture stays the same. |
| Settings built into the shaders (opt-in) | `--settled-uniforms` builds a second pipeline with the uniform values that hold still written in as constants, and draws with it only while they still hold. The first pipeline stays for every other moment. It costs worker thread time after the start and after a setting changes, and the memory of the second pipelines. A later start begins with the values of the last one (`settled-uniforms.txt` in the native cache). `--no-settled-uniforms` (default) keeps one pipeline a shader. |
| Lawn depth first (opt-in) | `--lawn-depth-first` draws the 3D grass blades' depth before their colour, so hidden blades are not lit. The picture stays the same. `--no-lawn-depth-first` (default) restores the single draw. |
| Far surfaces last (opt-in) | `--rest-far-last` draws the far layer and the far trees after the near props and ground cover in the pass after the lighting composite, so what those cover is not lit. It can differ only where two surfaces meet at exactly one depth. `--no-rest-far-last` (default) restores the order. |
| Street asphalt grain (opt-in) | `--street-asphalt-detail` selects the shared worn-asphalt grain for the 4K street base and its repairs. It requires `--asphalt-cracks`, `--detail-layer` and the 4K street base. The underlying scan and virtual page requests stay the same. `--no-street-asphalt-detail` restores the prior detail selection. |
| Periodic road detail (on in play through the measured defaults) | `--periodic-road-detail` uses a 32-texel overlap on the shared worn-asphalt microdetail tile when `--detail-layer` is active. `--no-periodic-road-detail` restores the original border fade and cache entries. |
| AAA PBR, geometry polish & Earth-wide semantic `:tag` materials (on in `--play` / `--play-look`) | `--rough-mips`, `--one-brdf`, `--hex-tiling`, `--detail-layer`, `--age-model`, `--far-surface`, `--surface-relief`, `--decals-by-cause`, `--screen-cull`, `--auto-lod`, `--trim-sheets`, `--edge-bevel`, `--edge-round`, `--organic-warp`, `--smooth-uv`, `--tag-materials` (all ON by default in `--play` and `--play-look`, each with its `--no-<feature>` kill switch; off on default `medium` and standalone runs without `--play-look`; `--scan-colour`, `--texture-stream`, `--texture-pool-mb`, and `--cluster-hzb` remain explicit opt-ins): folds Toksvig normal-variance into roughness mips (`eo-assets/src/cc0.rs`), unifies GGX + Turquin multi-scatter + anisotropy + Charlie sheen + thin-film iridescence (`brdf.rs`), adds stochastic hex anti-tiling + 1K close-range micro-detail + unified climate/age height-blended weathering (`age_model.wgsl`) + far-surface tone cache (`far_surface.wgsl`) + selective POM + depth-biased Mesh Decals (`mesh_decals.rs`) + projected pixel-size culling + `meshopt` auto-LODs + 4K PBR trim sheets (`trim_sheet.wgsl`), adds UE5-style cook-time bevels/weighted normals/curved subdivision/curvature baking + early-out rounded-edge bevel normals + analytical-gradient organic surface undulation & smooth triplanar UVs (`geom_polish.wgsl`), and activates Earth-wide semantic `:tag` PBR/weathering (`eo-assets/src/material_tags.rs`) plus native 4K BC7 hero props including the 1925 Chinatown Grant Avenue dragon streetlamp (`lampGrantDragon-v1.glb`) |

A new visual feature should come with its own switch, defaulting to on only
once it has been reviewed.

The lighting switches: `--no-phys-sky` turns off the physical daylight,
aerial-perspective LUT, atmospheric sky tables, and canyon sky visibility,
restoring the previous analytic sky and light rig.

The camera switches: `--no-camera-look`, `--no-scene-meter`, and
`--no-lamp-photocell` (rolled up by `--no-gg2-camera`) restore the earlier
camera look, dome-estimate exposure meter, and sun-altitude lamp ramp.

The daylight switches: `--no-clear-sky-state`, `--no-cirrus`,
`--no-ground-albedo`, `--no-photo-date`, `--no-vol-sky-state`,
`--no-measured-aerosol`, and `--no-wb-high-sun` (rolled up by
`--no-gg2-daylight`) control the clear-day sky state, cirrus deck, ground
albedo, photo date, and measured aerosol column.

The round-2 and round-3 Golden Gate, water, shore ground, far layer, vegetation,
grass, flora, and bridge aging kill switches are listed in their owning crates'
`SWITCHES` / `GG3_SWITCHES` tables and verified by `every_listed_switch_parses`.

`EO_LOOK_DEBUG=10..18` (also read as `EO_AO_DEBUG`) draws one term of a surface's scene radiance, log2-encoded over 2^-14..2^4: 10 all, 11 sun diffuse, 12 sun specular, 13 sky diffuse, 14 sky specular, 15 bounce, 16 aerial in-scatter only, 17 unit white, 18 surface diffuse albedo (a material mask: green-dominant is vegetation); decode with `eo_look::probe::decode_level`. Under `--look cinematic` the cinematic pass writes the same encoding of the raw scene texel before bloom, camera model and grade.

With `--light-samples`, read diagnostic channels from the **linear raster** in the capture JSON. Modes 19–21 inspect material and lighting components. Mode 22 stores incident key irradiance, direct local radiance and emitter input. Mode 23 separates rim, bounce and room emission. Check `light_sources.bore_probe` before reading the tunnel branch. Mode 24 splits the regular shaded surface, tunnel lamps including lit fog, and transmitted portal sky. These three channels should sum to the regular raster luminance at the same point. Mode 25 separates the tunnel’s clustered lights, threshold lighting and lamp interreflection before fog. The lamp and portal contributions mix with the exterior only where the mouth blend is active. Use `python3 tools/critic/shade_response.py --help` for the matching controls.

### Quality tiers

`--quality` expands, once every switch has been read, to the settings
below; a switch it sets that is also given on the line (`--shadow-map`,
`--no-ssr`, `--sky-quality`, a lighting switch or its `--no-` form) keeps
its own value. Each tier has its own frame budget for `--check-budget` and
`--check-max` at 1920 x 1080. At that size `--play-look` uses the stricter
of the tier limit and the 10 ms whole-frame target. An explicit `--budget-ms`
overrides the limit. The 1080p play checks require valid GPU timestamps for
every measured frame. Missing timings still produce a diagnostic report.
The bench JSON
records the tier and budget under `settings` and every lighting option under
`lighting`. Every lighting addition draws (none is plumbing only any more).
A feature that is off at start has its shader code compiled out of every
pipeline (eo-render `look::ShaderFeatures`, chosen from the switches before
the renderer is made): the lighting additions, `--grime`, `--street-life`,
`--structures`, `--tunnels`, `--shop-light`, `--facade-clutter`,
`--look cinematic` (`SF_CINEMATIC`), the playable house (`--beaver-house`,
`SF_HOUSE`: its terms, its varyings and its finishes' runtime branches), the
sea bed's habitats (`--underwater-habitats`, `SF_SEABED` and
`SF_COVE_SEDIMENT`), `--facade-glass`, `--far-facades` (`SF_FAR_RELIEF`),
`--aaa-buildings` (`SF_FACADE_PATINA`, `SF_WINDOW_DEPTH`, and facade
weathering/glass), `--street-pbr` (`SF_STREET_PBR`, `SF_STREET_WEAR`,
`SF_STREET_GLARE`, `SF_STREET_AGGREGATE`, `SF_PLAZA_SETTS`, `SF_WALK_RELIEF`,
`SF_MATTE_WHEEL_PATHS`, `SF_AGED_AGGREGATE`, `SF_ROAD_WEAR`, `SF_PAVEMENT_AGE`),
`--wet-surfaces` (`SF_WET_SURFACES`, `SF_WET_RELIEF`, `SF_LAMP_STREAKS` and its
pass, `SF_SCREEN_REFLECT`), `--screen-gi` (`SF_PROBE_SKY` and its pipelines),
`--car-finish` (`SF_CAR_MATERIALS`, `SF_CAR_REFLECTIONS`, `SF_CAR_FINISH`,
`SF_CAR_PANELS`, and the car-contact pass), `--car-lamps` (`SF_CAR_LAMPS` and
the light gather's `LT_CAR_LAMPS`), `--car-wet` (`SF_CAR_WET`), and
`--night-photometry` (`SF_NIGHT_PHOTOMETRY`, `SF_LAMP_BOUNCE`, `SF_URBAN_SKY`,
`SF_OFFICE_FLOORS`, `SF_ROOM_DEPTH`, `SF_LIT_ROOMS`, `SF_LAMP_UNITS`,
`SF_LUMINAIRES`, `SF_REAR_LAMPS`, `SF_SIGNAL_SPILL`, `SF_WIRE_LIGHT`), and
the Pillar 5 camera/post-processing switches (`SF_TSR`, `SF_DRS`, `SF_SSAA`, `SF_PROCEDURAL_AA`, `SF_TAA_POLISH`, `SF_TAAU`,
`SF_RCAS`, `SF_AUTO_EXP_V2`, `SF_DOF`, `SF_MOTION_BLUR`, `SF_BLOOM_KARIS`). With
none of them the frame costs what it cost before they existed; with one on,
its code is the code it ran before, so its output is the same.

| Tier | Sets | Budget (ms) |
| --- | --- | ---: |
| `low` | `--shadow-map 2048`, `--no-ssr`, `--no-contact-shadows`, `--sky-quality low`, `--no-ao`, `--no-shafts`, `--no-bloom`, `--surveyed-furniture`, `--tree-basins` | 8 |
| `medium` (default) | the street look: `--grime 1`, `--stand-ins`, `--surveyed-furniture`, `--tree-basins` (made the default with the owner's approval on 2026-11-20, after the citywide street audit; `--no-grime --no-stand-ins --no-surveyed-furniture --no-tree-basins` gives the frame before it) | 10 |
| `high` | `--cascade-blend`, `--far-shadows 1`, `--ambient-volume 1` (with `--ground-bounce`), `--light-shadows 16`, `--headlight-shadows 2`, `--lit-fog 1`, `--god-rays`, `--marine-fog`, `--smooth-time`, `--shadow-slope-bias`, `--grime 1`, `--street-life 1`, `--stand-ins`, `--photo-finish 1`, `--facade-clutter 1`, `--shop-light 1`, `--neon-lights`, `--car-detail 1`, `--surveyed-furniture`, `--tree-basins`, `--look cinematic`, `--water-wind-texture`, `--water-lean`, `--aaa-buildings`, `--street-pbr`, `--wet-surfaces`, `--wet-relief`, `--screen-reflect`, `--lamp-streaks`, `--rear-lamps`, `--signal-spill`, `--vehicle-signal-lights`, `--night-photometry`, `--lit-rooms`, `--room-depth`, `--office-floors`, `--lamp-bounce`, `--lamp-units`, `--luminaires`, `--taa-polish`, `--tsr`, `--aniso-16x`, `--procedural-aa`, `--rcas`, `--auto-exposure-v2`, `--dof`, `--motion-blur`, `--bloom-karis`, `--motion-vectors` | 16.6 |
| `hyper` | `high`, then `--shadow-map 4096`, `--sky-quality high`, `--far-shadows 2`, `--ambient-volume 2`, `--probe-grid 2`, `--light-shadows 48`, `--light-shadow-moving`, `--headlight-shadows 8`, `--lit-fog 2`, `--grime 2`, `--street-life 2`, `--photo-finish 2`, `--facade-clutter 2`, `--shop-light 2`, `--car-detail 2`, `--surveyed-furniture`, `--tree-basins`, `--look cinematic` | 33.3 |

The sea's wind texture (`--water-wind-texture`: cat's-paw gust patches,
the tidal jet's rough water through the Golden Gate, the rotated re-read of
the chop cascade) and its lean (`--water-lean`: the anisotropic cascade fade
and sub-pixel slope variance) are drawn from `high` up; `low` and `medium`
leave them out of the water's shaders (each `--no-` form turns it off at any
tier, the positive form on at any tier). With the water's features compiled
in as constants, the two together cost the `medium` water pass about 0.5 ms
on `bay` (2.6 -> 3.1 ms of `water_and_glass` GPU time), 0.25 ms on
`golden_gate` and nothing measurable on `waterfront`.

The tiers are tuned to their budgets on the bench paths (stage T2). With
every feature compiled in, what a tier costs is mostly the lit shader's
code, not the features' own passes: `--probe-grid` (every lit pixel reads
two probes) cost the old `high` 4.9 ms on `city_overview` and 1.6 ms on the
street paths, so the grid is `hyper`'s alone (a bare `--probe-grid` still
takes 1); `--no-ao` (which has no positive form, so `low` always drops it), `--no-bloom`
(unless `--bloom` is given) and `--no-shafts` (which `low` drops unless
`--shafts` is given) take 0.3-0.6 ms off the street paths.
`low` cannot reach 8 ms on `city_overview`: about 4.8 ms of that path is
the CPU's draw encoding (Metal has no indirect-count draw, so each
compacted slot is a CPU draw call; see [What is drawn](#what-is-drawn)) and 3.9 ms the
city's draw, which no tier switch changes without drawing less of the
city. That is left to the owner (draw less in `low`, or a higher `low`
budget); the budget stays 8 ms. Frame total medians, ms, from
`--bench --check-max --quality TIER` on an idle Apple M-series machine
(1920 x 1080, 720 frames a path; worst frames over the budget are named
in the bench JSON):

| Path | `low` | `medium` | `high` | `hyper` | `hyper` `--structures --tunnels` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `street_walk` | 3.2 | 3.9 | 6.0 | 7.9 | 10.7 |
| `city_overview` | 10.7 | 10.9 | 15.1 | 20.0 | 22.5 |
| `kit_street` | 3.3 | 4.0 | 6.1 | 7.9 | 10.3 |
| `drive` | 3.2 | 3.8 | 6.0 | 7.7 | 10.2 |
| `bay` | 5.2 | 5.5 | 7.4 | 8.9 | 9.9 |
| `rain_street_walk` | 4.2 | 4.8 | 7.7 | 9.9 | 12.1 |
| `fog_elevated_sweep` | 5.3 | 5.7 | 8.3 | 10.8 | 11.4 |
| `night_kit_street` | 3.6 | 4.2 | 6.7 | 9.0 | 11.2 |
| `night_waterfront` | 4.5 | 4.9 | 6.7 | 8.2 | 8.5 |

The native Settings screen (`eo-ui` `settings.rs`, `screens.rs`) is available
both from Title -> Settings (`--ui`) and from the in-game Pause menu (`Esc` in
both `--ui` and `--play`). It is organized into **7 category tabs** (`Quality`,
`Lighting`, `World`, `Nature`, `Life & Camera`, `Audio & Input`, and
`Experimental`) aligned 1-to-1 with the 26 canonical feature groups above:

- **Presets & live controls (`Quality` tab)**: five presets (`Low`, `Medium`,
  `High`, `Hyper`, and `Max Cinematic` — Hyper plus freeways, tunnels, bridges,
  yards, reefs, 21 Beaver St., and crowds), a live `Time of day` slider with
  quick-pick chips (`Default`, `Dawn`, `Noon`, `Golden`, `Dusk`, `Night`,
  `Live SF`), a live `Weather` selector, interactive `Render resolution`, and
  the core graphics rows.
- **Live vs. Restart handling**: live-mutable settings (time of day, weather,
  sun shadows, reflections, post effects, volumetric clouds, rain & wind FX,
  bay water detail, audio mix, and look sensitivity / invert Y) apply
  immediately to the running renderer and player; shader-compiled or
  world-geometry toggles show a `Restart` badge and surface a `Restart to apply`
  pill in the header whenever they differ from launch state.
- **Experimental tab**: hardware-dependent or Apple Metal caution toggles
  (`Ray-traced GI`, `Ray-traced reflections`, `Far HLOD facades`,
  `Mid-range tree crowns`, `Car lamps & wet cut`) are isolated with explicit
  warning banners and stay off in every preset.
- **Persistence & CLI precedence**: feature-group overrides, preset choice,
  time of day, and weather are stored under `earth-online.features.v1` beside
  the legacy settings keys (100% backward-compatible with older files). Both
  `--ui` and interactive `--play` read the stored file under the command line
  so explicit CLI switches always win; a fresh install preserves `--ui`'s
  default `Medium` street look and `--play`'s full Metal-safe feature stack.
  `--bench`, `--capture-ui`, and `--ui-bench` never read user settings files,
  and `--no-settings-apply` ignores stored settings in windowed launches.

### Scale of the ground plan

The city is drawn 1:1: the street plan, the footprints, the terrain and the
buildings at their surveyed size. From 2026-11-15 to 2026-12-03 the plan was
drawn 1.25 times wider (and the hills 1.25 times higher), a deviation from
the California street standards the owner then withdrew; its entries stay in
`eo-data/src/standards.rs` as `Rejected`. `--ground-scale 1.25
--height-scale 1.25` still draws it for A/B. `--ground-scale`,
`--height-scale`, `--people-scale` and `--vehicle-scale` override the factors
for experiments, and `--low-camera` / `--default-camera` choose the player
camera height. Experiments are not shipped defaults.

## Environment variables

A regular launch uses built-in defaults. Only 33 `EO_*` environment variables
exist across the native workspace — strictly for paths, optional asset roots,
build metadata, and capture/test harnesses (every visual feature toggle uses a
CLI switch or the Settings menu).

To keep optional `EO_*` path overrides in one place, create `environment.json`
beside the app's `settings.json`. Use `%APPDATA%\Earth Online` on Windows and
`$XDG_CONFIG_HOME/earth-online` (or `~/.config/earth-online`) on macOS and
Linux. If `EO_UI_SETTINGS` points to another settings file, use its folder.

```json
{
  "EO_NATIVE_CACHE": "/path/to/earth-online-cache",
  "EO_PHOTOS_DIR": "/path/to/earth-online-photos"
}
```

Use JSON strings for values, including numbers. The desktop app reads the
file at startup in all modes. Shell variables take precedence over the
file, and command-line switches retain their existing precedence. Changes
take effect on the next launch. An absent file uses normal defaults.

### Core paths, build metadata & capture/test harnesses

| Variable | What |
| --- | --- |
| `EO_BUILD_COMMIT` | Compile-time commit hash (`eo-app/build.rs`), recorded in shot/photo manifests |
| `EO_REPO_ROOT` | The repository root, if it cannot be found from the working directory |
| `EO_LIVE_DATA` | `0`: every data table from the binary's built-in copy, as `--no-live-data` (eo-data `tables.rs`) |
| `EO_NATIVE_CACHE` | The cache folder (default `native/cache/`, inside the game's folder in a packaged build) |
| `EO_CC0_CACHE` | Optional separate cache directory for cooked CC0 texture sets |
| `EO_PHOTOS_DIR` | Where photo mode saves its pictures (default: `photos` in the application-data folder) |
| `EO_UI_SETTINGS` | Where the interface keeps its settings file (default: the user's application-data folder) |
| `EO_UI_FONT_DIR` | A font folder to use instead of the system font folder |
| `EO_CAPTURE_POSES` | Pose file for `--bench --capture` offscreen captures (used by Blender glazing bakes) |
| `EO_BENCH_POSES` | Pose file (`EO_CAPTURE_POSES` format, or a `--shots` file such as the critic cards, its shots' hour and weather not applied): each pose runs as a held-camera bench path `pose-<name>` (`--segments pose-a,pose-b` runs only those) |
| `EO_SIGNAL_CLOCK_S` | Deterministic signal-controller clock offset (seconds) for matched captures |
| `EO_BOAT_TRACE` | A CSV file the moored boats write to (`eo-app/src/boats.rs` `Trace`): each sea plan's numbers, every boat's place (shore distance, shore gain, cascade amplitudes, the drawn sea's significant height there), then every frame each boat within 150 m of the camera's heave, roll and pitch and the time spent posing the floating boats |
| `EO_UW_DEBUG` | The submerged camera draws one term instead of the frame: `1` the bed's caustic focus (grey, 0.4 x the factor, before blur), `2` the light's entries (r the sightline's sun, g its sky, b the bed's sun); unset or `0` the frame (eo-render `water.rs` `uw_debug`) |
| `EO_GROUND_SCALE` | Ground-plan scale factor override (also settable via `--ground-scale`; read by `eo-data` tests) |
| `EO_GOLDEN_GATE_SURFACES`, `EO_TEST_GOLDEN_GATE_LAMP_LAYOUT` | Golden Gate surface/lamp layout test harness overrides (`eo-landmarks/tests/bridges.rs`) |
| `EO_AUDIT_ALL_STREET_TILES`, `EO_AUDIT_ALL_TUNNEL_GROUND`, `EO_FARSHORE_TEST_CACHE` | Integration test harness toggles (`eo-player`, `eo-app`, `eo-farshore`, `eo-render`) |
| `EO_LOOK_DEBUG`, `EO_AO_DEBUG` | Radiance probe read-back term (`10..18`, decoded with `eo_look::probe::decode_level`) and raw linear raster channels `19..25` with `--light-samples` |
| `EO_VM_CACHE_IDLE_S` | macOS VM block cache idle eviction wait in seconds (default 10; `0` disables idle unmapping) |
| `EO_DEVLOGS`, `EO_DEVLOGS_FILTER` | DevLogs mode, as `--devlogs` and `--devlogs-filter`: `1`/`true`/`on`/`stderr` for stderr alone, any other value a log file path, `0`/`off` off |
| `EO_LUMEN_EVIDENCE` | Set to `1` before a still capture or before starting the managed `--play --devlogs` host. For a converged shot, `taa.lumen_evidence` reports card capture and traced GI for the saved frame, including cache updates and directional reuse where active. A match records a lookup. To check the final image, compare identical views with the selected lighting feature off. Start a fresh host without this setting for timing. |
| Fitted skin in diagnostic captures | With `EO_METAL_FRAME_TIMES=1`, a fitted draw and `--people-sss`, inspect `taa.portrait_skin`. True means the selected opaque skin passed the depth test before post-processing. False means no samples passed. A missing result or null visibility means no eligible query. Check the model and agent index against the uploaded pose. |
| `EO_METAL_FRAME_TIMES` | Set to `1` on macOS to time render-thread submissions. In `--bench`, each segment records `metal_submissions` and `rendering_at_path_end`. In `--play`, enable the performance log's `draws` tag to record delayed `metal_frame` rows. [Timing scope](#metal-frame-timing) |
| `EO_PERF_LOG`, `EO_PERF_TAGS`, `EO_PERF_HITCH_MS`, `EO_PERF_INTERVAL_MS` | The performance log, as `--perf-log` and its switches (the same values as `EO_DEVLOGS`); a command-line switch wins |
| `EO_PIPELINE_DUMP` | A folder that gets the MSL and the fixed state of every Metal pipeline built (diagnostic, `vendor/wgpu-hal/EARTH-ONLINE.md`). `EO_PIPELINE_DUMP_LABELS=a,b` keeps to those whose label has one of these in it. It slows start-up. Leave it unset for timing. |
| `EO_PIPELINE_THREADS` | How many worker threads build Metal pipelines at start-up (default 12, eo-render `pipeline_threads.rs`); `0` builds them where they are created, as `--no-pipeline-threads` |
| `EO_GPU_GATE_HOLD_SETTLE` | `1`/`true`: hold the `EO_GPU_GATE` lock across inter-segment bench streaming settles, as before; unset (default): release the gate between paths so CPU/streaming settles overlap and take the gate only for RT builds and measured drawing |
| `EO_GPU_LOCK_FILE` | Path to a POSIX `flock` readers-writer GPU turn lock (writer-priority via `<path>.turn` + `<path>`): `perf` benches take exclusive turns per path while `free` captures (`--shots`, `--capture-golden-gate-park`, `EO_CAPTURE_POSES`) and GPU tests take shared leases only around GPU drawing (`EO_GPU_GATE_RW=1` derives `<gate_dir>/.gpu-rw` from `EO_GPU_GATE`) |
| `EO_BENCH_IN_PROCESS_RETRY` | Bounded in-process single-segment retry count when external GPU contention spikes a bench segment (defaults to `1` when `EO_GPU_GATE` or `EO_GPU_LOCK_FILE` is active, `0` otherwise; `0` disables) |

### Global lighting, bounce & surface tuning (`eo_render::light_env`)

Optional global multipliers read once at startup (via shell environment or `environment.json`) that act uniformly across **all** light sources (sun, sky, street lamps, headlamps, taillights, shop windows, neon signs, garage luminaires, GTAO colour multi-bounce, and analytical ground/deck bounce) and all opaque floors and textures. When unset, `EO_LIGHT_ENV_ACTIVE` is `false` and every branch constant-folds out (`0.000 ms` GPU overhead, bit-identical default).

| Variable | Default | Range | What |
| --- | --- | --- | --- |
| `EO_LIGHT_LOCAL_GAIN` | `1.0` | `0.0..8.0` | Global intensity multiplier on all clustered local/practical lights (street lamps, cobra heads, headlamps, taillights, shop windows, neon, garage LEDs, far street-light lamp map, wet light streaks) |
| `EO_LIGHT_SUN_GAIN` | `1.0` | `0.0..4.0` | Global direct sunlight multiplier (key diffuse, key specular, primary sun contribution) |
| `EO_LIGHT_SKY_GAIN` | `1.0` | `0.0..4.0` | Global sky & hemisphere ambient diffuse fill multiplier (including covered-deck open-bay daylight fill) |
| `EO_LIGHT_EMISSIVE_GAIN` | `1.0` | `0.0..8.0` | Global multiplier on emissive practical surfaces (lamp lenses, lit windows, signage, lightboxes) |
| `EO_LIGHT_BOUNCE_GAIN` | `1.0` | `0.0..4.0` | Global indirect bounce rate across all lights (GTAO colour multi-bounce, ground-to-wall bounce, and analytical sky/deck bounce) |
| `EO_FLOOR_BOUNCE_GAIN` | `1.0` | `0.0..4.0` | Upward bounce rate off floors, streets, sidewalks, plazas, and concrete decks onto ceilings, soffits, undersides, vehicles, and lower walls (both daylight and local lights) |
| `EO_FLOOR_SPEC_GAIN` | `1.0` | `0.0..4.0` | Specular reflectance & sheen multiplier on horizontal floors, streets, sidewalks, plazas, and garage decks (`n.y > 0.65`) across all lights |
| `EO_FLOOR_ROUGH_SCALE` | `1.0` | `0.15..2.0` | Global texture roughness scale on horizontal floors, streets, sidewalks, plazas, and garage decks (`n.y > 0.65`) |
| `EO_SURFACE_ROUGH_SCALE` | `1.0` | `0.15..2.0` | Global texture roughness multiplier across all opaque surfaces (composes with `EO_FLOOR_ROUGH_SCALE` on horizontal floors) |
| `EO_SURFACE_SPEC_GAIN` | `1.0` | `0.0..4.0` | Global specular reflectance multiplier across all opaque surfaces (composes with `EO_FLOOR_SPEC_GAIN` on horizontal floors) |
| `EO_EXPOSURE_EV` | `0.0` | `-4.0..+4.0` | Global camera exposure offset in EV stops (day & night, preserves `f(0) = 0`) |

The [optional assets](#optional-assets) are read from `external/` at the
repository root; the variables below point a set or optional dataset at another folder.

### Optional asset folders & datasets

Each set is read from its folder under `external/` (the repository is found
as [Where the data comes from](#where-the-data-comes-from) describes) unless
its variable names another folder; an empty variable counts as unset. When
the folder does not hold a copy that matches the set's manifest, that
feature is turned off, the log says so in one line, and the game runs
without it. `--no-external` stops the game reading `external/`, so only the
variables count.

| Variable | Default folder | What it holds | Read by |
| --- | --- | --- | --- |
| `EO_PEOPLE_ROOT` | `external/people` | Rocketbox avatars | The game |
| `EO_PEOPLE_MOTIONS_ROOT` | `external/people-motions` | Rocketbox motion clips | The game |
| `EO_PEOPLE_STYLES_ROOT` | `external/people-styles` | 100STYLE walking styles | The game |
| `EO_CC0_ROOT` | `external/cc0` | Scanned CC0 texture sets (Poly Haven, ambientCG) | The game, `tools/fetch-cc0.mjs` |
| `EO_AUDIO_ROOT` | `external/audio` | Sound clips | The game |
| `EO_RADIO_ROOT` | `external/radio` | Optional car radio tracks, installed with `python3 scripts/setup-assets.py --only radio` | Local and online play |
| `EO_SIGN_ART_ROOT` | `external/sign-art` | Official sign art and the sign font | The game, `tools/fetch-sign-art.mjs` |
| `EO_DEM_ROOT` | `external/dem` | Elevation tiles for the far shore | The game |
| `EO_HUMAN_DNA_ROOT` | `external/human-dna` | The digital-human pack's inputs and the pack built from them (`generated/`) | The game with `--player-dna`, `scripts/blender-humans` |
| `EO_SURVEY_ROOT` | none | Golden Gate survey set: NAIP 0.6 m aerial tiles, USGS 3DEP 1 m DEMs, NOAA CUDEM topobathy, scanned rocks and plants (`assets/survey-manifest.json`) | The game (`eo_farshore::survey`), `tools/survey-manifest.mjs` |
| `EO_PARCELS_DIR` | none | DataSF parcels and rear-yard survey tables, one folder per area | `--yard-detail`, `yard_survey`, `tools/fetch-parcels.py` |
| `EO_LIDAR_DIR` | `external/lidar` | USGS 3DEP lidar point clouds (`tools/fetch-lidar.py`) and optional area `trees.json` tables | `eo-hills` `cook -- trees`, `cook -- cells`, `yard_survey` |
| `EO_DEM1M_DIR` | `external/dem/1m` | USGS 3DEP 1 m DEM tiles | `eo-hills` `cook -- relief` / `decks` |
| `EO_AERIAL_DIR` | none | Aerial imagery | `roof_survey`, `yard_survey`, `tools/fetch-aerial.mjs` |
| `EO_HILLS_TREES` | `<cache>/hills/trees-v1.bin` | Lidar hill-park trees file override | The game (`--no-lidar-trees`) |
| `EO_PARK_TREES` | `public/data/sf/sf-park-trees.bin.gz` | Measured canopy file override | The game (`--measured-canopy`) |
| `EO_VEG_CELLS_LIDAR` | `<cache>/hills/veg-cells-lidar-v1.json` | The lidar's vegetation per 100 m cell, a file to read instead of the cooked one (vegetation V0) | eo-data `veg_cells::lidar_path`, the `veg_cells` example (not the game) |
| `EO_ATTACH_OUT` | none | A folder for the arbor2 attachment census's tables (`arbor2-attachment.md`, `.json`; vegetation V0) | The eo-props test `arbor_attach::tests::arbor2_attachment_census_reports` (not the game) |
| `EO_SURVEYED_JUNCTION` | none | Local surveyed junction pavement file for offline testing | The game (`--no-surveyed-junction`) |
| `EO_TRAFFIC_MODEL_FOOTPRINTS` | none | Traffic Lab vehicle scale report for measured vehicle footprints | Local play and `eo-server` (`--no-traffic-model-footprints`) |

The street people need all three people sets (`people`, `people-motions`,
`people-styles`). With any of them missing, or with `--no-rocketbox` or
`--no-rocketbox-motions`, there are no people on the streets: there is no
other motion set to fall back on.

The fetch tools in `tools/` need either a folder argument (`--root <folder>`;
`fetch-aerial.mjs` takes it as its first argument) or their variable; they
have no default folder. Inside the repository the only folder they accept
is `external/<set>` (`external/aerial` for the imagery).

## Where the data comes from

The program finds the repository by walking up from the working directory
(and from the executable's folder) to the first folder that holds
`public/data/sf/sf-city.json.gz`. Set `EO_REPO_ROOT` to override that.

It reads, all tracked in the repository:

| File | What | Source and licence |
| --- | --- | --- |
| `public/data/sf/sf-city.json.gz` | Streets, footprints, signals, shoreline and city boundary | OpenStreetMap (ODbL 1.0) and DataSF (PDDL 1.0); every source, URL and digest is in the file's `meta.sources` |
| `public/data/sf/sf-footprints.json.gz` | Citywide building footprints and heights | DataSF Building Footprints (PDDL 1.0) |
| `public/data/sf/sf-footprint-supplement.json` | Footprint records keyed to the hand-built buildings | DataSF footprints and assessor roll (PDDL 1.0) |
| `public/data/sf/sf-elevation.bin.gz` | Ground and seabed on an 8 m grid | USGS 3DEP and NOAA NCEI CUDEM (public domain) |
| `public/data/sf/sf-land-cover.bin.gz` | Land-cover classes for unmapped open ground | ESA WorldCover 2021 (CC BY 4.0) |
| `public/data/sf/sf-lots-parks.json.gz` | Car parks, green areas, inland water | OpenStreetMap (ODbL 1.0) |
| `public/data/sf/sf-map-citywide.json.gz` | Map cartography, piers, place names | OpenStreetMap (ODbL 1.0), DataSF (PDDL 1.0), USGS (public domain) |
| `public/data/sf/sf-storm-drains.json.gz` | Storm drains in the gutters | DataSF (PDDL 1.0) |
| `public/data/sf/sf-tree-sizes.json.gz`, `sf-tree-allometry.json` | Street trees' trunk diameters, species, plots and planting dates (`--tree-sizes`, `--tree-species`); the Urban Tree Database equations that size them, the cited overrides (`--allometry-fix`) and the young-tree rule (`--young-trees`) | DataSF tkzw-k3nq (PDDL 1.0); USDA Forest Service RDS-2016-0005 (U.S. Government work, citation requested); the overrides' published sizes (SelecTree, UF/IFAS, NC State Extension: facts, cited per field) |
| `native/eo-props/data/sf-tree-species-v1.json` | The SF street-tree species table: every raw list species name to a row with its archetype, street form and cited traits (`--species-table`, `--allometry-fix`) | Built by `scripts/world-data/build-sf-tree-species.py` from the DataSF list's names (PDDL 1.0), the DataSF SF Plant Finder (vmnk-skih, PDDL 1.0; its export's digest pinned) and cited botanical facts (sources per field; NOTICE beside it) |
| `public/data/sf/sf-street-survey.json.gz` | Kerbside parking regulations and meters, mid-block signals (`--survey-parking`, `--midblock-crossings`) | DataSF / SFMTA (PDDL 1.0) |
| `public/data/sf/sf-lots-parks.json.gz`, `sf-lot-survey.json.gz` | The open-air car parks' outlines and driveway mouths, and their stall layouts measured from OSM's mapped stalls (`--lot-surface`) | OpenStreetMap (ODbL 1.0) |
| `public/data/sf/sf-garages.json.gz` | The city's parking garages among the buildings (kind, footprint centroid, entrances, SFMTA capacity) and their surveyed floor-to-floor (`--garage-structures`; the map's garage marks, `--no-map-pois`) | OpenStreetMap (ODbL 1.0), DataSF / SFMTA (PDDL 1.0) |
| `public/data/sf/sf-parcel-fronts-v1.bin.gz` | Every active lot's outline on the plan and its open runs (street, alley or park property lines), for the street-to-house frontage; built by `eo-kit/examples/frontage_survey.rs parcels` (NOTICE beside it) | DataSF acdm-wktn (PDDL 1.0); road distances from OpenStreetMap (ODbL 1.0) |
| `public/data/sf/sf-frontage-areas-v1.json.gz` | The historic districts (period, status, the dataset's description) and the areas of the documents that state frontage traits, each trait quoted with its page (`scripts/world-data/sources/sf-frontage-area-traits.json`); built by `eo-kit/examples/frontage_survey.rs areas` (NOTICE beside it) | DataSF 63x5-g3m4 (public domain) and j2bu-swwd (PDDL 1.0); SF Planning documents, quoted |
| `public/data/sf/sf-frontage-survey-v1.bin.gz` | Each kit building's street front, every metre: the setback to its lot's property line, the yard over the walk at the line, the facade foot and yard profile over the walk (USGS 1 m DEM differences), the setback's ground class, and a held code where a value is not measured; built by `eo-kit/examples/frontage_survey.rs survey` (NOTICE beside it) | USGS 3DEP 1 m DEM (public domain); DataSF acdm-wktn (PDDL 1.0); OpenStreetMap (ODbL 1.0); ESA WorldCover 2021 (CC BY 4.0) |
| `public/data/sf/sf-bikeways.json.gz` | Each street segment's bike facility: class, direction, buffer, barrier, green paint (`--bikeways`) | DataSF / SFMTA (PDDL 1.0) |
| `public/data/sf/sf-pavement.json.gz` | Each street segment's pavement condition and last resurfacing (`--pavement-age`, `--road-wear`) | DataSF / SF Public Works (PDDL 1.0) |
| `native/eo-landmarks/data/sf-rail-lines.json` | The line each running rail way of the city file carries (BART, Muni Metro, streetcar, cable car, Caltrain), from the OSM route relations that hold it or the line's ways it joins; the map's rail lines (`--no-map-rail-lines`; NOTICE beside it) | OpenStreetMap (ODbL 1.0), built by `scripts/world-data/build-sf-rail-lines.py` |
| `native/eo-landmarks/data/sf-rail-tunnels.json` | The city file's rail ways that run underground, which the corridor's street rails leave out (`--no-rail-tunnel-filter`; the map's tunnel ways with `--subway`, `--no-map-pois`; NOTICE beside it) | OpenStreetMap (ODbL 1.0), built by `scripts/world-data/build-sf-rail-tunnels.py` |
| `native/eo-landmarks/data/sf-subway.json`, `sf-subway-dimensions.json` | The underground stations' plan from OSM indoor mapping (Embarcadero: concourse, Muni Metro and BART platforms, stairs, escalators, fare gates, street entrances, tracks; NOTICE beside it) and the cited dimensions the station build reads (BART Facilities Standards R3.0, BART System Facts, 2010 ADA Standards, SFMTA; each value names its source or says INFERRED and why) | OpenStreetMap (ODbL 1.0), built by `scripts/world-data/build-sf-subway.py`; the cited documents |
| `public/data/sf/building-metadata/` | Ground-floor shop categories | DataSF (PDDL 1.0), OpenStreetMap (ODbL 1.0), SF Planning (CC0 1.0); inputs in each `index.json` |
| `native/assets/roof-colours-v1.bin.gz`, `ground-green-v1.bin.gz` | Measured roof colours and vegetation shares | Derived from USDA NAIP aerial imagery (public domain) |
| `native/assets/sf-decks-v1.json` | The roof decks the bare-earth survey keeps as ground (Moscone Center South's) and the 8 m grid's cells over them with their heights brought down to the streets' grade, applied as `ElevationGrid::load` reads the grid (eo-data `decks`; `--no-deck-ground`; part of the ground caches' key) | Cooked from the USGS 3DEP 1 m DEM (public domain; `external/dem/1m`, digests in its `PROVENANCE.json`) and the city's carriageways (OpenStreetMap, ODbL) by `cook -- decks`, the decks listed by hand in `eo-hills/examples/cook/decks.rs` `DECKS` |
| `native/assets/sf-lithology-v1.json.gz` | Bedrock by mapped geologic unit (chert, sandstone, serpentinite, greenstone, surficial deposits), for the hill rock (eo-data `lithology`; `--no-city-lithology`) | Derived from the USGS geologic map databases MF-2337, OF 98-354 and MF-2342 (public domain) by `scripts/world-data/build-sf-lithology.py`; record in `sf-lithology-v1.NOTICE.txt` beside it |
| `scripts/world-data/sources/california-street-standards.json` | The cited street-standards table | California manuals; see [Docs/CALIFORNIA-STREET-STANDARDS.md](../Docs/CALIFORNIA-STREET-STANDARDS.md) |
| `public/assets/` | Hand-built building exteriors, vehicles, a few street props, texture atlases | Each with a provenance file beside it |

It also reads, when present, what the hill builder (`eo-hills`,
[terrain and planting references](../Docs/HILLS-PLAN.md)) cooked into the cache folder:

| File | What | Source and licence |
| --- | --- | --- |
| `<cache>/hills/relief-v1.bin` | The 1 m DEM's relief at the terrain patches' 2 m vertices, per 64 m block (eo-render `terrain_detail.rs` `cooked`; `--no-city-relief`): the renderer draws a 2 m relief patch over each block with at least 0.5 m of it, at most a fifth under footprints and at least half open ground or mapped greens | Cooked from the six USGS 3DEP 1 m tiles (`EO_DEM1M_DIR`, default `external/dem/1m`, public domain; digests in its `PROVENANCE.json`) by `cook -- relief` |
| `<cache>/hills/planting-v1.bin` | The planting rules' NAIP class counts (canopy, low, bare, lush, soil, warm, green) per 2 m texel over the city's greens and open land (eo-app `props/vegetation.rs`; `--no-city-planting`): outside the survey's image the round-3 planting reads them, and a park whose image is cured or bare open ground is unmown grassland | Cooked from the citywide NAIP RGB tiles by `cook -- planting` with the rules' own per-pixel classes; city calibrations in its header |
| `<cache>/hills/trees-v1.bin` | The hill parks' trees as the lidar measured them: each crown's position (its centroid), height over the ground at the trunk and crown radius, with the parks' green rings the lidar covers (eo-app `props/lidar_trees.rs`; `--no-lidar-trees`): inside the rings these trees replace the greens' park-tree lattice in the near tier and the distant cards | Cooked from the USGS 3DEP lidar CA_SanFrancisco_B23 (public domain; the Entwine copy on the AWS Open Data bucket `usgs-lidar-public`, fetched to octree depth 8 by `tools/fetch-lidar.py` into `EO_LIDAR_DIR`, default `external/lidar`, every file's digest in its area's `PROVENANCE.json`) by `cook -- trees`; the header records each area's files, digests, point density and the trees' statistics, and the agreement with the planting map's aerial canopy |
| `<cache>/hills/aerial-macro-v1.bin` | The open ground's colour at 2 m (BC7 sRGB with its mips), drawn as the terrain's base colour (eo-render `aerial_ground.rs`; `--no-aerial-ground`) | Cooked from USDA NAIP 0.3 m RGB and 0.6 m CIR tiles (public domain), every tile checked against its manifest digest; the header records the inputs, the class rules and palette, and the NAIP credit |
| `<cache>/hills/veg-cells-lidar-v1.json` | Not read by the game (vegetation V0, structural tools): the lidar's canopy per 100 m cell of the surveyed plan, the `lidar` layer of eo-data `veg_cells` (cover over the observed 1 m cells, canopy height p50 / p95 / max over the vegetation cells, segmented crowns, the share inside the mapped greens), read by `veg_cells::lidar` and the `veg_cells` example (`EO_VEG_CELLS_LIDAR`); without it the layer is pending | Cooked from the USGS 3DEP lidar CA_SanFrancisco_B23 (public domain; the same areas, files and vegetation rule as `trees-v1.bin`) by `cook -- cells`; the file records each area's provenance and files' digests, the city files it read and the method |

```sh
EO_AERIAL_DIR=<NAIP folder from native/tools/fetch-aerial.mjs> \
  cargo run --release -p eo-hills --example cook -- macro [--preview out.png]
```

The cook classifies each 2 m texel softly as lawn, cured grass, bare soil,
paving, scrub or tree canopy (the near-infrared vigour, brightness, hue,
slope and the mapped greens and paths) and gives each class the renderer's
own tone (the lawn's at the measured turf luminance, the meadow's cured
blades' hue, ground2.rs's scrub and grove, terrain_detail.rs's soils), with
the photograph's pattern within the class kept. Without the file the
terrain draws as before.

```sh
python3 -I tools/fetch-lidar.py --all       # into external/lidar/<area>/ (EO_LIDAR_DIR), about 1.1 GB
cargo run --release -p eo-hills --example cook -- trees [--preview <dir>]
```

The tree cook finds every crown the lidar shows in the hill parks (the
returns the beam went on through as leaves, crowns grown down from each
top) and writes its position, height and crown radius into
`<cache>/hills/trees-v1.bin`; the game draws them in the parks' place of the
greens' tree lattice (`--no-lidar-trees`). Without the file the lattice
plants every park as before.

```sh
cargo run --release -p eo-hills --example cook -- cells [--area <name> ...] [--out <file>]
cargo run --release -p eo-data --example veg_cells -- --out <dir> [--lidar <file>]
```

(Vegetation V0, structural tools; nothing in the game reads them.) The
cells cook measures the same lidar per 100 m cell of the surveyed plan:
canopy cover (the 1 m vegetation cells over the observed ones), canopy
height p50 / p95 / max and the segmented crowns, into
`<cache>/hills/veg-cells-lidar-v1.json` (eo-data `veg_cells`, about 10 s for
the nine areas). The `veg_cells` example writes the layers read from the
repository (the street-tree list's stems and heights, WorldCover's tree
share, the Golden Gate Park crowns' cover and heights over the park's
outline) and a table of every cell the lidar saw whole, each layer side by
side, with each layer's agreement with the lidar (medians, the cells within
a reporting band) printed and written under it.

Each data file has a `*.NOTICE.txt` beside it with its source, retrieval,
digest and required attribution. Models and textures under `public/assets/`
are checked against the SHA-256 digest in their provenance file before they
are used; a file that does not match is refused.

## Optional assets

Some content is too large to keep in Git (about 2 GB in all), or its source
asks that it be fetched from the source. It is never committed. One command,
run from the repository root, downloads all of it into `external/` there, a
git-ignored folder with one subfolder per set, and the game reads it from
that folder:

```sh
python3 scripts/setup-assets.py                    # every set
python3 scripts/setup-assets.py --only people,dem  # some sets
python3 scripts/setup-assets.py --dry-run          # what is missing; no request is made
```

Each set has a manifest in `native/assets/` (or `eo-props/data/`) that pins
every file by source, size and SHA-256. The script fetches exactly those
files and checks each one before it is renamed into place; a file already
present with the right digest is skipped and an interrupted download
resumes, so running it again is cheap. It uses only the Python 3 standard
library, sends requests one at a time only to the hosts the manifests name
(and the download servers those hosts redirect to), with a generic
User-Agent and nothing about the user, extracts each archive into its own
new temporary folder, and never executes anything it downloads. The game
checks every file again: a folder that does not match its manifest is
ignored as a whole, and the log says why. The program runs without any of
it and draws a simpler stand-in where it is missing.

| Content | Folder | Source | Manifest |
| --- | --- | --- | --- |
| Rocketbox people | `external/people` | The GLB repackaging of the Microsoft Rocketbox Avatar Library (MIT) | `assets/people-manifest.json` |
| Rocketbox motion clips | `external/people-motions` | The Rocketbox in-place clips in GLB (MIT) | `assets/rocketbox-motions-manifest.json` |
| 100STYLE walking styles | `external/people-styles` | The 100STYLE dataset in GLB (CC BY 4.0) | `assets/100style-manifest.json` |
| Scanned surface sets | `external/cc0` | Poly Haven and ambientCG (CC0) | `assets/cc0-manifest.json` |
| Sound clips | `external/audio` | FSD50K and SFX Kit clips (CC0 and CC BY); credits in `assets/AUDIO-CREDITS.md` | `assets/audio-manifest.json` |
| Sign art and sign font | `external/sign-art` | FHWA, Caltrans, Overpass | `eo-props/data/sign-art-manifest.json` |
| Far-shore elevation | `external/dem` | USGS 3DEP 1 arc-second tiles (public domain) | `assets/dem-manifest.json` |
| Digital-human inputs (`--player-dna`) | `external/human-dna` | MakeHuman Community asset packs (CC0) and the Lee Perry-Smith head scan (CC BY 3.0); `scripts/blender-humans/build_all.py` builds `generated/` from them in Blender | `assets/human-dna-manifest.json` |
| Aerial imagery (not part of the setup) | `EO_AERIAL_DIR` | `node native/tools/fetch-aerial.mjs <folder>` (USDA NAIP, public domain); only the roof and yard survey tools read it | written beside the imagery |
| Hill park lidar (not part of the setup) | `external/lidar` (`EO_LIDAR_DIR`) | `python3 -I native/tools/fetch-lidar.py --all` (USGS 3DEP CA_SanFrancisco_B23, public domain, the Entwine copy on AWS Open Data; about 1.1 GB at octree depth 8); read by the hill builder's `cook -- trees` (and residential `trees.json` by `--yard-lidar-trees`) | `PROVENANCE.json` in each area's folder |
| Parcels and yards (not part of the setup) | `EO_PARCELS_DIR` | `python3 -I native/tools/fetch-parcels.py --root <folder> --name <area> --lat .. --lon .. --half ..` (DataSF Parcels - Active and Retired, `acdm-wktn`, PDDL 1.0: the active parcels meeting the area's box, one SODA request; a manifest with the query, URL, date and sha-256), then with `EO_PARCELS_DIR`, `EO_LIDAR_DIR` and `EO_AERIAL_DIR`: `cargo run --release -p eo-kit --example yard_survey -- <area>`; read by `--yard-detail` | `$EO_PARCELS_DIR/<area>/` |

The Node scripts in `tools/` are how the manifests were made:
`fetch-cc0.mjs` and `fetch-sign-art.mjs` fetch their sets and rewrite
their manifests, and `write-people-manifest.mjs` and
`write-motion-manifests.mjs` regenerate the people and motion manifests
from a local copy. Without Node, `fetch_cc0.py` and `survey_manifest.py`
write the same bytes (`--offline` makes no request; `--record <file>` adds
sets already downloaded from that download's record, every file checked on
disk). Inside the repository they download only into
`external/<set>` (the manifests they rewrite are tracked files in `assets/`
and `eo-props/data/`); they send nothing about the user in their requests
and never execute what they download.

Without all three people and motion sets there are no street people.
Without the sound clips the game is silent; without the scanned sets, sign
art or far-shore tiles, those surfaces, faces and the distant relief fall
back to simpler drawings or are left out. Each set's variable (see
[Environment variables](#environment-variables)) points it at another
folder, and `--no-external` turns the `external/` folders off.

Some street-prop models and two vehicle bodies are kept outside the
repository because they cannot be redistributed; without them the game
draws grey boxes for those props (procedural models of them with
`--stand-ins`) and other vehicles in traffic.

The source binaries of the asset pipelines (Blender scenes, vehicle
sources) are a separate, optional store; the game never reads
them. See [Docs/ASSET-STORE.md](../Docs/ASSET-STORE.md).

## Shared NPC destinations

Run `./target/release/eo-app --play --embarcadero` from `native/` to visit the station.
Local play, free camera and captures use the shared population by default. A plain benchmark keeps its reference settings. Add `--play-look` to measure gameplay or `--no-npc-daily` to compare with the previous population.
Street destinations come from the open places, stops and paths in the loaded map.
Online street walkers and traffic belong to the server. Venue visitors follow the displayed server ticks on each client. Their interactions and positions are local to that view. Vehicle takeover remains a local play feature.

A model by itself supplies no safe route through a door or between floors.

For a new location, use `eo_sim::activities::Site` with a stable asset key.
Register supported foot positions in world metres with `point([x, y, z])`.
Connect them with `path` for two-way access, `walk` for one-way access or
`conveyor` for moving steps. Give destinations an `action`, facing, duration
and opening hours. Add one `start` per visitor in stable order. Call
`site.passing_space(clear)` with a floor and obstacle check to allow passing
on wide links. Visitors can retreat along two-way paths when blocked.
Publish the
provider's sites together with `walk_map.activities.publish(provider, sites)`.
Publishing an empty set unloads that provider. Keep the same keys and start
order across tile changes so a passing pedestrian keeps their identity.
The station example lives in `eo-app/src/subway_life/destinations.rs`.
For seats on moving vehicles, supply the current transform under the same
seat key each frame, as in [riders.rs](eo-app/src/trains/riders.rs).

### Optional local NPC planning

Start a local [Qwen3 server](tools/README_NPC_VOICE.md) with the cached model.
Run these commands in separate terminals from `native/`.

```sh
bash tools/run_npc_llm.sh --ctx 16384 --parallel 4
```

```sh
./target/release/eo-app --play --npc-llm-mind
```

Use `EO_NPC_LLM_URL` to select another loopback chat endpoint. The default
is `http://127.0.0.1:8088/v1/chat/completions`. Add `--npc-voice` for
speech and set `EO_NPC_TTS_USE_UV=1` to use the optional MLX worker via uv.
The voice worker rewrites ordinary lines only when `EO_NPC_LLM_URL` is set.
A line written by the planner goes straight to speech.

Planning is off by default, including with `--npc-living`. The switch enables
`--npc-behavior`. Use `--no-npc-llm-mind` to turn planning off at launch.
`--no-npc-behavior` also disables planning. Residents keep moving while
the model replies. The simulation checks the trip, listener, open doors
and footpaths before applying a suggestion. Work and school trips stay on
schedule. An unavailable model leaves the regular routines in control.

After launch, use `earth_features` and `earth_apply` at city or world scope.
`npc/planning.residents` limits concurrent requests to 0–4 (default 4).
Set it to zero to cancel pending suggestions and pause planning.
`npc/planning.interval_s` sets the minimum wait between a reply and that
resident's next request to 5–120 seconds (default 10). The `npc_planning`
status reports requests, replies, errors, rejected decisions, detours,
spoken lines and the latest request time in milliseconds.

## Generated people

From `native/`, run `./target/release/eo-app --play --human-generator`.

Add `--human-body` to vary the build around the common rig. The torso and
sleeves share the shoulder seam, and the leg profiles join at the seat.
`--human-training` selects the same proportions in a fitted short-sleeve
shirt, leggings and trainers. These switches leave the simulation,
identity seed and default look unchanged. Each mode caches its own models.
The same switch works in `--play-look` captures. Online, clients use the
server's player model choices and derive clothing from each player's ID.
Use the same seed on each client for the same outfits.

The player starts as Rowan in a flight jacket. Add `--player-dna 4` to
pick another generated body by index, or change the seed to change the
wardrobe and crowd. The original figures are made in
[`eo-agents/src/humans.rs`](eo-agents/src/humans.rs) without loading a
character pack. The cook makes up to 24 bodies, each with four levels of
detail and a common 55-joint rig. The game caches the library independently
of the seed. The generator has walk, idle, talk and phone loops and uses
the shared vehicle and cycling pose code. The game shades each outfit
in the bind pose and animates the eyes, brows and lower lip in the draw
shader.

Rowan uses an original generated complexion. Freckles, fine lines and
stubble are mapped in the rest pose, with brows, eyelids, nostrils and
lips articulated separately. The 1024 px [skin map](../public/assets/characters/rowan/skin.png)
is [hash-checked](../public/assets/characters/rowan/skin.provenance.json).
The game samples four overlapping tiles for nearby faces. Both Blender
and the GLB embed the full map. Rebuilding the map itself requires the
original 1199 × 1312 colour plate with the recorded source digest. From
`native/`, use `cargo run --release -p eo-agents --example rowan_skin -- PATH_TO_PLATE`.
Building the character only requires the shipped texture.

To make a separate editable example with Blender 5.3, run these commands
from `native/`. The local outputs belong under `bench-out/`.

```sh
mkdir -p bench-out/humans/rowan
cargo run --release -p eo-agents --example original_human -- bench-out/humans/rowan/source.json
blender --background --factory-startup --python-exit-code 1 --python ../scripts/blender-humans/original.py -- bench-out/humans/rowan
```

The `original_human` exporter takes a zero-based cast index after the
JSON path. You can override the face, body, outfit and hairstyle
independently. Face, body and outfit use slots 0 through 23. Choose
two odd or two even slots for a face and body that share a skeleton.
Hairstyles use the `npc/portrait.hair` names. This example puts face
3 on body 5 with the third outfit and a ponytail.

```sh
mkdir -p bench-out/humans/variant
cargo run --release -p eo-agents --example original_human -- bench-out/humans/variant/source.json 3 --face 3 --body 5 --outfit 2 --hair ponytail --human-sculpt --human-closeup
```

Open `Rowan.blend`. The selected mesh has shape keys under Object Data
Properties for the face, hair and build. The 58 sliders start at zero.
The 11 body controls adjust waist, chest, shoulders, upper back, arm and
leg build, hip width, seat, calves, lean muscle and body fat. The fitted
street outfit is the default for the exporter. To see the same character
in training gear from the front, side and rear, use a separate folder.
The last command renders a four-second turntable into `turn/`.

```sh
mkdir -p bench-out/humans/training
cargo run --release -p eo-agents --example original_human -- bench-out/humans/training/source.json --training
blender -b --factory-startup --python-exit-code 1 -P ../scripts/blender-humans/original.py -- bench-out/humans/training --training --body-only
blender -b bench-out/humans/training/Rowan.blend --python-exit-code 1 -P ../scripts/blender-humans/original_turntable.py -a
```

The Rust flag selects the mesh and the Blender flag selects the matching
fabric palette. Passing `original.py ... --body-only` skips the facial portraits and keeps the
full rig, GLB and body previews.

For a continuous close-up face with a separate head UV set and four
8192 × 8192 skin maps, export the same training outfit with the following
options. This offline step uses Blender's Python and a C11 compiler named
`cc`. The shared `atlas/` folder is next to the outfit folder. Its cache
key covers the bind geometry and UVs, the original pigment plate and both
baker sources. Passing `original.py ... --no-skin-atlas-cache` rebuilds the maps.

```sh
D=bench-out/humans/training
mkdir -p "$D"
cargo run --release -p eo-agents --example original_human -- "$D/source.json" --training --human-sculpt --human-closeup --motion "$D/motion.json"
blender -b --factory-startup --python-exit-code 1 -P ../scripts/blender-humans/original.py -- "$D" --training --skin-atlas --scene-only
blender -b --factory-startup --python-exit-code 1 -P ../scripts/blender-humans/verify_original.py -- "$D"
EO_ROWAN_ROOT="$PWD/bench-out/humans" ./target/release/eo-app --human-generator 42 --human-training --human-sculpt --human-closeup
```

The generator fits close-up lids, brows, nostrils and lips to each available
head in the cast (up to 24). For an additional portrait, put the two-digit
model index under the outfit and pass its numeric value after the JSON path.
For example, with the preceding training export in place, use

```sh
D=bench-out/humans/training/05
mkdir -p "$D"
cargo run --release -p eo-agents --example original_human -- "$D/source.json" 5 --training --human-sculpt --human-closeup --motion "$D/motion.json"
blender -b --factory-startup --python-exit-code 1 -P ../scripts/blender-humans/original.py -- "$D" --training --skin-atlas --scene-only
blender -b --factory-startup --python-exit-code 1 -P ../scripts/blender-humans/verify_original.py -- "$D"
```

Keep `source.appearance.json` beside `source.json`. The palette contains the
mesh digest. Blender rejects mismatched pairs. Each additional portrait
uses its own `atlas/` inside its export directory. A change to the face
topology requires regenerating the corresponding optional skin files.

The GLB embeds sRGB albedo, tangent normals and linear roughness on the
second UV set. The scene also packs a 16-bit height map. Use it in place
of the normal for displacement, with mid-level 0.5 and scale 0.00024 m.
The game reads `training/Rowan.eoskin` from `EO_ROWAN_ROOT` for the nearest
player mesh and, when present, `training/05/Rowan.eoskin` for model 5.
Each supplied portrait uses 64 tiles with 248 useful pixels per edge and
four pixels of padding on each side. To build the other outfit, use a sibling
`street` directory, omit both `original_human`/`original.py` training flags (`... --training`) and run the game with
`--human-body` in place of `--human-training`. The two files bind to
different triangle orders. Without a supplied tile set the renderer uses
the character’s own skin tint and shared relief. Passing `original.py ... --no-skin-atlas` disables the Blender bake and
`--no-human-closeup` restores the prior sculpt in the game.

To check the skinning at physical scale, add
`original_human ... --motion bench-out/humans/training/motion.json` to the Rust example
above. The first command below renders a relaxed turn and close views
with one diffuse material, a white area light and no compositing or
denoising. Pass `original_sculpt.py ... --bind` after the output folder for the unposed body.
The action scene uses the exported joint pivots and the game's stride.
It adds a planted hip hinge, a transition onto a seat and a hand closing
around a 44 mm handle. The check measures shoe drift, joint continuity
and fingertip contact on the evaluated rig. The final command keeps the
animated camera and renders the nine-second clip as grey PNG frames.

```sh
D=bench-out/humans/training
S=../scripts/blender-humans
blender -b "$D/Rowan.blend" --python-exit-code 1 -P "$S/original_sculpt.py" -- "$D/clay"
blender -b "$D/Rowan.blend" --python-exit-code 1 -P "$S/original_action.py"
blender -b "$D/Rowan-action.blend" --python-exit-code 1 -P "$S/verify_action.py"
blender -b "$D/Rowan-action.blend" --python-exit-code 1 -P "$S/original_sculpt.py" -- "$D/poses" --poses
blender -b "$D/Rowan-action.blend" --python-exit-code 1 -P "$S/original_sculpt.py" -- "$D/take" --take
blender -b "$D/take/Rowan-clay.blend" -a
```

Mix left and right controls independently. For example, combine Smile.L,
Dimple.L and Cheek lift.L with a small Squint.L for a one-sided smile.
The build renders three examples in `expressions.png` and three body and
clothing variations in `variations.png`. In the Shader Editor, choose
`Hair` to set the root color, tips and tip strength, or choose `Top` and
`Bottom` for the cloth colors and palette mix. Enable overlays, select
the armature and enter Pose Mode for the hands, feet, face and spine.
Each hand and foot target has an `IK` property from zero for forward
kinematics to one for inverse kinematics.

Check the rig and the exported mesh, then make a separate animated
`Rowan-motion.blend` with a four-second facial performance. Append
`-a` to the second command to render the 96 frames. The third command
checks the loop, stance and independent finger controls without rendering.
The last command saves a separate three-quarter portrait scene and PNG.

```sh
blender -b --factory-startup --python-exit-code 1 -P ../scripts/blender-humans/verify_original.py -- bench-out/humans/rowan
blender -b bench-out/humans/rowan/Rowan.blend --python-exit-code 1 -P ../scripts/blender-humans/original_motion.py
blender -b bench-out/humans/rowan/Rowan-motion.blend --python-exit-code 1 -P ../scripts/blender-humans/verify_performance.py
blender -b bench-out/humans/rowan/Rowan.blend --python-exit-code 1 -P ../scripts/blender-humans/original_portrait.py
```

`Rowan.glb` exports the skinned mesh at rest with morph targets and
vertex colors. Append `original.py ... --glb-only` after the output folder in the
`original.py` command to skip the scene and renders. The studio lights,
hair curves, shader nodes and IK handles remain in Blender. The game
builds its own levels of detail from the same mesh source. The authoring
pass refines the cut, eyes and lip contours for close-ups. Blender edits
and glTF morph sliders are separate from play.

The 24-bit outfit code reserves separate ranges for residents, passers-by,
drivers, distant traffic, players, park visitors and station commuters.
Within each population the first 262,144 sequential IDs in each of eight
regions have distinct codes. Larger IDs are hashed and can repeat. People
can share a garment, and nearby colours can look alike.

## Demo characters

From `native/`, with the test demo in the sibling `test` directory:

```sh
export EO_TEST_CHARACTERS_ROOT=../../test/ar_rifle_demo/public
./target/release/eo-app --list-test-clips
./target/release/eo-app --play --test-character tripo --car-door-animation
./target/release/eo-app --play --test-character civilian-m-01-player --test-clip car-enter
```

The five main demo avatars each have 110 clips. The motorcycle rider and
passenger use the demo's original rigs and its 15-clip rider pack. In local
play the avatars follow the existing controller. The main rigs use
directional walking and jogging, sprinting, crouching, falling, landing,
seated driving, steering and looking back. The motorcycle rigs use their
idle, walk and run on foot.

With `--car-door-animation`, press F beside the stopped sedan's driver
door to enter, and press F again when stopped to exit. The driver and door
share the authored timing. Controls return after the door closes. Leave
room to stand beside the driver door. Where the animated entry or exit
cannot start (away from the driver door, the car moving, on a lift ride),
F enters or leaves the car at once as without the switch. Photo mode holds
it as it holds the rest of play. Both switches are local play only:
`--connect` takes neither, and the network sends no avatar or door state.

`--test-clip` plays any clip from the chosen avatar's catalogue, including its
authored root motion. Motorcycle, helicopter, parachute and weapon-handling
poses are available through this preview.
For a fixed frame in an `EO_CAPTURE_POSES` capture, set `player.time` in
seconds along with `player.feet` and `player.yaw`.

Use `--play --bench --segments car_access --test-character tripo --car-door-animation`
to exercise both F presses in sequence. Add `--capture --out DIR` for
fixed-camera frames before entry, with the door open, and after exit.

With the street avatar, use `--play --bench --vehicle-entry --vehicle-occupants
--segments car_access,boat_board,boat_access,npc_driver --capture --out DIR`.
Use `fishing_board,fishing_helm,sail_helm` for the other cabin layouts.
`keyboard_drive` replays a 100 km/h left-right correction, angled impact
and braking into reverse. It supports `--record-physics` and `--replay-physics`.
Three additional native captures use the normal character controller and driver feed.
`van_kerb` places a delivery van alongside a measured curb and opens and closes its driver door.
`fishing_dock` starts on a mapped floating dock, boards at a reachable ladder and walks the deck route from the Blender export to the helm.
`npc_turn` follows one persistent resident through a moving turn and checks the road-wheel angle, distance and change in the driver's hand pose.
Run with `--play --bench --segments van_kerb,fishing_dock,npc_turn --vehicle-entry --vehicle-occupants --boat-interiors --capture`.

For a matched driver-cost measurement, enable `--vehicle-occupants` and run
`--segments cabins_empty,cabins_one,cabins_eight --frames 180 --warmup 30`.
All three views contain the same eight sedans. The report records the completed
frame wall time, CPU encode time and valid GPU timestamp samples separately.
These paths check a driver-door round trip, boarding from the water, the
flybridge handoff, and an assigned resident seen through the driver's
window. For a matched baseline, keep `--boat-interiors` enabled and replace
the two vehicle switches with their `--no-` forms. The `bicycle_mount` path
uses two **F** presses, pedaling and braking, with the same camera and a
shared road contact check. With `--capture --capture-every 1`, the play bench
writes every fixed simulation frame. `entry_handoff_ticks` in `play.json`
counts 60 Hz ticks from pressing F until the driver, deck walker or rider
can move.

## What is drawn

This is a summary of the systems, not a description of how they look.

**Renderer.** One vertex and index arena, one object table, and GPU culling:
a compute pass chooses each object's level of detail and tests it against
the frustum and a hierarchical depth pyramid (occlusion), then the frame is
drawn with multi-draw indirect. Streamed content (models, building tiles,
street tiles) is uploaded through a budgeted staging ring, a few megabytes a
frame, so streaming does not stall the frame. The best-quality layer is
loaded for what the camera can see, with a lighter level around it.

The culled lists are compacted on the GPU and drawn with the count the cull
wrote (`MULTI_DRAW_INDIRECT_COUNT`). Metal has no such draw, and wgpu turns a
multi-draw there into one CPU draw call per slot, so without the feature a
list is drawn to a bound the CPU knows when it encodes, its slots past this
frame's count zeroed to empty draws. The paths, in this precedence
(`GpuContext::draw_lists`, named in the bench JSON's `draw_lists`):

1. The indirect count, wherever the adapter has it (`--no-indirect-count`
   skips it on an adapter that has the feature).
2. The count emulation, Metal's default (`eo-render/src/counted.rs`): the
   lists are still compacted and each is drawn to a bound read back from
   its counts a few frames late: its recent peak plus half again and 256
   commands. After a camera cut, before the first read-back or when a count
   outran its bound, a conservative cull is submitted and waited for to
   measure the bound. A cut also starts each list's read-back window
   afresh: the first read-back of a frame after the cut's own replaces the
   view before it, which would otherwise bound the new view for 64
   read-backs, and the cut's own frame (its early pass drew the old view's
   visible set, so its late pass finds nearly everything in view) is in
   neither window. The occlusion turning on or off is a cut too: without it
   every object in the frustum draws, which no occluded frame's count bounds
   (`--no-cut-window` keeps the old view's read-backs and makes no cut of the
   occlusion, as before). A late opaque list is floored by its early list's
   bound (after a fast turn every visible object can be late), except in a
   frame where only a small rotation can change what is visible: the eye
   still, the same lens, nothing streamed or written that selects objects,
   the occlusion on in this frame and the last, a fresh read-back, and a
   turn under 2 degrees and no larger than one the read-backs saw; there it
   takes its own reserve. An early list is drawn to the smaller of its
   reserve and an exact bound: the early pass draws only what the last late
   pass found visible, so its count is at most the newest read-back's early
   and late counts plus the late bounds of the frames encoded since
   (`--no-motion-bounds` keeps the floor and the reserves, as before).
   A fast turn (over 4 degrees a frame) and the 8 frames after it draw each
   list to at least the reserve of the largest count it read back over the
   last 480 read-backs (8 s), at most 1,024 commands over its window bound:
   turning back to a view seen a few seconds ago, gone from the 64-read-back
   window but under the 90-degree cut a frame, no longer outruns the lists
   and waits on a recovery cull (`--no-turn-memory` draws a fast turn to the
   window alone, as before).
   The recovery cull counts the sun's shadow lists for every cascade, each
   against this update's fit: a frame's own cull counts only the cascades
   it refreshes (the middle and far ones every fourth frame), so a recovery
   on a frame refreshing the near cascade alone bounded the other two lists
   to the margin, their next refresh overflowed into another recovery, and
   the loop waited 4-5 ms every fourth frame (`--no-recovery-cascades`
   recovers with the frame's cascades alone, as before).
   An overflow in a frame of the window's view (no cut since) is not
   recovered with the waited-for cull: its read-back holds the frame's true
   counts, which join the window and bound the coming frames (a late list
   floored by its early list's reserve of the two counts together). The wait
   held the render thread 4-5 ms, once for every frame already encoded, and
   pushed the park walk and the turn-arounds past the 10 ms budget at 1:1.
   A list still drawing to held recovery bounds has those bounds raised to
   the overflowing read-back's reserve. A cold list and a cut still wait.
   With `--no-overflow-window`, an overflow raises the list's bounds 2x on
   the CPU for a few frames instead, and waits for the cull only when the
   list is cold, stale after a cut, or already recovering.
3. The bounded draws, opt-in with `--bounded-draws` on top of 2
   (`eo-render/src/bounds.rs`; `--no-bounded-draws` wins wherever it stands
   and gives 2): every cull also counts guards, the objects in a frustum
   widened by 20 degrees a side plus a 40 m sphere, and every object within
   the far distance plus a margin that follows the camera's speed; a list is
   drawn to the guard its newest read-back covers (a turn under 10 degrees,
   or a move within the margin), never waited for, and at its capacity with
   no usable read-back or for 60 frames after an overflow. It bounds the
   city's lists, the sun cascades, the far layer and the distant trees, and
   the scene probe's faces from a count pass per capture. The far sun shadow
   map's lists and, with `--probe-grid`, the probe's keep 2's bounds. On
   matched bench runs (Apple M-series) it drew 2 to 3.4 times the
   emulation's city commands on the street paths and cost up to 0.9 ms more
   CPU a frame there; it was faster only on `city_overview`, so it stays
   opt-in. The sea's patches are one instanced draw in every path.
4. `--no-count-emulation` keeps the uncompacted fallback: one slot per
   object, issued in conservative blocks of 64 slots (`--no-draw-ranges`:
   every slot), with the far layer's own fixed-size lists and no occlusion
   or probe.

With compacted lists (1 and 2) the city's opaque pass is split by class
(eo-render `CityClasses`): the cull sorts each opaque object by its
material into the street surface, a landmark's surface kinds or the rest,
each with its own early and late list, and each list is drawn with a
pipeline that compiles only its class's surface code. One fragment shader
holding every surface cost every pixel the whole shader on Apple's GPU;
each object takes the same code in its class's pipeline, so the frame is
the same. `--no-city-classes` keeps one pipeline and one list pair; the
glass, the scene probe, the bounded draws and the fixed-slot lists keep
it too. With a glass or room shading feature compiled in, opaque glass
(a kit building's glass part, `F_GLASS` models) takes a class of its own,
so the walls' pipeline compiles out the room and glass code;
`--no-city-glass` keeps opaque glass in the general class and every kit
building one object per rung.

The interior volumes (the stations' levels, the landmarks' covered rooms
and decks) split the general and street classes again (eo-render
`VolumeClasses`). The cull puts each object whose bounds a volume this
frame can reach (cull.wgsl `near_volume`, with a 2 m margin) in lists of
its own, drawn with the class's pipeline as before; the rest of the class
is drawn by a twin compiled without the volumes' code, which outside every
volume gives the same light. With the stations on, the draw pass on the
street walk went from 4.38 ms to 3.53 (`--play-look --quality hyper`).
`--no-volume-classes` keeps one pipeline a class.

**Hand-built buildings.** Several hundred buildings are modelled in Blender
from DataSF footprints, LiDAR heights and the assessor roll
(`scripts/blender-buildings/`). Their exteriors ship as hash-verified GLBs
under `public/assets/buildings/`, placed by the modules in
`assets/blender-buildings/`.

**Kit buildings.** Every other building, about 170,000, is planned by
`eo-kit` from its footprint, height, district and use: an archetype, a
street front, storeys and bays, shop fronts, roof plant, materials. Plans
are meshed per 128 m tile at several levels, cooked on worker threads and
cached. Each building draws its own window module (bay pitch, window
width, sill and head), and a tower its own facade system (unitised or
stick curtain wall, ribbon, punched or finned precast, masonry piers) with
its glass coating and stone tone, known towers their recorded one
(`eo-kit` `typology`), glazed on every face off a lot line; Queen Anne
rows carry their front gable, a "Victorian" front taller than a Victorian
house is drawn as an apartment house, and the timber rows take the city's
pastels with white trim (the Postcard Row a pastel each). Wall bodies are
held to a muted chroma, with a Chinatown front's accent on its trim.
Facades carry a detail atlas, weathering and age, window rooms behind the
glass (an office's blinds by tenant run, seen through the pane's own
visible transmittance), and roofs coloured from the measured aerial table
with the imagery's colour cast taken off. With
`--facade-clutter` (opt-in; the `high` and `hyper` tiers) they carry what
people live with: fire escapes on the older apartment fronts, awnings, signs
carrying generic words of the shop's trade in system fonts (lit by night,
`eo-render/src/sign_letters.rs`, `eo-props/src/shop_lettering.rs`) and
roll-down shutters on the shop fronts, bars over ground-floor windows, downspouts, meters and conduit at the
base, chimneys, vents, dishes and aerials on the roofs (`eo-kit/src/clutter.rs`).

Two opt-in switches (off in every run, tier and `--play`; `--no-` forms
restore the frame) vary the stucco rows, the city's commonest house:
`--stucco-variety` (`eo-kit` `stucco_row::set_variety`) keeps each row's
style as its year and district give it, but varies its front within that
style house to house, as the tract builders did on a block: the style's own
features on or off (arched picture windows, garages and entries, hoods,
speed-line bands, glass block, eyebrows, brick veneer, iron balconettes),
the parapet's height and the window reveal, aluminium or vinyl replacement
windows on some, and the moderne curved bay on about half of the moderne
houses instead of all, alternate lots taking turns so two curved bays rarely
stand side by side (the rest draw their surveyed bay canted; on 37th Avenue's
block, neighbours both curved 41 of 49 pairs without the switch, 7 with it;
shares INFERRED from photographs of the district);
`--wall-palette-v2` (`wall_paint::set_palette_v2`) paints stucco, cottage
and mid-century walls from a palette measured on the street (a CC0
photograph of Sunset row houses: blue-grey, beige and olive walls measured,
plus the district's common pastels), where the previous list put most of a
block in near-white. Each adds a tag to the kit tile cache key; off, the
tiles and their key are as before (`eo-kit/tests/stucco_variety.rs`).

Two more opt-in switches (off in every run, tier and `--play`; `--no-`
forms restore the frame) seat and size the houses as SF Planning measured
them. `--front-walk-floor` (eo-street `grounding::set_front_walk_floor`)
ports the browser game's front walk rule: a street-front floor below the
paving beside its front (`front_walk_level`, the median over the floor
probes of the first drawn surface past the outlines) is raised to it, by at
most `frontClampM`, never lowered. With it the front yard's paving is read
every metre along a span (`FRONTAGE_SAMPLE_M`) instead of at the span's two
frames, so it reaches each house's own facade, and runs on into the
outline up to 6 m (`FRONTAGE_INTO_OUTLINE_M`) or until it leaves it: where
the kit's walls stand inside the outline (a straightened stepped or notched
outline, an entry, stair or garage recess) the strip is paved in the walk's
own concrete, level with the yard; it had stood over the lowered ground
inside the outline as a dark pit. Under it each house's outline is floored
3 cm below its floor, a foundation slab (eo-render `kit::footprint_slab`),
showing only where the paving does not reach. Without it, houses stood up to 0.48 m below
the walk with a strip of lowered ground against their wall; on the 37th
Avenue block every street-front house now stands at or above its walk
(`eo-render/tests/front_walk_floor.rs`; probe:
`cargo run --release -p eo-render --example front_yard_probe -- <lat> <lon>`).
`--stucco-storey-heights` (eo-kit `stucco_row::set_storey_heights`) makes a
stucco row at least as tall as the type's measured section: a garage
storey of 2.59-2.74 m, a 2.67 m upper storey and a 1.07-1.17 m parapet and
roof zone (SF Planning discretionary-review packets of Outer Sunset tract
houses, cited in `stucco_row.rs`). The record's height, a roof median that
runs lower than the front parapet, is kept where taller. On the 37th
Avenue block the median stucco row goes from 5.90 to 6.45 m
(`eo-kit/tests/stucco_storey_heights.rs`). Each adds a tag to the kit tile
cache key; off, the tiles and their key are as before.

Since the switch to true 1:1 scale (2026-12-03) `--stucco-storey-heights` is
on by default and `--no-stucco-storey-heights` restores the previous stack. At
the Lincoln Way lidar survey (44 stucco rows, USGS 3DEP) the drawn front
height minus the highest roof return goes from a median -0.39 m to -0.16 m.
`--real-doors` (eo-kit `elevation::set_real_doors`, on by default;
`--no-real-doors` restores the previous doors) removes two doll's-house
cues across the kit, in every archetype and any city. Every entrance leaf is
at least the standard 6'8" leaf (`elevation::DOOR_LEAF_M`, 2.032 m; IRC
R311.2's egress door clears 78 in): an entrance asks for an opening tall
enough for it (`entrance_height`), a low storey's head clearance gives way
to it down to a 0.12 m lintel (a signband never does), the stucco stair
porch's door is 2.13 m and its stoop door clears the leaf over its risers, and
a stoop takes no more risers than leave a standard leaf under its head (to
within 5 mm, `DOOR_LEAF_TOLERANCE_M`). An
elevation's base plinth (the Edwardian 0.42 m base, the SoMa 0.65 m one)
stops at the jambs of the ground doors, garage doors and shop fronts whose
foot it would cover, as the Edwardian water table does, instead of running
across them. Across the city's 170,072 kit buildings the leaves under 2.027 m
go from 69,824 of 196,107 to 10 (civic buildings with 2.25 m ground storeys), the
lowest from 1.52 to 2.00 m, and the ground openings with a plinth across them
from 34,986 to 0. 1,679 stucco entries whose head a shop's signband or a low
storey caps lose one or both stoop risers (668 both; they had left a 1.70-1.98 m
leaf, and their nosings and rails go with them), 115 cottages with a 2.3-2.4 m
eave lose the porch roof the raised door leaves no room for, and 8 civic
buildings the signband over a raised door. The plinth's extra pieces are left
out of the Edwardian triangle budget (`base_cut_extra_triangles`), so the cut
sheds no other detail. It adds a tag to the kit tile cache key
(`eo-kit/tests/real_doors.rs`).

**Houses on their walks, front yards (on by default since 2026-12-03, the
owner's true 1:1 decision).** `--front-walk-floor` above is on by default
now, and two switches join it; each `--no-` form restores the frame as it
was, and each keys the kit tile cache. `--row-front-floor` (eo-kit
`pipeline::set_row_front_floor`) finds a planned frame's archetype front by
the frame's own `front_edge_index`: a stucco row's frame is rebuilt by
`row_house_front` with an edge numbering of its own, and the chooser's
outline index the kit floor (eo-render `kit::kit_floor`), the facade
clutter, the shop lights and the back yards looked up in it named a side or
rear wall, or no edge, in 3,276 of 6,248 rebuilt rows of a citywide sample
(`eo-kit/tests/row_front_floor.rs`); half the stucco rows took their floor
from the wrong wall (garages on plinths about a metre over the walk,
shopfronts sunk up to 2 m under it). `--front-yards` (eo-street `grounding::set_front_yards`,
with `--front-walk-floor`) runs the frontage on past the property line to a
facade within 10 m of the walk (`FRONT_YARD_REACH_M`), paving the front yard
at the walk's level where it had been lowered ground, but not over another
street's walk or frontage, nor over ground rising over the walk or more than
1.2 m under it (an uphill yard keeps its bank; no cliff at its sides). On
that paving the kit dresses each house's own ground, from its wall to the
street's right of way (`StreetWorld::in_right_of_way`: the surveyed property
line, or the walk) and from its planned front (eo-render `front_yard`): a
driveway before each garage door with the SF standard driveway's wings
(`driveway-width-sf-bsp`), an entry path before each entrance, and elsewhere
(not before a shop) a planting bed in a concrete kerb along the wall and,
where the yard is 2.4 m deep or more, a lawn before it, in matte concrete
and planting finishes of the kit palette, on the near rung only
(`eo-render/tests/front_yards.rs`). Measured citywide on every 11th
residential house with a street front (14,393; `cargo run --release -p
eo-render --example front_yard_scan`, at the frame's own front): walk minus
floor p90 0.900 m and 45.8 % more than 5 cm under the walk with all three
off; 0.754 m and 23.2 % with `--front-walk-floor` alone; 0.100 m and 10.8 %
with `--row-front-floor` too; 0.012 m and 8.9 % with all three (a third of
the rest are cottages set deep behind their walks). Bare ground (no paving,
no building) more than 2 m deep before the middle of the front: 11.2 %
off, 10.0 % with `--front-walk-floor`, 8.1 % with all three; of the last,
half stand more than 10 m from their walk and half are yards the guards
keep (uphill or deep-sunk ground, another street's paving). The eo-street
geometry gate (`tests/geometry_gate.rs`) fails on the 1:1 plan: with every
switch off on sunken gaps (1,961 against its 1,460 m2 per km2 of paving),
and with `--front-walk-floor` on also on stacked paving (8,752 against
2,400), ground poking (7,612 against 330) and cliff edges (3,425 against
1,850), most of them inside the outlines its frontage runs into (stacked
6,936, poking 6,892, cliffs 2,586), where the buildings hide them;
`--front-yards` adds little to it (8,775, 7,704 and 3,456; sunken gaps
4,869 down to 4,693). Of the yard fronts dressed, 81 % of the garage doors
get a driveway and 78 % of the entrances a path; beds run along 32 % of
the front, lawns along 14 %.

**Buildings on their lower street (`--low-frontage-floor`, off by default;
`--no-low-frontage-floor` the fronts as before).** The kit chooses a
building's front from the plan alone (eo-kit `choose_archetype_front_edge`),
and its floor is read off that front. Where the front is the upper of two
streets the building meets, the floor stood at the upper walk on a blank
skirt wall a storey or more tall above the lower street, where the real
building has its shopfronts, doors and garages. Example: the corner of Bush
and Stockton over the Stockton Street Tunnel's portal (OSM way 260175878,
assessor parcel 0285001, three storeys, four ground-floor units) stood at
36.87 m on Bush, on a skirt 5.2 to 9.2 m tall above the Stockton walk.

With the switch, eo-render `low_frontage` installs a front pick
(eo-kit `pipeline::set_front_pick`) over the street world. It plans a
building with another edge as its front when all of these hold:
- the edge is a street return: not a party wall, at least
  `MIN_STREET_RETURN_M` long, facing a street (not a service lane) within
  `STREET_RETURN_REACH_M`, no footprint between, not on the front's line;
- most floor probe stations in front of it meet paving;
- the floor it would give (`street_front_floor` off the edge the planned
  frame stands on, eo-kit `planned_front_edge`) lies at least one storey
  (recorded height over recorded storeys) below the chooser's floor;
- a record puts the building's ground there, checked in this order:
  1. its OSM address names the street the edge faces;
  2. if the address names the upper street instead, the front stays (The
     Masonic, 1111 California Street, keeps California above Taylor);
  3. otherwise, the lidar's lowest ground under the footprint
     (sf-building-record `lidar.groundM`, DataSF `gnd_min_m`, whole-footprint
     join, no deck over it) lies within half a storey of that floor.

The lowest such floor wins. Collision, the far layer, the shop lights and the
yards all plan from the same front. The kit tile key carries a tag with
digests of `low_frontage.rs` and the building record.

On play's street (the structures' joins, tunnels too), 194 buildings move.
Five of them are drawn by the landmarks or the skyline, not the kit; the
other 189 change in play:
- median floor drop 4.01 m (2.69 to 21.76 m), none rise;
- median skirt (floor to lowest support) 5.59 m, now 1.18 m;
- skirts of 6 m or more: 80, now none;
- skirts of 4 m or more: 176, now 2.

The Bush and Stockton corner drops to 28.87 m (29.61 m on the street without
the joins), its shopfront on the Stockton walk; `eo-render/tests/low_frontage.rs`
holds it, with The Masonic.

Cost: per frame, none (the pick only plans). At launch it adds a street
probe per planned building: within the noise of matched cold launches
(1,147 buildings planned at the first path). The kerb-cut garage table is
planned before the street world exists, so a moved building's driveway cuts
stay on its old front.

`--enterable-houses` (on in play at every tier; `--no-enterable-houses` restores
the frame; with `--front-walk-floor`, on by default, for the floors) lets the player walk into
the kit's houses in `--play`. A house's front door is read from its plan (eo-kit
`doors::front_door`: the entry's `door-leaf` parts, their `hinge`, the frame's
span and the `stoop-step` boxes). The near pack draws the leaf and the close
detail on it as the house's last vertices and records their range
(`PackBuilding::door_*`, a `DR01` section only when present; the switch's tag
joins the kit cache key). Each building's collision prism is its own collider.
A house whose entry the player comes within 9 m of is opened
(eo-player `CollisionWorld::open_building`): its prism is set aside for the
shell eo-render `enterable::kit_entry` builds from the plan — walls on the
outline open across the entry recess's mouth, the recess's cheeks, floor and
steps (a stucco row's stair porch runs about 4 m back and 2.7 m up), the wall
the leaf hangs in open across the doorway, the floor inside at the leaf's sill,
and the leaf as a box. Walking up to the leaf swings it in over 0.45 s, a
quarter turn about its hinge (eo-app `kit_doors.rs`, as the Beaver Street
door), its drawn vertices turned with it (`KitRuntime::door_span`), while the
player stands and plays the door clip (`Emote::OpenDoor`, the rich motions'
door roles, cooked with the switch). A house left 18 m behind with the player
outside is closed again. Inside (eo-render `enterable::interior`), a floor at
every storey of the plan, the entry storey level with the sill, and a 1 m wide
stair between each pair (risers at most 0.19 m, treads 0.27 m), along a side
wall back from the door or, in a shallow or skewed house, along the rear wall,
its well cut from the floor above; no partitions, no furniture.
`--house-plans` (on with `--enterable-houses`; `--no-house-plans` keeps the open
plan above) lays a house out from a floor-plan template
(`public/data/sf/house-plans.json`, eo-kit `house_plans`, eo-render
`enterable_plans`; built by `python3 scripts/house-plans/build-house-plans.py
scripts/house-plans/drafted-plans.json`, provenance in its NOTICE): its archetype's templates with its storey count, those
whose size range holds it first, a weighted shuffle by share from a hash of
its record; the first that fits is taken. The fit is piecewise linear on each
axis of the door's basis: the template's entry column lands on the porch
recess and its landing on the leaf, its party walls on the outline's inner box
(the span every depth shares, the shallowest rear), squeezing no segment below
0.75 and stretching none past 2; a hall, landing or flight left under 0.85 m
refuses the fit. Partitions are the template's cells outside rooms and its
outer wall band, merged into boxes, less the recess; doorways are cut after
the fit at their real width (at least 0.91 m, scripts/house-plans/walkable.py);
leaves stand open flat beside them, hinged at the jamb nearer the room's side
wall, never across a hall; flights are rebuilt to the house's storeys (risers
to 0.196 m, treads from 0.22 m, running on into the bottom landing if short),
the porch's flight left to the house's own steps. The recess's cheeks and the
leaf's wall now stop at the floor over the entry storey, the front wall closing
over the porch above it. An open building owns the ground in its outline
(eo-player `CollisionWorld::open_ground_at`): the floor query goes no higher
than its lowest floor and the body passes the terrain's heightfield and fixed
street-only surfaces (a yard's paving) by, so a storey dug into a sloping lot
is walkable to its back wall. A template's own `entry` door (from its porch
landing) stands open without a leaf: the house's leaf is that door. A room's leaf
tries each hinge side and each room in turn for a place clear of the floor's
other doorways, and goes without where none is. On 37th Avenue's block 52 of 58
stucco rows take a template (27 sunset-classic, 10 short-lot, 8 centre-entry, 6
open-remodel, 1 three-storey; the six left keep the open plan);
eo-app `kit_doors::tests::every_room_of_the_templated_houses_on_37th_avenue_is_walked_to`
walks a body from inside the door through every doorway and flight of each,
there and back, and checks it reaches every room on its own floor
(`EO_PLAN_WALK_ALL=1`: every house, else every third). In a room
(past the leaf, on a floor inside) the player's camera is the eye at standing
height, as in the hand-built house (`--no-house-eye-camera` keeps the chase
camera). A player clip can start in shoulder view with a leading
`{"do":"view","third":true}` step. This sets the lens before the first
frame without delaying the route. Later view steps keep the smooth
transition. `--connect` takes the switch (the kit draws the doors apart) but
does not open houses (the server's collision holds every prism). Tests: `eo-kit/tests/front_doors.rs`,
`eo-render/tests/enterable_houses.rs` (every stucco row on 37th Avenue's
block is open across its mouth and doorway and floored inside at its sill),
and eo-app `kit_doors::tests` (a body walks from the walk up a stair porch and
in through the door, 2.8 m up; with the house closed it stops at the wall).
`--play --bench --segments house_walk_in --capture` walks it on camera.

`--house-plans <id>` also asks for a template by id, or several with commas: they
are tried first on every walk-in house with their storey count, and houses they are
refused on keep their usual pick. `needs.archetypes` and `needs.records` name the
kinds of building, or the single buildings, a template goes into, and
`needs.entry` (`front`, or `shop` in a building with flats over a shop) the
street door it is entered by. A template marked `opt_in` is used no other way. One marked `fixed` is
never stretched: it is shifted (mirrored if need be) until its front doorway
meets the house's, at its drafted size, or refused with every rule it fails and
the wanted and got values (`clear_width`, `clear_depth`, `sill_height`,
`door_depth`, `storeys`, `storey_height`, `entry_door`, `outline`,
`window_missing`, `window_position`, `window_width`, `window_sill`,
`window_head`, `exit_missing`). eo-kit `house_plans` also reads a template's
optional `needs`, `placements`, `lamps`, `parts`, `anchors` and `areas` (open
ground with its fences, plantings and kinds of ground). With
`needs.storeys_above` a `fixed` template may stand under storeys that are not
its own (a shop under flats); an exit has its own width and head, a five-panel
leaf with a knob at its part's handle, and painted wood stairs; a lamp may
aim any way, and one marked `lit` is on, its switch with it, when the house opens;
a doorway of `style` "plain" gets no boards round it from the game (plastered, or
cased by an item of the plan's own); a part with `open_at_first` (0 to 1, default 0) stands that far open then. A
part's `prompt` is what the player reads while it is shut ("Open drawer"); "Open",
"Raise", "Lift" and "... on" are turned round for the open one. A `fixed` template brings its own light fittings: none is added.
Plans are read from every `public/data/<place>/house-plans.json`, and the
furnished house keeps its own furniture. Its front door also opens and shuts by
hand (click or `E`), and an open door lets daylight in.
In an open house and at its doors play's camera draws from 7.5 cm (as in the
shop and the subway), so a wall at arm's length is not cut away.

A plan's items are read from `external/household-items/` (or
`EO_HOUSEHOLD_ITEMS_ROOT`), pinned by `native/assets/household-items.json`;
`EO_ASSET_REMOTE=<store> python3 scripts/assets/household-items/items/src-scripts/install.py --fetch`
fills the folder. Without it the house stands empty and the log says so once.
The two nearest houses are furnished (from 16 m, kept to 22 m). A plan's window
panes are glass objects of their own and carry how furnished their house is, 0 to
255 over half a second (`kit::plan_pane_word`), for the glass shader to show the
painted room until the real one is there (draw.wgsl, the Tier A pane), with no
painted curtain over the real room.

With `--house-plans`, each placed item and each of a walk-in house's own doors
can be changed in the running game (`interior/item.*`, `interior/door.*`), and
so can how the house sounds (`house/sound.*`): [earth_perf README](tools/earth_perf/README.md).
With nothing set the plan's values stand. A moved item's walk-round boxes follow
when the house next opens. Inside, the street is muffled by the shut windows (24 dB,
EPA 550/9-74-004 table B-4) or an open way out (12 dB), steps take the room's
floor, and doors, drawers, taps, the fridge and the clock sound (eo-audio `house`).

`--skirt-normals` (off in every run, tier and `--play`; `--no-skirt-normals`
keeps the skirts as before) gives each side of a foundation skirt (the kit's
and the Blender-built buildings', eo-render `scene::skirt_quads_cut`) its
outward unit normal. Without it a skirt's vertices carry no normal and the lit
shader takes the face from the screen derivatives of the absolute world
position; a kilometre from the origin their f32 rounding turns it per 2x2
pixel quad, and the skirt's material frame (cc0.wgsl, `fa_frame`) moves its
scan, formwork joints, bays and recesses by metres from quad to quad: a
speckle on hillside foundation walls, plainest in shade. Its tag joins the kit
tile cache key (`tile_cache_key`), not the far layer's (which reads only the
skirts' positions). Test: `scene::tests::skirt_normals_point_out_of_the_ring`.

`--skirt-panels` (off in every run, tier and `--play`; `--no-skirt-panels`
keeps the skirts as before) draws the bays of a tall foundation skirt
(cc0.wgsl `kit_skirt`, with the skyline detail on) as the open references
show them: the Russian Hill Vallejo crest City retaining walls (pilasters
framing flat panels, no openings) and San Francisco base storeys, whose
openings are doors and windows standing on the sidewalk. Each 3.6 m bay
becomes a flat panel cast a few centimetres in: framed 0.30 m from its
pilasters and 0.60 m under the floor, running down to the sidewalk (no
bottom edge, so nothing follows the ambient ground plane's estimate of the
walk), on skirts at least 1.6 m from floor to foot. Its face is the wall's
concrete 4 % lighter; its reveal a strip read from the normal (tilted about
35 degrees into the panel, a quarter darker in its corner), 4 cm wide from
about 8 m out and narrower nearer, down to 1 cm at arm's length.
The 2.2 m pour lifts become thin joints. It drops the dark recessed rectangles
(1.9 x 2.0 m, 65 % of bays, 1.5 m under the floor whatever the sidewalk does)
and the broad 2.2 m bands. A shader constant (`CC0_SKIRT_PANELS`), with no
kit tile tag. Test: `cc0::tests::city_shader_with_cc0_parses_and_validates`.

**Far city.** Past the near bands, buildings are drawn from merged meshes
prepared ahead of time: 256 m neighbourhood cells with a facade atlas, then
2,048 m districts with flat facade colours, with distant lit windows and
distant trees. The level is chosen per building on the GPU, so one draw per
cell covers the buildings that are far in this frame. Where the far layer is
not drawn, a building past its own levels is its footprint box, drawn by the
city shader with its archetype's facade (`eo-kit` `far_facade`, `eo-render`
`far_box`): storeys, window bays, glass, frames, spandrels, shop fronts,
cornices and crowns, the kit's paint, and the measured roof colour, with
the coping round the roof's edge, the roof plant (packaged units, stair
bulkheads, elevator overruns, a tower's penthouse) as boxes, a curtain
wall's panes a little out of plane, and the lot rhythm of a footprint over
several lots. `--no-far-facades` draws the plain boxes again and compiles the
facade's shader code out (`SF_FAR_FACADE`).

**Terrain.** The 8 m elevation grid in 256 m tiles with a coarse far level,
tinted by land cover and the open-space ground (greens, sand, park trees).
Past the city, `eo-farshore` draws the surrounding land to the horizon from
the optional elevation tiles.

**Streets.** `eo-street` builds the street surface from the street data and
the California standards: carriageway, kerbs, gutters, sidewalks, corner
radii, kerb ramps, crossings and lane paint, per 128 m tile near the camera,
with flat and coarse levels further out. Every building's ground floor and
entrances are fitted to the drawn street. With `--grime` (opt-in; the `high`
and `hyper` tiers) the streets, kerbs, facades and cars weather as the city's
photographs show: soiled walks with gum and stains, faded red kerbs at the
corners, patched and crack-sealed carriageways, washed-down facades and dusty
cars, and per-building stain plumes, damp and repainted paint blocks that
read from a block away (`eo-render/src/weathering.rs`). With `--street-life`
(opt-in; the same tiers) they show who uses them: litter, butts, leaves and
grit on the walks and in the gutters, gathered in drifts and piles that read
down the block, heaps of bags and cardboard at the walls, bold graffiti
(tags, throw-ups, pieces), buffed patches and posters on the ground floors and
the freeway columns, by land use and foot traffic
(`eo-render/src/street_life.rs`).

**Water.** A camera-following grid displaced by a cascaded FFT ocean
spectrum, masked by a citywide shore field, with its own optics per body of
water, screen-space reflection, surf on the mapped beaches and a shore
collar. Its patches are one instanced indirect draw, so it draws on adapters
without multi-draw-indirect-count too. The slope variance a pixel does not
resolve goes to the BRDF (the Cox-Munk total for the wind kept at every
range), with the Fresnel averaged over the visible facets and a Beckmann sun
lobe; the body's colour is the water-leaving reflectance of the bay's and
the coast's optical properties under the city's own irradiance
(`eo-water` `optics`, integrated over the visible spectrum for the bay's
sediment); whitecaps cover what the Monahan and O'Muircheartaigh fit gives,
drawn as lit foam patches that dissolve as they age. The sun's glints are a
per-pixel count of the facets that mirror its disc, so the glitter path
tapers by itself; the sky reflection is integrated over the facets the eye
sees; the frame's own geometry is projected across the sea plane
(pixel-projected reflection) for decks, cables and the skyline. At the shore
the beach sheet fades into the sand, a seawall sends the chop back
(clapotis), and piers on piles stand over the sea (`eo-water` `field`
`PIERS_OVER_WATER`). `--no-water` draws a flat sea plane. A new sea plan
(every 5 game minutes, and whenever the weather's wind moves 0.5 m/s or its
severity 0.1; the sustained wind under the schedule, so a gust does not
re-plan it) eases in over about 15 s, its spectrum and numbers a share of
the way each frame (eo-render `water::SEA_EASE_TAU_S`); `--no-sea-ease` draws
it from its first frame, as before. Stills take it outright. Each place's
chop under 7 m (cascades 2 and 3) runs up to a wall wherever the shore is
not a beach, rising over the wall's first 6 m, while the swell and the
longer sea keep the open sea's 50 m to 220 m hand-off: a harbour basin or a
sheltered reach carries the chop the wind raises over its own water (the
exposure field's fetch and wind), and a vertical wall reflects it rather
than absorbing it, so the moored boats there ride it (eo-water
`sea::shore_gains`, water.wgsl `w_cascade_ramp`); `--no-basin-chop` leaves
every cascade on the hand-off, as before (no waves within 50 m of a shore).
The sea is not drawn inside the floating hulls nearest the camera (the 16
within 200 m: within each hull's waterplane, between its keel and its deck
line, eo-props `boats::HullForm` from the body's own mesh), so a wave over a
boat's waterline does not show in its cockpit or on its deck; `--no-dry-hulls`
draws it there, as before. The moored boats float on the CPU twin of the
drawn sea (eo-water `sea`, eo-player `harbour`), its height over each point
found by inverting the choppy waves' horizontal displacement (up to four
fixed-point steps, q = p - shift(q)): on the storm's open Pacific it keeps
within 0.6 mm rms of the surface the GPU draws, where the earlier first-order
reading missed it by 128 mm rms (eo-render `tests/water.rs`
`the_physics_height_is_the_drawn_surface`; the renderer reads the boats past
500 m of the camera to first order, a fifth of a pixel there);
`--no-sea-exact-height` keeps the first-order reading. The shading
features and the strait's parts in force (the `--no-water-*` switches,
`--no-gg2-water`, `--no-gg3-water` and their members) are compiled into the
sea's and the surf strip's shaders as constants (eo-render
`water::common_source`), so the code of a feature that is off, and the
earlier path a feature that is on replaces, is not in the pipeline at all.

Run `./target/release/eo-app --water-optics --start-underwater` for the
submerged fly camera. Hold Ctrl for fine movement, E to surface and Q to
descend. The preview requires single-sample rendering (`--msaa 1`).
It uses the displaced wave surface, refraction at the
waterline, depth-dependent scattering and absorption, and moving light on
shallow receivers. Visibility follows the Bay and Pacific water properties.
Above the surface the preview integrates unresolved sun glitter over the
pixel. The `bay_dive` bench path crosses the surface in both directions.

Under water the light at each lit point is taken where its refracted sun
beam entered the surface (eo-render `underwater.wgsl` `uw_entry_light`), not
only above the eye. A pier deck, its piles or a moored hull over that entry
shades the sun in the cascaded sun shadow, and a deck or hull low over it
(the shadow map's occluder under 6 m above the water) hides most of the sky:
the water and the bed under and beside a pier are muted, with shafts between
the piles (`--no-dive-shade`). The cloud decks' shadow map dims the sun at the
same entries, so a passing cumulus darkens the bed and the shafts it covers,
and under an overcast deck the drawn beds and plants lose the direct sun they
are lit with (`--no-dive-cloud-shadow`). The bed's caustics sum two
decorrelated reads of the ripple cascade and the chop cascade, so the net of
light does not repeat every 9.7 m (`--no-caustic-detile`, which also applies
to the bed seen from above). With `--silt-patches` (opt-in: in matched clips
it reads as a haze level that changes with the place, not yet as patches) the
suspended grains hang in drifting patches about 1 to 3 m across that reform
over tens of seconds, and the near water's in-scatter follows them. Where the surface crosses the
lens a thin film darkens the frame above the waterline and a meniscus, dark
with a bright foot, follows the line (`--no-waterline-meniscus`).

**The water's look under the surface.** Five opt-in switches (eo-water
`dive`, eo-render underwater.wgsl; each off unless given, `--no-<name>` turns
it back off) model the light a diver sees:

- `--dive-radiance`: the water the eye is in is one body per side of the
  Gate. The bay's (Aquatic Park, Black Point and the Ferry Building alike) is
  fitted to the diffuse attenuation measured at USGS station 20 (PAR 0.80 / m,
  the median of 102 profiles 2016-2021) and to `optics::BAY`'s ~3 / m beam
  extinction: lumped CDOM and detritus a(440) 0.87 / m and mineral silt
  b(550) 2.71 / m (bb / b 0.03), so c is 2.8 / 3.0 / 3.8 per metre in red,
  green and blue, a black object is lost at 1.6 m (Zaneveld and Pegau 2003,
  4.8 / c) and the water seen level 1.5 m down is a dark olive green (0.73 as
  red as green, 0.06 as blue). The dive drew the bay with c about 0.6 / m
  before (8 m) and the cove with another water. The volume's light comes from
  the in-water radiance by view direction, per wavelength log-linear in the
  view's cosine between a nadir (Gordon et al. 1988, rrs of a and bb), a
  horizon and a zenith set by the downwelling irradiance and Gershun's law
  (the broad field's mean cosine held to 0.5-0.7, the sun's forward lobe
  added on its own): in the bay about 0.03, 0.14 and 0.46 of Ed per steradian
  looking down, level and up, so the water is bright overhead, dim level and
  dark below (it was a white card's radiance in every direction), the
  underside of the surface past Snell's window mirrors the dark water below,
  and the sun adds its forward lobe round its refracted direction.
- `--dive-meter`: under the water (the eye 0.3 m under mean sea level, wet)
  the exposure's target is the in-air card's, unmetered: the scene meter read
  the opaque frame before the water, lit as in air, which the submerged pass
  replaces (the drawn exposure ran 0.41-0.68 for a 0.35 target across the
  dive poses, a first frame after a cut at the target). The submerged pass
  meters its own modelled light instead: the field round the view's middle at
  the eye's depth and places its mean at 12 % (a reflected-light meter's
  calibration, ISO 2720), opening by 0.85 of the stops it is darker (never
  past the in-air exposure, at most 5), half the light's colour cast taken
  out in log terms. With `--wave-optics --water-profiles --clear-water`
  the meter uses the diffuse light at the camera and the sky transmitted
  through the surface. With `--dive-radiance` it instead uses that model's
  light field. Use one of these combinations to keep the meter and the
  rendered water in agreement, especially in Aquatic Park.
- `--dive-motes`: the bay's silt flocs and the sea's marine snow near the eye,
  a fine class (0.4-1.2 mm) within 0.7 m and a coarse one (1.5-6 mm) as far as
  the water shows it, on lattices anchored to the water (its drift and the
  swell's sway at the eye), lit by the light at their depth: bright over the
  dark water below, dark against the bright water overhead. In place of the
  grains. Their numbers are INFERRED (what reads in daylight without a strobe:
  the bay's 1.4 fine and 0.09 coarse per litre, the sea's 0.4 and 0.025).
- `--dive-shafts`: the sun's in-scatter along the sightline reads, at each of
  eight taps, the wave focus of the second cascade (waves of 1.2-5.7 m, which
  focus 5-15 m down) at the tap's entry (blurred by the beam's small-angle
  scatter with depth) and the kelp canopy over it
  (ocean_life `canopy`), so the focus and the canopy's gaps stand as shafts
  down the refracted sun; read only where the beam is (not in the bay's murk
  a metre down) and within 100 degrees of the refracted sun.
- `--sea-clarity`: the open Pacific's water by the day of the year and the sea
  state, in place of the one coastal water (28 m to a black target): Case-1
  water of a seasonal chlorophyll (INFERRED climatology, the upwelling bloom of
  late spring to the clear autumn; Bricaud et al. 1998 absorption, Morel and
  Maritorena 2001 scattering) plus the silt a storm stirs (INFERRED 3 mg/L at
  a full storm). On the game's default day (265) on a calm sea a black object
  is lost at 11.4 m (c 0.42 / m in the green); on day 150, 3.9 m; in a winter
  storm, 2.4 m.

Start beside swaying eelgrass in Aquatic Park Cove with
`./target/release/eo-app --dive-site bay`, or above wave-rippled sand and
partly buried shells off Ocean Beach with `--dive-site pacific`. Both fly
camera starts enable water optics, underwater habitats and dive exposure.
Each feature has an independent off switch. Dive exposure compensates up
to four stops as the light reaching the camera decreases and partially
corrects the local colour cast. The `bay_grass` and `pacific_sand` bench
paths swim across the same beds.

For the view from the beach, use `--dive-site bay-surface`. Use
`--dive-site black-point` for the rocky habitat near the west end of the beach.
All three Bay starts load the same trees, sediment, intertidal rocks and water. Within the south beach, join mean water level to
the first valid depth in the shipped NOAA topobathymetric grid, then preserve
the measured offshore profile. The gaps between soundings are interpolated.
The nearshore cobbles and suspended sediment are illustrative, with estimated
optical properties. The `cove_descent` path crosses the waterline and travels
112 game metres offshore. Municipal Pier follows the city map polygon and
Black Point's far trees use the mapped woods and existing park-tree placement.
The pier deck is carried on piles above the water. Its concrete parapet is described in the [National Park Service cultural landscape report](https://www.nps.gov/safr/learn/management/upload/cultural_ldscape_rpt_opimized.pdf).

The placements illustrate regional habitats. Local shore distance and the
drawn terrain determine where each patch fits. The eelgrass and ripples
are original procedural geometry inspired by descriptions of [Bay eelgrass](https://www.epa.gov/sfbay-program/priorities-subtidal)
and [the Ocean Beach nearshore bed](https://www.spn.usace.army.mil/Portals/68/docs/P%20and%20Programs/Navigation/SF-17_EA_and_Draft_FONSI_05062025.pdf).

To record moving underwater camera paths, use `--clip FILE.json --out DIR --underwater-habitats` (see [Bench](#bench)).

**Sky and weather.** Analytic sky and atmosphere, volumetric clouds and the
marine layer, a weather schedule (clear to storm) with rain, wet ground and
drying, sun shadows in cascades, moon and stars, and night lighting: street
lamps, vehicle lamps and lit windows. The camera finish is temporal
anti-aliasing, bloom, exposure adaptation, tone mapping and a grade.

The schedule's weather is continuous in the world clock (eo-sky
`weather::ContinuousSchedule`): its severity, gust and lightning are taken at
the instant, and the ground water, a 3600 s integration, at the whole
seconds either side and linearly between them (one integration a world
second, as before); at a whole second the state is `state_at`'s exactly, and
it is a pure function of the seed and the clock on every machine. The low
cloud deck stands where the integral of its drift along the schedule puts it
(eo-sky `clouds::schedule_low_offset`), not at the drift in force times the
clock, which moved it kilometres at each gust. What runs on the clock (the
rain's drift, the crowns' and the props' sway rates, the puddles' ripples,
the sea's plan) takes the sustained wind, the gust's mean (eo-render
`sky::clock_wind`); the gust is left in the props' sway amplitude, the sound
and the weather state. The player's physics keeps the whole second's
weather (`SkyGpu::weather_tick`), as eo-net and eo-server step it, and so
does the look frame's grade (a regrade can build the physical daylight,
about 6 ms, so through a change of rung it stays at most once a second).
`--no-continuous-weather` takes the whole second's state and holds it for
that second, as before. A preset's weather is the same either way.

**Landmarks.** The two bridges, the quay wall and piers, seawalls, plazas,
landmark towers and the bridges' lights are generated by `eo-landmarks`. The
bridges' heights and members follow the drawn terrain's height scale, so
each keeps its published proportions on the ground plan; they wear
their cited paint (International Orange, the west span's aluminium grey);
the Golden Gate towers carry their notched legs and ribbed portal struts and
its deck its painted steel underside; the cables and suspenders are drawn
after the atmosphere at every distance, anti-aliased at a screen-space floor
width; at night the Golden Gate towers are floodlit and the west span's
suspenders carry their LEDs (`eo_landmarks::suspension::BridgeFeatures`).
The second pass gives the wires the aerial perspective and a hairline's
mean half-section shading (`--no-bridge-air`); paints the coats as
dielectric films at a low sheen, lights the members' undersides with the
sea's reflected light, shadows what stands under a deck from the sun past
the shadow maps' reach and eases the baked occlusion (`--no-bridge-finish`);
adds the cable saddles' housings, cable bands and sockets, the Fort Point
arch's open web, the pylons' pilasters, the south pier's fender, the lamp
standards and the west span's floor system and laced tower bracing
(`--no-bridge-members`); lights the Golden Gate towers by their placed
floods above and below the roadway and plays the suspender LEDs in bands
(`--no-bridge-floods`); and veils a receding suspender curtain at its mean
cover (`--no-bridge-curtain`). The wires' aerial perspective takes its sky
colours (the dome's and the atmosphere tables' toward the member) at each
segment's ends and its distance terms per pixel (`--no-bridge-wire-sky`
reads the colours per pixel, as before: the overlay then costs about
1.8 ms of GPU time on the golden_gate path instead of about 0.3).
Eight landmarks can be entered (`eo-landmarks/src/access.rs`, every height
cited there): Coit Tower's gallery in its glazed arcade, Salesforce Tower's
glazed top floor, the Transamerica Pyramid's 48th-floor room under the
spire, the Golden Gate Bridge's east sidewalk along the span and the south
tower's top, the Bay Bridge's W2 tower top, Sutro Tower's upper platform and
City Hall's lantern gallery. Each deck is drawn (floor, railings or glazing,
parapets, lamps) and is in the collision world with the same geometry, and a
lift at the ground entrance takes the player up and down (E, a short fade).
The enclosed decks' interiors carry a baked sky visibility through their
openings (`access_sky.rs`), the camera meter opens up inside them
(`eo-render/src/deck_rooms.rs`; on the dome-estimate meter,
`--no-scene-meter`: the scene meter reads the room in the drawn frame),
and on a deck the player's body occludes the floor's indirect light
(`landmarks_deck.wgsl`). With the decks the Golden Gate leaves its east
sidewalk railing and its south tower's saddle housings, and the west span
its W2 tower's, to the decks, which stand on the bridges as drawn (their
scaled heights and paint); the decks' rope sockets give way to the
bridges' own.
The ride is part of the player's fixed step and state, so a server runs it
from the same input (protocol 4 carries the tap) and the client agrees bit
for bit. The Ferry Building's clock-tower balcony is not built
(`ferry_building.rs` draws the tower, not yet a deck on it); Twin Peaks'
summit is open ground the player already walks.

**Traffic and people.** `eo-sim` runs traffic on the street graph with
signals and junction rules, and pedestrians on the sidewalks and crossings,
at a fixed step and deterministic for a given seed, with population and
detail tiers around the camera. `eo-agents` draws the cars (with wheel rigs
and lamps) and the people as skinned, instanced meshes. With the optional
copies present, the people are Rocketbox avatars that stand, talk and phone
with Rocketbox clips and walk in 100STYLE styles. Each adult is drawn at the
mean height of US adults of its sex (CDC / NCHS anthropometric reference
data, 2021-2023: 1.750 m men, 1.613 m women; eo-data `stature`), its crowd
spread of +-4 % on top; the authored avatars are 1.72-1.87 m.
`--no-real-stature` draws them at their authored size.
They are drawn in shoes: 1.64 m women and 1.78 m men (the barefoot means
and about 3 cm of shoe, the owner's figures for the 1:1 world, 2026-12-03;
`stature::drawn_height_m`). The walk's stride and cadence read the drawn
height, so the feet do not slide.

With `--crowd`, a walker shortens its stride behind someone ahead on the same
sidewalk who is walking in the same direction or has paused. People with room
to pass alongside keep their pace.

**Player.** `eo-player` is a kinematic character controller and a raycast
vehicle on [Rapier](https://rapier.rs) with enhanced determinism, against a
collision world streamed per 128 m tile from the drawn street surface and
building prisms. The step is fixed at 1/60 s and reads no wall clock, so the
same inputs give the same body; the server runs the same step.

[Playable vehicle physics](../Docs/VEHICLE-PHYSICS.md) gives the mass and drivetrain references, payload assumptions, and instructions for inspecting wheel contact and replaying a route.

The sedan takes its initial pitch and roll from the road at spawn and after
fast travel. Its suspension and gravity control it from the first driving
step. In local play, the character can stand on the rendered pier and plaza
paving, moored boats, and each floor of the furnished Beaver Street house.
The Golden Gate Bridge and both road levels of the Bay Bridge west span
carry tires on their drawn asphalt in local and network play. With
`--structures`, the approach joints draw and stream their contact surfaces
with the connecting carriageways.

**Props.** Signal poles, mast arms and heads, pedestrian signals, signs
(official sign layouts when the sign art is present), street trees from the
DataSF tree list (ez-tree style trees), street furniture, tactile pads,
overhead wires and parked cars that follow the parking rules, placed per
tile by rule and drawn as instanced classes.

**Sound.** A real-time mixer (hundreds of sources, the most audible few
dozen mixed, with distance, pan, Doppler and air absorption) and a director
that plays footsteps by surface, traffic engines and road noise, rain,
wind, the sea, birds and the city's ambience from the game state. With
`--audio-cues` (off by default) it also plays synthesised cues for
`--npc-life`'s residents and `--supermarket`'s market (see Kill switches).

**Interface.** Title screen and menu, boot progress, pause menu with map,
settings, and the HUD with radar, drawn in one pass over the frame with
cached text. Fonts are resolved from the system font folder, with the
bundled `assets/fonts/kenpixel.ttf` as the fallback.

**Online.** An authoritative server at 60 Hz with region cells and agent
hand-off, delta-compressed snapshots with interest management, client
prediction and reconciliation over UDP.

### Regional building fixture

From `native/`, run both sides on one release build. Each writes the same
three real SF viewpoints to `target/pcg-frames/`. The optional
`EO_LIDAR_DIR` points at the USGS survey folders read by
`eo_data::lidar_buildings`. Without those surveys the source heights,
level tags and finally the regional inference rules apply. The images
exercise kit materials and per-pixel object IDs on the GPU. They use the
test renderer's 512 px material bakes and do not establish play quality.

```sh
cargo build --release -p eo-render --example pcg_buildings
```

Run the two example-specific commands at the top of
[`pcg_buildings.rs`](eo-render/examples/pcg_buildings.rs). To test Berlin,
pass the optional `target/berlin-map.json` input as described there.
The input is an [OSM API JSON map extract](https://api.openstreetmap.org/api/0.6/map.json?bbox=13.40480,52.51910,13.40640,52.52060)
with apartment outline 23853131 and its three building parts. Keep the
versioned source and its notice together outside Git. The live map can
change. The fixture uses the local tangent frame at 52.52° N, 13.4055° E
and a zero ground datum. Heights from levels and the regional styles are
estimates. © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Retain attribution
and the source offer and share-alike obligations for derived databases
described in the [data guide](../Docs/CITY_DATA_PIPELINE.md).

Region builders pass complete, projected features from
`eo_data::osm_buildings` through `eo_kit::pcg::record`, then
`pipeline::plan_building` and `pcg::cook`. Preserve the source namespace
and key. Subtract the returned origin once in f64. Part index ranges refer
to their own material group, including the collision selection. The
producer revision covers rules, input metadata and geometry. Pin the final
serialized model separately when packaging. No global material slot or
streaming policy is assigned by the producer.

## Tests

```sh
cargo test --release --workspace         # everything; several tests need a GPU and the real data
cargo test --release -p eo-data          # one crate
cargo test --release -p eo-player
cargo test --release -p eo-net -p eo-server
```

For new models, run `cargo test --release -p eo-assets geometry_contract -- --nocapture`
and `cargo test --release -p eo-agents packed_glb::geometry_tests -- --nocapture`.
They discover GLBs under `public/assets/` and installed optional sets, including
compressed people and motions. They check geometry and texture coordinates.
Review matched views of a curve, a hard corner and the asset's level transitions
to check whether intended edges survive and highlights stay continuous.

What the tests cover, in short:

- **Optional assets**: tests that read people, motions, scanned sets, sound,
  sign art or the DEM use `external/` (or the set's variable) and are
  skipped, saying so, when the set is not there; each crate checks that its
  folder defaults to `external/<set>`.
- **Data and assets** (`eo-data`, `eo-assets`): the real files load with the
  expected counts; every GLB matches its manifest digest, and a corrupted or
  truncated file is refused and never cached; cooked models and caches round
  trip exactly. `eo-builtin`: every table read at run time has a built-in
  copy, each copy is the checkout's file and parses.
- **Planners and ports** (`eo-kit`, `eo-street`, `eo-look`, `eo-water`,
  `eo-sim`, `eo-player`): answers compared with the reference fixtures in
  each crate's `data/` folder; byte-identical output when planned again in
  another order and on other threads.
- **Renderer** (`eo-render`, `eo-app`): culling and occlusion agree with a
  CPU reference and never drop an object with a visible pixel; no two levels
  of a building are drawn together; each pixel resolves its own object's
  material, and a planted swap is caught; no building floats or buries an
  entrance; the GPU FFT matches a CPU sum.
- **Sky and light** (`eo-sky`): daylight, night lamps, moon and twilight
  against published illuminance tables and lighting recommendations.
- **Player and network** (`eo-player`, `eo-server`): kerbs climbed, walls
  stop the walker, a long walk and drive over the hills stay on the ground;
  server and client agree bit for bit (with `--structures` on the joined
  street, and with `--tunnels` on the tiles the bores' cuts hollow out:
  `eo-server` `structures`), and a replay lands where the first run did
  however slowly the collision tiles cook (every authoritative step has the
  tiles it reaches resident first: `CollisionWorld::ensure_step_tiles`);
  names, emotes, the sky clock and fast travel reach every client.
- **Grade-separated roads** (`eo-structures`, `eo-street`, `eo-player`,
  `eo-props`): clearance, grade and end heights, meshes and the clearance
  envelope (`eo-structures`); the joins' junction legs, caps and raised and
  lowered stubs (`eo-street` `structure_joins`, `eo-structures` `joins`); a
  car driven through the MacArthur Tunnel (`eo-player` `tunnels`); the bores'
  lights (`eo-props` `tunnels`); the bore's extent (`eo-structures`
  `a_tunnels_bore_is_found_inside_its_walls_from_its_floor_to_its_roof`);
  a car in a bore marked with its depth and lit by the bore, not the sun
  (`eo-agents` `bores`, `eo-render` `agents`).
- **Lit shop windows** (`eo-sky` `shops`, `eo-render` `shop_lights`,
  `shop_lights_gpu`): the trades' hours (a block mixed at 21:00, bars lit to
  02:00), colours and luminances; the kit planner's shop bays light the
  commercial streets from behind their glass, on the kit's floors, alike on
  any thread count; the gather takes open shops, closed ones by their
  security light, none by day or past the reach; a crowded cluster keeps
  every street lamp before a shop light; an open shop lights the walk in
  front of its window, not behind it. Stage N2 (`shop_lights` unit,
  `shop_fronts`, `shop_rooms`): one vacancy rule (a vacant shop never lit
  but by its work light, a front the facade clutter boards up vacant and
  dark, every shop window finding its own shop's front in the rooms' table,
  on the real city with the clutter at level 2); the rooms' table found
  alike on the GPU and the CPU; every trade's room at the night exposure a
  lit room with things in it (its middle at mid tones, real contrast,
  fixtures blown out, little of the pane white), each trade its own, the
  same twice.
- **Frame budget** (`eo-app` `frame_budget`): the real bench, under the
  10 ms budget at the median on the standard paths, no frame over the
  upload budget, and (`--check-max`) every path's worst frame under 10 ms.
  It needs a GPU and a quiet machine; a loaded machine can fail it.

### Known failing tests

The street surface and verge-bank regressions now pass. The release audit
sampled 161,637 roadway positions and 33,583 sidewalk positions across 530
tiles. It found continuous coverage at every sampled position and no terrain
above the road. Both original test thresholds remain in force.

Six tests fail today. They are open defects, not flaky tests; do not
loosen them to make them pass. The three `eo-look` tests came with the
Golden Gate branch and fail on it alone too. The two `eo-app` bench tests
fail on Metal (Apple M5 Ultra), and did before the night-lighting merge
too. The structures joins test has failed since it reached main with
PR #16: the street work merged with it (`cd5ae17d`) broke what it checks.

| Test | What fails |
| --- | --- |
| `eo-look` `atmosphere::cie_sky_tests::the_sky_near_the_horizon_within_the_cie_clear_skies` | Near the horizon the physical sky is brighter than the CIE clear-sky range (up to x1.5 at 5 degrees elevation) |
| `eo-look` `atmosphere::cie_sky_tests::the_sky_gradient_away_from_the_horizon_within_the_cie_clear_skies` | The gradient away from the horizon leaves the CIE range at some sun positions (up to x1.12) |
| `eo-look` `tone::camera::tests::the_virtual_chart_renders_neutral_greys_and_keeps_hues` | The Aces2 camera style keeps 0.80 of the saturated patches' chroma, under the 0.85 the test allows |
| `eo-structures` `joins` `the_joins_rescue_what_they_should_lose_nothing_and_leave_the_street_no_worse` | Three street defects of the street work that came with it (`cd5ae17d`; its Sickles Avenue level was re-taken after the road seams moved that carriageway 0.21 m to meet the one beside it). The Hyde Street bridge over Broadway (chain 120) has no raised street at its south end: 5 cm past its deck end (74.42 m) the only paving is a sidewalk at 67.89 m, seams on or off. It meets its deck with the strict walk yield off (eo-street `plan::set_walk_yield_strict(false)`: a walk keeps its junction guard over any lesser road's mouth, as before `cd5ae17d`). With the road seams on (off: `seams::set_road_seams(false)`), the slip road onto San Jose Avenue at Bosworth Street (SF Rd 31487918, chain 181) meets its deck end 1.06 m above it (69.81 against 68.75 m), and the street with the joins has one more pair of fighting surfaces than without them on the test's 728 tiles (8 to 9; 1 and 1 with the seams off). eo-app has no switch for either setter: their `EO_*` variables went in `c8ed78a3` and no flag replaced them |
| `eo-app` `occlusion_check` (`--bench --occlusion-check`) | One coarse street tile (object 193566, `LOD_STREET_COARSE`, `elevated_sweep` frame 155) that the occlusion-off frame draws is not in the occlusion-on late cull's LOD and frustum set in any of the three histories (649 pixels each). Between two identical frames a few pixels also differ by one f16 step in the HDR scene (2,438 over the 90 cameras and three histories), and 23 single pixels by more than the colour tolerance |
| `eo-app` `frame_budget` (`--check-max`) | The medians pass; the drive's worst frame is over the budget in most runs. Some are 10 to 16 ms of render-thread CPU inside the Metal driver opening a command encoder: its context takes a large allocation, which the system allocator sometimes clears in the kernel (`madvise`; sampled). The frame's first buffer write opens one (the props pump's lamp write, so the time shows as `props_pump`), and `finish` opens the rest. With the app's blocks of 1 MiB and more out of the system allocator (`--no-vm-blocks` puts them back) they fell from 12 in 10 drive runs to 2 in 11. The rest: the count emulation's overflow recoveries (about 4 ms of waiting, with 4 ms of GPU: 9 to 10.3 ms), once a 17 ms `submit`, and GPU frames of 10 to 23 ms whose water-copy timestamp comes back garbled. `fog_elevated_sweep` (mid-path frames split between CPU and GPU, 9.4 to 11.5 ms) and, in single runs, `night_waterfront` (10.7 ms, GPU) and `city_overview` (10.1 ms, mid-path) end near the budget |

The `eo-server` network test
`loss_reorder_and_duplicates_lose_no_input_and_keep_prediction_exact` is
flaky: it passes alone and fails about one run in three when other network
tests load the machine at the same time (a few millimetres of prediction
drift; a joining world may insert its collision tiles in a timing-dependent
order).

### Tests in CI

The Tests workflow runs the tests that need no GPU on GitHub's Linux
runners ([AGENTS.md](../AGENTS.md#tests-in-ci) says when and what). The
list above is the Mac's. On the runner more tests fail, and the renderer's
GPU tests fail for want of an adapter: `scripts/ci/test-expectations.txt`
records each, the defects with their failure messages. Three tests have
time limits the shared runner misses on some runs (eo-street's Lombard and
Vermont switchbacks, eo-water's sea grid and wave plan): CI accepts a miss
with the limit's own message, and a Mac run still holds them to the limit.
A few GPU tests
instead return early and pass when there is no adapter, so in CI they check
nothing and only a Mac runs them: eo-render's
`rt_spike::ray_queries_on_real_city_geometry` (`SKIP: no GPU adapter`) and
eo-ui's `ui_clipper_kiosk_full_lifecycle_blur_purchase_and_dismiss`. The
Metal shader translation checks in eo-render's `cine_post` and
`light_balance` tests (naga's MSL writer) build on macOS only; on Linux
those tests check the WGSL alone.

## Known issues

- The eight failing tests and the flaky network test above.
- The sign-art manifest records the first ZIP of the FHWA Standard Highway
  Signs 2024 Release 3 as the source of six signs (S1-1, W8-1, W11-2,
  W16-7PL, W16-9P, W17-1), but the published first ZIP does not hold them;
  its second ZIP (`..._Vector_Graphics_2-of-2.zip`) does, with the recorded
  SHA-256. So `setup-assets.py` cannot fetch them from the recorded source,
  the sign-art set is incomplete, and the sign atlases keep their drawn
  faces. `tools/fetch-sign-art.mjs` has the same table; correcting it and
  regenerating the manifest with it fixes both.
- Some content and behaviour of the earlier browser game is not ported yet:
  general building interiors, mantling and swimming, the car's full handling
  model, gamepad input in the window, and more. General building interiors
  are not drawn (the furnished house at 21 Beaver Street is the exception);
  their models were removed from the repository and remain in its Git
  history.
- Linux builds are untested. On macOS (Metal) the standard paths run at
  about 11 to 16 ms a frame at the median on an M-series GPU, over the 10 ms
  budget, almost all of it GPU time; the count emulation (above) can miss
  objects for the two or three frames between a list's count outrunning its
  bound and the read-back that sees it (the bench prints how often).
- Several systems are first versions and change often; switches and
  defaults may change between commits.
- The recorded visual-quality verdict is REJECT.

## Performance target

The target is a whole frame under **10 ms** at 1920 x 1080 on a desktop
GPU: the render thread's CPU work and the GPU's work together, with the
simulation, animation and streaming on their own threads, each also
finishing inside the frame period. The budget is split roughly as follows:

| Line | Budget (ms) |
| --- | ---: |
| Static world culling (frustum, LOD, occlusion) | 0.2 |
| Static world draw (buildings, terrain, streets) | 2.0 |
| Cars and props | 0.6 |
| Skinned people | 0.8 |
| Sun shadows | 1.5 |
| Sky, atmosphere, water | 0.6 |
| Post-processing | 1.5 |
| Interface | 0.2 |
| Render thread: encode and submit | 0.5 |
| Render thread: uploads | 0.4 |
| Main thread on the critical path | 0.5 |
| Reserve | 1.0 |

Check it with:

```sh
./target/release/eo-app --bench --check-max     # every path's median, p95 and worst frame under 10 ms
./target/release/eo-app --bench --check-budget  # every path's median under 10 ms
```

Timings are only meaningful on an otherwise idle machine: no build, no other
GPU program. A change that costs frame time should say how much, per bench
path, from matched runs with and without it (use the kill switches).

### Virtual shadow timing

With `--virtual-shadow-maps`, set `EO_LAB_VSM_PAGE_FIRST=1` before launching
to test page lookup before cascade filtering in the split opaque city shaders.
A valid fine page can supply the entire result within 7 m. Between 7 and 9 m
both pages must be valid. The coarse-only range keeps the original cascade
input to the blend. Leave the variable unset or set it to `0` for the original
shader. Use matching shadow settings and scene inputs on both sides.

### Metal frame timing

With `EO_METAL_FRAME_TIMES=1`, add `EO_LAB_FRAME_DETAIL=1` and
`--perf-tags draws,gpu` for phase diagnostics. The `metal_frame` record
adds wall and render-thread CPU intervals from one redraw start to the
next. The `gpu_frame_detail` record uses existing timestamp pairs. Join by
`frame` because readback can trail the encoded frame. Missing endpoints
remain null. Its `passes` lists the passes without a slot of their own
(`eo-render/src/pass_stamps.rs`) in the order they began. They are timed for
this record only. `passes_left_out` counts those past the 64 pairs of a frame. Pass intervals may overlap and the signed gaps between them
may include other work. The extra logging costs CPU time. Leave it off for
ordinary timing comparisons.

`EO_METAL_FRAME_TIMES=1` collects the GPU intervals of Metal command buffers
submitted through wgpu on the render thread. This includes uploads and posed
geometry builds submitted before or during encoding. `union_ms` counts overlaps
once. In rows with `boundary=explicit-main-submit-v1`, `earlier_ms` covers
submissions before the main frame submit. This includes submissions before
encoder creation (`pre_encoder_ms`) and
submissions during encoding and finish (`encode_aux_ms`). `main_submit_ms`
includes writes flushed in the main queue call. `post_submit_ms` includes
subsequent submissions such as a signal before presentation. All four
groups are in the union and can overlap. `span_ms` also includes the gaps.
Work submitted independently on another thread or directly through a platform
API falls outside this scope. Older rows without the boundary marker can
include the main frame in `earlier_ms` when presentation submits a signal.

The bench's `city_cull_lists` reports early and late counts from the existing
GPU readback. With Metal frame timing enabled, it also records each frame
after warmup. `objects_drawn_per_frame` now includes opaque glass and both
near-volume lists, which older reports omitted. These are objects selected
for city lists before draw bounds. Separate cluster commands are excluded.
With the same variable set, `--shots` records `rendering_at_shot_end` beside
each capture. Check attached passes and actor uploads there, then inspect
the image for visibility. For a fitted portrait, `uploaded.walker_id`
identifies the matching held walker when available. The matching draw's
`pose_upload.blink_lr` gives the left and right eyelid morph weights.
Inspect the eyes in the image to assess lid closure and shading.
A still capture cannot verify frame time.

A live host can also take `--sync-capture --capture-lock` at startup.
These controls apply to its still jobs. They wait for the simulation and
feed at each step and empty the pack arenas before settling a pose.
After a successful flush, `--capture-lock` admits kit packs in camera
priority order with tile and rung breaking ties. Each batch holds at most
one pack per configured worker. A slow worker can extend the settle.
The arena and upload budgets stay fixed. Moving frames and live play
keep their normal admission order.

Each file-based still restarts the seeded simulation. Set `"agent_steps": 119`
in a `--shots` entry or a lab shots file to advance traffic and walkers by
119 fixed 60 Hz steps after warm-up. The range is 1 through 600 whole steps
and the default is 120. Explicit counts require both `--sync-capture` and
`--capture-lock`. An incorrect simulation step, late feed or unsettled scene
fails the shot. Check `agents.steps` and `agents.sim_time_s` in the
sidecar. The separate `agent_sim_time_s` control selects the railway timetable.

To compare the nearest walkers, keep camera and `agent_steps` fixed and set
`walker_cap` to 0, 10, 50, 100 or 500. Use `--no-crowd` with a fixed
`walker_pool` such as 640 to seed the same initial pedestrian population
without increasing traffic. A positive pool must cover the cap. Leave
framing and subject selection unset. Check `agents.crowd.active`,
`shortfall` and the per-frame `taa.crowd_gpu` counters before comparing
timings. The cap filters the render feed. It does not reduce simulation
load or guarantee that every selected walker reaches the screen.

The same two fields work in `--clip` with `--sync-capture`. Set
`seconds` to at least 1 to span the warmup and timing window. In a moving
clip the simulation advances as usual. Each published feed takes the
nearest walkers to the current camera. Check each written frame's
`crowd.sim_time_s`, `crowd.active`, `crowd.shortfall` and `crowd.gpu`.
The clip's `crowd.timing` reports 32 rendered frames after 16 warmup
frames. It excludes image readback and is null for short clips, devices
without timestamps and runs where the live resolution controller owns
the queries.

For High 1920×1080 Metal stills at 1× with occlusion and the city class
pipelines, set `EO_LAB_CITY_PROBE=coverage`, `EO_LAB_CITY_PROBE_COPY=1` and
`EO_LAB_CITY_PROBE_SHADED=1` at launch. The early opaque pass writes an
extra face key per pixel. Each still's `taa.city_probe.shot_frame` must
equal `taa.frames`. Under `taa.city_probe.copy.coverage.early_virtualized`,
check for measured pixels and complete object export before attributing
coverage. Late draws, glazing and final compositing are outside this pass.
The diagnostic may omit trailing G-buffer copies to stay within 128 MiB.
Exclude these captures and live samples from performance comparisons.

On a lab shader change, the city draw pipelines, VT readers, feedback
writers and coverage variants rebuild together. A live edit that replaces
only a single pipeline cannot use another build's face keys.

With `EO_GROVE_FRAME_EVIDENCE=1`, offscreen play retains up to six
consecutive city presentations in `rendering.grove_history`. The entries
join the camera, sun caster selection, slot generations and submitted
TLAS descriptors. A gap, a new pool epoch or an unavailable observation
retires the sequence. Check `missing_requested_rt` for demand without a
traced representative. Check `ownership_consistent` for admission and
descriptor mismatches. Page replay counts record submissions. Use shadow
and camera captures to check actual visibility. Leave this diagnostic
unset for timing runs.

To locate a generated facade, add `EO_LAB_CITY_PROBE_BUILDINGS` with up
to 16 comma-separated SF building IDs. The still records the source plan
and proposed camera poses under `kit_sources`. Match the absolute LOD group
and tile to a shaded near kit object in the same shot. Inspect paired
images at the opening to check glazing and reveals. A plan alone cannot
establish visibility.

In `--bench` the extra check charges each CPU frame plus the larger of the
command buffer union and the existing cull-to-post time. Missing timings fail
the extra check. `--check-max` enforces it on every path and `--check-budget`
enforces the median on standard paths. The original pass measurements and
checks remain available. This mode keeps the first attempt at every segment
and disables contention retries. Save the raw results and compare fresh runs.

In `--play` the `[PERF:DRAWS] metal_frame` records identify the redraw that
submitted the work. `wall_ms` and `active_ms` cover the interval to the next
successful redraw, including player input and simulation. The attempt counter
advances even for redraws that abort before rendering. Reject intervals that
include aborted attempts or gaps in attempts or frame IDs. Enable the GPU
and hitch log tags for pass attribution by frame ID. `present_gpu_ms` reports the
separate presentation buffer, which can include display waits. Completion of
that buffer does not guarantee the drawable actually appeared on screen. Use consecutive frames with the requested
render size, fixed scale, full renderer and the intended content visible.
Leave extra redraws after the measured range for asynchronous reads. A
missing GPU sample stays null. The recorder adds no GPU waits.

### Earth Engine live editing and shared performance over MCP

Use `tools/earth_perf_mcp.py` on macOS or Linux with Python 3.9 or newer.
Each harness starts its own stdio adapter. All worktrees on the same Mac
share a queue, one running game and a cursor into its performance log.
A tool call cannot launch a game, build a checkout or execute a shell.
The game listens on a Unix socket in an owner-only directory.

See the [live editor and benchmark adapter guide](tools/earth_perf/README.md) for setup, worker commands and examples.

### The bench bot

The [shared engine](tools/earth_perf/README.md)
runs live comparisons while you edit. Its release worker checks what a pull
request would ship. Run [`tools/one_engine.sh`](tools/one_engine.sh) with
`status` to see both. The `release` section includes the latest PR and nightly results,
even with the game closed.

One [launchd timer](tools/bench-bot.plist.template) starts the installed
worker every five minutes. It checks PRs targeting `main` from a branch in
this repository and an author listed in its config (the owner by default).
It applies the [benchmark selection rules](../AGENTS.md#benchmark-selection) to the diff
from the merge base. The plan command lists paths and resolutions. Mixed
changes combine paths. Unknown runtime files get the five standard paths
at 1080p. Shared `draw.wgsl`, `look_light.wgsl` and `scene.rs` in
`eo-render/src` also get 4K. A single building placement module is
capture-only. Use `no-bench` for other confirmed small placements.

PR body lines `bench-scope: full` and `bench-scope: major` expand
coverage to all standard paths at 1080p or both resolutions respectively.
`bench-args: --subway` adds a feature switch to both sides. Changes to
scope or switches can requeue a head. Docs-only follow-ups reuse the last
matching result.

After PRs, the first available tick from 02:00 to 06:00 local time checks
main at both resolutions once per day. It reuses matching main runs from
that day. See `status` and `results/nightly/<date>/<resolution>/` in
the bot folder for results. The first night establishes the baseline.
The 10 ms budget applies at 1080p. 4K is diagnostic.

1. The worker creates one temporary detached worktree on demand. It
   finishes any missing main measurements there before merging the PR
   head onto main. A conflict stops that comparison. The live watcher
   excludes this worktree. The worker removes it at the end of the tick
   when clean and preserves unexpected edits for inspection.
2. `cargo build --release -p eo-app` there, with one shared
   `CARGO_TARGET_DIR`, so each build is incremental.
3. `eo-app --bench --play-look` twice through `run-eo.sh` (the perf queue:
   one bench at a time on the Mac), per selected resolution and path set.
   The worker marks these runs as release proof (`EO_RUN_FINAL=1`) so the
   launcher admits them even during play. They take a low ticket
   (`EO_RUN_PRIORITY=low`) behind sessions waiting for the GPU. Main is built and benched
   the same way once per main SHA, bench arguments and machine, and its runs
   are reused for every pull request for 48 hours.
4. While each path runs the bot samples `ps` for other programs on the GPU
   (another `eo-app` or GPU test binary using 5 % of a core or more, Blender
   rendering; an `eo-app` below that is waiting in the queue or idle, not
   drawing). A shared path is re-run alone with `--segments` if nothing else
   is drawing when the run ends, and its result replaces the shared one; the
   bot does not wait for another program to end (config `quiet_wait_s`), so a
   path still shared is listed as disturbed.
5. [`tools/bench_ab.py`](tools/bench_ab.py) compares main's runs with the
   head's (taken from `main` once it has the tool, until then from the
   `tools/bench-ab` branch), and the bot posts one comment on the pull
   request with its table, the machine, both SHAs, the commands and the
   disturbed paths. A new push edits the same comment; earlier heads keep a
   one-line summary in it. While a head waits or runs, the comment says so.

A standard 1080p comparison takes about 20-30 minutes when the GPU is free: the incremental
build and two play-look benches of about seven minutes each (most of it the
play-look startup), plus main's two runs when main has moved. Sessions'
benches go first, so it takes longer on a busy day.

```sh
tools/one_engine.sh bench status      # PR history, cached runs and scheduler status
tools/one_engine.sh bench plan        # fetch the next plan without building or posting
tools/one_engine.sh bench pause       # finish the current run and hold new ones
tools/one_engine.sh bench resume
tools/one_engine.sh bench install     # first setup on the owner's Mac
tools/one_engine.sh bench update      # replace the installed worker for the next tick
tools/one_engine.sh bench uninstall   # unload the agent and keep its files
```

The worker keeps `config.json`, `state.json`, `bot.log`, `PAUSE`, the shared
`target/` folder and `results/` under `~/Code/earth/bench-bot`. Set
`BENCH_BOT_HOME` to select another installation. Its lock prevents two
ticks from running together. Interrupted heads can retry up to three
attempts. After editing the worker, use `bench update` to keep the current
schedule and avoid starting an extra tick. The old
[`tools/bench_bot.py`](tools/bench_bot.py) command still works.

Run the release tests with `python3 -I -m unittest discover -s tools/tests -p 'test_bench_bot.py'`
and `python3 -I -m unittest discover -s tools/tests -p 'test_earth_release.py'`.

## Licences

Independent Earth Online code uses [Apache-2.0](../LICENSE).
The [eo-kit PCG grammar](eo-kit/LICENSE.md) contains Modified Code under the
[Unreal Engine EULA](eo-kit/src/grammar/LICENSE.txt), as do the Nanite,
foliage assembly and Lumen adaptations in the [renderer licence map](eo-render/LICENSE.md).
The [agent licence map](eo-agents/LICENSE.md) and renderer licence map
also cover the MetaHuman collection and material adaptations.
The data and assets
the program reads keep their own licences, and the Rust dependencies are
permissively licensed; both are listed in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). OpenStreetMap-derived
data is ODbL 1.0, which is share-alike for derived databases.
