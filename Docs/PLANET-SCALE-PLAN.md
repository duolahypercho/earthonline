# Planet scale: coordinates and streaming

Status: plan only, written 2026-12-03. Nothing here is built. It starts from
the true 1:1 city on branch `world/true-scale-1to1` (uncommitted when this
was written), where the 1.25 ground-plan entries of
`CALIFORNIA_STREET_DEVIATIONS` are `Rejected` and `groundscale::scale()` is
1.0. The graphics work runs in its own loop; this plan covers only where
things are and how they reach the machine.

## Goal

Earth Online covers the whole Earth at true 1:1 scale:

- Any point on the planet can be reached and drawn, from orbit down to the
  street.
- San Francisco stays the surveyed, hand-built island inside a global layer
  cooked from open data.
- The frame stays under 10 ms on every bench path
  ([native/README.md](../native/README.md#performance-target)).
- Disk, memory and load time stay inside stated budgets.

This plan covers five things:

1. Coordinates.
2. Tiling and streaming.
3. Data sources and licences.
4. The order of migration.
5. The risks and the decisions the owner must make.

## Summary

- **The city is not 1:1 yet, even at ground scale 1.0.** The projection
  (`PlanFrame`, `Frame::sf()`, `GlobalFrame`) uses fixed metres per degree:
  110,574 m per degree of latitude (the equator's value) and
  111,320 x cos(lat) m per degree of longitude. Against WGS84 at San
  Francisco's latitude, distances come out short:
  - north-south by 0.377 % (38 m per 10 km);
  - east-west by 0.125 % (13 m per 10 km).

  The ground is also flat: there is no Earth curvature anywhere. At 10 km
  the real ground is 7.8 m below the tangent plane, and at 50 km it is
  196 m below.
- **One truth:** WGS84 positions held in 64-bit numbers. All content is
  cooked in small local frames. The GPU, Rapier and the wire only ever see
  32-bit or fixed-point offsets from a nearby anchor.
- **Tiling:** a global cube-sphere quadtree of cells, from the whole planet
  down to about 140 m. "Build regions" (San Francisco first) keep their own
  conformal plane and today's square 128 m and 256 m tiles. Their detail
  replaces the global cells inside their outline.
- **Cache:** content-addressed, keyed per cell, held to a disk budget with
  LRU eviction. Today there is no bound: 209 GB on 2026-12-03, mostly stale
  versions of one city.
- **Migration:** thirteen steps, P0 to P12, each behind a switch, each with
  a measurement. The first three are fully testable without leaving San
  Francisco.

## Where we start (2026-12-03)

### Coordinates

- **Game metres.** The axes are x east, y up, z south. The origin is
  (37.778, -122.4194), from `sf-city.json` `meta`, read by
  `eo_data::roof_colours::PlanFrame` and `eo_data::Frame`
  (`native/eo-data/src/lib.rs`, `Frame::sf()`).
- **The projection is equirectangular, not a tangent plane.** It is
  `x = (lon - lon0) * m_per_deg_lon` and `z = -(lat - lat0) * m_per_deg_lat`,
  with constants carried over from the earlier browser build. The constants
  are copied into 12 source files:
  - `eo-app/src/audio.rs`
  - `eo-app/src/props/vegetation.rs`
  - `eo-data/src/geo.rs`
  - `eo-data/src/lib.rs`
  - `eo-data/src/roof_colours.rs`
  - `eo-hills/examples/cook/planting.rs`
  - `eo-hills/src/naip.rs`
  - `eo-landmarks/src/rocks/place.rs`
  - `eo-props/examples/ground_plants_find.rs`
  - `eo-render/src/terrain_detail.rs`
  - `eo-streetscape/src/ingest.rs`
  - `eo-water/src/exposure.rs`

  `eo-streetscape`'s worldwide `GlobalFrame::at_lat_lon` uses the same
  constants at any centre. In Amsterdam the north-south error would be
  about 0.6 %.
- **How widely San Francisco is hard-coded** (`eo-*` sources, tests
  included):
  - `Frame::sf()`: 32 call sites in 20 files.
  - `37.77…`: 28 files.
  - `public/data/sf`: 96 lines.
  - `DataPaths::sf()` finds the repository by `sf-city.json.gz`.
- **Fixed places outside the projection:**
  - `eo-look/src/sun.rs` fixes the sun at 37.7749 N, -122.4194 and UTC-7
    all year.
  - Presence viewpoints must lie in lat 37.6..37.9 and lon -122.6..-122.3
    (`eo-net/src/presence.rs`).
  - The server rejects a spawn hint at 20 km or more from the origin
    (`eo-server/src/lib.rs`).
  - The sky's ground albedo is the land cover within 20 km of the origin
    ([native/README.md](../native/README.md), `--sky-ground-light`).
- **Heights.**
  - The 8 m grid `sf-elevation.bin.gz` (`ElevationGrid`) is in NAVD88.
    `NAVD88_TO_GAME_Y` is -1.519 m and `SEA_LEVEL_Y` is -0.55 m.
  - Mean sea level is 0.969 m above NAVD88 there (`eo-data/src/geo.rs`).
  - The grid covers x -9.9..+9.6 km and z -7.5..+10.0 km.
- **Already in place:**
  - `eo-data/src/geo.rs` has WGS84 `ecef`, `geodetic`, `enu_basis` and
    `look_at_camera` in f64.
  - `groundscale::cache_tag()` shows how a world transform enters every
    cache key.
- **Rendering.**
  - `eo-render` `Camera.eye` is an f32 `Vec3` (`eo-render/src/camera.rs`).
  - `Vertex.pos`, `HlodVertex.pos` and `GpuPropInstance.pos` are absolute
    f32 world metres (`scene.rs`, `hlod_bake.rs`, `props.rs`).
  - `draw.wgsl` and 62 other sites multiply absolute positions by
    `frame.view_proj`. There is no origin rebasing.
  - At least 16 of the 130 WGSL files hash or noise absolute world
    positions, for example `weathering.wgsl` `st_noise(world.xz / ...)`.
  - Depth is already reversed-Z `Depth32Float` (`eo-render/src/lib.rs`
    `DEPTH_FORMAT`, `Camera::proj`), which suits a planet. `GAME_FAR_M`
    is 4,200 m.
  - Gameplay keeps the eye in f64 (`eo-player` `CameraView.eye: DVec3`) and
    casts it to f32 when the camera is built (`eo-app/src/play.rs`).
- **Physics.**
  - `eo-player` runs `rapier3d` 0.36.1, the f32 build, with
    `enhanced-determinism` (`eo-player/Cargo.toml`).
  - `Character.position` is a `DVec3` ("Positions are f64; Rapier runs
    f32", `eo-player/src/character.rs`).
  - Colliders are placed in absolute f32 world metres
    (`eo-player/src/world.rs`, `TileKey { x: i32, z: i32 }`, 128 m tiles,
    load and drop at 160 / 260 m).
  - The module doc already foresees this plan: "for a world bigger than f32
    metres allow (the whole Earth) the key gains a region and each region
    its own origin".
- **Simulation.**
  - `eo-sim` keeps agents in f64 (`Fleet.x/z`, `Crowd.x/z`) and road tiles
    of 256 m (`eo-sim/src/network.rs` `TILE_M`, whose doc reads "TILES, NOT
    A CITY").
  - It emits `AgentInstance` positions relative to `AgentBuffer::origin`
    (`eo-sim/src/output.rs`: "centimetre precision anywhere on Earth").
  - The feed undoes this. `eo-agents/src/feed.rs` rebuilds `ox + a.pos` and
    `eo-agents/src/remote.rs` writes `GpuAgent.pos` as absolute f32.
  - `NativeSource` loads all of `sf-city.json.gz` into memory.
- **Network.** `eo-net` is close to zone-ready already:
  - Snapshots quantise position to 1/128 m in i32 "in the zone's frame"
    (`eo-net/src/snapshot.rs` `POS_UNIT`, `QState`).
  - The interest grid's `CellKey` has a `zone: u16` (`eo-net/src/interest.rs`,
    64 m cells).
  - The server's simulation regions also have a `zone: u16`
    (`eo-server/src/regions.rs`, 512 m `REGION_M`), but it is always 0.
  - Prediction checks carry `pos_mm: [i32; 3]`.
  - Corrections send vehicle translation as absolute f32
    (`eo-net/src/wire.rs`).
  - The `Hello` handshake carries the protocol version (11), the ground
    scale in ppm and the structures bits. It carries no world id and no
    data digest (`eo-net/src/proto.rs`).
  - The server loads the whole city once (`eo-server/src/lib.rs`
    `load_with_traffic_plan`). It gives each player a Rapier
    `CollisionWorld` and runs 60 Hz ticks, 20 Hz snapshots and up to
    512 players in one process.

### Tiles and streaming today

| Content | Tile | Where | Streaming |
| --- | --- | --- | --- |
| Kit buildings | 128 m, `(i32, i32)` key, f32 bounds | `eo-render/src/kit.rs` `KIT_TILE_M` | Near 110 / 170 m, mid 520 / 600 m, cooked to disk |
| Streets | 128 m, 4 x 4 super-tiles | `eo-street/src/lib.rs` `STREET_TILE_M`, `eo-render/src/street.rs` | Built at runtime into byte-bounded memory caches (mesh 640 MiB and others), no disk cache |
| HLOD | 256 m cells, 2,048 m districts | `eo-render/src/hlod_bake.rs`, `hlod_district.rs` | Load 1,500 m, drop 1,800 m. Districts stay resident |
| Terrain | 256 m (32 x 8 m) | `eo-render/src/scene.rs` `TILE_CELLS` | Built once at load, not streamed. 32 m coarse level past 1,200 m |
| Far shore | 32 m texels over x -61..+82 km and z -70..+66 km; an outer ring of 128 m texels to about +-130 km; a 400 km skirt | `eo-farshore/src/lib.rs`, `eo-render/src/farshore/outer.rs`, `farshore.rs` | CDLOD on an R16F height texture. The node walk is in f64 and the instances are f32 |
| Collision | 128 m | `eo-player/src/world.rs` | 160 / 260 m around the body |
| Sim roads | 256 m | `eo-sim/src/network.rs` | Tile slabs with free lists |
| Ambient volume | 128 m, `i16` index | `eo-render/src/ambient_bake.rs`, `upload.rs` | Ring around the camera |

All streamed GPU data goes through one `UploadQueue` (`eo-render/src/upload.rs`):

- 4 MiB per frame (`eo-app/src/main.rs` `upload_budget`).
- At most 1 ms per pump.
- A staging ring of up to 12 chunks of 4 MiB.

The arenas are fixed, for example:

- kit: 16 M vertices and 32,768 objects;
- HLOD: 480 atlas pages and 8,192 cells.

There is no global VRAM budget.

### Cache and disk today

The cache folder is `eo_assets::default_cache_dir()`: `EO_NATIVE_CACHE`, or
`native/cache`. The same rule is copied in `eo_hills::cache_dir()` and in
`eo_landmarks` `features::cache_dir`.

Each layer keys its folder by a SHA-256 over these inputs, among others:

- its version;
- its own source text (`KIT_SOURCE_HASH`, the `BAKE_SOURCE` digest);
- the bytes of whole city files (the kit key hashes seven `public/data/sf`
  files);
- option tags.

Any change to code or data starts a new folder for the whole city. Nothing
prunes the cache.

The shared checkout's cache measured 209 GB on 2026-12-03:

| Folder | Size | Notes |
| --- | --- | --- |
| `beaver-house` | 95 GB | |
| `kit-tiles` | 86 GB | 47 key folders of 5.8-8.4 GB each, about 1,880 tile files each |
| `hlod` | 15 GB | 7 keys of 2.1 GB |
| `ambient` | 4.4 GB | |
| `props` | 3.7 GB | |
| `agents` | 3.2 GB | |

One build's complete San Francisco set is on the order of 10-15 GB. The rest
is stale versions.

### Memory today

A study on 2026-11-28/29 measured a steady footprint of about 10 GiB in every
mode:

- GPU: 4.36 GB.
- Street world: 1.56 GB.
- CPU copy of `World.scene`: 0.93 GB.
- Rock library: 0.46 GB.
- Static terrain: 0.35 GB.

Play's look at 1080p reaches about 13 GiB, most of the rise being Metal's
shader scratch. That is for one city at full detail.

## 1. Coordinates

### 1.1 Frames

| Frame | Precision | Axes and origin | Used for |
| --- | --- | --- | --- |
| Geodetic | f64 | WGS84 latitude and longitude, height above the ellipsoid; height above mean sea level through a geoid model (EGM2008) | Import, the map and UI, shot `geo` poses, save files |
| ECEF | f64 | Earth-centred, Earth-fixed | The truth on the CPU: cell anchors, the authoritative player, the render origin |
| Cell frame | f32 (vertices), f64 (anchor) | Origin at the cell's anchor on the ellipsoid. East, up and south at the anchor, so y is up and today's x-east / z-south handedness is kept | Every cooked mesh, collider and placement |
| Region plane | f64 at cook time | A conformal local projection about the region's anchor (transverse Mercator), x east, z south, y the height above mean sea level | The planar builders: the street plan, the kit planner, props, streetscape, the hills cook |
| Render frame | f32 | East, up and south at the render origin, a cell anchor within 1,024 m of the eye | Everything the GPU sees |
| Physics frame | f32 (Rapier) | East, up and south at a physics origin within 1,024 m of the body | Collision, the character, vehicles |

**Why the region plane.**

- Every builder in `eo-street`, `eo-kit`, `eo-props`, `eo-streetscape` and
  `eo-hills` is planar: polygon offsets, junctions, lots, raster cooks.
- A transverse Mercator plane has a scale error of x² / 2R². That is
  2.5 x 10⁻⁵ at 45 km from its centre: 2.5 cm per km, which nobody can see.
- The builders therefore keep working unchanged inside a region of up to
  about 90 km across.
- The cook then lifts each output vertex to true 3D. A plane point plus its
  height above mean sea level becomes latitude, longitude and ellipsoidal
  height, then ECEF, then the cell frame.
- Two regions meet exactly in ECEF. Only the planar work that crosses their
  border has to be matched (section 2.2).

**Why true 3D in cell frames.**

- A rigid transform moves a cell between any two frames exactly, so
  curvature comes for free.
- Inside a 140 m cell the ground falls at most 0.8 mm below the cell's
  tangent plane at its corners. Code that assumes "y is up and the ground is
  a heightfield" stays correct inside a cell.

**What does not survive.** "y is height above sea level everywhere" holds
today across the whole 20 km city. Readers that use it must ask the cell
that holds the point instead of a world-wide grid:

- `ElevationGrid::sample*`;
- `SEA_LEVEL_Y` as a plane;
- `detail_ground::height(x, z)`;
- street-surface queries.

### 1.2 What a position is

| Type | Fields | Where it lives |
| --- | --- | --- |
| `GeoPos` | lat, lon (f64 degrees), h (f64 m above the ellipsoid) | eo-data, a new `planet` module beside `geo.rs` |
| `Ecef` | `DVec3` | eo-data |
| `CellId` | u64: 3 bits of face and 2 bits per level down to level 30, as on the common cube-sphere indexes | eo-data `planet` |
| `CellPos` | `CellId` and a `[f32; 3]` offset in that cell's frame | Cooked content, placements |
| `ZonePos` | a `u16` zone and an `[i32; 3]` offset in 1/128 m | The wire (today's `QState` unit, ±16,777 km) |
| `RenderPos` | `[f32; 3]` in the render frame | GPU buffers only, rebuilt on a rebase |

A zone is a cell anchor that the server names in a zone table. `u16` is
enough for the zones active on one server. The wire stays as it is apart
from the zone table (section 1.7).

### 1.3 Precision budget

The target is 1 mm or better within 100 m of the player, and sub-pixel
everywhere else.

| Distance from the anchor | f32 step | Use |
| --- | --- | --- |
| 140 m (cell half-diagonal) | 15 µm | Cell-local vertices: far below the target |
| 1,024 m (rebase threshold) | 61 µm (0.12 mm past 1,024 m) | Render and physics offsets before a rebase |
| 8-16 km (today's city edge) | 0.98 mm | Today's absolute positions at the city's edge: at the limit |
| 64-128 km (today's far shore) | 7.8 mm | Today's far-shore instances. Sub-pixel there, never near the player |
| 6,400 km (Earth radius) | 0.5 m | Why nothing may stay absolute |

f64 has a step of 0.9 nm at the Earth's radius, which is ample for ECEF
anchors.

**Earth curvature** (drop below the tangent plane, d² / 2R):

| Distance | Drop |
| --- | --- |
| 1 km | 7.8 cm |
| 5 km | 2.0 m |
| 10 km | 7.8 m |
| 20 km | 31 m |
| 50 km | 196 m |

**The horizon** from eye height h is √(2Rh):

| Eye height | Horizon |
| --- | --- |
| 2 m | 5.0 km |
| 100 m | 36 km |
| 1 km | 113 km |
| 10 km | 357 km |

The far plane grows from 4,200 m to the horizon. Reversed-Z f32 depth
handles that range.

A 1,024 m render threshold leaves at most 61 µm of error in an
eye-relative position. That moves a point 0.5 m from the eye by about 0.15
px at 1080p and 52°. A 2 km threshold would be about 0.6 px, too close to
visible for hands, the car interior and photo mode.

### 1.4 Rebasing rules

1. **The render origin** is a cell anchor.
   - It moves when the eye passes 1,024 m from it. The new origin is the
     anchor nearest the eye.
   - The new frame is rotated so that its y is up at the new origin.
   - A rebase rewrites one table of cell offsets: about 10,000 cells x
     32 bytes, a one-off 320 KB upload.
   - It applies the same rigid transform to everything held in world space
     on the GPU:
     - the TAA history's previous view-projection;
     - motion vectors;
     - shadow caches;
     - the probe grid;
     - the ambient volume's ring;
     - the HZB, rebuilt on that frame;
     - the sea's FFT phase origin.
   - There is no rebase per frame, so nothing is uploaded on a frame
     without one.
2. **Procedural shader inputs** (noise, hashes, wind and grime phases) come
   from content-local coordinates, never from render-frame positions.
   - Each cell's table entry carries its region-plane offset. A shader can
     rebuild the region-plane xz, f32-exact to 1 mm within 16 km, so
     today's noise stays continuous across cells.
   - Outside a region, the cell id's hash seeds the noise.
3. **The physics origin** is per body world, since the server already
   gives each player a `CollisionWorld`.
   - It moves at a fixed-step boundary when the body passes 1,024 m from
     it.
   - It moves by a whole number of 128 m tiles inside a region. That
     subtraction is exact in f32 for every representable coordinate, so a
     rebase changes no position bits.
   - Gravity is set to minus the local up at the new origin. Between
     rebases it is off by at most 0.009°, a 0.0015 m/s² sideways pull.
   - Crossing into another region is the only rebase that rotates.
   - Server and client run the same rule on the same input stream, so
     both rebase on the same tick. That keeps `enhanced-determinism`.
4. **The simulation** (`eo-sim`) keeps f64 positions in the region plane.
   - Its tile keys gain a region: `(RegionId, i32, i32)`.
   - Its output stays relative to `AgentBuffer::origin`. The feed passes
     origin minus render origin through in f64, instead of rebuilding
     absolute f32 as `feed.rs` and `remote.rs` do today.
5. **The wire** carries zone-relative fixed point, never absolute ECEF.

### 1.5 Rendering

- `Camera.eye` becomes an f64 `DVec3` in ECEF, or in the region plane while
  inside a region, plus the f32 eye in the render frame.
  - `view` is built from the render-frame eye. The f64 eye only places the
    render origin.
- Cooked vertices are stored relative to their tile's anchor:
  - kit tiles and street tiles relative to the tile's corner or centre;
  - HLOD relative to the cell.

  The object table gains a tile index. The vertex shader computes
  `tile_offset[tile] + local`, where `tile_offset` is the table rewritten on
  a rebase.
  - This is one add in each of the 63 `view_proj * pos` sites, and one
    32-byte lookup per object in the cull.
- The far terrain's CDLOD walk is already in f64 (`farshore.rs`, `DVec3`
  eye). Its instances become render-relative, and later it becomes the
  planet terrain layer (P7).
- The sea is drawn as a surface that follows the curvature: its vertex
  shader drops each point by d² / 2R from the render origin. This matters
  once the far shore curves (P6). Otherwise the curved coast would sink
  under a flat sea at 20 km.

### 1.6 Physics (`eo-player`)

- Keep Rapier in f32 with the rebasing rule above. The alternative is
  `rapier3d-f64`: a new dependency, a slower step, and it would still need
  f32 for the GPU (decision O4).
- Tiles stay 128 m. Inside a region their `TileKey` gains the region. In
  global cells the key is the `CellId` at level 16.
- Colliders are built about the tile anchor, as `world.rs` already does for
  decks, and placed with the tile's rigid transform in the physics frame.
- The heightfield and building prisms come from per-cell sources, not from
  the whole city in memory (`BuildingSet::from_city` and `ElevationGrid`
  today).
- Landmark decks and lifts are installed per tile instead of in every world
  at creation.

### 1.7 Networking (`eo-net`, `eo-server`)

- **Zones.** The server keeps a zone table: `u16` mapped to an anchor
  `CellId` and its frame. A new message announces zones to a client before
  any snapshot that uses them.
  - `QState` (1/128 m, i32) and `CellKey { zone, x, z }` need no change.
  - `Regions.zone`, hard-coded to 0 today, takes the player's zone.
- **Corrections.** Vehicle `translation` becomes zone-relative.
  `write_player_state` already sends the character's position as f64.
- **Handshake.** `Hello` and `Accept` carry a world id:
  - the projection version;
  - the ground and height scale;
  - the root digest of the cell manifest set the server runs.

  A client with other data is refused with the existing
  `DenyReason::World`. This also closes today's gap where only the scale
  and structures bits are compared, never the data.
  - `PROTOCOL_VERSION` goes from 11 to 12.
- **Spawning and travel.**
  - `SpawnHint` and `TravelReply.arrival` become a `ZonePos` or a
    latitude and longitude.
  - The 20 km spawn check becomes "inside a loaded zone".
  - The presence latitude and longitude box goes.
- **Sharding.**
  - One process serves every zone, as today, until a second populated
    region exists.
  - After that, one server per region group, with a handoff at zone
    borders. A body crossing changes its zone id, and the interest grid
    already re-keys by zone (P12).

### 1.8 Sun, sky and time

- `eo-look/src/sun.rs`: the sun is computed for the camera's latitude and
  longitude and UTC. Local time is shown through a time-zone table (the
  IANA tz database is public domain; a crate for it would need approval).
- The sky's regional albedo is taken around the camera, not around the
  origin.
- Weather (`eo-sky`'s marine layer), the ocean spectrum (`eo-water`) and the
  bathymetry are San Francisco content. Other regions get climate and sea
  defaults. That is content work outside this plan, listed as risk R8.

## 2. Tiling and streaming

### 2.1 The global cell tree

**Recommendation:** a cube-sphere quadtree.

- The six faces are projected with the quadratic transform used by common
  open cube-sphere indexes. The largest cell is about 2.1 times the area of
  the smallest, and there is no pole singularity.
- The tree is written in `eo-data` (about 300 lines with tests), with no
  new dependency.
- A cell id is a u64 that sorts along a space-filling curve, so cells near
  each other on Earth are near each other in a file or index.

Approximate cells (average edge from total area / (6 x 4^L)):

| Level | Average edge | Cells on Earth | Matches today's |
| --- | --- | --- | --- |
| 0 | 9,220 km | 6 | |
| 5 | 288 km | 6,144 | |
| 8 | 36 km | 393 k | |
| 10 | 9.0 km | 6.3 M | |
| 12 | 2.25 km | 101 M | HLOD district (2,048 m) |
| 15 | 281 m | 6.4 G | Terrain tile and HLOD cell (256 m) |
| 16 | 141 m | 25.8 G | Kit, street, collision and ambient tile (128 m) |
| 17 | 70 m | 103 G | Nothing cooked. Runtime detail only |

There are about 7.5 billion level-16 cells over land. No layer is cooked for
all of them ahead of time (section 2.4).

**The alternative** is a geodetic quadtree: 2 x 1 roots in latitude and
longitude.

- For: it matches the source rasters, which are latitude-longitude grids.
- Against: cells shrink to slivers toward the poles, and every layer needs
  special cases at high latitude.

Rasters are resampled into cube cells at cook time, so the source grids do
not decide the scheme.

### 2.2 Build regions: the high-detail islands

A build region is a named polygon with its own data, rulebook and region
plane. San Francisco is the first; `us-ca-sf` is already a rulebook id in
`eo-data/src/standards.rs`. San Francisco's polygon is the city and county
boundary plus the two bridges and Yerba Buena and Treasure Islands.

Inside a region, today's systems keep their tiling:

- 128 m kit, street, props and collision tiles;
- 256 m terrain and HLOD tiles;
- 2,048 m districts.

These are all axis-aligned in the region plane. The global layer covers
everything else. It is also every region's horizon: above about level 12,
the planet layer is drawn everywhere, regions included.

**The mask.** The global cells skip their near detail (levels 13 to 16)
wherever the region polygon covers them. A blend band at the polygon's
edge feathers the region's terrain into the global DEM over 480 m, as
`eo-farshore`'s `EDGE_BLEND_M` does today.

**Roads across the border.** Roads are matched by OSM way id and by the
point where the way crosses the polygon. Both sides build from the same
OSM snapshot, and the region builder owns the junction nearest the border.

**Why not re-cut San Francisco into cube cells.** At San Francisco, cube
face 4's cells are skewed and turned against east and north. Re-cutting
would change every tiler (kit, street, props, collision, sim, ambient) from
squares to quads, and invalidate every cooked tile, for no gain inside the
city. The quad tilers are written once for the global layer, which is new
code (decision O2).

**More regions.** A region is added by giving it a polygon, a plane, its
regional sources and its rulebook. The street creator's region rulebooks
([STREET-CREATOR-PLAN.md](STREET-CREATOR-PLAN.md#the-region-rulebook-and-kit))
apply unchanged.

### 2.3 Levels of detail, planet to street

| Ring | Distance, or eye height | Levels | What is drawn | Source of the geometry |
| --- | --- | --- | --- | --- |
| Planet | above about 400 km, or past the horizon | 0-5 | Ellipsoid, terrain at about 5 km, colour, ocean, clouds, night lights | Base install |
| Horizon | 12-400 km | 6-11 | Terrain at 30-500 m, land cover colour, coast | Published cells. Replaces `eo-farshore`'s fixed grids |
| Far | 1.5-12 km | 12-14 | Terrain at 30 m with detail, building massing, major roads | Published cells. In a region: HLOD districts and cells, as today |
| Mid | 0.25-1.5 km | 15 | Buildings with roofs and facade rungs, all roads, tree cards | Cooked on the client from compact sources. In a region: kit mid rung, street flat level, HLOD |
| Near | 0-250 m | 16 | Full kit, street surface, props, collision, full simulation | Cooked on the client. In a region: today's near tier |
| Ground detail | 0-70 m | 17 and finer | Grass, scatter, rocks, clutter, waves | Generated on the GPU each frame |

The ring distances shown are today's defaults: kit 110 / 520 m, street 250
and 1,200 m, HLOD 1,500 m, terrain coarse 1,200 m. They hold inside
regions.

### 2.4 What is cooked where

| Class | Examples | Made by | Shipped how |
| --- | --- | --- | --- |
| **Published** | Terrain heights and normals (levels 0-14), land cover and de-lit colour, coast and water masks, building footprints and heights as compact records, road graphs per cell, per-cell source lists | An offline planet cook (a new crate or tool, decision O3) from the open sources in section 3 | Hashed cell files on an object store or CDN. Levels 0-8 in the base install (decision O7) |
| **Cooked on the client** | Kit buildings from footprint records (`eo-kit`'s planner is deterministic), street surfaces (`eo-streetscape`, `eo-street`), props by rulebook, colliders, sim road tiles | Worker threads, never the render thread | LRU disk cache keyed per cell (section 2.5) |
| **Generated at runtime** | Terrain micro-relief, grass, scatter, rocks, clutter, waves, clouds | GPU passes | Not stored |

**Why not ship the near detail.**

- Today one kit-tiles key holds 5.8-8.4 GB for San Francisco's roughly
  121 km² of land: about 50-70 MB per km².
- At that density the world's built-up land, on the order of a million km²,
  would be tens of petabytes of kit tiles alone.
- The compact sources are orders of magnitude smaller:
  - the OSM planet file is about 80 GB;
  - Overture's buildings are hundreds of GB;
  - 30 m terrain over all land is about 1.7 x 10¹¹ samples, or 170-330 GB
    at 1-2 bytes a sample before the LOD pyramid.

### 2.5 Cache keys and disk budgets

**The key.** Each cached file is
`<layer>/<format-version>/<cell-id-hex>/<inputs-digest>`, where the
inputs digest covers:

- the digests of the per-cell sources that feed that cell (not whole-city
  files);
- the layer's code version;
- the option tags (`groundscale::cache_tag()`, decks, lidar, look switches).

An edit to one street then re-cooks the cells it touches, not the 1,880
tiles of the city.

**The index.** One append-only index file per cache records each entry's
size and last read. There is no database dependency.

**Eviction and budgets.**

- Least recently read goes first, down to the budget, on a worker thread,
  at most N files a frame.
- On startup, every key no current build can produce is collected:
  - a layer's format version that no longer exists;
  - any code version older than the newest three seen on this machine.
- The budget is set by `--cache-budget-gb`, with the same entry allowed in
  `environment.json`.
- The proposed defaults (decision O8):

| Machine | Install | Cell cache | Notes |
| --- | --- | --- | --- |
| Dev Mac (256 GB RAM, about 2-4 TB SSD) | Repository and `external/` | 300 GB | Ends the manual prunes. Bench and capture runs record the cache size before and after |
| Player PC | 20 GB or less: the program, San Francisco's sources and cooked island, planet levels 0-8 (about 5-8 GB) | 40 GB by default, 10-200 GB by setting | Visited cells stay warm. A cold cell is fetched and cooked |

**Every hash folder that exists today** moves under this scheme as the
`region/us-ca-sf/...` layer group:

- `kit-tiles`, `hlod`, `ambient`, `props`, `agents`;
- `farshore`, `skyline-field`, `lidar-massing`, `water`;
- `hills`, `rooms`, `street-maps`, `cc0`, `survey-scan`;
- `beaver-house`.

### 2.6 Streaming policy

The policy follows
[CITY_DATA_PIPELINE.md, Streaming in the native build](CITY_DATA_PIPELINE.md#streaming-in-the-native-build),
extended to cells:

- **Order.** Terrain and coast first, then roads and the sim graph, then
  buildings, then props.
- **Priority.** What the camera sees, then the travel corridor, then the
  rest by distance.
- **Hysteresis.** Every load radius has a larger drop radius, as all of
  today's tiles do.
- **Speed governor.** The finest level asked for at distance d is coarsened
  when d / speed is shorter than the measured time to fetch and cook that
  level.
  - Walking (1.4-5.6 m/s) and city driving keep today's rings.
  - Fly mode (up to 400 m/s, `eo-app/src/fly.rs`) and later aircraft draw
    the far ring until they slow down. They never stall the frame.
- **Upload.** It stays in the 4 MiB-a-frame `UploadQueue`. The cook rate is
  the limit, not the upload.
- **Teleport.** It is a camera cut: levels 0-11 within one second from the
  install or the cache, then the near rings. Play can start once the
  collision tiles under the player are in.

### 2.7 Memory budgets

| Line | Dev Mac (256 GB unified) | Player PC (16 GB RAM, 8 GB VRAM: decision O9) |
| --- | --- | --- |
| World on the GPU (geometry and textures) | 12 GB | 3.5 GB |
| World on the CPU (source records, collision, sim) | 16 GB | 3 GB |
| Cooking and staging workers | 4 GB | 1 GB |
| Whole process, peak footprint | 40 GB or less | 9 GB RAM and 6.5 GB VRAM or less |

Today San Francisco alone takes about 10 GiB steady and 13 GiB in play's
look on a unified-memory Mac. The planet layers must fit inside these
lines, not on top of them.

On the player PC the city's near detail is already near the GPU line.
Residency caps per ring, which do not exist yet, come before any new layer
(P5). Each budget line becomes a counted figure in the perf log, so every
bench run reports it.

## 3. Data

### 3.1 Sources per layer

All the sources below allow commercial use, as the revenue plan requires.
Licences change between releases, so each is checked again at the version
we pin, and recorded in its NOTICE and provenance.

| Layer | Global source | Licence and duty | Regional sources, where better (examples) |
| --- | --- | --- | --- |
| Roads, paths, rail, water areas, land use, names | OpenStreetMap planet or regional extracts | ODbL 1.0: credit "© OpenStreetMap contributors"; share-alike for derived databases | DataSF street survey, bikeways, pavement (PDDL) |
| Building footprints and heights | Overture Maps buildings: OSM merged with machine-learned footprint sets | ODbL as a whole. Some inputs are also CC BY 4.0; follow the release's attribution file | DataSF footprints (PDDL), lidar massing (USGS, public domain) |
| Building heights where there is no tag | GHSL built-up height (European Commission JRC) | CC BY 4.0 | National lidar |
| Terrain (land) | Copernicus DEM GLO-30. Where it is missing, NASADEM (public domain) | Copernicus DEM licence: free of charge, commercial use allowed, a fixed credit line. It is a surface model (it includes buildings and trees) | USGS 3DEP 1 m and 1″ (public domain, already used); other national open lidar |
| Bathymetry | GEBCO global grid (15″); ETOPO 2022 (NOAA) | GEBCO: public domain, acknowledgement required, no claim of endorsement. ETOPO: public domain | NOAA CUDEM (public domain, already used) |
| Geoid (ellipsoid to sea level) | EGM2008 (NGA) | Unrestricted | NAVD88 offsets as today |
| Land cover | ESA WorldCover 10 m | CC BY 4.0 (already used for San Francisco) | NAIP-derived classes (public domain, already used) |
| Ground colour (classified, de-lit, never shown as a photo) | Sentinel-2 L2A | Copernicus data terms: free, commercial use allowed, "Contains modified Copernicus Sentinel data [year]" | NAIP (public domain, already used) |
| Tree canopy height | The global 1 m canopy height map released with the World Resources Institute; the ETH global 10 m canopy height | CC BY 4.0 (verify before use) | USGS lidar trees (already used) |
| Coast and water polygons | OSM coastline water polygons | ODbL | NOAA shoreline |
| Place names, points of interest | OSM; Overture places; GeoNames | ODbL; CDLA-Permissive-2.0; CC BY 4.0 | DataSF |
| Jurisdictions (which rulebook applies) | Overture divisions or geoBoundaries | ODbL; CC BY 4.0 | |

**Excluded:**

- Anything non-commercial or no-derivatives. For example, FABDEM, a
  bare-earth model derived from the Copernicus DEM, is CC BY-NC-SA, and so
  are recent cloudless Sentinel-2 mosaics.
- Google Maps, Google Earth, Street View and their 3D tiles
  ([AGENTS.md](../AGENTS.md#data-and-provenance)).
- Any third party's 3D city meshes.

### 3.2 Licence and attribution duties

- **Per cell.** Every cell manifest lists its sources: id, version, digest,
  licence. The credits screen and the map's corner line are built from the
  sources of the cells on screen. The install's notices file lists them all.
  This extends today's per-file `*.NOTICE.txt` and
  [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- **ODbL share-alike.**
  - The cooked road and building cells are very likely derived databases.
    We would then have to offer them, or the means to rebuild them, under
    ODbL.
  - This extends the street creator's open decision D3 to every
    OSM-derived layer (decision O6).
  - The engine, the look, the hand-built assets and the service stay ours.
    The map data does not.
- **Copernicus** credit lines go on the credits screen and in the notices.
  So does GEBCO's acknowledgement.
- **Overture and OSM** are both share-alike. Keep a record of which cells
  include which.

### 3.3 Vertical datums

| Source | Vertical datum |
| --- | --- |
| Copernicus DEM | EGM2008 |
| NASADEM | EGM96 |
| USGS 3DEP | NAVD88 |
| GEBCO, ETOPO | Mean sea level |

The cook brings each source to ellipsoidal height for the geometry and to
EGM2008 for "sea level". Each region keeps its local offset from mean sea
level, as `NAVD88_TO_GAME_Y` and the 0.969 m mean-sea-level offset do for
San Francisco.

### 3.4 San Francisco as the island

Every cell manifest records a tier per layer, and inside a region polygon
the higher tier wins:

| Tier | Meaning |
| --- | --- |
| S | Surveyed or hand-built |
| R | Regional open data |
| G | Global open data |

**Tier S: San Francisco's survey and hand-built content.**

- DataSF footprints and street survey.
- The Blender buildings and their placement
  (`native/assets/blender-buildings`).
- `eo-landmarks`' bridges, piers and towers.
- The hills cook (`<cache>/hills/*-v1.bin`).
- The lidar trees, the decks, the lithology map, the tree inventory.

None of this changes form. It is re-anchored once: its region plane
becomes the true projection (P1), and its tiles get anchors (P2).

**Tier R in the Bay Area.** `eo-farshore`'s six USGS 1″ tiles, NAIP, CUDEM
and the 1 m DEM become the regional sources of the planet layer around the
city. Marin and the East Bay are what a player sees from San Francisco, so
they are the first ring of the global layer (P7).

**Seams.**

- Terrain blends over the 480 m band.
- Roads are matched by OSM way id.
- Buildings are never drawn twice: global footprints inside the polygon
  are dropped.
- The audit is a height-step and gap report along the whole polygon. The
  Daly City line is the long land border.

## 4. Migration, in order

Each step keeps the city playable:

- It is merged behind its own switch, opt-in first. It becomes the default
  only after matched captures and, where it changes the look, a review
  under [VISUAL_QUALITY_GATE.md](VISUAL_QUALITY_GATE.md).
- Every step reports `eo-app --bench --check-max` with the cost per bench
  path from matched runs with and without its switch, on an idle machine.
- It also reports the A/B of the default path with the switch off.

New bench paths, added in P2 and P7:

| Path | What it checks |
| --- | --- |
| `far_origin` | The `street_walk` path with the whole world moved 6,000 km from the render origin. It proves precision without leaving the city |
| `climb_out` | From Market Street to 10 km altitude |
| `coast_flight` | 100 m/s at 150 m along the coast |
| `orbit` | 400 km altitude |
| Teleport timing | Cold and warm teleport, time to playable |

| Step | What | Switch | Measured |
| --- | --- | --- | --- |
| **P0** One frame module | `eo-data` `planet`: `GeoPos`, `Ecef`, `CellId` (encode, decode, parent, children, neighbours across faces), transverse Mercator, and one `RegionFrame` behind which the 12 copies of the projection constants and the 32 `Frame::sf()` calls are retired. The old equirectangular frame stays as `RegionFrame::legacy_sf()`, so the output is unchanged | None: no output change | Round-trip and cross-face tests. Matched captures show zero changed pixels. Bench unchanged |
| **P1** True projection | San Francisco's region plane becomes transverse Mercator about (37.778, -122.4194) on WGS84. North-south grows 0.377 % and east-west 0.125 %. Positions stored in game metres are converted through latitude and longitude by one tool (shot and capture pose files, spawn points, the landmark anchors in `eo-landmarks/data`, sea plans, critic cards). The projection version enters every cache key | `--no-true-projection` (the legacy frame) | Measured distances against the survey: Golden Gate main span 1,280 m, Market Street, block lengths. Hand-built buildings against their footprints (today they are up to about 0.4 % longer than the plan they stand on). `geo` shots land on the same real places. Bench unchanged |
| **P2** Anchored content and a render origin | Tile-relative vertices for kit, street, HLOD, props, agents and the far shore. A per-tile offset table, the render origin and the rebase rules 1 and 2 (section 1.4). The f64 eye | `--no-render-origin` (absolute f32, as before) | `far_origin` shows no jitter with the switch on and visible jitter with it off. Cost per path from the tile lookup, target 0.05 ms or less. Rebase frame cost (one 320 KB upload), no hitch over 10 ms |
| **P3** Physics and simulation origins | Rule 3 for each `CollisionWorld`. Rule 4 for `eo-sim` tile keys and the agent feed (`feed.rs`, `remote.rs` stay relative). Per-tile sources replace the whole-city `BuildingSet` and `ElevationGrid` in collision | `--no-physics-origin` | `cargo test -p eo-player`: `citywide_approach_drives` gives the same trajectories on and off within 1 mm. A drive across a rebase gives the same result on client and server (`eo-server predict`). Step time |
| **P4** Zones on the wire | The zone table message, zone-relative vehicle corrections, the world id with the manifest digest in `Hello` and `Accept`, `ZonePos` spawn and travel, protocol 12 | The protocol version: both ends must match | `cargo test -p eo-net -p eo-server`. `eo-server bandwidth` on the busy street (bytes per second unchanged within 2 %). `eo-server predict` error unchanged. A mismatched data set is refused with `DenyReason::World` |
| **P5** Bounded cache with per-cell keys | The section 2.5 cache for every layer, the index, collection of stale keys, `--cache-budget-gb`, residency caps per ring with counters in the perf log | `--no-cache-budget` (unbounded, as before) | Cache size after a scripted one-hour tour; cold and warm time to the first settled frame; eviction cost per frame. A budget hit does not add a hitch over 10 ms |
| **P6** Earth curvature | Tiles placed with their rigid transform (tilt and drop), not flat. The sea follows the curvature. The far shore and the horizon at true geometry | `--no-earth-curvature` | Matched captures of the far shore and the sea horizon against the reference photos. The East Bay hills sit 31 m lower at 20 km. Bench unchanged (the transforms already exist after P2) |
| **P7** Planet terrain | The offline planet cook for levels 0-14: terrain, colour, coast and ocean from section 3. A cube-cell CDLOD in place of `eo-farshore`'s fixed grids. Bay Area tier R inside levels 6-14 | `--planet-terrain` (opt-in), later `--no-planet-terrain` | `climb_out`, `coast_flight`, `orbit` under 10 ms. Upload per frame. Disk read per 100 km flown. Base install size. The far-shore captures are no worse than with `eo-farshore` |
| **P8** The island in the planet | San Francisco's polygon masks the global detail. The terrain blend, road matching by way id, no duplicate buildings | `--no-sf-island` (draws the global layer over the city, for comparison) | A seam audit along the polygon: height steps under 5 cm, no gaps, no doubled roads. Captures at the Daly City line and the bridge ends |
| **P9** Sun and time anywhere | Sun and moon from the camera's latitude and longitude and UTC; local time by zone; the sky's ground albedo around the camera | `--no-local-sun` (San Francisco's fixed sun) | Sun azimuth and elevation against an almanac at five cities. Pixel-identical at San Francisco |
| **P10** Global near detail in a pilot | Levels 13-16 cooked on the client from OSM and Overture with the region rulebook: roads (`eo-streetscape`), buildings (`eo-kit`), trees by land cover and canopy height, collision. Pilot: the Bay Area ring, or the street creator's region two (decision O10) | `--planet-detail` (opt-in) | Cook time per cell on a worker (a target set from the first measurement); frame time on new paths in the pilot; resident memory against section 2.7 |
| **P11** Go anywhere | `--spawn lat,lon`, `geo` shots anywhere, the planet map in `eo-ui`, teleport | `--no-planet-map` (the city map) | Teleport time to playable: warm and cold on a stated link. Menus 1.0 ms (`--ui-bench`) |
| **P12** Several servers | One server per region group, handoff at zone borders | Server configuration | Handoff with no visible snap. Bandwidth at the border |

The order matters for these reasons:

- P0 to P2 change nothing a player sees, except P1's true distances. They
  remove the precision ceiling and can be proven inside San Francisco.
- P5 comes before any planet data. Today's cache would fill a disk with the
  planet in days.
- P6 waits for P2 because curvature is only a transform once tiles have
  anchors.

## 5. Risks

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | P1 moves every position by up to about 40 m at the city's edge. Everything stored in game metres has to move with it: capture poses, critic cards, spawn points, landmark anchors, sea plans, before-and-after sets. Matched comparisons across P1 would be invalid | One conversion tool, run once. Pose files keep a `geo` form wherever they can. Every before/after pair is taken on one side of P1. Any comparison across P1 is labelled as such |
| R2 | Hand-built buildings and landmarks were fitted to the slightly short plan. At true scale their surroundings grow by 0.1-0.4 % | P1's audit lists every fitted record (`GroundPlan`'s `PlanReport` already measures front-edge offsets) |
| R3 | The GPU-driven pipeline (one arena, one object table, GPU cull, HZB, probe grid, shadow caches, far bake) assumes absolute positions in many places, and at least 16 shaders hash world positions | P2's `far_origin` path finds them all. The switch keeps the old path until the new one is pixel-equal at the origin |
| R4 | Determinism across a physics rebase between client and server | Rebase only at a fixed-step boundary, by the same rule on both sides. Tests drive across a rebase, as in P3 |
| R5 | Global data quality: Copernicus is a surface model (trees and roofs in the "ground"); building heights are sparse; OSM lane and width tags are often missing | Global near detail is opt-in until a region's coverage report is good. Surface-model artefacts are cut under building footprints and smoothed under canopy |
| R6 | ODbL share-alike on cooked cells; attribution on every frame that shows the data | Decision O6 before anything ships. Credits are built per cell |
| R7 | Hosting and egress cost of serving cells to players | Planet levels 0-8 in the install, the rest by need. The cost per player-hour is measured on the P7 pilot (decision O7) |
| R8 | Everything about San Francisco that is not coordinates: the marine layer, the sea spectrum, the bathymetry, the rulebook, the sounds | Each system takes a region-default path outside San Francisco. This is content work after this plan |
| R9 | The frame budget. The planet layer adds draws at the horizon while the city keeps its own | The planet layer replaces `eo-farshore`'s draws inside the static-world line (2.0 ms), not on top. P7's paths are judged against it |
| R10 | Memory on a mid-range PC. Today's city alone is near the line | P5's residency caps come first. A quality tier sets the ring radii |

## 6. Decisions needed from the owner

| # | Decision | Recommendation | Why it needs the owner |
| --- | --- | --- | --- |
| O1 | Adopt the true projection (P1): the city grows 0.377 % north-south and 0.125 % east-west, and every stored game-metre position is converted | Yes. "True SF 1:1" is not true without it | It moves the whole world and invalidates matched sets across the change |
| O2 | Tiling: global cube cells, with San Francisco kept as a planar island on its square tiles | Yes. Re-cutting San Francisco into cube cells buys nothing in the city | It sets the shape of every future layer |
| O3 | Where the planet code lives: the `CellId` and frames in `eo-data`, and the planet cook and layers in a new workspace crate (`eo-planet`) or inside `eo-farshore` | A new crate. `eo-farshore` stays the regional terrain reader until P7 replaces its grids | New crates and dependencies need approval ([AGENTS.md](../AGENTS.md#stop-and-ask)) |
| O4 | Physics stays f32 Rapier with rebasing, rather than `rapier3d-f64` | f32 with rebasing | A dependency change, and determinism and speed |
| O5 | Allow Overture buildings (which merge machine-learned footprint sets, including one from a large search company), the Copernicus DEM with its credit line, and Sentinel-2-derived colour | Yes to all three, each recorded with its licence | Data source policy ([AGENTS.md](../AGENTS.md#data-and-provenance) bans one company's map products. These are separate open datasets, but the owner should say so) |
| O6 | How ODbL applies to cooked road and building cells in a commercial game (the street creator's D3, extended) | Legal review before P10 ships anything | Licence and business risk |
| O7 | Who serves the planet cells (object store or CDN), and whether play away from the island needs a connection | An object store behind a CDN. Planet levels 0-8 in the install, play offline in visited cells | Running cost and the product |
| O8 | Disk budgets: player cache 40 GB by default, install 20 GB or less, dev cache 300 GB with automatic collection | As stated | It ends the manual purges and sets what players need |
| O9 | The minimum player PC: 16 GB RAM, 8 GB VRAM, an SSD | As stated | It sets every residency cap |
| O10 | The pilot after San Francisco: the Bay Area ring (seen from the city) or the street creator's region two | The Bay Area ring: its far shore is already visible and cooked | It decides the data and rulebook work of P10 |
| O11 | Scope: street level everywhere (P10 everywhere), or a planet to fly over with detailed islands only | Islands first. Street level elsewhere only after the P10 pilot's numbers | It is the largest cost in the plan |

## 7. The next deliverable

P0 and two reports, all in San Francisco:

1. The `planet` module with its tests, and the 12 constant copies and the
   32 `Frame::sf()` calls behind one `RegionFrame`. Proven by matched
   captures with zero changed pixels and an unchanged bench.
2. The list of every position stored in game metres that P1 must convert,
   with a dry run of the conversion and the distances it fixes.
3. The `far_origin` bench path on today's build, showing the jitter P2
   removes, so the problem is measured before it is fixed.
