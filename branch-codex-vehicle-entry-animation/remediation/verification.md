# Vehicle playtest and release verification

The final release is `a24e1ca6`. The highway, entry scenes and corridor use the clean `e76e6b81` release. Commit `2ab7ce79` clarified the controls, and the final commit marks the two close motor-yacht instrument panels. The installed-driver playback and all frame-cost tables use the final release. The bicycle and glazing comparisons identify their own code revisions in their source records.

## Fresh installation

The macOS arm64 zip was extracted into a new directory. The bundled launcher lists 821 optional files in four pinned manifests, totaling 864.6 MB. The first installation fetched and verified all four packs from their published sources. A deliberately damaged file was restored on a subsequent run. The final archive reused these individually verified downloads. With the source checkout, build directory and network access denied, its launcher rechecked all 821 files with zero requests, the packaged bicycle completed its ride and both stations decoded nonzero stereo samples from both credited tracks. The installed build also drew a stationary resident for 90 frames and a moving, steering resident for 150 frames. [Installed resident measurements](installed-drivers.json) The launcher's archive test also checks Unix executable bits before extraction.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| macOS arm64 playtest zip | 529106914 | `18d2286ef74a4faae5af6177e8d2dbd6a632e7840f8a1a6e229f409658046d04` |
| eo-app in this archive | 83357960 | `86ecb91cf6b0b2818ac35d65d70db12d49fe5fdb524348eaccee9c54d7f6e6a6` |

On macOS, run `./play-vehicles.command` from the unpacked folder. Windows has `play-vehicles.bat` and Linux has `./play-vehicles.sh`. The street start puts the player beside a bicycle and car. Use `--drive-boat` for the marina and `--bicycle-color red` or `--bicycle-color blue` for an explicit frame color. Press F to enter or board. Walk to a boat's wheel and press F to take the helm. In a moving car, hold S to brake, keeping it held to select reverse near rest.

```sh
scripts/release/package.sh macos-arm64 release-out
python3 scripts/release/check-package.py release-out/EarthOnline-a24e1ca6-macos-arm64.zip
./play-vehicles.command --dry-run
./play-vehicles.command --install-only
```

## Rendered interactions

| Scenario | Native result |
| --- | --- |
| Keyboard lane change, impact and reverse | Started at 100 km/h. Left input produced +10.77°/s of yaw, countersteer produced −3.53°/s. After the angled traffic impact the player car rose at most 2.8 cm and the other car 9.1 cm. All four player wheels stayed grounded across the 390 sampled ticks. S braked to near rest at tick 158, selected reverse at 0.217 m/s on tick 161 and reached −6.23 m/s. |
| Tall van beside a surveyed kerb | Car parked beside a measured kerb, with about 18 cm between its passenger side and the kerb face. Door opens for entry and exit. Driving handoff at tick 108, 1.80 s. |
| Fishing boat from a floating dock | Starts on a collision-backed marina dock. The avatar reaches the deck at tick 96, walks the exported cabin route, then takes the working helm at tick 276. The first observed helm state is tick 277, 4.62 s. |
| Moving resident driver | The assigned resident is drawn over 150 frames of a controlled 8.96 m arc. The wheel reached 13.78° and the driver's hands turned with it. |
| Bicycle | A 435-tick ride mounts, pedals, steers both ways, brakes and dismounts. Red and blue capture runs each have 318 fully seated frames. Maximum standard-avatar grip and pedal errors were 18.1 mm and 1.6 mm. The selectable civilian stayed within 0.3 mm at both contacts. |
| Boat fleet | Of the eight hand-built watercraft, six have clear cabin glazing and two have open riding positions. Motor, fishing and sailing helms use their authored positions. Both sailing hulls move under auxiliary power with sails furled. |

The fully seated bicycle numbers use palm and shoe markers against the controls in the uploaded rider pose. A separate release microbenchmark used 20 blocks of 3,000 pose samples. Fitting the one selectable local player's pose added a median 1.56 μs per sample. Nearby NPCs use baked animation. The optional avatar check covered the five available civilian rigs. The two optional motorcycle-demo rigs shared an unavailable upstream motion pack.

The highway trace was recorded and replayed against the fixed-step simulation. `--replay-physics` selects the recorded route and plays the saved inputs and checks contacts, quantized position and velocity at every tick. The resident turn uses a controlled path through the real render feed. The van, dock walk and moving resident films are observed demonstrations. The wheelhouse comparison and bicycle repair include separately labeled, camera-matched before and after views.

```sh
eo-app --play --bench --segments keyboard_drive --no-render --record-physics --no-structures --no-tunnels --out capture/record
eo-app --play --bench --replay-physics capture/record/keyboard_drive.trace.json --capture --capture-every 5 --width 960 --height 540 --time-of-day 13 --no-crowd --no-structures --no-tunnels
eo-app --play --bench --segments van_kerb,fishing_dock,npc_turn --capture --capture-every 4 --vehicle-entry --vehicle-occupants --boat-interiors --width 960 --height 540 --time-of-day 13 --no-crowd --no-structures --no-tunnels
eo-app --play --bench --segments car_access,boat_access,fishing_board,fishing_helm,sail_helm --vehicle van --frames 150 --vehicle-entry --vehicle-occupants --boat-interiors --width 960 --height 540 --time-of-day 13 --no-crowd --no-structures --no-tunnels
eo-app --play --bench --segments bicycle_ride --vehicle-entry --vehicle-occupants --ride-bicycle --bicycle-color blue --capture --capture-every 4 --width 1280 --height 720 --time-of-day 13 --no-crowd --no-structures --no-tunnels
```

## Tests and provenance

The nine-crate release run reported 1,417 passed, three failed and four ignored. The separate simulation suite adds 208 passes, for 1,625 passes across the ten crates. The release build, asset lock, whitespace check and nine-file Blender reproduction passed. Blender 5.3.0 independently rebuilt eight walkable boat GLBs plus their provenance byte-for-byte. The asset lock contains 251 entries and 244 distinct objects. The release renderer unit suite passed 446 tests with one ignored. All 89 agent tests passed. Four palm tests verified surveyed positions, species proportions and the original triangle count.

```sh
cargo build --release --offline
cargo test --release --offline --no-fail-fast -p eo-player -p eo-agents -p eo-landmarks -p eo-render -p eo-net -p eo-server -p eo-ui -p eo-audio -p eo-app
cargo test --release --offline -p eo-sim
cargo test --release --offline -p eo-render --lib
cargo test --release --offline -p eo-agents --test vehicle_occupants
cargo test --release --offline -p eo-landmarks --lib palms::tests
blender -b --threads 2 --factory-startup --python-exit-code 1 --python scripts/assets/build-boat-interiors.py -- --output boat-check
npm run verify:asset-lock
git diff --check origin/main...HEAD
```

The feature-off population test produced the same six simulation/render hash pairs on clean main as on this branch. Both differed from the test's stored values. The Metal occlusion and frame-budget tests also failed. The renderer unit-suite draw-range failure reported in the earlier review has been repaired. The repository's existing thresholds and population fingerprints are intact.

## Fleet size and instrument faces

The Blender workshop contains eight collections, each with its own hull and individual fittings. The complete longitudinal mesh extents in metres are 3.37 for the personal watercraft, 10.52 for the sailing yachts, 12.68 for the fishing boats and 13.28 for the motor yachts. Bounding boxes include projecting equipment. Deck collision, access points, clearances and all eight sets of routes match the exported physical geometry. There are five routes per motor yacht, four per sailing yacht, two per fishing boat and one aft access point per personal watercraft. The real character controller and close-model loader passed their focused tests on the final export. [Dimensions and source hashes](fleet-scale.json)

The two fishing boats have separately modeled drinkware, including a rolled enamel rim and handle, a collapsible cup, a steel flask and a spouted coffee pot. The motor-yacht panels identify RPM, fuel and oil pressure in the skipper's direction of view. The original strokes mark a 0–4,000 RPM diesel tachometer, E–½–F fuel gauge and 0–80 psi oil gauge. The scales follow the manufacturer's published instrument ranges. On each yacht the close export adds 272 triangles and 18,144 bytes. The printed scales and displayed positions are static. [Instrument range reference](https://fariabeede.com/site_manuals/Faria_Beede-fm-002-0001-catalog-2020-Aftermarket.pdf#page=13) · [Matched Blender instrument views](yacht-dials.jpg) · [In-game helm at the driving handoff](yacht-helm-in-game.jpg) · [Fishing-boat fittings](boat-cabin-fittings.jpg)

The final eight GLBs and their provenance matched a second independent Blender build byte-for-byte. All recorded hull bounds and collision, boarding and helm records match the preceding export. Both loader tests and all eight boat-control tests passed against the final data.

## Corridor

The corridor ran with the optional scanned-surface set installed. Its startup loaded 51 material sets. The four vehicle-launcher packs cover people, movement and radio, and the unpacked vehicle check used the built-in surface fallback.

The Ferry Building run contains nine 2560 × 1440 stills for seven categories, including three character poses, and one moving category. The off/on pairs use the same clean binary, camera, world time, weather, population and look settings apart from the two named feature switches. All stills settled and all eight categories met the native capture checks. The 30-second path travels 168 m at 5.6 m/s and crosses a 128 m tile boundary at 15 s. The quick public preview samples the 30 Hz image sequence. Native capture speed includes GPU readback and PNG I/O.

The daylight comparison removes the diagonal cosmetic grid from the tram track bed. In drizzle, the surface keeps its kerb-aligned joints and the stains extend across them. Daytime palms have split, tapered ranks at the existing triangle count. At 21:00, repeating office strips and the bright road patch remain visible, and nearby pedestrians have low contrast. A few pedestrians gather at the curb. The formal AAA quality verdict is **REJECT**. Only the independent procedure in the project's visual gate can change it.

```sh
eo-app --scene-cards --play-look --vehicle-occupants --card8-fps 30 --no-palm-leaflets --no-walk-scoring --out control
eo-app --scene-cards --play-look --vehicle-occupants --card8-fps 30 --palm-leaflets --walk-scoring --out candidate
```

A second matched run saved every simulation frame of both 30-second clips, with 1,801 indexed sources per side including the endpoint. Each 2560 × 1440 review movie plays 1,800 frames at 60 FPS and crosses the tile boundary at 15 s. All scene categories are present. Five locally prepared, randomly labeled review packets contain the nine full-resolution stills and movie on each side and a blank score form. No reviewers were contacted and no scores have been collected.

```sh
eo-app --scene-cards --shots-only card8-traversal --play-look --vehicle-occupants --card8-fps 60 --no-palm-leaflets --no-walk-scoring --out control-60
eo-app --scene-cards --shots-only card8-traversal --play-look --vehicle-occupants --card8-fps 60 --palm-leaflets --walk-scoring --out candidate-60
```

The archive supplied the regular fleet for the driver and bicycle playtests. The two optional traffic bodies named `roboCab` and `urbanUtility` have catalog receipts without shipped mesh files, so traffic uses the available bodies. [Installed-game captures](installed-resident.jpg)

The five-run controlled cabin measurements and the complete on/off city benchmark use the same `a24e1ca6` release on this shared Mac. [Frame costs for all 19 city paths](frame-times.md) · [Measurements](measurements.json)
