# Vehicle playtest and release verification

The game code in this pass is `e76e6b81`. The following commit, `2ab7ce79`, changes the controls and switch documentation. The new roadway replay, vehicle scenes and corridor captures ran from a clean release checkout. The bicycle and glazing comparisons identify their own code revisions in their source records.

## Fresh installation

The macOS arm64 zip was extracted into a new directory. The bundled launcher lists 821 optional files in four pinned manifests, totaling 864.6 MB. The first installation fetched and verified all four packs from their published sources. A deliberately damaged file was restored on a subsequent run. The final archive reused these individually verified downloads. With the source checkout, build directory and network access denied, its launcher rechecked all 821 files with zero requests, the packaged bicycle simulation finished, and both stations decoded nonzero stereo samples from both credited tracks. The launcher's archive test also checks Unix executable bits before extraction.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| macOS arm64 playtest zip | 529094647 | `29ec9afe47af90447145ee02c4aceebe2b8091a17cf13866d4f9c945c6ad9951` |
| eo-app in this archive | 83349848 | `aab933cd9ecac167fd6caa01c8501e9aa8308662b9dae89f2ecfc9264cdd3a10` |

On macOS, run `./play-vehicles.command` from the unpacked folder. Windows has `play-vehicles.bat` and Linux has `./play-vehicles.sh`. The street start puts the player beside a bicycle and car. Use `--drive-boat` for the marina and `--bicycle-color red` or `--bicycle-color blue` for an explicit frame color. Press F to enter or board. Walk to a boat's wheel and press F to take the helm. In a moving car, hold S to brake, keeping it held to select reverse near rest.

```sh
scripts/release/package.sh macos-arm64 release-out
python3 scripts/release/check-package.py release-out/EarthOnline-e76e6b81-macos-arm64.zip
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

The release build, asset lock, whitespace check and nine-file Blender reproduction passed. Blender 5.3.0 independently rebuilt eight walkable boat GLBs plus their provenance byte-for-byte. The asset lock contains 251 entries and 244 distinct objects. The release renderer unit suite passed 446 tests with one ignored. All 89 agent tests passed. The separate simulation suite passed 208 tests. Four palm tests verified surveyed positions, species proportions and the original triangle count.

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

## Corridor

The Ferry Building run contains nine 2560 × 1440 stills for seven categories, including three character poses, and one moving category. The off/on pairs use the same clean binary, camera, world time, weather, population and look settings apart from the two named feature switches. All stills settled and all eight categories met the native capture checks. The 30-second path travels 168 m at 5.6 m/s and crosses a 128 m tile boundary at 15 s. The quick public preview samples the 30 Hz image sequence. Native capture speed includes GPU readback and PNG I/O.

The daylight comparison removes the diagonal cosmetic grid from the tram track bed. In drizzle, the surface keeps its kerb-aligned joints and the stains extend across them. Daytime palms have split, tapered ranks at the existing triangle count. At 21:00, repeating office strips and the bright road patch remain visible, and nearby pedestrians have low contrast. A few pedestrians gather at the curb. The formal AAA quality verdict is **REJECT**. Only the independent procedure in the project's visual gate can change it.

```sh
eo-app --scene-cards --play-look --vehicle-occupants --card8-fps 30 --no-palm-leaflets --no-walk-scoring --out control
eo-app --scene-cards --play-look --vehicle-occupants --card8-fps 30 --palm-leaflets --walk-scoring --out candidate
```
