# Vehicle integration verification

PR head `580750df` against main `cf1c3826`. The runs used the native release profile on an Apple M5 Ultra with the optional people, motion and radio packs installed. Test counts use the outer Cargo harness result for each target, including fixtures that launch a subprocess.

## Release tests

| Scope | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: |
| Player, agents, network, server, audio, renderer and simulation | 1,164 | 1 | 2 |
| Native application | 269 | 3 | 2 |
| Interface | 14 | 0 | 0 |
| **Total** | **1,447** | **4** | **4** |

Commands ran from `native/` on the PR.

```sh
cargo build --release --offline
cargo test --release --offline --no-fail-fast -p eo-player -p eo-agents -p eo-net -p eo-server -p eo-audio -p eo-render -p eo-sim
cargo test --release --offline -p eo-app --no-fail-fast
cargo test --release --offline -p eo-ui
```

The focused vehicle fixtures passed independently.

```sh
cargo test --release --offline -p eo-player --test fleet_dynamics --test boat_control --test bicycle --test high_speed_impacts --test harbour
cargo test --release --offline -p eo-agents --test vehicle_occupants
cargo test --release --offline -p eo-app boarding::tests
cargo test --release --offline -p eo-audio radio
```

### Failing tests

- `draw_ranges::tests::every_slot_the_gpu_cull_fills_is_in_a_range`
- `agents::tests::the_play_looks_population_runs_and_draws_as_on_main_with_the_switches_off`
- `standard_paths_stay_under_10ms_median`
- `occlusion_never_culls_a_visible_object_on_any_bench_path`

The feature-off population test was also run in a detached, clean checkout of main. The six recorded simulation and rendering hash pairs matched between the two builds. Both differed from the test’s expected values.

The draw-range test also failed during the full renderer unit suite on clean main. Both versions reported a missing `lights_streaks` shader entry point. The same test passed in isolation on both versions. The application’s frame-budget and occlusion failures on Metal are recorded in `native/README.md` under “Known failing tests”.

The baseline checks used these commands from a separate checkout of main. The population and isolated draw-range commands were repeated on the PR.

```sh
cargo test --release --offline -p eo-app the_play_looks_population_runs_and_draws_as_on_main_with_the_switches_off -- --nocapture
cargo test --release --offline -p eo-render --lib
cargo test --release --offline -p eo-render --lib draw_ranges::tests::every_slot_the_gpu_cull_fills_is_in_a_range -- --nocapture
```

The hosted Linux x64, macOS arm64 and Windows x64 PR builds passed.

## Playback

| Route | Frames rendered | Ticks to control |
| --- | ---: | ---: |
| `car_access` | 450 | 110 |
| `boat_access` | 150 | 39 |
| `boat_board` | 150 | 103 |
| `npc_driver` | 90 | Stationary resident fixture |
| `bicycle_mount` | 220 | 52 |

```sh
eo-app --play --bench --segments car_access,boat_board,boat_access,bicycle_mount,npc_driver --capture --width 960 --height 540 --time-of-day 13 --no-structures --no-tunnels --no-crowd --boat-interiors --vehicle-entry --vehicle-occupants --ride-bicycle --bicycle-color teal
```

The feature comparison uses the same PR release with `--no-vehicle-entry --no-vehicle-occupants --no-bicycle` and the same boat interiors, camera, viewport and time. The separate street-driving comparison uses clean main and PR head at frame zero. [Interaction captures](interactions/) · [Entry timing](entry-times.md) · [Frame times](frame-times.md)

## Assets

Blender 5.3.0 reproduced all eight walkable hull GLBs, three bicycle LODs and both provenance records byte-for-byte. These commands ran at the repository root.

```sh
blender -b --threads 2 --factory-startup --python-exit-code 1 --python scripts/assets/build-boat-interiors.py -- --output /tmp/boat-check
blender -b --threads 2 --factory-startup --python-exit-code 1 --python scripts/assets/build-commuter-bicycle.py -- --out /tmp/bicycle-check
npm run verify:asset-lock
git diff --check origin/main...HEAD
```

The asset lock verified 251 entries. The repository’s recorded AAA visual-quality verdict is **REJECT**.
