# Verification for the vehicle pull request

The comparison uses `a24e1ca6` and `5ee4419f` in the release profile. The final commit changes the geometry camera used by the terrain shader. The driving and boarding checks ran at `2728b515`, before the last shader-only commits.

## Commands and results

| Check | Result |
| --- | --- |
| `cargo build --release --offline` | Passed at `5ee4419f`. |
| `cargo test --release --offline --no-fail-fast -p eo-player -p eo-net -p eo-server -p eo-render -p eo-app` | 1,096 passed, 2 failed, 4 ignored. The frame-time and Metal image checks were then rerun on the final revision. |
| `cargo test --release --offline -p eo-render --lib` | Final revision, 446 passed, 0 failed, 1 ignored. |
| `cargo test --release --offline -p eo-app --bin eo-app the_play_looks_population_runs_and_draws_as_on_main_with_the_switches_off -- --nocapture` | The simulation and drawing fingerprints match six checkpoints, sampled every 150 ticks on clean main. [Fingerprints and object counts](population.json) |
| `npm run verify:asset-lock` and `git diff --check origin/main...HEAD` | Passed. |
| `eo-app --bench --check-max` | 10 of 19 paths exceeded the worst-frame budget before and 12 after. The host was shared. [Every camera and delta](frames.md) |
| `eo-app --bench --segments kit_street` | Five matched pairs. Median instance bytes among the twelve slowest frames per run went from 25,248 to 0. [Raw samples](measurements.json) |
| `eo-app --bench --occlusion-check` | 90 cameras with three visibility histories. Every visible object was drawn in both runs. Over-threshold display pixels totaled 11,816 before and 2,526 after. Exact HDR differences totaled 23,765 before and 9,533 after. [Results by path and off-against-off controls](occlusion.json) |

The failed tests were `standard_paths_stay_under_10ms_median` and `occlusion_never_culls_a_visible_object_on_any_bench_path`.

## Game checks

The downloaded macOS package verified all 821 installed vehicle-playtest files with network and source access blocked. Its GitHub test-merge commit has the same file tree as the PR head. The packaged binary replayed all 390 ticks exactly, stayed on four wheels for every tick, and took at most 0.063 ms per physics step. [Download hashes and replay data](download.json)

The recorded 100 km/h lane change, angled traffic impact and brake-through-reverse sequence reproduced 390 ticks. The player rose 2.8 cm and the other car rose 9.1 cm. The van handoff took 1.80 s, the player reached the fishing helm at 4.62 s, and the blue bicycle mounted in 0.87 s. The resident drove 8.96 m and both hands tracked the steering wheel. [Download the original input trace](../remediation/keyboard-trace.json) and save it as `keyboard_drive.trace.json` to reproduce the replay. The 2 ms player-step maximum was exceeded in the highway, van and dock runs on this machine. [Native timings and traces](play.json)

```sh
eo-app --play --bench --no-render --replay-physics keyboard_drive.trace.json --no-structures --no-tunnels
eo-app --play --bench --segments van_kerb,fishing_dock,npc_turn --vehicle-entry --vehicle-occupants --boat-interiors --width 960 --height 540 --time-of-day 13 --no-crowd --no-structures --no-tunnels
eo-app --play --bench --segments bicycle_ride --ride-bicycle --bicycle-color blue --vehicle-entry --vehicle-occupants --width 960 --height 540 --time-of-day 13 --no-crowd --no-structures --no-tunnels
```

## Visual checks

Two fresh starts at each revision used identical cameras, render settings, clocks and weather. The street crossing runs at 2560 × 1440. The downtown and hillside view runs at 1600 × 900. The original PNG hashes and camera settings are recorded for both pairs. [Capture manifest](camera.json)

The office facade shows illuminated ceilings and interior partitions. Pedestrians on the far side of the street remain faint, and the strongest headlights still leave a bright pool on the road. The daylight pair covers the surveyed hillside from the elevated route. Several foreground rooftops have little surface detail. The native visual gate requires an independent blind review. The recorded AAA verdict remains **REJECT**.

```sh
eo-app --scene-cards --shots-only card6-night-street --play-look --vehicle-occupants --palm-leaflets --walk-scoring
eo-app --shots hill.shots.json --width 1600 --height 900
```

[Held daytime shot definition](hill.shots.json) · [Night detail crops](night-details.jpg) · [Night crossing](night-overview.jpg) · [Daytime comparison](hill-comparison.jpg) · [Original PNGs before](before) · [Original PNGs after](after)
