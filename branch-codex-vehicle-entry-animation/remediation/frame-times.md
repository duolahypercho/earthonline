# Completed frames at 1920 × 1080

The native release at `a24e1ca6` used an Apple M5 Ultra with Metal. The development machine was shared. Independent applications and the operating system could use the GPU. These figures describe this run. The absolute cost on idle target hardware remains an open measurement.

## Visible residents

Each group uses the same eight sedans, camera, clock, external assets and 1920 × 1080 render. Five fresh processes each ran all three cases, with thirty warm-up frames and 180 measured frames per count. The harness executes the three counts in its built-in 0, 1, 8 order. Each count starts its own 30-frame warm-up. Counts refer to submitted resident instances. Each table cell gives the median of run medians, median of run p95s, and maximum across runs in ms.

| Visible residents | Completed frame, median / p95 / worst | GPU cull to post, median / p95 / worst | CPU, median / p95 / worst |
| ---: | ---: | ---: | ---: |
| 0 | 8.669 / 9.475 / 16.403 | 6.854 / 7.651 / 9.470 | 1.518 / 2.032 / 7.261 |
| 1 | 8.707 / 10.034 / 12.239 | 6.841 / 8.047 / 9.365 | 1.561 / 2.158 / 3.142 |
| 8 | 8.644 / 9.708 / 10.995 | 6.850 / 7.434 / 8.835 | 1.510 / 2.104 / 3.350 |

Zero to eight drivers changed the median GPU reading by -0.005 ms. The raw distributions include all five runs. Driver pose evaluation is baked for ambient traffic. Each of the three cases retains the same vehicles in the same places.

```sh
eo-app --play --bench --segments cabins_empty,cabins_one,cabins_eight --vehicle-entry --vehicle-occupants --boat-interiors --frames 210 --warmup 30 --width 1920 --height 1080 --time-of-day 13 --no-crowd --no-structures --no-tunnels
```

## Separate-process cross-check

A second measurement started a fresh process for each count, in the order eight, one, zero. It used the same camera, cars, settings and thirty-frame warm-up. One process contributed 180 measured frames at each count.

| Visible residents | GPU median | GPU p95 | Completed-frame median |
| ---: | ---: | ---: | ---: |
| 8 | 6.803 | 8.295 | 8.673 |
| 1 | 6.830 | 8.121 | 8.884 |
| 0 | 6.835 | 7.469 | 8.837 |

The host monitor sampled the aggregate macOS GPU counters between benchmark processes. Across 16 one-second samples, device utilization had a median of 0.0% and ranged from 0% to 92%. The counters cover all applications.

## City paths

One fresh run of all 19 paths for each setting on the same native build at medium. The frame total sums render-thread streaming, encoding and submission plus GPU time for that frame. Real-time camera paths vary their frame count with wall time. Deltas cover the complete set of switches. Each group shows off → on (signed difference) in ms.

| Path | Frames off / on | Median | p95 | Worst |
| --- | ---: | ---: | ---: | ---: |
| street_walk | 720 / 720 | 5.85 → 6.02 (+0.18) | 7.06 → 7.02 (-0.04) | 8.09 → 7.98 (-0.10) |
| elevated_sweep | 720 / 720 | 6.62 → 6.79 (+0.17) | 7.45 → 7.74 (+0.29) | 9.22 → 11.19 (+1.97) |
| city_overview | 720 / 720 | 7.02 → 7.05 (+0.03) | 7.46 → 7.51 (+0.05) | 9.19 → 7.84 (-1.34) |
| authored_street | 720 / 720 | 6.25 → 6.22 (-0.02) | 6.90 → 6.83 (-0.06) | 9.09 → 7.60 (-1.49) |
| kit_street | 720 / 720 | 6.12 → 6.22 (+0.11) | 8.34 → 8.25 (-0.09) | 9.73 → 9.21 (-0.52) |
| drive | 13396 / 13226 | 5.90 → 5.93 (+0.02) | 6.82 → 7.12 (+0.29) | 23.79 → 26.16 (+2.37) |
| sidewalk_walk | 720 / 720 | 6.91 → 6.98 (+0.07) | 8.12 → 8.82 (+0.70) | 9.55 → 9.91 (+0.37) |
| waterfront | 720 / 720 | 6.70 → 6.73 (+0.03) | 7.47 → 7.79 (+0.32) | 8.42 → 9.24 (+0.82) |
| bay | 720 / 720 | 8.48 → 8.94 (+0.47) | 9.04 → 9.66 (+0.61) | 9.46 → 10.35 (+0.89) |
| bay_dive | 720 / 720 | 5.85 → 6.00 (+0.16) | 6.90 → 7.48 (+0.58) | 7.24 → 8.34 (+1.10) |
| bay_bridge | 720 / 720 | 6.83 → 7.05 (+0.22) | 7.67 → 7.91 (+0.24) | 8.45 → 10.35 (+1.91) |
| golden_gate | 720 / 720 | 6.99 → 6.95 (-0.04) | 7.37 → 7.49 (+0.12) | 8.33 → 8.55 (+0.22) |
| park | 720 / 720 | 5.62 → 5.81 (+0.19) | 6.31 → 6.59 (+0.28) | 7.10 → 7.49 (+0.40) |
| turn_around | 2599 / 2575 | 5.93 → 5.91 (-0.02) | 6.41 → 6.38 (-0.03) | 13.60 → 11.16 (-2.44) |
| turn_around_authored | 3119 / 3075 | 4.94 → 5.06 (+0.12) | 6.41 → 6.34 (-0.07) | 7.82 → 7.25 (-0.57) |
| rain_street_walk | 720 / 720 | 7.12 → 7.20 (+0.08) | 8.68 → 8.75 (+0.07) | 9.81 → 9.84 (+0.03) |
| fog_elevated_sweep | 720 / 720 | 8.84 → 8.77 (-0.07) | 9.68 → 9.71 (+0.02) | 10.53 → 10.48 (-0.05) |
| night_kit_street | 720 / 720 | 6.75 → 6.34 (-0.41) | 8.72 → 8.18 (-0.54) | 10.55 → 9.57 (-0.98) |
| night_waterfront | 720 / 720 | 7.74 → 7.61 (-0.13) | 8.59 → 8.58 (-0.02) | 9.64 → 9.61 (-0.02) |

| Setting | Medians ≥10 ms | p95s ≥10 ms | Worst frames ≥10 ms |
| --- | ---: | ---: | ---: |
| off | 0 / 19 | 0 / 19 | 4 / 19 |
| on | 0 / 19 | 0 / 19 | 6 / 19 |

```sh
eo-app --bench --check-max --width 1920 --height 1080 --no-vehicle-occupants --no-boat-interiors --no-palm-leaflets --no-walk-scoring
eo-app --bench --check-max --width 1920 --height 1080 --vehicle-occupants --boat-interiors --palm-leaflets --walk-scoring
```

The source measurements and gate outcomes are in [measurements.json](measurements.json).
