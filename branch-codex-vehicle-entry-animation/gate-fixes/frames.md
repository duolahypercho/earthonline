# Frame cost at 1920 × 1080

The release binary ran the same camera paths and default switches on an Apple M5 Ultra with Metal. A previous PR build and the current revision ran sequentially, each from a fresh process and using the same warmed cache. The driving and two turning cameras move on wall time, so their sample counts vary by run. The raw file records both counts. The Mac was shared. The raw measurements include the CPU/GPU breakdown of each route’s worst frame. The CPU and GPU results include scheduling effects from other processes. Values are milliseconds, each formatted as median / p95 / worst. A positive change means a longer frame.

| Camera path | Before | After | Change |
| --- | --- | --- | --- |
| `street_walk` | 5.96 / 7.11 / 7.69 | 6.57 / 7.52 / 9.62 | +0.61 / +0.40 / +1.93 |
| `elevated_sweep` | 6.75 / 7.62 / 9.56 | 7.30 / 8.82 / 10.10 | +0.55 / +1.19 / +0.54 |
| `city_overview` | 7.36 / 7.85 / 11.33 | 7.69 / 9.06 / 21.63 | +0.33 / +1.21 / +10.29 |
| `authored_street` | 6.74 / 7.48 / 8.35 | 6.87 / 7.60 / 10.13 | +0.13 / +0.12 / +1.78 |
| `kit_street` | 6.58 / 8.58 / 9.79 | 6.71 / 8.61 / 10.06 | +0.13 / +0.03 / +0.27 |
| `drive` | 6.16 / 7.18 / 27.94 | 6.38 / 7.38 / 26.89 | +0.23 / +0.21 / -1.05 |
| `sidewalk_walk` | 6.90 / 8.44 / 10.20 | 7.32 / 8.76 / 10.57 | +0.43 / +0.33 / +0.37 |
| `waterfront` | 6.85 / 7.67 / 8.70 | 7.13 / 8.05 / 12.01 | +0.28 / +0.38 / +3.31 |
| `bay` | 8.78 / 9.55 / 12.39 | 8.73 / 9.83 / 10.38 | -0.05 / +0.28 / -2.01 |
| `bay_dive` | 6.28 / 7.41 / 8.66 | 6.14 / 7.44 / 7.99 | -0.14 / +0.03 / -0.67 |
| `bay_bridge` | 7.13 / 7.94 / 8.59 | 7.08 / 7.76 / 8.29 | -0.05 / -0.18 / -0.30 |
| `golden_gate` | 7.11 / 7.57 / 8.46 | 7.04 / 7.40 / 7.96 | -0.07 / -0.18 / -0.50 |
| `park` | 6.04 / 7.22 / 8.26 | 5.86 / 7.09 / 7.79 | -0.18 / -0.13 / -0.48 |
| `turn_around` | 6.62 / 7.05 / 11.76 | 6.16 / 6.68 / 14.03 | -0.45 / -0.37 / +2.27 |
| `turn_around_authored` | 6.20 / 8.88 / 55.48 | 5.01 / 6.41 / 10.33 | -1.20 / -2.46 / -45.15 |
| `rain_street_walk` | 8.05 / 10.25 / 23.05 | 7.24 / 8.84 / 9.81 | -0.81 / -1.42 / -13.24 |
| `fog_elevated_sweep` | 9.65 / 10.87 / 21.57 | 8.71 / 9.54 / 10.11 | -0.94 / -1.33 / -11.46 |
| `night_kit_street` | 7.20 / 9.27 / 10.99 | 6.41 / 8.27 / 9.81 | -0.79 / -1.00 / -1.18 |
| `night_waterfront` | 8.42 / 9.46 / 10.68 | 7.69 / 16.21 / 20.66 | -0.72 / +6.75 / +9.98 |

On the waterfront, the median prop-instance upload among the twelve slowest frames was 25,248 bytes before and 24,864 bytes after. The water-facing route continued to update nearby hulls.

Five more matched pairs sampled the inland street with 720 measured frames per run. The order alternated by pair. The renderer lists individual buffer writes for the slowest frames. Each value below is the median of the twelve slowest frames from that run.

| Run | Before (bytes) | After (bytes) |
| --- | ---: | ---: |
| 1 | 25,248 | 0 |
| 2 | 25,248 | 0 |
| 3 | 25,248 | 0 |
| 4 | 25,248 | 0 |
| 5 | 25,248 | 0 |

[Upload chart](charts/inland-prop-instance-uploads.svg) · [Raw measurements and all twelve per-frame upload samples](measurements.json)
