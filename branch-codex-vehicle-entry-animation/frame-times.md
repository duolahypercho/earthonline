# Frame time by city benchmark path

Measurements are from one native release run per configuration on an Apple M5 Ultra at 1920 × 1080, medium quality. Other applications were active. The timing is the render thread’s streaming, encoding and submission time plus GPU time. Each value is in milliseconds. The three real-time camera paths recorded different frame counts.

The base is clean main at `cf1c3826`. Both PR runs use `580750df`. The development machine ran the 19 city paths with the following commands from `native/`.

```sh
eo-app --bench --check-max --width 1920 --height 1080
eo-app --bench --check-max --width 1920 --height 1080 --no-vehicle-occupants
eo-app --bench --check-max --width 1920 --height 1080 --vehicle-occupants
```

## Same-build comparison

The delta is the observed difference with occupants enabled on the PR. Shared-machine load limits attribution.

| Path | Frames (off/on) | Off median | On median | Δ median | Off p95 | On p95 | Δ p95 | Off worst | On worst | Δ worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| street_walk | 720/720 | 6.39 | 31.40 | +25.01 | 8.30 | 38.47 | +30.17 | 9.95 | 64.85 | +54.90 |
| elevated_sweep | 720/720 | 7.53 | 30.97 | +23.45 | 10.57 | 41.01 | +30.45 | 115.22 | 52.72 | -62.50 |
| city_overview | 720/720 | 8.15 | 31.98 | +23.83 | 9.52 | 37.91 | +28.39 | 13.97 | 55.65 | +41.68 |
| authored_street | 720/720 | 7.19 | 31.03 | +23.84 | 8.17 | 46.44 | +38.27 | 15.59 | 59.04 | +43.45 |
| kit_street | 720/720 | 6.79 | 30.07 | +23.28 | 9.03 | 38.18 | +29.15 | 10.61 | 59.61 | +48.99 |
| drive | 13232/3321 | 6.20 | 16.40 | +10.20 | 7.30 | 41.48 | +34.18 | 30.66 | 97.72 | +67.06 |
| sidewalk_walk | 720/720 | 7.45 | 28.54 | +21.10 | 8.98 | 40.83 | +31.85 | 10.78 | 59.36 | +48.58 |
| waterfront | 720/720 | 7.59 | 24.17 | +16.58 | 9.17 | 31.01 | +21.85 | 20.47 | 46.28 | +25.81 |
| bay | 720/720 | 9.07 | 30.11 | +21.04 | 10.00 | 39.27 | +29.27 | 10.96 | 66.31 | +55.35 |
| bay_dive | 720/720 | 6.46 | 9.35 | +2.89 | 7.68 | 27.78 | +20.09 | 8.48 | 43.99 | +35.50 |
| bay_bridge | 720/720 | 7.47 | 28.96 | +21.50 | 8.48 | 41.38 | +32.90 | 9.35 | 57.49 | +48.14 |
| golden_gate | 720/720 | 7.21 | 8.18 | +0.97 | 8.11 | 12.31 | +4.20 | 9.04 | 16.53 | +7.49 |
| park | 720/720 | 6.14 | 8.98 | +2.84 | 6.94 | 24.46 | +17.52 | 7.72 | 44.35 | +36.63 |
| turn_around | 2549/575 | 6.40 | 25.03 | +18.63 | 7.28 | 30.12 | +22.84 | 20.75 | 65.03 | +44.28 |
| turn_around_authored | 3082/524 | 5.40 | 25.28 | +19.88 | 6.69 | 37.39 | +30.70 | 8.80 | 62.89 | +54.10 |
| rain_street_walk | 720/720 | 7.32 | 13.50 | +6.19 | 9.07 | 38.68 | +29.61 | 10.24 | 52.77 | +42.53 |
| fog_elevated_sweep | 720/720 | 9.11 | 26.69 | +17.58 | 10.07 | 31.72 | +21.65 | 11.34 | 49.57 | +38.23 |
| night_kit_street | 720/720 | 6.71 | 21.45 | +14.73 | 8.71 | 27.82 | +19.10 | 10.39 | 37.82 | +27.43 |
| night_waterfront | 720/720 | 7.90 | 9.03 | +1.13 | 8.75 | 26.05 | +17.29 | 10.08 | 46.32 | +36.24 |

## Main and PR comparison

| Path | Frames (base/on) | Base median | PR median | Base p95 | PR p95 | Base worst | PR worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| street_walk | 720/720 | 6.77 | 31.40 | 16.63 | 38.47 | 23.64 | 64.85 |
| elevated_sweep | 720/720 | 13.25 | 30.97 | 21.16 | 41.01 | 48.40 | 52.72 |
| city_overview | 720/720 | 13.55 | 31.98 | 19.61 | 37.91 | 30.26 | 55.65 |
| authored_street | 720/720 | 15.97 | 31.03 | 25.97 | 46.44 | 30.52 | 59.04 |
| kit_street | 720/720 | 12.44 | 30.07 | 23.05 | 38.18 | 27.59 | 59.61 |
| drive | 4000/3321 | 15.92 | 16.40 | 28.32 | 41.48 | 56.64 | 97.72 |
| sidewalk_walk | 720/720 | 8.72 | 28.54 | 29.05 | 40.83 | 52.24 | 59.36 |
| waterfront | 720/720 | 22.34 | 24.17 | 26.47 | 31.01 | 29.70 | 46.28 |
| bay | 720/720 | 26.15 | 30.11 | 31.53 | 39.27 | 36.48 | 66.31 |
| bay_dive | 720/720 | 16.75 | 9.35 | 28.78 | 27.78 | 44.75 | 43.99 |
| bay_bridge | 720/720 | 21.25 | 28.96 | 26.39 | 41.38 | 45.02 | 57.49 |
| golden_gate | 720/720 | 16.00 | 8.18 | 28.37 | 12.31 | 42.28 | 16.53 |
| park | 720/720 | 15.52 | 8.98 | 24.81 | 24.46 | 29.87 | 44.35 |
| turn_around | 718/575 | 20.83 | 25.03 | 29.26 | 30.12 | 50.47 | 65.03 |
| turn_around_authored | 780/524 | 19.84 | 25.28 | 30.46 | 37.39 | 54.55 | 62.89 |
| rain_street_walk | 720/720 | 13.60 | 13.50 | 27.58 | 38.68 | 32.15 | 52.77 |
| fog_elevated_sweep | 720/720 | 24.40 | 26.69 | 34.35 | 31.72 | 80.62 | 49.57 |
| night_kit_street | 720/720 | 13.42 | 21.45 | 20.31 | 27.82 | 50.30 | 37.82 |
| night_waterfront | 720/720 | 17.84 | 9.03 | 33.85 | 26.05 | 43.46 | 46.32 |

## Gate outcomes

| Configuration | Enforced median gate | Worst-frame gate | Paths with a worst frame over 10 ms |
| --- | --- | --- | ---: |
| Main | FAIL | FAIL | 19 of 19 |
| PR with occupants off | PASS | FAIL | 13 of 19 |
| PR with occupants on | FAIL | FAIL | 19 of 19 |
