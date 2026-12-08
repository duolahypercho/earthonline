### A one-line table edit rebuilds 3 units instead of 10 crates

Measured on Apple M-series Mac (macOS, 256 GB), release profile, CARGO_BUILD_JOBS=6; shared with other sessions' builds and captures (load average 20 to 110 during the runs; per-run load in timings.md).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Edit → cargo build -p eo-app, wall | 91.6 s | 30.4 s | -66.9% | better | 5 / 5 | 84.9–112 → 26.5–46.4 |
| Edit → cargo build -p eo-app, CPU | 377 s | 104 s | -72.5% | better | 5 / 5 | 364–390 → 93.0–120 |
| Edit → test binaries (no run), wall | 133 s | 34.8 s | -73.8% | better | 5 / 4 | 131–145 → 33.7–38.8 |
| Edit → test binaries (no run), CPU | 730 s | 150 s | -79.4% | better | 5 / 4 | 708–751 → 150–163 |
| Edit → packages recompiled (cargo build -p eo-app) | 10.0 packages | 3.00 packages | -70.0% | better | 1 / 1 | 10.0–10.0 → 3.00–3.00 |

How each number was measured:

- Edit → cargo build -p eo-app, wall: `ab.sh build: toggle one line of eo-landmarks/data/ferry-building.json, then cargo build --release -p eo-app`
- Edit → cargo build -p eo-app, CPU: `user time of the same runs (/usr/bin/time -p)`
- Edit → test binaries (no run), wall: `ab.sh tests: the same edit, then cargo test --release -p eo-landmarks -p eo-structures -p eo-props -p eo-player -p eo-render -p eo-app --no-run`
- Edit → test binaries (no run), CPU: `user time of the same runs`
- Edit → packages recompiled (cargo build -p eo-app): `count of 'Compiling' lines in the same build runs`
