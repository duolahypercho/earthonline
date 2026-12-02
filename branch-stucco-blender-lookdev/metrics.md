### No frame cost from the switches

Measured on Apple M5 Ultra, macOS, release build, 1920x1080, quality medium; shared machine, one paired run a side (on then off, back to back).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| kit_street frame median | 5.80 ms | 5.78 ms | -0.4% | better | 1 / 1 | 5.80–5.80 → 5.78–5.78 |
| street_walk frame median | 5.80 ms | 5.85 ms | +0.8% | worse | 1 / 1 | 5.80–5.80 → 5.85–5.85 |
| authored_street frame median | 6.15 ms | 6.15 ms | +0.0% | worse | 1 / 1 | 6.15–6.15 → 6.15–6.15 |
| Kit triangles resident at the first path | 1,242,088 triangles | 1,241,628 triangles | -0.0% | better | 1 / 1 | 1,242,088–1,242,088 → 1,241,628–1,241,628 |

How each number was measured:

- kit_street frame median: `native/target/release/eo-app --bench --check-max [--stucco-variety --wall-palette-v2]  (path kit_street, 720 frames)`
- street_walk frame median: `native/target/release/eo-app --bench --check-max [--stucco-variety --wall-palette-v2]  (path street_walk, 720 frames)`
- authored_street frame median: `native/target/release/eo-app --bench --check-max [--stucco-variety --wall-palette-v2]  (path authored_street, 720 frames)`
- Kit triangles resident at the first path: `native/target/release/eo-app --bench --check-max [--stucco-variety --wall-palette-v2]  (bench JSON kit.at_first_path.resident_triangles)`
