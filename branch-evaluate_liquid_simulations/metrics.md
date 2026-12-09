### Whole-map liquid simulation frame time (--liquid-physics ON)

Measured on Apple M5 Ultra (Metal), macOS, release build, 1920x1080 msaa=1.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| waterfront frame total median | 11.1 ms | 7.54 ms | -31.9% | better | 1 / 1 | 11.1–11.1 → 7.54–7.54 |
| bay frame total median | 16.8 ms | 9.62 ms | -42.8% | better | 1 / 1 | 16.8–16.8 → 9.62–9.62 |
| rain_street_walk frame total p95 | 20.7 ms | 9.21 ms | -55.6% | better | 1 / 1 | 20.7–20.7 → 9.21–9.21 |

How each number was measured:

- waterfront frame total median: `./native/target/release/eo-app --bench --no-structures --msaa 1 --segments waterfront,bay,rain_street_walk --frames 120`
- bay frame total median: `./native/target/release/eo-app --bench --no-structures --msaa 1 --segments waterfront,bay,rain_street_walk --frames 120`
- rain_street_walk frame total p95: `./native/target/release/eo-app --bench --no-structures --msaa 1 --segments waterfront,bay,rain_street_walk --frames 120`
