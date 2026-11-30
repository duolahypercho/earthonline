### fleet-v4 costs nothing on the bench paths

Measured on Apple M-series Mac Studio, macOS, release build, no other eo-app running (checked every 10 s), runs alternated main/branch.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| street_walk frame median | 5.79 ms | 5.82 ms | +0.4% | within noise | 5 / 5 | 5.74–6.04 → 5.72–6.10 |
| city_overview frame median | 9.14 ms | 8.93 ms | -2.3% | within noise (ranges overlap) | 5 / 5 | 8.92–9.15 → 8.91–9.19 |
| drive frame median | 5.69 ms | 5.62 ms | -1.2% | within noise | 5 / 5 | 5.55–5.71 → 5.57–5.74 |
| rain_street_walk frame median | 8.43 ms | 8.37 ms | -0.7% | within noise | 5 / 5 | 8.30–8.63 → 8.32–8.46 |

How each number was measured:

- street_walk frame median: `eo-app --bench --check-max (1920x1080, medium tier default; main binary vs this branch with --fleet-v4, which is what --play draws), one sample = that path's median frame in one full bench run`
- city_overview frame median: `eo-app --bench --check-max (1920x1080, medium tier default; main binary vs this branch with --fleet-v4, which is what --play draws), one sample = that path's median frame in one full bench run`
- drive frame median: `eo-app --bench --check-max (1920x1080, medium tier default; main binary vs this branch with --fleet-v4, which is what --play draws), one sample = that path's median frame in one full bench run`
- rain_street_walk frame median: `eo-app --bench --check-max (1920x1080, medium tier default; main binary vs this branch with --fleet-v4, which is what --play draws), one sample = that path's median frame in one full bench run`
