### Round 2 Overview Optimization (PR #34 b4dd98c7 -> perf/overview-10ms 04b70b16)

Measured on Apple M5 Ultra (Metal, 1920x1080, 5 interleaved pairs x 180 measured frames, shared host).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| overview GPU (hyper) | 10.8 ms | 8.25 ms | -23.4% | better | 5 / 5 | 10.6–12.9 → 8.17–9.46 |
| overview wall (hyper) | 10.9 ms | 8.28 ms | -24.1% | better | 5 / 5 | 10.7–13.1 → 8.18–9.50 |
| overview p95 (hyper) | 87.2 ms | 14.5 ms | -83.4% | better | 5 / 5 | 78.8–116 → 13.8–25.3 |
| overview GPU (play-look) | 18.8 ms | 13.8 ms | -26.4% | better | 5 / 5 | 18.6–19.3 → 13.4–22.7 |
| overview early (play-look) | 12.7 ms | 8.81 ms | -30.8% | better | 5 / 5 | 12.6–12.9 → 8.60–9.30 |
| overview p95 (play-look) | 99.3 ms | 26.1 ms | -73.7% | better | 5 / 5 | 92.6–120 → 20.4–33.8 |
| overview CPU p95 (play) | 45.8 ms | 6.60 ms | -85.6% | better | 5 / 5 | 42.2–64.2 → 6.23–8.52 |
| overview draws (play) | 31,648 draws | 22,465 draws | -29.0% | better | 5 / 5 | 31,644–31,656 → 22,451–22,468 |
| street draws (play) | 10,945 draws | 2,503 draws | -77.1% | better | 5 / 5 | 10,943–10,950 → 2,501–2,504 |

How each number was measured:

- overview GPU (hyper): `./target/release/eo-app --bench --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview wall (hyper): `./target/release/eo-app --bench --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview p95 (hyper): `./target/release/eo-app --bench --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview GPU (play-look): `./target/release/eo-app --bench --play-look --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview early (play-look): `./target/release/eo-app --bench --play-look --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview p95 (play-look): `./target/release/eo-app --bench --play-look --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview CPU p95 (play): `./target/release/eo-app --bench --play-look --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- overview draws (play): `./target/release/eo-app --bench --play-look --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
- street draws (play): `./target/release/eo-app --bench --play-look --quality hyper --segments city_overview --frames 180 --warmup 20 --perf-log`
