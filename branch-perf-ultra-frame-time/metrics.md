### Max Cinematic + Ultra (--play-look --quality hyper) GPU & Draw Performance

Measured on Apple M5 Ultra (Metal, 1920x1080, 3 interleaved pairs x 40 measured frames).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| street_walk GPU | 25.2 ms | 15.2 ms | -39.7% | better | 3 / 3 | 25.1–28.4 → 14.5–15.5 |
| street_walk early city | 14.6 ms | 5.91 ms | -59.5% | better | 3 / 3 | 14.5–15.0 → 5.91–5.98 |
| kit_street GPU | 24.2 ms | 14.0 ms | -42.2% | better | 3 / 3 | 22.3–25.7 → 13.8–14.3 |
| city_overview GPU | 51.3 ms | 22.1 ms | -56.9% | better | 3 / 3 | 46.9–54.0 → 22.0–22.5 |
| city_overview early city | 39.8 ms | 13.0 ms | -67.4% | better | 3 / 3 | 37.1–39.9 → 12.9–13.2 |
| probe_grid GPU (street) | 1.95 ms | 0.74 ms | -62.1% | better | 3 / 3 | 1.89–2.14 → 0.73–0.80 |
| CPU draws/frame (street) | 70,320 draws | 18,529 draws | -73.7% | better | 3 / 3 | 70,302–70,339 → 18,529–18,529 |

How each number was measured:

- street_walk GPU: `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
- street_walk early city: `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
- kit_street GPU: `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
- city_overview GPU: `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
- city_overview early city: `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
- probe_grid GPU (street): `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
- CPU draws/frame (street): `./target/release/eo-app --bench --play-look --quality hyper --segments street_walk,kit_street,bay,city_overview --frames 40 --warmup 15`
