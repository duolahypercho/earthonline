### Play-look start-up: the world is built in a third of the time, same pictures

Measured on Apple M5 Ultra (36 cores, 256 GB), macOS 27.2, release build with debuginfo; shared with other sessions' runs (load average 8 to 40; other benches and captures ran alongside).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Capture: world built (load done) | 196 s | 60.9 s | -68.8% | better | 4 / 5 | 189–200 → 58.8–68.3 |
| Capture: renderer init | 18.7 s | 48.0 s | +156.7% | within noise | 4 / 5 | 18.6–19.0 → 44.1–120 |
| Capture: first frame | 217 s | 113 s | -47.8% | better | 4 / 5 | 210–221 → 107–191 |
| Capture: first frame minus renderer init | 198 s | 63.8 s | -67.8% | better | 4 / 5 | 192–203 → 61.7–71.0 |
| Capture: lawn hardscape masks | 12,031 ms | 551 ms | -95.4% | better | 4 / 5 | 11,957–12,419 → 501–564 |
| Capture: peak memory footprint | 22.8 GB | 25.7 GB | +12.7% | worse | 4 / 5 | 22.7–23.1 → 25.4–27.0 |
| Capture: whole run (4 poses, wall) | 262 s | 162 s | -38.3% | better | 4 / 5 | 258–267 → 153–236 |
| Play-look bench: world built | 209 s | 60.6 s | -71.0% | better | 4 / 3 | 193–224 → 60.2–73.5 |
| Play-look bench: renderer init | 39.5 s | 113 s | +186.7% | worse | 4 / 3 | 18.4–124 → 10.1–129 |
| Play-look bench: first frame minus renderer init | 212 s | 62.1 s | -70.7% | better | 4 / 3 | 196–228 → 61.7–74.5 |
| Play-look bench: first path settled | 284 s | 192 s | -32.5% | better | 4 / 3 | 237–344 → 97.6–220 |
| Default bench: first path settled | 145 s | 18.2 s | -87.5% | better | 1 / 1 | 145–145 → 18.2–18.2 |

How each number was measured:

- Capture: world built (load done): `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads]`
- Capture: renderer init: `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads]`
- Capture: first frame: `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads]`
- Capture: first frame minus renderer init: `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads] (renderer init is the Metal shader cache's state: 8 s on a hit, 141 s on a miss for the same launch)`
- Capture: lawn hardscape masks: `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads]`
- Capture: peak memory footprint: `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads]`
- Capture: whole run (4 poses, wall): `run-eo.sh eo-app --shots poses.json (4 poses) --play-look --no-agents --no-car-traffic [old: --no-driveway-groups --no-first-solve-warm --no-load-tile-hold --no-lawn-mask-threads]`
- Play-look bench: world built: `bench_ab.py run (ab-play): run-eo.sh eo-app --bench --play-look [base: the four --no-* start-up switches]`
- Play-look bench: renderer init: `bench_ab.py run (ab-play): run-eo.sh eo-app --bench --play-look [base: the four --no-* start-up switches]`
- Play-look bench: first frame minus renderer init: `bench_ab.py run (ab-play): run-eo.sh eo-app --bench --play-look [base: the four --no-* start-up switches]`
- Play-look bench: first path settled: `bench_ab.py run (ab-play): run-eo.sh eo-app --bench --play-look [base: the four --no-* start-up switches]`
- Default bench: first path settled: `bench_ab.py run (ab-default): run-eo.sh eo-app --bench [base: the four --no-* start-up switches]`
