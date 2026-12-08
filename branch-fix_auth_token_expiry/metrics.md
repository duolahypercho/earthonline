### Matched --play-look OFF vs ALL ON (--global-gi --hybrid-reflect --radiance-cache --global-patina)

Measured on Apple M5 Ultra (Metal), macOS, release build (1920x1080, 360-frame median, shared warm cache).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| street_walk total (--play-look) | 17.2 ms | 19.2 ms | +11.1% | worse | 1 / 1 | 17.2–17.2 → 19.2–19.2 |
| elevated_sweep total (--play-look) | 14.4 ms | 15.3 ms | +5.6% | worse | 1 / 1 | 14.4–14.4 → 15.3–15.3 |
| kit_street total (--play-look) | 17.8 ms | 18.8 ms | +5.3% | worse | 1 / 1 | 17.8–17.8 → 18.8–18.8 |
| sidewalk_walk total (--play-look) | 18.6 ms | 20.0 ms | +7.2% | worse | 1 / 1 | 18.6–18.6 → 20.0–20.0 |
| night_kit_street total (--play-look) | 19.8 ms | 20.3 ms | +2.6% | worse | 1 / 1 | 19.8–19.8 → 20.3–20.3 |
| Multi-bounce SSGI GPU pass (ao_pass_ms, street_walk) | 0.46 ms | 0.48 ms | +4.3% | worse | 1 / 1 | 0.46–0.46 → 0.48–0.48 |
| 6-card 1920x1080 capture total (72 TAA frames/shot) | 32.2 s | 30.6 s | -5.0% | better | 1 / 1 | 32.2–32.2 → 30.6–30.6 |

How each number was measured:

- street_walk total (--play-look): `eo-app --bench --play-look --no-structures --no-tunnels --segments street_walk --frames 360 --warmup 60`
- elevated_sweep total (--play-look): `eo-app --bench --play-look --no-structures --no-tunnels --segments elevated_sweep --frames 360 --warmup 60`
- kit_street total (--play-look): `eo-app --bench --play-look --no-structures --no-tunnels --segments kit_street --frames 360 --warmup 60`
- sidewalk_walk total (--play-look): `eo-app --bench --play-look --no-structures --no-tunnels --segments sidewalk_walk --frames 360 --warmup 60`
- night_kit_street total (--play-look): `eo-app --bench --play-look --no-structures --no-tunnels --segments night_kit_street --frames 360 --warmup 60`
- Multi-bounce SSGI GPU pass (ao_pass_ms, street_walk): `eo-app --bench --play-look ... (gpu.ao_pass_ms median)`
- 6-card 1920x1080 capture total (72 TAA frames/shot): `eo-app --shots global_lighting_shots.json --play-look --subway --subway-art --no-structures --no-tunnels --station-patina --cinematic-shaders --no-agents`
