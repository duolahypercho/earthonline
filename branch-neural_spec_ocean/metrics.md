### Matched --bench (720 frames/path, --no-liquid-physics vs --liquid-physics)

Measured on Apple M5 Ultra (Metal), macOS, release build, shared warm cache.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| street_walk total (budget 10 ms) | 8.05 ms | 7.46 ms | -7.3% | better | 1 / 1 | 8.05–8.05 → 7.46–7.46 |
| elevated_sweep total (budget 10 ms) | 9.46 ms | 8.91 ms | -5.8% | better | 1 / 1 | 9.46–9.46 → 8.91–8.91 |
| sidewalk_walk total (budget 10 ms) | 9.01 ms | 8.42 ms | -6.5% | better | 1 / 1 | 9.01–9.01 → 8.42–8.42 |
| waterfront water_and_glass GPU pass | 1.05 ms | 1.27 ms | +20.7% | worse | 1 / 1 | 1.05–1.05 → 1.27–1.27 |
| bay water_and_glass GPU pass | 2.65 ms | 3.09 ms | +16.8% | worse | 1 / 1 | 2.65–2.65 → 3.09–3.09 |
| golden_gate water_and_glass GPU pass | 1.40 ms | 1.63 ms | +16.2% | worse | 1 / 1 | 1.40–1.40 → 1.63–1.63 |
| rain_street_walk total (non-budget) | 9.34 ms | 10.1 ms | +8.3% | worse | 1 / 1 | 9.34–9.34 → 10.1–10.1 |
| Renderer VRAM allocated | 4,680 MB | 4,683 MB | +0.1% | worse | 1 / 1 | 4,680–4,680 → 4,683–4,683 |

How each number was measured:

- street_walk total (budget 10 ms): `eo-app --bench [--no-liquid-physics] (720-frame median CPU+GPU)`
- elevated_sweep total (budget 10 ms): `eo-app --bench [--no-liquid-physics] (720-frame median CPU+GPU)`
- sidewalk_walk total (budget 10 ms): `eo-app --bench [--no-liquid-physics] (720-frame median CPU+GPU)`
- waterfront water_and_glass GPU pass: `eo-app --bench [--no-liquid-physics] (gpu_serial_ms.water_and_glass)`
- bay water_and_glass GPU pass: `eo-app --bench [--no-liquid-physics] (gpu_serial_ms.water_and_glass)`
- golden_gate water_and_glass GPU pass: `eo-app --bench [--no-liquid-physics] (gpu_serial_ms.water_and_glass)`
- rain_street_walk total (non-budget): `eo-app --bench [--no-liquid-physics] (720-frame median CPU+GPU)`
- Renderer VRAM allocated: `eo-app --bench [--no-liquid-physics] (vram_bytes.total_allocated_by_renderer)`
