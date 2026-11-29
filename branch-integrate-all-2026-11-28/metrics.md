### integrate/all-2026-11-28 against main: frame time per bench path

Measured on Apple M5 Ultra, 256 GB, macOS 27.2, release build, machine shared with other sessions (load average 10-18, another eo-app running outside the run guard).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| street_walk median frame | 5.68 ms | 7.63 ms | +34.3% | worse | 2 / 2 | 5.65–5.71 → 7.28–7.97 |
| city_overview median frame | 9.00 ms | 10.1 ms | +12.8% | within noise | 2 / 2 | 8.96–9.04 → 8.94–11.4 |
| bay median frame | 8.54 ms | 10.8 ms | +26.5% | worse | 2 / 2 | 8.46–8.62 → 9.29–12.3 |
| street_walk props worker time on the path | 188 ms | 1,700 ms | +804.0% | worse | 2 / 2 | 169–207 → 1,678–1,721 |

How each number was measured:

- street_walk median frame: `eo-app --bench --check-max (release, default look, quality medium), runs interleaved main, merge, main, merge`
- city_overview median frame: `eo-app --bench --check-max (release, default look, quality medium), runs interleaved main, merge, main, merge`
- bay median frame: `eo-app --bench --check-max (release, default look, quality medium), runs interleaved main, merge, main, merge`
- street_walk props worker time on the path: `eo-app --bench --check-max (release, default look, quality medium), runs interleaved main, merge, main, merge; the 'worker ms on the path ... props' figure`
