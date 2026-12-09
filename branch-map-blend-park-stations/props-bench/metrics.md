### Handheld props no longer merge the cars' and people's shaders

Measured on Apple M5 Ultra, Metal, release builds of this branch before and after the fix.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| GPU frame, street_walk | 15.8 ms | 12.3 ms | -22.1% | better | 2 / 1 | 15.8–15.8 → 12.3–12.3 |
| GPU frame, kit_street | 14.3 ms | 11.3 ms | -21.3% | better | 2 / 1 | 14.0–14.6 → 11.3–11.3 |
| GPU frame, night_kit_street | 20.2 ms | 14.5 ms | -28.1% | better | 2 / 1 | 20.1–20.2 → 14.5–14.5 |

How each number was measured:

- GPU frame, street_walk: `eo-app --bench --check-max --play-look --quality hyper --segments street_walk,kit_street,night_kit_street (the stations are on in this branch's play look); median GPU frame of 720 frames a run; before and after builds benched side by side, taking GPU turns`
- GPU frame, kit_street: `eo-app --bench --check-max --play-look --quality hyper --segments street_walk,kit_street,night_kit_street (the stations are on in this branch's play look); median GPU frame of 720 frames a run; before and after builds benched side by side, taking GPU turns`
- GPU frame, night_kit_street: `eo-app --bench --check-max --play-look --quality hyper --segments street_walk,kit_street,night_kit_street (the stations are on in this branch's play look); median GPU frame of 720 frames a run; before and after builds benched side by side, taking GPU turns`
