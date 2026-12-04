### Entry time from the first playable animation to the refined animation

Measured on Apple M5 Ultra · native release · deterministic 60 Hz simulation.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Sedan entry | 123 ticks | 110 ticks | -10.6% | better | 1 / 1 | 123–123 → 110–110 |
| Yacht boarding | 121 ticks | 103 ticks | -14.9% | better | 1 / 1 | 121–121 → 103–103 |
| Taking the helm | 45.0 ticks | 39.0 ticks | -13.3% | better | 1 / 1 | 45.0–45.0 → 39.0–39.0 |
| Bicycle mount | 60.0 ticks | 52.0 ticks | -13.3% | better | 1 / 1 | 60.0–60.0 → 52.0–52.0 |

How each number was measured:

- Sedan entry: `eo-app --play --bench --segments car_access --width 960 --height 540 --time-of-day 13 --no-structures --no-tunnels --no-crowd --boat-interiors --vehicle-entry --vehicle-occupants --ride-bicycle --bicycle-color teal`
- Yacht boarding: `eo-app --play --bench --segments boat_board --width 960 --height 540 --time-of-day 13 --no-structures --no-tunnels --no-crowd --boat-interiors --vehicle-entry --vehicle-occupants --ride-bicycle --bicycle-color teal`
- Taking the helm: `eo-app --play --bench --segments boat_access --width 960 --height 540 --time-of-day 13 --no-structures --no-tunnels --no-crowd --boat-interiors --vehicle-entry --vehicle-occupants --ride-bicycle --bicycle-color teal`
- Bicycle mount: `eo-app --play --bench --segments bicycle_mount --width 960 --height 540 --time-of-day 13 --no-structures --no-tunnels --no-crowd --boat-interiors --vehicle-entry --vehicle-occupants --ride-bicycle --bicycle-color teal`
