### Whole-city lane network, OSM table and lane openings off vs on

Measured on Mac Studio (Apple silicon), macOS, release build of this branch merged with main 03e61a64; counts are deterministic (one run each side).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Lanes in the main routable set | 23,491 lanes | 24,334 lanes | +3.6% | better | 1 / 1 | 23,491–23,491 → 24,334–24,334 |
| Added lanes nothing enters | 1,251 lanes | 448 lanes | -64.2% | better | 1 / 1 | 1,251–1,251 → 448–448 |

How each number was measured:

- Lanes in the main routable set: `target/release/examples/traffic_lab <out>.json --audit-network [--no-osm-way-tags --no-traffic-lane-openings]`
- Added lanes nothing enters: `target/release/examples/traffic_lab <out>.json --audit-network [--no-osm-way-tags --no-traffic-lane-openings]`
