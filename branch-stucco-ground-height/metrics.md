### Houses on the walk, at the measured height

Measured on deterministic counts on the 37th Avenue block (Outer Sunset, Noriega to Ortega, 120 m round 37.752461 N 122.495712 W), release build of this branch merged with main 877d7096.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Houses >5 cm below their walk | 16.0 of 48 | 0.00 of 48 | -100.0% | better | 1 / 1 | 16.0–16.0 → 0.00–0.00 |
| Deepest house below walk (0: none) | 0.48 m | 0.00 m | -100.0% | better | 1 / 1 | 0.48–0.48 → 0.00–0.00 |
| Median stucco row height | 5.90 m | 6.45 m | +9.3% | better | 1 / 1 | 5.90–5.90 → 6.45–6.45 |
| Stucco fronts under 6.33 m | 53.0 of 58 | 0.00 of 58 | -100.0% | better | 1 / 1 | 53.0–53.0 → 0.00–0.00 |

How each number was measured:

- Houses >5 cm below their walk: `EO_PROBE_WALK_FLOOR=0|1 cargo run --release -p eo-render --example front_yard_probe`
- Deepest house below walk (0: none): `cargo test --release -p eo-render --test front_walk_floor -- --nocapture`
- Median stucco row height: `cargo test --release -p eo-kit --test stucco_storey_heights -- --nocapture`
- Stucco fronts under 6.33 m: `cargo test --release -p eo-kit --test stucco_storey_heights -- --nocapture`
