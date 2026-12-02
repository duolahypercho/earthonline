### Real-skeleton phone grip bend and eo-agents test coverage

Measured on Apple M5 Ultra (36 cores), macOS 27.2, release build.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Female OnPhoneLeft curl | 24.5 deg | 81.2 deg | +231.4% | better | 1 / 1 | 24.5–24.5 → 81.2–81.2 |
| Male OnPhoneLeft curl | 35.3 deg | 87.2 deg | +147.0% | better | 1 / 1 | 35.3–35.3 → 87.2–87.2 |
| eo-agents passing tests | 62.0 tests | 65.0 tests | +4.8% | better | 1 / 1 | 62.0–62.0 → 65.0–65.0 |

How each number was measured:

- Female OnPhoneLeft curl: `cargo test --release -p eo-agents --test people_motion phone_grip_curls_fingers_and_keeps_ear_clearance -- --nocapture`
- Male OnPhoneLeft curl: `cargo test --release -p eo-agents --test people_motion phone_grip_curls_fingers_and_keeps_ear_clearance -- --nocapture`
- eo-agents passing tests: `cd native && cargo test --release -p eo-agents --tests`
