### Water pass GPU median (--no-water-foam-lace vs new foam atlas)

Measured on Apple M5 Ultra (Metal), macOS, release build, 1920x1080 medium.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Golden Gate water GPU | 5.40 ms | 1.64 ms | -69.7% | better | 1 / 1 | 5.40–5.40 → 1.64–1.64 |
| Ocean Beach grazing water GPU | 4.60 ms | 2.14 ms | -53.4% | better | 1 / 1 | 4.60–4.60 → 2.14–2.14 |
| Baker Beach top-down water GPU | 2.96 ms | 2.35 ms | -20.5% | better | 1 / 1 | 2.96–2.96 → 2.35–2.35 |
| Ocean Beach aerial water GPU | 2.77 ms | 2.38 ms | -14.0% | better | 1 / 1 | 2.77–2.77 → 2.38–2.38 |
| Bay dive water GPU | 2.30 ms | 1.64 ms | -28.7% | better | 1 / 1 | 2.30–2.30 → 1.64–1.64 |

How each number was measured:

- Golden Gate water GPU: `./target/release/eo-app --bench --check-max (matched ON vs --no-water-foam-lace OFF, 1920x1080 medium, 720 frames/segment)`
- Ocean Beach grazing water GPU: `./target/release/eo-app --bench --check-max (matched ON vs --no-water-foam-lace OFF, 1920x1080 medium, 720 frames/segment)`
- Baker Beach top-down water GPU: `./target/release/eo-app --bench --check-max (matched ON vs --no-water-foam-lace OFF, 1920x1080 medium, 720 frames/segment)`
- Ocean Beach aerial water GPU: `./target/release/eo-app --bench --check-max (matched ON vs --no-water-foam-lace OFF, 1920x1080 medium, 720 frames/segment)`
- Bay dive water GPU: `./target/release/eo-app --bench --check-max (matched ON vs --no-water-foam-lace OFF, 1920x1080 medium, 720 frames/segment)`
