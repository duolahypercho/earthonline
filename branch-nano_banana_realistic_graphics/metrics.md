### 1080p Frame Time & Props VRAM (19 Paths, 720 frames/path)

Measured on Apple M5 Ultra (Metal), macOS, release build (1920x1080, --bench --check-max).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Budget paths (default) | 6.65 ms | 6.50 ms | -2.3% | within noise | 5 / 5 | 6.21–7.39 → 6.08–7.31 |
| Budget paths (--photoreal) | 6.65 ms | 8.63 ms | +29.7% | worse | 5 / 5 | 6.21–7.39 → 6.21–9.45 |
| 19-path wall (--photoreal) | 5.03 ms | 5.41 ms | +7.5% | within noise | 19 / 19 | 3.52–6.76 → 3.48–8.06 |
| Props VRAM (--photoreal) | 419 MiB | 619 MiB | +47.7% | worse | 1 / 1 | 419–419 → 619–619 |

How each number was measured:

- Budget paths (default): `./target/release/eo-app --bench --check-max --no-photoreal (5 enforced paths vs 64da6ba2 base)`
- Budget paths (--photoreal): `./target/release/eo-app --bench --check-max --photoreal (5 enforced paths vs 64da6ba2 base; all < 10 ms PASS)`
- 19-path wall (--photoreal): `./target/release/eo-app --bench --check-max --photoreal (19 bench paths wall median vs 64da6ba2 base)`
- Props VRAM (--photoreal): `eo-app --bench vram_bytes.props (--photoreal loads 3x 4K BC7 hero mip chains; --no-photoreal is 426.6 MiB)`
