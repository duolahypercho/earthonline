### Wall-meter props pass timing and GPU memory (quality medium, 1920x1080)

Measured on Apple M5 Ultra, macOS 27.2, release build, 1920x1080, quality medium (shared machine; 4 paired runs: 1 full 19-path + 3 interleaved 5-path runs).

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| street_walk props passes median | 0.78 ms | 0.76 ms | -2.2% | within noise | 4 / 4 | 0.62–0.95 → 0.61–0.93 |
| kit_street props passes median | 0.94 ms | 0.95 ms | +0.4% | within noise | 4 / 4 | 0.79–1.10 → 0.82–1.06 |
| sidewalk_walk props passes median | 1.09 ms | 0.98 ms | -10.3% | within noise | 4 / 4 | 0.82–1.31 → 0.81–1.11 |
| Props GPU memory | 414 MB | 419 MB | +1.0% | worse | 1 / 1 | 414–414 → 419–419 |

How each number was measured:

- street_walk props passes median: `native/target/release/eo-app --bench --check-max [--no-wall-meter-model | --wall-meter-model] (segment street_walk, props_passes_ms sum of medians)`
- kit_street props passes median: `native/target/release/eo-app --bench --check-max [--no-wall-meter-model | --wall-meter-model] (segment kit_street, props_passes_ms sum of medians)`
- sidewalk_walk props passes median: `native/target/release/eo-app --bench --check-max [--no-wall-meter-model | --wall-meter-model] (segment sidewalk_walk, props_passes_ms sum of medians)`
- Props GPU memory: `native/target/release/eo-app --bench --check-max [--no-wall-meter-model | --wall-meter-model] (bench JSON props.gpu_bytes / 1048576)`
