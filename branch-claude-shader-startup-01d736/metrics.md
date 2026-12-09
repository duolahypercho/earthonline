### Start-up: Metal pipelines built on worker threads

Measured on 36-core Apple M-series Mac, macOS, release build of this PR's code on base f8391f14, plus a temporary (uncommitted) shader salt for forced misses; other sessions were using the machine. Runs classed by what Metal did: miss = pipeline build times sum over 100 s, hit = under 5 s.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Renderer init, cache miss | 133 s | 33.5 s | -74.9% | better | 10 / 8 | 112–157 → 29.3–42.5 |
| First frame, cache miss | 145 s | 44.7 s | -69.1% | better | 10 / 8 | 123–170 → 39.5–53.0 |
| Renderer init, cache hit | 4.90 s | 3.70 s | -24.5% | better | 3 / 6 | 4.60–5.00 → 3.50–4.70 |
| First frame, cache hit | 15.1 s | 13.2 s | -12.6% | within noise | 3 / 6 | 14.7–16.5 → 12.4–17.6 |

How each number was measured:

- Renderer init, cache miss: `eo-app --play-look --shots ferry1.json (one still, through run-eo.sh, EO_PERF_TAGS=shader), read from the process's startup: lines; before is the same binary with --no-pipeline-threads`
- First frame, cache miss: `eo-app --play-look --shots ferry1.json (one still, through run-eo.sh, EO_PERF_TAGS=shader), read from the process's startup: lines; before is the same binary with --no-pipeline-threads`
- Renderer init, cache hit: `eo-app --play-look --shots ferry1.json (one still, through run-eo.sh, EO_PERF_TAGS=shader), read from the process's startup: lines; before is the same binary with --no-pipeline-threads`
- First frame, cache hit: `eo-app --play-look --shots ferry1.json (one still, through run-eo.sh, EO_PERF_TAGS=shader), read from the process's startup: lines; before is the same binary with --no-pipeline-threads`
