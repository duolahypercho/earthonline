### PR #36 frame timings, test coverage, and smartphone asset metrics

Measured on Apple M5 Ultra (36 cores), macOS 27.2, release build.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Medium street CPU | 2.73 ms | 2.60 ms | -4.8% | within noise | 5 / 5 | 1.91–3.00 → 2.40–2.68 |
| Medium street GPU | 5.28 ms | 4.35 ms | -17.7% | within noise | 5 / 5 | 4.26–6.57 → 4.29–5.54 |
| NPC-life street CPU | 2.68 ms | 2.58 ms | -3.8% | within noise | 5 / 5 | 2.64–2.96 → 1.91–2.87 |
| NPC-life street GPU | 4.37 ms | 5.28 ms | +21.0% | within noise | 5 / 5 | 4.34–4.99 → 4.33–6.48 |
| NPC-life sidewalk CPU | 2.51 ms | 2.57 ms | +2.4% | within noise | 5 / 5 | 2.45–2.80 → 1.91–2.76 |
| NPC-life sidewalk GPU | 4.51 ms | 4.53 ms | +0.3% | within noise | 5 / 5 | 4.16–4.55 → 4.51–5.71 |
| eo-sim npc_life tests | 13.0 tests | 21.0 tests | +61.5% | better | 1 / 1 | 13.0–13.0 → 21.0–21.0 |
| Smartphone prop mesh | 168 tris | 3,268 tris | +1845.2% | better | 1 / 1 | 168–168 → 3,268–3,268 |

How each number was measured:

- Medium street CPU: `eo-app --bench --segments street_walk --frames 240 --warmup 30 (runs 2-6, run 1 discarded)`
- Medium street GPU: `eo-app --bench --segments street_walk --frames 240 --warmup 30 (runs 2-6, run 1 discarded; gpu_serial_ms sum)`
- NPC-life street CPU: `eo-app --bench --segments street_walk,sidewalk_walk --frames 240 --warmup 30 --crowd --npc-life (runs 2-6)`
- NPC-life street GPU: `eo-app --bench --segments street_walk,sidewalk_walk --frames 240 --warmup 30 --crowd --npc-life (runs 2-6; gpu_serial_ms sum)`
- NPC-life sidewalk CPU: `eo-app --bench --segments street_walk,sidewalk_walk --frames 240 --warmup 30 --crowd --npc-life (runs 2-6)`
- NPC-life sidewalk GPU: `eo-app --bench --segments street_walk,sidewalk_walk --frames 240 --warmup 30 --crowd --npc-life (runs 2-6; gpu_serial_ms sum)`
- eo-sim npc_life tests: `cd native && cargo test --release -p eo-sim --test npc_life`
- Smartphone prop mesh: `python3 -c "import json; print(json.load(open('public/assets/props/handheld/smartphone.provenance.json'))['triangles'])"`
