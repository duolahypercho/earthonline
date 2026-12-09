### Warm play-look launch reads the structures and the lawn blades from the cache

Measured on Mac Studio (Apple silicon), macOS, release build of this branch (3e9b3e00 without its last cache test and two doc comments: the same code paths); before = forced cold (--no-structures-cache --no-lawn-blades-cache, the old build path plus ~0.4 s of writing), after = warm; shared machine with other agent sessions (load 20-38); play look, 1 pose (ferry-front), through run-eo.sh.

| Metric | Before (median) | After (median) | Change | Verdict | Runs | Range before → after |
|---|---:|---:|---:|---|---:|---|
| Structures and their street joins (stage A6) | 51,225 ms | 211 ms | -99.6% | better | 5 / 6 | 48,269–60,436 → 207–231 |
| Lawn blades | 3,817 ms | 238 ms | -93.8% | better | 5 / 6 | 3,374–3,994 → 233–242 |
| World loaded (ms after process start) | 59,150 ms | 7,670 ms | -87.0% | better | 5 / 6 | 55,613–69,657 → 7,550–8,296 |
| First frame (ms after process start) | 69,054 ms | 13,665 ms | -80.2% | better | 5 / 6 | 64,512–165,369 → 13,268–15,864 |

How each number was measured:

- Structures and their street joins (stage A6): `run-eo.sh eo-app --shots poses1.json --play-look (cold: + --no-structures-cache --no-lawn-blades-cache); startup: and cache: lines in views.log`
- Lawn blades: `run-eo.sh eo-app --shots poses1.json --play-look (cold: + --no-structures-cache --no-lawn-blades-cache); startup: and cache: lines in views.log`
- World loaded (ms after process start): `run-eo.sh eo-app --shots poses1.json --play-look (cold: + --no-structures-cache --no-lawn-blades-cache); startup: and cache: lines in views.log`
- First frame (ms after process start): `run-eo.sh eo-app --shots poses1.json --play-look (cold: + --no-structures-cache --no-lawn-blades-cache); startup: and cache: lines in views.log`
