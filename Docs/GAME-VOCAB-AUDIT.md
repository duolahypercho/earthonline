# Game-dev vocabulary audit

2026-12-05. Every term of the game-dev vocabulary list (308 terms, glossary in
the z-stack `game-vocab` skill) checked against this checkout's code
(`main` at 64da6ba2 plus the uncommitted working tree). Read-only audit: grep
and code reading, no builds, no captures. A status is a code finding, not a
visual claim.

Status: **HAVE** works in the default or play path · **HAVE (off)** exists
behind a switch that is off · **PARTIAL** part of it, or only in one mode ·
**MISSING** not found · **N/A** does not fit this game.

Paths are under `native/` unless they start with `Docs/`.

## Game feel

| term | status | evidence | opportunity |
|---|---|---|---|
| Coyote time | MISSING | eo-player/src/character.rs:257-262 `jump()` needs `grounded` | ~100 ms grace off kerbs and stair edges |
| Jump buffering | MISSING + bug | player.rs:326 clears jump after the first step; a drawn frame with 0 fixed steps (common above 60 fps) drops the tap | Latch Jump like F, then 100-150 ms pre-landing buffer |
| Input buffering | PARTIAL | F latched `pending_vehicle_toggle` player.rs:189,318; E latched play.rs:3452; Jump and radio not | One latched queue for every tap action |
| Hitstop | N/A (no combat) | none | Use on player-car crashes: 2-4 frame physics hold |
| Impact frame | N/A | none | At most a subtle exposure pulse on a heavy crash |
| Screen shake / trauma | MISSING | camera.rs:13-15 says the drive "shake" layer was not ported | Trauma shake for crashes, kerb hits, hard landings, comfort toggle |
| Camera lead / look-ahead | MISSING | camera.rs:536-537 `LOOK_AHEAD`, `TARGET_AHEAD` defined, unused | Speed/steer-driven lead on the drive camera |
| Camera damping | PARTIAL | foot camera damped, frame-rate independent (camera.rs:41-42,119); drive/bike/boat pose rebuilt rigidly from yaw (camera.rs:693-715) | Port heading lag and position spring to the vehicle cameras |
| Acceleration curves | HAVE | momentum.rs:8; tuning.rs:51-52; vehicle/fleet.rs:160-188; bicycle.rs:246; harbour.rs:722 | Fly mode has none (fly.rs:117-121): add ease |
| Deceleration / friction | HAVE | momentum.rs:9-14,73-81; bicycle.rs:236-258; harbour.rs:51-63 | Stop distance per surface from weather modifiers |
| Air control | PARTIAL | player.rs:577 same accel grounded or airborne | Air-accel multiplier ~0.3 |
| Variable jump height | MISSING | tuning.rs:55 fixed `JUMP_MPS` 2.7 | Cut upward speed on early release |
| Apex hang / gravity mod | MISSING | character.rs:633 constant gravity | Lower near apex, higher on descent |
| Fast fall | N/A | none | Skip unless parkour |
| Corner correction | MISSING | none (Rapier slide only) | Nudge past door frames and awnings |
| Ledge forgiveness | PARTIAL | kerb perch lift character.rs:681-689; mantles not ported (character.rs:18) | Port mantle for low walls, planters, docks |
| Step-up / step offset | HAVE | autostep 0.3 m tuning.rs:20-44; character.rs:691-707 | Check camera pivot on SF stairs |
| Slope handling | HAVE | tuning.rs:22-24; character.rs:637-643 | Grade-scaled walk speed on hills |
| Animation cancelling | PARTIAL | emotes cancel (play.rs:2769-2779); car entry has no input cancel (`CarAccess::cancel` unused, car_access.rs:66) | Movement cancels the car-door approach |
| Animation principles | PARTIAL | land-hard, crouch transitions test_characters.rs:183-205 | Anticipation and settle on car entry, bike mount, landing |
| Squash and stretch | N/A | realistic style | Skip |
| Easing curves | HAVE | player.rs:566; occupants.rs:53; camera damps | Ease fly start/stop and teleports |
| Root motion | PARTIAL | rate-scaled clips test_characters.rs:211-215 | Run-clip tier to stop foot sliding at clamps |
| Motion matching | MISSING | none | Long-term: starts, stops, turns |
| IK / foot planting | PARTIAL | two-bone foot lock for NPCs behind `--npc-hero`/`--player-dna` (eo-agents/src/pose_pool.rs:419-464); player body has none | Foot lock on the player body on slopes and stairs |
| Procedural animation | PARTIAL | bike lean bicycle.rs:270; head look-at pose_pool.rs:1160 | Player head look-at toward POIs, lean into turns |
| Ragdoll | MISSING | struck walkers only set a flag (people_contact.rs:151) | Simple active ragdoll for struck pedestrians, under `--injury-fx` |
| Juice | PARTIAL | sprint/speed FOV camera.rs:59,541; footsteps, landing, tyre squeal eo-audio/src/city.rs:326,749 | Kerb thumps, gear jolts, wind rush, A/B switch |
| Feedback layering | PARTIAL | player-car crashes are physics only; `CrashImpact` is NPC-only (city.rs:141) | Sound + camera + rumble on player impacts |
| Haptics / rumble | MISSING | no gamepad backend; `RawInput.gamepad` never set | After gamepad: engine load, kerbs, crashes, cobbles |
| Adaptive triggers | MISSING | no gamepad backend | Throttle/brake resistance tied to ABS, wheelspin |
| Aim assist / magnetism | N/A as aim | F picks nearest car within 2.5 m (player.rs:715) | Interaction magnetism: prefer what the camera faces |
| Dead zones / response curves | PARTIAL | radial 0.18, curve 1.8 input.rs:137-171, never fed | Wire gilrs; deadzone in Settings |
| Turn rate / sensitivity | PARTIAL | look sliders; menu forces look_y = look_x (eo-ui/src/lib.rs:1081); `drive_sensitivity`, `sprint_toggle` unread | Wire them; separate Y slider |
| Readability / telegraphing | N/A (no enemies) | `--car-signals` off | NPC brake and turn signals on by default |
| Weight / heft | HAVE | vehicle.rs:21-60; harbour.rs:51-63; momentum.rs | Suspension bob in the chase camera |
| Momentum preservation | PARTIAL | reset on car enter/exit, swim, lifts (player.rs:742,784,531,421) | Carry speed through dismount and swim entry |

## Responsiveness

| term | status | evidence | opportunity |
|---|---|---|---|
| Perceived latency | PARTIAL | look applied per frame (player.rs:302); jump drop; no render interpolation between 60 Hz steps | Fix jump drop; interpolate drawn state |
| Optimistic UI | HAVE (online) | eo-net/src/predict.rs:25-53; eo-app/src/net.rs:859 | Pending cue for server-checked actions |
| Graceful degradation | HAVE | quality tiers, `--no-*` switches, `--stand-ins` | (auto tier drop excluded for hyper, see plan) |
| Progressive enhancement | HAVE | RT/BC feature detection agents.rs:1435, tree_impostors.rs:175 | Show detected features in Settings |
| Skeleton screens | PARTIAL | loading stage eo-ui/src/screens.rs:713-740; buildings fill in on first start | HLOD silhouettes before near tiles cook |
| Instant feedback | PARTIAL | same-frame steps play.rs:2788; dropped taps | Same-frame audio/anim acknowledgement for every tap |
| Debounce / throttle | HAVE | edge taps input.rs:262; F OR'd player.rs:318 | Re-trigger lockout on F |
| Prefetching | HAVE (radial) | collision PREFETCH_M 96 m eo-player/src/world.rs:59-66,1243 | Bias along vehicle velocity and fly heading |
| Loading masking | PARTIAL | lift fade eo-app/src/fade.rs; map and T teleports instant (play.rs:3133-3160) | Reuse fade for teleports until tiles are resident |

## Fun and motivation

Core loop today: free roam on foot, car, bike, boat or fly; change hour and
weather; photos; emotes; map teleport. No code sets a goal, gives a reward or
tracks progress. The only objective is the default text "Explore freely"
(eo-ui/src/lib.rs:182), which the pause screen does not draw.

| term | status | evidence | opportunity |
|---|---|---|---|
| Core loop | PARTIAL | Docs/PLAYING.md; no goal code | A reason to travel: reach and photograph places |
| Meta loop | MISSING | Journal/Inventory/Garage tabs "not yet active" (screens.rs:1706) | Journal of districts, landmarks, photos, persisted |
| Flow | MISSING | no challenge code | Optional timed routes with medals |
| Emergence | PARTIAL | eo-sim/src/social.rs:1; incidents.rs, emergency.rs off by default | Incidents/emergencies on in play (bench first) |
| Systemic design | PARTIAL | weather grip and puddles; pedestrians avoid player | Rain soaks player, wind on bike/boat, crowds react to sirens |
| Affordance | PARTIAL | F/E/R per object (play.rs:3054-3088) | One context key for every interaction |
| Signifiers | MISSING | hints only in window title (house/door.rs:106) | Subtle in-reach highlight on doors, lift buttons, boarding points |
| Discoverability / secrets | MISSING | none | Rooftop views, tunnel art, hidden stairways, dive-site wrecks |
| Variable reward | MISSING | none | Chance sightings (whale, fog rolling in) worth a photo |
| Intrinsic vs extrinsic | PARTIAL | intrinsic only | Keep rewards light: sightseeing log, no currency |
| Mastery curve | MISSING | handling exists, nothing measures skill | Personal bests on famous routes |
| Difficulty curve / pacing | N/A | no challenge content | Rest between routes at viewpoints |
| Rubber-banding (difficulty) | N/A | nothing competitive | Ghost replays only, if races come |
| Risk vs reward | MISSING | none | Riskier routes for better times or rarer photos |
| Meaningful choice | MISSING | none | Mode choice trades speed for what you see |
| Player agency | PARTIAL | V places cars, F8 saves location (play.rs:3431); nothing persists but settings | Persist position, placed cars, discoveries |
| Player expression | PARTIAL | `--bicycle-color`, emotes, photo grades | Outfit and paint pickers in menus |
| Sandbox / toybox | HAVE | free roam; time `[ ] \`, weather K | Time/weather in a radial menu |
| Environmental storytelling | PARTIAL | `--street-life` (off), `--beaver-house` | Street life on (bench), staged park/alley scenes |
| Ambient life | HAVE | traffic, crowds by hour, pigeons; `--npc-life`, `--pigeons`, dogs off | Turn on in play after A/B; react to sprint/honk |
| POI density | PARTIAL | map marks only garages and stations, both flagged (eo-app/src/map_pois.rs) | Landmarks, viewpoints, parks, piers on the map; measure spacing |
| Weenies / landmarks | HAVE | eo-landmarks, on by default | Name them in the HUD when they come into view |
| Golden path | MISSING | fixed spawn bench.rs:49 | First route spawn → Ferry Building → waterfront |
| Breadcrumbing | MISSING | none | Cable car tracks, streetcar lines, lit lamps |
| Onboarding / FTUE | MISSING | controls only in the window title | First-minute control cards that fade once used |
| Teach by doing | MISSING | none | Spawn beside a bike and car with prompts |
| Diegetic UI | PARTIAL | street-name blades (eo-props/src/sign_atlas.rs:8) | Speed and radio on the dashboard |
| Social presence | PARTIAL | `--connect` name tags, emotes, shared clock | Traces of other players at viewpoints |
| Collections | MISSING | none | Districts, viewpoints, lines ridden, birds photographed |
| Daily rhythm | HAVE | footfall/traffic by hour; routines need `--npc-life` | Hour-specific events (commute, fog at dusk) |
| Photo mode | HAVE | eo-app/src/photo.rs | Tag photos with district and landmark; feed the journal |
| Replayability | PARTIAL | weather, time, multiplayer; no saved progress | Daily photo challenges |

## Interface

Biggest finding: `--play`, the mode the launchers start, draws no HUD
(play.rs:3061: "the play window has no HUD"). Compass, radar, street/district
line and prompt plate exist in eo-ui but are drawn only in `--ui` and
`--connect`; `--play` writes prompts and key hints into the window title
(play.rs:3090).

| term | status | evidence | opportunity |
|---|---|---|---|
| Progressive disclosure | HAVE | settings preset first (screens.rs:766, settings.rs:1262) | Fold feature flags under Advanced |
| Information scent | PARTIAL | in-game keybinding list is wrong (screens.rs:1462) | Generate it from the action map |
| Visual hierarchy | PARTIAL | HUD designed (screens.rs:2427), not drawn in `--play` | HUD in `--play`; debug numbers out of the title |
| Gestalt | HAVE | grouped HUD corners screens.rs:2484-2570 | Keep key cap and prompt in one plate |
| Fitts's law | PARTIAL | map zoom buttons small | Large locate-me / set-waypoint buttons |
| Hick's law | PARTIAL | title lists ~12 keys (play.rs:3064) | Show 2-3 actions that apply; rest on a help card |
| Recognition over recall | PARTIAL | time/weather keys hidden | Hold-H help card per mode |
| Consistency | PARTIAL | Settings says E enters vehicles, M map; play uses F, M is radio (screens.rs:1465 vs PLAYING.md) | Fix bindings; one interact style |
| Mental model | PARTIAL | FOV, brightness, sprint toggle, spatial audio stored but unread (eo-ui/src/settings.rs:1302-1321) | Wire or remove dead settings |
| Wayfinding | PARTIAL | HUD street/district line, 13 hard-coded districts (screens.rs:284) | Show in `--play`; new-district banner |
| Minimap / compass | PARTIAL | `--ui`/`--connect` only (screens.rs:2186,2520) | On in `--play` |
| Waypoints / markers | PARTIAL | map pin only teleports (screens.rs:1940) | Pin as waypoint: edge-clamped marker, radar, street route |
| Contextual prompts | PARTIAL | prompt plate screens.rs:2620; `--play` uses the title | All prompts to the plate |
| Focus / controller nav | PARTIAL | keyboard focus in menus; gamepad bindings defined, never read (eo-player/src/input.rs:99) | gilrs backend; pad pass on menus |
| Legibility at distance | PARTIAL | text 10.5-21 px (screens.rs:2581) | UI scale setting; higher HUD minimum |
| Safe area | PARTIAL | 2.4 %/2.8 % margins (screens.rs:2178) | Safe-area setting, default 5 % |
| Accessibility | PARTIAL | invert Y, sensitivity work; `reduced_motion` never set; no remap, colour-blind or subtitles | Remapping, reduced motion, colour-blind map marks |
| Localization | MISSING | strings hard-coded | String table; Spanish and Chinese first |

## Audio

| term | status | evidence | opportunity |
|---|---|---|---|
| Spatial audio / HRTF | PARTIAL | equal-power pan + behind cut (eo-audio/src/spatial.rs:1); setting unused | HRTF option for headphones |
| Occlusion / obstruction | MISSING | fixed high cut per source (city.rs:674) | Ray against footprints; muffle indoors and underground |
| Reverb zones | MISSING | market room tone only (cues.rs:1) | Tunnels, Embarcadero station, garages, canyons |
| Doppler | HAVE | spatial.rs:111; cars, streetcars, ships | Tune for cable cars, sirens |
| Ambience beds | HAVE | 6 beds by place, hour, weather (city.rs:883-952) | Parks, beaches, Chinatown, piers by land use |
| Randomized variation | HAVE | ±5 % pitch, no back-to-back (city.rs:782,802) | Same for synthesised cues, dogs |
| Audio LOD | HAVE | 64 voices, virtual rest (mixer.rs:6-13) | Distant engines → one traffic bed per street |
| Adaptive music | MISSING | radio only (radio.rs) | Soft district/hour music; discovery stingers |
| Priority / voice limit | HAVE | priority 0-7 with hysteresis (mixer.rs:611-634) | Keep prompts and discovery on top |

## Multiplayer

Today: authoritative UDP `eo-server` steps all inputs at 60 Hz, sends
delta-compressed, interest-filtered snapshots at 20 Hz under 96 kB/s per
client; clients predict and reconcile their own player and interpolate
others through an adaptive jitter delay. Remote bodies, name tags, emotes,
shared sky/weather clock, fast travel. Auth is dev tokens only.

| term | status | evidence | opportunity |
|---|---|---|---|
| Client-side prediction | HAVE | eo-net/src/predict.rs:1-13 | Gate predicted-vs-felt latency at 150/250 ms RTT |
| Server reconciliation | HAVE | predict.rs:8-26; eo-server/tests/determinism.rs:205 | Gate `replay_ms_max` |
| Rubber-banding (network) | PARTIAL | correction stats predict.rs:38-50 | Corrections >0.25 m per minute, failing threshold |
| Entity interpolation | HAVE | snapshot.rs:717,739 | Test: 10 Hz + loss, no direction reversals |
| Extrapolation | PARTIAL | snapshot.rs:716,744 capped | Log error at next snapshot; set cap from data |
| Lag compensation | N/A | no hit-scan | Only if contact fairness needs it |
| Rollback netcode | N/A | prediction + interpolation design | Not needed |
| Authoritative server | HAVE | eo-server/src/lib.rs:1-27, token bucket :215 | Forged-check / flood test |
| Tick rate | HAVE | TICK_HZ 60 (proto.rs:124), snapshots 20 Hz | Tracked CPU-per-tick baseline at 16/64/256 bots |
| Delta encoding | HAVE | snapshot.rs:14-23,461 | Bytes delta vs full in the bandwidth tool |
| Interest management | HAVE | eo-net/src/interest.rs | Test: bytes/client flat as city grows |
| Jitter buffer | HAVE | client.rs:349-351,537 | Test at 40 ms jitter |
| Clock sync | HAVE | client.rs:516-537 | Long-soak drift bound |
| Input-to-photon latency | MISSING | none | Key-press → present timestamp in the play bench |
| Bandwidth budget | PARTIAL | `--budget-kbps` 96; budget test snapshot.rs:886 | `eo-server bandwidth` exits non-zero over budget |
| Cheat resistance | PARTIAL | interest hides; inputs quantised; travel validated; dev-token auth | Real auth; plausibility checks; malformed-packet suite |

## Systems correctness

| term | status | evidence | opportunity |
|---|---|---|---|
| Liveness | PARTIAL | timeouts, resume grace, travel replies (eo-server lib.rs:571) | Every reliable request gets a reply or error (test) |
| Deadlock freedom | PARTIAL | no documented lock order in render/stream/sim threads | Document order; channel timeouts |
| Livelock | PARTIAL | NPC progress counters (eo-sim/tests/npc_life.rs:1823) | Same for streaming and region handoff |
| Starvation | MISSING | none for worker pools | Longest wait per job class, bench bound |
| Race conditions | PARTIAL | thread-count-invariance tests; flaky network test (README:2196); no TSan | TSan the flaky test; fix tile insertion order |
| Linearizability | N/A | no shared multi-writer store | — |
| Serializability | N/A | no transactions | — |
| Eventual consistency | HAVE | snapshot.rs:851,886; eo-server/tests/network.rs:212 | 5 s link-cut convergence test |
| Idempotency | HAVE | duplicates dropped conn.rs:179,209 | Replay every reliable message twice in tests |
| Atomicity | HAVE | tmp+rename (33 sites) | Fault-inject crash between write and rename |
| Determinism | HAVE | eo-sim/tests/off_fingerprint.rs; eo-server/tests/determinism.rs:160 | Hash per tick across thread counts in CI |
| Fixed timestep | PARTIAL | 1/60 accumulators (player.rs:315-330, eo-sim world.rs:310); no render interpolation | Interpolate drawn state by leftover/step |
| Float determinism | PARTIAL | rapier enhanced-determinism; same binary/host only | Cross-arch hash test (macOS arm64 vs Windows x64) |
| Large-world coords | PARTIAL | f64 player/net; eye-relative varying; camera and agents f32 | f64 camera-relative transforms before planet scale |
| Invariants | PARTIAL | signals.rs:585; streetscape validate.rs:58; ~19 debug_asserts | Assert replicator invariants in debug |
| Vacuously true | PARTIAL | some non-zero guards; asset-dependent tests skip and pass (README:2113) | Report SKIPPED counts; fail zero-item gates |

## Testing

| term | status | evidence | opportunity |
|---|---|---|---|
| Fuzzing | MISSING | no cargo-fuzz | Fuzz Hello, InputPacket, snapshot decode (untrusted UDP) |
| Property-based testing | MISSING | no proptest/quickcheck | Delta round-trip for any entity set and loss pattern |
| Golden / snapshot tests | HAVE | off_fingerprint tests; window oracle | Record who approves fingerprint updates |
| Regression gates | PARTIAL | `--check-max`, `--check-budget`; CI (release.yml) builds only, runs no tests | CI job: `cargo test -p eo-net -p eo-server -p eo-sim` |

## Performance

| term | status | evidence | opportunity |
|---|---|---|---|
| Frame budget | HAVE | bench.rs:560 `FRAME_BUDGET_MS = 10.0`; quality.rs:409 | Per-pass budget table |
| Frame pacing | PARTIAL | eo-render/src/pace.rs; AutoVsync; no delta-variance metric | Frame-delta variance in bench JSON |
| Percentile frame times | HAVE | bench.rs:579-590 p50/p95/p99/max; verdict on p95 | Gate on p99 |
| Hitches | HAVE | eo-render/src/hitch.rs; `--perf-hitch-ms` 16.6 | Default 20 ms; hitches per minute |
| CPU- vs GPU-bound | HAVE | bench.rs:1466 | Auto label per segment |
| Bandwidth / fill-rate bound | MISSING | none | Bytes per pass; Rgba16F chains |
| Draw calls | HAVE | GPU counters lib.rs:163; perf tags | Draws per unique mesh |
| State changes | MISSING | ~228 `set_pipeline` sites, no count | Count switches; merge shared-layout pipelines |
| Instancing / batching | HAVE | props_instance.wgsl, multi_draw_indexed_indirect | Ground plants and litter through the props path |
| GPU-driven rendering | HAVE | cull.wgsl, counted.rs | Leaf-fall list, rooms |
| Indirect draws | HAVE | counted.rs:955; `--no-indirect-count` | Tighten emulated bounds after cuts |
| LOD | HAVE | eo-kit/src/lod.rs; arbor 6000/900/320 | meshopt chains for kit and Blender buildings |
| HLOD | HAVE | hlod.rs, hlod_bake.rs, hlod_district.rs | Bake trees and props into cell proxies |
| Impostors | HAVE | tree_impostors.rs, impostor_bake.rs | Ground plants and furniture past 60 m |
| Culling | PARTIAL | frustum + HZB (cull.wgsl:558); no screen-size cull | Projected-pixel cull for props, plants, litter |
| HZB | HAVE | occlusion.rs two-phase | Apply to props, plants, HLOD trees |
| Streaming | HAVE | view_detail.rs, street.rs workers, upload ring | Route-predictive prefetch |
| Asset compression | PARTIAL | BC7/BC5 textures; vertices mostly Float32 | 16-bit positions/UVs, oct normals |
| Shader precompilation | PARTIAL | compile_ms logged; no PipelineCache; lazy TAAU pipeline | Build every toggleable pipeline at load |
| Shader permutations | HAVE | look.rs:1622 ShaderFeatures | Report count; prune never-on flags |
| Register pressure | PARTIAL | rt_gi.rs:9 notes; `[PERF:SHADER]` counts | Split draw.wgsl uber-shader; Xcode occupancy |
| Async compute | N/A (wgpu single queue) | none | Reorder independent compute into idle gaps |
| Time slicing | HAVE | probe.rs one face/frame; clouds; impostors | Far cascades every 2-4 frames (if pixel-equal) |
| Job system | PARTIAL | dedicated threads; no job scheduler | Job pool for props cook and CPU encode |
| Data-oriented design | PARTIAL | flat GPU instance buffers | SoA for per-frame CPU lists |
| Alloc-free frames | PARTIAL | eo-render/src/alloc.rs; ring prewarm; no counter | Per-frame allocation counter in hitch records |
| Dynamic resolution | PARTIAL | `--render-scale`, `--taau` fixed | Excluded for hyper (no-cuts rule) |
| VRS | N/A (not in wgpu) | none | Excluded |
| GPU timers | HAVE | timestamp_writes; `--perf-tags gpu` | Timers on every pass (some pass None) |
| Overdraw | MISSING | none | Overdraw debug view |
| Thermal throttling | MISSING | no soak | 20-minute soak, sustained p99 |

## Light

| term | status | evidence | opportunity |
|---|---|---|---|
| PBR | HAVE | eo-render/src/look_light.wgsl:1-15 | Albedo/roughness range validator over CC0 and kit |
| Linear colour | HAVE | sRGB array sampling; filmic at end | Debug flag for sRGB-tagged normal/ORM maps |
| HDR rendering | HAVE | Rgba16Float targets | False-colour EV overlay vs SF photos |
| GI | HAVE | `--screen-gi` (on in play); ambient volume; `--rt-gi` off | Coloured bounce into shaded canyons |
| Multi-bounce GI | PARTIAL | AO multi-bounce only; rt_gi one bounce | Second bounce through a world-space cache |
| Path tracing | PARTIAL | rt_path_trace.rs/.wgsl untracked, not in lib.rs, no `--path-trace` parse | Wire as a reference mode for calibration |
| HW ray queries | HAVE (flagged) | rt_scene.rs; `--glass-rt` on in play; `--rt-gi`/`--rt-shadows` off | Props, trees, agents into the traced scene |
| BVH / BLAS / TLAS | HAVE | rt_scene.rs:421,696,1118 no refit | AllowUpdate refit for dynamic instances |
| Radiance cache | MISSING | none | World-space radiance cache fed by ray queries |
| DDGI | MISSING | none | Alternative to the radiance cache |
| Surfels | MISSING | none | Low priority |
| Voxel GI | MISSING | none | Low priority (HW RT exists) |
| SSGI | HAVE | `--screen-gi` visibility bitmask | Off-screen fallback from cache |
| ReSTIR | PARTIAL | rt_path_trace.wgsl reservoirs, unwired | ReSTIR DI for night street/shop/car lights |
| Importance sampling | HAVE | probe_sky.wgsl:23; rt_reflect VNDF | — |
| Next-event estimation | PARTIAL | rt_path_trace only | NEE in rt_gi hits |
| Russian roulette | PARTIAL | rt_path_trace only | Comes with the path tracer |
| Light / reflection probes | PARTIAL | one viewer cube; probe_grid at hyper only | Probe grid at high and in play |
| IBL | HAVE | SH9 + prefiltered mips | Local probes into diffuse IBL |
| Area lights | PARTIAL | tube lights under `--interior-pbr` (off) | LTC area shading for shop windows, signs |
| IES / photometric | PARTIAL | candela scalars; no beam profiles | IES profiles for SF cobra-head and LED lamps |
| Light clustering | HAVE | sky_lights.wgsl 16x9x24, 32 per cluster | Report overflow |
| Emissive surfaces | PARTIAL | lights the scene only under `--rt-refine` (off) | Lit windows and neon feed GI |
| Caustics | PARTIAL | underwater only (water.wgsl:1391) | Sun caustics off glass towers onto streets |
| Physical sun/sky | HAVE | `--phys-sky`; eo-look atmosphere.rs | Validate noon lux/EV vs photo metadata |

## Shadows and darkness

| term | status | evidence | opportunity |
|---|---|---|---|
| Shadow maps | HAVE | `--shadow-map` 3072 | Texel density per metre in perf logs |
| Cascaded shadow maps | HAVE | eo-look/src/shadow.rs:14 (3) + `--far-shadows` | 4th cascade or VSM for long views |
| Virtual shadow maps | MISSING | none | Crisp distant building shadows on hills |
| Ray-traced shadows | HAVE (off) | `--rt-shadows` pulled 12-03: trees missing from the traced scene | Tree proxies in TLAS, then re-enable |
| PCF / PCSS | HAVE | `--soft-shadows` on in play | — |
| Contact shadows | HAVE | look_light.wgsl:987 | — |
| Shadow bias | HAVE | `--shadow-slope-bias`; normal offset | — |
| AO | HAVE | GTAO; RTAO = `--rt-contact` (off) | rt_contact near camera for kerbs, cars |
| Specular occlusion | HAVE | look_light.wgsl:1344 | Drive from bent-normal cone |
| Bent normals | PARTIAL | 2.5D skyline field only | Per-pixel bent normals from GTAO |
| Capsule shadows | HAVE | `--people-capsules` (on in play) | Player avatar capsule too |

## Materials and surfaces

| term | status | evidence | opportunity |
|---|---|---|---|
| BRDF | HAVE | look_light.wgsl:475; copies in rooms.wgsl:1054, people_hero_common.wgsl:476 | Merge GGX copies |
| GGX | HAVE | look_light.wgsl:475 | — |
| Multi-scatter energy comp. | MISSING | split-sum DFG only (look_light.wgsl:493,1152) | Fdez-Agüera term: rough metal less dark |
| Clear coat | HAVE | `--car-finish`; glazing coat | — |
| Sheen | PARTIAL | cloth only (agents_draw.wgsl:727) | Awnings, umbrellas, linens |
| Anisotropy | PARTIAL | troughs; interiors (off) | Brushed steel furniture, kiosks, rails |
| SSS | PARTIAL | hero skin behind `--npc-hero` (off) | Pre-integrated skin for crowds |
| Translucency | HAVE | leaf transmission | Backlit awnings, banners |
| Thin-film | MISSING | none | Oil sheen at gas stations, lots |
| Fresnel | HAVE | Schlick look_light.wgsl:487 | — |
| Roughness/metal workflow | HAVE | ORM triplanar | — |
| Normal mapping | HAVE | street_pbr.wgsl:61; CC0 | — |
| POM | PARTIAL | paving near eye; interior rooms | Facade brick, stone bases, kerbs |
| Displacement | MISSING | water only | Cobbles and cable-car slots near camera |
| Detail maps | PARTIAL | facade.rs:396; street detail normal | General close-range detail for CC0 |
| Triplanar | HAVE | draw.wgsl:2464; cc0.wgsl:1093 | — |
| Anti-tiling | PARTIAL | paving only (street_pbr.wgsl:833) | Stochastic tiling for asphalt and sidewalk CC0 |
| Decals | HAVE | cc0_decals.rs street wear | Facade graffiti, posters, stains |
| Weathering | HAVE | weathering.rs, facade_age.wgsl | — |
| Wetness / puddles | HAVE | `--wet-surfaces` (on in play) | — |
| Snow / dust | N/A snow; PARTIAL dust | street_pbr.wgsl:106 | Gutter dust and litter |
| Texel density | PARTIAL | not tracked | Texel-density debug view |
| Virtual texturing | MISSING | none | Unique aerial/pavement detail per tile |
| Scanned materials | HAVE | `--cc0-4k` 4096 | — |
| Material layering | HAVE | height blend street_pbr.wgsl:837 | — |

## Reflections

| term | status | evidence | opportunity |
|---|---|---|---|
| SSR | HAVE | sky_light.wgsl:1346; `--screen-reflect` | — |
| RT reflections | HAVE (flagged) | `--glass-rt` on in play; `--car-rt` off | `--car-rt` in play |
| Planar reflections | HAVE | water_ppr.wgsl (sea) | Park lakes, flooded gutters |
| Box projection | MISSING | probes sampled at infinity | Parallax-correct probe_grid to canyon boxes |
| Glossy reflections | HAVE | VNDF; roughness mips | — |
| Hybrid reflections | HAVE | `--unified-reflect` | — |

## Sky, air and water

| term | status | evidence | opportunity |
|---|---|---|---|
| Physical sky | HAVE | eo-look/src/atmosphere.rs | — |
| Aerial perspective | HAVE | AP LUT; `--haze-medium` | `--air-lens` once reviewed |
| Volumetric fog | HAVE | lit_fog.wgsl (`high`) | — |
| God rays | HAVE | `--god-rays` | — |
| Volumetric clouds | HAVE | sky_clouds.wgsl | — |
| Participating media | HAVE | atmosphere.rs; underwater.wgsl | — |
| Height fog | HAVE | marine layer sky_common.wgsl:25 | Fog banks spilling over Twin Peaks, Sutro |
| Rain | HAVE | sky_fx.wgsl; `--weather-fx` | Streaks lit by lamps and headlights |
| FFT ocean | HAVE | water_fft.wgsl; spectrum.rs | — |
| Foam | HAVE | water.wgsl:18,47 | — |
| Shoreline wetness | HAVE | water.wgsl:758 | — |
| Underwater | HAVE | underwater.wgsl | — |
| Refraction | HAVE | water.wgsl:16-21 | Through building glass and car windows |

## Camera

| term | status | evidence | opportunity |
|---|---|---|---|
| Tone mapping | HAVE | AgX look_cine_camera.wgsl:33 | — |
| Exposure | HAVE | `--auto-exposure-v2` (on in play) | — |
| Grading / LUT | HAVE | grade.rs:409 | — |
| White balance | HAVE | cine_camera.wgsl:175 | — |
| Physical camera | PARTIAL | f-stop in photo mode only; fixed 180° shutter | One camera model in gameplay |
| DOF / bokeh | HAVE | dof.rs; photo_mode bokeh | — |
| Motion blur | HAVE | motion_blur.rs | — |
| Bloom | HAVE | `--bloom` | — |
| Lens flare | PARTIAL | spikes only (`--lens-flare`) | Sun ghosts, veiling glare down E-W streets |
| Chromatic aberration | MISSING | none | Subtle edge CA, photo mode, off switch |
| Vignetting | HAVE | look_cine_camera.wgsl:614 | — |
| Film grain | HAVE | look_cine_camera.wgsl:497 | — |
| Lens distortion | MISSING | none | Phone-wide distortion for photo matching |
| Halation | HAVE | `--lens-halation` | — |
| Image stability | PARTIAL | `--taa-polish`; no metric | Still-camera frame-difference bench check |

## Anti-aliasing and temporal

| term | status | evidence | opportunity |
|---|---|---|---|
| TAA | HAVE | sky_resolve.wgsl | — |
| TAAU | PARTIAL | `--taau`, scale 1.0 | Excluded for hyper (no-cuts rule) |
| MSAA/FXAA/SMAA | PARTIAL | `--msaa 1/4` only | SMAA ahead of TAA for cables and wires (if pixel review passes) |
| Ghosting | HAVE | clamps | — |
| Disocclusion | HAVE | sky_resolve.wgsl:882 | — |
| Motion vectors | HAVE | sky_velocity.wgsl | Vectors for wind foliage and water |
| Denoising | HAVE | à-trous + temporal | SVGF variance guidance |
| Specular AA | HAVE | look_light.wgsl:55-63 | Toksvig/LEAN in normal mips |
| Mip mapping | HAVE | hardware mips | — |
| Anisotropic filtering | HAVE | 16x; facade detail 4x | Facade detail map to 16x |
| Temporal stability | PARTIAL | no flicker metric | Still-camera frame difference in bench |
| Blue noise | PARTIAL | clouds only; IGN elsewhere | Spatiotemporal blue noise for RT, SSGI, AO |

## Geometry and detail

| term | status | evidence | opportunity |
|---|---|---|---|
| Meshlets / virtual geometry | MISSING | none | Compute cluster cull for dense facades, arbor |
| Mesh shaders | N/A for now | wgpu experimental | Compute cluster cull instead |
| Alpha to coverage | PARTIAL | hero hair only | Leaf cards, lawn blades with MSAA |
| Alpha test vs blend | HAVE | props_leaf_pbr.wgsl:125 | Keep cutouts in depth prepass |
| OIT | MISSING | none | Weighted-blended OIT for glass, rain, smoke |
| Hair and fur | HAVE | `--strand-hair`; fur shells | Card-hair LOD for crowds |
| Cloth | MISSING | static only | Vertex wind on flags, awnings, laundry |
| Skinning / blend shapes | HAVE | eo-agents rig.rs; morphs | Correctives at knees, shoulders |
| Silhouette detail | HAVE | eo-kit lod.rs silhouette retention | Roof clutter into cell HLOD |
| Bevels / edge wear | PARTIAL | relief bevel normals eo-kit mesh.rs:187 | Shader rounded edges, chipping on trims, stoops |

## Nature

| term | status | evidence | opportunity |
|---|---|---|---|
| Foliage translucency | HAVE | props_leaf_pbr.wgsl:25-49 | Into lawn blades and ground plants |
| Wind animation | HAVE | props_types.wgsl:197-237 gust front | Per-branch pivots baked by arbor |
| Grass blades | PARTIAL | park lawns 0-44 m; `--turf-sward` opt-in; wild ground is shader | Clumped blades on hills, verges, kerb strips |
| Procedural scattering | HAVE | ground_plants/placement.rs | Slope, moisture, canopy-shade rules |
| Biome rules | HAVE | terrain_cover.rs; veg_region.rs (grid empty in base) | Fill veg_region grid |
| Tree growth models | HAVE | arbor grow2.rs space colonization | Cypress, pine, eucalyptus |
| Leaf litter | PARTIAL | kerb litter ids; `--leaf-fall` | Canopy- and wind-driven litter decals |
| Terrain blending | PARTIAL | rock rim sink; trunk sink; contact AO | Depth-fade blend where rocks/walls/kerbs meet soil |
| Erosion / hydrology | N/A | real DEM | Flow accumulation for wetness and plant moisture only |

## Production and quality

| term | status | evidence | opportunity |
|---|---|---|---|
| Kill switches | HAVE | ~454 `--no-*`; off-equals-before fingerprints | Medium-tier shader text unchanged test |
| A/B captures | HAVE | `--pair-before`; critic capture_round.py | GPU/driver in manifests; refuse mismatched pairs |
| Blind review | PARTIAL | tools/critic/blind_pack.py; no native round held; verdict REJECT | First native round on scene cards |
| Reference matching | PARTIAL | critic photoref_*.py, metrics.py | Pose-matched boards at EXIF time and sun |
| Look development | PARTIAL | eo-look virtual chart test (failing) | `--lookdev` scene: spheres, grey card |
| Telemetry / heatmaps | PARTIAL | local perf logs only | Server-side bot/playtest heatmaps, privacy reviewed |
| Playtesting | PARTIAL | Docs/PLAYING.md | Silent-observation form and stall log |
| Crash reporting | MISSING | no panic hook | Hook: backtrace, build hash, switches to settings folder |
| Bisecting | MISSING | none | `git bisect run` wrapper over fingerprints + one bench path |
| Visual regression | PARTIAL | `--occlusion-check`; critic SSIM; not in CI | Nightly scene-card SSIM vs last accepted |

## Totals

| status | terms |
|---|---|
| HAVE (incl. behind a switch) | 133 |
| PARTIAL | 105 |
| MISSING (incl. 1 with a bug) | 53 |
| N/A for this game | 17 |
| **total** | **308** |
