# Engine infrastructure blueprint

This is the implementation plan for a reusable, agent-native engine for photorealistic projects. Earth Online is the first client. A second client must work before we call the separation complete.

**First deliverable.** Open an empty studio scene with no Earth files installed. A person and two agents can see the same task board, review two alternative looks from the same camera, change a lamp, and compare CPU time, GPU time and the resulting pictures. No application rebuild for a value change. Rejecting either proposal restores its predecessor without losing the other work.

**Current state.** Proposed architecture with an initial inventory and review tool. Implementation and migration are tracked separately [below](#implementation-board). Local reservations and offline diagnostics are available. Engine extraction, a live native editor, enforcement at publication and fresh runtime comparisons remain open.

Start with [engine and project boundaries](#what-belongs-where), [the source inventory](#first-inspection) or [the task board](#implementation-board). Follow the [performance and production plan](ENGINE-PERFORMANCE-PLAN.md) to reproduce severe lag in parallel with mapping dependencies, defining the command interface and tracing presented frames. Each has a separate acceptance test.

## What belongs where

| Layer | Owns | Examples |
| --- | --- | --- |
| Engine host | Process, window, GPU device, time, job system, stable handles, project mount, resource lifetimes, transactions, recovery and telemetry | One renderer and one simulation clock per session. Headless and interactive use the same host. |
| Engine capabilities | Reusable rendering, math, physics, animation, audio, input, networking primitives, asset cook and streaming, editor and instrumentation | Tone mapping, light transport, ray queries, material response, exposure, camera model, geometry buffers, mesh import and a reusable procedural graph evaluator. |
| Optional modules | Domains that more than one project might use and that can be absent | Terrain, geographic coordinates, weather, traffic primitives, water, human rigs, architectural generation. Each declares its requirements and interfaces. |
| Project | Assets, scene hierarchy, geometry creation and procedural recipes, art direction, lights, placements, camera bookmarks, game logic and simulation rules | Earth Online supplies city data, roads, generated buildings, vehicle fleet, lamp placements, measured tables, vegetation choices, population and game UI. |
| Session | Personal workspace and experiments | Task claims, private camera, proposed overrides, pending imports, comparisons, temporary builds. Explicit promotion is required to change a shared project or engine default. |

The editor is an engine client. A project may contribute inspectors and domain operators through the same commands. The renderer receives typed geometry, pose, material, light, volume and view records. It must be possible to remove Earth Online entirely without putting substitutes for its game systems into the host.

The following edits illustrate the boundary.

- Change a lamp's transform, temperature or intensity in a project. Change the shared light sampling or shadow algorithm in the engine. Record the two changes independently.
- Tweak exposure or the film curve through bounded uniforms. Edit a tone-map operator in an engine shader preview. Keep the project's selected look and calibrated inputs in its versioned profile.
- Author a façade generator and vary its seed in the project. The engine owns graph scheduling, deterministic generation, asset handles, upload and invalidation. A changed roof rebuilds only the affected products.
- Choose reflection quality and ray distance for a shot in the project. Ray scene construction, backend support, history validation and fallback belong to the engine.

## Where the existing implementation helps

The baseline is [4e010167a](https://github.com/duolahypercho/earthonline/commit/4e010167aa4bc86ddf1f3503f7c55248ba44a94e). The existing [engine plan](EARTH-ENGINE-PLAN.md), [live host](../native/tools/earth_perf/README.md), [visual review](VISUAL_QUALITY_GATE.md) and [contributor rules](../AGENTS.md) still apply. Update the existing systems in place. Do not start a second runtime.

| Starting point | Keep | Extract or extend |
| --- | --- | --- |
| [Application composition](../native/eo-app/Cargo.toml) and [renderer dependencies](../native/eo-render/Cargo.toml) | Native Cargo, wgpu, existing window and render passes | The application directly names 23 other workspace crates. The renderer names 14, including streets, landmarks, hills, props and agents. Invert these dependencies one submission interface at a time. |
| [Table installation](../native/eo-builtin/src/lib.rs) and [data layer](../native/eo-data/src) | Verified loading and fallback | Split general data contracts from city records. The project registers packages and supplies the table provider. No SF lookup during engine bootstrap. |
| [Scoped edits](../native/eo-data/src/scoped.rs), [editor](../native/eo-app/src/play/live/editor.rs), [F2 drawer](../native/eo-app/src/play/live/panel.rs) and [UI](../native/eo-ui/src/photo.rs) | Typed scopes, revisions, transactions, history, placement and existing native panels | Move the host-facing commands out of the play-specific adapter. Generalize the drawer into a docked editor in the same window. Keep gameplay HUD and game input in the project. |
| [Switches](../native/tools/registry/switches.json), [decisions](../native/tools/registry/decisions.json), [activation](../native/eo-app/src/switch_census/activation/runtime.rs) | Launch parsing, opt-outs, tests, current scene observations | Stable feature descriptors and typed values for all clients. Resolve legacy flags as compatibility aliases. |
| [Preview](../native/eo-app/src/play/live/hot.rs), [resident code](../native/eo-app/src/play/resident), [eo-hot](../native/eo-hot/src), [watcher](../native/tools/earth_perf/sync.py) | One live process, private previews, guarded reload, per-worktree comparisons, recovery | Persist task identity, explicit project membership, edit provenance, build reasons and cache reuse. Existing host layout changes can restart. Limit hot code to validated interfaces. |
| [Frame stamps](../native/eo-render/src/pass_stamps.rs), [telemetry](../native/tools/earth_perf/telemetry.py), [comparisons](../native/tools/earth_perf/reports.py) | Timing, noise checks and shared GPU access | Frame and resource lineage, task attribution, critical path, cache misses, reproducible comparisons. |

## First inspection

Run `python3 native/tools/engine_inspector.py` from the repository root. Open `tmp/engine-inspector/index.html` or the adjacent `quality.csv`. With an existing full shared host, add `--live` to request one paired renderer observation and a separate paged model listing. The report runs offline after generation. It has no game loop or write access to the host. A staged settings layer is a local file for `--settings-layer <file>`. The application validates IDs, record-specific conditions and supported scopes.

These counts are scoped to the baseline. Regenerate after launch, source, asset or decision changes. The current collector knows the Earth checkout. Move that knowledge behind the project adapter before allowing another project to supply its own inventory.

| Coverage | Finding | Consequence |
| --- | --- | --- |
| 25 crate source trees | 2,372 tracked Rust and WGSL files under src, including tests. 408 have explicit switch-file links. 1,397 have a link or literal flag mention. | Keep the remaining 975 files visible. A filename, comment or dependency alone cannot establish a quality effect. Account for always-on technologies with no switch. |
| Control identity | 1,889 switch families, 44 profile-only values, 14 decision-only names, 1,947 distinct control names total including aliases. 445 registered families have a recorded decision. | Reconcile identity, aliases and retired entries before assigning ownership. 31 refused, 28 accepted with no detected reader, 25 other-program names. Check each before changing parsers. |
| Quality | 11 profiles. Low, Medium, High and Hyper resolve 474, 481, 551 and 553 true values respectively out of 983 each. High inserts 244 launch arguments, 163 without a direct resolved value. | High requests Nanite pages, city and LOD with no direct readback. Low and Medium resolve RT GI and RT reflections true while Lumen resolves false. Inspect hardware and attachment before claiming runtime use. |
| Dependencies | 108 controls have declared prerequisites. Low and Medium resolve indoor metering and white balance on while cine-camera is off. | Investigate effective use before changing defaults. Compare play with capture too. Eight common values differ and another 23 play values lack capture readback. |
| Numeric quality | High and Hyper differ on just two read-back booleans, probe-grid and probe-sky. [Tier recipes](../native/eo-app/src/quality.rs) also change shadow resolution, shadow counts, fog, geometry, surface and car detail. | Record the final numeric values, budgets, actual resolution, sampling and selected shader variants after overrides. A count of flags cannot measure visual quality. |
| Settings and content | 141 scoped parameters across 31 groups, 127 live and 14 restart, plus 25 material records. The index covers 1,569 shipped media files, 1,191 non-skipped optional manifest entries and 252 source-store records. | File counts do not establish asset identity or use. Join stable logical asset IDs to source, cook, residency, draw and material IDs. |
| Pass timing | 184 census sites, 126 compute and 58 render. 17 timed, 135 conditional, 31 untimed and one unknown. | Sites can encode zero or many passes. Verify query availability and actual submissions. Do not sum overlapping timers. |

Three repeated labels deserve a specific disposition. The two [scalp stacks record](../native/eo-render/src/people_strands/stacks.rs) sites choose alternate depth routes. The two [sky resolve](../native/eo-render/src/sky.rs) sites choose MetalFX preparation or native history. Both bloom-off sites are early-return timestamp markers. None proves duplicate compute. The [first 14 output contracts](../native/tools/registry/products.json) identify the receiver, reuse question and visual failure to test. They support review. Runtime scheduling work is still open.

## Project boundary and boot sequence

1. The host opens a versioned project manifest. Require a project UUID, engine API range, coordinate system and units, packages and hashes, enabled modules, entry scene, quality profiles and allowed operations. Reject incompatible versions before touching the active scene.
2. Resolve module dependencies and capability requirements, then mount immutable packages and a writable project layer. Start from an empty scene if no start scene is requested. A project with no network or geography dependency must initialize neither.
3. Projects publish typed records through stable handles with a generation. A submitted view carries its camera, render size, exposure policy, origin, history generation and visibility mask. Source coordinates, simulation truth and object names stay in adapters. A renderer never calls into a street, vehicle, or NPC library for data.
4. The host validates resources, constructs one frame plan and presents a revision. A project switch cancels stale jobs, waits for outstanding GPU references, retires old handles, and clears project-specific state. Reuse compatible pipelines by interface and device. Never reuse one project's world history or write permission in another.
5. Keep the current deliverable playable through an Earth adapter. Extract camera and calibration scene first, then static meshes, material and light registration, then animation and streaming. Preserve old entry points until both clients pass their fixtures. Remove each legacy route once its callers move.

**Independence test.** In CI build a minimal studio project with a plane, matte sphere, polished sphere, moving occluder, emissive patch, two lights and two cameras generated from engine primitives. Omit the Earth package, optional downloads, Earth binary, private tools and map data. Fail if boot reads an Earth file, loads a game module, or requires a city table. Open Earth after the studio and return. Check resource counts, scene hashes, undo isolation and identical camera replay. Use the same host, importer and passes for both. Audit dependency edges with Cargo metadata for every supported feature set.

## One command interface for people and agents

The UI, scripts, CLI, MCP and automation call the same typed service. Keep current tool names as adapters for existing users. Register queries, commands and events with versioned schemas. Each descriptor declares its stable ID, owning module, inputs and outputs, defaults, units, accepted ranges, enum choices, supported scopes, dependencies, conflicts, device requirements, fallback, cost counters, edit class and undo strategy. Record which controls must remain immutable because they encode physics, unit conversions or trusted data.

- **Inspect** returns value, source, override chain, who last changed it, feature dependencies, active provider, known costs, and which observable changes prove it worked. Paginate large collections.
- **Propose** validates expected project, scene, generation, permission and field versions. Return the exact diff, impacted resources, predicted rebuilds, unsupported settings and diagnostics. Nothing is applied.
- **Preview** pins input versions and opens a private layer sharing immutable assets. Its view may use a separate camera and time sample. No private frame may overwrite the shared camera, player state, temporal buffers or saved project.
- **Apply** submits a typed transaction with actor, task, base revision and idempotency key. At a safe tick or frame boundary, recheck affected fields and atomically publish a new revision or an explicit conflict. A retry returns its previous outcome. A rejected change keeps the last good revision.
- **Observe** exposes accepted, built, applied, submitted and presented revisions independently. Subscribe by event sequence and resume after disconnect. Present the actual fallback reason, including no eligible receivers, unsupported scope, pipeline mismatch, missing asset and pending rebuild.
- **Undo and promote** use inverse field changes with the same conflict checks. Promote a tested patch with its exact base, evidence and approver. A newer edit invalidates incompatible evidence. No last-writer-wins promotion of shared defaults.

### Workspace in the existing native window

| Area | What a person can do | What an agent can request |
| --- | --- | --- |
| Project and revision bar | Choose project, branch, base/proposal, quality, device, playing/paused, undo and redo. See stale and dirty indicators. | Read identity and permission scope, subscribe to changes, compare revisions. |
| Outliner and content browser | Search scene hierarchy, imported and generated assets, variants, materials, provenance, references, collision, cook status, residency and consumers. Select a face or instance. | Query the same handles and relationships, inspect affected instances, propose import or replacement. |
| Main viewport | Orbit, walk, fly, frame selection, set focal length or FOV, move pivot, bookmark POV, lock exposure and time, split or wipe matching views. | Use a private camera by default, target a named pose, request a deterministic capture. Shared camera needs an explicit claim. |
| Inspector | Search all controls by intent, object, material, light, camera, renderer pass or technology. Edit supported values, clear overrides, inspect dependency reasons and compare inherited defaults. | Discover schema, preview edits, inspect activation and produce an exact before/after diff. |
| Task and agent panel | See every task, owner, participating agents, current operation, changed objects/files, readiness, conflicts, build queue, blocked reason, evidence, review and cancellation. | Claim, heartbeat, split work, attach artifacts and submit proposals without editing another session's source. |
| Timeline and profiler | Scrub a frame, select its pass, expand GPU and CPU work, see inputs and consumers, memory peaks, bandwidth, build causes and cost deltas by task. | Filter traces, replay the failing route, isolate a provider, queue one matched comparison and attach the result. |

Support focus and keyboard navigation, numeric entry, searchable options, persistent layouts per user and read-only access. Wheel and drag changes coalesce into a single undo step. A disconnected or snapshot-only view disables live actions. An inactive feature shows why, with a link to its prerequisite. A restart must be visible before confirmation.

### Record one task once

A durable local event journal and materialized task view belong in the shared coordinator. Reuse existing session and job storage and attach immutable artifacts by digest. Export a portable project record. Git remains authoritative for source, package manifests and accepted decisions. The task board is a view of the same data for every participant.

| Record | Required information |
| --- | --- |
| Task | Stable ID, project or engine scope, parent, title, expected outcome, dependencies, owner, participants, priority, state, acceptance checks and budget. |
| Attempt | Agent/session identity, base commit, worktree, task ID, proposal ID, read/write sets, lease epoch, heartbeat and last operation. |
| Change | Typed targets and old versions, resulting versions, code diff or asset recipe digest, dependency invalidations and rollback reference. |
| Build | Reason, input digest, toolchain/device, reused jobs, misses, durations, produced hashes, diagnostics, waiting clients and cancellation. |
| Proof | Candidate and baseline, effective options, project/scene identity, replay, frame IDs, visibility, timing distributions, memory, captures, tests, reviewer and verdict. |

Task flow is **backlog → ready → claimed → editing → preview → verification → review → accepted**. Blocked, rejected, cancelled and superseded attempts retain their history. Ready requires accepted dependencies. Completion requires a working change, its evidence and a decision. An accepted task reopens when an invalidated dependency changes its claim. Expose actions, diffs, outputs and reasons, never hidden agent reasoning, credentials or raw private chat. Scope access per project, with observe, preview, edit and promote roles.

### Multiple agents on the same thing

- Multiple agents may study the same task or prototype competing solutions concurrently. Each attempt gets its own layer and worktree, and an immutable base. Share one engine and bounded queues for compilation, cooking and GPU work.
- Merge non-overlapping fields even when the global revision advanced. Recheck every read dependency. Treat transforms, shader interfaces, geometry topology, ordered lists and coupled physical values as atomic units. Two edits to the same property stay as explicit alternatives. A clean Git merge alone cannot authorize a semantic merge.
- Claim only the publication target while committing. Use expiring leases with increasing epochs. A returning expired worker may submit a new proposal but cannot publish through an old token. Save pending work across disconnects. Duplicate submissions are harmless.
- Batch compatible edits into a candidate and compare each change in isolation plus the combination. If the combination regresses, retain the last good result, isolate interacting changes and report unmeasured attribution honestly. Never add individual FPS savings together.
- A user can pause, inspect or cancel a particular attempt. Cancel downstream work only if nobody else needs it. Prioritize interactive previews over background builds while reserving progress for queued jobs. Apply backpressure using CPU, memory, disk and GPU limits.

**Concurrency fixture.** Agent A adjusts the tone curve. B changes a lamp. C proposes a competing tone curve. D edits a shared shader dependency. A and B compose, A and C remain alternatives, D invalidates both dependent pipelines. Run once with a crashed agent, duplicate delivery, stale evidence and an out-of-order compile. Exactly one selected candidate is presented. The other work remains inspectable and rollback restores the same image, within the agreed noise tolerance.

## Rebuild only affected work

Keep the loaded host, one dependency graph, and the compiler and cook caches. Nodes include source inputs, recipes, imported records, shader includes and variants, interfaces, pipelines, scene cells, collision, draw lists, acceleration structures, temporal histories, packages and evidence. Each edge declares which input changes the consumer reads. The compiler continues to own Rust dependency discovery. Do not implement a second compiler or fork a full build tree per agent.

Use content fingerprints including schema, dependency outputs, feature set, target, compiler or cooker version, profile and relevant device capabilities. Deduplicate in-flight jobs by the same complete key. Register subscribers instead of compiling again. Changes to private camera state must not poison the shared cache. The scheduler records a reason for every invalidation, the affected closure, and why each node hit or missed. Stop propagation when the affected output is unchanged. A requested edit is not a rebuild order.

| Edit | Smallest route to attempt | Escalate only when |
| --- | --- | --- |
| Camera, FOV, sun direction, lamp, exposure or scalar tone setting | Apply a validated value, upload dirty ranges, refresh affected views, light tiles and incompatible histories | A changed value crosses a resource or shader specialization boundary |
| Technology on/off | Reuse compatible resident resources and pipelines. Show blockers and fallback. Release unused resources after fences. | The required variant is absent, a resource descriptor differs or the backend is unsupported |
| Shader function or tone operator | Recompile affected entry points and dependent variants in the background. Validate reflection, bindings, target formats and a small fixture, then swap at a frame boundary. | Binding layout, host type, render target format or the dependency interface changes |
| Texture or material | Reimport changed content and update relevant mip pages or table fields. Keep stable IDs. | Layout, sampler contract or permutation changes |
| Moved object or edited mesh | Update instance bounds and transform or cook changed primitives. Refit compatible ray structures. Invalidate affected shadow, collision, navigation and GI regions. | Topology requires rebuilding that geometry's structures or changed bounds cross cells |
| Generated content | Re-evaluate dirty recipe nodes, seeds and spatial neighbors required by the operator. Cancel older generations. | A schema or recipe interface changes for all consumers |
| Gameplay code within the resident interface | Compile the affected library, restore versioned state, run the small trace, switch generations between frames | Incompatible ABI, unsupported target, unsafe state migration or validation failure |
| Engine types or public interfaces | Rebuild affected crates and reverse dependencies in the same build cache. Prepare a replacement while the old process remains usable. | A safe swap is impossible. Checkpoint, restart and validate restoration or roll back. |
| Changed compiler, global build options, incompatible cache or release proof | Report why wider invalidation or a clean build is needed | Never silently delete a working cache to resolve a local error |

Preview and release have separate trust and validation. Publish only complete results, atomically. Reject stale generations even if compilation finishes successfully. Quarantine failures by input digest. Keep the last good pipeline and expose diagnostics with the affected agents. Use memory and disk budgets, pin live resources and checkpoints, and remove unreferenced entries first. Record cold, warm and no-op performance. A no-op save and an ordinary uniform edit must compile zero crates and zero pipelines. Editing one shader must compile zero Rust crates when its interface is unchanged.

## One owner for each result

Assign every logical result an owner and versioned contract. A provider advertises inputs, outputs, valid scopes, precision, compatible hardware, invalidations, fallback and measurement. Consumers request a result through the contract. Multiple techniques may compete for the same result in an experiment. The planner selects one producer for each compatible request or an explicit composition with defined inputs, coverage and weights.

A work key includes product, provider version, input generations, relevant scene and pose revisions, receiver set, view or light, time sample, region, resolution, format, quality and history epoch **only where they influence that result**. Do not key all work on a global frame number. Two consumers can share a valid acceleration structure across views. Two cameras cannot generally share screen-space reflections. Two cascades, disjoint updates and different bounces can intentionally run the same kernel. A read of cached lighting is distinct from computing it.

1. Before scheduling, reject cycles, incompatible producers and undeclared overlapping writes. Collapse identical pure requests and share the completed resource. Preserve side effects and explicit reductions.
2. At execution, record every invocation with its output range, inputs, consumers, cache hit or miss, dispatch size, bytes and timing. Flag same-key recomputation, identical output regions with multiple writers, zero consumers and stale invalidations separately.
3. Start in observe-only mode. Confirm matches with output comparisons and real frame timings. Enable reuse one product at a time, beginning with an immutable cook or upload. Keep a bypass for parity tests.
4. Before removing a technology, prove equivalent coverage including unsupported hardware, missing content, motion, history resets and quality tiers. Preserve distinct cheaper fallbacks. Keep rejected alternatives and the reason in the decision history.

## FPS and visual evidence

**The unit of analysis is a presented frame.** Link task, applied revision, scene seed, pose, time, viewport, effective resolution, quality, active backends and present sequence. Carry the submission identifier through delayed GPU query readback. If a timer is unavailable or late, show missing data. Never substitute zero or attribute an older GPU result to a newer edit.

| Track | Record | Diagnosis |
| --- | --- | --- |
| Presentation | Frame intervals, actual displayed frames, repeated or dropped frames, VSync cap, drawable wait, render scale and upscaler | Distinguish a display cap from simulation, CPU or GPU work. |
| CPU | Simulation ticks, animation, visibility, streaming, job queue, encoding, compilation, synchronization, idle and blocked spans by thread | Show wall time on the critical path separately from summed worker CPU time. |
| GPU | Queue, pass, dispatch, draws, primitives, samples, rays, occupancy where available, start/end timestamps, dependencies and barriers | Critical path, overlap, bubbles, attachment bandwidth and repeated work. Keep unmeasured intervals visible. |
| Memory and IO | Live and reserved bytes, high-water marks, residency, eviction, missing pages, transfer bytes, read latency and cook cache misses | Separate shader hitches and first-use uploads from sustained load. |
| Visual quality | Effective provider, eligible objects, contributed pixels or samples, fallback, exposure and motion history, paired images and reviewer outcome | Distinguish configured, initialized, eligible, submitted, contributing, measured and accepted. No inference from an enabled flag alone. |

Display FPS as delivered frames divided by elapsed seconds. Report frame times in milliseconds with p50, p95, p99, worst frame, counts above the target and a hitch timeline. Show sample size, warm-up, measurement interval, power mode, device, renderer build, refresh rate and profiler overhead. Keep cold travel, steady state and editor overhead separate. Show the existing per-tier budgets, including the 10 ms Medium target. Mark short samples insufficient for tail claims.

Compare the same camera path, scene state, weather, time, input sequence, exposure policy, resolution and feature set with one declared difference. Test fixed resolution first, then the actual dynamic profile. Run repeated alternating A/B rounds under the existing GPU scheduler. Report noise, change in frame milliseconds and memory, present rate, and visible tradeoff per path. Use full play pipelines for acceptance. Never infer a saved frame time from the sum of pass times. Replay the combined candidate after isolated measurements.

Suppose a GPU spike appears while turning toward a street. Select the slow frame, trace the upload back to the generated mesh and triggering task, compare input generations, then inspect whether repeated uploads share a key and output. Turn off candidate reuse and replay the same turn. Require matching visible geometry, collision and ray hits plus reduced upload bytes and repeatable improvement outside noise. When the frame is CPU-bound, report the GPU saving separately.

## Quality coverage for every technology

Use one record per canonical feature, including always-on systems. Link existing aliases, source files and behavior tests. Track applicable project, module, consumers, surfaces, prerequisites, selected implementation, parameter ranges, tier values, live or rebuild route, fallback, counters, fixtures, cost and acceptance. Keep an explicit unknown with an owner wherever the engine cannot answer. New products must register consumers and tests before default promotion.

| Area | What to test in addition to frame cost |
| --- | --- |
| Geometry, LOD, streaming and generated content | Near detail, silhouettes, seams, popping, camera-cut recovery, correct contact and collision |
| Materials, textures and lighting | Energy, scale, exposure, normal response, shadow reach, leakage, night readability and interior transitions |
| Reflection, transparency, water and atmosphere | Offscreen continuity, ordering, refraction, transmitted energy, horizons and changing weather |
| Character, foliage, animation and effects | Pose agreement, temporal aliasing, motion vectors, skin, hair, wind, silhouettes and moving shadows |
| Camera, antialiasing, reconstruction and post | Input latency, sharpness, ghosting, focus, clipping, camera cuts and native vs scaled output |
| Simulation, physics, interaction, audio and networking | Determinism, authority, contact, latency, synchronization, spatialization and behavior under load |
| Tools, build and host | Preview latency, conflict handling, no-op cost, restoration, undo, trace completeness and stale result rejection |

Begin with the studio. Then run project-owned regression scenes for interior, street, tunnel, shore, vegetation, character close-up, night drive and rapid regional travel. Test each relevant quality level, hardware path, unsupported path and missing-content fallback. Record baseline, alternative, exact changed fields, matched captures, memory, timing and decision. The current [Earth visual gate](VISUAL_QUALITY_GATE.md) remains **REJECT** for the AAA-level claim. It is a project outcome and must not become an engine-wide claim.

## Implementation board

This table is the initial task record. Until the shared service can import it, edit the row in the task's worktree and attach the test, trace or decision in the final column. Keep IDs stable. Each row has one accountable area. Unassigned attempts stay open. Derive readiness from prerequisites. The build and task services must import these IDs, preserve history and export a reviewable snapshot. Retire the editable table at that handoff to avoid two sources of truth.

| ID | State | Area | Requires | Task | Acceptance test | Evidence |
| --- | --- | --- | --- | --- | --- |
| B01 | available | Tools | — | Inspect quality and source coverage | Generate searchable control, tier, pass, parameter, material and file coverage. Missing readback stays visible. | [Inspector](../native/tools/engine_inspector.py) |
| B02 | available | Tools | — | Register migration decisions | Record separate migration decisions with unique IDs, prerequisite checks and evidence requirements. | [39 entries](../native/tools/registry/migrations.json) |
| B03 | open | Architecture | B01 | Map engine-to-project dependencies | Inventory the Cargo edges, hard-coded paths, embedded data and startup calls. Classify each as host, optional module, adapter or project. Reject new engine-to-project edges. | — |
| B04 | open | Host | B03 | Define the project manifest | Validate the project manifest, namespaces, API ranges and permissions. Reject incompatible projects without replacing a good scene. | — |
| B05 | open | Host | B04 | Start an empty project | Boot an empty project with the current device, window, UI and clock. Trace file access and prove no city package is required. | — |
| B06 | open | Render | B05 | Render a calibration studio | Accept generic cameras, mesh handles, instances, materials, lights and views. Render the calibration studio from two bookmarks. | — |
| B07 | open | Project | B06 | Connect Earth through a project adapter | Move one Earth mesh and light through the same interfaces. Compare transforms, materials, collision, light and IDs in normal play. | — |
| B08 | open | Tools | B01 | Share commands across UI and agents | Define versioned command and event schemas. Demonstrate identical requests and errors from native UI and agent API. | — |
| B09 | open | Tools | B08 | Persist task and build history | Store tasks, attempts, changes, builds and evidence durably. Restore the board after a crash and replay events by sequence. | — |
| B10 | open | Tools | B09 | Protect concurrent edits | Add permission scopes, heartbeat, expiry, cancellation and idempotent delivery. A stale worker cannot publish. | — |
| B11 | open | Tools | B10 | Compose and compare proposals | Compose independent fields and isolate competing writes, invalid read sets and structural conflicts. Pass the four-agent fixture. | — |
| B12 | open | Editor | B08 | Dock the native editor panels | Dock outliner, viewport, properties, content and task panels in the current window. Keyboard, mouse, selection and focus tests pass. | — |
| B13 | open | Editor | B06, B12 | Isolate cameras and review views | Add personal cameras, POV and FOV edits, shared camera claim, pose recall and synchronized comparison. Preserve player control. | — |
| B14 | open | Editor | B09, B12 | Track agents and builds | Show agents, worktrees, edits, task history, build causes, blockers, cancel and review. Replay after reconnect. | — |
| B15 | open | Assets | B04, B08 | Index asset identity and provenance | Index logical IDs, source hashes, licensing, import settings, variants, scales and reverse references. Detect conflicting geometry identity. | — |
| B16 | open | Editor | B12, B15 | Edit content with undo | Browse, select, preview, replace and undo an instance, material or light. Show affected instances before publishing. | — |
| B17 | open | Profiles | B01, B08 | Reconcile controls and aliases | Resolve canonical names, aliases and legacy spellings. Reconcile 44 profile-only and 14 decision-only names individually. | — |
| B18 | open | Profiles | B17 | Read effective quality values | Record numeric levels and effective values after profile, saved, explicit, scoped and live choices. Compare every launch mode to parser tests. | — |
| B19 | open | Profiles | B18 | Explain activation and contribution | Explain blockers, attachments, contribution evidence and measured cost by receiver. Verify off, unsupported and zero-coverage behavior. | — |
| B20 | open | Editor | B12, B19 | Generate live inspectors | Generate searchable technology toggles and typed property controls from descriptors. Preview, validate, apply, clear, save and undo through one service. | — |
| B21 | open | Build | B03 | Track invalidation and rebuilds | Record the dependency graph and rebuild reason for each save. Measure cold, warm, no-op and one-field edits. | — |
| B22 | open | Build | B21, B10 | Reuse identical build jobs | Coalesce concurrent identical jobs. Test cache isolation, aborted subscribers, stale results and atomic publish. | — |
| B23 | open | Render | B08, B21 | Preview scalar and camera edits | Edit a lamp, tone parameter and camera with zero compiler invocations and correct history invalidation. | — |
| B24 | open | Render | B22, B23 | Reload shader variants safely | Change one shader body, then an include, then a binding. Verify affected variants only, safe swap and last-good recovery. | — |
| B25 | open | Assets | B15, B22 | Rebuild affected content only | Recook one mesh, mip and recipe edit. Verify adjacent invalidations, collision and ray updates while unrelated cells stay resident. | — |
| B26 | open | Host | B22 | Reload code and recover state | Change a resident hook, then a shared layout. Demonstrate smallest compatible rebuild, checkpoint, restore and failed-restore rollback. | — |
| B27 | open | Performance | B01 | Trace presented frames | Attach presented frame, task, effective profile, CPU spans, GPU submissions and memory. Account for unavailable and delayed timers. | — |
| B28 | open | Performance | B27 | Close GPU timing gaps | Close missing pass labels and timer blind spots. Measure instrumentation overhead with queries enabled and disabled. | — |
| B29 | open | Render | B27 | Identify duplicate work | Trace canonical outputs, input versions, ranges and consumers in observe-only mode. Catch seeded double work without flagging alternate branches. | — |
| B30 | open | Render | B29, B22 | Reuse a measured output | Reuse one proven identical upload or cook. Require one producer, two consumers, bypass parity and measured savings. | — |
| B31 | open | Performance | B27, B13 | Diagnose frame hitches | Implement timeline, percentiles, hitch drill-down, critical path, cache misses and evidence export. Validate with deliberate CPU and GPU stalls. | — |
| B32 | open | Performance | B31, B11 | Compare agent performance impact | Compare base, individual and combined proposals under deterministic replay. Report overlap, interaction and uncertainty. | — |
| B33 | open | Integration | B07, B14, B16, B20, B24, B32 | Demonstrate the full workflow | Accept the first end-to-end studio and Earth demonstration. Require task lineage, private previews, matching frame evidence and undo. | — |
| B34 | open | Project | B33, B25, B26 | Separate Earth gameplay and data | Move Earth simulation rules, city generators, packages, gameplay HUD, input and network policy behind project adapters. Re-run existing gameplay checks. | — |
| B35 | open | Host | B34, B30 | Package the engine independently | Build and package the engine without Earth. Test project unload, two-way switching, missing assets, clean checkout and backward compatibility. | — |
| B36 | open | Quality | B35, B28, B02 | Verify quality and migration coverage | Require coverage and replay evidence for every accepted product on each supported device and tier. Keep missing or contested results open. | — |
| B37 | available | Tools | B01 | Reserve scoped proposals | Serialize competing file or field claims, compose distinct edits and reject broad local changes. Verify race, stale lease and template bounds. | [Reservation tests](../native/tools/tests/test_earth_work.py) |
| B38 | available | Tools | B01 | Inspect retained sessions and performance | Show watcher history separately from claims, timing intervals and repeated code leads. Mark offline data. | [Inspector](../native/tools/engine_inspector.py) |
| B39 | open | Performance | B38 | Reproduce the slow frame | Pin the revision and route. Capture real play cadence and frame detail on the same replay. Mark missing identities or unavailable hardware explicitly. | — |
| B40 | open | Performance | B39 | Separate contention from renderer cost | Compare foreground play, idle editor, controlled save and multiple builders. Record CPU waits, GPU union, pressure and power. | — |
| B41 | open | Render | B39 | Attribute late opaque cost | Identify the dominant receiver by splitting early and late draws, indirect work, shaded fragments and visibility changes. Check occlusion on turns. | — |
| B42 | open | Render | B39 | Separate water and glass costs | Isolate water, glass, agents, lights, wires, copy and PPR. Compare whole frames when draws move between groups. | — |
| B43 | open | Render | B42, B29 | Test shared pre-water HDR | Prove the frost and water copies read the same generation. Test active extent changes. Share if safe and beneficial, or document why separate copies are needed. | — |
| B44 | open | Render | B39 | Evaluate AO copy reuse | Count eliminated copies for every eligible feed and contact combination. Verify next-frame history, contact and capture parity. | — |
| B45 | open | Lighting | B39 | Trace every cache reader | Identify dead card, probe and cell work. Retain indoor, water and hero coverage through invalidation and re-entry. | — |
| B46 | open | Lighting | B39 | Trace final reflection and GI ownership | Inspect contribution masks and misses for screen, traced, probe and fallback providers. Test cut, motion and unsupported devices. | — |
| B47 | open | Lighting | B39 | Measure overlapping shadow work | Measure page updates and cascade sampling under static and moving casters. Protect uncovered receivers, motion and transitions. | — |
| B48 | open | Render | B41 | Verify primitive ownership | Record exact, virtual and original camera geometry ranges. Check visible seams, doors, missing pages, ray proxies and collision. | — |
| B49 | open | Render | B39 | Verify depth and history contracts | Separate early farthest, final nearest and previous colour resources. Catch stale reuse at cuts, resolution and view changes. | — |
| B50 | open | Streaming | B39 | Audit residency and repeated uploads | Measure cold, warm and reverse traversal. Report cook keys, uploads, dropped jobs, memory and eviction loops. | — |
| B51 | open | Simulation | B39 | Attribute gameplay and worker stalls | Trace fixed steps, posing, physics, sound, network and input. A private camera must not advance authoritative work twice. | — |
| B52 | open | Build | B37, B40 | Bound coordination and rebuild overhead | Measure watcher scans, no-op plans, fallback retries and actual compiler calls under concurrent edits. Verify no duplicate identical builds. | — |
| B53 | open | Tools | B37, B10 | Validate writes before promotion | Compare actual changes with scope, capability and read versions. Exercise crash, expiry and nonparticipating sessions without publishing a draft. | — |
| B54 | open | Project | B53, B16 | Isolate templates and extensions | Prove interior and garden isolation, versioned membership, safe unload and independent undo with four competing agents. | — |
| B55 | open | Quality | B40, B43, B44, B45, B46, B47, B48, B49, B50, B51, B52 | Decide each performance candidate | Record reuse, retain or retire decisions, timing noise, bytes, figures and parity evidence. Repeat the combined replay and roll back regressions. | — |
| B56 | open | Integration | B36, B54, B55 | Qualify the engine and first game | Boot without Earth, then evaluate play, travel, input, visual cards and supported profile budgets. Keep the game verdict separate from engine readiness. | — |

**Start in parallel.** B03, B08, B27 and B39 can proceed independently with the available tools. B17 follows the command schema. B21 follows the dependency audit. Put the first experiment through B06, B13, B23 and B27 before investing in the full editor. Reuse existing comparison and reload paths. Avoid a repository split, wholesale renderer replacement, or speculative rewrite of every subsystem during extraction.

### Technology migration decisions

[The migration register](../native/tools/registry/migrations.json) holds N01–N18 and L01–L21 with each baseline, implementation links, existing control to inspect, prerequisites, verification target and evidence. The control is an investigation entry point. It does not imply a missing feature is already implemented. Record one row per new discovery. Keep the baseline intact and advance state from open to active, blocked, deferred, keep-native or verified. For a closed row record the tested commit, scene/pose, checks, cost, coverage and decision. A blocked or deferred row records its reason and trigger to resume.

First evaluate N03 page transport after N01 and N02, N07 tiny triangles, L06 surface cache reuse and L03 distant ray continuity. Require B19, B29 and the relevant comparisons before selecting replacements. An alternative that retains current quality at lower cost or improves quality within budget may be kept. Treat experimental paths and editor-only conveniences as optional. Porting every upstream file is not a release criterion.
