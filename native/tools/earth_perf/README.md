# Earth Engine live editing and shared performance over MCP

Use `tools/earth_perf_mcp.py` on macOS or Linux with Python 3.9 or newer.
Each harness starts its own stdio adapter. All worktrees on the same Mac
share a queue, one running game and a cursor into its performance log.
The owner starts the game. The shared watcher and A/B jobs can compile
Rust from local worktrees. Use trusted local checkouts only.
The game listens on a Unix socket in an owner-only directory.

**Connect a harness.** Configure an MCP stdio server with command
`python3` and arguments `-I` and the absolute path to
`native/tools/earth_perf_mcp.py` in a trusted checkout. All clients should
use the same adapter and state directory. The default is
`~/.cache/earth-online/performance`. To isolate a trial, append
`--home /absolute/private/directory` to every adapter and worker command.
Use a local filesystem and an owner-only directory. Each directory is an
independent queue, so use just one per GPU.

**Check one model immediately.** Start the adapter in its checkout and
call `earth_benchmark_inventory` with
`{"file":"public/assets/street-props/palm-v2.glb"}`. This reads only
the static GLB scene manifest. It works with all launch slots occupied.
It counts referenced primitives, vertices, triangles, material modes
and expected preview buffer bytes. It cannot validate geometry or
measure GPU time. For a live measurement see
[Benchmark a worktree preview](#benchmark-a-worktree-preview).

### Placing plants

The same object fields place any plant the props library holds, live, outdoors
or in a room. `earth_assets` with prefix `plant/` or `planter/` lists them with
`height_m` and `crown_m` (along x and z) measured from the model at scale 1,
`far_picture`, `draw_distance_m` and, for a planter, `soil_m` (the soil's
height) and its shape, `soil_radius_m` or `soil_half_m` [x, z].

`earth_apply` with `object.<id>`:

| Field | Unit and range | Default |
| --- | --- | --- |
| `asset` | a `plant/` or `planter/` name | required |
| `position` | `[x,y,z]` metres, the foot | required without `on` |
| `yaw` | degrees, -360 to 360 | 0 |
| `scale` | 0.1 to 10 | 1 |
| `height_m` | metres, 0.1 to 10 times the model's height; instead of `scale` | the model's |
| `hidden` | boolean | false |
| `on` | object id of a `planter/` object (plants only) | none |
| `wind` | boolean | moves unless something solid is over it |

With `on`, the plant's foot is on that planter's soil and `position` is
`[x,0,z]` metres from the soil's centre, turning with the planter; the foot
must be on the soil (at the planter's scale). A planter
that holds a plant cannot be removed unless the plant moves or goes in the same
change. A placed plant is a prop instance like the city's own, with the same
model. It takes no baked far picture: it keeps its mesh to
`draw_distance_m`. Props are not drawn in the regional planet view. Plants are
listed once the props have loaded (`earth_status.plants` is then above 0).

No model in the library is a house plant: all were built as outdoor plants.
The card tree of `--no-eztree` and the bare trunk that stands in for a missing
palm GLB are not listed, as neither has a size of its own.

### A car file in the game, and its materials

`earth_vehicle_import` brings a `.glb` into the running game as `vehicle/<name>`, with no
build or restart. The file has +Y up and the nose along +Z; 64 MiB at most, one file or
up to three levels of detail (finest first), a car 2.5 to 20 m long. Centimetres,
millimetres or inches are converted; otherwise give `length_m`. It joins at the end of the
model library, so placed objects and traffic are not touched, and is kept in
`external/vehicle-import/<name>` (never committed) for the next start. `EO_NO_VEHICLE_IMPORT=1`
starts without them. No traffic drives it, it is not drivable, its wheels turn only with
`Wheel_XX` / `Wheel_XX_Spin` nodes, and it is not in the ray-traced scene until a restart.

A worked example:

```json
earth_vehicle_import {"name": "roadster", "files": ["/Users/me/roadster.glb"], "length_m": 4.2}
```

The answer has `report.parts` (each material of the file: the role and finish detected, a
confidence and why) and `roles` (what can be chosen now). A part with no role keeps the
file's material; import again with `"parts": {"Seat.001": "VehicleLeather"}` to name it.
Place it and choose finishes:

```json
earth_apply {"object.r1": {"asset": "vehicle/roadster", "position": [10, 2, -4], "color": "8b1a1a"}}
earth_apply {"object.r1.parts.VehicleLeather": "tan-leather", "vehicle.roadster.parts.VehicleInterior": "walnut"}
```

A choice is a finish name, a colour (`"#802020"`), both (`"leather #802020"`), or `null`
for the detected one. `object.<id>.parts.<part or role>` is one placed car and wins over
`vehicle.<name>.parts.<part or role>`, every car of that body (any body, not only an
imported one). A choice holds for a role: parts that share a role change together.
`earth_assets` with prefix `vehicle/roadster/parts` lists a body's roles and with
`material/car/` (or `material/car/leather`) the finishes by group. A role takes finishes
drawn the same way it is: glass, lamps and paint are not put on solid parts. Choices are
saved by `earth_save` and survive a restart of the shared game; a car the player tuned in
the garage keeps its own. In the game, F2 lists the same parts on the Objects page, and
"Import car" on the Create page takes a file from `external/vehicle-import/inbox`.

## Native play editor

Open the shared game with `tools/one_engine.sh` from `native/`. Press F2
in play to open or close the editor. Click a page, or use Tab and Page Up
or Page Down. Move through the inspector with the wheel or up and down.
Use left and right to adjust a value. Click the corresponding half of a row
or use Enter for an action. The center of the game stays playable.

- Camera, Point lights, Create and Objects edit the running scene.
- Properties uses the runtime settings registry. Select a scope, record and
  property before changing Value. Inherit clears just that property.
  Backspace undoes your last edit. History shows the actor and first
  presentation of a scene revision. A superseded edit can disappear before
  presentation. A presentation alone cannot prove a visible effect.
- Flags contains controls that the current renderer can change live.
- Renderer lists controls that require a restart. On **Show**, use Left or
  Right to browse categories. A setting's left side stages Off and its right
  side stages On. Select **Show** → **Staged** to inspect all pending changes.
  Enter or Backspace on a setting removes that choice. **Discard staged**
  clears the list. **Apply and restart** requests a restart for everyone
  using the shared game and requires the supervisor. Check the result on
  return. A staged choice alone leaves the running game unchanged.
- Technology shows camera readiness and available renderer feedback.
  Check the frame, revision and lag before interpreting a sample. Partial
  virtual shadows show how many requested pages and receiver votes were
  covered. A ready ray scene can have zero submissions.
  Performance plots up to 120 wall, CPU, presentation and GPU intervals
  using the same scale. A blank means no measurement for that frame.
  GPU passes ranks serial intervals separately from nested Lumen intervals.
- Lumen coverage shows the surface cache, page reuse and fallback. With
  `EO_LUMEN_EVIDENCE=1` and `--devlogs` at startup, opening the page
  requests a bounded GPU counter sample once per second. Check the sample's
  frame and revision. A lookup count measures cache use, not visible area.
  Closing the page stops requests. Keep diagnostic samples out of FPS runs.
- Tasks, Activity and Sessions share one snapshot under `EO_PERF_HOME`.
  The supervisor and dashboard coordinate a single writer. A standalone
  live game without a supervisor can use `tools/one_engine.sh tasks serve`.
  The game reads the file asynchronously. Data older than 15 seconds
  is marked stale. Sessions matches active MCP task claims by full actor
  identity. History and Errors use the same short session label.
- For a clean release check, run
  `tools/one_engine.sh bench proof --report target/editor-proof --editor-check -- --play --no-smooth-time`.
  This private session records the play viewport, validates scene revisions,
  changes and restores the camera, light and placed model, and verifies a
  rejected request. When two vehicle assets are available it checks that
  two sessions can edit and restore them independently. Add `--devlogs`
  to the play arguments to request card counters in the private process.
  Inspect the resulting PNGs alongside `editor.json`, `editor-scopes.json`
  and `editor-lumen.json`. A waiting or unavailable result leaves GPU
  verification open.
- To inspect local light shadows, add `--atlas-check` before the separator
  in the editor check. Each `<image>.atlas.json` belongs to the same
  revision and presented frame as the native image. Missing, disabled and
  stale samples cannot verify a shadow. Track moving lights across frames
  by owner kind and key. Slots can change. A submitted vehicle and depth
  in the same tile do not identify the caster at an individual pixel.
- To replay point light edits in the game, pass `--editor-check --lamp-series plan.json`
  before the separator. Use `--play --no-smooth-time --devlogs --scene-light-capture
  --light-samples --restir-di --restir-ordered-proposals --restir-final-visibility
  --restir-split-direct --lamp-pick-fresh --rt-people-receivers`. Choose
  `--lamp-shadow-history` or `--no-lamp-shadow-history` explicitly.
  The JSON plan has a light `id`, a `lamp` with `position`, `candela`,
  `kelvin` and `range`, and a list of `steps`. Set `asset` to a registered
  person key to pin the actor. With `relative_height` true, all Y coordinates
  start at the player's floor. Use metre coordinates and yaw in degrees.
  Steps use `action` in order `before`, `on`, one or more `move` steps,
  `off`, `remove`, then `restore`. Each step except restore supplies a
  person `position`, `yaw` and walk `phase` (0 to 1). Keep the first two
  poses identical. Each move includes `lamp_position`. Change the lamp,
  walk position and phase over the sequence. See the [driver](lamp_series.py).
  Review `lamp-series.json` beside the native images. The 32 sampled points
  share the requested image's presentation. A matching light position alone
  cannot establish which object received the light.
- For a fixed path tracer comparison, pass `--pt-frames 1024` before
  the separator and use `--shots` with the same camera file,
  `--scene-light-capture` and either `--pt-reference` or `--path-trace`.
  Use separate report directories. The request must be a multiple of
  eight from 72 through 1024. Confirm the accumulation in the saved
  views before comparing them. The requested count alone cannot establish
  convergence. The fixed lighting checks use their own 72-frame sequence.

## Shared task manager

From `native/`, import the task definitions once, then open the dashboard.

```sh
tools/one_engine.sh tasks init
tools/one_engine.sh tasks serve
```

Open [Engine tasks](http://127.0.0.1:8766/). Stop the server with Control-C.
Restart it with the same command. The browser is optional. The CLI and MCP
adapter work with the game and dashboard closed. Use `--port` after `serve` to
select another loopback port. The dashboard refreshes every four seconds while
visible. It shows assignments, dependencies, file or field reservations, the
latest update, evidence and the ordered activity history.

The [implementation board](../../../Docs/ENGINE-INFRASTRUCTURE-BLUEPRINT.md#implementation-board)
and [renderer migration checks](../registry/migrations.json) supply stable IDs
and initial checks. Run `init` again after an update to import new IDs. It
preserves existing assignments, checks and decisions. The inspector's static
export shows the catalogue, while the task manager shows the current work.
Available means a tool can be used as a prerequisite. It is distinct from a
reviewer accepting a result.

Verification and production have separate records. For example, accepting
`N03` does not close `P-N03`. Production review requires the playable path,
an enabled and disabled comparison, an explanation of fallbacks and its
limitations. The eight `E-` records cover the native editor and coordination.
`PHASE-1` depends on all 48 production rendering records and all eight editor
records. The remaining milestones require the previous phase in order.
Consolidate redundant work in phase 2, select settings for each quality tier
in phase 3, then benchmark and optimize those tiers in phase 4.

All local worktrees sharing a Git common directory and the same private
`EO_PERF_HOME` use the same SQLite database as the performance queue.
The journal stays on this machine. Keep worktree names and evidence local.
These are cooperative identities for trusted local workers. A person with the
same OS account can use another actor label. The board does not authenticate
people, run arbitrary commands, spawn agents, commit changes or control
unregistered editors. A lead assigns a task to an available agent and checks
the resulting events. The lead can keep using the CLI from this checkout on
behalf of another registered checkout with `tasks --worktree /absolute/path`.

### Assign, work and review

```sh
tools/one_engine.sh tasks list --state ready
tools/one_engine.sh tasks list --area Lumen
tools/one_engine.sh tasks add DEPTH-1 --actor lead --area Lumen \
  --title 'Check depth reuse' --goal 'Match history and nearest depth after resize'
tools/one_engine.sh tasks show DEPTH-1
tools/one_engine.sh work find 'lumen'
```

Each command after creation needs the latest task version, printed as
`seq` in JSON and as column two in `list`. Example commands below use
`$seq` for the current version. Refresh it after each command. A competing
update rejects the old version. Read the update before retrying.

```sh
tools/one_engine.sh tasks assign DEPTH-1 --actor lead --assignee tracer --seq "$seq"
tools/one_engine.sh tasks claim DEPTH-1 --actor tracer --seq "$seq" \
  --file native/eo-render/src/lumen/screen.rs --route engine \
  --use control:lumen --reason 'Reuse the existing screen trace depth'
tools/one_engine.sh tasks progress DEPTH-1 --actor tracer --seq "$seq" --note 'Comparing GPU readbacks'
tools/one_engine.sh tasks submit DEPTH-1 --actor tracer --seq "$seq" --note 'Include actual checks, revision and remaining limits here'
tools/one_engine.sh tasks accept DEPTH-1 --actor lead --seq "$seq" --note 'Record independent review evidence here'
```

- Use `--needs ID` on creation for each prerequisite. Give parallel edits
  separate tasks. A second writer for the same task or overlapping reservation
  cannot claim it. Use `--layer FILE` instead of file options for local
  settings, or `--read-only` for a check that changes no files. Use
  `tasks claim` for registered tasks. The older `work claim` command still
  handles independent proposals.
- Claims expire after 30 minutes unless renewed with `progress`. Set
  `--minutes` on claim or progress. Only a current worker in the claiming
  checkout can report progress, release, block or submit. A blocked task
  records the reason. An expired task can be reclaimed. Each submission
  releases its reservations and records the checkout HEAD. State any dirty
  inputs in the evidence. Release proof requires a clean commit.
- Another reviewer checks the evidence and uses `accept` or `reject` with
  a note. The board records the decision. It does not run or waive proof
  requirements. Use `reopen` with a reason to unblock or revisit a task.
  Reopening invalidates dependent submissions and reservations transitively.
- After restarting the adapter from this checkout, `earth_tasks` lists
  tasks by state, area or ID and returns the connection's actor. Use
  `earth_task_update` to claim, progress, block, release or submit with
  the latest `seq`. A new connection has a new actor. Expiry allows
  recovery after a disconnect.

### Automatic worktree sync

From `native/` on the shared Mac, start the engine once. Subsequent
sessions can edit in their own registered Git worktrees without connecting
an adapter or running a command.

```sh
tools/one_engine.sh
tools/one_engine.sh status
```

The first launch creates a detached worktree under
`~/.cache/earth-online/performance/sync/engine`, builds it with
`tools/engine_build.sh`, then starts the game and one watcher. It pins the
local `origin/main` if that contains local `main`, otherwise local `main`.
The pin survives restarts, keeping the baseline and the incremental build
and world caches stable. The game uses the primary checkout's optional
`external/` assets. The watcher makes no commits or edits in developer
worktrees. Keep the managed worktree private to the launcher.

Use `--hidden` for an offscreen game, `tools/one_engine.sh log` for launch
diagnostics and `tools/one_engine.sh stop` to end the shared session. Set
`EO_PERF_HOME` to use another private state directory and pass that same
directory to each adapter with `--home`. Set `EO_RUN_WRAPPER` for your local
launcher. The default on this Mac is the shared GPU scheduler.

**Which edits go live?** The watcher discovers the main checkout, new Git
worktrees, and active branches including detached sessions. A checkout
with edits or divergent commits in the 15 minutes before startup is
considered active. Older worktrees are probed in rotation over 20 seconds.
The bench bot, the managed checkout and the legacy `engine-live` checkout
are excluded. Active membership persists through restarts. To include an
older branch immediately or withdraw an experiment, edit
`sync/worktrees.json` under the state directory. Use absolute registered
paths. Exclusion wins.

```json
{"include":["/path/to/session-a"],"exclude":["/path/to/session-b"]}
```

Each session is one worktree. Its input includes committed, staged,
unstaged and new runtime files relative to its merge base with the pin.
Two stable reads coalesce saves. The watcher merges edits to Rust sources
and WGSL under `native/eo-*/src/` and can swap existing vehicle GLBs in
`public/assets/vehicles/`. It builds incrementally in one persistent Cargo
target and swaps compatible code while the city stays loaded. A revert,
exclusion or removed worktree withdraws its contribution. Conflicts and
failed builds leave the last successful contribution in place. Other sessions can
continue. World data, build scripts, other assets and the benchmark driver
(`bench.rs` and `bench/lab.rs`) appear under `skipped`. The same driver
times every side. Its file hashes appear in the report. Loading-time
code may only take effect on restart.

**What stays in memory?** An in-process Rust patch keeps the city, simulation,
device and GPU allocations live. For a managed save confined to Rust code in
`eo-app` (outside the benchmark driver), `eo-player`, `eo-audio`, `eo-net`,
`eo-server` or `eo-ui`, the linker also lets the game retain the current GPU
pipelines. It checks the entire transaction. Shader edits, renderer dependencies
and unrecognized inputs still go through the pipeline builders. The host writes
`reused_pipelines` in `hot/applied.json` after installing the code. A/B runs
can switch CPU functions independently of their pipeline set.

The layout check ignores visibility changes and optional trailing commas on
fields and variants. A true process exit releases the old heap and GPU device.
The next game reads compatible cooked data from disk. The lawn cache treats
equivalent hardscape draw orders alike and keeps terrain order significant.
Park variants share verified glTF data and materials within each model load.

### Review and promote a verified commit

Run `tools/one_engine.sh session` in your worktree's `native/` before
editing. Compare `head`, `base`, `pin` and `verified`. A missing verified
commit means this host has no completed promotion receipt. Check
`reported_at` and `state` before using a previous result. The report
includes local changes, current contributors and the caller's files.
Use `tools/one_engine.sh status` for all contributors and blocked saves.

Development discovers contributors automatically. For a combined review,
pass absolute worktree roots. Obtain a fresh token from the session report
before each change. The watcher applies the selection on its next scan.

```sh
tools/one_engine.sh session
tools/one_engine.sh session review "$FIRST" "$SECOND" --expect "$TOKEN"
tools/one_engine.sh session withdraw "$SECOND" --expect "$TOKEN"
tools/one_engine.sh session join "$SECOND" --expect "$TOKEN"
tools/one_engine.sh session review --expect "$TOKEN"
tools/one_engine.sh session develop --expect "$TOKEN"
```

An empty review removes all overlays. Confirm that `active`, `blocked`
and `unavailable` are empty and that the watcher has settled. A blocked
edit stays in its source worktree. The previous accepted version may be
live until withdrawn. Return to development to resume discovery.

After GitHub checks, clean release proof and merge, fetch the new main.
Verify the resulting commit on the clean checkout. In the running managed
game, finish recording and return to an on-foot scene. With a fresh token,
run `tools/one_engine.sh session promote "$SHA" --expect "$TOKEN"` where
`SHA` is the full verified commit at `origin/main`. The build runs in a
detached checkout. A changed pin, selection, accepted save or target
requires another review. The supervisor saves the scene, stops the game,
installs the prepared checkout and verifies the restored frame. It retains
the old checkout and records the new commit in `sync/verified.json` only
after restoration. The watcher then recomputes contributors on the new pin.
Check the session report again before resuming work.

A build failure leaves the running host alone. A failed swap restores the
previous checkout, patch state and scene. After an interrupted swap,
restart with `tools/one_engine.sh` to recover from the promotion journal.
Keep the journal, saved checkout and developer edits intact. If the host
refuses a path or an unexpected commit, inspect the last session report
and launcher log before retrying.

### Frozen revision preview

For an owner-selected integration commit that includes package metadata,
manifest files or tracked data, the managed supervisor supports a temporary
full-commit preview. Save the current scene and stop the shared engine after
its jobs and the central release worker are idle. Keep automatic integration
paused and pause the idle release worker for the preview.

From `native/` in the supervisor's checkout, use the full commit SHA and any
ordinary play switches required by the test.

```sh
tools/one_engine.sh --revision <full-commit-sha> --hidden --planet
```

The launcher owns the normal managed path and engine leases. It builds the
complete detached revision with its tracked inputs and runs without the
automatic watcher. When the supervisor stops, its original managed checkout,
accepted overlays, resident state and saved editor settings are restored.
The next launch also recovers an interrupted preview. Return to the saved
scene using `tools/one_engine.sh --resume` and restore the previous release
worker scheduling state. The preview leaves the original integration pause
in place.

### Persistent engine host

The managed Apple silicon engine keeps the loaded city, GPU device,
pipelines, simulation, player, cameras and editor. It calls one independently
compiled Rust library on the play thread. The regular release build calls
the same functions directly. These files under `native/` can change together.

| File | What can change without restarting |
| --- | --- |
| `eo-app/src/play/resident/gameplay.rs` | Private `Gameplay` fields, heap allocations and frame accounting |
| `eo-app/src/play/resident/camera.rs` | Fly movement and walking focus |
| `eo-render/src/view_detail/predict.rs` | Camera turn prediction for detail streaming |
| `eo-app/src/play/resident/world.rs` | Street tile prefetch and water contacts |
| `eo-player/src/momentum/physics.rs` | Walking acceleration, braking and response to blocked movement |
| `eo-app/src/play/resident/kernel.rs` | Implementation of the ten hooks in the v2 interface |

For a save confined to those files the watcher compiles a small library
with `rustc`. It reuses builds keyed by source, compiler and flags. Between
frames the new library must restore the current frame counters and pass a
short movement trace before it can take over. Each view, player and world
keeps its own history in the host. The library reconstructs its private
types from these records on each call. Each library destroys its own
instance before its handle is released. A compile error, incompatible
header or failed restore leaves the prior generation live.

Initialize new fields when restoring private types. Only values represented
in `abi.rs` and `world_abi.rs` carry over. Keep hooks synchronous. Keep Rust
references, allocator ownership, callbacks and threads inside their
generation. These are trusted local builds. A native crash or abort inside
a hook can end the host.

Read `earth_sync_status.resident` for the process and generation. After a
swap it includes the previous generation, counters, `migration_us` (load
and state validation, excluding compilation) and the process-local
identities of the GPU device, scene buffers, city and collision data.
Compare those with `earth_status.resident.resources` after the next host
check. The field is temporarily null until that check (normally within
100 ms of play). Live hook counts appear under `resident.calls`.

For module comparisons, `resident_replay` times a scripted camera turn
and walk, including world prefetch, water and collision feedback, on
separate copies of the same state in A B B A order. Each sample reports
nanoseconds per iteration. Timed scene segments select each side's code
for the hooks they exercise and restore the live prediction histories.
When the pin predates this interface the combined job can compare the last
two library generations. The coverage warning identifies this comparison.

### Host layout changes

When a layout belongs to the persistent host, including the world, player,
renderer or shared ABI, the watcher uses the binary it just built.
The old game keeps running during compilation. The supervisor waits for the
current benchmark, holds new jobs, saves the scene and restarts the game in
the same launch slot. This reloads the city and interrupts live requests.
The watcher accepts the new worktrees after the replacement game presents
a frame, verifies the editor fields and player pose and has a live patch
runtime. It reinstalls the accepted vehicle models. If the replacement fails to start or restore,
the supervisor restores the previous source files and tries the previous
build with the original scene. An invalidated benchmark gets an explicit
failure and can be resubmitted.

`earth_sync_status` shows `restarting`, the reason and build time, then
`last_restart` with the restoration time and position error. The on-foot
snapshot includes position, yaw, pitch, first-person mode, field of view, time, weather,
lighting, switches, objects and point lights. A recording, pause or photo
mode, the fly camera, boarding, a vehicle, swimming, or a train or lift ride
can make a session `deferred`.
The watcher retries when the scene is resumable. An activated vehicle can
keep the scene deferred for the rest of that game. Traffic history, undo
history and GPU baseline pins are local to a process. Connected adapters
reapply their watch lists on their next game request. Check for
`watch_restore_error` and read the new preview generation before capturing.
To recover the last saved scene after a stopped launch, use
`tools/one_engine.sh --resume`.

**Find a slowdown.** From `native/`, run `tools/one_engine.sh health` or call
`earth_health` for the same findings as JSON. Neither starts a game or a
benchmark. The watcher writes `health` into each status and completed
revision report. An updated adapter can also read older watcher reports.

- `earth_status.health` highlights renderer fallbacks, omitted ray models,
  the largest group of issues and up to three measured regressions. An
  expensive last GPU frame is a single observation and may be old.
- `performance_live.health` separates wall time, CPU work and GPU time.
  It counts consecutive intervals above the 10 ms reference for 1080p
  within the five seconds of fresh data. Lighting times can overlap other
  passes. Never add them together. A slow interval alone cannot identify a
  worktree.
- `earth_sync_status.health` groups rejected saves and failed comparisons
  by file. A retained layer means an earlier save still runs. A live editor
  has changes to that file, which may be unrelated to the conflict.
  Each regression cites the job, path and repeat noise. An isolated result
  compares one worktree to the pin. A result with other sessions compares
  the live combination with and without that worktree and can include
  interactions. A combined result describes the entire set. Shared GPU
  warnings, partial jobs and absolute timings leave attribution open.
- Only the combined health command samples process CPU. It groups recognized
  builds, test binaries, Blender and game processes by the closest known
  checkout working directory. The shared game is separate. 100% represents
  one core. A partial snapshot can miss processes that exited or denied
  access. CPU usage alone cannot establish the cause of GPU lag.

When an agent submits an `earth_ab` job, `earth_health.requester` identifies
the caller during the job. Its short client ID matches `earth_status.health.client`.
The caller can be testing someone else's changes. `active_comparison` names
the layer being compared by the watcher.

The `checkout` field uses the adapter's working directory. Check its root
when several clients share a checkout. Shared files can include identical
changes inherited from main. The watcher still merges compatible edits.

**Measure a subset.** When added shaders prevent restoring the pin, the
watcher holds the other worktrees fixed and tries removing just the selected
layer. If a new shader or a layout change prevents that too, it can replace
the branch's exclusive, pre-existing shaders with their pinned versions, or
disable a unique lab boolean introduced in the branch. The report names
the exact inputs. A toggle compares off against live, so an already disabled
feature can have no effect. A subset cannot establish the cost of the
whole session. The existing repeat noise and coverage checks still apply.

For an older watcher, call `earth_profile` with `branch` or run
`tools/one_engine.sh profile BRANCH` from the updated checkout. This queues
a GPU job, without pictures or a Rust build. Use `earth_ab_status` for its
job ID and `earth_health` for findings. Requests for the same live branch
reuse a job while the accepted revision, game and watcher match. Old
results disappear after a new composition, restart or rejected save.

**Read the cost.** Use `earth_sync_status` or `tools/one_engine.sh status`.
After five quiet seconds, the watcher runs the combined result and each
worktree alone against the same pinned sources, using the live engine's
two-round `kit_street` A/B job. A single worktree shares its combined
result. Check the revision, live files, errors and warnings alongside
the GPU and main-thread times. The report links to the original job.
Completed comparisons are saved by revision in `sync/reports/`.
If restoring the pinned Rust layout would require another restart,
the report gives the actual combined frame time and compares compatible
sessions by removing their changes one at a time. For a session that changed
the layout, it reports its absolute time with the other worktrees removed.
With two worktrees this is already the base side of the other comparison.
If multiple worktrees require incompatible layouts, an isolation that
would require another restart is marked `not measured`.
An edit can wait for an in-flight comparison to finish. The next accepted
revision replaces the prior schedule. Use `earth_sync_retry` or
`python3 -I tools/earth_sync.py retry` to retry blocked edits and remeasure.

The game cannot swap vehicle models and compiled pipelines in the same
A/B job. For a mixed scene it reports combined timing only and compares
the scene with and without each session where possible. A session that
itself mixes the two cannot be isolated this way. Live timings cover the
code the game actually ran at the current settings. Release gates still
use the release build and the repository's matched captures and benches.

### Manual launch

For a prebuilt host with manual joins use `tools/one_engine.sh --no-sync`.
For the standalone preview server, run from `native/` in the worktree
whose build you want everyone to see. Use the same wrapper for the worker.

```sh
cargo build --release
python3 -I tools/earth_perf_mcp.py --play --devlogs
```

Place ordinary game switches after `--play`. Use `--read-only --play`
to allow observation and local editing while disabling remote edits and
movement. If Metal interrupts compilation of the main agent colour
pipeline, the renderer retries with simplified agent lighting,
ordinary materials on trains and no traced vehicle reflections.
Use `--compact --play` to start
with that pipeline and turn off expensive vehicle, shadow, interior,
tunnel, structure and ray tracing options for that run.
A regular launch without `EO_LIVE` leaves the editor off.
Use `EO_LIVE=off` to override an inherited setting. A live launch sets
`EO_LIVE=edit` or `read`, `EO_LIVE_DIR` and a one-second performance
log. A second game in the same directory is refused. Every client with
access to the directory can see the game's image and its DevLogs, which
can include local paths. Enable editing only with trusted clients.

**Use the game window.** F2 opens Create. Tab and Page Up or Page Down
switch panels. Up and Down select a row, Left and Right adjust it and
Enter activates it. Backspace undoes a scene edit, clears an individual
staged renderer choice or cancels a log confirmation. F2 or Escape closes
the drawer. Walking and driving continue. Photo mode and Pause suspend
editing.

| Panel | Controls or readout |
| --- | --- |
| Create | Choose a loaded model and distance, then Spawn ahead of the camera |
| Objects | Select, move, rotate, scale, tint, duplicate, transfer a car to play or remove |
| Environment, Lighting, Weather, Effects | Hour, weather presets, live lighting, clouds, fog, reflections and post-processing switches |
| Point lights | Add, move or delete a point light, set candela, kelvin and reach |
| Animation, Audio, Simulation | Play and scrub people clips, change master and music volume, freeze the world while editing |
| Camera | Field of view and reset |
| Properties | Edit a scoped value or inherit a broader setting |
| Flags, Renderer | Change supported live flags or review changes that require a restart |
| Technology, Lumen coverage | Read feature activity, fallbacks and sample age |
| Performance, GPU passes | Frame costs from the running game and the last GPU sample |
| Tasks, Activity, Errors | Track work, review changes and see rejected edits |
| Sessions, History | Recent editors and observers, changes, undo and redo |
| Logs | Toggle logging, pause the view, filter by severity or clear the shared buffer |

In an edit session, click **Logging** or press Enter to change collection for the
running engine. **Log view** freezes or resumes the visible events. Use Left or
Right on **Severity** to show, for example, only warnings and errors. These view
controls leave file output, channel filters and `earth_logs` unchanged.
**Clear buffer** needs a second confirmation after the prompt appears. It clears
the shared in-memory events. Changing selection or leaving Logs cancels the prompt.
Log controls leave the player's settings file unchanged. A saved legacy logging
preference still applies at startup unless the environment or CLI overrides it.

Use `--devlogs [PATH]` or `EO_DEVLOGS` for collection, `--devlogs-filter` for
channels and `--no-devlogs-hud` to hide event details in the editor. Ordinary play,
pause, photo mode and menus never show the log. `--capture-ui editor-logs`
(also `hud-devlogs`) renders the editor page with the capture process's own buffer.

A placed model is a visual instance until transferred. For a stock-scale
`sedan`, `compactHatch`, `deliveryVan` or `sedanLuxe`, select **Make drivable**
and press Enter. Walk up and press F. Transfer creates a physics vehicle
for this run and clears overlapping edit history. Up to 16 transfers and
512 visual instances are available per run. The catalog comes from the
loaded agent library. Edits stay in the running game unless saved as a
checkpoint. Worktree previews are separate from these edits.

**Use MCP.** Start with `earth_status`, `earth_features` and `earth_assets`.
Take the `revision` from status and choose a unique `request` for each
operation. Pass a field map to `earth_preview` to validate it, then use
`earth_apply` with a new request ID. For example, substitute the current
revision in this edit.

```json
{"revision":"launch-0","request":"evening-1","changes":{"hour":18.5,"weather":"clear","panel":"Lighting"}}
```

**Change a material record.** A field `material.<record id>` holds the values
to change in that record, for example the windscreen's roughness:

```json
{"revision":"launch-0","request":"glass-1","changes":{"material.car/finish/windscreen":{"roughness":0.05}}}
```

The game writes only the rows of the material buffer that use the finish and
compiles nothing. The reply's `materials` gives the rows written and the
pipelines built, and the game logs the same line. A field set to null, or the whole record set to
null, goes back to the table's value. Revisions, `earth_undo` and `earth_redo`
work as for other fields. `earth_assets` with `prefix` `material.` lists every
record with its values, bounds, units and whether an edit shows in this run.
A material that is the same on anything is recorded once, in
`native/eo-assets/data/materials.json`: `metal/chrome`, `rubber/tyre`,
`glass/clear`, `glass/home`. A record in another table names one with `"uses"`
and has its values from there; fields it sets itself win. In `earth_assets`
such a record shows `uses`, each value it has from there is marked `shared`,
and the shared record lists `used_by`. An edit to `material.metal/chrome`
changes every record that uses it. An edit to a shared value on
`material.car/finish/chrome` makes that value the finish's own. A shared record
that nothing draws live in this run is refused as `launch only`.
The finishes (`car/finish/...`) are live in any run. The look records (coat,
flakes, glass transmission, tyres, brakes) are live when the game was started
with `--car-live-look`.

To keep the edits, name the worktree that owns the tables, as the only change:
`{"material.save":{"worktree":"/absolute/path/of/worktree"}}`. With the current
revision, it writes the changed values of every session into that checkout's tables, each into the
one that defines it (a shared record's into `materials.json`, a record's own
into its table), and leaves the rest of each file as it is. A value that
becomes a record's own is written with the shared one's bounds and source:
correct the source by hand if the new value has another. A value changed there since the game read it
stops the save. The engine's own managed checkout is refused.

**Change how a car drives.** A field `vehicle.<name>` holds the driving settings
to change on every such car, the player's and the traffic's:

```json
{"revision":"launch-0","request":"power-1","changes":{"vehicle.sedan":{"power_hp":300,"tyre_grip":1.1,"gears":[3.6,2.2,1.5,1.1,0.8]}}}
```

The cars take it at the next physics step, moving or not, and keep their pose,
speed and gear; the game logs the settings' revision. Nothing is compiled or
restarted. `earth_assets` with `prefix` `vehicle.` lists the cars: `vehicle.all`
is what every car shares (sliding tyres, air density, grip on bare ground
beside the paving, what a crash takes from the driving), and each car has its
mass and balance, engine and torque curve, gearbox, steering, brakes, ABS and
traction control, tyres, front and rear springs, dampers and anti-roll bars, drag
and downforce, each with its bounds, unit, source and what it is. A list (`gears`,
`torque_curve`, `steering_curve`) may change length within `count`. A taxi that uses the
sedan's settings follows an edit of the sedan, except in the values of its own.
Null, undo, redo and `{"vehicle.save":{"worktree":"..."}}` work as for
materials; the table is `native/eo-player/data/vehicles.json`. The switches the game
was started with (`--car-tyre-slip`, `--car-own-drive`, `--crash-drive`,
`--crash-crumple`) stay in `vehicle.all` under your values, and null goes back to
them; send `"own_drive":0` to turn one off. While driving,
`earth_status` `player.driving` has the engine speed, the gear and each wheel's
load and slip. In a game started with `--car-own-drive` each car has its own power,
gears, drag and speed limiter (`governed_mph`, 0 for none); without it a car that
uses another's settings has that one's.

**Repair a car, or make one dirty.** `earth_status` `player.cars` lists the cars near
the player, the player's own first: its id, what it is, whether it is parked, its
distance, and its damage (scuffs, dents, power left, pull). `car.repair` puts one
back as it was before its crashes, or all of them, and is the only change of its call:

```json
{"revision":"launch-0","request":"fix-1","changes":{"car.repair":"player"}}
{"revision":"launch-0","request":"dirt-1","changes":{"at.object/car/player":{"car/wear.dirt":3,"car/wear.age":0}}}
```

`earth_activate` makes a placed car a physics car, which undo does not take back.
`{"car.remove":"placed"}`, also the only change of its call, takes every such car out
again, with its dents and paint. It is refused while the player sits in the last one
or after they took another car.

Repair needs the crash record (`--car-damage`), and online the server keeps it, so it
is refused there. Undo does not bring the damage back. Dirt and age of one car need
`--car-wear`; they undo and save like the other `at.` fields. A parked car keeps its id
from run to run, a moving one does not.

**Change what gives way to a car.** In a game started with `--breakaway-props`,
`breakaway.<name>` holds the numbers of one kind of street furniture, anywhere:
`{"breakaway.wasteBin":{"force_n":20000,"mass_kg":90}}`. `breakaway.all` is what every hit
shares. `earth_assets` with prefix `breakaway.` lists each number with its bounds, unit
and source, null goes back to the table, and `breakaway.save` writes the edits into
`native/eo-player/data/breakaway.json`. The next hit uses them.

**Change one thing, one asset, one place or the world.** `earth_features.settings`
lists the settings that take a scope, each with its unit, range, default, the scopes it
may be set at, and whether an edit shows at once or waits for a restart. A field
`at.<scope>` holds the values set there:

```json
{"revision":"launch-0","request":"wear-1","changes":{"at.building/sf-building-w1":{"wall/weather.wear":0.9}}}
```

| Scope | Sets |
| --- | --- |
| `object/<id>` | one placed thing; the id may hold slashes, `object/<building>/<item>`, never an `@` |
| `asset/<id>`, `material/<id>` | every use of it; an asset's id is its `earth_assets` key |
| `material/<id>@building/<id>` | its use in that place only, with any place after the `@` |
| `building/<id>`, `block/<lat>,<lon>`, `city/<id>` | what stands there; a block is named by any point in it |
| `climate/<class>` | every city of that Koeppen-Geiger class, read at the city's centre; a class is broad: `climate/Csb` is San Francisco and Seattle |
| `area/<name>` | what stands in a drawn `outline`, `[[lat,lon],...]`; numbers ease in over `blend_m` metres inside its edge |
| `world` | everything |

The first that sets a value wins: the object; the asset or material in a place, the
smallest place first; the asset; the material; the places, the smallest first; the world;
the table. Each setting falls through on its own, and with none set each thing keeps its
own value. Null for a value, or for the scope, clears it. Undo, redo, revisions and
`earth_preview` work as for other fields.

`earth_assets` with `prefix` `setting.<name>@<scope>` gives the value there and the scope
it came from. At an object with no value of its own it cannot tell the object's place or
material, and says so. `{"settings.save":{"worktree":"/absolute/path","file":"tmp/name.json"}}`
writes every scoped edit as one file, and `--settings-layer <file>` starts a game with it.

A building's walls take `wall/weather.wear` (dirt, run-off, chipping) and
`wall/weather.paint_fade`, 0 to 1, at `building/<id>`, a block, an area, a city or the world.
An id is `sf-building-` and the city data's own. Buildings built in Blender and the far
layer, past 520 m, do not take them.

Window glass is a shared material, one record a kind: `material.glass/home`, `shop`, `market`,
`office`, `office_tinted` and `office_mirror`, with `tv_a`, `tv_b`, `reflect_a`, `reflect_b`,
`dirt` and `tint`. An edit shows in the next frame on every window of that kind, with
`--real-windows`. It cannot be set for one building or place yet.

A car's own paint is such a setting: `at.asset/vehicle/<body>` with `car/body.color`
(`"#205087"`) and `car/body.finish` (metallic, gloss, pearl or satin) paints every car of
that body, driven, parked or in traffic; `at.world` every car that is not in a livery
(buses, taxis, police). One placed car takes `finish` beside `color` in its `object.<id>`.
The edit is on the drawn car, so its reflections follow and nothing is compiled.

The new city bus's paint schemes (`--sf-city-bus` with `--bus-livery`) are the setting `car/bus`,
at `asset/vehicle/cityBus`, `city/sf` or `world`: `car/bus.livery` a scheme's name or `mixed`,
`car/bus.base` the body's colour, `car/bus.a` to `car/bus.d` the schemes' other colours, for
example `at.asset/vehicle/cityBus` `{"car/bus.livery": "wings", "car/bus.a": "#205087"}`.
`car/body.color` at that asset paints the whole bus in one colour, with no scheme.

A material of the world can take its look from the shared table the cars use:
`at.material/<name>` with `surface/shared.record` (`"metal/steel"`) draws every use of that
material in the record's colour, roughness and metalness, and `material.metal/steel` then
edits it together with the cars that use the record. `earth_assets` with `prefix` `surface.`
lists the materials that can: named ones made of plain factors. A material with maps, or
glass, takes none; one coloured in its vertices takes the finish alone. The street
furniture's own table and the far city's baked boxes are not reached.

To add a setting, put a parameter with `scopes` in `native/eo-assets/data/settings.json`
(or your own record table), call `set_drawn` for its record where the thing is drawn, and
read it with `LiveRecords::resolve` when a thing is placed or `scoped_revision` changes
(eo-data `scoped.rs`).

A walk-in house's items take `interior/item.x`, `.y`, `.z` (m, the building's frame), `.turn`,
`.pitch`, `.roll` (deg), `.open` (0 to 1), `.visible`, `.lamp_on`, `.lamp_intensity` (cd) and
`.lamp_colour` (K), and its own doors `interior/door.open` (0 to 1) and `.locked`. The object is
`object/<building id>/<plan item id>`, e.g. `at.object/sf-building-1234/fridge`; one moving part
or lamp may be named by its own plan id. Position and angles are set on one object only. Block and
drawn-area scopes are not offered, and the front door does not take them. How the house sounds is
`house/sound.*` (dB, Hz, m), for the world.
A walk-in shop (`--walk-in-shops`) takes `interior/shop.busy` (times its usual guests), `.sit_minutes`
and `.open`, by building, city or world.

Not reached by an edit: the traced scene's copy of the vehicles' roughness, and a
car painted in the garage, which keeps its paint. Restart the game for those.

Inspect `earth_features.rendering` before a visual capture. It includes the
configured renderer booleans, their live or launch controls, the selected
shader specialization, the actually attached ray-traced passes and the
agent pipeline's compact fallback reason. `earth_status.rendering` also
reports the attached passes and agent pipeline. The configured state alone
cannot show whether a shader or GPU resource supports an effect.

Rail lighting and finish are in the live flag list, so
`{"flags":{"action":"on","prefix":"rail"}}` enables both through `earth_apply`.
The rendering options marked `launch` can be applied with `earth_restart`,
for example `{"render_flags":{"lighting.rt_gi":true},"require_full":true}`
when that field appears in the report. Application-level controls such as
`rail-cabin` also appear under `rendering.launch_switches`; their report records the
requested launch argument while resolved feature state depends on the scene.
The supervisor restores the scene and
reports the configuration result in `earth_status.rendering_change`.
`require_full` refuses the compact agent pipeline, including a Metal
compilation fallback.

The live boolean flags (`earth_features.boolean`) also have one controller:
set `changes.flags` to `"on"`, `"off"` or `"toggle"` to act on all of them,
or to `{"action":"toggle","prefix":"cloud"}` to act on the matching names.
An empty prefix, `all` or `*` selects every flag; prefixes match both the
live field names (`cloud_shadows`) and the actual CLI parameter names
(`cloud-shadows`, `contact-shadows`, ...). The actual CLI parameter forms
(`--fog` / `--no-fog`, `--clouds` / `--no-clouds`, ...) are also accepted
as change keys whose boolean value is applied through the form, e.g.
`{"--no-fog": true}` turns fog off. The controller is one undoable change
and expands to the concrete boolean fields in the response and events.
The same controller is on the command line (`--flags on|off|toggle`,
`--flags-prefix PREFIX`, `--no-flags`, `--flags-on` / `--flags-off` /
`--flags-toggle`, plus the per-flag `--flag` / `--no-flag` forms) and in
the in-game F2 **Flags** panel (prefix picker plus Turn all on / Turn all
off / Toggle all).

To place a model, set `object.my_id` to an object with the exact `asset`
key and a `position` array in metres. Start with `placement_m` from status.
Optional fields are `yaw` in degrees, `scale`, `hidden` and six-digit `color` in RGB,
and a vehicle's `finish`.
People accept `clip` and a frozen `phase` from 0 to 1. Clear the phase
to resume animation. Use `light.my_id` for point lights with a position,
`candela`, `kelvin` and `range` in metres. The night gather shares space
with static and signal lights. Read the current limit in `earth_features`.
Replace the whole object to update it or set it to null to remove it.
Each batch of up to 64 fields succeeds or fails together (a `flags` controller
entry expands to the matching live booleans, up to the 128-field scene limit). Concurrent edits
to distinct fields can share a revision. A conflict, old launch or expired
history requires a fresh read. A retry with the same request ID and
arguments returns the original result within the last 256 writes.
`earth_undo` and `earth_redo` address the adapter's own changes in the
last 128 events. Specify the original change number as `id` if needed.

`earth_save` takes a new name and the current revision. `earth_checkpoints`
lists the last 64 saved overlays. `earth_restore` uses the checkpoint
name, current revision and a request ID to apply a single undoable batch.
It rejects more than 128 differences or a missing model. Checkpoints
preserve editor fields, excluding the panel, active vehicles, character
position and simulation history.

Use `earth_activate` for the same vehicle transfer. `earth_play` accepts
an `input` object with `duration_ms` up to 1000, optional `forward` and
`right` axes from -1 to 1, and `turn` in degrees per second. `vehicle` true presses the
key that enters or leaves the nearest car once, `handbrake` true holds the handbrake,
and `first_person` true or false sets the camera that F5 toggles.
A car is driven by one pulse after another: `{"forward":1,"duration_ms":1000}`. One session
controls the player at a time. Local input takes priority.

For a stationary on-foot turn on an **offscreen edit host**, read the
latest `earth_status` in the same session. Send its `revision`, a fresh request
ID and exactly `{"look_frame":42,"turn":60,"duration_ms":500}`, replacing
42 with the returned `look_frame`. This single-use offer expires after four
frames or two seconds. A newer status batch replaces it. Scheduling accepts
at most one automatic hour update while the view and player remain unchanged.
During the pulse the simulation can continue advancing daylight across frames.

Use a nonzero rate up to 180 degrees/s in either direction for 1–1000 ms.
The duration is a maximum. A late redraw can shorten or miss the pulse.
Local input, focus loss, a mode change or an edit cancels it. Wait for a
fresh `look_frame` and a settled player and camera before another turn.
While your turn is the latest accepted write, status includes its request
ID in `last_look_request` for your session. This confirms scheduling only.
Check player yaw and the presented camera to verify actual movement.

#### Planetary flight check

On a supervised **edit** host with [planetary flight](../../README.md#controls)
enabled, use `earth_status` to check the current revision, camera and `planet.view`.
After an on-foot restore use `city` once from the grounded SF player. This follows
the O key and leaves the player in place. It requires an unpaused player outside
a lift or water, with no competing input. Wait for the `city` view before choosing
a region. All other planet inputs require an active fly camera.
With the Berlin fixture, check for three objects and the expected coordinates
before landing. Keep the same session. Send one `earth_play` per row with a fresh
request ID, the latest revision and just the indicated `input`.

| Input | Window control | Observe in a subsequent `earth_frame` or `earth_status` |
| --- | --- | --- |
| `{"planet":"city","duration_ms":0}` | O | From `player` only, `city` at the SF player's camera |
| `{"planet":"region1","duration_ms":0}` through `region4` | 6–9 | A mounted survey in launch order, up to `planet.regional_stops` when present. Check the new package revision before landing. |
| `{"planet":"right","duration_ms":800}` | D | Move the regional flight camera to the right. Use `left`, `forward` or `back` for A, W or S. A streaming transition releases the key. |
| `{"planet":"land","duration_ms":0}` | T | `walking` and `feet_llh` once the collision surface arrives |
| `{"planet":"walk","duration_ms":1000}` | W | Changed feet and camera, then `input_active: false` |
| `{"planet":"look","turn":-60,"pitch":30,"duration_ms":1000}` | Mouse look | Camera turns right and looks up in flight or while walking; no movement input |
| `{"planet":"fly","duration_ms":0}` | T | `flight` |
| `{"planet":"sf","duration_ms":0}` | 5 | `city` and the detailed SF camera |
| `{"planet":"player","duration_ms":0}` | O | `player` and the original on-foot pose |

The play reply acknowledges a request queued for the next redraw. Wait for the
reported view before the next action. `streaming` keeps the previous cut until
the worker returns. `ground` means a ground-following camera without a walkable
surface. Resume flight there with `fly`. Remote `eye_llh` and `feet_llh` are
latitude and longitude in degrees and ellipsoid height in metres. The ordinary
`player.feet` remains the SF player. Walking, flight movements and looking take 1–1000 ms.
Walking distance depends on completed simulation ticks. Look accepts relative
angular rates in degrees per second (positive `turn` left, positive `pitch`
up, each within ±180), sampled by the normal fly camera on each redraw.
Omit either axis to leave it still. Slow or stalled frames may deliver less
rotation before the command expires. Held local input, pause or recording
interrupts the action. Never combine planet inputs with movement axes. A named
planet action can span one automatic hour update. Other stale revisions require
a fresh status read. `--no-planet` disables this interface.

#### Game frames

`earth_frame` returns a PNG from the game surface and the frame number.
Concurrent requests can share one preview for 180 ms. Supply `revision`
to avoid reusing a different scene. For `earth_events` and `earth_logs`,
use `next` as the next `after` cursor. `earth_memory` reports process
memory, including physical footprint on macOS.

By default the PNG has a 960 pixel long-edge limit. To capture every
pixel of a 1920×1080 game surface, set `EO_LIVE_FRAME_EDGE=1920` when
starting the managed host with `tools/one_engine.sh --hidden` and pass
`{"native_frame": true}` to `earth_frame`. The reply confirms
`native_frame: true` and `viewport: [1920, 1080]`. The request fails on
visible windows, other sizes or a host without the setting. Only these
explicit requests allow a PNG under 8 MiB. Ordinary requests and private
previews retain the 960 pixel limit and the 4 MiB payload cap. Switching
sizes invalidates the shared frame cache. Rendering resolution, HDR
preview conversion and recording are unchanged.

#### A/B in the shared engine

**Release checks.** The `release` section of `tools/one_engine.sh status` and
`earth_sync_status` shows the scheduled worker, latest PR and nightly results.
The worker measures clean release builds of main and the trial merge.
Live comparisons measure work in progress. Use `tools/one_engine.sh bench status`
for history. Control scheduled runs with `tools/one_engine.sh bench pause` and
`tools/one_engine.sh bench resume`. Stopping the game leaves the
[release schedule](../../README.md#the-bench-bot) alone.

`tools/one_engine.sh` starts one live game for every session (`EO_LIVE_AB=1`;
`log`, `stop`). `tools/earth_ab.py`, or the MCP tool `earth_ab`, then runs A/B
jobs inside it, between two frames: GPU frame time, matched pictures, and clips
or a `--shots` file if asked. No job launches a game or reloads the city, and
the game, its traffic and its camera are put back after each one.

- A worktree's `.wgsl` edits are merged onto the engine's text. Metal compiles
  a new text in the background first; the game and the other jobs go on.
- A worktree's changed Rust code runs on its own side only. The parts of the
  crates that changed are compiled (`target/side`), `eo-hot` compares the new
  object files with the running build's and lays out the functions that differ,
  and the engine branches to them for that side's runs. No restart, no toggle,
  and nobody else's base moves. A changed type (fields, variants), trait,
  `static` type, library or build script is refused with the reason: the city
  in memory holds values of the old layout. Statics keep their values.
- The answer says which changed functions ran. Code that only runs while the
  city loads, and boxed closures made before the swap, stay the old ones.
- On a manual host, `earth_ab.py --join` makes a change part of the engine for everyone, also
  while it runs. Put it behind a toggle that is off
  (`eo_render::lab::toggle_bool("my_change", false)`): what is on by default
  moves everyone's base. A failed build, or pipelines that do not build with
  the change, leave the engine as it was. `--restart` is for what is refused.
- Build the engine with `tools/engine_build.sh`: feature `engine`, incremental
  (a crate's unchanged parts are not compiled again), statics under their own
  names. Its frame times are the engine's own, for comparing two sides; a
  release number still comes from a plain release build.
- Assets: `earth_ab.py --asset <path in the tree>=<file>` (or a side's
  `assets`; a `--worktree`'s changed models and textures come along) draws the
  file in place of the engine's on that side. The engine swaps the CC0 scanned
  sets live: the set is cooked again with the file in its place while the game
  goes on, both versions stay on the GPU for the job, and the engine's own come
  back after it, also when it fails. Vehicle GLBs (`public/assets/vehicles/...`)
  go the same way, a library at a time: the whole agent library is cooked again
  with them in place (a few seconds, worker threads), its renderer is built
  between two frames before the job, and a side is drawn by swapping the two
  complete sets; the traffic is the same on both sides. On a manual host `--keep` leaves the new
  side's set as the engine's own after the job (until it restarts). Models of
  the props and trees library still need a restart; the answer names them as
  NOT measured.
- An answer names what it did not measure: Rust files that differ, parts of the
  frame that kept the engine's text, toggles that nothing reads, assets it
  cannot swap live.
- `proves_ms` is the smallest change a job's runs can prove. Run a verdict just
  past it a second time.

#### Restart on a Rust rebuild with a manual host

Automatic sync already runs a supervisor. For a manual host, start a supervisor
that runs one worktree's `target/release/eo-app` (flags before `--play`):

```sh
python3 -I tools/earth_perf_mcp.py --live-restart ~/Code/earth/my-wt \
  --rebuild-on-change --offscreen --play --devlogs --no-audio
```

After `cargo build --release` in that worktree, call `earth_restart` (or
let `--rebuild-on-change` see the new binary). The supervisor saves
`earth_status` (editor values: hour, weather, switches, lights, objects;
player feet and yaw; camera) to `restart-snapshot.json`, stops the game,
starts the new binary with `EO_LIVE_RESUME` pointing at the snapshot (the
player lands on the saved feet and yaw on the first frame), re-applies
the changed editor fields and waits for one frame. Each restart appends
its timings to `restart.log`. The next reply carries `launch_changed`.
Refresh `earth_status` and the preview generation. A manual restart while
driving places the player on foot at the car's position.
The new process queues in `EO_RUN_WRAPPER` again like any launch.

#### Hot reload from separate worktrees

Build the host once and start one live game in edit mode as above.
Each agent uses its own MCP connection to the same game. Call
`earth_features` and read `hot_reload.enabled` and `hot_reload.shaders`.
Pass a watch list to `earth_watch`. For example, to preview changes to
the final colour pass, send

```json
{"sources":{"shaders":["look_post.wgsl"]}}
```

The adapter looks for a checkout above its working directory. If a
harness starts elsewhere, add `"worktree":"/absolute/path/to/checkout"`
beside `sources`. Only the host and its registered Git worktrees are
eligible. A bare shader name selects that file in `native/eo-render/src`.
A path like `tmp/look_post.wgsl` selects a local copy by module name.
Unlisted modules use the host build. Give all other paths relative to the
checkout under `native`, `public`, `external` or `tmp`. Symlinks are rejected.

To include a static mesh and a standalone texture card in the same
preview, replace the list with one call to `earth_watch`, for example

```json
{
  "sources": {
    "shaders": ["look_post.wgsl"],
    "models": [
      {"file":"tmp/sample.glb","albedo":"tmp/base.png","normal":"tmp/n.png","orm":"tmp/orm.png","yaw":30,"scale":1},
      {"albedo":"tmp/tile.jpg","position":[0,2,0]}
    ]
  }
}
```

Use world metres, yaw in degrees and a uniform scale. Omit position
to anchor the preview four metres ahead of the camera at watch time.
Set an explicit position near the player to compare several objects.
GLBs use triangle meshes, normals and embedded binary data. Use UV0 for
textures and embedded PNG or baseline JPEG images. Optional external
albedo, tangent normal and packed occlusion/roughness/metalness maps
override the mesh material. Omit the GLB to inspect the maps on a card.
Maps can be up to 4096 pixels per edge. Each connection can watch 32
instances and 64 files totalling up to 128 MiB. The 48 connection slots
share a 1 GiB budget for preview geometry and textures.

1. Save files normally. One background worker waits for two stable
   file readings 150 ms apart, validates and compiles changed pipelines
   and uploads changed resources. Identical inputs share GPU resources.
2. Read `earth_preview_status`. A complete version becomes `ready` at a
   frame boundary. Check `generation`, `rebuilt`, `source_sha256` and
   `compile_and_upload_ms`. An `error` leaves the previous good generation
   available. Correct the file and save again or use `earth_reload` to retry.
3. Call `earth_preview_frame` for a PNG from the current camera without
   changing anyone else's view. Pass `generation` to require a specific
   version. Private captures render on demand. They do not include the HUD.
4. Use `earth_show_preview` to share the result continuously as you play
   and save. One connection owns the shared window at a time. Everyone
   can see its output with `earth_frame`. The owner can call
   `earth_hide_preview` and the local player can press Escape.
5. Use `earth_unwatch` when finished. Closing the adapter releases its
   watch. Abandoned watches expire after 30 minutes without preview commands.

Previews share the player's camera, simulation and draw lists. Final
colour edits reuse the current HDR frame. Scene edits replay the raster
passes into a separate target with compact agent shading. They omit
water, ray tracing and temporal history. A preview model is a visual
instance with no collision, animation or changes to the shipped catalog.
The preview does not replace all instances of a cooked asset. Changes
to Rust, GPU interfaces, simulation, world generation or shaders outside
the reported list require a normal build. Use trusted local code only.

#### Reload into the real play frame

Start the game with `EO_LIVE=edit EO_LIVE_GAME=1` (the adapter sets
`EO_LIVE`; put `EO_LIVE_GAME=1` in its environment). It is off by
default; `EO_LIVE_GAME=0` or leaving it unset keeps the game exactly as
before, with nothing kept and nothing read per frame. Check
`hot_reload.game_target.enabled` in `earth_features`, then add
`"target":"game"` to the watch list:

```json
{"sources":{"shaders":["tmp/draw.wgsl","look_sky.wgsl"],"target":"game"}}
```

The worker compiles the city's class pipelines with the recipe the game
started with (the same class split, materials, volume twins and the
traced G-buffer `fs_rtg` twins), plus the sky and post. A complete version
replaces those pipelines in the play frame itself at a frame boundary,
so `earth_frame` shows the change with ray tracing, water, the temporal
history and every other pass. `earth_preview_status` reports
`"target":"game"`, `in_game` and `read_to_swap_ms`. A compile error
leaves the last good version drawing; `earth_unwatch` (or the watch
expiring) puts the host's pipelines back. One session owns the game
frame at a time: the last ready game version wins.

Covered today: `draw.wgsl`, `cc0.wgsl`, `look_common.wgsl`,
`look_light.wgsl` and the other city modules (all city classes), the
sky, and post when the play look draws the plain post pass (not the
cinematic or photo finish). Agents, props and preview models still
draw in the preview only. Feature switches compiled as WGSL constants
cannot flip live yet.

#### Benchmark a worktree preview

Use a single edit-enabled game with hot reload for all sessions. Check
`earth_features` for `benchmark.enabled` and `benchmark.gpu_timestamps`.
Each connection controls its own watch, most recent trial and optional
baseline. No trial starts another game or runs the offline benchmark.

For a shared host that stays active behind other windows, start
`python3 -I tools/earth_perf_mcp.py --offscreen --play --devlogs --no-audio`.
The same game loop renders to a fixed-size GPU texture while its window
is hidden. This still requires a graphical session, GPU and normal
launcher slot. Stop the host in its terminal. Check `earth_status.offscreen`.
Offscreen play waits for each GPU submission instead of presenting to
the display. Do not compare its wall FPS with windowed play.

For example, pass the following to `earth_watch` to measure a palm on each
successful save. Use a scale that keeps the model in view.

```json
{"sources":{"models":[{"file":"public/assets/street-props/palm-v2.glb","scale":0.2}]},"benchmark":"asset"}
```

1. Use `earth_preview_status` for each model's counts and the latest
   `benchmark`. Counted bytes include unique vertex and index buffers and
   bound RGBA8 textures, including fallback texels. Uniforms, padding and
   backend allocation overhead are excluded. Omit `benchmark` to get the
   counts without spending GPU time. Automatic choices are `asset` for
   model zero, `selection` for all models and `shader` for a shader-only watch.
2. Check `earth_preview_frame` for framing. Use `earth_benchmark_asset`
   with `{"model":0}` for another sample. For a group, send
   `{"models":[0,2]}` to `earth_benchmark_selection` with those indices in
   the watch. Indices start at zero. The comparison pass clears the
   same private targets and draws no models. Both sides draw one sky
   pixel outside the visibility query to keep the GPU timers active.
3. To compare two revisions, call `earth_benchmark_pin` while the original
   is ready. After saving the edit, call `earth_benchmark_compare` with
   `{"model":0}`. To compare two models from one watch, use
   `{"base":0,"model":1}`. Both must have the same pose and scale.
   A new pin replaces the old one. Unwatch to release the baseline.
4. For a stress test, send `{"model":0,"copies":100}` to
   `earth_benchmark_stress`. Compare also accepts `copies`. Each copy gets
   its own smaller viewport in a square grid. This measures repeated
   draws with bounded screen coverage. The limit is 1,000 copies, 4,096
   draws and 8 million triangles per side. No linear extrapolation to a
   forest or to city FPS is valid.
5. For shaders alone call `earth_benchmark_shader`. Post edits reuse the
   same live HDR source. Other supported edits replay the affected
   raster passes with the same draw lists, once with host shaders and
   once with the watch. The result includes other work in those passes.

The game alternates order each frame. Each trial discards one warmup
pair, then takes six pairs by default. Set `pairs` to an even number from
4 to 24. At most one pair runs per frame. Identical in-flight trials can
share GPU work. Recording and requested preview images take priority.
The start call waits up to about 700 ms for a result by default. Use
`wait_ms: 0` for immediate acknowledgement and `earth_benchmark_status`
to collect the result. Status also accepts `wait_ms` up to 5,000. A new
trial supersedes the caller's last request. `earth_benchmark_cancel`
withdraws just that connection. Pass `generation` to require a specific
ready version, and verify `current` before using results after an edit.

Read `elapsed_ms` for turnaround and `gpu_ms.paired_delta` for the median
of candidate minus baseline GPU intervals. The noise estimate is the
larger of twice the wider quartile distance from the median and half
the difference between the two draw-order medians. Inspect the raw samples and repeat
with a stable camera. Visibility is a whole-pass check for any passing
samples. An off-camera model or an invisible comparison side gives
`inconclusive_visibility`. Small changes often fall within noise.

Model trials run before city draws using the current view and the last
available lighting resources. GPU pass intervals can overlap other work.
These estimates cover private static mesh shading or the indicated
shader passes. They exclude production mesh culling, LOD transitions,
animation, shadow-map draws, simulation and streaming. They do not satisfy
the whole-frame budget or replace the applicable integration checks.
Run the live smoke test with `python3 -I tools/verify_earth_live.py
--benchmark /absolute/path/to/another/checkout` from `native/` using
the normal launcher environment. It writes `bench-out/earth-benchmark-check/results.json`.
Live samples include the cost of any active previews and captures.
Use the comparison queue for controlled timings.

To verify with two checkouts, set the normal game launcher environment
and run `python3 -I tools/verify_earth_live.py --reload /absolute/path/to/second/checkout`
from `native/`. It starts one test game and 30 adapters, uses temporary
files under each checkout's `tmp/` and writes screenshots and the game
log to `bench-out/earth-reload-check/`.

#### Record a worktree preview at 60 fps

The game copies the rendered preview directly to reusable GPU readback
buffers. A background worker passes the frames to FFmpeg for silent
H.264 MP4 encoding. No desktop capture permission or extra game window
is needed. Install FFmpeg with `libx264` on the host and on the local
adapter's path. Set `EO_FFMPEG` to its full path if needed.

Use an edit-enabled game. The default recording mode is `live`. To
also allow frame stepping for animation review, start the shared host
from `native/` with the normal launch wrapper environment and run

```sh
python3 -I tools/earth_perf_mcp.py --allow-record-step --play --devlogs
```

| Mode | Timing |
| --- | --- |
| `live` | Preserves elapsed time. It samples the game at up to 60 fps and holds the last captured frame across missed slots. Check `repeated_frames` for these holds. |
| `step` | Advances the shared play clock by 1/60 second per captured frame. The game waits for a free capture buffer before advancing. A slow machine can take longer than the finished clip. This affects everyone playing and requires host opt-in. |

1. Read `earth_features.recording` and wait for `earth_preview_status`
   to be ready. Start with `earth_record_start`. For example, for three
   seconds of animation at generation 2, send

   ```json
   {"source":"preview","generation":2,"mode":"step","seconds":3}
   ```

   The default source is your own ready preview. Its version stays
   pinned through the queue and recording even as files change. You can
   leave it hidden throughout. The camera and world are shared and keep
   moving. Choose `{"source":"window","seconds":5}` to record the shared
   game surface with HUD and panels. A window clip includes any preview
   made visible by its owner. Omit `generation` for window clips.
2. Check `earth_record_status` on the same connection. A job can be
   `queued`, `recording`, `encoding`, `ready`, `cancelled` or in `error`.
   The game handles up to 48 requests in arrival order, one per
   connection and one active capture at a time. Wait for recording to
   start before triggering an action. Durations range from 1 to 30
   seconds, default 5. `earth_record_stop` saves an active clip early.
   `earth_record_cancel` discards an active capture. Both withdraw a
   queued request. Closing the adapter withdraws outstanding requests.
3. On `ready`, open the local MP4 at `path`, or inspect any frame of
   the latest clip as an MCP image with `earth_record_frame` and
   `{"index":59}`. Indexing starts at zero. The MP4 uses the game
   surface size, padding odd dimensions to even. Frame previews have
   a 960 pixel long-edge limit. The host saves files under
   `recordings/` inside its state directory. Keep the path to an
   earlier clip before starting a new one. Completed files remain on
   disk until you remove them.

Compare `captured_frames`, `repeated_frames`, `frames` and `capture_ms`
with `duration_seconds`. A frame is a sample of the renderer. Animation
systems that update less often may show the same pose in multiple
frames. Use the performance queue for FPS comparisons. Keep the window
visible at a stable size during recording. Resizing aborts a clip.
Pausing or entering photo mode interrupts preview and step recordings.

To test with one game, 30 clients and two worktrees, run
`python3 -I tools/verify_earth_live.py --record /absolute/path/to/second/checkout`
with the normal launcher environment. It decodes the MP4s, checks
the moving time marker in the two worktrees and saves clips, sampled
frames, timing counts and the game log in `bench-out/earth-record-check/`.

**Read shared performance.** `performance_live` returns the latest
intervals, their ages, the window settings and the most recent hitch.
FPS comes from the game's median wall time. A GPU interval can arrive
later or be absent. `performance_cpu_timings` and `performance_gpu_passes`
show the phases and leading passes the game logged. After five seconds
without a new interval its data is stale. Page up to 512 retained records
with `performance_history` using `next` as `after`. Restart on a new
session or a cursor gap. `performance_compare` takes two sample IDs of
the same kind. Live timings describe the running game. They cannot
attribute a change to another worktree.

**Slow places.** A game started with `--slow-spots` writes one record for a
place that stays over 10 ms (`--slow-spots-ms`). It also turns on and off while
the game runs: `earth_apply` with `"slow_spots": true`, a limit in ms, or
`false`. `performance_live` returns
the newest as `slow`, `performance_history` pages them, and
`python3 native/tools/slow_spots.py` lists them worst first with the
`earth_ab.py` line that goes back to each.

**Queue a controlled comparison.** The owner registers prebuilt release
checkouts. For a switch comparison both roots can be the same. For two
worktrees supply their respective repository roots and omit `--without`.
Registration records the checkout revision, digest of local changes in
`native/` and `public/`, and executable digest. Build each executable from
its intended inputs first and keep optional external assets matched.

```sh
python3 -I tools/earth_perf_mcp.py --register shadows --base .. --new .. --without no-shadows
```

The five standard paths run at 1080p. `--paths street_walk sidewalk_walk`
selects a subset and `--4k` selects the diagnostic resolution.
Include `--compact` at registration to use the same reduced switches on
both sides. The case signature and results record the switches. A run
with an uncaptured GPU error or an automatic pipeline fallback is
discarded, even on a successful exit. Import checks companion run logs
when available.

1. Use `benchmark_list`, then send a case's `name` and `signature` to
   `benchmark_submit`. Matching active requests share a job. Optional
   `reuse_seconds` accepts a completed, matching measurement up to one hour
   old. Save the returned `id` as `job` and keep the cancellation ticket
   private. Use one adapter per independent subscriber.
2. Read `benchmark_status` with `job`. To withdraw, send `job` and `ticket`
   to `benchmark_cancel`. The last withdrawal stops further runs after
   any current one finishes. Disconnecting leaves the request intact.
3. For automatic dispatch, leave `python3 -I tools/earth_perf_mcp.py --watch`
   running in a trusted worktree. It wakes on submission and waits for
   the game to exit before running registered cases. For a single pass run
   `python3 -I tools/earth_perf_mcp.py --drain`. This takes the jobs already
   queued in order, one comparison at a time. It uses `EO_RUN_WRAPPER`
   and `EO_GPU_GATE` when configured. Recent live telemetry defers dispatch.
   The worker cannot detect other GPU users that do not share the log or
   gate. Check the machine before dispatching. A changed build or checkout
   invalidates the run. Raw reports stay under `runs/<job>` in the state
   directory. A subsequent worker marks interrupted jobs failed.
4. Read `benchmark_results` and `performance_memory` with `job`. Each
   comparison runs A B B A, with up to two retries for disturbed paths.
   The table uses `bench_ab.py` noise rules. Frame cost, p95, maximum and
   FPS derived from median cost are per run. Memory is the benchmark's
   renderer allocation counters. Keep the usual idle `--check-max` and
   PR checks for budget claims.

To inspect a completed `bench_ab.py` directory without GPU work, run
`python3 -I tools/earth_perf_mcp.py --import-ab DIR` and query the job ID
it prints. Imported reports have unknown build identity. Run the offline
tests with `python3 -I -m unittest discover -s tools/tests -p 'test_earth_perf.py'`.

For an opt-in windowed test, run `python3 -I tools/verify_earth_live.py`
from `native/` after the release build. It opens a temporary game and
30 stdio clients, checks edits, play and timing data, and writes previews
under `bench-out/earth-live-check/`. The low-tier test exercises the
connection. Budget evidence requires the standard matched runs.

## Manual release checks

For a manual check while the scheduled queue is paused, start from a clean
commit with the shared game offline. The worker builds that checkout, takes
the same release and game locks and runs through the launch queue. Each
report needs a new directory. It records the input commits and arguments in
`inputs.json` and the exit output in `result.log`. A failed budget check keeps
its failing exit code. A play check waits for a ready frame in a private
offscreen session and exits after eight seconds of play. Use `--settings FILE`
before the separator to test a copy of a saved profile. Add `--wait-for-worker`
before the separator to wait for another release to finish. The proof checks
the clean commit again after the wait. An active game still keeps its slot.

For the [lighting checks](../../../Docs/LIGHT-SOURCES.md#the-three-picture-checks),
use the same release and camera file for each pair. Capture the baseline with
`--shots ../scripts/verify/look-check/dark.json --play-look --true-sources --scene-light-capture`.
For the second report add `--lights-out` before the separator. This sets the
existing `lights_out` lab value only for that capture and records it in
`inputs.json`. Pass the matching pairs of linear `.scene.pfm` files in lit,
dark order to `scripts/verify/look-check.py dark` from the repository root.
Use `night.json` with `--shots` and `moves.json` with `--clip` in the same
directory for the `night` and `flash` checks. Leave the sources on for both.

Use `--play --bench` to follow a player route to completion under the
same lock. The game reads switches directly during a route. The worker
rejects saved profiles, `--switch-report` and paired comparisons for
that mode. It preserves a failing exit code. On success it verifies
that `play.json` covers the selection exactly, with frames or tap results
for each route and no feet below the floor.

Use `--connect local --net-bench` to walk and drive on a local server.
The worker checks that the client received snapshots and recorded both legs
of the route. It reads both budgets in `net-client-bench.json`. Either
failed verdict fails the proof even if the client exits successfully.

Add `--switch-report` to observe sixteen seconds of play. On engines advertising
`earth_features.paired_renderer_status`, the private worker sets
`EO_LIVE_WAIT_FOR_AGENTS=1`. The interval starts after the first enabled
agent feed. In a city it also waits for a resident prop tile or a settled
view, which can be empty or have props disabled. A moving camera can
continue streaming. Both feeds share the same 1,800-second startup limit.
The worker requests `earth_status` with `include_features`
and saves the renderer survey and status from that single presented frame.
An enabled agent renderer must use its full pipeline. If props are still loading,
the first pair goes under `startup/` and the worker takes another sample.
Both pairs must belong to the same launch. If the revision advances between
them, the worker checks the complete event history for automatic hour updates
and records the interval in `clock.json`. A gap or any other event fails the
check. Repeat with `--no-smooth-time` to require the exact same revision.
Older builds use two requests and must agree on the presented revision.
The report omits the camera and private editor data.

For `--shots` or `--clip`, the worker copies the camera file into the
report before building. It records the copy's SHA-256 in `inputs.json`,
runs from that copy and checks it again after the capture.
The visual gate's `--scene-cards` and the scale check's `--scale-card`
use cameras built into the recorded commit. Run one mode per report.
Review each card's manifest for unmet requirements before blind review.

```sh
tools/one_engine.sh bench proof --report target/proof/bare -- --play --no-external
tools/one_engine.sh bench proof --report target/proof/observed -- --play --switch-report
tools/one_engine.sh bench proof --report target/proof/fixed -- --play --switch-report --no-smooth-time
tools/one_engine.sh bench proof --report target/proof/online -- --connect local --net-bench
tools/one_engine.sh bench proof --report target/proof/boarding \
  -- --play --bench --vehicle-entry --boat-interiors --segments car_access,boat_board --capture
tools/one_engine.sh bench proof --report target/proof/cards \
  -- --scene-cards --play-look --width 2560 --height 1440
tools/one_engine.sh bench proof --report target/proof/rail \
  -- --clip tools/critic/cards/sf-rail.clips.json --play-look
tools/one_engine.sh bench proof --report target/proof/max -- --bench --check-max
tools/one_engine.sh bench proof --report target/proof/paired \
  --against '--bench --play-look --no-lift-interior' -- --bench --play-look --lift-interior
```

The paired run uses two rounds in A B B A order. To compare commits, add
`--base-root PATH` pointing to a second clean worktree before the separator.
The command leaves the scheduler and the shared game's settings alone.
