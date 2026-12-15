# Earth Engine live editing and shared performance over MCP

Use `tools/earth_perf_mcp.py` on macOS or Linux with Python 3.9 or newer.
Each harness starts its own stdio adapter. All worktrees on the same Mac
share a queue, one running game and a cursor into its performance log.
A tool call cannot launch a game, build a checkout or execute a shell.
The game listens on a Unix socket in an owner-only directory.

**Connect a harness.** Configure an MCP stdio server with command
`python3` and arguments `-I` and the absolute path to
`native/tools/earth_perf_mcp.py` in a trusted checkout. All clients should
use the same adapter and state directory. The default is
`~/.cache/earth-online/performance`. To isolate a trial, append
`--home /absolute/private/directory` to every adapter and worker command.
Use a local filesystem and an owner-only directory. Each directory is an
independent queue, so use just one per GPU.

**Start one game.** Run from `native/` in the worktree whose build
you want everyone to see. Set `EO_RUN_WRAPPER` to your local game launcher
on machines that schedule GPU work. Use that same wrapper for the worker.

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
Enter activates it. Backspace undoes a local edit. F2 or Escape closes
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
| Performance, GPU passes | Frame costs from the running game and the last GPU sample |
| Sessions, History, Logs | Recent editors and observers, changes, undo, redo and DevLogs |

A placed model is a visual instance until transferred. For a stock-scale
`sedan`, `compactHatch`, `deliveryVan` or `sedanLuxe`, select **Make drivable**
and press Enter. Walk up and press F. Transfer creates a physics vehicle
for this run and clears overlapping edit history. Up to 16 transfers and
512 visual instances are available per run. The catalog comes from the
loaded agent library. City geometry, new shader source and Rust changes
still need their usual builds. Edits stay in the running game unless
saved as a checkpoint.

**Use MCP.** Start with `earth_status`, `earth_features` and `earth_assets`.
Take the `revision` from status and choose a unique `request` for each
operation. Pass a field map to `earth_preview` to validate it, then use
`earth_apply` with a new request ID. For example, substitute the current
revision in this edit.

```json
{"revision":"launch-0","request":"evening-1","changes":{"hour":18.5,"weather":"clear","panel":"Lighting"}}
```

To place a model, set `object.my_id` to an object with the exact `asset`
key and a `position` array in metres. Start with `placement_m` from status.
Optional fields are `yaw` in degrees, `scale`, `hidden` and six-digit `color` in RGB.
People accept `clip` and a frozen `phase` from 0 to 1. Clear the phase
to resume animation. Use `light.my_id` for point lights with a position,
`candela`, `kelvin` and `range` in metres. The night gather shares space
with static and signal lights. Read the current limit in `earth_features`.
Replace the whole object to update it or set it to null to remove it.
Each batch of up to 64 fields succeeds or fails together. Concurrent edits
to distinct fields can share a revision. A conflict, old launch or expired
history requires a fresh read. A retry with the same request ID and
arguments returns the original result within the last 256 writes.
`earth_undo` and `earth_redo` address the adapter's own changes in the
last 128 events. Specify the original change number as `id` if needed.

`earth_save` takes a new name and the current revision. `earth_checkpoints`
lists the last 64 saved overlays. `earth_restore` uses the checkpoint
name, current revision and a request ID to apply a single undoable batch.
It rejects more than 64 differences or a missing model. Checkpoints
preserve editor fields, excluding the panel, active vehicles, character
position and simulation history.

Use `earth_activate` for the same vehicle transfer. `earth_play` accepts
an `input` object with `duration_ms` up to 1000, optional `forward` and
`right` axes from -1 to 1, and `turn` in degrees per second. One session
controls the player at a time. Local input takes priority.
`earth_frame` returns a PNG from the game surface and the frame number.
Concurrent requests can share one preview for 180 ms. Supply `revision`
to avoid reusing a different scene. For `earth_events` and `earth_logs`,
use `next` as the next `after` cursor. `earth_memory` reports process
memory, including physical footprint on macOS.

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
