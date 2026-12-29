# Native resident collections

The regular population, the individual inspection actor and an optional
resident collection are separate cases. Keep the normal install until the
new assets have passed local checks. The bridge reads cooked Earth Online
data. It does not run an editor, import a project or load raw DNA files.

## Local inputs

Keep licensed files under the ignored `external/` root. The application
option `--metahuman-crowd [DIR]` accepts a complete collection directory.
An explicit directory takes precedence over `EO_METAHUMAN_CROWD`. With
neither set the normal external root supplies `metahuman-crowd/`. With
external lookup disabled give a directory or set the environment variable.
The switch requires `--human-generator` and a fitted body such as
`--human-body`. `--no-metahuman-crowd` removes this registration. Keep
`--metahuman-actor` and `--metahuman-fit` for the separate portrait path.
Asking for both paths together is an error.

A compact collection supplies its own `cast.json`, target and look
registry, numbered directories, source records and terms. Each appearance
must have a compatible body, head, groom, garment and shoes. A fitted
collection instead contains a version 1 index called `cast.json`. Its
`residents` array holds between one and eight entries. Each entry has
`actor_sha256` and `fit_sha256`, computed over the original files
`N/actor/cast.json` and `N/fit/fit.json`. Numbering starts at 1. Preserve
all the files under each directory, including license and provenance
records. Repeated fingerprints, mismatched rigs and missing inputs fail
the load before the new library is published.

To use the two sets together, put the complete compact pack under
`compact/` beside the numbered directories. Add `compact_sha256` to the
outer version 1 index with the digest of `compact/cast.json`. This path
supports the eight head-only 1024 targets and their four looks per target.
The renderer can keep the original full-size maps on the measured models.
It uses a second texture array for the smaller heads. Keep the measured
models first. The order defines the model and texture indices.

For an opt-in expression transfer within that combined collection, add
`expression_source_sha256` to the same outer index. Use the exact
`actor_sha256` of one of its measured residents. The loader matches
the original skin charts before fitting the neck, preserves authored
jaw, smile and blink deltas, and adds only the supported missing channels
and their paired corrections. A missing source, a mismatched or ambiguous
chart, or too many deltas per vertex fails the import. Omit the field to
use the compact actors' original controls. Preserve each pack's license
and source records. The receiver shares the chosen actor's movements.

The generator keeps its player, base population and cached clips. Each
measured model uses its own rest skeleton and shoe samples. Changing
an outfit on an existing collection target preserves the underlying face.
Adding people or reordering the cast can change procedural assignments.
The wardrobe pass is optional. Enable live poses and `--people-wardrobe`
to dye the authored shirt and shorts. The original materials remain
available with `--no-people-wardrobe`. This option leaves the inspection
portrait alone.

## Local verification

Run from `native/` with the original files available. The two app tests
below use the native loader without opening a game or requesting a GPU.

```sh
cargo test --release --locked -p eo-app --bin eo-app -- installed_cafe_inventory installed_cafe_plan --ignored --nocapture --test-threads=1
cargo test --release --locked -p eo-app --bin eo-app -- metahuman_crowd_ --nocapture --test-threads=1
```

For a strict study set `EO_METAHUMAN_CROWD` to a verified collection
covering the profiles in the visit. Leave `EO_HOUSEHOLD_ITEMS_ROOT`
unset to read `external/household-items` or set it to the item root.
Install the original motion database. See the
[visit workflow](../README.md#observing-one-café-visit-on-the-cpu) for
recording and speech.

```sh
cargo build --release --locked -p eo-agents --example npc_sandbox
target/release/examples/npc_sandbox --cafe --out target/fit-study --seed 5 --follow 12 --pan --metahuman-crowd --people-wardrobe --contact-detail
```

The strict study requires every adult to come from the specified pack.
For a separate comparison, the example accepts `--mixed-cast`. It uses
compatible generated people before repeating a fitted face. The fixed
assignment follows the resident through pauses and vehicle changes.
`visit.json` includes the cast digest, coverage, individual model names
and the IDs of generated stand-ins. It groups the visible fitted residents
by the source generator, seed and identity where provenance is available.
An older cook without these identifiers counts once per target. Two cooks
of one face count once even if their bodies differ. `measured_residents`
lists the people with individual fitting data. Inspect both lists before
interpreting any result. The camera and the request to observe someone do not select
their face, purchases or visit duration.

## Unscheduled observation

Use `--observe ID` instead of `--follow ID` to start at the beginning
of the study, even if the resident is on the way to work, is staffing
the café or never visits. This mode keeps following for the observation
window. It sends no automatic greeting. The room camera and speech
listener stay in the café. Someone who leaves may go out of view.

Add `--wave-stdin` and type `wave` followed by Enter to attempt a greeting
at that point in the simulation. The input uses the real spectator
distance, visibility of the followed person to the simulation, and
interruption rules. Each request has one chance. A later opening never
replays a rejected request. This option paces the simulation in real time
and also disables the repeatable seeded greeting in `--follow` mode.

~~~sh
target/release/examples/npc_sandbox --cafe --out target/observation --seed 5 --observe 12 --wave-stdin --pan --contact-detail --seconds 260
~~~

The `observer` field of `visit.json` records activity changes, the input
source and each manual attempt with its simulation time and acceptance.
Audio rendering and drawing follow the observation. For a completely
hands-off comparison of the same resident, omit `--wave-stdin`.

## Reading the evidence

- `posture.jsonl` measures the actual animated body at each presented step.
  Compare heel and toe travel over the same material contact. A change in
  the point carrying weight is expected during toe-off.
- `contacts.jsonl` includes the per-sample feed time, the nested CPU build
  time and live pose count. The summary reports the full tail and the
  count at or above 10 ms without discarding the first frame. These
  timings omit rendering, so they cannot certify the frame budget.
- `sips.jsonl` follows the raised drinking tab relative to posed face
  vertices. It also reports finger clearances at the sampled grip. The
  radial distance is specific to the surface of the cooked cup.
- `lips.jsonl` logs signed motion at the central lip seam on supported
  fitted heads. Compare the same two points before and after the morphs
  with the same head transform. A negative vertical separation alone
  cannot diagnose a collision because the lips are offset in depth.
  Each sampled close-up has a `.pose.json` companion with its published
  skinning transforms. Use those exact transforms for a garment replay.
- For every character capture, check whether the voice source is recorded
  or text-derived. A recorded visit uses the committed lines after the
  observation. Its clock can establish audiovisual alignment but cannot
  establish the live inference or playback latency.

Some local cooks use transferred facial channels. The bridge only drives
channels present in the cooked data. Full facial DNA, cloth dynamics and
source grooming parity require independent checks. The CPU view cannot
qualify a rendered frame for the visual or performance gates.
