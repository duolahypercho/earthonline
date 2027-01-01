# Contributor and agent guide

These rules apply to every change in this repository, by a person or by a
coding agent: code, data, assets, docs and commit text. [CLAUDE.md](CLAUDE.md)
points here.

## Repository at a glance

Earth Online is a Rust desktop program that draws San Francisco from open
data. The browser build has been removed; the only runtime is the Cargo
workspace in `native/`.

| Path | What | Notes |
| --- | --- | --- |
| `native/` | Cargo workspace: the game and its crates | [native/README.md](native/README.md) lists every crate, switch and test |
| `native/assets/` | Small tracked inputs: manifests of the optional assets, sound credits, measured tables, the fallback font, building placement modules | Regenerate manifests with the scripts in `native/tools/` |
| `native/tools/` | Node and Python scripts that fetch optional assets and write their manifests | Inside the repository the only target is `external/<set>` |
| `external/` | The optional assets (people, motions, scanned surfaces, sound, sign art, far-shore terrain), one folder per set, filled by `python3 scripts/setup-assets.py` | Git-ignored; never commit or stage its contents, or a link to it |
| `scripts/setup-assets.py` | One-command download of the optional assets into `external/`, every file checked against its manifest | Python 3 standard library only; reads the manifests, never edits them |
| `public/data/sf/` | The city data the game loads | Each file has a `*.NOTICE.txt` |
| `public/assets/` | Shipped models and textures | Each has a provenance file; hash-verified at load |
| `artifacts/` | Provenance and `ASSETS.lock.json` of the off-repository asset store | No binaries ([Docs/ASSET-STORE.md](Docs/ASSET-STORE.md)) |
| `scripts/assets/`, `scripts/verify/` | Asset-store and vehicle tooling, the asset-lock check | See [asset store](Docs/ASSET-STORE.md) and [vehicle builder](scripts/assets/enhance-vehicles/build_fleet_v4.py) |
| `scripts/blender-buildings/` | [Building exports](scripts/blender-buildings/README.md) | Blender, headless |
| `scripts/world-data/sources/` | The cited California street-standards table | [Docs/CALIFORNIA-STREET-STANDARDS.md](Docs/CALIFORNIA-STREET-STANDARDS.md) |
| `Docs/` | Data pipeline, street standards, asset store, visual gate | |

### Native runtime and asset integration

Every current and future engine feature must run through the Earth Online
native Cargo runtime and its renderer, simulation and asset interfaces.
Adopt external algorithms and assets through those interfaces. Runtime
execution, rendering, streaming, physics and animation must be independent
of Unreal Engine, Unreal Editor and other game-engine runtimes.

New assets, including third-party and player-authored content, must have
an engine-owned import or cook path into supported native formats. Register
their geometry, textures, materials, animation and collision through the
existing shared systems as applicable, and preserve stable identities for
streaming and multiplayer. Verify them in the normal playable engine,
including missing-content fallback. Authoring tools may supply source
files. The native import and runtime must work independently of the tools.

Native integration supports assets shipped with the game or loaded on
demand from its asset store, optional packs and regional packages. Keep
large source and runtime assets outside Git under the existing manifest,
hash, licensing and provenance rules.

### Crates and what each owns

Assign each change to one owning crate. A change that spans several is an
integration change: say so in the description and keep each crate's part
reviewable on its own.

| Crate | Owns | Does not own |
| --- | --- | --- |
| `eo-data` | City file loaders, the street-standards registry and approved deviations | Rendering, simulation |
| `eo-assets` | GLB verification and cooking, the model cache, kit materials, building placement, scanned surfaces | Runtime policy |
| `eo-kit` | The procedural building planner and its meshes | GPU code |
| `eo-frontage` | The street-to-house frontage planner (yards, paths, driveways, stoops, landings, walls, guards, storefront entries, base bands) and its neutral records, solids, meshes and props | GPU code, simulation |
| `eo-streetscape` | Rulebook-driven cross sections, junctions, sidewalks, parking and traffic contracts | GPU code, simulation |
| `eo-street` | The street surface, junctions, kerbs, ramps, crossings, paint, building floors | GPU code, traffic behaviour |
| `eo-look`, `eo-sky` | Lighting model, sky, weather and night photometry as pure functions | GPU passes |
| `eo-water` | Shore field, ocean spectrum, water optics, surf | GPU passes |
| `eo-hills` | Offline ground, relief and planting cooks and their readers | GPU passes |
| `eo-landmarks`, `eo-farshore` | Bridges, waterfront, landmark towers, open-space ground; the land to the horizon | GPU passes |
| `eo-structures` | Grade-separated roads (freeways, ramps, road bridges, tunnels): vertical profiles, deck, support and portal meshes, collision triangles | GPU passes, the street surface |
| `eo-props` | Street furniture, signals, signs, trees, parked cars | GPU passes |
| `eo-sim` | Traffic, signals, pedestrians, population; one fixed-step deterministic clock | Rendering, street geometry |
| `eo-agents` | Vehicle and people libraries, motion, the simulation-to-renderer feed | Simulation truth |
| `eo-player` | Character controller, vehicle, cameras, input, collision world | Map generation |
| `eo-render` | The wgpu renderer: scene, culling, streaming, uploads, every pass | Source coordinates, simulation truth |
| `eo-ui` | Title, menus, settings, map, HUD | Simulation state (it reads diagnostics and issues commands) |
| `eo-audio` | Sound bank, mixer, outputs, the city's sound director | Simulation state |
| `eo-net`, `eo-server` | Transport, snapshots, prediction; the authoritative server | Map truth, rendering |
| `eo-app` | The binary: composition, modes, command-line switches, benches | Crate internals |
| `eo-builtin` | The binaries' built-in copies of the data tables the crates read at run time (`eo_data::tables`) | Reading or parsing the tables |
| `eo-hot` | The shared engine's live patch link and runtime: comparing rebuilt object files, laying out changed functions for reserved addresses, refusing type-layout changes, loading them between frames | Rendering, simulation, deciding what changed |

## What to work on

Read [NOW.md](NOW.md) first for context. Follow the owner's current
request, even when it falls outside that list. When choosing work yourself,
pick an item from the list. See [VISION.md](VISION.md) for long-term goals.

Use plans, audits and old pull requests to understand prior decisions.
Check their assumptions against the current code. Proposed algorithms,
task order, file assignments and example tests are options unless the
owner or an active project rule requires them. Keep explicit decisions,
source policies, street standards, performance budgets and visual gates.

## Engine first

Owner rule, 2026-12-23. Everything we build except the map is the engine.
It is reusable, easy to add to, and works outdoors, indoors, underground, on
the water and anywhere on Earth. Places are data that features read. Do not
tie code, a switch or a bake to one building, street or city.

**Look before you build.** Follow this order for every task:

1. **Read what we have.** Start with the earth-performance MCP:
   `earth_status`, `earth_features` and `earth_assets`. They cover what the
   running game exposes, not the whole engine, so also search the code,
   [native/README.md](native/README.md) and
   `native/tools/registry/switches.json`. If the game is offline or busy,
   use those files. "Exists but off" counts as existing.
2. **Adjust it.** Turn it on and tune it.
3. **Extend it.** If tuning cannot reach the goal, improve that same system.
4. **Create it** only when it is truly missing. Say where you looked and why
   the existing system cannot do the job, then build it as a shared system.

Before adding a capability, run `tools/one_engine.sh work find "search terms"`
from `native/` and inspect the existing reader and output owner, including
disabled paths. Record what you will reuse or why it cannot serve the task.
Keep scene edits in scoped project data. Use a reusable template for a class
of interiors and a project extension for optional authoring behavior. A room
or garden edit must leave the global look and unrelated places unchanged.

For a shared task, open the [task manager](native/tools/earth_perf/README.md#shared-task-manager).
Use `tools/one_engine.sh tasks list` or `earth_tasks` before taking work.
Claim the task ID and its files or scoped fields together. Record progress,
blockers and evidence against the current version. Keep independent reviews,
failed checks and unverified rendering gaps visible across handoffs.

For concurrent changes, inspect `tools/one_engine.sh session` and coordinate
the exact files or scoped fields with the other writers. Use
[work reservations and previews](Docs/ENGINE-PERFORMANCE-PLAN.md#agent-workflow-and-project-boundaries)
where supported. A reservation coordinates participating agents. It grants
no approval to publish and does not cover edits made outside the tool.

**Make settings live and scoped.** Expose each new tunable value through
`earth_features` and `earth_apply` with its unit, range and default. If it
needs a restart, say so there. A feature is not finished until it can be found
and adjusted over MCP. If a control you need is missing, add it to the shared
MCP in the same change, with a test. Change the narrowest scope that solves
the problem:

| Scope | Use it for |
| --- | --- |
| One placed object | A single thing that looks wrong |
| One asset or material | Every copy of that model or surface |
| One place | A building, block, city or climate |
| Global | The whole Earth |

The narrowest scope wins, in the order of the table, and an unset value falls
through to the next one. A local problem never justifies a global change.
Before changing a global value, check it in several unlike places, such as a
street, a room, a tunnel and the shore. Scopes are for looks and tuning.
Physics, real sizes and the brightness of the sun stay the same everywhere.

What exists: `earth_features` lists the scoped settings and `earth_apply` sets
them. They are rows in `native/eo-assets/data/settings.json`, and materials are
rows in `materials.json` beside it. Adding a value means adding a row and one
read of it, not a new system. `settings.save` writes the edits to a file and
`--settings-layer <file>` starts with it. Not every feature reads its scope
yet: a setting refuses a scope it does not support. If you need that scope, add
it to that feature. Never use a global change to fix a local problem, and do
not build a private settings system for one feature.

## Player interactions

Use the shared [on-foot focus resolver](native/eo-app/src/interaction.rs) for
every new player-operated world object. Register an identity in `Target`
and submit eligible candidates to the frame's `Focus` in
[play](native/eo-app/src/play.rs). The provider owns the action, the precise
world anchor and the physical reach check. Use the same body, vertical
tolerance, state, availability and clearance rules at discovery and activation.
Distance is from the player. Camera zoom or a free camera cannot extend reach.

Use `Hint::Direct` for obvious actions such as entering a car or riding a bike.
Use `Hint::Discover` for less obvious actions such as a light switch or shelf.
Only offer working actions. The resolver handles projection, occlusion, focus
and dot spacing. The UI draws its snapshot. Keep status messages, automatic
triggers and controls already in use separate from object selection.

Use the shared Interact binding (F by default) for all primary actions.
Ordinary actions take a tap. Put theft and other actions that need deliberate
confirmation in `Target::requires_hold`. Use `Interaction::present` for the
key, label and progress, and `Interaction::input` for activation. A release,
lost focus or change of target cancels the hold. Do not implement per-object
timers, key bindings or click handlers.

Resolve once per view. Route each input to the displayed identity, revalidate
that exact target and consume a refused action. Never fall through to a
different object. Do not add a second nearest-object search in input code,
a private prompt overlay or a new key handler that bypasses focus. Preserve
the target through delayed physics ticks and animations. Network actions
still require authoritative validation.

Test two competing targets, the reach boundary, loss of sight, stale input
and hidden prompts. Include an in-game check with the feature enabled and
disabled. See [native HUD switches](native/README.md).

## Choosing an approach

Start with the outcome the owner wants. Treat a suggested technique as a
starting point unless the owner explicitly requires it. If you see a better
way, bring it up even if the owner has never mentioned the technology.

For an open problem, look beyond the existing implementation. When useful,
check how others solve it in papers, documentation or open source code.
Compare the strongest alternative with what we have on the same task.
For a routine fix, go straight to the fix.

When a small, reversible experiment can settle the question, run it within
the rules below. For example, if distant buildings look blank, check which
window details survive at that distance before adding more geometry.
Explain what you learned in plain language, recommend an approach, and
name its main cost and what evidence would change your mind.

If a rule blocks a promising idea, explain why and propose the narrowest
change that would let us try it. You can research and recommend an option
before asking for [approval](#stop-and-ask). Get approval before taking
the listed action.

Keep findings in the response or pull request. Write, verify or revise a
plan, audit or status log only when the owner asks for that document.

## Build and test

All Cargo commands run from `native/`. See
[native/README.md](native/README.md) for requirements, switches and
environment variables.

```sh
cargo build --release
cargo test --release -p <crate> <filter> # the tests your change affects, each run under a minute
./target/release/eo-app --bench --check-max
```

For matched vegetation captures, start with the [saved camera poses](native/tools/critic/cards/veg-cards.shots.json)
and the [capture commands](native/tools/critic/README.md#a-round).

### Iterate in the live game, launch only to prove

Each eo-app launch loads the world, waits in the shared `run-eo.sh` queue
and competes with other sessions. While you work, use the one shared live
game over the earth-performance MCP
([guide](native/tools/earth_perf/README.md)) instead of a launch per edit:

- Use the running game if `earth_status` answers. Never start a second one.
  From `native/`, `tools/one_engine.sh status` shows the shared checkout,
  worktrees, rejected edits and measurements. If the engine is offline and
  you need it, run `tools/one_engine.sh` once (`--hidden` for offscreen).
- Read `earth_status.health` on that first call. Check the adapter checkout,
  blocked edits, renderer warnings and measured regressions. For a slowdown
  use `earth_health` or `tools/one_engine.sh health` from the primary checkout.
  A shared file is a coordination hint. Only a failed merge proves a conflict.
  When a full comparison is unavailable, `earth_profile` can measure a live
  branch's reversible shader edits or a feature toggle. Reuse the existing
  result first and report its scope and noise.
- Before editing, run `tools/one_engine.sh session` from your worktree's
  `native/`. Compare your base with the verified commit and managed pin.
  An offline report names the last accepted inputs. For a combined review
  use [session selection](native/tools/earth_perf/README.md#review-and-promote-a-verified-commit).
  Include the base, candidate, applied revision, blocked files, checks and
  next action in the handoff. Keep release proof on clean commits.
- Edit in your own worktree. The shared engine automatically merges compatible
  saves and benchmarks each worktree and the combination. Check
  `earth_sync_status` or the status command for skipped files and conflicts.
  Leave the managed checkout to the watcher. See the
  [sync guide](native/tools/earth_perf/README.md#automatic-worktree-sync).
- A Rust layout change can restart the shared game automatically. During
  `restarting`, let the supervisor restore the scene. When it returns,
  refresh the scene revision and any private preview generations.
- Shaders listed in `earth_features` under `hot_reload.shaders`, GLBs and
  4K maps: `earth_watch` them from your worktree, save, read
  `earth_preview_status`, then look with `earth_preview_frame`. No build,
  no launch.
- Hour, weather, lights and listed switches: `earth_apply`, then
  `earth_frame`. Matched poses: `earth_save` / `earth_restore` a checkpoint.
- Cost while you work: `earth_benchmark_shader`, `_asset`, `_compare`
  (pin the old version first). These are preview estimates.
- Take several poses or switch settings in one `--shots` launch, not one
  launch each.

Previews use compact agent shading and omit water, ray tracing and
temporal history. Rust changes, GPU interfaces and shaders outside the
reported list need a normal build. So the final proof is still the
matched `--shots` capture in the play look and the bench this change's
[proof size](#proof-sizes) asks for: one launch per side at the end,
not one per edit.

### Long runs: start, stop, read the verdict

A test suite, a bench or a capture round can take from minutes to half an
hour, and several sessions share one computer. Start a long run so that you
are told when it exits (in Claude Code, a background command), then do other
work or end the turn. Do not poll it with `sleep`, `until`, `tail`, `ps`,
queue or lock checks: every turn re-reads the whole conversation, about 230k
tokens a turn here, and from 2026-12-06 to 12-08 one turn in six across all
sessions went to checking on a run. Read a run's verdict, not its log:

```sh
# From the repository root, check test registration without running the suite.
python3 scripts/test-changed.py --check-listed

# Run a focused test and save its log.
cd native
python3 tools/cargo_test_summary.py --log target/placement.log -- cargo test --release -p eo-assets placement_matches_the_js_registry
```

Open the full log only to debug a failure the summary names.

Benches never draw two at once, but they need not wait for each other: a
run wrapper that sets `EO_GPU_GATE` gives eo-app turns on the GPU a bench
path at a time, so benches started together load together and take turns
(native/README.md, after the Bench table).

A pull request from a branch in this repository gets its frame cost from
the local bench bot ([native/README.md](native/README.md#the-bench-bot)):
it benches each new head that changes `native/` against main and posts the
table in one comment on the pull request, edited in place. Read the comment
when available. Do not repeat the bot's run or wait for it. Large changes
still require the local checks below.

Most crates set `autotests = false` and build one test binary from
`tests/integration.rs`: a new file in `tests/` runs only once it is listed
there as `mod <name>;`. `python3 scripts/test-changed.py --check-listed`
names any file that is not (every `test-changed.py` run checks this first).

From the repository root, check guide links, npm commands and crate ownership
with Python 3, Git and Cargo. The asset check uses Node.js.

```sh
python3 scripts/verify/check-guides.py
npm run verify:asset-lock                # nothing binary tracked under artifacts/, nothing drifted
```

Tests that fail today are open defects: on the Mac they are listed in
[native/README.md](native/README.md#known-failing-tests), and on the CI
runner in `scripts/ci/test-expectations.txt`. Do not loosen them; a fix
makes them pass.

### What a test protects

Prefer tests that would still pass after a correct rewrite. Check what
the player sees or what another component relies on. For example, test
the direction of water flow on both tides. Checking the spelling of a
shader expression can miss a reversed current and reject a valid refactor.

When a test blocks an alternative, identify the regression it guards
against. If it checks an implementation detail, show how a proposed
replacement catches the regression and accepts equivalent implementations.
Keep the original check in place while doing so. The
[approval rule](#stop-and-ask) still applies to failing tests and gates.

### Tests in CI

The Tests workflow (`.github/workflows/tests.yml`) runs the tests that need
no GPU on GitHub's Linux runners (4 cores, 16 GB, no GPU, no `external/`
folder):

- Each pull request runs `Fast check` on the proposed merge, with a ten-minute
  timeout. It checks test registration, generated tables and their baselines,
  runs the Python checks, type-checks every Rust target in release mode
  (`cargo +stable check --workspace --all-targets --release --locked` in
  `native/`) and verifies the target branch has not moved. This is the
  required check for `main`. It compiles test code without running Rust tests.
- Nightly on `main` and by hand (`gh workflow run tests.yml --ref <branch>`),
  six jobs run the full suite. Each city-scale test runs in its own process.
  For a shorter run of selected crates, add `-f crates="eo-props eo-app"`.
  Use `python3 scripts/test-changed.py --base origin/main --list` to identify
  affected crates and their dependents.
- A push to `main` changing Cargo manifests, the lockfile or the test
  workflow refreshes the dependency cache for test runs.
- Request Windows, macOS and Linux archives with
  `gh workflow run release.yml --ref <branch>`. Only a pushed `v*` tag
  publishes a release.

`scripts/ci/run-tests.py` shares the tests out between the jobs by
`scripts/ci/test-times.tsv` and checks every result against
`scripts/ci/test-expectations.txt`:

- A test with no line must pass; a new failure fails the run.
- `fails` records an open defect that fails on main, `needs-gpu` a test
  that fails for want of a GPU adapter (its message must name the
  adapter), `flaky` a test that passes when it runs again alone,
  `timing` a test whose time limit the shared runner misses on some runs
  (it may pass, or fail with that limit's message, written after the test
  name; local runs still hold it to the limit), and `gpu-bench` a binary
  CI does not run (eo-app's `frame_budget` and `occlusion_check`).
  `threads` sets a binary's test threads.
- A recorded test that passes fails the run until its line is deleted
  (`flaky` and `timing` tests excepted); so does a line whose test is gone.
- A `fails`, `flaky` or `timing` line loosens a test: ask the owner first
  (Stop and ask). A `needs-gpu` line for a test that needs an adapter does
  not.

The `Tests` check gives the verdict for nightly and manual runs. The run's summary page
lists each job's binaries with their time and peak memory, the slowest tests
with the memory they used, and every failure; each job's report is kept
with the run. When the jobs stop ending together, rewrite the times from a
full run's reports (`python3 scripts/ci/run-tests.py --times <report
folders>`).

When a change reaches code covered by city-scale tests (streets,
structures, collision, the city build), run them on the branch before merging
(`gh workflow run tests.yml --ref <branch>`), or read the next nightly run
after it, and fix or revert what it finds.

| Where | What runs |
| --- | --- |
| CI, every pull request | Fast check on the proposed merge, including all Rust targets and the Python checks |
| CI, nightly on main and by hand | Every test that needs no GPU |
| Locally, on a GPU | The `needs-gpu` tests; GPU tests that return early and pass when there is no adapter (native/README.md, Tests in CI); the Metal shader translation checks, built on macOS only; eo-app's `frame_budget` and `occlusion_check`; `eo-app --bench` and captures |
| Locally, with `external/` | Tests that skip without an optional set |

So the shared Mac does not run whole suites to check a change: run the
tests the change can affect with name filters
(`cargo test --release -p <crate> <filter>`), each run under a minute, name
them in the completion report, and use a manual run for broader coverage
before the nightly run. A change to GPU code still runs its GPU tests locally, the
same way.

### Proof sizes

For questions and design comparisons with no repository changes, report
the evidence and uncertainties directly. For a local experiment, run the
checks needed to answer the question and label the result provisional.
Any change kept in the repository needs the applicable checks below.

Proof is sized to the change. Pick the size from what the diff touches,
before running anything, and name it in the completion report's `Assumption`
line with the reason. In doubt, or when a change grows while it is made, take
the larger size.

| Size | The change | Proof |
| --- | --- | --- |
| Small | Only adds, moves or removes things the game already draws, at one site or block: a tree, a prop, a sign, a parked car, a data row. It uses code and assets that already exist: the diff has no shader (`.wgsl`), no new or changed asset, no new switch, and changes no default, no quality tier and no code that runs every frame | `cargo build --release`; the tests that cover the code or data touched, run by filter (`cargo test --release -p <crate> <filter>`); if it is visible, one capture of the place in the look the player sees (`eo-app --shots`, one pose, `--play-look`), looked at. No bench and no "before" capture |
| Medium | Any change that is neither small nor large. A visible one sits behind its own `--no-<feature>` switch, and off restores the previous output | Every row of the matrix that applies, but the session runs no `--bench` of its own: the frame cost is read from the bench bot's comment on the pull request. A visible change shows two matched captures, its switch on and off |
| Large | The renderer's shared shaders or a pass; streaming, culling, levels of detail, draw counts or distances; a quality tier; a default that changes; any change made for frame time | Every row of the matrix that applies, benches included |

- A small change's capture shows that the thing is there, in the right place
  and at the right size. It is not before/after evidence, and no claim that
  the look improved rests on it ([Quality claims](#quality-claims)).
- Size changes how much is run, never what must be true. The rules on
  real-world reference, [street standards](#california-street-standards),
  [provenance](#data-and-provenance) and [kill switches](#kill-switches)
  hold at every size, and so do `git diff --check` and
  `npm run verify:asset-lock` where they apply.
- The bench bot benches each pushed head of a pull request from this
  repository against main and posts the cost per bench path in one comment.
  If the comment has yet to arrive, report the cost as pending on the pull
  request. A medium change is merged only once that comment is there.
  Where no bot runs (a fork, the bot paused), bench the paths the change can
  affect once (`eo-app --bench --segments ...`) before the merge.
- A change that sits behind a switch the standard runs leave off (`--subway`,
  an opt-in feature) names it on a `bench-args: --switch` line in the pull
  request's body, so the bot benches both sides with it.
- If the bot's table shows a path over the budget, or a cost beyond its
  noise, the change is large from then on, whatever it touches.

### Verification matrix

Run every row that applies at the change's [proof size](#proof-sizes), plus
any test for a contract the patch can affect, plus `git diff --check`. A
command needed by several rows runs once for the same code and inputs. The
nightly run covers the Rust suites ([Tests in CI](#tests-in-ci)). Locally,
run the affected tests of those crates by filter, and the GPU tests,
benches and captures the rows name.

| Change | Required checks |
| --- | --- |
| Any Rust code | `cargo build --release`; `cargo test --release -p <crate>` for each crate touched and each crate that depends on it |
| A loader or data file in `public/data/sf/` | `cargo test --release -p eo-data`, and the tests of the crates that read it |
| Buildings, kit, facades | `cargo test --release -p eo-kit -p eo-assets -p eo-render` |
| Streets, kerbs, crossings, paint, building floors | `cargo test --release -p eo-street -p eo-streetscape -p eo-data -p eo-render`; the street-standards rule below |
| Signals, signs, props, parking | `cargo test --release -p eo-props`; the street-standards rule below |
| Traffic or pedestrians | `cargo test --release -p eo-sim -p eo-agents` |
| Player, collision, vehicle | `cargo test --release -p eo-player` |
| Network | `cargo test --release -p eo-net -p eo-server` |
| Sound | `cargo test --release -p eo-audio` |
| Renderer, materials, a pass, streaming | `cargo test --release -p eo-render -p eo-app`; `eo-app --bench --check-max`; two matched captures (below) for anything visible |
| A lamp, an emission, exposure, fog, water, the temporal resolve or an environment picture | `python3 scripts/verify/look-check.py` `night`, `flash` and `dark` on captures of its places ([light rule](Docs/LIGHT-SOURCES.md)) |
| Anything that can cost frame time | The cost per bench path from `python3 tools/bench_ab.py run` (with and without the change, two rounds; no idle machine needed), and `eo-app --bench --check-max` |
| A quality tier, or a feature switch a tier sets | `cargo test --release -p eo-app -p eo-ui`; `eo-app --bench --check-max --quality <tier>` for each tier that changes, against that tier's budget (native/README.md, Quality tiers), and for `hyper` also with `--structures --tunnels`; the default (`medium`) must not change |
| Menus, settings, HUD | `cargo test --release -p eo-ui -p eo-app`; `eo-app --capture-ui <screen>` before and after, looked at; `eo-app --ui-bench` (menus 1.0 ms) |
| Anything under `artifacts/` or `public/assets/` | `npm run verify:asset-lock`; the crate tests that load the asset |
| Docs or rules only | Run `python3 scripts/verify/check-guides.py` from the root, links and paths reviewed (`git ls-files`), the Markdown diff read, `git diff --check` |

A result of "N passed / 0 failed" means the tests ran and their checks held.
It is not evidence about how a frame looks.

## Commits

- One subsystem per commit. The message follows the history's shape,
  `type(scope): summary`, for example `feat(render): ...`,
  `fix(street): ...`, `docs(native): ...`, `perf(kit): ...`.
- `git diff --check` is clean. Keep each file's existing line endings.
- Stage only the files your change owns. Never stage local scratch (`tmp/`,
  `.qa*`, `*.local.md`, `benchmark-local/`), build output
  (`native/target/`, `native/cache/`, `native/bench-out/`) or any binary
  under `artifacts/`.
- Push to the current branch. Never force-push and never rewrite shared
  history.

## Data and provenance

- Every data file and every shipped asset traces to a recorded source with
  its licence, attribution and SHA-256. Data files carry a `*.NOTICE.txt`;
  assets carry a provenance file beside them. Follow
  [Docs/CITY_DATA_PIPELINE.md](Docs/CITY_DATA_PIPELINE.md) for new sources.
- Provenance manifests stay accurate. Regenerate them with the asset's build
  or manifest script; never hand-edit a digest. Shipped models are
  hash-verified at load, so a stale digest makes the program refuse the
  file.
- Keep required licences, attribution and provenance visible where they are
  required, and update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) when
  third-party material is added or removed. Do not copy third-party assets
  whose terms forbid redistribution; do not hide an asset's origin.
- Do not use Google Maps, Google Earth, Street View or their imagery as a
  data source.

### The asset store

- Pipeline source binaries (Blender scenes, vehicle sources, texture
  plates) live in an off-repository object store. Keep the lock, source
  scripts and provenance in Git. `npm run assets:pull <substring>` restores what a
  task needs; a clone with nothing pulled is a valid state. See
  [Docs/ASSET-STORE.md](Docs/ASSET-STORE.md).
- Never stage a `.glb`, `.blend`, `.fbx` or texture plate under
  `artifacts/`. `npm run verify:asset-lock` rejects tracked source binaries
  and drifted files.
- Optional runtime content too large for Git (people, motions, scanned
  surfaces, sound, sign art, far-shore terrain) is pinned by a manifest in
  `native/assets/` or `native/eo-props/data/` and downloaded from its
  source by `python3 scripts/setup-assets.py` into the git-ignored
  `external/<set>/` at the repository root. Never commit anything under
  `external/`. The game finds that folder from the repository root
  (`eo_data::external`); a set's environment variable names another folder
  instead. Never hard-code an absolute path.
- Vehicle bodies may be hand-built in Blender, start from a text- or
  image-to-3D generator (Tripo), or use external assets (owner, 2026-12-25),
  as long as the use is legal: the licence or the service's terms allow
  redistribution in this repository, the asset's provenance file records
  source and licence, generated models keep the service's AI label and
  no-training condition, and no real maker's or agency's name or badge ships.

### Registering cars

Every imported car must pass the engine's vehicle registration check. Use
`eo-agents/src/automotive.rs` under `native/` for shared roles and presets.
Assign a role to every visible or moving mesh primitive at every detail level.
Bake vehicle PBR textures at 4096 × 4096. Check mirror sightlines from the
driver seat, separate glazing from trim, and build transparent light covers
and reflector surfaces separately from the emissive meshes.
Preserve the car's texture maps and authored pigment. Reuse existing roles
before adding a tested, explicit mapping for a new finish. Never hide an
unresolved part under an unrelated role or a blanket fallback.

For a Blender workshop export, follow [the vehicle workflow](native/README.md#vehicle-registration).
Run the engine check on the actual GLB before publishing it. Fix every
unassigned material, incompatible preset or invalid rig and repeat the check.
Use the shared hinges, wheel pivots, lamp channels and vehicle physics.
Verify the intended car loaded in the game, exercise the controls and lights,
and inspect the cabin and exterior. Report coverage, failures and any
untested functions. A fallback vehicle does not count as a successful import.

## Materials, UVs, shader tags and 4K textures

*Applies only when authoring, editing, or importing 3D assets, Blender/GLB
models, textures, or world geometry/materials (skip for non-asset tasks).*

Building walls, bridges (Golden Gate Bridge, Bay Bridge, and any future
bridges), landmarks, parks/open-space structures, hero props, and streets must
use at least **4K (4096x4096)** scanned or baked PBR textures (albedo, OpenGL
`+Y` tangent normal, and ORM `[R=AO, G=roughness, B=metalness]`) via the shared
CC0 / 4K hero pipelines (`eo_assets::cc0`, `eo_render::cc0`, `HeroPbrAsset`,
`uv4k`), routed through the engine's **global shaders** (`draw.wgsl` +
`cc0.wgsl` + `look_light.wgsl`, `props_draw.wgsl` + `look_light.wgsl`,
`agents_draw.wgsl` + `look_light.wgsl`) rather than ad-hoc custom shaders or
untagged flat materials. `--no-cc0-4k` / `--cc0-res 2048` restores 2048 px for
A/B timing and visual comparisons.

Whenever adding or editing any 3D asset, building, bridge, park/plaza feature,
landmark, prop, or street:

- **UV0 & smooth shading**: always unwrap finite, non-degenerate `TEXCOORD_0`
  UVs and export smooth unit vertex `NORMAL` attributes (auto-smooth / weighted
  normals + bevels) so meshes shade smoothly and sample PBR textures cleanly.
- **Glass tagging (`F_GLASS`)**: always tag glazing so `look_light.wgsl`
  applies Fresnel clearcoat and glass reflections — use kit glass names
  (`glass-clear`, `glass-low-iron`, `glass-storefront`, etc.), a semantic
  `:glass` / `:clear-glass` / `:frosted-glass` / `:emissive-glass` /
  `:glass-block` suffix, `Material::draw = Some("glass-pane")` on landmarks, or
  `VehicleGlass` / `VehicleGlassTint` on vehicles.
- **Metallic tagging & roughness calibration**: tag bare metals with
  `:metallic` / `:metal` / `:bare-metal` / `:chrome` / `:stainless` / `:brass`
  (or kit `anodized-aluminium`, `standing-seam-metal`, `corrugated-metal`,
  `brushed-stainless`, `diamond-plate`) with `metallicFactor` `0.85–1.0` (`1.0`
  when driven by an ORM texture), painted metals with `:painted-metal` /
  `painted-steel*` / `enamel-metal`, and dielectrics at `metallicFactor = 0.0`.
  Calibrate roughness (`roughnessFactor` and ORM green channel) to physical
  ranges (clear glass `0.04–0.14`, bare metal `0.15–0.45`, painted metal
  `0.35–0.55`, matte stone/brick/stucco/wood/asphalt `0.65–0.95`).
- **Reuse and tag into existing shared 4K materials first**:
  - **Buildings and architectural parts** (Blender GLBs, `eo-kit`,
    `eo-landmarks::Structure`): kit material names from
    `native/eo-assets/data/kit-material-specs.json` (`<kit-name>`,
    `<kit-name>@rrggbb`, or `Structure::kit = Some("<kit-name>*<scale>~<contrast>")`)
    so `eo_render::cc0::kit_class()` routes the surface through the shared 4K
    BC7/BC5 CC0 pipeline automatically.
  - **Streets, sidewalks, plazas, park paths, and bridge decks**: reuse
    `materials.street()` (`Structure::footway = true`,
    `StructureClass::DeckSurface`, or `eo-street` surface classes).
  - **Bridges, landmarks, GLBs, street props, and custom structures**
    (`eo-assets::material_tags`, `eo-render::cc0`, `eo-render::props_lib`):
    tag every material once with `<part>:<substrate>[:<wear>][@rrggbb]`
    (substrates: `:painted-metal`, `:cast-iron`, `:rusted-metal` / `:corten`,
    `:bronze` / `:brass` / `:copper`, `:bare-metal` / `:metal` / `:metallic` /
    `:stainless` / `:chrome` / `:aluminum`, `:wood`, `:concrete`, `:stone`,
    `:granite`, `:brick`, `:stucco`, `:plaster`, `:fabric`, `:rubber`,
    `:plastic`, `:soil`, `:plaza`, `:sand`, `:planting`, `:park`, `:asphalt`;
    optional wear: `:clean` / `:new`, default outdoor, `:aged` / `:weathered`,
    `:rusty` / `:heavy`) so the engine automatically binds the matching 4K CC0
    scanned PBR set / triplanar detail slot and substrate-accurate aging,
    rust/verdigris patina, and weathered roughness under `--tag-materials`
    without per-asset texture rework ([Docs/ASSET-PBR-UV-SHADERS.md](Docs/ASSET-PBR-UV-SHADERS.md)).
  - **Grass, lawns, parks, medians, verges, and residential yards**: always
    route every grass/turf surface through the shared `--clump-sward` 4K PBR
    (`public/assets/ground/clump-sward/{lush,worn,mulch}`) and `lawn_blades`
    3D multi-species pipeline (on by default in `--play` and `--play-look`;
    `--no-clump-sward` kill switch, off on default `medium`). Use standard
    park/open-ground terrain (`draw.wgsl::cs_apply_ground` + `lawn_blades`),
    `yards.wgsl` class `1` for rear yards, `front_yard::Finish::Lawn` for
    residential front yards, or a `:grass` / `:park` tag suffix in
    `CITY_GENERAL` so `cc0.wgsl::cc0_clump_sward_apply()` shades it with the
    same 4K patchy California turf PBR automatically. Never author flat
    untagged green grass meshes or ad-hoc custom grass shaders.
  - **New CC0 sets**: only introduce a new material set when no existing shared
    material fits. Fetch at 4K (or higher) under `CC0-1.0` through
    `native/tools/fetch-cc0.mjs` / `native/tools/fetch_cc0.py` with provenance
    and digests recorded in `native/assets/cc0-manifest.json`.
- **Natural, calibrated albedos (avoid blunt/flat color)**: author linear
  dielectric albedos within measured physical reflectance ranges (`0.03–0.85`
  linear — never dead chalk whites `> 0.85`, crushed blacks `< 0.03`, or raw
  oversaturated primaries) with realistic hue/value/roughness variation grounded
  in real-world reference photos (details in
  [Docs/ASSET-PBR-UV-SHADERS.md](Docs/ASSET-PBR-UV-SHADERS.md)).

## California street standards

Every street, sidewalk, kerb, curb ramp, marking, crossing, signal, sign,
curb colour, parking and traffic-rule value follows the California manuals
(CA MUTCD, California Vehicle Code, Caltrans Highway Design Manual and
Standard Plans, SF local standards) or the surveyed real street.

- The cited values are in
  `scripts/world-data/sources/california-street-standards.json`. Rust code
  reads them through `eo_data::standards::CaStandards` (`metric`,
  `metric_key`, `metric_range`) in `native/eo-data/src/standards.rs`. An
  entry with no verified value returns an error; it can never become a
  silent default.
- A literal street dimension or timing in code is a defect.
- A departure from the standard and the survey is a deviation. It is
  recorded in `CALIFORNIA_STREET_DEVIATIONS` in
  `native/eo-data/src/standards.rs` with the standard it departs from, the
  game value, the reason and its status, and is read only through
  `deviation()`, which refuses anything not approved by the owner.
- Changing a table entry needs a primary source (document, edition,
  section or page, URL).

### Real-world open references for 1:1 streets and sidewalks

Never build or edit streets, sidewalks, curbs, curb cuts/driveways, plaza
transitions, junctions, or paving/material layouts blindly from guesswork.
Every street and sidewalk change MUST be grounded in **real-world
open/public references** before designing or editing geometry or materials,
aiming for 1:1 physical accuracy:

- **Approved real-world reference sources:**
  - Municipal, state, and international engineering standards and standard
    plans (Caltrans Highway Design Manual and Standard Plans, CA MUTCD, SF
    Public Works Standard Plans and Better Streets Plan, HALS historic
    surveys, and bundled international rulebooks such as Tokyo, Amsterdam,
    and UN Vienna).
  - Open GIS, LiDAR, and municipal survey datasets (OpenStreetMap
    `surface`/`kerb`/`lanes`/`width` tags, DataSF PCI and street surveys,
    USGS/Copernicus DEM).
  - Open and public-domain photography (e.g., Wikimedia Commons and
    municipal/archive photos) used strictly as visual reference only.
- **Strictly prohibited sources and commits:** never use Google Maps,
  Google Earth, Street View or their imagery as a data source, and never
  commit third-party screenshots, video frames, or photographs.
- **Reference-grounded verification:** every visible street or sidewalk
  change requires matched before/after captures inspected explicitly against
  real-world reference traits (zero floating slabs, zero geometry overlaps,
  accurate curb-cut profiles, proportions, and materials) alongside the
  automated verification matrix checks.

Details: [Docs/CALIFORNIA-STREET-STANDARDS.md](Docs/CALIFORNIA-STREET-STANDARDS.md).

## Quality claims

- Do not claim a visual improvement from functional or integrity checks
  alone.
- Do not claim source correctness from a screenshot.
- Do not weaken a failing gate or test to make a candidate pass. Fix the
  behaviour, or record the rejection.
- Automated image statistics (edge density, histograms, perceptual hashes)
  are regression signals only. They cannot approve a quality bar.
- Before/after evidence means two matched captures: same camera, same time
  of day and weather, same switches and settings, same build profile, a
  fresh start on each side. One capture is a screenshot, not evidence.
- The visual gate's recorded verdict is **REJECT** for the AAA-level claim.
  Carry that fact in completion reports. Only a new blind review round
  following [Docs/VISUAL_QUALITY_GATE.md](Docs/VISUAL_QUALITY_GATE.md) may
  change it.
- Shared text uses neutral, original standards. Never name a commercial
  game, studio or publisher in code, docs, assets, commits or issues, and
  never commit third-party screenshots or video frames.

## Performance: the 10 ms frame

The whole frame (render-thread CPU and GPU) stays under 10 ms at 1920 x 1080;
work on other threads must also finish inside the frame period.
`eo-app --bench --check-max` must keep every bench path's median, p95 and
worst frame under the budget. The budget split is in
[native/README.md](native/README.md#performance-target).

A change that costs frame time says how much, per path, from
`native/` with `python3 tools/bench_ab.py run`: runs with and without it (its
`--no-<feature>` switch, or the base build), two rounds in A B B A order.
Other sessions' builds, tests and captures stretch the CPU side of a frame
by a millisecond or more, so a frame-total median or worst frame from a
shared machine is not a cost, and waiting for an idle machine is not
required. The tool reads what load leaves alone: the GPU frame as the sum of
each pass's serial share (`gpu_serial_ms`, the water, glass and sky passes
included) and the render thread's fastest CPU frame. Each path's noise is the
spread between runs of one side, and a delta inside it is "within noise".
Quote the tool's table. For example, from `native/` with a release build,
compare the same play look with lift interiors disabled and enabled.

```sh
python3 tools/bench_ab.py run --out bench-out/lifts --rounds 2 \
  --base "./target/release/eo-app --bench --play-look --no-lift-interior" \
  --new "./target/release/eo-app --bench --play-look --lift-interior"
```

An absolute claim that a path meets the budget
(`--check-max`) is still read on an idle machine, and says so.

## Start-up: build once, near the camera

The game is meant to cover the whole Earth, so nothing at launch may grow
with the size of the world. On 2026-12-08 a play-look launch spent about
five minutes rebuilding five stages for the whole city from scratch, with
no cache, wherever the camera stood: structures and their street joins
(173 s, 620 tiles), shop lights (61 s), hill outcrops (46 s), lawn blades
(14 s) and the street world (9 s). At that rate the Earth's land would take
years per launch, and every feature change paid it again.

- **Build once.** A stage that derives data (geometry, placements, lights,
  meshes) caches its output on disk under a key made from the contents of
  its inputs and a hash of its own source, as eo-kit does with
  `KIT_SOURCE_HASH` (its build.rs). A warm launch loads it. Changing one
  feature rebuilds only the stages that feature changes; never key a cache
  on the whole binary or commit.
- **Near the camera.** A stage builds and loads per tile, and a launch takes
  only the tiles around the camera; the rest stream in, and distant areas
  come from the baked coarse levels (HLOD, far shore). A launch's work grows
  with the view, not the world.
- **Say what it costs.** A change that adds or alters a stage states its
  cold and warm launch times from the `startup:` lines of the log, and gives
  its cache a `--no-<stage>-cache` switch that forces a rebuild.

## Rendering feature inheritance

The active graphics quality and play-look profile is the source of truth for
all world geometry, props, vehicles, characters, interiors and new content.
Use the shared renderer's surface/material, light, shadow, reflection,
indirect-light and post-processing contracts. A new draw path must participate
in the applicable enabled passes. Register geometry and its instance poses,
materials, interior volumes, probes and light sources with those systems.
A specialized shader may supply surface properties or local lighting inputs;
it must account for integration with the shared lighting and reflection passes.

Every new rendering feature has a named on/off control registered with the
engine's graphics options and switch registry. If it is safe to change with
the existing pipelines and resources, include it in the live flags controller
so the CLI, F2 panel and `earth_apply` use the same setting. If it requires a
pipeline or resource rebuild, expose its launch control in `earth_features`.
Existing quality profiles decide which applicable features start enabled.
Keep explicit kill switches authoritative and document hardware, scene and
material prerequisites.

Before accepting visual evidence, inspect `earth_features.rendering` and
`earth_status.rendering` for the configured options, shader specialization,
attached passes and the agent pipeline. A requested feature can be inactive
because its resources are missing, the device lacks support or the renderer
selected a compact fallback. Report those conditions and verify using the
full play renderer on the accepted scene revision. A compact or isolated
test frame can verify behavior and diagnose rendering, but cannot satisfy
the full play-look visual gate.

## Kill switches

Every visual feature has a command-line switch that turns it off
(`--no-<feature>`, listed in
[native/README.md](native/README.md#kill-switches)), so it can be measured
and compared with and without it, and disabled if it misbehaves.

- A new visual feature adds its own switch, and the switch restores the
  previous output.
- A new feature becomes the default only after matched captures and, where
  it changes the look, review under the visual gate.
- Real places are part of the map, not looks waiting on a review (owner,
  2026-12-08). A park, a station, a garage or anything else that stands at a
  surveyed place in the city is on in the play look once it is built from
  its references. It keeps its `--no-<feature>` switch, and its change
  states its frame cost per bench path. A cost over the budget is optimised
  (streamed, culled or simplified by distance); the place is never switched
  off to make room. A change to how a place looks (shading, grading, a new
  material treatment) still goes through the visual gate.
- Timing and visual comparisons are made by toggling the switch on the same
  build.

## Stop and ask

These need the owner's explicit approval; finish the permitted work, then
name the action, the rule and the decision needed:

- Weakening, skipping, deleting or loosening a failing test, gate or
  threshold.
- A street, sidewalk, marking, signal, sign, parking or traffic-rule value
  that departs from the standards table and the survey, or a change to a
  table entry without a primary source.
- Adding a dependency crate, or changing `.gitignore` rules that guard
  local or reference material.
- Modifying a shipped model or data file outside its deterministic build or
  manifest script.
- Adding a second renderer, window, main loop or simulation clock.
- Force-pushing, rewriting history, or staging someone else's changes.
- A change whose only justification is that a screenshot looks better.

## Completion report

Every non-trivial handoff uses:

```text
Assumption:
Changed:
Verified:
Remaining risk:
```

`Changed` lists files, not intentions. `Verified` names the exact commands
run and the paths of any captures or reports they produced. `Remaining risk`
names what was not run and why, including the visual gate's REJECT verdict
when the change is visible.
