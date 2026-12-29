# Resident life source handoff

This directory keeps the native NPC work available for a future integration. It sits outside the active Cargo workspace. Checking it out leaves the game's build, assets, startup settings, saves, services and resident behavior unchanged.

## Reproduce the source

Run these commands from the repository root with Git and Python 3.10 or newer. On Windows, `py -3` can replace `python3`. No game, model server, GPU or optional art is needed for these checks.

```sh
python3 -B sandbox/resident-life/prepare.py
python3 -B sandbox/resident-life/test_prepare.py
```

The first command checks the new modules, patches and their target paths. The second tests the verifier with temporary files. The [inventory](inventory.json) lists the SHA-256 of each resulting file and the expected original bytes for edits.

The source depends on the public [NPC transfer revision](https://github.com/duolahypercho/earthonline/commit/83a244a607320fe98812d20a65ec43d4b9434c4a). It contains prerequisites that were absent from main when the handoff was prepared. Use a full clone containing that commit and its blobs. If necessary, retrieve the pinned revision first.

```sh
git fetch --no-tags origin 83a244a607320fe98812d20a65ec43d4b9434c4a
```

Choose a **new, short path outside any Git checkout** with at least 3 GB free for source. Builds need additional space. The following example assumes the parent of the repository is outside all worktrees.

```sh
python3 -B sandbox/resident-life/prepare.py --output ../resident-lab
python3 -B sandbox/resident-life/prepare.py --verify ../resident-lab
```

Preparation streams the tracked source from local Git into the new directory. It checks all original file hashes, copies new modules and applies the adapters there. It never checks out a branch, modifies the game tree or launches a process from the exported code. An interrupted export can leave a partial folder. Inspect it and use a fresh destination to retry. Verification covers the 451 handoff targets, excluding unrelated files in the export.

The [source tree](source/native) holds 332 complete new files. The [adapters](edits) contain the changes to 119 existing files, grouped by subsystem. Their line numbers refer to the pinned revision. Use the verifier to reconstruct those parent modules before editing them. Applying these patches directly to a different game revision could place code in the wrong locations.

## Find the relevant systems

| Question | Starting point |
| --- | --- |
| Who may enter a building, use a room, sit or pick up a particular object? | [Property registry](source/native/eo-sim/src/property.rs), [assignments](source/native/eo-sim/src/life/property_assignment.rs), [live access](source/native/eo-sim/src/life/property_access.rs) |
| How do residents remember events and change their plans? | [Archive](source/native/eo-sim/src/life/planner/outing/store/archive.rs), [daily needs](source/native/eo-sim/src/life/daily.rs), [encounters](source/native/eo-sim/src/life/planner/outing/gathering/encounter_memory.rs) |
| Which decisions can wait for a local model? | [Asynchronous proposals](source/native/eo-sim/src/world_mind/spatial.rs), [time and availability checks](source/native/eo-sim/src/spatial/deliberation.rs), [errands](source/native/eo-sim/src/life/planner/outing/errands.rs) |
| How is a goal resolved at walking speed? | [Navigation](source/native/eo-sim/src/spatial.rs), [visibility](source/native/eo-sim/src/spatial/perception.rs), [measured visits](source/native/eo-sim/src/life/spatial_visit.rs), [road traffic](source/native/eo-sim/src/life/spatial_visit/traffic.rs) |
| How does a walker acknowledge someone who yields? | [Passage courtesy](source/native/eo-sim/src/spatial/courtesy.rs), [dialogue integration](edits/eo-sim.patch) |
| What makes a chair rest different from buying lunch? | [Rest](source/native/eo-sim/src/life/spatial_visit/rest.rs), [service and payment](source/native/eo-sim/src/life/table_orders.rs), [tests](source/native/eo-sim/src/life/table_orders/tests/spatial.rs) |
| How are poses and contacts checked? | [Chair support](source/native/eo-agents/src/pose_pool/chair_support.rs), [cup support](source/native/eo-agents/src/pose_pool/cup_support.rs), [fitted cast](source/native/tools/README_NPC_RESIDENTS.md), [agent changes](edits/eo-agents.patch) |
| What makes a trip eligible for a bike or car? | [Travel choice](source/native/eo-sim/src/life/travel_choice.rs), [cycle](source/native/eo-sim/src/life/cycle.rs), [driving](source/native/eo-sim/src/life/resident_drive.rs) |

The simulation checks the local scene and handles steering, sight lines, balance, immediate reactions and contact. A resident can remember a place without currently seeing it. A slower model may propose an intention or a considered reply. Time limits, access, commitments and listener identity still apply when the answer arrives. A model answer alone cannot grant a seat, pay for an item, move a body or open a door.

## Exercise the isolated copy

After preparing the example path above, use the exported workspace for tests. The commands below run CPU tests. A cold Cargo install needs its usual registry dependencies. Add `--offline` to use a populated Cargo cache.

```sh
cd ../resident-lab/native
cargo test --release --locked -p eo-sim --lib -- spatial:: life::spatial_visit life::table_orders::tests::spatial property:: --test-threads=1
cargo test --release --locked -p eo-app --bin eo-app -- property_survey property_chairs site_binding site_probe --test-threads=1
python3 -B -m unittest discover -s tools/tests -p test_npc_voice_context.py
```

For property authoring, build the [headless verifier](source/native/eo-app/examples/property_tags.rs) with `cargo build --release --locked -p eo-app --example property_tags`. Supply an actual roster with map, world, seed, household and resident identities. The verifier's `inventory`, `validate` and `trace` operations work with [Property Studio](source/native/tools/property-studio). A policy grant does not establish physical access. The live room, entrance, object identity, permitted action and reachable stance must still agree. An untagged address supplies no evidence of a resident's home or workplace.

The optional [installed map check](source/native/eo-app/src/agents/tests/site_scan.rs) needs the original street, kit and furnishing inputs. It uses a fresh absolute `EO_SPATIAL_SCAN` directory. The [walk check](source/native/eo-app/src/agents/tests/site_walk.rs) accepts an explicit local pilot through `EO_SPATIAL_WALK`; its [rest check](source/native/eo-app/src/agents/tests/site_walk/rest.rs) additionally uses `EO_SPATIAL_REST`. These are headless test inputs. A trial starting on measured public pavement cannot establish a completed commute from home or work.

### Optional installed San Francisco check

Run in the exported `native` directory with the matching local data. Point `EO_REPO_ROOT` at the data root and `EO_HOUSEHOLD_ITEMS_ROOT` at its original household meshes. Use a new absolute `EO_SPATIAL_SCAN` output directory each time. Set `EO_SPATIAL_STREET_PROPS=1` to include installed street objects and `EO_VERIFY_PROPERTY_WORKER=1` to exercise survey publication, withdrawal and stale inputs.

```sh
cargo test --release --locked -j 1 -p eo-app --bin eo-app -- installed_spatial_sources --ignored --nocapture --test-threads=1
```

The default scan records the property, roster, geometry and eligible chairs. Check `binding.json` and `streaming.json`. An observed chair may still be unreachable. A ready survey does not mean every seat is usable.

For a controlled walk, save this pilot as local JSON and set `EO_SPATIAL_WALK` to its absolute path. The pilot describes a starting condition and destination on the seed 4524 survey. The walker must find the entrance and route. A changed map, roster, floor or station can invalidate the trial.

```json
{
  "id": 8, "place": 10772, "building": "sf-building-259939099", "action": "Sit",
  "station": {"building":"sf-building-259939099","level":0,"room":"shop","object":"seat-1"},
  "start": [457.6934800171505,62.244526685355325,-1279.8124737924272],
  "yaw": -0.029496974271943532,
  "landing": [481.5768972877792,62.62835817918929,-1294.3967640897654],
  "face": [482.09643530394385,63.08835817918929,-1294.6203356661335],
  "radius": 0.34, "standing": 1.84, "step": 0.3, "extent": [-29,-31,29,14],
  "hold_open": false, "auto_close": true, "limit": 4800, "budget": 1024
}
```

With the pilot alone, compare the closed control and initially open approach in `live-walk.json`. To test a closed door and an unpaid rest instead, keep the pilot and point `EO_SPATIAL_REST` at a second local JSON file. For example, use the following fixed test input.

```json
{"resident":8,"place":10772,"seconds":180,"onward":14460,"source":"Explicit regression input, no model call"}
```

Inspect `rest-walk.json` for the door request, chair claim, seated timer, release and exit. The test supplies open business hours, a permitted chair and a sidewalk start. A success ends when the next walking goal is dispatched. It cannot establish a meal purchase, a complete trip to work, animated finger contact or a live model decision.

## Integration boundary

Keep experimental changes separate from the active simulation until a game integration owner has checked the current APIs and data. Start with one verified property and a reversible opt-in. Revalidate changed schedules, blocked exits, identity replacement, permissions, stale decisions and save restoration on the target map. Compare the complete walk, speech, full-body contact and interruption recovery in the native game. Run the repository's performance matrix and visual review before making quality claims. The existing [visual gate](../../Docs/VISUAL_QUALITY_GATE.md) remains **REJECT** for an AAA claim.

## Source and rights

See [source provenance](inventory.NOTICE.txt), the repository [license](../../LICENSE), [notice](../../NOTICE) and [third-party notices](../../THIRD_PARTY_NOTICES.md). Changes to the MetaHuman collection port retain their [separate terms](../../native/eo-agents/LICENSE.md) and [included agreement](../../native/eo-agents/LICENSES/UnrealEngine-5.9.txt). The package contains no licensed character or furnishing meshes, model weights, voice samples, generated inventories, player saves or recordings. Keep local inputs and their original provenance outside source control.
