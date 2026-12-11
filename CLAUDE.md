# CLAUDE.md

Rules for coding agents in this repository. The full guide is
[AGENTS.md](AGENTS.md): read it first. This file is a short summary; where
the two differ, AGENTS.md wins.

## Essentials

- **What to work on.** [NOW.md](NOW.md): at most five visible problems,
 each with its branch and the owner's test for done. Never load
 `Docs/EARTH-ENGINE-PLAN.md` whole (read one section by id), and never run
 plan, audit or status-log writing unless the owner asks for the document.
- **Layout.** The game is the Rust workspace in `native/`
  ([native/README.md](native/README.md)). City data is in `public/data/sf/`,
  shipped models and textures in `public/assets/`, asset provenance and the
  asset-store lock in `artifacts/`.
- **Build and test** from `native/`: `cargo build --release`, and the
  per-path cost from `python3 native/tools/bench_ab.py run` (no idle machine
  needed) for anything that can cost frame time. The Tests check on each
  pull request runs the GPU-free tests of the crates it changes and their
  dependents, against `scripts/ci/test-expectations.txt`; a nightly run on
  main runs all of them. Locally, run only the tests your change affects
  (`cargo test --release -p <crate> <filter>`, each run under a minute) and
  the GPU tests CI cannot run. See [AGENTS.md](AGENTS.md#tests-in-ci) and
  run the matching rows of the verification matrix.
- **Long runs.** Start tests, benches and captures in the background and
  end the turn: you are woken when they exit. Never poll them (`sleep`,
  `until`, `tail`, `ps`, queue checks); each turn re-reads the whole
  conversation. Read the verdict (`scripts/test-changed.py --summary`,
  `native/tools/bench_ab.py`), not the log. See
  [AGENTS.md](AGENTS.md#long-runs-start-stop-read-the-verdict).
- **Commits.** `type(scope): summary`, one subsystem per commit,
  `git diff --check` clean, only your own files staged, no local scratch or
  build output, no binary under `artifacts/`. Never force-push.
- **Provenance.** Every data file and asset has a recorded source, licence
  and digest. Regenerate manifests with their scripts; never hand-edit a
  digest. Only `artifacts/ASSETS.lock.json` and provenance are tracked under
  `artifacts/`; run `npm run verify:asset-lock` when anything there changes.
  See [Docs/ASSET-STORE.md](Docs/ASSET-STORE.md).
- **Street standards & 1:1 real-world references.** Never build streets or
  sidewalks blindly: ground every street, sidewalk, curb, driveway cut,
  plaza transition, junction, and paving change in real-world open/public
  references (Caltrans HDM/Standard Plans, CA MUTCD, SF Public Works
  Standard Plans & Better Streets Plan, HALS, international rulebooks,
  OpenStreetMap/DataSF/USGS open data, and open/public-domain reference
  photos) — never Google Maps, Google Earth, Street View, or committed
  third-party photos. Street, sidewalk, kerb, marking, crossing, signal,
  sign, curb colour, parking and traffic-rule values come from
  `scripts/world-data/sources/california-street-standards.json` through
  `native/eo-data/src/standards.rs`, or from survey data. No literals. A
  departure is a deviation the owner approves, recorded in
  `CALIFORNIA_STREET_DEVIATIONS`. Verify visible changes with matched
  before/after captures checked against real-world reference traits. See
  [Docs/CALIFORNIA-STREET-STANDARDS.md](Docs/CALIFORNIA-STREET-STANDARDS.md)
  and [AGENTS.md](AGENTS.md#real-world-open-references-for-11-streets-and-sidewalks).
- **Quality claims.** No visual claim from functional checks; before/after
  means two matched captures; never weaken a failing gate. The visual gate's
  recorded verdict is REJECT, and only a new blind review under
  [Docs/VISUAL_QUALITY_GATE.md](Docs/VISUAL_QUALITY_GATE.md) can change it.
- **Proof sizes.** How much of the matrix a change runs depends on its size;
  decide it first and name it in the report. Small (a tree, a prop, a data
  row at one site, with code and assets that already exist): build, the
  covering tests by filter, one `--play-look` capture; no bench, no "before"
  capture. Large (shared shaders, a pass, streaming, draw counts, a quality
  tier, a default): the full matrix. Medium (everything else): the matrix
  without a bench of your own; the frame cost comes from the bench bot's
  comment on the pull request, and you do not wait for it. In doubt, go
  larger. See [AGENTS.md](AGENTS.md#proof-sizes).
- **Frame budget.** The whole frame stays under 10 ms. State the cost of a
  change per bench path from `native/tools/bench_ab.py` (GPU serial sum and
  fastest CPU frame, beyond the noise the runs measure).
- **Start-up.** Never rebuild the whole world at launch: a derived stage
  caches its output under a hash of its inputs and its own source (like
  `KIT_SOURCE_HASH`), and builds per tile near the camera. State cold and
  warm launch times. See
  [AGENTS.md](AGENTS.md#start-up-build-once-near-the-camera).
- **Materials and 4K textures.** Building walls, bridges, landmarks,
  parks/open-space structures and streets use at least **4K (4096x4096)**
  scanned PBR textures through the shared CC0 pipeline (`--no-cc0-4k` /
  `--cc0-res 2048` restores 2048 px). Always reuse and tag into existing shared
  materials first (kit names in `native/eo-assets/data/kit-material-specs.json`,
  `materials.street()`, or standard `surface` kinds / `:steel`, `:concrete`,
  `:stone`, `:granite`, `:brick`, `:stucco`, `:wood`, `:plaza`, `:sand`,
  `:planting`, `:park`, `:asphalt` tags for `eo_render::cc0::structure_class_for()`);
  add a new 4K `CC0-1.0` set only when no existing material fits. See
  [AGENTS.md](AGENTS.md#materials-and-4k-textures).
- **Kill switches.** Every visual feature has a `--no-<feature>` switch that
  restores the previous output; a new feature adds one.
- **Real places are in the map.** A park, station, garage or other place
  that stands in the city is on in the play look once built from its
  references, keeps its `--no-` switch and states its frame cost; a cost
  over budget is optimised, never answered by switching the place off. Look
  changes on it still go through the visual gate. See
  [AGENTS.md](AGENTS.md#kill-switches).
- **Paths.** Optional assets live in the git-ignored `external/` folder,
  filled by `python3 scripts/setup-assets.py`; environment variables
  override it. Never hard-code an absolute path.
- **Neutral text.** Never name a commercial game, studio or publisher in any
  tracked file, commit or issue.
