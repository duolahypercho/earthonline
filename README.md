# Earth Online

Earth Online is an open-world city you can walk, drive and fly through,
built from open data. It starts with San Francisco: every street, building
footprint, hill and shoreline in the city comes from public sources such as
OpenStreetMap, DataSF and the U.S. Geological Survey, and the long-term aim
is to grow the same way to other places.

It is a desktop program written in Rust, with a GPU-driven renderer on
[wgpu](https://wgpu.rs). The city has procedurally planned buildings and
several hundred hand-built ones, streets laid out to the California street
standards, terrain and the bay, sky and weather, simulated traffic and
pedestrians, a walking and driving player, sound, and an online server.

## Status

Early and in active development. Many systems are first versions, content
is missing, and things change quickly. It is not a finished game. The
project keeps a strict visual-quality gate, and its recorded verdict is
currently REJECT; see [Docs/VISUAL_QUALITY_GATE.md](Docs/VISUAL_QUALITY_GATE.md).

## Download and play

Ready-to-run builds for Windows, macOS (Apple silicon) and Linux are on the
[Releases page](https://github.com/duolahypercho/earthonline/releases).
Unzip one and open `play.bat`, `play.command` or `play.sh`.
[Docs/PLAYING.md](Docs/PLAYING.md) covers the controls, the long first
start, and what to do when your computer blocks an unsigned program.

## Quick start

See [native requirements](native/README.md#requirements) for the Rust
toolchain, compiler, GPU and platform packages. Python 3 is needed only
for downloading optional assets.

```sh
git clone https://github.com/duolahypercho/earthonline.git earth-online
cd earth-online
python3 scripts/setup-assets.py            # optional, use --dry-run to preview
cd native
cargo run --release -p eo-app              # fly through the city
cargo run --release -p eo-app -- --play    # walk and drive
cargo run --release -p eo-app -- --ui      # with the title screen and HUD
```

The first start takes a while: models, building tiles and textures are
cooked into `native/cache/` (several gigabytes), and later starts read that
cache.

The game runs without the optional assets. Run `python3 scripts/setup-assets.py`
from the repository root after a manifest changes. It verifies files in
`external/` and skips those that already match. Keep that folder out of Git.
Use `python3 scripts/setup-assets.py --help` for the current sets, environment
overrides and vehicle playtest preset. Radio is opt-in.
See [optional assets](native/README.md#optional-assets) for their sources.

Visible human characters use privately installed, verified MetaHuman packs.
The optional asset setup installs reusable motion tracks. See the
[character installation guide](native/README.md#metahuman-characters).

The source binaries of the asset pipelines (Blender scenes and similar)
are in a separate optional store that the game never reads. If you work on
those pipelines, restore what you need with Node.js from the repository root. For example,
to fetch the sedan sources, run

```sh
npm run assets:pull -- project-sedan-v1
```

See [Docs/ASSET-STORE.md](Docs/ASSET-STORE.md).

## Repository layout

| Path | What |
| --- | --- |
| `native/` | The Cargo workspace: the game, its crates and tests ([native/README.md](native/README.md)) |
| `public/data/sf/` | The San Francisco data the game loads, each file with a `NOTICE` |
| `public/assets/` | Shipped models and textures, each with a provenance file |
| `external/` | Optional open assets and privately installed character packs. Git-ignored, never committed. |
| `artifacts/` | Provenance and the lock file of the off-repository asset store |
| `scripts/` | The optional-asset setup (`setup-assets.py`), asset-store, Blender building and vehicle tooling, and the street-standards table |
| `Docs/` | Data pipeline, street standards, asset store and quality-gate documents |

## Data sources and attribution

The city is built from open data. The main sources, with the attribution
they require:

- **OpenStreetMap**: © OpenStreetMap contributors, licensed under the
  [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
  Streets, building outlines, parks, car parks, piers and place names.
- **DataSF**, City and County of San Francisco:
  [PDDL 1.0](https://opendatacommons.org/licenses/pddl/1-0/). Building
  footprints and heights, the shoreline, storm drains, business locations
  and the assessor roll.
- **SF Planning**, San Francisco Land Use: CC0 1.0.
- **U.S. Geological Survey**, 3D Elevation Program: public domain. Ground
  elevation in the city and, optionally, the land around the bay.
- **NOAA NCEI CUDEM**: public domain. The seabed. Not for navigation.
- **ESA WorldCover 2021**: © ESA WorldCover project 2021 / Contains modified
  Copernicus Sentinel data (2021) processed by ESA WorldCover consortium,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Land cover.
- **USDA NAIP** aerial imagery: public domain. The roof-colour and
  vegetation tables are measured from it; no imagery is stored here.
- **California street standards**: California MUTCD, California Vehicle
  Code, Caltrans Highway Design Manual and Standard Plans, and San
  Francisco local standards, cited per value in
  `scripts/world-data/sources/california-street-standards.json`.

Every data file in `public/data/sf/` has a `*.NOTICE.txt` beside it with
its exact source, retrieval and digest. Third-party models, textures, fonts,
sounds, motion data and Rust crates are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No data provider endorses
Earth Online.

## Licence

Earth Online's independently authored code uses the
[Apache License, Version 2.0](LICENSE) (Apache-2.0). See [NOTICE](NOTICE)
for copyright attribution. You may use, copy, modify and redistribute the
code under the terms of that licence, including for commercial projects,
subject to its attribution, change-notice and trademark terms.

**Earth Online includes independently maintained adaptations of Unreal Engine’s Nanite, foliage assembly, Lumen, PCG shape grammar and MetaHuman code.**
The [Nanite renderer](native/eo-render/src/cluster_geometry/nanite_pages/),
[rigid vegetation assembly](native/eo-render/src/rigid_vegetation/assembly/)
and [Lumen renderer](native/eo-render/src/lumen/)
contain Rust and WGSL adaptations of Unreal Engine 5.9.0 licensed under the
[Unreal Engine EULA](native/eo-render/src/cluster_geometry/nanite_pages/LICENSE.txt).
The [renderer licence map](native/eo-render/LICENSE.md) identifies these components
and the Imath notice.
The [building grammar licence map](native/eo-kit/LICENSE.md) records the PCG
adaptation and its source provenance under the same Unreal Engine agreement.
The [agent licence map](native/eo-agents/LICENSE.md) records the MetaHuman
collection adaptation. Its materials are covered in the renderer licence map.
See the [source and modification record](THIRD_PARTY_NOTICES.md#unreal-engine-nanite).

Earlier versions of this repository were published under the MIT licence
and FSL-1.1-ALv2, and copies of those versions stay under their respective
terms.

Third-party work keeps its own terms, recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Two points matter before
you redistribute:

- **The map data is not under the code licence.** The OpenStreetMap-derived
  files in `public/data/sf/` are licensed under the ODbL 1.0, which is
  share-alike for derived databases: if you publish a modified version of
  that data, you must publish it under the ODbL too. The ODbL does not
  apply to your code.
- **Assets carry mixed licences** (CC0, MIT, CC BY and others), and a few
  are marked unconfirmed in the notices. Check an asset's provenance file
  before you reuse it on its own.

## Contributing

Contributions are welcome. Before you start:

- Read [AGENTS.md](AGENTS.md): the repository layout, how to build and test,
  the commit message shape (`type(scope): summary`), and the rules every
  change follows.
- Plans describe possible approaches. Alternatives are welcome. Explain
  which outcome you expect to improve and how you checked it.
- Keep each subsystem's changes reviewable and follow the
  [verification matrix](AGENTS.md#verification-matrix) for local and CI tests.
- New street, sidewalk, marking, signal, sign or parking values come from
  the California standards table or survey data, never a literal; see
  [Docs/CALIFORNIA-STREET-STANDARDS.md](Docs/CALIFORNIA-STREET-STANDARDS.md).
- New data or assets need a recorded source, licence and digest; see
  [Docs/CITY_DATA_PIPELINE.md](Docs/CITY_DATA_PIPELINE.md) and
  [Docs/ASSET-STORE.md](Docs/ASSET-STORE.md).
- Follow the [capture requirements](AGENTS.md#proof-sizes) for the size
  of the change and the [switch rules](AGENTS.md#kill-switches) for new
  visual features. Tests alone cannot establish a visual improvement.
- Keep the whole frame under 10 ms.
