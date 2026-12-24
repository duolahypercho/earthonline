# Off-repo asset store

`artifacts/tripo` and `artifacts/vehicles` hold pipeline
**source and intermediates**: text-to-3D output for street props, Blender
scenes, texture plates. The game never loads any of it. What ships is the
derived copy under `public/assets/`, which the native build reads and
hash-verifies against the provenance file beside each asset.

Those sources are nearly 2 GB across a few hundred files. Committing them
would cost that much permanent Git history for bytes no build or
runtime reads. The binaries live in an object store. Keep the source scripts,
provenance and `artifacts/ASSETS.lock.json` in Git.

This store is separate from the optional runtime content (people, motions,
scanned surfaces, sound, sign art, far-shore terrain), which
`scripts/setup-assets.py` downloads from its original source into the
git-ignored `external/` folder; see
[native/README.md](../native/README.md#optional-assets).

## Layout

The store is **content-addressed**: each blob is written once at
`<remote>/sha256/<hash>`. Re-running a push is cheap, and byte-identical files
collapse to one upload.

`artifacts/ASSETS.lock.json` records `{ path, sha256, bytes }` per file. It is
the source of truth: pull verifies every download against it and refuses a
mismatch, and push refuses to upload a file that has drifted from it.

## Setup

Any [rclone](https://rclone.org) remote works; this is deliberately not tied
to a Git host. Install rclone with your system's package manager or from its
website, then configure a remote. For example, a Cloudflare R2 bucket
(any S3-compatible store works the same way):

```bash
rclone config create r2 s3 provider=Cloudflare \
  access_key_id=<KEY> secret_access_key=<SECRET> \
  endpoint=https://<ACCOUNT_ID>.r2.cloudflarestorage.com
export EO_ASSET_REMOTE=r2:<your-bucket>
```

For a local disk or network share, point at a path:

```bash
export EO_ASSET_REMOTE=/path/to/earth-online-assets
```

Put `EO_ASSET_REMOTE` and any credentials in your shell profile. They are
machine-specific and must not be committed. The project does not publish a
public remote; ask the maintainers if you need access to the pipeline
sources.

## Use

Run from the repository root (Node.js):

```bash
npm run assets:pull          # restore every missing or drifted binary
npm run assets:pull tripo    # restore a subset by path substring
npm run assets:lock          # after adding/replacing sources, rebuild the lock (from disk: drops unpulled entries)
npm run assets:lock:merge    # the same on a partial checkout: re-hashes what is present, keeps unpulled entries
npm run assets:lock:merge -- --drop artifacts/tripo/old-set/   # also drop kept entries under a path prefix
npm run assets:push          # upload blobs the remote does not have
npm run verify:asset-lock    # gate: nothing binary tracked, nothing drifted
```

`--drop <prefix>` (repeatable) works with `--merge`: it removes the kept
lock entries whose path starts with the prefix, for sources deleted from the
project. Without `--merge` the lock is rebuilt from disk alone and every
unpulled entry is dropped anyway, so use `--merge` on a partial checkout.

A fresh clone with no assets pulled is a **valid state**: the verifier checks
that what is present matches the lock, not that everything is present. Pull
only what a given task needs.

## Rules

- Never `git add` a `.glb`, `.blend`, `.fbx` or texture plate under those two
  trees. `.gitignore` blocks the known cases and `verify:asset-lock` fails if
  one slips through another path.
- `.blend1` (Blender autosave) and `.pyc` are regenerable junk: ignored,
  never archived.
- Adding a source asset: use `npm run assets:lock:merge` to retain unpulled
  entries. Check the lock diff and run `npm run verify:asset-lock` before
  publishing blobs with `npm run assets:push` and committing the lock change.
- Provenance beside an asset stays accurate. Regenerate it with the asset's
  build script; never hand-edit a digest.

## Owner-only sets (never public)

Some built files may be used by the game but must never be published, in
the repository or in a release. Today that is the bulldog's ten ElevenLabs
sound clips (paw steps, landings, the ramp slide, claw scrapes): the
ElevenLabs Sound Effects terms forbid making the output available as
isolated audio files. Such a set:

- is built into a git-ignored folder, never under `public/`: the folder
  `EO_ANIMAL_SFX_ROOT` names, else `external/animal-sfx/`;
- is pinned by a tracked manifest, `native/assets/animal-sounds-owner.json`
  (bytes and SHA-256 per file, and a `store` field that says how to get
  them); the game plays the clips only when that folder holds them;
- is kept in the same private store as the pipeline sources, by SHA-256 at
  `<remote>/sha256/<hash>`. Its originals are locked as usual (under
  `artifacts/sfx/animals-v1/elevenlabs/`); the built files are not in the
  lock, the manifest pins them.

Move the built clips with the sound build script (rclone, `EO_ASSET_REMOTE`
as above; run from the repository root):

```bash
python3 scripts/assets/animals/build-animal-sounds-v1.py --push    # upload the built owner clips
python3 scripts/assets/animals/build-animal-sounds-v1.py --fetch   # download and check them (no Blender)
```

`--fetch` verifies each file's bytes and SHA-256 against the manifest and
refuses a mismatch. Without the store, `--blender <Blender 5.3.0>` rebuilds
them from the locked originals. The remote holding an owner-only set must
stay private.

## Vehicle masks

The fleet bodies' 4K wear masks (Docs/CAR-MATERIALS-PLAN.md, CM8) are built into
`external/vehicle-masks/` (or `EO_VEHICLE_MASKS_ROOT`), pinned by
`native/eo-agents/data/vehicle-masks.json`, and kept in the same store by SHA-256:
`python3 scripts/assets/enhance-vehicles/build_masks.py --push` uploads them and
`--fetch` downloads and checks them. They are not owner-only. Without them the cars
are drawn without masks.

## Vehicle cages

The fleet bodies' crash cages and cage weights (Docs/CAR-MATERIALS-PLAN.md, CM11)
are built in the same way:
- built into `external/vehicle-cages/` (or `EO_VEHICLE_CAGES_ROOT`);
- pinned by `native/eo-agents/data/vehicle-cages.json`;
- kept in the same store by SHA-256: `python3
  scripts/assets/enhance-vehicles/build_cages.py --push` uploads them, and
  `--fetch` downloads and checks them.

They are 45 files, 73.9 MB, every level of detail of 15 bodies. They are not
owner-only. Without them the cars are drawn undented.

## Car decals

The cars' sticker atlas (Docs/CAR-MATERIALS-PLAN.md, CM9: two 4096 x 4096 PNGs,
1.5 MB) is drawn into `external/car-decals/` (or `EO_CAR_DECALS_ROOT`) from the SVG
art in `scripts/assets/car-decals/art/`, pinned by
`native/eo-agents/data/car-decals-atlas.json`, and kept in the same store by
SHA-256: `python3 scripts/assets/car-decals/build_atlas.py --push` uploads it and
`--fetch` downloads and checks it. It is the project's own art, not owner-only.
Without it no sticker is drawn.

## Vehicle tread maps

The tyres' 4K tread and sidewall maps (Docs/CAR-MATERIALS-PLAN.md, CM7), one set
for each tyre type, are built into `external/vehicle-treads/` (or
`EO_VEHICLE_TREADS_ROOT`), pinned by `native/eo-agents/data/vehicle-treads.json`,
and kept in the same store by SHA-256:
`python3 scripts/assets/enhance-vehicles/build_treads.py --push` uploads them and
`--fetch` downloads and checks them. They are not owner-only. Without them the
tyres are drawn without tread maps.

## Household items

The things in and around a home (124 items, 259 GLBs, 520 MB), which a floor plan
places by name (`--house-plans`) and `--front-fittings` hangs, are built by
`scripts/assets/household-items/` into `external/household-items/<item>/` (or
`EO_HOUSEHOLD_ITEMS_ROOT`), pinned by `native/assets/household-items.json`, and kept
in the same store by SHA-256: `install.py ... --store DIR` in
`scripts/assets/household-items/items/src-scripts/` copies them there and
`install.py --fetch` downloads and checks them; `check_installed.py` checks the
folder against the records. Builds of several trees read the one folder: a file that
changed is installed beside the old one as `<file>-<first 8 of its SHA-256>.glb`, and
the item's provenance names the one its tree reads. Each item's provenance, collision boxes and parts are
text and stay in Git, in `public/assets/items/<item>/`. They are not owner-only.
Without them a walk-in house stands empty and a front keeps its boxes.
