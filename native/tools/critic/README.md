# Critic loop tools

Python 3 with Pillow (no numpy). They capture matched frames in the play
look, measure them against openly licensed reference photos of San
Francisco, run a blind critic panel on photo / before / after sets and write
a report per round. Automated metrics are regression signals only, and the
panel's scores are not the visual gate's review: the gate's recorded
verdict stays **REJECT** until a review under
[Docs/VISUAL_QUALITY_GATE.md](../../../Docs/VISUAL_QUALITY_GATE.md) passes.

## Folders

Nothing a round makes, and no reference photo, ever goes in a repository.

| Variable | Default | Holds |
| --- | --- | --- |
| `EO_CRITIC_DIR` | `~/Code/earth/eo-critic` | `rounds/<id>/` (captures, metrics, key, locks, forms, report), `blind/<random>/` (one packet per critic), probes, pose fits, a backup of the photo library's manifest |
| `EO_PHOTOREF_DIR` | `~/Code/earth/eo-photoref` | `manifest.json` (with a backup beside it), `files/`, `incoming/`, `batches/`, `review/`, `bands.json`, a metadata cache |
| `EO_GPU_LOCK_DIR` | `~/Code/earth/.eo-gpu-lock` | the GPU lock |

Every tool refuses a folder inside a git worktree (the inode check of
`native/tools/target-folder.mjs`, ported in `common.py`). Run them with
`python3 -I`; `common.py` puts back only the user's own site-packages (for
Pillow), so the current folder and anything downloaded are never importable.

## A round

```sh
cd native/tools/critic
python3 -I capture_round.py capture --round R --side after                          # every card, one eo-app process each
python3 -I capture_round.py capture --round R --side before --switch=--no-feature
python3 -I capture_round.py capture --round R --side sentinel --only veg-plane-fidi --switch=--no-props --switch=--no-shadows
python3 -I capture_round.py bench --round R --side after --segments street_walk,kit_street
python3 -I metrics.py round R
python3 -I blind_pack.py pack --round R --critics 5      # then each critic fills its packet's form.json
python3 -I blind_pack.py lock --round R                  # SHA-256 of every complete form, before anything is revealed (append-only)
python3 -I aggregate.py --round R
python3 -I report.py --round R                           # report.md and report.html in the round folder
```

- `capture_round.py` holds the GPU lock for a whole side, waits for 60 s
  with no other `eo-app` before each card, and records the binary's commit
  and SHA-256, the checkout's state, every PNG's and manifest's SHA-256 and
  the switch set's digest in `round.json`. The default `auto` probes the binary.
  Current builds use `--play-look` and require `play_look: true` in the
  capture manifest. For older binaries without this flag, the fallback
  uses historical defaults (`PLAY_LOOK_EXPLICIT`) and marks the round
  provisional. To require native support, pass `--play-look native`. With
  `--play-look` a shot waits at most 150 s (`--settle-timeout`): the shop
  lights never settle by day, so a still whose only unsettled part is the
  shop lights is kept. Every eo-app run goes through the sessions' shared
  runner, `EO_CRITIC_DIR/tools/run-eo.sh` (one eo-app at a time, a
  free-memory floor, the GPU slots, peak memory logged), or the command
  `EO_GPU_GATE` names; another session's eo-app that runs while this run
  waits its turn there is not an overlap, one that runs beside it is. A
  prebuilt binary runs in the checkout it was built in (`--binary B
  --checkout <checkout>/native`: it reads that folder's `native/` tables
  while the folder exists), and a card whose checkout moved or changed
  during the side is refused. A run's 40-minute limit starts when its eo-app
  does; waiting for the runner's turn has its own limit (`--queue-limit`,
  8 h), and both times are recorded. While the boats' sea sampling leaks memory as a shot
  settles, every `--play-look` run adds `--no-boat-motion`
  (`PLAY_LOOK_WORKAROUNDS`, recorded per side). Build with
  `CARGO_BUILD_JOBS=6`, one build at a time, and leave no eo-app running.
- `gpu_lock.py` is an atomic `mkdir` lock with stale-lock detection (a
  gone pid, a reused pid, a half-made lock) and a watcher that samples
  `eo-app` processes every 2 s: any outside the run's own process tree marks
  the run invalid (and `capture_round.py` captures that card again).
  `gpu_lock.py run -- CMD` puts any command under it.
- `metrics.py`: per region (annotated polygons or masks, else automatic sky,
  leaf, sunlit-leaf and shaded-leaf masks): b/r, r/g, b/g, (max−min)/max,
  Oklab L/C/h, region ÷ sky luminance, the sun/shade EV gap, luminance and
  chroma percentiles with quantiles for a 1-D earth mover's distance,
  difference-of-Gaussians band energy, crown gap fraction; SSIM and
  CIEDE2000 between two frames. Every number carries its colour space
  (`sRGB-encoded`, `display-linear`, Oklab, CIELAB).
- `blind_pack.py`: per critic a folder with a random name holding only
  `brief.md`, `form.json` and UUID-named JPEGs (one aspect, 1568 px long
  edge, one quality, no metadata), the sets in random order labelled X/Y/Z,
  a square vegetation crop of each, and one sentinel set. The key stays in
  the round folder.
- `aggregate.py`: rubric means and medians per item and role, the
  photo-detection rate, the blind before/after preference with a sign test,
  Krippendorff's α, defect frequencies, and the sentinel rule (a critic who
  scores the known-bad capture at or above their best image is dropped).

## Reference photos

Only CC0, public domain and CC BY 2.0–4.0; never BY-SA, NC, ND or anything
unclear, and no identifiable people up close. Every download needs the
owner's yes on a list (filename, source, size, licence), and every photo the
owner's approval on a contact sheet before it is used.

```sh
python3 -I photoref_query.py --batch B          # metadata only: Wikimedia Commons (geosearch, species) and GBIF/iNaturalist
python3 -I photoref_query.py --list B           # the list to show the owner
python3 -I photoref_approve.py download --batch B --owner-words "the owner's words"
python3 -I photoref_fetch.py --batch B          # into incoming/, checked, then files/ read-only
python3 -I photoref_approve.py sheet --batch B  # owner-only contact sheet
python3 -I photoref_approve.py photos --batch B --approve 1,4,7 --reject 2 --owner-words "..."
python3 -I metrics.py bands                     # target bands: median and IQR per class per hour bin
```

The manifest records author, licence, SHA-256, EXIF time, GPS and focal
length; `manifest.backup.json` and `.tsv` (SHA-256s and URLs) are written
beside it and again under `EO_CRITIC_DIR/photoref-backup/`.

## Poses

- `cards/veg-cards.shots.json`: the vegetation cards, game poses only (no
  photo identities). `_place` holds each card's latitude, longitude,
  heading, pitch and field of view; `capture_round.py place-eyes` renders a
  probe per card and puts the eye 1.6 m over the probe's
  `resolved.eye_geodetic.drawn_ground_y`.
- `pose_from_photo.py`: EXIF to `_place`: GPS, `GPSImgDirection`, the
  vertical field of view from the 35 mm-equivalent focal length for the
  photo cut to the capture's aspect, the hour and day converted to the
  game's fixed UTC−7.
- `pose_fit.py`: edge-chamfer grid search, ±8 m, ±12° heading, ±5° pitch,
  ±10 % field of view at 480p, leaves and sky masked out; one wide render
  per eye offset, rotations by exact reprojection.

## Tests

Run from the repository root.

```sh
python3 -I -m unittest discover -s native/tools/critic/tests -v
```

No GPU and no network: colour maths against published values (Oklab,
CIEDE2000), masks, ratios, colour-space labels, DoG bands, SSIM, bands,
the worktree guard, the lock and its watcher, play-look refusal, the cards
file, blind packing and label hiding, form validation and locking,
Krippendorff's α against Krippendorff's worked example, the sentinel rule,
licences, the UTC−7 clock, field of view and the pose search.
