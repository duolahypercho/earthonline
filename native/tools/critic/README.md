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

- `cards/veg-cards.shots.json` (v2): the vegetation cards as latitude and
  longitude poses, no photo identities. `geo_eye` (eye `height_m` over the
  drawn street surface, compass heading, pitch, field of view) for a stand,
  `geo` (target, range, heading, tilt) for the aerial. One card per row of
  the card table of Docs/VEGETATION-PLAN.md section 2.2 (`_class`: near
  leaf, single tree, street row, park interior, forest edge, hill, lawn at
  1 m and 4 m, backlight, overcast, aerial, trunk, blossom, bare winter,
  wet, night under a lamp) and the 13 species cards of the first set
  (`species`, `re-approve`). Every card pins `time_of_day`, `day_of_year`,
  `weather`, `world_time_s` and `water_clock`, and says why (`_light`).
  `sky` is not pinned until an approved photograph's METAR names it:
  eo-app draws the clear day's sky from the month's statistics of
  `day_of_year` for game day 0 (`_light` says so). `_status` is `approved`,
  `candidate photo`, `needs photo` or `re-approve`; every card names its
  subject: `_subject_trees` are DataSF street-tree ids, `_subject_points`
  latitude and longitude points, each with the `source` it stands for in
  the data on disk (an OpenStreetMap green, a Golden Gate Park crown, a
  surveyed lamp, kerb or tree, a surveyed building's wall, a peak of the
  OpenStreetMap snapshot); `_pose_source` says where each number came from,
  and marks what is INFERRED. The two clips of the table (wind,
  walk-through) are not stills and are not here.
- `cards/make_veg_cards.py`: writes that file from the data on disk
  (public/data/sf, the deck table, the Dolores Park lamps the game draws,
  the first set at its commit through `git show`, two peaks of the
  OpenStreetMap snapshot in `external/osm`). `--write` writes it when every
  card passes cards_check; `--check` exits 1 when the file differs from
  what it writes. Edit the generator, never the file.
- `cards_check.py`: before a capture, from the data on disk (no GPU): each
  pose's eye is above the surveyed ground and outside every surveyed
  footprint (`sf-city.json.gz`, `sf-footprints.json.gz`,
  `sf-footprint-supplement.json`; the ground as eo-data loads it, roof
  decks lowered), every card names a subject (the lawn cards' is their
  ground measure), each subject is in the 16:9 frame (trees sized by the
  allometry as eo-data sizes them) and its source still holds in the data,
  a wrong tree id or species (genus and epithet) fails, and the class holds
  (distance band, eight trees in a row, the season's days, the weather, the
  sun: up in front of a backlight card and on at least one subject crown
  past the surveyed buildings and ground, past civil twilight for night).
  `cards_check.py manifests DIR` checks a capture: every card's manifest
  there, no refusing note, the resolved eye where the card puts it and
  above the drawn ground, an aerial's resolved range in its band, the
  subjects in the resolved frame. Exit 1 on any failure.
- `pose_from_photo.py`: EXIF to `geo_eye` and `_place`: GPS,
  `GPSImgDirection`, the vertical field of view from the 35 mm-equivalent
  focal length for the photo cut to the capture's aspect, the hour and day
  converted to the game's fixed UTC−7; the eye at the card's own
  `height_m`, else the gate's 1.7 m (cards_check.EYE_HEIGHT_M); a card's
  top-level `fov` before its pose's, as eo-app reads them (pose_fit too).
- `capture_round.py place-eyes`: for a card with `_place`, renders a probe
  and writes an `eye` pose `_place.height_m` (1.6 m without it) over the probe's
  `resolved.eye_geodetic.drawn_ground_y` (the v2 cards need no probe).
- `pose_fit.py`: edge-chamfer grid search, ±8 m, ±12° heading, ±5° pitch,
  ±10 % field of view at 480p, leaves and sky masked out; one wide render
  per eye offset, rotations by exact reprojection. A `geo_eye` card moves
  its latitude and longitude by the city's plan frame.

## Noise floor

```sh
python3 -I capture_round.py noise --round N                 # noise-warmup (discarded), noise-a, noise-b, noise-c
python3 -I metrics.py noise A.png B.png --out FILE.json     # one pair
python3 -I metrics.py round R --noise N                     # before/after against the floor of round N
```

Two captures of one binary, one switch set and one pose differ by what the
renderer does not hold fixed; a before/after shows nothing below that.
`noise` captures every card after one warm-up side, then compares every
pair of the same-binary sides (refused if the binary, the switch set, the
size, the `EO_*` environment or a card's resolved pose differs) and keeps,
per card and region, the largest value of each statistic as the floor
(`metrics/noise.json`, with the card's digest and resolved pose). Per
region (frame, sky, leaves, sunlit and shaded leaves; both frames' masks
united): the mean absolute difference of the 8-bit sRGB-encoded values in
codes (0-255) and 0-1, the largest-channel difference's p50/p95/p99 and the
share of pixels over 0, 1 and 4 codes, the per-pixel EV (log2 of the
display-linear luminance ratio, eps one code over black) as its mean and
p50/p95/p99 magnitude, and each image's region mean and median luminance
with their EV. `round --noise` labels each before/after statistic within or
beyond the card's floor; a card whose noise round had another card (pose,
light, clocks) or resolved another pose than the before side gets no floor
(`floor_mismatch` says why), and the summary records whether the floor's
binary, environment and cards file are the before side's.

## Tests

Run from the repository root.

```sh
python3 -I -m unittest discover -s native/tools/critic/tests -v
```

No GPU and no network: colour maths against published values (Oklab,
CIEDE2000), masks, ratios, colour-space labels, DoG bands, SSIM, bands,
the worktree guard, the lock and its watcher, play-look refusal, the cards
file against eo-app's shots keys, the framing check on the data on disk
(every card passes; a turned row, a wrong species, an eye in a building,
night at noon, a card with no subject, a subject its data no longer holds,
a lost manifest, an aerial out of range fail; the deck table, the grid walk,
the sun's ray over the hills), the noise measures (zero for equal frames,
1 EV for a doubled light, the floor the largest pair, another binary or
environment refused, a floor of another card or pose not applied), blind
packing and label hiding, form validation and locking, Krippendorff's α
against Krippendorff's worked example, the sentinel rule, licences, the
UTC−7 clock, field of view and the pose search.
