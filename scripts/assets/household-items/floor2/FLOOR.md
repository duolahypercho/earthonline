# Floors of the kitchen, bath, bedroom, closets and stair landing, and the doorway boards

Eight items in `out/floor_*/`: GLB (metres, +Y up), `.meta.json` (sizes, placements for both plans),
`.provenance.json`, `collision.json` (`"boxes": []`), `check.json`. Blender on the processor only.

## Rebuild
`python3 -I scripts/get_scans.py <this folder> SurfaceImperfections013:2K:Color Smear008:2K:Color SurfaceImperfections008:2K:Color`,
then `sh scripts/bl.sh scripts/<x>.py` for `paint_vinyl` -> `paint_tile` -> `paint_fir` -> `atlas_small` -> `pieces` ->
`check` -> `render` (`sh scripts/bl.sh scripts/render.py round4`). `work/oak_layout.json` and `work/oak/` are
copies of the oak floor's `work/layout.json`, `floor_*.jpg` and `rows.json`. Rooms and doors are read from
`house-plans/walk_in_home.py`. The closets and the landing share one 4096 set (`atlas_small`), the doorway boards the
oak floor's, so a home draws four sets for all of these.

## Placing
`walk_in_home.py` lays them like the oak floor, 3 mm up (`LAID_Z`), each in the room it was made for.

## Sizes
| what | value used | source |
|---|---|---|
| room rectangles, doors, thresholds | as the plan | `walk_in_home.py` |
| kitchen print cell (octagon and dot) | 166.7 mm | the scan's own size: 12 cells across 2.0 m (polyhaven.com/a/old_linoleum_flooring_01). Close to what was judged by eye on `l141614110.jpg` against a 762 mm fridge (about 150-180 mm) |
| kitchen seam | 1.829 m (6 ft) from the left wall | 6 ft is a sheet roll width in current trade guides (dgfloors.com/vinyl-sheet); a 1950s width was not found |
| bath tile | 1 in (25.4 mm) across the flats, hexagon | thecraftsmanblog.com/6-awesome-historic-floor-tile-patterns |
| bath grout joint | 1.6 mm | not found; chosen by eye |
| bath paper sheet | 11 tiles, about 12 in | not found; chosen |
| fir board face | 76 mm | the plan's `finishes()` ("fir plank, 76 mm"). Forum accounts of 1x4 fir T&G agree loosely (finehomebuilding.com/forum/doug-fir-for-floors); not confirmed |
| fir board lengths | 0.3 to 2.4 m | chosen by eye |
| thickness | 2 mm, as the oak items | the oak items |

## Sources (CC0 only; `downloads/manifest.csv` has URLs and SHA-256)
| scan | authors | page | used for |
|---|---|---|---|
| old_linoleum_flooring_01 | Charlotte Baglioni | polyhaven.com/a/old_linoleum_flooring_01 | kitchen print, relief, gloss |
| old_wooden_floor_01 | Charlotte Baglioni, Dario Barresi | polyhaven.com/a/old_wooden_floor_01 | fir boards' grain (it is oak), doorway boards |
| old_wooden_floor_02 | Charlotte Baglioni, Jenelle van Heerden | polyhaven.com/a/old_wooden_floor_02 | doorway boards (through the oak set) |
| concrete_floor_worn_001 | Dimitrios Savva, Rico Cilliers | polyhaven.com/a/concrete_floor_worn_001 | tile speckle and ragged edges, grit |
| SurfaceImperfections008, 013, Smear008 | Lennart Demes (ambientCG) | ambientcg.com/view?id=... | wear edges, dirt, stains, film, waves |
| painted_plaster_wall | Amal Kumar | polyhaven.com/a/painted_plaster_wall | downloaded, not used |

No photograph's pixels are in any texture. No AI textures. The hexagon lattice, grout, board layout, seam, cracks,
cuts and scratches are drawn by script; their tone and irregularity come from the scans above.

## Looking
`render` writes `out/rounds/<round>/` and `out/compare_{kitchen,bath,bedroom}.jpg` beside reference photographs that
are not kept here (`refs/photos/`). The boxes standing in the rooms are stand-ins
for scale and shadow, not items. No bathroom photo is in `refs/`, so the bath stands beside a tiled floor of
another kind (`h_interior/c149648646.jpg`).

## What still looks made
- Kitchen: the print is an octagon and dot, not the plain mottled squares of the rental photos; from the door the
  walking line is a soft greyer band and the cuts and scuffs hardly show. Flat and even beside a photo.
- Bath: from 1.6 m the tiles read as one fine even net; cracks do not show at that distance; dirt is soft clouds.
- Bedroom: the grain is oak's (cathedral figure), not fir's; boards are dead straight; the gloss is even; the wear
  way is faint.
- In a mirrored house the items turn but do not mirror, so the wear before the sink and stove lands on the other side.
