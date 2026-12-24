# Oak strip floors for the living storey

Six items in `out/floor_oak_*/`: GLB (metres, +Y up), `.meta.json` (sizes, placements for
both plans), `.provenance.json`, `collision.json`, `check.json`, `boards.json`.
Built and checked with Blender on the processor.

## Rebuild
`python3 -I scripts/get_scans.py <this folder>`, then `sh scripts/bl.sh scripts/<x>.py` for
`layout.py` → `photo.py` → `atlas.py` → `pieces.py` → `check.py` → `render.py`.
`boards_sheet.py` draws the scanned boards used for choosing (`spec.py` `KEEP`). `glbw.py` and
`uvlib.py` are those of `../soft/scripts`. `pieces.py` reads rooms and doors from
`scripts/house-plans/walk_in_home.py`. `photo.py` and one picture of `render.py` read a reference photograph of a worn
floor that is not kept here (`refs/photos/g_kitchen/`); what was measured on it stands in `spec.py`.

## Items
Exact rectangles, no margin. Each outline is the same left and right of its own centre line (plan x).
Origin: centre of the room rectangle, floor level; top 2 mm above. `meta.json` `placements` are at z = 0.

| item | what | x by plan y (m) | plan at (x, y), yaw | triangles |
|---|---|---|---|---|
| floor_oak_living | living | 4.885 x 5.420 | 4.6775, 2.99 | 8442 |
| floor_oak_dining | dining + living_dining threshold | 2.655 x 3.696 | 4.7225, 7.608 | 3132 |
| floor_oak_hall_long | hall long part + living_hall threshold | 1.040 x 4.896 | 2.755, 8.208 | 1674 |
| floor_oak_hall_cross | hall cross part | 2.775 x 1.080 | 4.6625, 10.056 | 1206 |
| floor_oak_entry | entry | 1.835 x 1.160 | 1.1975, 5.12 (tunnel 6.45) | 774 |
| floor_oak_threshold_100 | entry_way | 1.000 x 0.120 | 2.175, 5.12 (tunnel 6.45), yaw 90 | 36 |

15,264 triangles together. No collision: `"boxes": []`, which the loader reads as walked through.

## Placing
`install.py` (`../items/src-scripts`) copies the six into the library. `walk_in_home.py` lays them 3 mm up, on the
game's plain floor face, so the wood's top is 5 mm over the storey's floor level; the rug and the post by the door lie on it.
Another plan can use the same scripts: `layout.py` and `pieces.py` read the rooms whose floor finish starts with "oak".
UVs are shared on purpose.

## Texture set
One 4096 set (albedo, OpenGL +Y normal, ORM; JPEG 90, 4:4:4), byte-equal in all six GLBs, material
`oak_strip_floor:wood:interior`, 1175 texels/m (under the installer's halving limit of 1200).
56 rows of 3.48 m by finish: 10 wall, 6 between, 24 room-middle, 16 whose ends are wall finish fading to
middle finish (0.25 to 0.45 m). Each GLB is 10.8 to 11.5 MB (albedo 5.7, normal 2.6, ORM 2.6). It does not get
under 8 MB without visible loss: albedo 85 with 4:2:0, normal 85 with 4:2:0 and ORM 80 together still come to
about 8.2 MB a file.

## Sources (CC0, Poly Haven; `downloads/manifest.csv` has URLs and SHA-256)
| scan | authors | page | width on the page | board |
|---|---|---|---|---|
| old_wooden_floor_01 | Charlotte Baglioni, Dario Barresi | polyhaven.com/a/old_wooden_floor_01 | 2.00 m | 77 mm |
| old_wooden_floor_02 | Charlotte Baglioni, Jenelle van Heerden | polyhaven.com/a/old_wooden_floor_02 | 2.03 m | 58 mm |

67 of 177 cut boards are used (58 from 01, 9 from 02): straight and cathedral grain, without cracks, streaks,
paint or blotches. 57 mm is taken from the middle of an 01 board (true grain scale); an 02 board loses 1.5 mm
each side and is stretched about 4 %. No AI maps.

## Colour, measured (`scripts/measure.py`; photo boards picked by hand, `work/photo_lines.jpg`)
Oklab; ratios and angles, so exposure does not move them. Ours is the albedo of all 848 placed boards; the
photo is 16 boards of lit pixels.

| figure | photo | ours |
|---|---|---|
| hue, mean (degrees) | 58.3 | 58.2 |
| hue, spread between boards (sd) | 4.2 | 1.15 (all within 4) |
| chroma / lightness, mean | 0.168 | 0.174 (92 % of boards within 10 %) |
| lightness spread between boards (sd / mean) | 0.074 | 0.070 |
| boards clearly darker (under 0.86 x median) | 0 of 16 | 7.3 % (drawn at 1 in 10) |
| range inside a board (sd) | 0.064 | 0.058 |
| range inside a board (5th to 95th) | 0.21 | 0.19 |

Board lightness by finish: walls 0.416, between 0.443, middle 0.453.
Gaps, computed from the painted edges and bevels: 0.33 mm (2nd percentile), 0.72 median, 1.28 (98th).
End joints: 0.7 to 1.5 mm. Roughness 0.49 to 0.75, median 0.62.

## Checks (`scripts/check.py`; all six pass)
The measure and Blender import of `items/src-scripts/check.py`, plus: outline on the rectangles within 0.1 mm,
outline symmetric in plan x (0.000 mm), top height, upward faces cover 99.95 % or more, board lengths at most
2.0 m, joints at least 15 cm from the next row's, no near twin boards, empty collision, source hashes, one
texture set, installer would not halve.

## What still looks made
- The wood is flatter in interest than the photo: less red-brown difference within a board, less figure, no
  large worn-through or stained places.
- The sheen is very even; a real old floor shines and dulls in patches.
- Gaps are still straight lines; boards are never bowed or out of parallel.
- Wear by wall distance is faint and changes board by board across the width.
- Darker boards read as separate stripes from 1.6 m.
- The render under the test light is bluer than the photo (107 73 52 against 107 69 42).
