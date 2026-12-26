# Soft items (couch, throw, cushions, curtains, rod, rug, armchair)

All in `out/<item>/`: `<item>.glb` (+ `_lod1`, `_lod2`), `.meta.json`, `.provenance.json`, `collision.json`,
`check.json`. Metres, +Y up, front +Z. Processor-only Blender 5.3. Nothing was run in the game.

## Rebuild (one Blender at a time, through `scripts/bl.sh`)
`get_fabrics.py` (plain python) → `prep.py` → `low.py` → `bake.py` → `compose.py hessian_380 hessian_380 couch`
→ `throw.py` → `pillows.py` (curtains: `drape.py` solver, called by `flat.py`)
 → `flat.py` → `chair.py` → `export.py <item>` → `check.py`.
`check.py` imports `items/src-scripts/check.py` (measure, load). `glbw.py` and `uvlib.py` are copies from there.
Pictures: `render.py`, `setview.py`, `flatview.py`, `single.py`.

## Origins and placing
- Couch, cushions, curtains, rug, chair: own origin (bottom centre).
- Throw: the couch's origin and facing; place both with one transform.
- Curtain rod: underside centre; put it 2.236 m above the curtains' origin, same depth (in each curtain's meta, `rod`).
  Its three brackets reach a wall 0.1165 m behind the rod's centre.
  Curtains are 2.276 m, one 0.46 wide, one 0.99 wide. Rod is 4.19 m, so centres must be within x -1.86 / +1.59
  of the window middle (used in pictures: -1.82 gathered, +1.555 drawn).
- Rug: walking line runs along its long (X) axis, on the +Z side; turn the rug so that side faces the route.
- Throw check: furthest back 0.488 m (couch back plane 0.465, limit 0.495). Cushions checked at
  `placed_on_couch` in their meta (limit 0.495).

## For the room plan (sizes differ from its placeholders)
Throw is now 1.25 x 0.75 x 0.88 m (x, y, z), not 1.39 x 0.14 x 1.64: the plan's size/bounds entry is stale.
Armchair 0.82 x 1.02 high x 0.99 deep (placeholder 0.80 x 0.85 x 0.90). Curtains: the plan has one `curtain`
item twice; use `curtain_faded_gathered` and `curtain_faded_drawn`, plus `curtain_rod_long` (4.19 m).

## Not done / still looks made
- Couch: cloth is flatter than real chenille at 0.5 m; no ribbed cushion cover as in the photo (the ribbed scan
  read as printed lines); wear is mostly greying; panels at the backs of cushions have jagged seams (hidden);
  level 1 / 2 UV overlap 0.44 / 0.72 % (level 0: 0.05 %).
- Throw: fringe is flat ribbons; 0.08 % of cells cross couch creases (up to 15 mm); lint is regular.
- Curtains: folds still run nearly straight and parallel below the heading; hem close to level; the linen weave
  is too fine to see beyond about 1 m; no light passes through (none in the material); no pull motion.
- Rug: pattern is drawn by script (softened by knots); lifted corner is only about 1 cm (box kept at 2 cm).
- Armchair: grain and cracks are a scan, but browning is noise-placed. 32 open edges come from the scan.
- Level files each carry the full 4K maps (same as the other items); the item loader reads no levels.
- `front_is`, `mount` are in meta; `items/src-scripts/install.py` looks only at `items/out`.

## Sources
Shape of the couch: generated (AI, Tripo Studio). Curtains use `rough_linen`, armchair leather detail `brown_leather`. Scans: Poly Haven CC0, logged in `pieces/fabrics/manifest.csv`
(`wool_boucle`, `poly_wool_herringbone`, `ribbed_corduroy` were tried; boucle and corduroy are not used).

## Bed and coat (added last)
| item | size x, y, z (m) | triangles L0/1/2 | origin |
|---|---|---|---|
| `bed_double_slept_in` | 1.659 x 1.05 x 1.95 | 51290 / 18000 / 7000 | floor, middle of the frame; head at -Z (z -0.985), foot +Z (0.965); blanket reaches x -0.857 |
| `coat_on_hook` | 0.549 x 0.880 x 0.124 | 33398 / 8999 / 3500 | on the wall at hook height (y -0.857 to 0.023); hang 1.65 m above the floor |

- Mattress 54 x 75 in, 1.372 x 1.905 m (sleepfoundation.org/mattress-sizes/full-size-bed). Hook height: the usual adult
  range is 60-66 in (web search, retail guides; not a standard).
- The repository's `double-bed` (terrace.glb, MIT) was looked at and not used: 2.33 x 2.27 m at true size.
- Bed has two materials, each with its own 4K maps (0.70 mm/texel cloth, 1.07 mm sheet and wood).
- Built by `bed.py` (uses `drape.py`, `softsim.py`) and `coat.py` (`softsim.py`). `check.py` also tests that no blanket
  point lies under the quilt (0 of 11452), and the bed depth and coat width/depth limits.
- Curtain linen: the maps carry no thickness or transmission value.
- Still looks made: bed sheet and pillows too smooth, blanket flat like felt board; jacket sleeves a bit padded,
  folds shallow, collar pieces flat.
