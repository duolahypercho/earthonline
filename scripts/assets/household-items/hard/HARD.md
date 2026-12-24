# Hard-surface household items, modelled by script

## Commands (from `hard/scripts/`)
```
python3 -I fetch_surfaces.py          # CC0 scans -> ../surfaces/ (+ manifest.csv: page, author, licence, sha256)
./run.sh plates.py                    # switch_plate, outlet_plate
./run.sh cabinets.py [item ...]       # base_cabinet sink_base drawer_base wall_cabinet cabinet_filler counter_run counter_sink counter_short
./run.sh sink.py                      # sink with tap
./run.sh range.py
./run.sh fridge.py
./run.sh blind.py [width height]      # mini_blind_<w>x<h> in cm; default 1.22 1.07
python3 -I fetch_fonts.py             # OFL handwriting fonts -> ../fonts/ (+ manifest.csv: author, licence, link, sha256)
./run.sh extras.py [item ...]         # furnace_grille dish_rack kettle mail_pile books_stack
./run.sh more.py [item ...]           # table_lamp_cloth_shade laundry_line area_drain stool ladder
./run.sh more.py laundry_line 5.0     # posts that far apart (default 3.0; yard/lot.json draws 5.0)
./run.sh bath.py [item ...]           # bathtub_alcove shower_rail_curtain toilet_two_piece basin_wall_or_pedestal
                                      # medicine_cabinet towel_on_bar bath_mat toilet_roll_holder grill
./build_all.sh                        # every item, then verify
python3 -I verify.py                  # pass rules over out/, writes ../FILES.sha256
python3 -I views/make.py              # camera and part settings for the pictures
./run.sh render.py <item> views/<item>.json     # re-imports the GLB, moves parts as PartSpec does, renders
./all.sh <build.py ...> -- <item ...>           # both, one Blender at a time
./run.sh sheet.py out.png cols cell_px img...   # contact sheet
```
Headless Blender 5.3, Cycles on the processor, 8 threads. `lib.py` imports `build.py`, `uvlib.py`, `check.py`
from `../items/src-scripts/` (not edited).

## Frames
- GLB: metres, +Y up, front +Z. Floor items: origin on the floor at the footprint centre.
  Wall plates and blinds: middle of the back, on the wall plane.
- `parts.json`, `lamps.json`: plan axes, x right, y back (away from the front), up. Plan (x, y, up) = GLB (x, up, -y).
  Part fields are exactly `PartSpec` (`native/eo-kit/src/house_plans.rs`); `level` and `placement` are left out.
- `collision.json`: axis-aligned boxes in GLB axes.
- `sink`, `sink_base`, `counter_sink` take one and the same position. `counter_run`, `counter_sink` have the floor
  origin of a cabinet, with the slab at 0.876-0.914 m. `wall_cabinet` sits at 1.372 m (its origin is its own bottom).

- `cabinet_filler`: same position rule as a cabinet, origin at the centre of a cabinet-deep footprint. `counter_short`
  shares `drawer_base`'s position. `furnace_grille`: wall origin. `dish_rack`, `kettle`, `mail_pile`, `books_stack`:
  centre of the underside.
- Cabinet wear assumes the sink is to the right of `base_cabinet` and `wall_cabinet` (`USE` in `cabinets.py`).
- Lettering is set from the fonts into the paper's own texels (3-4x the item's density). Text is invented.
- Furnace grille face 0.406 x 1.670 m is the overall unit of a current wall furnace; no grille drawing was found.

- `table_lamp_cloth_shade`: bulb point in `lamps.json` and `meta` (`bulb_point`, `shade_material`). `ladder`: leans 12
  degrees back; `meta.fence_plane_y_m` is where the fence face goes. `area_drain`: underside on the paving.

- `cord_lamp_to_socket`: origin at the lamp's foot centre at table height; socket 0.22 m back, 0.30 m above the floor.
- `bathtub_alcove` and `shower_rail_curtain` share one position; drain end +x.
- Repository reuse (bathroom): none of its geometry. `split_bath_*_hero.glb` are faceted single meshes without
  hinges and the `bathtub` / `washstand` pieces are boxes; only layout numbers were kept (5 ft tub).

## Each `out/<item>/`
`<item>.glb` (named nodes), `<item>__<node>.glb` and `<item>__body.glb` for items with moving parts, `_lod1`, `_lod2`,
`parts.json`, `collision.json`, `lamps.json` (fridge), `<item>.meta.json`, `<item>.provenance.json`, `check.json`.
Blind part files carry 512 px maps (the hero loader resizes to 512 unless a uv4k spec exists); the whole GLB has 2K.

## Not verified / limits
- Nothing was loaded in the game engine. Material tags, `drives` names (`effect:...`), the lamp and part motion in
  engine are unproven.
- The blind needs two moves on one slat node (raise, then tilt). Whether the engine composes two parts on one node is
  not checked. Tilt before raising is modelled; the kinked slat crosses its neighbours in the raised stack.
- The motion check is a box test of each part alone against the item at rest; hinge knuckles, spout collar, cords and
  slats are left out of it (slat clearance when tilted shut is computed: `tilt_clearance_m` in the blind's meta).
- Two parts moving at once are not tested (open oven door over an open drawer overlaps in view, not in volume).
- No tangents (the loader reads none). No ambient occlusion in ORM red (1.0 everywhere). No .blend files.
- `refs/photos/g_kitchen/l141614109.jpg` is not on disk; four kitchen photos were used.
- The photos show no pulls on the doors; bar pulls were added because the brief asks for wear round pulls.
  `pull()` calls in `cabinets.py` can be dropped to match the photos.
