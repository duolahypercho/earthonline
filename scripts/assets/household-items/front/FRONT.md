# Front hardware: shared library items

Rebuild: `sh scripts/surf.py` is not needed (surfaces are on disk); `python3 scripts/surf.py` remakes them,
`sh scripts/all.sh [door gate rails small services coping door_plain door_glazed gate_b entry]` builds, `sh scripts/run.sh render.py front 32`,
`... render.py close` then `python3 scripts/sheet.py`, `... render.py open`. Processor only, one Blender at a time.
Each item: `out/<item>/` with GLB, lod1, lod2, per-node GLBs where something moves or is separate, `parts.json`,
`collision.json`, `<item>.meta.json`, `<item>.provenance.json`, `check.json`. Format and writers follow hard/.
`lib.py` is a copy of hard/scripts/lib.py taken on 2026-12-23 and changed here.

Texture sets (2048 px, albedo / OpenGL normal / ORM): garage_door; entry_gate; wrought_iron (rail_level,
rail_slope, rail_post); wall_fittings (porch_light, vent_round, vent_square, dryer_vent, hose_bib);
wall_services (downpipe, gas_meter); coping_stucco; coping_metal; garage_door_plain;
garage_door_glazed; entry_gate_b; entry_fittings (porch_light_b, house_number_plate). Each GLB embeds its set's images.

Sizes, their sources and how much each thing is bent are in every `meta.json` (`size_notes`, `bent`).

Not found (chosen or measured by eye): garage panel, stile and trim sizes and leaf thickness; gate and rail bar
sections; post size; porch lights; round and square vents; dryer flange; hose wheel; regulator; coping sections; pane size; gate
sections; number-plate maker's size.

Loader notes: porch light `meta.bulb` is the bulb centre; `porch_light__glass.glb` uses alpha blend
(`clear-glass`). The garage door slides up and 62 mm back (no curved track). The gate swings inward.
The sloped rail repeats every 1.048 m along and 0.748 m up.

Surfaces: CC0 only, listed with sha256 in `surfaces/manifest.csv`. Paint001, Metal049A, Metal009 and
PaintedWood009C have no published true size; a tile size was chosen. Rust is a crop of the CC0 trash-can scan
at 887 px/m, mirrored to tile.

Variants (2026-12-23): `coping` is replaced by `coping_stucco` and `coping_metal` (same repeat of 1 m).
New: garage_door_plain, garage_door_glazed (same node, motion and origin as garage_door), entry_gate_b (same
leaf, hinge and lock as entry_gate), porch_light_b (`meta.bulb`), house_number_plate (`meta.digit_field`: four
blank cells for code-added digits). Garage doors, entry_gate_b and coping_stucco are neutral pale for a house
colour to multiply; dirt and rust multiply with it. entry_gate and the rails stay black.

## Garage doors made again, 12-24 evening
`../front2/`: `garage_door`, `garage_door_plain`, `garage_door_glazed`; same size, nodes, motion, origin and level 0 material
names. The old level 1, the one a front draws, had dropped every other upright grid line: the panels lost their upright steps
and the panes became slits, and two judges saw a flat board. Every step line now stays in all levels. Panel steps are 11 mm
deep with a 4 mm ramp (square edges as in two photographs; no published depth found), hinges stand out, corners and hinge
lines hold dirt, rust stays under metal, and occlusion is baked (5 cm reach; it was a constant 1). Mean colour within 1 % of the old
doors, so a house's paint comes out the same. Weak points: the splash along the foot is an even speckle, bumper scuffs look
drawn, handle and lock are a flat bright grey. `sh front2/scripts/build.sh` builds, `gain.json` holds the colour correction.

## Front door, steps, rail and porch lights made again, 12-24 night
- `../front3/`: `front_door_panelled` and `front_door_lite` (0.94 x 2.03 m, `leaf` turns, `hinges` stay; its origin is the
  hinge edge, both faces finished) and `front_door_casing`. Fitted by the rules `front-door` and `front-door-casing`.
- `../front4/`: `rail_slope`, `rail_level`, `rail_post`, `porch_light`, `porch_light_b`: same size, origin and repeat.
- `../front5/`: `front_step_terrazzo` and `front_step_concrete`, 2.6 m of a step's top and nose. The rule `front-steps` cuts
  each step's length from another place along it, so no two steps of a stair show the same chip.
