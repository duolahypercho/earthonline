# Everyday things

What people leave about: papers and mugs on a low table, a filled bookcase, tins and spoons on a counter, a towel on its
hook. A room with only its furniture looks staged. Nothing here belongs to one house; a plan places each by name.

A group that is always seen together is one GLB with one opaque material and one 2048 atlas (albedo, normal, ORM), so it
costs one draw and a quarter of a texture layer. The plants' leaves are closed shells, nothing is cut out by a mask. Metres, +Y up, front +Z.

- `living/`: `things_coffee_table`, `bookcase_low_filled`, `frames_wall_mixed`, `things_cabinet_top`,
  `cord_extension_floor`, `slippers_cloth_pair`
- `kitchen/`: `things_counter_back`, `toaster_two_slot`, `things_sink_side`, `things_beside_stove`,
  `things_cutting_board`, `papers_magnets_panel`, `bin_swing_top`, `mat_woven_small`
- `plants2/`: `plant_leafy_tall`, a rubber plant (Ficus elastica) of 25 blades, and `plant_broadleaf_small`, a cast-iron
  plant (Aspidistra elatior) of 18, with yellowed, torn and dusty leaves in odd pots. Blade sizes follow the species; no
  source gave the pots, they are guesses.
- `cloth3/`: the two curtains and the slept-in bed made again. The curtains are flat linen panels about twice as wide as they
  hang, let down from their rings by Blender's cloth solver; the solved folds were pressed to 78 % and 56 % of their depth
  to stay as deep as the old ones. The quilt was thrown over the bed by the same solver, the blanket by `clothlib.py`.
- `soft/`: `jacket_over_chair`, `bag_cloth_slumped`, `towel_dish_on_hook`,
  `laundry_basket_full`, `towel_hand_crumpled`

## Made again, 12-24 evening
A set named in `install.py` REMADE takes the place of the item of the same name in an older set; the old work stays on disk.
- `rack/`: `dish_rack`. The old plates were round but stood across the rack, 0.5 to 4 degrees off edge-on to the counter's camera
  (fitted to a game picture, `fit_camera.py`), so two judges saw white blades. Now two dinner plates, a small plate, a bowl, a
  mug and a beaker of cutlery face the room over a closed tray flat on the counter. Same outer size and origin. Plates, bowl
  and cutlery sizes from shop listings; mug, beaker and wire chosen. Glazes and tray are still very even.
- `cloth2/`: `laundry_line`. The old towel and pillowcase were stiff sheets. Now a towel, a T-shirt, two socks, a pillowcase and a
  checked tea towel hang from three cords that sag under them, settled by a cloth solver in a light breeze, with pegs. Same size
  and origin. `laundry.py` builds, then `unshare.py 5498` gives the hem lips their own texels, then `check_item.py`. Towel and
  shirt sizes from shop listings; socks, sag and breeze chosen. The shirt is one layer and smoother than real washing.
- `dining2/`: `cardboard_box_taped`, `wall_calendar_paper`, `desk_lamp_jointed`. The old box was a scan whose edges had melted, the
  calendar a flat print with a drawn landscape and the wrong month, and the lamp's clamp went 3 cm into the cabinet's top. Now
  folded corrugated board with one flap open (nothing can stand on it), six fanned sheets with a photograph and the month the
  home is seen in, and a lamp on a round weighted foot, its origin under the foot. `box.py`, `calendar.py`, `lamp.py`, then
  `check.py`. Board and sheet sizes recalled, not looked up; the lamp's foot (0.18 m) and its green are chosen.
- `walls2/`: `frames_wall_mixed`, `picture_frame_white_wide`, `picture_frame_thin_print`, `jacket_over_chair` and the shade of
  `table_lamp_cloth_shade`. The old frames all held landscapes from one kind of source, as a shop hangs them. Now a harbour oil
  without glass, a beach snapshot, a street photograph with trams (its signs blurred), a child's crayon drawing a little
  crooked, a cross stitch on a nail and wire, a coast chart and a faded plant plate, all drawn here or free of copyright. A
  glazed face is smooth with wiped arcs and dust; there is no glass surface. The jacket is a sewn pattern dropped on the chair
  by Blender's cloth solver, its back and seat solid there, so the cloth does not sink between the slats. `walls.py`,
  `jacket.py`, `lamp.py`, then `check_item.py`. The jacket's cloth is thin with a few hard creases; the oval lost its carving.
- `doors/`: `room_door_32`, `room_door_28`, the leaves of the inner doorways: two flat panels, old paint over older, brass
  knobs, hand marks round the knob and scuffs at the foot. Origin: middle of the leaf's width, its foot, the face on the
  side it swings to; the leaf turns about its hinge, the hinges' knuckles are the fixed `body`. `doors.py`, then
  `verify.py`. Leaf sizes fit the plan's doorways; rail heights, knob and wear are chosen.
- `frames/`: `door_frame_081_a`, `door_frame_081_b`, `door_frame_071`, `door_frame_092`, `door_frame_100`,
  `door_frame_180`, by the doorway's width: plain 57 x 19 mm boards on both faces, a butted head, the lining, and stops with
  a strike plate where a leaf hangs. Board, reveal and stop sizes are those of US stock catalogues of 1937 to 1955 (no San
  Francisco source was found); wear and colour are chosen. Origin as the leaf's. No collision: the wall has its own.
  `build_all.sh`. The chips on the edges are alike, and the head boards are too clean.

## On the living window's ledge
- `ledge/`: `things_window_ledge`, 2.36 m of a deep painted ledge: a jade plant, a spider plant and a pothos in odd pots, a
  shell, stones, an empty glass, a folded road map (invented title), a ball of twine, dry leaves and spilled soil. Origin: the
  wall's inner face at the ledge's top, middle of the window; everything stands behind it. The bare ledge, lit by the sky
  alone, read as a blue band to two judges. Leaf lengths lie within published ranges for the species; most other sizes chosen.

## Running
From `<set>/`: `sh ../../floor2/scripts/bl.sh scripts/<item>.py` in headless Blender, on the processor. Living: one script
an item, then `render.py`, `contact.py` and `python3 -I scripts/verify.py`. Kitchen: `scripts/mk.py <item>` runs
`it_<item>.py`, `look.py` renders. Plants2: `plant.py`, `check_item.py`. Cloth3: `curtain.py <item>`, `bed.py`, `check_item.py`. Soft: `bag.py`, `basket.py`, `jacket.py`, `towel.py`, then `check.py`.
They read the scans, fonts and models the sets `items/` and `hard/` fetched (`hard/scripts/fetch_surfaces.py`,
`fetch_fonts.py`); each item's provenance names every file with its author, link, licence and SHA-256.

## Placing
- Origins: middle of the footprint; on the wall for `frames_wall_mixed` (middle of the group), `towel_dish_on_hook` (the
  hook) and `cord_extension_floor` (its wall end, the run goes +X); on the steel for `papers_magnets_panel`.
- `things_cutting_board` stands 0.037 m over the counter on `cutting_board_wood`. `jacket_over_chair` shares
  `chair_wood_white`'s origin. The toaster's plug needs an `outlet_plate` 0.06 m to its left, 0.213 m over the counter.
- The far end of the cord is loose: hide it behind something.

## Guesses and weak points
Most sizes are usual shop sizes, not measured (`meta.json`, `size_notes`). Labels, titles and handwriting are invented; no
real maker, book or address is shown. Bottles look a little matte and new, the sink cloth is not wrung, the bookcase has
721 texels per metre, the pen lies up to 2 mm high at one end.
