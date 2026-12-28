# Interiors (`--interior-light`, `native/eo-render/src/room_base.rs`)

`--interior-light` is on in play, its captures and `--bench` (`room_base::by_default`); `--no-interior-light` refuses it. It is off in plain runs, with `--connect` or `--no-measured-defaults`, and at `--quality low` or `medium`. It is the one way an interior is made: a `RoomSpec` of plain geometry and openings becomes the volume, and lamps standing in that room shine on the daylight's lux scale. Nothing is set per house. With the switch off each interior keeps its own volume and lamps.

## What the switch brings

Each rule below is on with `--interior-light`. Its own `--no-` form still refuses it, and its own switch turns it on alone.

| Area | Switches |
| --- | --- |
| Camera and colour | `--room-exposure`, `--room-local-exposure`, `--indoor-meter`, `--indoor-reach`, `--indoor-white` |
| Lamps | `--bulb-light`, `--room-lamp-limit`, `--room-lamp-body`, `--listed-lamps-once` |
| Traced light | `--rooms-by-traced-light`, `--room-bounce-mean`, `--room-cell-memory`, `--room-sun-patch`, `--ray-true-albedo`, `--ray-turf-tone`, `--room-cell-blend`, `--room-window-rays` |
| Steadiness and edges | `--room-light-frames`, `--room-shared-weights`, `--room-smooth`, `--room-edge-light`, `--still-settle` |
| Surfaces and air | `--indoor-finish`, `--coat-ledger`, `--thin-cloth-light`, `--room-contact-shade`, `--room-air` |

The members stand on other switches, and `--interior-light` adds them to the command line (`room_base::completion`): `--interior-volumes`, `--rt-gi`, `--lumen`, `--lumen-hit-cache`, `--bounce-by-ray`, `--light-field`, `--rt-contact`, `--probe-spatial-filter`, `--probe-even-classes`, `--lumen-isolated-gather`, `--physical-materials`, `--source-lighting`, `--rt-local-lights`, `--prop-room-light`, `--one-lawn`, `--hyper-tonemap`, `--cine-camera`. A `--no-` form of one of these still wins, and the game says which members then do nothing. `--quality low` and `medium` have no cinematic camera, so the camera members do nothing there.

The base itself also: takes baked light out of rooms; draws a window pane seen from a room as clear glass; lets rays through window glass (which houses: see below); gives no sky to a ray that leaves a closed room; adds no haze; and, past 32 rooms, keeps the ones the eye is in and then the nearest.

## How a room gets daylight

Daylight comes in by the rays. So the window glass must be left out of the ray scene.

**Which city houses are open to the rays.** Only under `--interior-light`, a house with a front door that opens (`kit.rs` `enterable`). The door leaf is in the house's pack, or, with `--front-fittings`, it is a fitted item that swings. A house with no such door keeps solid window glass, so no daylight reaches its rooms by the rays. The panes of a `fixed` plan let rays through in any case.

**Other interiors.** A model's window glass is left out when its material is a glass material (`room_base::without_glass`).

**What a new interior must provide.**
- A front door that opens: a leaf in the pack, or a fitted item that swings. For a model, a glass material on its panes.
- Glass in its own index runs, so it can be left out (the pane ranges of the pack, or one run per palette slot).
- Its windows declared where the walls are cut (step 2 below).

**How to check.** By day, with `--interior-light`, a ray from inside the room toward a window must leave through it and reach the street, not end on the glass. A room whose glass is still solid has nearly black walls. The CPU test `plan_panes_are_an_object_of_their_own_that_starts_painted_and_lets_rays_through` (`eo-render` `kit.rs`) covers which houses count. No test casts the ray through a real house: look at a picture.

## Adding an interior

1. Describe each box as a `room_base::RoomSpec`: `origin`, `across`, `back`, `size`, `floor`, `top`. Geometry only; no light numbers. Set the front `doorway` span and `reach` (tallest head of an opening above the floor).
2. Declare the windows where the walls are cut: pass the world points of each window, open door or pane to `RoomSpec::with_openings`, using the very geometry that cuts the wall. It sets the open sides, each side's span and the sill and head heights. A window more than 1.2 m from every side, or outside the storey, is not that box's.
3. Under the ground: `closed: true` (the sun is sealed out; with no opening, no sky either). Glass roof: `glass_roof` is its share of the roof. A hall with more building over it: `room_base::under_ceiling`.
4. Make the volume with `RoomSpec::volume`; several boxes or storeys of one room with `room_base::volumes`. An open house with no plan: `room_base::footprint`, with its windows in `Footprint::panes`.
5. Give each lamp in lumens: build it with `shop_lights::interior_practical`, set its candela with `room_base::fitting(lamp, lumens)`, then `room_base::lamp`, or let `room_base::relight` take the lamps standing in the room. Colour from `room_base::lamp_colour(kelvin)`. `room_base.rs` has the usual values (`HOME_LM` 800, `KITCHEN_LM` 1600, `TROFFER_LM` 4000 and others).
6. Put the walls in the ray scene and make the windows clear glass (a glass material, so the rays pass). Daylight comes in by the rays, never as baked window light or a fixed fill.
7. Hand the volume to the renderer with the others (`collect_interior_volumes` in `eo-app/src/models.rs`).
8. Add the file to `room_base::INTERIORS`. A roofed place open to the sky is `Kind::Open` with the reason.

## Checking a new room

1. Add its windows to the test `every_interiors_windows_are_declared_where_the_walls_are_cut` in `room_base.rs`: a ray from the room's middle through a window must meet the declared opening, and one through the wall beside it must not.
2. Run `python3 work/LEAD/tools/cargo.py <you> test --release -p eo-render --lib -- room_base`. `every_interior_is_listed_and_goes_through_the_base` fails on an interior that is not listed, has no lamps, or declares no openings. For house plans, `every_plans_rooms_are_on_the_base_and_lit` fails on a room with no lamp.
3. Draw it with `--interior-light` and without, in the same view.

A new light rule for rooms goes through `room_base::part` and gets a row in `room_base::MEMBERS` with the switches it stands on; naming the base then brings them, and the log names each one it had to refuse.
