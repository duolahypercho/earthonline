# Light sources: how a thing may shine

**The rule.** Light leaving a surface is what it reflects of the light that reaches it, plus its own light only if it is a real light source.

Real sources: the sun, moon, stars and sky; lamps and tubes (the glowing part, not the housing); signal, vehicle and plate lamps that are on; lit signs and screens; flames.

Not allowed: a constant ambient, a floor or fill, a lift of dark colours, day colour kept at night, a painted glow, a raised albedo to look lit, emission on a thing that is not a lamp. A window is lit because there is a lit room behind it. If a place is too dark, the answer is a lamp, more bounce or the camera's exposure.

**Where the rule stands.** It is behind `--true-sources`: on in play (measured defaults), off in plain runs. Parts of the engine still add light without a source (the street ground shaders have no term for the switch yet). The lights-out test ran on 2026-12-28 and did not pass everywhere yet (a station hall and a glass house kept a tenth of their light and more).

## Adding a lamp

- **In a room.** Build it with `shop_lights::interior_practical` (place, direction, colour), give it its lumens with `room_base::fitting`, put it on the daylight scale with `room_base::lamp` (or let `room_base::relight` take the lamps standing in the room). Colour from `room_base::lamp_colour(kelvin)`. See [INTERIORS.md](INTERIORS.md).
- **On a street or a structure.** Add it to the lamp records that the frame's light lists are built from, with its real candela and colour, at the place of the glowing part.
- **The glowing part.** Its emission is its own light. Multiply it by `1.0 - look.sources.x`, once, where the source is defined.
- **Never** multiply a floor or a fill by that factor: it would hide what the test is looking for. Remove it, or replace it by a real source, under `TRUE_SOURCES` (WGSL) or `eo_render::true_sources::on()` (Rust).
- Add a CPU test: with every source at zero, your light function returns exactly zero.

## The lights-out test

1. Start with `--true-sources` (the shader constant is set at start) and `--scene-light-capture`, which writes a linear picture, `<name>.scene.pfm`, in cd/m2, beside each PNG.
2. Set the lab value `lights_out` to 1. It is read every frame and needs no shader rebuild. It puts out sun, moon, sky, sky glow, every lamp list, every emissive source and the light caches. A lab job takes it as a toggle: `"toggles": {"lights_out": "1"}`.
3. Every pixel of the linear picture must be black. A pixel over 1e-5 is a thing that shines by itself; its surface kind names the shader.
4. Run the places that differ: a street by day and night, a house from outside, a room, a shop, a station with a train, a large hall, downtown from above, a park, water, a driving car.

With `--true-sources` off, the same test shows the old terms glowing. That is expected.

A second test compares the game's picture with the engine's path tracer at the same exposure: the mean difference should be under 0.3 stop for each region (floor, wall, ceiling, facade, road, person, car).

## The three picture checks

`scripts/verify/look-check.py` measures captures, so that a fault once found does not come back somewhere else. It names its limits and where they come from.

| Check | Places | What it looks for |
| --- | --- | --- |
| `night` | `scripts/verify/look-check/night.json`, stills | A night picture brighter than any of the real night photographs of the city |
| `flash` | `scripts/verify/look-check/moves.json`, clips (`keys`) | Light that is in one frame and in neither neighbour, with the camera's own move taken out |
| `dark` | `scripts/verify/look-check/dark.json`, stills with `lights_out` 0 and 1 | A surface that keeps over a tenth of its light with every source out |

The causes found with them, each repaired once for the whole engine: exposure that opened up at night with no lower stop, a car's low beam without its legal cut-off (FMVSS 108, Table XIX), and reflection cubes that kept the lit city after its lamps had changed.

The largest one at night was not a lamp's strength but whose lamp it was. `CLASS_VEHICLE` is every rigid body the agents draw, so phones, bags, contact patches, leads, bicycles and track modules each threw two headlamps of 12,000 cd at knee height and two tail lamps, and took the places of real cars among the shadow maps. `GpuModel::carries_lamps` (eo-agents) is the one rule for who has lamps; the light list, the wet street's streaks, the lamps' shadow maps and the rays all ask it, and `only_what_carries_lamps_gives_lamp_light` fails when a reader does not. A repair also has to be in the build: `head_lamp_shape_needs_no_other_switch` fails when the headlamp's beam stands inside another feature's `// sf:` block, where it once was and was compiled out of play.
