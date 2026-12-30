# Materials of a car file

A car maker builds shape. The game makes the materials, from the name of each part's glTF
material. Name parts our way and you decide; leave them as they are and the game works them out.

## The roles

| Where | Roles (each starts with `Vehicle`) |
|---|---|
| Body | `Paint` (the car's colour), `LiveryBodyWhite`, `LiveryBodyBlack`, `LiveryBodyYellow`, `LiveryWhite`, `LiveryYellow`, `LiveryDark` |
| Windows | `Glass`, `GlassTint`, `Windshield`, `WindshieldInner`, `InstrumentGlass` |
| Lamps | `Headlamp`, `Taillamp`, `BrakeLamp`, `Indicator`, `Reverse`, `DRL`, `EmergencyBlue`, `EmergencyRed`, `SignLED`, `Screen` |
| Lamp covers | `HeadlampLens`, `TaillampLens`, `IndicatorLens`, `ReverseLens`, `LampLensFrost`, `LampReflector` |
| Wheels | `Tyre`, `Alloy`, `AlloyDark`, `RimLip`, `WheelSteel`, `BrakeDisc`, `Caliper` |
| Trim and metal | `TrimBlack`, `TrimGloss`, `TrimSatin`, `RubberSeal`, `Chrome`, `Mirror`, `Grille`, `Mesh`, `Vent`, `Carbon`, `Brushed`, `Brass`, `Steel`, `MetalCast`, `MetalDark`, `Underbody` |
| Cabin | `Interior`, `InteriorTrim`, `Leather`, `SeatFabric`, `SeatInsert`, `SeatPerforated`, `Belt`, `Headliner`, `Suede`, `Floor`, `Wood`, `Speaker` |

## Naming a part (choosing by hand)

- `VehicleLeather`: the role, with its standard finish.
- `VehicleLeather@tan-leather`: the role with another finish. The finishes are the `car/finish/`
  records in `native/eo-agents/data/car-finishes.json`. A finish must suit the role (no glass on
  leather).
- `VehicleLeather@own`: the standard finish in your file's own colour.
- `VehicleTrimBlack | window frame`: words after ` | ` are for you. Blender's `.001` is ignored.

Name the wheel nodes `Wheel_FL`, `Wheel_FR`, `Wheel_RL`, `Wheel_RR`, each with a `_Spin` child, or
the wheels do not turn or steer.

## Without our names

Nothing is refused for its material name. For each material the game looks, in this order:

1. Our names, and common ones such as `Car Paint`, `Windscreen`, `Tire`.
2. The name rules in `native/eo-agents/data/vehicle-detect.json`: words like `carpaint`,
   `glass_front`, `rim`, `interior_leather`, `headlight_lens`, first in the material's name, then in
   node and mesh names. To teach it a studio's own names, add a rule at the top. No code.
3. The glTF settings: see-through is glass or a lamp cover, emissive is a lamp or screen, metallic
   is chrome or steel, clear coat is paint.
4. The shape: round parts low at the four corners are wheels (dark outside is tyre, metal inside is
   rim); wide thin panes high up are glass; what the panes enclose is the cabin (floor, seats, dash,
   roof lining by height); small parts at the ends are lamps (red behind, clear in front). This is
   the least sure step.

What still cannot be told becomes a neutral trim and is listed. A car that is one textured material
keeps that material as it is. One material used on both wheels and body cannot be told apart: split
it. Your colour is kept where you set one; plain white or grey counts as not set.

The nose is taken to point along +z (glTF's front) unless names say front and rear the other way.

## Check your file

    cd native
    cargo run --release -p eo-agents --example vehicle_audit -- path/to/car.glb

It lists each material with its role, finish, surface, confidence and reason, then what to fix in
the shape and what is wrong with the materials. `all` checks every car in the game; `--json` gives
the same as data.
