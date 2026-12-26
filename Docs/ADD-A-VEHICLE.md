# Add a vehicle

A car needs its model and one data file. Shared systems (camera, hands, doors,
driving, lights) read the file and the model's nodes; no code names a car.
Coordinates: metres, +x left (the driver's side), +y up, +z nose, ground y = 0.

## 1. The model (GLB, three levels of detail)
Name the nodes like this; the game reads them.

| Thing | Node name |
|---|---|
| Doors | `Door_FL`, `Door_FR`, `Door_RL`, `Door_RR`; van `Door_Slide`, `Door_RearL`, `Door_RearR` (or `Trunk`) |
| Boot and bonnet | `Trunk`, `Hood` |
| Hinge | node extras `hingeAxis`, `openSign`, `openLimitRadians`; the node's origin is the pivot. Slide: `slidePath` |
| Handles, windows | children `Handle_FL`, `Glass_FL` |
| Seats | `Seat_FL`, `Seat_FR` (`Seat_RL`, `Seat_RR` or `RearBench`) |
| Cockpit | `SteeringWheel_Rim`, `Pedals`, `Needle_Speedometer/RPM/Fuel/Temperature`, a gear node with `Selector` or `ShiftLever` |
| Engine bay | nodes starting `EngineBay` |
| Wheels | `Wheel_FL/FR/RL/RR`, each with a `_Spin` child |

Materials carry the role in their name (`VehiclePaint`, `VehicleLeather`,
`VehicleMirror`, `VehicleScreen`, `VehicleHeadlamp`, `VehicleTaillamp`,
`VehicleBrakeLamp`, `VehicleIndicator`, `VehicleReverse`; the full list is
`SLOTS` in eo-agents automotive.rs). A suffix `:2` or `@preset` is allowed.
Blender is for geometry and hinges; materials are judged in the game.

## 2. The catalogue
Put the files under `public/assets/vehicles/` and list them (url, sha256,
bytes, length, wheel radius) like the other cars (eo-agents data/fleet-v5.json).

## 3. The profile
`native/eo-data/data/vehicle-profiles/<body>.json`. Copy `sedan.json`; change
`body`, `type`, `abilities`, `driving.record` (a record in
eo-player/data/vehicles.json) and `looks`. Add `points` or `openings` only for
what the model cannot say. A change shows in the running game within a second.

## 4. Check it
From `native/`:

    cargo run --release -p eo-agents --example check_vehicle -- <body>

`MISSING` lines keep the car from being entered (with `--vehicle-check`);
`gap` lines are things it goes without. Fix the model first, the profile second.

## 5. Drive it
Board it in the running game and look from the driver's seat, then open every
door, the boot and the bonnet. A car is done when seen working there.

## Today's limits
A new driving record also needs its entry in `Car` (eo-player
vehicle/settings.rs); until then name the closest existing record.
