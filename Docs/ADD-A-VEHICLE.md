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

A car with numbers of its own puts them inline; `record` supplies every number
you leave out, and `size_m`, `wheels_m` (radius, front and rear axle z, front and
rear track) and `clearance_m` give its body:

    "driving": {"record": "vehicle/sedan",
      "size_m": [4.4, 1.8, 1.4], "wheels_m": [0.32, 1.3, -1.3, 1.56, 1.55], "clearance_m": 0.15,
      "params": {"curb_lb": 2900, "power_hp": 310, "torque_lb_ft": 300,
                 "gears": [4.1, 2.6, 1.8, 1.3, 1.0, 0.8], "brake_mps2": 10.5, "spring": 28}}

The names and limits are those of the records in vehicles.json.
`eo_player::vehicle::profiled::spec(body, config)` builds the car.

## Dents
A car dents if it has a cage. Make one from its finest GLB:
`scripts/assets/enhance-vehicles/build_kit.py --glb <lod0> --parts cage`
(kits go to external/vehicle-kits, so they must be in the build that runs).
The check command says "no dent cage" without one.

## 4. Check it
From `native/`:

    cargo run --release -p eo-agents --example check_vehicle -- <body>

`MISSING` lines keep the car from being entered (with `--vehicle-check`);
`gap` lines are things it goes without. Fix the model first, the profile second.

## 5. Drive it
Board it in the running game and look from the driver's seat, then open every
door, the boot and the bonnet. A car is done when seen working there.

## Today's limits
The game takes over a car by its catalogue body through a closed model list
(eo-app agents/takeover.rs); until it asks `profiled::spec` for a body with
inline numbers, a new car is driven as the class it looks like.
