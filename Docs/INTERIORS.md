# Adding an interior (`--interior-light`, `eo-render/src/room_base.rs`)

1. Describe each box as a `room_base::RoomSpec`: origin, `across`, `back`, size, floor, top. Geometry only; no light numbers.
2. Declare `open` (the sides with windows or open doors), the front `doorway` span and `reach` (tallest head above the floor).
3. Under the ground: `closed: true`. Glass roof: `glass_roof` is its share of the roof. No haze: the air is clear.
4. Make the volume with `RoomSpec::volume`; several boxes or storeys of one room with `room_base::volumes`.
5. Give each lamp its real candela and colour (`shop_lights::interior_practical`), then `room_base::lamp`, or let `relight` take those standing in the room.
6. Put the walls in the ray scene and use real glass: daylight comes in by the rays, never as baked window light or a fixed fill.
7. Hand the volume to the renderer with the others (`collect_interior_volumes`); past 32 the near rooms are chosen for you.
8. Add the file to `room_base::INTERIORS`; a roofed place open to the sky is `Kind::Open` with the reason.
9. Run `python3 work/LEAD/tools/cargo.py <you> test --release -p eo-render --lib -- room_base`.
10. Draw it with `--interior-light` and without, in the same view.
A new light rule for rooms: `room_base::part`, and a row in `room_base::MEMBERS` with the switches it stands on; naming the base then brings them.
