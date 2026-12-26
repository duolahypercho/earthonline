// (`--furnished-rooms`, furnished_rooms.rs) The baked rooms' own size, and their light taken apart.
// A wall's colour was baked with the pools and shadows of the room's lamps in it, held to the power
// 0.6 of the wall's mean and rolled off above 0.6 (scripts/assets/build-furnished-rooms.py
// `bake_shading`, `capture`); the whole of the lamps' light lies beside it. So the paint comes back
// for the day's light, and the lamps' own light for the night, on every wall as it fell there.

// a lit lampshade over the room's walls: eight times as bright, as the lamps of the first set are drawn
// (rooms.wgsl `wg_has_lamp`: the shade's 8, before the room's own 1.35)
const FR_SHADE: f32 = 5.9;
// a room's mean lamplight over what its floor and desks get: the first set's shares by face, over an
// office's surfaces (rooms.wgsl `day_face`)
const FR_FACE: f32 = 0.71;

struct FrWall {
    paint: vec3<f32>,
    lamps: f32,      // the lamps' light there over the room's mean
};

// `face`: 0 back, 1 left, 2 right, 3 ceiling, 4 floor; `held`: the light as the atlas holds it
fn fr_wall(baked: vec3<f32>, held: f32, room: i32, face: i32) -> FrWall {
    let x = clamp((held - 0.08) / 0.92, 0.0, 0.985);
    var o: FrWall;
    o.lamps = 0.85 * x / (1.0 - x) / FR_MEAN[room];
    let shade = pow(clamp(o.lamps / FR_LIGHT[room][face], 0.03, 2.2), 0.6);
    let top = max(max(baked.x, max(baked.y, baked.z)), 1e-4);
    let was = select(top, 0.6 - 0.32 * log(max(1.0 - (top - 0.6) / 0.32, 0.02)), top > 0.6);
    let paint = baked * (was / (top * shade));
    // (no paint is whiter than 0.88: what is above it was a sheen)
    o.paint = paint * min(1.0, 0.88 / max(max(paint.x, max(paint.y, paint.z)), 1e-4));
    return o;
}

// A home's room behind a window `W` by `H`: how far it goes on to the left of the glass, the foot of
// the window over its floor, and the room's width, height and depth, metres. The room is as large as
// it was built and the window stands somewhere along its front wall; only behind a window larger than
// the room is it wider or higher.
struct FrRoom {
    left: f32,
    sill: f32,
    size: vec3<f32>,
};

fn fr_home(room: i32, W: f32, H: f32, roll: f32) -> FrRoom {
    let built = FR_SIZE[room];
    var o: FrRoom;
    o.sill = clamp(built.y - H - 0.25, 0.1, 0.75); // (0.25 m of wall over the window; the usual sill where it fits)
    o.size = vec3<f32>(max(built.x, W + 0.3), max(built.y, o.sill + H + 0.12), built.z);
    o.left = 0.15 + (o.size.x - W - 0.3) * roll;
    return o;
}
