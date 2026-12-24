// (`--room-finish`) The inside of a building is not its facade. The facade's dressing (the granite
// plinth, the string courses and the coping of the trim sheets, the rain, soot, moss and leak
// streaks, the panel joints, the worn arrises) belongs to a wall that stands in the weather.
// `cc0_indoors` (cc0.wgsl) keeps it off the walls, floors and things of a room.

// How far off its own surface a point is tested (m): a room's wall faces into the room, the same
// wall's outer face away from it.
// estimate: more than a skirting's or a panel's thickness, less than a house's outer wall.
const RF_STEP_M: f32 = 0.06;

fn rf_on() -> bool {
    return look.lx[21].w > 1.5; // look.rs: 1 the volumes, 2 with this switch
}

// Whether `n`, the face's normal toward the eye, looks into a room of a building: its box alone,
// with no fade at a door or a window. A station (sealed from the sun) keeps the finish it was given.
fn rf_indoors(world: vec3<f32>, n: vec3<f32>) -> bool {
    let p = world + n * RF_STEP_M;
    let count = iv_count();
    if (count == 0u || !iv_possible(p, look.lx[53], look.lx[54], look.lx[55], look.lx[56], look.lx[57], look.lx[58])) {
        return false;
    }
    let nu = iv_nu(p.y);
    for (var i = 0u; i < count; i = i + 1u) {
        let yb = lx_interiors[i + nu].y_bounds_flags;
        if (p.y < yb.x - RF_STEP_M || p.y > yb.y || (u32(max(yb.z, 0.0) + 0.5) & IV_SEAL_SUN) != 0u) {
            continue;
        }
        let oe = lx_interiors[i + nu].origin_extent;
        let ib = lx_interiors[i + nu].inv_basis;
        let at = vec2<f32>(dot(p.xz - oe.xy, ib.xy), dot(p.xz - oe.xy, ib.zw));
        if (all(at > vec2<f32>(0.0)) && all(at < oe.zw)) {
            return true;
        }
    }
    return false;
}
