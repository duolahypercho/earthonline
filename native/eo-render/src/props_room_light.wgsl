// ---- (`--prop-room-light`) a plant in a room, at its window or out of doors ----
// Appended to props_draw.wgsl only with the switch and `--interior-volumes`; the module then also
// holds interior_volumes.wgsl and look_light's room code, so a prop's own light there is the
// walls'. The terms a plant adds past look_light (light through a leaf, the sky round a crown)
// take the same room at the same place: the registered volume's seals, its portals' reach and its
// authored bounce (`InteriorVolume`). No volume here: shares 1, the light as out of doors. The
// sun's shade behind a wall is still the shadow maps' own.

// the share of the open sun and of the open sky that reaches this pixel's place
var<private> pr_room_sun: f32 = 1.0;
var<private> pr_room_sky: f32 = 1.0;
// the room's authored bounce: rgb its tint, w its irradiance
var<private> pr_room_floor: vec4<f32> = vec4<f32>(0.0);

fn pr_room_at(world: vec3<f32>) {
    let iv = iv_eval(world);
    pr_room_sun = 1.0 - iv.seal_sun;
    pr_room_sky = 1.0 - iv.seal_sky;
    pr_room_floor = iv_ambient_floor_of(iv, world.y);
}

// The sky's and ground's irradiance here on a face whose normal has height `up`, from the open
// air's `open`: look_light's own mix (its `iv.seal_sky` block).
fn pr_room_irr(open: vec3<f32>, up: f32) -> vec3<f32> {
    if (pr_room_sky >= 1.0) {
        return open;
    }
    var base = max(0.0, pr_room_floor.w);
    if (!SF_ENCLOSED_LIGHT) {
        base = select(max(lk_luma(open) * 0.18, 0.030 / max(look.key.w, 0.25)), pr_room_floor.w, pr_room_floor.w > 0.0);
    }
    let floor_col = mix(pr_room_floor.rgb * 0.90, pr_room_floor.rgb * 1.08, up * 0.5 + 0.5) * base;
    return mix(open, floor_col, 1.0 - pr_room_sky);
}
