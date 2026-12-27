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

// (`--indoor-finish`) Whether the thing placed at `at` stands in a room: a point 0.2 m over its
// place, or under it (a lamp hung from the ceiling), lies in a volume sealed from the sky. The
// box alone, as draw.wgsl `ivf_look` asks.
const PR_INDOOR_FINISH: bool = false;
fn pr_indoors(at: vec3<f32>) -> bool {
    if (!PR_INDOOR_FINISH) {
        return false;
    }
    let count = iv_count();
    for (var side = -1.0; side < 2.0; side += 2.0) {
        let p = at + vec3<f32>(0.0, side * 0.2, 0.0);
        let nu = iv_nu(p.y);
        for (var i = 0u; i < count; i = i + 1u) {
            let yb = lx_interiors[i + nu].y_bounds_flags;
            if (p.y < yb.x - 0.05 || p.y > yb.y + 0.05 || (u32(max(yb.z, 0.0) + 0.5) & IV_SEAL_SKY) == 0u) {
                continue;
            }
            let oe = lx_interiors[i + nu].origin_extent;
            let ib = lx_interiors[i + nu].inv_basis;
            let l = vec2<f32>(dot(p.xz - oe.xy, ib.xy), dot(p.xz - oe.xy, ib.zw));
            if (all(l > vec2<f32>(0.0)) && all(l < oe.zw)) {
                return true;
            }
        }
    }
    return false;
}
