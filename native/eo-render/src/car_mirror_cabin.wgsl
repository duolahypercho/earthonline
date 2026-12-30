// (`--car-mirror-cabin`; car_windscreen.rs) The inside mirror shows the cabin behind the
// seats and the rear window's frame. Its rays pass the car's own body by, so what of the car
// stands in the way is worked out here: a glass pixel whose reflection does not leave
// through the rear window or a rear side window, or meets a front headrest, is dark trim.
//
// The car from its own frame (`ag_cg_frame`: x the B pillar's z, y the glass top; the rear
// axle), sizes estimated from a sedan: metres, +x left, +z nose.
const AG_RC_HALF_M: f32 = 0.74;
const AG_RC_REAR_HALF_M: f32 = 0.56;
// The rear window's foot and head under the glass top.
const AG_RC_REAR_M: vec2<f32> = vec2<f32>(0.40, 0.07);
const AG_RC_SIDE_M: vec2<f32> = vec2<f32>(0.45, 0.10);
// The front headrests: the seats' centre line, their height under the glass top, half sizes.
const AG_RC_SEAT_X_M: f32 = 0.37;
const AG_RC_REST_DOWN_M: f32 = 0.34;
const AG_RC_REST_M: vec2<f32> = vec2<f32>(0.12, 0.10);
const AG_RC_TRIM: f32 = 0.012;

// 1 where the ray `d` from the mirror at `p` leaves the car, 0 where the cabin stands in it.
fn ag_rc_open(p: vec3<f32>, d: vec3<f32>, top: f32, pillar_z: f32, rear_z: f32) -> f32 {
    if (d.z > -0.05) {
        return 0.0;
    }
    // the front headrests, at the B pillar
    let rest = p + d * max((pillar_z - p.z) / d.z, 0.0);
    let off = vec2<f32>(abs(rest.x) - AG_RC_SEAT_X_M, rest.y - (top - AG_RC_REST_DOWN_M)) / AG_RC_REST_M;
    let head = smoothstep(0.85, 1.0, length(off));
    let t = (rear_z - p.z) / d.z;
    let back = p + d * t;
    var open = 0.0;
    if (abs(back.x) > AG_RC_HALF_M) {
        // out through a side: the rear door's window, between the pillars
        let at = p + d * ((sign(back.x) * AG_RC_HALF_M - p.x) / d.x);
        let tall = smoothstep(top - AG_RC_SIDE_M.x - 0.01, top - AG_RC_SIDE_M.x + 0.01, at.y) * (1.0 - smoothstep(top - AG_RC_SIDE_M.y - 0.01, top - AG_RC_SIDE_M.y + 0.01, at.y));
        let along = smoothstep(rear_z + 0.32, rear_z + 0.36, at.z) * (1.0 - smoothstep(pillar_z - 0.08, pillar_z - 0.04, at.z));
        open = tall * along;
    } else {
        // the rear window, its sides leaning in toward the roof
        let up = (back.y - (top - AG_RC_REAR_M.x)) / (AG_RC_REAR_M.x - AG_RC_REAR_M.y);
        let half = AG_RC_REAR_HALF_M * (1.0 - 0.15 * saturate(up));
        open = smoothstep(-0.03, 0.03, up) * (1.0 - smoothstep(0.97, 1.03, up)) * (1.0 - smoothstep(half - 0.02, half + 0.02, abs(back.x)));
    }
    return open * head;
}

fn ag_rc_mirror(g: ptr<function, AgSurf>, agent: u32, local: vec3<f32>) {
    let a = ag_agents[agent];
    let md = ag_models[a.model];
    let fr = ag_cg_frame(a.model);
    // the inside mirror alone: near the middle, up under the roof, a car's (not a bus's)
    if (abs(local.x) > 0.3 || local.y < 0.75 * fr.y || local.z < fr.x || fr.y > 2.0) {
        return;
    }
    let back = vec4<f32>(-a.rot.xyz, a.rot.w);
    let d = reflect(-ag_rotate(back, (*g).v), ag_rotate(back, (*g).n));
    let open = ag_rc_open(local, d, fr.y, fr.x, md.wheel[2].z);
    (*g).s.albedo = mix(vec3<f32>(AG_RC_TRIM), (*g).s.albedo, open);
    (*g).s.metal *= open;
    (*g).s.rough = mix(0.8, (*g).s.rough, open);
    ag_silver *= open;
}
