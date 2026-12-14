// (`--people-depth-contact`; agents.rs `people_depth_contact_wgsl`) Appended to
// the agents' draw module after people_capsules.wgsl and agents_contact.wgsl
// (its depth, `ag_ct_depth`, and `ag_ct_pos`), only with the switch and
// `--people-capsules` on; its pipeline is drawn in the contact pass after the
// city pass (agents_contact.rs), and the city pass's ground quad is not drawn.
//
// The ground a person darkens is the surface the depth shows, not a plane at
// the feet. The city pass's quad (people_capsules.wgsl `agent_contact_vs`)
// stands `PK_LIFT_M` over the feet's height and is depth-tested against the
// paving: where the walk falls away under it (a footway's 2 % cross fall is
// 2.6 cm over the quad's 1.3 m half side) the quad and the paving meet within
// the depth's precision and the test passes on some pixels and fails on the
// next, a hatched band through the halo; where the ground steps down (a kerb)
// the quad floats over it and darkens the wrong place. Here each pixel's own
// surface point, from the depth, and its normal, from the depth's neighbours
// (as the cars' contact finds them), is where the capsules' sky share, the
// lamps' share and the key's visibility are reckoned (`pk_factor_at`): on the
// kerb's top, the street under it, a stair's tread or a slope alike.
//
// The person's own body is not under them: a pixel whose surface faces away
// from the sky (`PD_UP_MIN`..`PD_UP_FULL` of its normal's height; legs, a
// coat's side, a kerb's face) is left, and so is one over the ground near a
// capsule (a shoe's upper, `PD_BODY_GROW` times the capsule's radius plus
// `PD_BODY_PAD_M`, whose plane stands more than `PD_BODY_LIFT_M` over the
// feet's root along its normal).

const PD_UP_MIN: f32 = 0.55;
const PD_UP_FULL: f32 = 0.85;
const PD_BODY_GROW: f32 = 1.25;
const PD_BODY_PAD_M: f32 = 0.02;
const PD_BODY_LIFT_M: f32 = 0.025;

@vertex
fn people_depth_contact_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PkOut {
    return pk_vs(vi, ii, true);
}

// the distance from p to the segment a..b
fn pd_seg(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
    return distance(p, a + ab * t);
}

fn pd_factor(in: PkOut) -> f32 {
// sf:DRS-
    let dims = vec2<i32>(textureDimensions(ag_ct_depth));
// sf:DRS+
    let dims = drs_active_dims(textureDimensions(ag_ct_depth));
// sf:end
    let px = vec2<i32>(in.clip.xy);
    if (textureLoad(ag_ct_depth, clamp(px, vec2<i32>(0), dims - 1), 0) <= 0.0) {
        return 1.0; // the sky
    }
    let P = ag_ct_pos(px, dims);
    // the normal from the depth's neighbours, the smaller step on each axis.
    let pr = ag_ct_pos(px + vec2<i32>(1, 0), dims) - P;
    let pl = P - ag_ct_pos(px - vec2<i32>(1, 0), dims);
    let pd = ag_ct_pos(px + vec2<i32>(0, 1), dims) - P;
    let pu = P - ag_ct_pos(px - vec2<i32>(0, 1), dims);
    var n = normalize(cross(select(pu, pd, dot(pd, pd) < dot(pu, pu)), select(pl, pr, dot(pr, pr) < dot(pl, pl))));
    if (dot(n, P) > 0.0) {
        n = -n;
    }
    let up = smoothstep(PD_UP_MIN, PD_UP_FULL, n.y);
    let g = P + look.cam_pos.xyz;
    let dy = g.y - in.world.w;
    // the band within `PK_LIFT_M` of the feet's height, whatever way it
    // faces (a sole's edge, the foot of a kerb's face): the city pass's quad
    // darkened it as the ground under it, and so does this, from the point
    // straight below at the feet's height (without it a lit rim showed
    // between the soles and their halo).
    let low = abs(dy) <= PK_LIFT_M;
    if (up <= 0.0 && !low) {
        return 1.0;
    }
    let off = g.xz - in.body.xz;
    if (max(abs(off.x), abs(off.y)) >= in.body.w) {
        return 1.0;
    }
    if (dy < -PK_DEPTH_BELOW_M || dy > PK_DEPTH_ABOVE_M) {
        return 1.0;
    }
    pk_decode(in);
    var f_low = 1.0;
    if (low && up < 1.0) {
        f_low = pk_factor_at(in, vec3<f32>(g.x, in.world.w, g.z), vec3<f32>(0.0, 1.0, 0.0));
    }
    if (up <= 0.0) {
        return f_low;
    }
    // the height of the feet's root over this pixel's own plane, along its
    // normal: about zero for the ground the person stands on, flat or sloping
    // (on a 20 % grade the ground 0.15 m uphill of the root is 3 cm over it,
    // so a test on the world height alone took it for a shoe and left a lit
    // line under the soles), the shoe's height and more for the shoe's upper.
    let lift = dot(g - vec3<f32>(in.body.x, in.world.w, in.body.z), n);
    if (lift > PD_BODY_LIFT_M && !low) {
        for (var k = 0u; k < PK_PARTS; k = k + 1u) {
            if (pd_seg(g, pk_a[k].xyz, pk_b[k]) < pk_a[k].w * PD_BODY_GROW + PD_BODY_PAD_M) {
                return 1.0; // the person's own surface
            }
        }
    }
    return mix(f_low, pk_factor_at(in, g, n), up);
}

@fragment
fn people_depth_contact_fs(in: PkOut) -> @location(0) vec4<f32> {
    return vec4<f32>(vec3<f32>(pd_factor(in)), 1.0);
}
