// (`--car-wear`, CM8's shader half of Docs/CAR-MATERIALS-PLAN.md; car_wear.rs) The fleet
// bodies' baked masks: appended to the agents' draw source only with the switch, which
// also fills agents_draw.wgsl's CAR_WEAR markers. Without it none of this is compiled.
//
// A masked body's coordinates are per triangle corner (its atlas islands split the GLB's
// shared vertices), so a fragment finds its own from its triangle's index in the draw and
// its barycentrics: `ag_wear_table` holds, per model, [mask layer + 1 (0: none), the
// texel of its finest mesh's first opaque triangle, that list's triangle count, 0], then
// per triangle its three corners' unorm16 (u, v) pairs. Only the finest level of detail
// has masks; their weight falls to 0 by the end of its range, so the change of level
// shows no step.

@group(2) @binding(10) var ag_wear_masks: texture_2d_array<f32>;
@group(2) @binding(11) var ag_wear_table: texture_2d<u32>;

// Where the masks' weight starts to fall, as a share of the finest level's range
// (`veh_radius.x`): estimate, CM8.
const AG_WEAR_FADE_FROM: f32 = 0.6;

// This fragment's mask coordinate and its screen derivatives (taken in uniform control
// flow, `ag_wear_begin`), and its body's mask layer + 1 (0: no masks here).
var<private> ag_wear_uv: vec2<f32>;
var<private> ag_wear_dx: vec2<f32>;
var<private> ag_wear_dy: vec2<f32>;
var<private> ag_wear_layer: u32;

fn ag_wear_texel(i: u32) -> vec4<u32> {
    let size = textureDimensions(ag_wear_table);
    let at = vec2<u32>(i % size.x, i / size.x);
    if (at.y >= size.y) {
        return vec4<u32>(0u);
    }
    return textureLoad(ag_wear_table, at, 0);
}

// (the cars' G-buffer receiver, `fs_rtg`: car_wear.rs `receiver_entry`) `agent_fs`'s two acts.
fn ag_wear_shade(in: AgOut, prim: u32, bary: vec3<f32>) -> vec4<f32> {
    ag_wear_begin(in, prim, bary);
    return ag_shade(in);
}

// The fragment entry's first act: the coordinate from the triangle's corners.
fn ag_wear_begin(in: AgOut, prim: u32, bary: vec3<f32>) {
    ag_wear_layer = 0u;
    var uv = vec2<f32>(0.0);
    if (in.wear_lod == 0u) {
        let h = ag_wear_texel(ag_agents[in.agent].model);
        if (h.x != 0u && prim < h.z) {
            let c = ag_wear_texel(h.y + prim);
            uv = unpack2x16unorm(c.x) * bary.x + unpack2x16unorm(c.y) * bary.y + unpack2x16unorm(c.z) * bary.z;
            ag_wear_layer = h.x;
        }
    }
    // (the four fragments of a quad share one triangle: the coordinate is linear across it)
    ag_wear_uv = uv;
    ag_wear_dx = dpdx(uv);
    ag_wear_dy = dpdy(uv);
    // (CM3, car_age.wgsl) the projections' gradients
    ag_age_dx = dpdx(in.local);
    ag_age_dy = dpdy(in.local);
}

// The masks here (R occlusion, 1 open; G cavity; B edge wear; A dirt), and their weight:
// 0 for a fragment without them.
struct AgWear {
    m: vec4<f32>,
    w: f32,
};

fn ag_wear_at(a: AgAgent) -> AgWear {
    if (ag_wear_layer == 0u) {
        return AgWear(vec4<f32>(1.0, 0.0, 0.0, 0.0), 0.0);
    }
    let r = ag.veh_radius.x;
    let w = 1.0 - smoothstep(AG_WEAR_FADE_FROM * r, r, distance(a.pos, frame.cam_pos.xyz));
    let m = textureSampleGrad(ag_wear_masks, kit_sampler, ag_wear_uv, i32(ag_wear_layer - 1u), ag_wear_dx, ag_wear_dy);
    return AgWear(m, w);
}

// (tests and captures, car_wear.rs `set_view`) 0: the shading; 1: the masks' R, G and B as
// the albedo, at full weight; 2: the coordinate (u red, v green).
const AG_WEAR_VIEW: u32 = 0u;

// Before lighting: the body's own occlusion (R) on its ambient light, which look_light
// also turns into the specular and the clear coat's occlusion. Opaque surfaces of a car
// only (the glass list has no coordinates here).
fn ag_wear_surface(g: ptr<function, AgSurf>, in: AgOut, car: bool) {
    if (!car || ag_fam_blend((*g).m.flags)) {
        return;
    }
    let a = ag_agents[in.agent];
    let k = ag_wear_at(a);
    if (ag_wear_layer != 0u) {
        if (AG_WEAR_VIEW == 1u) {
            (*g).s.albedo = k.m.rgb;
            (*g).s.metal = 0.0;
            return;
        }
        if (AG_WEAR_VIEW == 2u) {
            (*g).s.albedo = vec3<f32>(ag_wear_uv, 0.0);
            (*g).s.metal = 0.0;
            return;
        }
        (*g).s.ao = (*g).s.ao * mix(1.0, k.m.r, k.w);
    }
    // (CM3, car_age.wgsl) the car's age and dirt, on every level of detail
    if (AG_WEAR_AGE) {
        ag_age_surface(g, in, a, k);
    }
}

// (car_age.rs `set_layer`; tests) Whether CM3's layer draws: off, the masks alone (CM8).
const AG_WEAR_AGE: bool = true;
