
// ---- the instance transform (moved from props_types.wgsl as it was) ----
// A prop's model-space point and normal as its instance places and turns them:
// its scale (and a vegetation instance's), a boat's roll and pitch afloat, the
// pad's and basin's grade, its yaw, the wind, the ground's gradient under
// vegetation and a coastal tree's lean. props.rs composes this file after
// props_types.wgsl into every props module (`pr_types_src`), so the colour,
// shadow and cull passes place a prop alike. The street trees' instance words
// (eo-props `veg_instance`: the mirror bit and the rest) are decoded here
// (W1-VARIETY, T6V); the base decodes none.

// a local normal as the instance turns it (a boat afloat: its roll and pitch).
fn pr_local_dir(i: PrInstance, n: vec3<f32>) -> vec3<f32> {
    if (pr_shaped_crown(i)) {
        let g = 4.0 * unpack2x16snorm(i.pad);
        let nx = n.x / (1.0 - abs(g.x));
        return vec3<f32>(nx, n.y - nx * g.x * g.y * i.scale.x / max(0.001, i.scale.y), n.z);
    }
    if (pr_afloat_on(i)) {
        return pr_afloat_turn(pr_afloat(i), n);
    }
    return n;
}

// (`--underpass-dressing`) a chain-link windscreen's sag off its fabric (m, along its local +x):
// tied at the posts and along both hems, it bellies between the posts (in or out, the panel's
// own way) and scallops between the hems' grommets (props_lib2 chain_link_models.rs).
fn pr_ws_sag(u: f32, v: f32, i: PrInstance) -> f32 {
    let l = max(i.scale.z, 0.1);
    let h = max(i.scale.y, 0.1);
    let w = fract(sin(f32(i.variant) * 12.9898 + i.pos.x * 0.731 + i.pos.z * 0.317) * 43758.547) * 2.0 - 1.0;
    let belly = 0.045 * w * sin(3.14159265 * clamp(v / h, 0.0, 1.0)) * sin(3.14159265 * clamp(u / l + 0.5, 0.0, 1.0));
    let hem = exp(-v / 0.22) + exp(-(h - v) / 0.22);
    // a whole number of grommet spans (24 in, INFERRED) per panel, so both ends lie on the
    // fabric at the posts and the next panel meets it there.
    let tie = l / max(round(l / 0.61), 1.0);
    let scallop = 0.012 * sin(3.14159265 * fract((u + 0.5 * l) / tie)) * hem;
    return belly + scallop;
}

fn pr_local(i: PrInstance, p: vec3<f32>) -> vec3<f32> {
    var local = p;
    if (pr_shaped_crown(i)) {
        let g = 4.0 * unpack2x16snorm(i.pad);
        local.x = p.x * (1.0 - abs(g.x)) + p.y * g.y * g.x;
    } else if (i.model >= PR_HUMMINGBIRD - 3u && i.model < PR_HUMMINGBIRD && p.y > 0.024) {
        // Organic per-plant height and gentle stem-lean variation across Conservatory annual beds
        // (shared by color & shadow passes; pinned below 2.4 cm so basal redwood mulch stays planted).
        let bcell = floor(i.pos.xz * 20.0);
        let bh = fract(sin(dot(bcell, vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let bx = fract(sin(dot(bcell + vec2<f32>(7.1, 3.3), vec2<f32>(39.346, 11.135))) * 43758.5453) - 0.5;
        let bz = fract(sin(dot(bcell + vec2<f32>(2.9, 9.7), vec2<f32>(27.183, 63.726))) * 43758.5453) - 0.5;
        let stem_k = clamp((p.y - 0.024) / 0.36, 0.0, 1.0);
        local = vec3<f32>(
            p.x + bx * 0.13 * stem_k,
            0.024 + (p.y - 0.024) * (0.84 + 0.34 * bh),
            p.z + bz * 0.13 * stem_k,
        );
    }
    var l = local * i.scale * pr_veg_scale(i);
    if (pr_afloat_on(i)) {
        return pr_afloat_turn(pr_afloat(i), l);
    }
    if (i.model == PR_TACTILE_PAD || i.model == PR_TREE_BASIN || i.model == PR_YARD_FENCE || i.model == PR_CHAIN_FABRIC || i.model == PR_CHAIN_SCREEN) {
        // (a rear-yard fence piece, a chain-link panel or its windscreen: the ground's grade along its length, its boards or wires plumb.)
        // The pad takes the ramp's running slope along its depth; a tree basin the street's grade along the kerb.
        l.y = l.y + l.z * i.slope;
    }
    if (i.model == PR_CHAIN_SCREEN) {
        l.x = l.x + pr_ws_sag(l.z, local.y * i.scale.y, i);
    }
    return l;
}

fn pr_world(i: PrInstance, p: vec3<f32>, w: f32) -> vec3<f32> {
    if (PR_BIRDS && i.model == PR_HUMMINGBIRD) { return pr_bird_world(i, p, w); }
    if (pr_mallard(i)) {
        let t = pr_swim_phase(i);
        let center = vec3<f32>(0.84*cos(t),0.006*sin(t*7.0),1.16*sin(t));
        let neck = vec3<f32>(0.0,0.14,0.115)*w;
        let local = pr_waterbird_turn(i,t,p-neck,w) + pr_waterbird_turn(i,t,neck,0.0);
        return i.pos + pr_rot(i.yaw,center+local);
    }
    if (pr_blackbird(i) && w > 0.5) {
        let hip = vec3<f32>(0.0,0.039,0.0);
        let turned = pr_rot(i.yaw, (hip + pr_blackbird_turn(i,p-hip)) * i.scale);
        return i.pos + turned + vec3<f32>(0.0,dot(pr_veg_grad(i),turned.xz),0.0);
    }
    let r = pr_rot(i.yaw, pr_local(i, p));
    var o = i.pos + r + pr_wind(i, p, w);
    o.y = o.y + dot(pr_veg_grad(i), r.xz);
    let lean = pr_tree_lean(i);
    o.x = o.x + lean.x * r.y;
    o.z = o.z + lean.y * r.y;
    return o;
}

fn pr_world_leaf(i: PrInstance, p: vec3<f32>, uv: vec2<f32>, w: f32, is_leaf: bool) -> vec3<f32> {
    if (PR_BOX_MODEL != PR_NONE && i.model == PR_BOX_MODEL && is_leaf && w <= -2.0) {
        // Decode pack_bud. Scale the tree and the location of each bud, but
        // keep the blade's physical dimensions even under a narrow street fit.
        let word = bitcast<u32>(w);
        let unit = vec4<f32>(0.002, 0.003, 0.005, 0.001)[(word >> 27u) & 3u];
        let q = vec3<u32>(word, word >> 9u, word >> 18u) & vec3<u32>(511u);
        let delta = (vec3<f32>(q) - 256.0) * unit;
        let bud = p - delta;
        let bend = 0.6 * pow(clamp(bud.y * 0.1, 0.0, 1.0), 2.0);
        let free = smoothstep(0.03, 0.98, fract(uv.x * 4.0));
        return pr_world(i, bud, bend) + pr_rot(i.yaw, delta)
            + pr_leaf_wiggle(i, bud, uv, bend) * free;
    }
    if (is_leaf && w <= -1.0) {
        // Survey spray root and blade petiole follow the branch. Only the
        // outer half of a spray and the free end of a blade can flutter.
        let bend = -1.0 - w;
        let local = fract(uv * 4.0);
        let blade = all(uv > vec2<f32>(0.75));
// lsh:off+
        let free = select(max(0.0, 1.0 - 2.0 * local.y), max(0.0, local.x - 0.012), blade);
// lsh:end
// lsh:on+
        // (`--leaf-shapes`) a blade polygon maps one of 16 cells across the tile: its own length
        let free = select(max(0.0, 1.0 - 2.0 * local.y), max(0.0, (fract(local.x * 16.0) - 0.04) / 0.92), blade);
// lsh:end
        return pr_world(i, p, bend) + pr_leaf_wiggle(i, p, uv, bend) * free;
    }
    var world = pr_world(i, p, w);
    if (is_leaf) {
        world = world + pr_leaf_wiggle(i, p, uv, w);
    }
    return world;
}

// Bark and white cells share the foliage atlas. Its 1x1 alpha passes the
// leaf test everywhere. Keep at least eight samples across the quarter-width
// spray and grass tiles or the half-width botanical layers. Scale both axes
// together to retain anisotropy, even for a card viewed along its edge.
fn pr_card_filter(dx: vec2f, dy: vec2f, big: bool) -> f32 {
    let limit = select(0.0625, 0.03125, big);
    let span = max(dot(dx, dx), dot(dy, dy));
    if (span <= limit * limit) { return 1.0; }
    return limit * inverseSqrt(span);
}

// The verge tuft tapers at 24..56 m in every view of the same frame.
fn pr_verge_vertex(inst: PrInstance, pos: vec3f) -> vec3f {
    if (PR_VERGE_LIFE && inst.model == PR_VERGE_BASE + 6u) {
        let cam_d = distance(inst.pos, pr.cam.xyz);
        let keep = mix(1.0, 0.24, clamp((cam_d - 34.0) / 30.0, 0.0, 1.0));
        let thin_k = 1.0 - smoothstep(keep, keep + 0.12, inst.slope);
        let far_fade = 1.0 - smoothstep(24.0, 56.0, cam_d);
        let lh = thin_k * far_fade;
        return vec3<f32>(pos.x * mix(0.45, 1.0, lh), pos.y * lh, pos.z * mix(0.45, 1.0, lh));
    }
    return pos;
}

// Colour and velocity must query identical texels. Keep analytical survey
// blades and crown cores outside this helper. They have no texture mask.
fn pr_mask_alpha(
    atlas: texture_2d_array<f32>, albedo: texture_2d_array<f32>, smp: sampler,
    layer: i32, uv: vec2f, dx: vec2f, dy: vec2f, model: u32, world: vec3f,
    big: bool, botanical: bool, leaf: bool, bias: f32,
) -> f32 {
    var k = bias;
    if (PR_NANITE_FOLIAGE && (leaf || botanical)) {
        k *= pr_card_filter(dx, dy, big);
    }
    if (big) {
        if (pr_is_veg(model)) {
            // Thin grass blades start two mips sharper and soften into
            // the ground at distance. Sprigs keep their sharper profile.
            var sharpness = 0.25;
            if (model >= PR_VEG_BASE + PR_VEG_GRASS && model < PR_VEG_BASE + PR_VEG_ROCK) {
                sharpness = mix(0.25, 1.0, smoothstep(10.0, 40.0, distance(world, pr.cam.xyz)));
            }
            k *= sharpness;
        }
        return textureSampleGrad(atlas, smp, uv, layer, dx * k, dy * k).a;
    }
    if (botanical) { k *= 0.5; }
    return textureSampleGrad(albedo, smp, uv, layer, dx * k, dy * k).a;
}

// Share the exact silhouette between arbor lighting and velocity. Across a
// diagonal edge fwidth(alpha) can reach 2. A coverage ramp that wide gives
// fully transparent texels a nonzero chance to write depth and motion.
fn pr_arbor_coverage(a: f32, dx: vec3f, dy: vec3f, eye: vec3f, edge: vec2f) -> f32 {
    let width = max(fwidth(a), 1e-3);
    let normal = cross(dx, dy);
    if (PR_NANITE_FOLIAGE && (a <= 0.0 || dot(normal, normal) == 0.0 || dot(eye, eye) == 0.0)) {
        return 0.0;
    }
    let face = abs(dot(normalize(normal), normalize(eye)));
    return clamp((a - pr.lens.y) / width + 0.5, 0.0, 1.0) * smoothstep(edge.x, edge.y, face);
}
