// (`--car-sharp-reflections`; rt_mirror.rs) Exact mirror rays for the near, smooth, opaque
// surfaces: a car's lacquer and chrome first, and any other surface as smooth and as near.
// The part before `rm:pass` also goes into rt_reflect.wgsl's own module (the guard of its
// opaque trace); the rest is a module of its own over rt_reflect.wgsl's code and bindings.

// The traced scene holds each car as a coarser copy, which does not lie exactly on the drawn
// body. Where the copy lies outside the body a ray starts inside it, and the first thing it
// meets is the inside of its own copy's skin, black or in the car's colour.
// How far along the ray that skin has to reach (m), and how high over the body it may lie.
const RM_SHELL_REACH: f32 = 0.6;
const RM_SHELL_M: f32 = 0.10;

// The distance to skip along l so that the ray starts outside its own copy (0: nothing to
// skip). Only a vehicle's triangle met from its back, close over the receiver, is skipped.
// What another part of the car, another car or the street shows is a front face, so it stays.
fn rm_own_shell(world: vec3f, n: vec3f, o: vec3f, l: vec3f) -> f32 {
    var past = 0.0;
    // outside the loop: Metal has no way to assign a query, which a loop's own `var` asks for
    var rq: ray_query;
    for (var i = 0u; i < 3u; i++) {
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, past, RM_SHELL_REACH, o, l));
        while (rayQueryProceed(&rq)) {}
        let c = rayQueryGetCommittedIntersection(&rq);
        if (c.kind != RAY_QUERY_INTERSECTION_TRIANGLE || (c.instance_custom_data & RT_DYN_BIT) == 0u) { break; }
        let ib = (c.instance_custom_data & 0x7fffffu) * RT_DYN_INST_WORDS;
        if (rt_dyn[ib + 5u] != RT_DYN_KIND_VEHICLE) { break; }
        if (dot(o + l * c.t - world, n) > RM_SHELL_M) { break; }
        let gb = RT_DYN_GEO_BASE_W + (rt_dyn[ib + 4u] + c.geometry_index) * RT_DYN_GEO_WORDS;
        let ia = RT_DYN_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * c.primitive_index;
        // the copy's own normals point out of the body (rt_scene.wgsl reads its back faces so)
        var side = vec3f(0.0);
        let bary = vec3f(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics);
        for (var k = 0u; k < 3u; k++) {
            let v = rt_dyn[gb] + rt_dyn[ia + k];
            side += bary[k] * unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + v * 5u + 3u]).xyz;
        }
        if (dot(rt_proxy_normal(side, c.object_to_world, c.world_to_object), l) <= 0.0) { break; }
        past = c.t + 0.004;
        if (past >= RM_SHELL_REACH) { break; }
    }
    return past;
}
// rm:pass

// The eye's reach to its own head and shoulders (m).
const RM_OWN_HEAD_M: f32 = 0.55;

struct RmParams {
    // x the most pixels traced a frame, y the view (0 none, 1 what the ray met, 2 how far,
    // 3 its light, 4 the own-copy skips), z 1: count, w 1: skip the own copy
    limits: vec4u,
    // x full weight to this view depth (m), y none past it, z full weight to this roughness,
    // w none past it
    near: vec4f,
    // the pixel whose ray is written out
    probe: vec4u,
};

const RM_BINS: u32 = 64u;
const RM_COUNTS: u32 = 12u;

struct RmState {
    // pixels listed (it can pass the cap; the trace stops at the cap)
    count: atomic<u32>,
    // the view depth this frame's rays reach (the cap pulls it in)
    far_m: f32,
    // eligible pixels, estimated from every fourth
    eligible: u32,
    spare: u32,
    counts: array<atomic<u32>, RM_COUNTS>,
    probe: array<u32, 16>,
    bins: array<atomic<u32>, RM_BINS>,
    items: array<u32>,
};

@group(2) @binding(20) var<uniform> rm: RmParams;
@group(2) @binding(21) var<storage, read_write> rm_state: RmState;
@group(2) @binding(22) var<storage, read_write> rm_args: array<u32, 3>;

// Bins of equal ratio from half a metre to the reach, so a car that fills the screen still
// spreads over several.
fn rm_bin(vd: f32) -> u32 {
    let x = log(max(vd, 0.5) / 0.5) / log(rm.near.y / 0.5);
    return min(u32(x * f32(RM_BINS)), RM_BINS - 1u);
}

fn rm_bin_edge(x: f32) -> f32 {
    return 0.5 * pow(rm.near.y / 0.5, x / f32(RM_BINS));
}

// A mirror's glass, chrome and a polished wheel: smooth, and giving back most of the light (a
// lacquer gives back 4 to 5 %). They claim the cap first, whatever their depth: the cap pulls
// the reach in to the nearest surfaces, so from the seat the paint and panes took it and left a
// mirror cut along the reach's edge, or whole to the car's coarse map (flat blue, panes, bars,
// grain, no people). They are few pixels, and the rays' count is the cap's as before.
// (The trace's own test of a mirror below.)
const RM_FIRST_GIVES: f32 = 0.4;

// x the mirror ray's share at a pixel, y its view depth, z the depth it claims the cap at. People, glass, lakes and the sea keep
// their own paths, and a surface without a response keeps the raster's environment.
fn rm_share(px: vec2i) -> vec3f {
    let gn = textureLoad(rr_gb_n, px, 0);
    if (gn.a < 0.5 || gn.a >= RR_GLASS_ALPHA) { return vec3f(0.0); }
    let rough = textureLoad(rr_gb_c, px, 0).a;
    if (rough < 0.0 || rough >= rm.near.w) { return vec3f(0.0); }
    let c = rr_pos(px);
    let vd = dot(c.xyz, rr.fwd.xyz);
    if (c.w <= 0.0 || vd <= 0.0 || vd >= rm.near.y) { return vec3f(0.0); }
    let gd = textureLoad(rr_gb_d, px, 0).rgb;
    if (max(gd.r, max(gd.g, gd.b)) < 1e-3 || (lk_regional_view() && rr_is_sea(gn.xyz * 2.0 - 1.0))) { return vec3f(0.0); }
    return vec3f((1.0 - smoothstep(rm.near.z, rm.near.w, rough)) * (1.0 - smoothstep(rm.near.x, rm.near.y, vd)), vd, select(vd, 0.0, rough < 0.045 && min(gd.r, min(gd.g, gd.b)) > RM_FIRST_GIVES));
}

// 1. How many eligible pixels lie at each depth, from one pixel of every 2 x 2.
@compute @workgroup_size(8, 8)
fn rm_measure(@builtin(global_invocation_id) gid: vec3u) {
    let px = gid.xy * 2u;
    if (any(px >= rr.size.zw)) { return; }
    let s = rm_share(vec2i(px));
    if (s.x > 0.004) { atomicAdd(&rm_state.bins[rm_bin(s.z)], 4u); }
}

// 2. The depth the cap allows. It is a continuous function of this frame alone, so it neither
// flickers nor depends on the order the pixels are listed in.
@compute @workgroup_size(1)
fn rm_reach() {
    let room = 0.9 * f32(rm.limits.x);
    var far = rm.near.y;
    var sum = 0.0;
    for (var i = 0u; i < RM_BINS; i++) {
        let here = f32(atomicLoad(&rm_state.bins[i]));
        if (sum <= room && sum + here > room) { far = rm_bin_edge(f32(i) + (room - sum) / here); }
        sum += here;
    }
    rm_state.far_m = far;
    rm_state.eligible = u32(sum);
}

var<workgroup> rm_tile: array<u32, 64>;
var<workgroup> rm_tile_n: atomic<u32>;

// 3. List the pixels, a tile together, and clear what the composite reads at every pixel that
// is not glass.
@compute @workgroup_size(8, 8)
fn rm_list(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
    if (all(gid.xy < rr.size.zw)) {
        let px = vec2i(gid.xy);
        if (textureLoad(rr_gb_n, px, 0).a < RR_GLASS_ALPHA) { textureStore(rr_out_a, px, vec4f(0.0)); }
        let s = rm_share(px);
        if (s.x * rm_reach_share(s.z) > 0.004) {
            rm_tile[atomicAdd(&rm_tile_n, 1u)] = gid.x | (gid.y << 16u);
        }
    }
    workgroupBarrier();
    if (li != 0u) { return; }
    let n = atomicLoad(&rm_tile_n);
    if (n == 0u) { return; }
    let at = atomicAdd(&rm_state.count, n);
    for (var i = 0u; i < n && at + i < rm.limits.x; i++) { rm_state.items[at + i] = rm_tile[i]; }
}

// The fade before the depth the cap allows (1 where the cap does not bind).
fn rm_reach_share(vd: f32) -> f32 {
    let far = rm_state.far_m;
    return select(1.0 - smoothstep(0.7 * far, far, vd), 1.0, far >= rm.near.y);
}

// 4. The dispatch of the trace.
@compute @workgroup_size(1)
fn rm_dispatch() {
    rm_args[0] = (min(atomicLoad(&rm_state.count), rm.limits.x) + 63u) / 64u;
    rm_args[1] = 1u;
    rm_args[2] = 1u;
}

// N has 10 bits an axis: a step turns the reflection by about 0.2 degrees, several pixels. The
// mean of the neighbours on the same smooth surface gives the bits back.
fn rm_normal(px: vec2i) -> vec3f {
    let n = normalize(textureLoad(rr_gb_n, px, 0).xyz * 2.0 - 1.0);
    var sum = n;
    for (var i = 0; i < 12; i++) {
        let step = 1 + i / 4;
        let to = select(vec2i(step, 0), vec2i(0, step), (i & 1) == 1) * select(1, -1, (i & 2) == 2);
        let g = textureLoad(rr_gb_n, clamp(px + to, vec2i(0), vec2i(rr.size.zw) - 1), 0);
        let m = g.xyz * 2.0 - 1.0;
        if (g.a >= 0.5 && g.a < RR_GLASS_ALPHA && dot(m, n) > 0.9995 * length(m)) { sum += m; }
    }
    return normalize(sum);
}

// What a ray met: 0 sky, 1 street, 2 facade, 3 foliage, 4 person, 5 car, 6 glass, 7 water,
// 8 anything else.
fn rm_kind(h: RtHit) -> u32 {
    if (!h.hit) { return 0u; }
    if ((h.flags & RT_HF_WATER) != 0u) { return 7u; }
    if ((h.flags & RT_F_GLASS) != 0u) { return 6u; }
    if ((h.flags & RT_HF_STREET) != 0u) { return 1u; }
    if ((h.flags & RT_HF_FACADE) != 0u) { return 2u; }
    if ((h.flags & RT_HF_FOLIAGE) != 0u) { return 3u; }
    if ((h.flags & RT_HF_PERSON) != 0u) { return 4u; }
    if ((h.flags & (RT_HF_CAR_PAINT | RT_HF_HEADLIGHT | RT_HF_TAILLIGHT)) != 0u) { return 5u; }
    return 8u;
}

fn rm_kind_colour(kind: u32) -> vec3f {
    switch kind {
        case 0u: { return vec3f(0.10, 0.35, 1.00); }
        case 1u: { return vec3f(0.25, 0.25, 0.25); }
        case 2u: { return vec3f(1.00, 0.45, 0.05); }
        case 3u: { return vec3f(0.05, 0.70, 0.10); }
        case 4u: { return vec3f(1.00, 0.10, 0.80); }
        case 5u: { return vec3f(0.90, 0.02, 0.02); }
        case 6u: { return vec3f(0.05, 0.85, 0.85); }
        case 7u: { return vec3f(0.02, 0.05, 0.40); }
        default: { return vec3f(0.90, 0.90, 0.90); }
    }
}

// A mirror inside a cabin. The traced scene holds a car as a closed copy whose windows are solid
// too, so a ray from in there meets the inside of its own car and never the street behind.
// The car over the mirror, as its instance and 1 (0: none, a mirror out on the door): the first
// thing above and behind its glass is a vehicle's roof. (Not straight up: a saloon's mirror hangs
// ahead of the roof's front edge.)
const RM_ROOF_M: f32 = 0.9;
fn rm_cabin(o: vec3f, n: vec3f) -> u32 {
    let up = normalize(vec3f(0.0, 1.0, 0.0) + 0.7 * n);
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, 0.0, RM_ROOF_M, o, up));
    while (rayQueryProceed(&rq)) {}
    let c = rayQueryGetCommittedIntersection(&rq);
    if (c.kind != RAY_QUERY_INTERSECTION_TRIANGLE || (c.instance_custom_data & RT_DYN_BIT) == 0u) { return 0u; }
    let i = c.instance_custom_data & 0x7fffffu;
    return select(0u, i + 1u, rt_dyn[i * RT_DYN_INST_WORDS + 5u] == RT_DYN_KIND_VEHICLE);
}

// How far along l the ray leaves the car `own` (`rm_cabin`): past everything of it, so the mirror
// shows the street through the rear window, and through the seats and pillars round it.
const RM_CABIN_REACH: f32 = 14.0;
fn rm_leave_cabin(o: vec3f, l: vec3f, own: u32) -> f32 {
    var past = 0.0;
    var rq: ray_query;
    for (var i = 0u; i < 24u; i++) {
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, past, RM_CABIN_REACH, o, l));
        while (rayQueryProceed(&rq)) {}
        let c = rayQueryGetCommittedIntersection(&rq);
        if (c.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { break; }
        // the one looking is passed as the car is: a mirror's ray does not meet the head it is
        // seen by (the hair filled the inside mirror's near end, black)
        let mine = (c.instance_custom_data & RT_DYN_BIT) != 0u && (c.instance_custom_data & 0x7fffffu) + 1u == own;
        if (!mine && distance(o + l * c.t, rr.cam.xyz) >= RM_OWN_HEAD_M) { break; }
        past = c.t + 0.004;
    }
    return past;
}

// ---- A mirror at night ----
// What a ray brings back from the traced scene is its surfaces under their light. By night the
// sources are most of a mirror's picture, and the scene barely holds them: a car's lamp is a few
// triangles of its coarse copy at about the screen's white, a lit window is painted by the
// raster alone. A mirror's ray adds both, from the lamps the frame lists and the pane it met.
// By day neither runs.

// The radiance of a lamp's lens on screen (in screens' whites), its glare beside it, and its
// half width (m).
struct RmLamp { core: f32, halo: f32, radius: f32, lo: f32, hi: f32 };
fn rm_lamp_look(kind: u32) -> RmLamp {
    switch kind {
        // a head lamp: within some 60 degrees of its beam's way
        case 1u: { return RmLamp(12.0, 0.18, 0.07, 0.3, 0.8); }
        // a tail or stop lamp
        case 7u, 8u: { return RmLamp(3.0, 0.12, 0.08, 0.0, 0.5); }
        // a reverse lamp, a signal
        case 2u: { return RmLamp(2.5, 0.08, 0.04, -0.1, 0.4); }
        // a street lamp, its head from anywhere under it
        case 0u, 3u: { return RmLamp(6.0, 0.10, 0.18, -0.2, 0.2); }
        default: { return RmLamp(0.0, 0.0, 0.0, 0.0, 1.0); }
    }
}

// How far behind the first thing the ray met a lamp still shows: a lamp's listed place lies
// inside its own lens and body (m).
const RM_LAMP_DEPTH_M: f32 = 0.8;

// What the listed lamps show along the mirrored ray from `world`, to `reach` (m): each as a disc
// of its real angular size, no smaller than a pixel and a fifth, with a small glare round it.
// `vd` is the mirror's distance from the eye (a flat mirror shows a lamp as far as both ways).
fn rm_lamps(world: vec3f, l: vec3f, reach: f32, vd: f32) -> vec3f {
    let px = 0.8 / f32(rr.size.w);
    var sum = vec3f(0.0);
    let n = min(rt_local_count[0], min(u32(rt_water.lights.z + 0.5), 1024u));
    for (var i = 0u; i < n; i++) {
        let li = rt_fetch_local_light(i);
        let k = rm_lamp_look(li.kind);
        if (k.core <= 0.0 || li.intensity <= 0.0) { continue; }
        // (rt_dynamic_lights.rs) one entry that stands for a car's two lamps says how far to
        // either side of it they are
        let apart = select(0.0, li.pad, (li.kind == 1u || li.kind == 7u) && li.pad > 0.2 && li.pad < 1.5);
        let side = normalize(cross(li.dir, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-5, 0.0, 0.0)) * apart;
        for (var s = 0; s < select(1, 2, apart > 0.0); s++) {
            let to = li.pos + side * select(-1.0, 1.0, s == 0) - world;
            let t = dot(to, l);
            if (t < 0.5 || t > reach + RM_LAMP_DEPTH_M) { continue; }
            let d = t + vd;
            let size = k.radius / d;
            let shown = max(size, 1.2 * px);
            let off = length(to - l * t) / d;
            if (off > 6.0 * shown) { continue; }
            let facing = smoothstep(k.lo, k.hi, dot(li.dir, -l));
            // (smaller than it is shown, its light is spread over the wider disc)
            let fill = size / shown;
            let core = (1.0 - smoothstep(0.8 * shown, 1.2 * shown, off)) * min(4.0 * fill * fill, 1.0);
            let q = off / (2.0 * shown);
            let halo = (1.0 - smoothstep(3.0 * shown, 6.0 * shown, off)) * min(4.0 * fill * fill, 1.0) / (1.0 + q * q);
            let tint = li.color / max(max(li.color.r, max(li.color.g, li.color.b)), 1e-4);
            sum += tint * (facing * (k.core * core + k.halo * halo));
        }
    }
    return min(sum, vec3f(16.0)) / max(look.key.w, 0.15);
}

// The lit room behind a facade's pane the ray met: rooms of 3.1 m in storeys of 3.4 m, lit in
// runs (a household, a tenant) by the rooms' own dusk and occupancy, each in its lamp's colour
// and level, as `--traced-windows` lights them across a street (rt_reflect.wgsl). The raster
// picks its lit windows from the building's own vertex data, which a ray does not have: the
// share and the look agree, not the very window.
fn rm_room_light(p: vec3f, n: vec3f) -> vec3f {
    let dusk = clamp(look.rooms_env.x, 0.0, 1.0);
    if (dusk <= 0.0) { return vec3f(0.0); }
    let y_g = p.y - (look.cam_pos.y - 1.7);
    let along = dot(p, normalize(vec3f(-n.z, 0.0, n.x) + vec3f(1e-5, 0.0, 0.0)));
    let plane = floor(dot(p.xz, n.xz) * 0.25);
    let storey = floor(y_g / 3.4);
    let room = rm_hash(vec3f(floor(along / 3.1), storey, plane));
    let run_m = 3.1 * mix(2.0, 5.0, rm_hash(vec3f(storey, plane, 3.7)));
    let run = rm_hash(vec3f(floor((along + 17.0 * rm_hash(vec3f(plane, storey, 9.1))) / run_m), storey, plane + 0.5));
    let street = abs(y_g) < 4.6;
    let share = mix(0.28, 0.62, max(clamp(look.rooms_env.y, 0.0, 1.0) * 0.6, clamp(look.rooms_work.x, 0.0, 1.0)));
    let chance = select(select(0.07, 0.88, run < share), max(clamp(look.rooms_env.z, 0.0, 1.0), 0.70), street);
    if (fract(room * 17.9) >= chance) { return vec3f(0.0); }
    let warm = fract(room * 5.3);
    let col = select(select(select(vec3f(0.93, 0.99, 0.96), vec3f(1.0, 0.95, 0.84), warm < 0.86), vec3f(1.04, 0.90, 0.72), warm < 0.66), vec3f(1.08, 0.84, 0.60), warm < 0.36);
    let lum = select(0.34, 0.55, street) * exp2(mix(-1.4, 0.9, fract(room * 23.3)));
    return col * (lum * dusk / max(look.key.w, 0.15));
}

fn rm_hash(c: vec3f) -> f32 {
    return fract(sin(dot(c, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
}

// 5. One mirror ray a listed pixel.
@compute @workgroup_size(64)
fn rm_trace(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= min(atomicLoad(&rm_state.count), rm.limits.x)) { return; }
    let item = rm_state.items[gid.x];
    let px = vec2i(i32(item & 0xffffu), i32(item >> 16u));
    let s = rm_share(px);
    let share = s.x * rm_reach_share(s.z);
    let gc = textureLoad(rr_gb_c, px, 0);
    let gd = textureLoad(rr_gb_d, px, 0);
    let c = rr_pos(px);
    let v = normalize(-c.xyz);
    var n = rm_normal(px);
    if (dot(n, v) < 0.0) { n = -n; }
    let l = reflect(-v, n);
    let world = c.xyz + rr.cam.xyz;
    var o = world + n * (min(rr.params.x, max(0.003, s.y * 0.004)) + rr.params.y * s.y);
    var past = 0.0;
    // silvered glass (agents_draw.wgsl AG_MIRROR_ROUGH and AG_MIRROR_R): smoother and brighter than
    // any lacquer or chrome (look_light.wgsl keeps every roughness at 0.04 or more in play)
    let glass_mirror = gc.a < 0.045 && min(gd.r, min(gd.g, gd.b)) > 0.4;
    if (glass_mirror) {
        let own = rm_cabin(o, n);
        if (own != 0u) { o += l * rm_leave_cabin(o, l, own); }
    }
    if (rm.limits.w != 0u) { past = rm_own_shell(world, n, o, l); }
    o += l * past;
    let hit = rt_hit(o, l, 0.0, rr.fwd.w);
    var rad: vec3f;
    if (hit.hit) {
// sf:DYNAMIC_LIGHTING+
        // a car met by a mirror's ray: its paint without the hit's open-sky coat (in a street
        // the body mirrors the walls, and every car read blue), then the lacquer's own 4 % head
        // on, rising at the edge, of what one more ray along it meets
        // and a pane the same (its hit's coat was the open sky too: every window read bright blue;
        // a lit window at night is not in that coat and stays)
        let lacquered = glass_mirror && (hit.flags & (RT_HF_CAR_PAINT | RT_F_GLASS)) != 0u && (hit.flags & (RT_HF_HEADLIGHT | RT_HF_TAILLIGHT)) == 0u;
        let f0 = select(0.04, 0.08, (hit.flags & RT_F_GLASS) != 0u);
        rad = rr_bounced_hit(hit, o, l, !lacquered);
        if (lacquered) {
            let at = o + l * hit.t + hit.n * 0.02;
            let along = reflect(l, hit.n);
            let fresnel = f0 + (1.0 - f0) * pow(1.0 - saturate(dot(hit.n, -l)), 5.0);
            let second = rt_hit(at, along, 0.02, rr.fwd.w);
            var seen: vec3f;
            if (second.hit) { seen = rr_bounced_hit(second, at, along, false); } else { seen = rr_eval_miss(at, hit.n, at, along, 0.0, gd.a * 4.0).rgb; }
            rad = mix(rad, max(seen, vec3f(0.0)), fresnel);
        }
// sf:!DYNAMIC_LIGHTING&!RT_REFINE+
        rad = rt_hit_light(hit, o, l, rr.params.z, 2.0 * rr.fwd.w);
// sf:!DYNAMIC_LIGHTING&RT_REFINE+
        rad = rt_hit_light(hit, o, l, rr.params.z, 2.0 * rr.fwd.w, 1.0);
// sf:end
    } else {
        rad = rr_eval_miss(world, n, o, l, gc.a, gd.a * 4.0).rgb;
    }
    // By day a house front can come back with no light at all: its hit's light from all round is
    // the probes' (rr_bounced_hit), and a probe behind a wall gives a recess none, though it
    // counts as covered. Such a wall showed as hard black strips. It gets the sky the uncovered
    // hit gets, by what it sees of it, and never under a quarter: the street throws that much
    // back into a recess (an estimate).
    if (glass_mirror && hit.hit && look.sun.y > 0.05 && (hit.flags & (RT_HF_FACADE | RT_HF_STREET)) != 0u && lk_luma(rad) < 0.01 / max(look.key.w, 0.15)) {
        let at = o + l * hit.t + hit.n * 0.01;
        let sky = rr.params.z * max(rt_sun_visible(at, normalize(hit.n + vec3f(0.0, 1.0, 0.0)), rr.fwd.w), 0.25);
// sf:!RT_REFINE+
        rad = max(rad, rt_hit_light(hit, o, l, sky, 2.0 * rr.fwd.w));
// sf:RT_REFINE+
        rad = max(rad, rt_hit_light(hit, o, l, sky, 2.0 * rr.fwd.w, 1.0));
// sf:end
    }
    if (glass_mirror && look.sun.y < 0.05) {
        var reach = rr.fwd.w;
        if (hit.hit) {
            let at = o + l * hit.t;
            reach = dot(at - world, l);
            if ((hit.flags & (RT_F_GLASS | RT_HF_FACADE)) == (RT_F_GLASS | RT_HF_FACADE)) { rad += rm_room_light(at, hit.n); }
        }
        rad += rm_lamps(world, l, reach, s.y);
    }
    rad = max(rad, vec3f(0.0));
    if (any(rad != rad)) { rad = vec3f(0.0); }
    let white = 1.0 / max(look.key.w, 0.15);
    let y = lk_luma(rad);
    rad *= min(1.0, 32.0 * white / max(y, 1e-6));
    if (rm.limits.z != 0u) {
        let kind = rm_kind(hit);
        atomicAdd(&rm_state.counts[kind], 1u);
        if (past > 0.0) { atomicAdd(&rm_state.counts[9], 1u); }
        if (y < 0.02 * white) { atomicAdd(&rm_state.counts[10], 1u); }
        if (hit.hit && hit.t < 1.0) { atomicAdd(&rm_state.counts[11], 1u); }
        if (all(vec2u(px) == rm.probe.xy)) {
            rm_state.probe = array<u32, 16>(
                1u, kind, bitcast<u32>(hit.t + past), bitcast<u32>(past),
                bitcast<u32>(rad.r), bitcast<u32>(rad.g), bitcast<u32>(rad.b), hit.flags,
                bitcast<u32>(hit.albedo.r), bitcast<u32>(hit.albedo.g), bitcast<u32>(hit.albedo.b), bitcast<u32>(gc.a),
                bitcast<u32>(l.x), bitcast<u32>(l.y), bitcast<u32>(l.z), bitcast<u32>(s.y));
        }
    }
    var out = vec4f(rad, share);
    switch rm.limits.y {
        case 1u: { out = vec4f(rm_kind_colour(rm_kind(hit)) * white, 1.0); }
        case 2u: {
            let t = select(0.0, 1.0 - log2(1.0 + hit.t + past) / log2(1.0 + rr.fwd.w), hit.hit);
            out = vec4f(vec3f(t) * white, 1.0);
        }
        case 3u: { out = vec4f(rad, 1.0); }
        case 4u: { out = vec4f(select(vec3f(0.03), vec3f(1.0, 0.85, 0.0), past > 0.0) * white, 1.0); }
        default: {}
    }
    textureStore(rr_out_a, px, out);
}
