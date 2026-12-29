// (`--car-damage`, CM11's drawing) A dented car's vertices follow its crash cage
// (Docs/CAR-MATERIALS-PLAN.md 11.4; agents_dents.rs; eo-agents automotive::dent_stream).
// Appended after agents_common.wgsl, and each agent vertex stage spliced to call
// `ag_dent` before it poses the vertex (`agents_dents::splice`), only when the library
// holds dent weights: without them none of this is in any module, and every agent
// pipeline's layout is as before.
//
// A vertex moves by its four cage points' offsets, weighted (`v' = v + sum w_i d_i`), held
// off the tyres, and its normal turns with the offset's gradient there (`J = sum w_i J_i`):
// `n' = cof(I + J) n`.

// The weights: the mesh table first (four meshes a row; each mesh's first row, 0: none),
// then four words a vertex (cage point in the low 16 bits, unorm16 weight in the high 16).
@group(2) @binding(15) var<storage, read> ag_dent_weights: array<vec4<u32>>;
// The dented cars this frame: one word an agent (four a row: its block's first row,
// 0: not dented), then the blocks (eo-agents dent_stream `car_block`): a header row, the
// tyres (a row each: centre and radius; then their half widths), three rows a cage point
// (offset xyz and J00; J01 J02 J10 J11; J12 J20 J21 J22), then the car's crash marks
// (eo-agents feed::DamageMark, four rows each: read by the colour stage, agents_marks.wgsl). A
// car scuffed but not dented has a block of no cage points.
@group(2) @binding(16) var<storage, read> ag_dent_cars: array<vec4<u32>>;

// agents.rs `AgParams::misc.z` bit 24: some drawn car is dented this frame (none: no load at all).
const AG_DENTS_LIVE: u32 = 16777216u;
// eo-agents dent_stream `BLOCK_HEADER_ROWS`: the header and the tyres.
const AG_DENT_HEAD: u32 = 6u;

// How deep `q` lies in a tyre (centre and radius `c`, half width `h`): the lesser of its
// depths through the tread and through the side wall (0 or less: outside).
fn ag_dent_in_tyre(q: vec3<f32>, c: vec4<f32>, h: f32) -> f32 {
    let r = q - c.xyz;
    return min(c.w - length(r.yz), h - abs(r.x));
}

// (CM11's second known fault: a panel next to a wheel passed through it; the wheels stay
// rigid) A move `d` from `p` that would take it deeper into a tyre than it lay at rest is
// slid along the tyre's nearest face (its tread or side wall) until it is no deeper, keeping
// the part of the move along that face (eo-agents dent_stream `clamp_to_wheels`, per vertex).
fn ag_dent_tyres(block: u32, p: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let half = bitcast<vec4<f32>>(ag_dent_cars[block + 5u]);
    var o = d;
    // Two passes: sliding clear of one tyre can only meet another if the solids overlap.
    for (var turn = 0u; turn < 2u; turn = turn + 1u) {
        for (var i = 0u; i < 4u; i = i + 1u) {
            let c = bitcast<vec4<f32>>(ag_dent_cars[block + 1u + i]);
            if (c.w <= 0.0) {
                continue;
            }
            let q = p + o;
            let rest = max(ag_dent_in_tyre(p, c, half[i]), 0.0);
            if (ag_dent_in_tyre(q, c, half[i]) <= rest) {
                continue;
            }
            let r = q - c.xyz;
            let radial = c.w - length(r.yz);
            let side = half[i] - abs(r.x);
            let excess = min(radial, side) - rest;
            if (excess <= 0.0) {
                continue;
            }
            let ryz = length(r.yz);
            if (radial <= side && ryz > 1e-5) {
                o += vec3<f32>(0.0, r.y, r.z) * (excess / ryz);
            } else {
                let push = max(side - rest, 0.0);
                o.x += select(push, -push, r.x < 0.0);
            }
        }
    }
    return o;
}

// A front wheel a hard hit reached (`wi` 0 or 1, its pivot `piv`; the header's last word holds
// each one's bend): leant in at the top, toed out and set back, after its spin and steer.
fn ag_dent_wheel(entry: u32, wi: u32, piv: vec3<f32>, q: ptr<function, vec3<f32>>, n: ptr<function, vec3<f32>>) {
    if ((ag.misc.z & AG_DENTS_LIVE) == 0u || wi > 1u) {
        return;
    }
    let agent = entry & 0x0fffffffu;
    let block = ag_dent_cars[agent >> 2u][agent & 3u];
    if (block == 0u) {
        return;
    }
    let bent = f32((ag_dent_cars[block].w >> (16u * wi)) & 0xffffu) * (1.0 / 65535.0);
    if (bent <= 0.0) {
        return;
    }
    let side = sign(piv.x);
    let lean = side * 0.19 * bent;
    let toe = side * 0.16 * bent;
    for (var k = 0u; k < 2u; k = k + 1u) {
        var v = select(*q, *n, k == 1u);
        v = vec3<f32>(v.x * cos(lean) - v.y * sin(lean), v.x * sin(lean) + v.y * cos(lean), v.z);
        v = vec3<f32>(v.x * cos(toe) + v.z * sin(toe), v.y, -v.x * sin(toe) + v.z * cos(toe));
        if (k == 0u) {
            *q = v + vec3<f32>(0.0, 0.0, -0.07 * bent);
        } else {
            *n = v;
        }
    }
}

fn ag_dent(entry: u32, vid: u32, p: ptr<function, vec3<f32>>, n: ptr<function, vec3<f32>>) {
    if ((ag.misc.z & AG_DENTS_LIVE) == 0u) {
        return;
    }
    let agent = entry & 0x0fffffffu;
    let block = ag_dent_cars[agent >> 2u][agent & 3u];
    if (block == 0u) {
        return;
    }
    // (CM11's marks) a scuffed car with no dent: a block of no cage points
    if (ag_dent_cars[block].x == 0u) {
        return;
    }
    let mesh = ag_models[ag_agents[agent].model].meshes[entry >> 28u];
    let first = ag_dent_weights[mesh >> 2u][mesh & 3u];
    if (first == 0u) {
        return;
    }
    let w = ag_dent_weights[first + u32(i32(vid) - ag_meshes[mesh].base_vertex)];
    var d = vec3<f32>(0.0);
    var j0 = vec3<f32>(0.0);
    var j1 = vec3<f32>(0.0);
    var j2 = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let wt = f32(w[k] >> 16u) * (1.0 / 65535.0);
        if (wt > 0.0) {
            let at = block + AG_DENT_HEAD + (w[k] & 0xffffu) * 3u;
            let a = bitcast<vec4<f32>>(ag_dent_cars[at]);
            let b = bitcast<vec4<f32>>(ag_dent_cars[at + 1u]);
            let c = bitcast<vec4<f32>>(ag_dent_cars[at + 2u]);
            d = d + wt * a.xyz;
            j0 = j0 + wt * vec3<f32>(a.w, b.x, b.y);
            j1 = j1 + wt * vec3<f32>(b.z, b.w, c.x);
            j2 = j2 + wt * c.yzw;
        }
    }
    // (a vertex the dents leave: as it was, to the bit; the normal's division would round)
    if (all(d == vec3<f32>(0.0)) && all(j0 == vec3<f32>(0.0)) && all(j1 == vec3<f32>(0.0)) && all(j2 == vec3<f32>(0.0))) {
        return;
    }
    if (any(d != vec3<f32>(0.0))) {
        d = ag_dent_tyres(block, *p, d);
    }
    *p = *p + d;
    // F = I + J by columns; cof(F) n = (f1 x f2) n.x + (f2 x f0) n.y + (f0 x f1) n.z, at n's length.
    let f0 = vec3<f32>(1.0 + j0.x, j1.x, j2.x);
    let f1 = vec3<f32>(j0.y, 1.0 + j1.y, j2.y);
    let f2 = vec3<f32>(j0.z, j1.z, 1.0 + j2.z);
    let m = *n;
    let turned = cross(f1, f2) * m.x + cross(f2, f0) * m.y + cross(f0, f1) * m.z;
    let l = length(turned);
    if (l > 1e-6) {
        *n = turned * (length(m) / l);
    }
}
