// Only in fixed clustered reference draws. Keep the fragment candidates until
// the composite supplies the winning depth. A late depth test can discard a
// storage-writing fragment even on the opaque path.
struct ClTap {
    x: u32,
    y: u32,
    seen: atomic<u32>,
    records: array<u32, 160>, // 16 rows of ten words
}
struct ClProbes {
    count: u32,
    frame_low: u32,
    frame_high: u32,
    taps: array<ClTap, 32>,
}
@group(1) @binding(33) var<storage, read_write> cl_probes: ClProbes;
var<private> cl_index: u32;
var<private> cl_depth: f32;
var<private> cl_inside: bool;
var<private> cl_terms: u32;
var<private> cl_base: vec3f;
var<private> cl_interior: vec3f;
var<private> cl_scale: f32;
var<private> cl_submitted: bool;

fn cl_start(clip: vec4f) {
    let xy = vec2u(clip.xy);
    for (var i = 0u; i < cl_probes.count; i++) {
        if (cl_probes.taps[i].x == xy.x && cl_probes.taps[i].y == xy.y) {
            cl_index = i + 1u;
            cl_depth = clip.z;
            break;
        }
    }
}

// Return the original BRDF operand. The lamp lookup, attenuation, shadow,
// transmission and material evaluation above this point are never replayed.
fn cl_operand(d: vec3f, power: vec3f, local: bool, eligible: bool) -> vec3f {
    if (cl_inside && eligible) {
        cl_terms++;
        if (local) { cl_interior += power * d; }
        else { cl_base += power * d; }
    }
    return d;
}

fn cl_gain(s: f32) -> f32 {
    cl_scale *= s;
    return s;
}

fn cl_export(n: vec4f, response: vec4f, cls: u32) {
    // Match the tag after the RGB10A2 store. Neither a car nor a city
    // fragment may be used as evidence for an opaque person (or vice versa).
    let expected = select(2u, 1u, cls == 4u);
    if (cl_index == 0u || !cl_submitted || u32(round(n.a * 3.)) != expected) { return; }
    let i = cl_index - 1u;
    let row = atomicAdd(&cl_probes.taps[i].seen, 1u);
    if (row >= 16u) { return; }
    let b = 10u * row;
    cl_probes.taps[i].records[b] = bitcast<u32>(cl_depth);
    cl_probes.taps[i].records[b+1u] = cls;
    cl_probes.taps[i].records[b+2u] = cl_terms;
    cl_probes.taps[i].records[b+3u] = bitcast<u32>(cl_scale);
    for (var j = 0u; j < 3u; j++) {
        cl_probes.taps[i].records[b+4u+j] = bitcast<u32>(cl_base[j]);
    }
    let normal = vec3u(round(clamp(n.xyz, vec3f(0.), vec3f(1.)) * 1023.));
    cl_probes.taps[i].records[b+7u] = normal.x | (normal.y << 10u) | (normal.z << 20u);
    cl_probes.taps[i].records[b+8u] = pack2x16float(response.xy);
    cl_probes.taps[i].records[b+9u] = pack2x16float(response.zw);
}
