// Reuse ClProbes, cl_start and the composite winner. Eight 20-word
// candidates fit in the same space as sixteen clustered-light candidates.
var<private> vsm_tap_inside: bool;
var<private> vsm_tap_calls: u32;
var<private> vsm_tap_world: vec3f;
var<private> vsm_tap_ng: vec3f;
var<private> vsm_tap_mode: u32;
var<private> vsm_tap_addresses: u32;
var<private> vsm_tap_rejected: u32;
var<private> vsm_tap_mask: u32;
var<private> vsm_tap_cascade: f32;
var<private> vsm_tap_mixed: f32;
var<private> vsm_tap_returned: f32;

fn vsm_tap_export(n: vec4f, response: vec4f, cls: u32) {
    if (cl_index == 0u || u32(round(n.a * 3.)) != 2u) { return; }
    let i = cl_index - 1u;
    let row = atomicAdd(&cl_probes.taps[i].seen, 1u);
    if (row >= 8u) { return; }
    let b = 20u * row;
    cl_probes.taps[i].records[b] = bitcast<u32>(cl_depth);
    cl_probes.taps[i].records[b+1u] = cls;
    cl_probes.taps[i].records[b+2u] = vsm_tap_addresses;
    cl_probes.taps[i].records[b+3u] = vsm_tap_calls;
    for (var j = 0u; j < 3u; j++) {
        cl_probes.taps[i].records[b+4u+j] = bitcast<u32>(vsm_tap_world[j]);
        cl_probes.taps[i].records[b+10u+j] = bitcast<u32>(vsm_tap_ng[j]);
    }
    let normal = vec3u(round(clamp(n.xyz, vec3f(0.), vec3f(1.)) * 1023.));
    cl_probes.taps[i].records[b+7u] = normal.x | (normal.y << 10u) | (normal.z << 20u);
    cl_probes.taps[i].records[b+8u] = pack2x16float(response.xy);
    cl_probes.taps[i].records[b+9u] = pack2x16float(response.zw);
    cl_probes.taps[i].records[b+13u] = vsm_tap_mask;
    cl_probes.taps[i].records[b+14u] = vsm_tap_rejected;
    cl_probes.taps[i].records[b+15u] = bitcast<u32>(vsm_tap_cascade);
    cl_probes.taps[i].records[b+16u] = bitcast<u32>(vsm_tap_mixed);
    cl_probes.taps[i].records[b+17u] = bitcast<u32>(vsm_tap_returned);
    cl_probes.taps[i].records[b+18u] = vsm_tap_mode;
    cl_probes.taps[i].records[b+19u] = bitcast<u32>(look.key_dir.w);
}
