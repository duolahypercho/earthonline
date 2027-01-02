// The observed tap belongs to a single invocation in each card. Open
// the record around the base lighting call only. The second sky endpoint
// and subsequent transport queries must not replace these observations.
var<private> lc_lamp_start: u32;
var<private> lc_lamp_route: u32;
var<private> lc_lamp_source: vec3u;

fn lc_lamp_begin(id: vec3u, address: u32, h: RtHit) {
    if (lc.settings.y == 0u || any(id.xy != lr_probe_texel(vec2u(2u)))) { return; }
    let row = 13u * id.z;
    lc.lamp_taps[row] = vec4u(id.z + 1u, address, h.card.zw);
    lc_lamp_start = row + 1u;
    // An unselected key, fill or residual must never inherit an old ray.
    lc.lamp_taps[row + 1u] = vec4u(0u);
    lc.lamp_taps[row + 5u] = vec4u(0u);
    lc.lamp_taps[row + 9u] = vec4u(0u);
}

fn lc_record_lamp(rank: u32, a: RtLamp, end_m: f32, visibility: f32) {
    if (lc_lamp_start == 0u) { return; }
    let i = lc_lamp_start + 4u * rank;
    let clip = look.view_proj_rel * vec4f(a.pos - look.cam_pos.xyz, 1.);
    lc.lamp_taps[i] = vec4u(a.lc_source, bitcast<u32>(visibility));
    lc.lamp_taps[i+1u] = bitcast<vec4u>(vec4f(a.pos, end_m));
    lc.lamp_taps[i+2u] = bitcast<vec4u>(clip);
    lc.lamp_taps[i+3u] = bitcast<vec4u>(vec4f(a.rgb, a.power));
}
