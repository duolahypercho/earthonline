// Earth prop adapter for compacted brick hits. The three marker vertices
// share a zero-based indirect instance number. Each instance is one pixel.
fn pr_brick_point_tag(sway: f32) -> bool {
    let key = bitcast<u32>(sway);
    return PR_FIG && key >= 0x5e000000u && key <= 0x5e000002u;
}

// Both the header and its two output pointers are absolute lamp word offsets.
// Only point draws carry the marker, so ordinary figs need no extra trailer.
fn pr_brick_point_at(ii: u32, shadow: bool) -> u32 {
    let header = pr_lamps[arrayLength(&pr_lamps) - 2u];
    return pr_lamps[header + select(0u, 1u, shadow)] + 32u * ii;
}

// NDC axes in units of one pixel. Only the winning sample centre is inside.
// Mirror the triangle for a back-facing source, preserving its footprint.
fn pr_brick_point_delta(sway: f32, front: bool) -> vec2f {
    let corner = bitcast<u32>(sway) & 3u;
    if (corner == 2u) { return vec2f(0., 0.5); }
    return vec2f(select(-0.5, 0.5, (corner == 1u) == front), -0.5);
}

fn pr_brick_point_clip(at: u32, delta: vec2f) -> vec4f {
    let centre = pr_fig_vec(at);
    let pixel = bitcast<vec2f>(vec2u(pr_lamps[at + 4u], pr_lamps[at + 5u]));
    return vec4f(centre.xy + delta * pixel, centre.z, 1.);
}

// The resolver has already posed this sample. Use the regular fig surface
// contract, including linear colour, signed tangent, and zero extra sway.
fn pr_brick_point_vertex(at: u32) -> PrFigVertex {
    let normal = vec4f(pr_fig_vec(at + 12u), 1.);
    let tangent = vec4f(pr_fig_vec(at + 15u), bitcast<f32>(pr_lamps[at + 18u]));
    let tint = vec4f(pr_fig_vec(at + 19u), bitcast<f32>(pr_lamps[at + 22u]));
    let uv = bitcast<vec2f>(vec2u(pr_lamps[at + 23u], pr_lamps[at + 24u]));
    let surface = PrPageVertex(pr_fig_vec(at + 6u), normal, uv, tint, pr_lamps[at + 3u], 0.);
    return PrFigVertex(surface, tangent);
}
