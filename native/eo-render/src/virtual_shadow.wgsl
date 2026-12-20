// One sample per 8x8 block of current opaque depth. The voting window
// uses the same world-aligned cells as the next frame's lookup.
@group(0) @binding(0) var<uniform> receiver: Look;
@group(0) @binding(1) var camera_depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> requests: array<atomic<u32>, 128>;

@compute @workgroup_size(8, 8)
fn request_pages(@builtin(global_invocation_id) tid: vec3u) {
    let px = tid.xy * 8u + 4u;
    let dims = vec2u(vec2f(receiver.lx[60].w, receiver.lx[61].w));
    if (any(px >= dims)) { return; }
    let depth = textureLoad(camera_depth, vec2i(px), 0);
    if (depth <= 0.) { return; }
    let ndc = (vec2f(px) + 0.5) / vec2f(dims) * vec2f(2., -2.) + vec2f(-1., 1.);
    let h = receiver.inv_view_proj * vec4f(ndc, depth, 1.);
    let rel = h.xyz / h.w;
    let dist = length(rel);
    if (dist > 18.) { return; }
    let p = rel + receiver.cam_pos.xyz;
    let xy = vec2f(dot(p, receiver.lx[60].xyz), dot(p, receiver.lx[61].xyz));
    for (var level = 0u; level < 2u; level++) {
        let far = level == 1u;
        if ((far && dist < 7.) || (!far && dist >= 9.)) { continue; }
        let span = select(receiver.lx[59].z, receiver.lx[59].w, far);
        let origin = select(receiver.lx[62].xy, receiver.lx[62].zw, far);
        let cell = floor(xy / span) - origin;
        if (all(cell >= vec2f(0.)) && all(cell < vec2f(8.))) {
            atomicAdd(&requests[select(0u, 64u, far) + u32(cell.x) + 8u * u32(cell.y)], 1u);
        }
    }
}

// A scissored far-plane draw clears only one tile, leaving other pages intact.
@vertex
fn clear_page(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(select(-1., 3., id == 1u), select(-1., 3., id == 2u), 1., 1.);
}
