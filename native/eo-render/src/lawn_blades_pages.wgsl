// A tuft is a deformed instance of a small procedural cluster. Both cuts
// share the source record, including its PBR sample and world-locked seed.
struct GrassProjection {
    vp: mat4x4f,
    eye_near: vec4f,
    forward_focal: vec4f,
    shape: vec4u, // stride in vec4s, capacity, detail page slot or MISSING
}
@group(0) @binding(0) var<uniform> grass_view: GrassProjection;
@group(0) @binding(1) var<storage, read> roots: array<vec4f>;
@group(0) @binding(2) var<storage, read> emitted: array<u32>;
@group(0) @binding(3) var<storage, read_write> cuts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> sources: array<u32>;

fn grass_record(i: u32, root: vec4f, first: u32) {
    let capacity = grass_view.shape.y;
    let eye = grass_view.eye_near.xyz;
    let center = root.xyz + vec3f(0.0, 0.5 * root.w, 0.0) - eye;
    let scales = projected_edge_scales(center, 0.25 + 2.0 * root.w, grass_view.forward_focal.xyz, grass_view.eye_near.w);
    // The parent omits one intermediate bend sample. Allow for tip sway
    // as well as blade height. The floor and petals keep their source faces.
    let error_m = 0.14 * root.w + 0.009;
    let wants_detail = nanite_cut(scales, grass_view.forward_focal.w, error_m, 0.0);
    let fine = wants_detail && grass_view.shape.z != 0xffffffffu;
    let cut = select(0u, 1u, fine);
    let slot = atomicAdd(&cuts[first + cut * 5u + 1u], 1u);
    sources[cut * capacity + slot] = i;
}

@compute @workgroup_size(64)
fn grass_select(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= min(emitted[1], grass_view.shape.y)) { return; }
    grass_record(id.x, roots[id.x * grass_view.shape.x], 0u);
}

// After all caster draws, compact only the camera IDs. Never reject a
// shadow because its source root is behind a camera-facing occluder.
struct HzbInfo { screen: vec4f }
@group(1) @binding(0) var hzb: texture_2d<f32>;
@group(1) @binding(1) var<uniform> grass_screen: HzbInfo;

@compute @workgroup_size(64)
fn grass_camera(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= min(emitted[1], grass_view.shape.y)) { return; }
    let root = roots[id.x * grass_view.shape.x];
    let extent = vec3f(0.35 + 2.0 * root.w);
    if (distance(grass_view.eye_near.xyz, root.xyz) > 14.0 &&
        hzb_occluded(root.xyz - extent, root.xyz + extent, grass_view.vp, grass_screen.screen.xy)) { return; }
    grass_record(id.x, root, 10u);
}
