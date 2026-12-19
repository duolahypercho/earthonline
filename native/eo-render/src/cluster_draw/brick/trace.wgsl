// Compose with draw::shader() rebound to group 0 binding 0, PR_FIG enabled,
// assembly/skin.wgsl and rigid_vegetation/draw.wgsl. The palette in pr_lamps
// is the bind pose during setup and the current pose during a prefix refresh.
struct Params {
    source: vec4u, // first PropVertex, wood count, expanded count, write count
    bases: vec4u,  // first rt_dyn word, refresh, hero layers, reserved
}

// props_lib::PropMaterial, 64 bytes. The registered base already contains
// the pigment correction for the rachis and petiole.
struct PrMaterial {
    base: vec4f,
    emissive: vec4f,
    params: vec4f,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
}

@group(0) @binding(1) var<storage, read> vertices: array<u32>;
@group(0) @binding(2) var<storage, read_write> rt_dyn: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read> pr_materials: array<PrMaterial>;
@group(0) @binding(5) var pr_hero_albedo: texture_2d_array<f32>;
@group(0) @binding(6) var pr_hero_orm: texture_2d_array<f32>;
@group(0) @binding(7) var kit_sampler: sampler;
@group(0) @binding(8) var<storage, read> vertex_order: array<u32>;

// Inverse of rt_scene.wgsl's rt_srgb. The BC7 sRGB view samples in linear light.
fn trace_srgb(linear_rgb: vec3f) -> vec3f {
    let c = saturate(linear_rgb);
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308));
}

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
    let n = id.x;
    let src = params.source;
    let base = params.bases.x;
    if (n >= src.w || src.w > src.z || n >= arrayLength(&vertex_order)
        || base >= arrayLength(&rt_dyn) || n >= (arrayLength(&rt_dyn) - base) / 5u) {
        return;
    }
    // Only the cross-joint prefix is skinned again. The other BLASes
    // keep their bind-pose vertices and move with their TLAS instances.
    let v = vertex_order[n];
    if (v >= src.z || (params.bases.y != 0u && v >= src.y)) { return; }

    // TraceSource::vertex expands the same repeated blade template as the
    // camera. No visible-instance prefix is needed for a tree-local vertex.
    var local = v;
    var batch = 0u;
    if (v >= src.y) {
        let root = pr_fig_start();
        let span = pr_lamps[root] * pr_lamps[root + 2u];
        if (span == 0u) { return; }
        batch = (v - src.y) / span;
        if (batch >= pr_lamps[root + 1u]) { return; }
        local = src.y + (v - src.y) % span;
    }
    let count = arrayLength(&vertices) / 8u;
    if (src.x >= count || local >= count - src.x) { return; }
    let s = 8u * (src.x + local);
    let input = PrPageVertex(
        bitcast<vec3f>(vec3u(vertices[s], vertices[s + 1u], vertices[s + 2u])),
        unpack4x8snorm(vertices[s + 3u]), unpack2x16unorm(vertices[s + 4u]),
        unpack4x8unorm(vertices[s + 5u]), vertices[s + 6u], bitcast<f32>(vertices[s + 7u]));
    if (!pr_fig_tag(input.sway) || input.material >= arrayLength(&pr_materials)) { return; }
    let surface = pr_fig_vertex(input, batch, false).surface;
    let m = pr_materials[surface.material];

    // Admitted fig materials use negative one-based hero slots for both
    // bark and opaque blades. The ordinary m.layer addresses a different atlas.
    let layer = i32(-m.params.w + 0.5) - 1;
    if (layer < 0 || u32(layer) >= params.bases.z) { return; }
    let albedo = textureSampleLevel(pr_hero_albedo, kit_sampler, surface.uv, layer, 0.0);
    let orm = textureSampleLevel(pr_hero_orm, kit_sampler, surface.uv, layer, 0.0);
    let color = trace_srgb(surface.color.rgb * m.base.rgb * albedo.rgb);
    let rough = clamp(orm.g, 0.04, 1.0); // finish_orm with zero flattening

    let out_at = base + 5u * n;
    let xyz = bitcast<vec3u>(surface.pos);
    rt_dyn[out_at] = xyz.x;
    rt_dyn[out_at + 1u] = xyz.y;
    rt_dyn[out_at + 2u] = xyz.z;
    rt_dyn[out_at + 3u] = pack4x8snorm(vec4f(surface.normal.xyz, rough));
    rt_dyn[out_at + 4u] = pack4x8unorm(vec4f(color, 0.0));
}
