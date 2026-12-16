// Depth-only pass of the far layer's cells into the far sun shadow map
// (far_shadow.rs): the far layer's own vertex layout (position, and the
// building's LOD group at location 1), the entry index in first_instance as
// hlod_draw.wgsl has it, one ring's view-projection (dynamic uniform offset).
// A neighbourhood cell casts every building it holds; a district casts only
// the buildings whose own cell is not resident (the cell casts those), so
// every building is in the map once (far_shadow_cull.wgsl keeps their
// footprint prisms out while the far layer holds them). No fragment stage.

struct ShadowView {
    view_proj: mat4x4<f32>,
    copy_step: vec4<f32>,
};

struct HlCell {
    min: vec3<f32>,
    layer_base: u32,
    max: vec3<f32>,
    flags: u32,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    cell: u32,
};

@group(0) @binding(0) var<uniform> sv: ShadowView;
@group(0) @binding(1) var<storage, read> fs_cells: array<HlCell>;
@group(0) @binding(2) var<storage, read> fs_map: array<u32>;
@group(0) @binding(3) var<storage, read> fs_flags: array<u32>;

@vertex
fn far_cell_vs(@location(0) pos: vec3<f32>, @location(1) grp: u32, @builtin(instance_index) entry: u32) -> @builtin(position) vec4<f32> {
    if ((fs_cells[entry].flags & 2u) != 0u) {
        let c = fs_map[grp];
        if (c != 0xffffffffu && (fs_flags[c] & 1u) != 0u) {
            return vec4<f32>(2.0, 2.0, 2.0, 1.0); // its cell casts it
        }
    }
    return sv.view_proj * vec4<f32>(pos, 1.0);
}
// sf:BOUNCE_COLOR+

// (`--bounce-color`, far_shadow.rs) ring 1 with its albedo layer (far_shadow_albedo.wgsl
// says why): a cell's wall colour (its vertex word's rgb, sRGB as hlod_draw.wgsl decodes
// it); a district's wall over the opaque share and the pane (FA_PANE_ALBEDO, written by
// far_shadow.rs) over its window share (the uv word's byte 2, hlod_draw.wgsl `glass`).
// A cell's baked pages are not read here: the wall colour stands for its facade.
struct FcOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) albedo: vec4<f32>,
};

@vertex
fn far_cell_albedo_vs(@location(0) pos: vec3<f32>, @location(1) grp: u32, @location(2) col: u32, @location(3) uvw: u32, @builtin(instance_index) entry: u32) -> FcOut {
    var out: FcOut;
    // (far_cell_vs's position: an entry point is not callable)
    out.clip = sv.view_proj * vec4<f32>(pos, 1.0);
    if ((fs_cells[entry].flags & 2u) != 0u) {
        let cc = fs_map[grp];
        if (cc != 0xffffffffu && (fs_flags[cc] & 1u) != 0u) {
            out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // its cell casts it
        }
    }
    let c = unpack4x8unorm(col).rgb;
    var rho = select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
    if ((((col >> 24u) & 255u) & 4u) != 0u) {
        rho = mix(rho, FA_PANE_ALBEDO, f32((uvw >> 16u) & 255u) / 255.0);
    }
    out.albedo = vec4<f32>(rho, 1.0);
    return out;
}

@fragment
fn far_cell_albedo_fs(in: FcOut) -> @location(0) vec4<f32> {
    return in.albedo;
}
// sf:end
