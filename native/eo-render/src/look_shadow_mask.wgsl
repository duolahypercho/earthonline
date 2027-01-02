// Appended only when the camera uses authored UV0 alpha masks. Read
// GpuMaterial's 64 byte record directly from the shared city table.
struct SunMaterial {
    base: vec4f,
    emissive: vec4f,
    params: vec4f,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
}
@group(0) @binding(2) var<storage, read> materials: array<SunMaterial>;
@group(0) @binding(3) var sun_albedo: texture_2d_array<f32>;
@group(0) @binding(4) var sun_sampler: sampler;

struct SunVertex {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) layer: i32,
    @location(2) @interpolate(flat) cutoff: f32,
    @location(3) @interpolate(flat) aperture: u32,
}

@vertex
fn shadow_mask_vs(@location(0) pos: vec3f, @location(1) packed: u32, @builtin(instance_index) inst: u32) -> SunVertex {
    let obj = objects[inst];
    var v = SunVertex(shadow_clip(pos, obj.copy), vec2f(0.), -1, 0., 0u);
    let kind = obj.kind & 255u;
    if ((kind == 4u || kind == 9u || kind == 10u) && obj.material < arrayLength(&materials)) {
        let m = materials[obj.material];
        if ((m.flags & SUN_MASK_BITS) == SUN_MASK_BITS && (m.flags & SUN_BLEND_BIT) == 0u && m.layer >= 0) {
            // Positive half-float infinities and NaNs encode UV0+UV1
            // pair IDs. A missing atlas must never become a nonfinite UV.
            if ((packed & 0xfc000000u) == 0x7c000000u) {
                let id = packed & 0x03ffffffu;
                let record = u32(max(0., -m.emissive.w));
                if (id >= SUN_UV_PAIRS || record == 0u || record >= arrayLength(&materials) - 1u
                    || materials[record].layer >= -1 || materials[record + 1u].emissive.w == 21.) {
                    return v;
                }
                v.uv = pbr_uv_pair(id).xy;
            } else {
                v.uv = unpack2x16float(packed);
                v.aperture = u32(m.thin_absorption == SUN_APERTURE_PROFILE);
            }
            v.layer = m.layer;
            v.cutoff = m.base.a;
        }
    }
    return v;
}

@fragment
fn shadow_mask_fs(v: SunVertex) {
    let dx = dpdx(v.uv);
    let dy = dpdy(v.uv);
    if (v.layer >= 0 && u32(v.layer) < textureNumLayers(sun_albedo)) {
        var a: f32;
        if (v.aperture != 0u) {
            // A box mip of a repeating perforation can be uniformly above
            // cutoff. Match rt_covers at the ray through the texel center.
            a = textureSampleLevel(sun_albedo, sun_sampler, v.uv, v.layer, 0.).a;
        } else {
            a = textureSampleGrad(sun_albedo, sun_sampler, v.uv, v.layer, dx, dy).a;
        }
        if (a < v.cutoff) { discard; }
    }
}
