// The key and gradients come from the original projected triangle. The
// address is only a hint. Collisions never authorize a different pixel.
fn uv0_cell(first: u32, pixel: u32) -> u32 {
    return first + (pixel % UV_CELLS) * (UV_WORDS - 1u);
}

// Put the claims together immediately ahead of the existing paint tags.
// Only those words need clearing. The payload is dead until republished.
fn uv0_claim(first: u32, pixel: u32) -> u32 {
    return first + (UV_WORDS - 1u) * UV_CELLS + pixel % UV_CELLS;
}

fn uv0_inputs(uv: vec2f, dx: vec2f, dy: vec2f) -> array<u32, 6> {
    return array<u32, 6>(bitcast<u32>(uv.x), bitcast<u32>(uv.y),
        bitcast<u32>(dx.x), bitcast<u32>(dx.y), bitcast<u32>(dy.x), bitcast<u32>(dy.y));
}

// BEGIN VISIBILITY
@group(2) @binding(2) var<storage, read_write> uv0_owners: array<atomic<u32>>;

fn uv0_capture(in: RasterVertex, key: u32, dx: vec2f, dy: vec2f) {
    if (vis_size.w == 0u) { return; }
    let m = materials[in.material];
    if (!uv0_supported(m)) { return; }
    // RESIDENT LOOKUP
    if (cc0_on(CC0_RUN_ON) && uv4k.w > 0.5 && uv4k.x >= 0.) { return; }
    let pixel = nanite_pixel_address(in.clip);
    let at = uv0_cell(vis_size.w, pixel);
    let claim = uv0_claim(vis_size.w, pixel);
    if (claim >= arrayLength(&uv0_owners)) { return; }
    let inputs = uv0_inputs(in.ft, dx, dy);
    for (var i = 0u; i < 6u; i++) {
        if ((inputs[i] & 0x7f800000u) == 0x7f800000u) { return; }
    }
    // A single writer across overdraw, ties and both culls. Never wait
    // for a lock. The next dispatch checks the actual final winner ID.
    if (!atomicCompareExchangeWeak(&uv0_owners[claim], 0u, pixel + 1u).exchanged) { return; }
    atomicStore(&uv0_owners[at], key);
    atomicStore(&uv0_owners[at + 1u], in.material);
    atomicStore(&uv0_owners[at + 2u], u32(m.layer));
    for (var i = 0u; i < 6u; i++) {
        atomicStore(&uv0_owners[at + 3u + i], inputs[i]);
    }
}

// BEGIN COMPUTE
@group(1) @binding(0) var kit_albedo: texture_2d_array<f32>;
@group(1) @binding(1) var kit_normal: texture_2d_array<f32>;
@group(1) @binding(2) var kit_orm: texture_2d_array<f32>;
@group(1) @binding(3) var kit_sampler: sampler;

fn uv0_resolve(pixel: u32, slot: u32, material: u32) {
    let first = info.scene.y >> 2u;
    if (first == 0u || (eligible[slot].y & 255u) != 4u || routes[eligible[slot].x] < 2u ||
        records[slot].x != eligible[slot].x || records[slot].y != material ||
        (records[slot].w & 0x80000000u) != 0u ||
        atomicLoad(&masks[overflow_word()]) != 0u) { return; }
    let at = uv0_cell(first, pixel);
    let claim = uv0_claim(first, pixel);
    if (claim >= arrayLength(&ownership) ||
        atomicLoad(&ownership[claim]) != pixel + 1u ||
        atomicLoad(&ownership[at]) != hits[pixel].x ||
        atomicLoad(&ownership[at + 1u]) != material) { return; }
    let layer = atomicLoad(&ownership[at + 2u]);
    if (layer >= textureNumLayers(kit_albedo) || layer >= textureNumLayers(kit_normal) ||
        layer >= textureNumLayers(kit_orm)) { return; }
    var inputs: array<f32, 6>;
    for (var i = 0u; i < 6u; i++) {
        inputs[i] = bitcast<f32>(atomicLoad(&ownership[at + 3u + i]));
    }
    let uv_base = vec2f(inputs[0], inputs[1]);
    let uv0_dx = vec2f(inputs[2], inputs[3]);
    let uv0_dy = vec2f(inputs[4], inputs[5]);
    let alb = textureSampleGrad(kit_albedo, kit_sampler, uv_base, i32(layer), uv0_dx, uv0_dy);
    let orm = textureSampleGrad(kit_orm, kit_sampler, uv_base, i32(layer), uv0_dx, uv0_dy);
    let normal = textureSampleGrad(kit_normal, kit_sampler, uv_base, i32(layer), uv0_dx, uv0_dy);
    for (var i = 0u; i < 4u; i++) {
        atomicStore(&ownership[at + 9u + i], bitcast<u32>(alb[i]));
        atomicStore(&ownership[at + 13u + i], bitcast<u32>(orm[i]));
        if (i < 3u) { atomicStore(&ownership[at + 17u + i], bitcast<u32>(normal[i])); }
    }
    atomicStore(&ownership[claim], 0x80000000u | (pixel + 1u));
    if ((info.scene.w & 2u) != 0u && arrayLength(&kit_audit) == arrayLength(&hits) + 32u) {
        // The low two mode bits are separate. A cell can be resolved
        // only once per camera, including when the late cull sees it again.
        atomicAdd(&kit_audit[2], 4u);
    }
}

// BEGIN CAMERA
struct WinnerMaps {
    state: u32,
    albedo: vec4f,
    orm: vec4f,
    normal: vec3f,
}

fn nanite_maps(point: vec2f, object_id: u32, material_id: u32, m: Material,
               uv: vec2f, dx: vec2f, dy: vec2f) -> WinnerMaps {
    var result = WinnerMaps();
    if (nanite_paint_key == 0u || !uv0_supported(m)) { return result; }
    let table = arrayLength(&nanite_owners) - 257u;
    let tag = table - 4u * (nanite_paint_key >> 8u);
    if (tag >= table || nanite_owners[tag + 1u] != object_id ||
        nanite_owners[tag + 2u] != material_id || nanite_owners[tag + 3u] != u32(m.layer) ||
        (nanite_owners[tag] & 0x80000000u) == 0u) { return result; }
    let first = nanite_owners[tag] & 0x7fffffffu;
    if (first == 0u || first >= tag || UV_WORDS * UV_CELLS > tag - first) { return result; }
    let pixel = u32(point.y) * nanite_owners[1] + u32(point.x);
    let at = uv0_cell(first, pixel);
    result.state = 2u; // An eligible slot can lose an address or have no hardware UV.
    if (nanite_owners[uv0_claim(first, pixel)] != (0x80000000u | (pixel + 1u)) || nanite_owners[at] != nanite_paint_key ||
        nanite_owners[at + 1u] != material_id || nanite_owners[at + 2u] != u32(m.layer)) { return result; }
    let inputs = uv0_inputs(uv, dx, dy);
    for (var i = 0u; i < 6u; i++) {
        if (nanite_owners[at + 3u + i] != inputs[i]) {
            result.state = 3u;
            return result;
        }
    }
    for (var i = 0u; i < 4u; i++) {
        result.albedo[i] = bitcast<f32>(nanite_owners[at + 9u + i]);
        result.orm[i] = bitcast<f32>(nanite_owners[at + 13u + i]);
        if (i < 3u) { result.normal[i] = bitcast<f32>(nanite_owners[at + 17u + i]); }
    }
    result.state = 1u;
    return result;
}
