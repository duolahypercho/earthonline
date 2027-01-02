// Sparse native-resolution samples from two existing passes. The water
// fragment and the sky fragment share this buffer on explicit shots only.
struct HazeReceiver {
    water_count: atomic<u32>,
    resolve_count: atomic<u32>,
    water_rgb: vec2u,
    address: vec4u,
    hdr_glass: vec4f,
    scene_keep: vec4f,
    light_distance: vec4f,
    result_through: vec4f,
}
struct HazePixels {
    armed: vec4u,
    pixels: array<HazeReceiver,2304>,
}
@group(0) @binding(26) var<storage, read_write> hz_pixels: HazePixels;

fn hz_index(p: vec2u, size: vec2u) -> u32 {
    if (hz_pixels.armed.x == 0u || any(p >= size)) { return 2304u; }
    let step_px = (size + vec2u(63u,35u)) / vec2u(64u,36u);
    if (any(p % step_px != step_px / 2u)) { return 2304u; }
    let q = p / step_px;
    return q.x + q.y * 64u;
}

// hz:water
fn hz_sea(frag: vec4f, radiance: vec3f) {
    let p = vec2u(frag.xy);
    let n = hz_index(p, textureDimensions(w_depth));
    if (n >= 2304u) { return; }
    // Fragment writes can occur before depth testing. Match the water
    // pass's strict reverse-Z compare against its read-only attachment.
    if (!(frag.z > textureLoad(w_depth, vec2i(p), 0))) { return; }
    if (atomicAdd(&hz_pixels.pixels[n].water_count, 1u) == 0u) {
        hz_pixels.pixels[n].water_rgb = vec2u(pack2x16float(radiance.rg),
            pack2x16float(vec2f(radiance.b,1.)));
    }
}

// hz:resolve
var<private> hz_samples: u32;

fn hz_compose(p: vec2i, dims: vec2i, out_dims: vec2i, dist: f32, sea_t: f32,
              scene: vec3f, keep: f32, scatter: vec3f, resolved: vec3f) {
    let size = textureDimensions(rs_hdr);
    if (any(dims != out_dims) || any(vec2u(dims) != size)) { return; }
    let n = hz_index(vec2u(p), size);
    if (n >= 2304u) { return; }
    if (atomicAdd(&hz_pixels.pixels[n].resolve_count,1u) != 0u) { return; }
    let hdr = textureLoad(rs_hdr, p, 0).rgb;
    let pane = hz_pane(p, dims);
    let sea = select(0u,0x80000000u,sea_t < 1e8 && dist == sea_t);
    hz_pixels.pixels[n].address = vec4u(u32(p.x) | (u32(p.y) << 16u), skyu.flags.y,
        size.x | (size.y << 16u), hz_samples | sea);
    hz_pixels.pixels[n].hdr_glass = vec4f(hdr, pane.x);
    hz_pixels.pixels[n].scene_keep = vec4f(scene, keep);
    hz_pixels.pixels[n].light_distance = vec4f(scatter, dist);
    hz_pixels.pixels[n].result_through = vec4f(resolved, pane.y);
}

// hz:glass
// Read the front layer recorded by the selected inline trace. A second
// untracked blended surface or no opaque backing vetoes the entire pixel.
fn hz_pane(p: vec2i, size: vec2i) -> vec2f {
    let extent = vec2i(textureDimensions(rs_glass_hit));
    if (any(extent != size*vec2i(3,4)) && any(extent != size*4)) { return vec2f(0.); }
    let count = lr_pane_word(p, size, vec2i(0,2));
    let bg = lr_pane_word(p, size, vec2i(0,3));
    if (count == 0u || bg == 0xffffffffu) { return vec2f(0.); }
    let front = unpack2x16float(lr_pane_word(p, size, vec2i(1,1)) ^ 0xffff0000u);
    if (!(front.y > 0. && front.y < unpack2x16float(bg).y && front.x > 0. && front.x < 1.)) {
        return vec2f(0.);
    }
    return front.yx;
}
