// Sparse, native-pixel witnesses. A draw can execute before depth rejection.
// Accept a candidate only after joining its depth and half-float color to
// the opaque HDR and depth read by the existing camera resolve.
struct TerrainCandidate {
    surface: vec4u, // depth, packed RG, packed B, sky frame
    ids: vec4u,     // object, material, kind, number of light evaluations
    point_sun: vec4f,
    normal_sky: vec4f,
    anchor: vec4f,  // displaced xz, far weight, layer (-1 when not read)
    sky: vec4f,     // irradiance, packed lower and upper link masks
    bounce: vec4f,  // added irradiance, ground weight
}
struct TerrainPixel {
    count: atomic<u32>,
    resolves: atomic<u32>,
    pixel: vec2u,
    winner: vec4u,
    candidates: array<TerrainCandidate, 6>,
}
struct TerrainSamples {
    armed: vec4u,
    pixels: array<TerrainPixel, 5184>,
}

fn tr_index(p: vec2u) -> u32 {
    let size = tr_pixels.armed.yz;
    if (tr_pixels.armed.x == 0u || any(p >= size)) { return 5184u; }
    let stride_px = (size + vec2u(95u,53u)) / vec2u(96u,54u);
    if (any(p % stride_px != stride_px / 2u)) { return 5184u; }
    let q = p / stride_px;
    return q.x + q.y * 96u;
}

fn tr_identity(depth: f32, color: vec3f) -> vec4u {
    return vec4u(bitcast<u32>(depth), pack2x16float(color.rg),
        pack2x16float(vec2f(color.b, 0.)), skyu.flags.y);
}

// tr:draw
@group(1) @binding(33) var<storage, read_write> tr_pixels: TerrainSamples;
var<private> tr_lit: u32;
var<private> tr_sun: f32 = -1.;
var<private> tr_sky: f32 = -1.;
var<private> tr_ambient: vec3f;
var<private> tr_bounce: vec4f;
var<private> tr_anchor: vec4f = vec4f(0., 0., 0., -1.);
var<private> tr_links: u32;
var<private> tr_sampling: bool;

fn tr_record(i: VOut, color: vec4f) {
    if (frame.copy_step.z > 0.5 || (objects[i.object].kind & 256u) != 0u) { return; }
    let n = tr_index(vec2u(i.clip.xy));
    if (n >= 5184u) { return; }
    let tap = atomicAdd(&tr_pixels.pixels[n].count, 1u);
    if (tap >= 6u) { return; }
    tr_pixels.pixels[n].candidates[tap] = TerrainCandidate(
        tr_identity(i.clip.z, color.rgb),
        vec4u(i.object, i.material, objects[i.object].kind & 255u, tr_lit),
        vec4f(i.world, tr_sun), vec4f(normalize(i.normal), tr_sky),
        tr_anchor, vec4f(tr_ambient, f32(tr_links)), tr_bounce);
}

// tr:sky
@group(0) @binding(26) var<storage, read_write> tr_pixels: TerrainSamples;
fn tr_winner(p: vec2i, dims: vec2i, out_dims: vec2i, depth: f32) {
    if (any(dims != out_dims) || any(vec2u(dims) != textureDimensions(rs_hdr))
        || any(vec2u(dims) != tr_pixels.armed.yz)) { return; }
    let n = tr_index(vec2u(p));
    if (n >= 5184u || atomicAdd(&tr_pixels.pixels[n].resolves, 1u) != 0u) { return; }
    tr_pixels.pixels[n].pixel = vec2u(p);
    tr_pixels.pixels[n].winner = tr_identity(depth, textureLoad(rs_hdr, p, 0).rgb);
}
