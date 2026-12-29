// Blender 5.3, sRGB display, AgX view, Look None. Values in the table are
// encoded for Rec.1886. Interpolate there, before returning to linear light.
const AGX_ACTIVE = true;
@group(0) @binding(12) var<storage, read> agx_cube: array<vec4f>;

fn agx_linear(rgb: vec3f) -> vec3f {
    // Linear Rec.709 -> Linear FilmLight E-Gamut. OCIO allocation spans
    // -10 to +15 stops relative to 0.18. Only the table coordinates clamp.
    let eg = mat3x3f(vec3f(.55937113, .07622071, .06552671),
                    vec3f(.30478335, .78797177, .16454675),
                    vec3f(.13584556, .13580747, .76992650)) * rgb;
    let uvw = saturate((log2(max(eg, vec3f(1e-12))) + 12.47393) / 25.) * 56.;
    let cell = min(vec3u(uvw), vec3u(55));
    let f = uvw - vec3f(cell);
    // The six tetrahedra share the cell diagonal. Break ties x, y, z.
    var hi = select(1u, 0u, f.x >= f.y);
    var lo = 1u - hi;
    hi = select(hi, 2u, f.z > f[hi]);
    lo = select(lo, 2u, f.z <= f[lo]);
    let mid = 3u - hi - lo;
    let stride = vec3u(1u, 57u, 3249u);
    let base = cell.x + 57u * (cell.y + 57u * cell.z);
    let far = base + 3307u;
    let v = (1. - f[hi]) * agx_cube[base].rgb
          + (f[hi] - f[mid]) * agx_cube[base + stride[hi]].rgb
          + (f[mid] - f[lo]) * agx_cube[far - stride[lo]].rgb
          + f[lo] * agx_cube[far].rgb;
    return pow(max(v, vec3f(0.)), vec3f(2.4));
}
