// One wardrobe for the live and baked poses. Linear fabric reflectances.
// 8 bits for a top, 7 for trousers, 5 for footwear and 4 for the fabric cut.
const CLOSET_TOP = array<vec3<f32>, 16>(
    vec3(0.048, 0.060, 0.089), vec3(0.155, 0.255, 0.390), // ink, chambray
    vec3(0.042, 0.171, 0.157), vec3(0.188, 0.256, 0.141), // spruce, sage
    vec3(0.357, 0.102, 0.058), vec3(0.546, 0.314, 0.067), // rust, ochre
    vec3(0.265, 0.043, 0.066), vec3(0.358, 0.194, 0.219), // wine, rose
    vec3(0.510, 0.435, 0.334), vec3(0.638, 0.615, 0.550), // oatmeal, ivory
    vec3(0.214, 0.232, 0.242), vec3(0.048, 0.046, 0.044), // marl, charcoal
    vec3(0.056, 0.115, 0.269), vec3(0.187, 0.099, 0.176), // indigo, plum
    vec3(0.271, 0.134, 0.070), vec3(0.104, 0.153, 0.111)  // saddle, moss
);
const CLOSET_BOTTOM = array<vec3<f32>, 8>(
    vec3(0.033, 0.037, 0.046), vec3(0.043, 0.071, 0.124),
    vec3(0.086, 0.126, 0.181), vec3(0.175, 0.222, 0.270),
    vec3(0.165, 0.154, 0.125), vec3(0.276, 0.207, 0.134),
    vec3(0.103, 0.116, 0.078), vec3(0.104, 0.091, 0.084)
);
const CLOSET_SHOE = array<vec3<f32>, 8>(
    vec3(0.034, 0.031, 0.028), vec3(0.109, 0.054, 0.034),
    vec3(0.234, 0.121, 0.058), vec3(0.127, 0.037, 0.031),
    vec3(0.353, 0.319, 0.268), vec3(0.544, 0.532, 0.496),
    vec3(0.062, 0.075, 0.099), vec3(0.131, 0.136, 0.141)
);

fn cloth_line(x: f32, width: f32, aa: f32) -> f32 {
    return 1.0 - smoothstep(width - aa, width + aa, abs(fract(x + 0.5) - 0.5));
}

// uv is the 2x2 clothing atlas. Bind coordinates in metres keep stripes in
// place as arms bend and the torso turns. Fade fine threads before aliasing.
fn dress_cloth(base: vec3<f32>, code: u32, uv: vec2<f32>, p: vec3<f32>, dist: f32) -> vec3<f32> {
    let lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
    let value = clamp(sqrt(lum * 5.5), 0.24, 1.42);
    if (uv.y >= 0.5) {
        let shoe = CLOSET_SHOE[(code >> 15u) & 7u] * (0.72 + 0.17 * f32((code >> 18u) & 3u));
        return mix(base, shoe * value, 0.78);
    }
    if (uv.x >= 0.5) {
        let lower = CLOSET_BOTTOM[(code >> 8u) & 7u] * (0.62 + 0.056 * f32((code >> 11u) & 15u));
        return mix(base, lower * value, 0.87);
    }
    let kind = code >> 20u;
    var dye = CLOSET_TOP[code & 15u] * (0.64 + 0.05 * f32((code >> 4u) & 15u));
    if (kind < 7u) {
        // Plain fabrics range from a cool wash to a warm, sun-faded finish.
        let warmth = f32(kind) - 3.0;
        dye *= vec3(1.0 + warmth * 0.056, 1.0, 1.0 - warmth * 0.060);
    } else {
        let fade = 1.0 - smoothstep(6.0, 17.0, dist);
        let aa = clamp(dist * 0.013, 0.012, 0.20);
        let pale = vec3(0.625, 0.576, 0.474);
        let contrast = select(pale, vec3(0.038, 0.055, 0.081), dye.g > 0.26);
        if (kind < 10u) {
            let freq = 5.5 + f32(kind - 7u) * 5.0;
            let stripe = cloth_line(p.y * freq, select(0.19, 0.085, kind > 7u), aa);
            dye = mix(dye, contrast, stripe * fade * 0.56);
        } else if (kind < 14u) {
            let coord = vec2(p.x + 0.55 * p.z, p.y) * (8.0 + 2.4 * f32(kind - 10u));
            let band = vec2(cloth_line(coord.x, 0.22, aa), cloth_line(coord.y, 0.22, aa));
            let pin = max(cloth_line(coord.x + 0.38, 0.035, aa), cloth_line(coord.y + 0.38, 0.035, aa));
            let check = select(0.65, 0.14, kind >= 12u);
            dye *= 1.0 - fade * check * (band.x + band.y) * 0.50;
            dye = mix(dye, contrast, pin * fade * 0.32);
        } else {
            let panel = select(abs(p.y - 1.26) - 0.065, 1.33 - p.y, kind == 15u);
            dye = mix(dye, contrast, 0.72 * (1.0 - smoothstep(-0.004, 0.004, panel)));
        }
    }
    // Preserve the shaded folds and bright trim of the base cloth.
    return mix(base, dye * value, 0.92 - 0.58 * smoothstep(0.52, 0.86, lum));
}

// All fine detail is tied to the neutral surface. Limit it to close portraits.
fn skin_grain(p: vec3<f32>) -> f32 {
    var q = fract(floor(p * 950.0) * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// Neutral pose millimetres. The UV projection and tile borders match
// rowan_skin.rs and humans/skin.rs. Use the screen footprint for filtering
// even in telephoto views where distance is a poor estimate of pixel size.
struct ComplexionTile {
    uv: vec2f,
    layer: i32,
    lod: f32,
}

// The close-up head owns the last quarter of the bottom swatch row.
// Its top-down UVs stay continuous across tiles, even during expressions.
fn generated_atlas(uv: vec2f) -> bool {
    return all(uv > vec2f(0.75)) && all(uv < vec2f(1.0));
}

fn generated_head_tile(uv: vec2f, start: i32, dx: vec2f, dy: vec2f) -> ComplexionTile {
    let coord = (uv - vec2f(0.75)) * (4.0 * 8.0);
    let tile = vec2i(floor(coord));
    let tile_uv = (fract(coord) * 248.0 + 4.0) / 256.0;
    // Filter with the continuous chart derivatives, never the wrapped tile UV.
    let footprint = max(length(dx), length(dy)) * (4.0 * 8.0 * 248.0);
    let lod = min(3.0, log2(max(1.0, footprint)));
    return ComplexionTile(tile_uv, start + 4 + tile.x + 8 * tile.y, lod);
}

fn complexion_tile(p: vec3f, start: i32, footprint: f32) -> ComplexionTile {
    let uv = vec2((p.x + 0.094) / 0.188, (1.743 - p.y) / 0.220);
    let coord = clamp(uv, vec2(0.001), vec2(0.999)) * 2.0;
    let tile = vec2<i32>(floor(coord));
    let tile_uv = (fract(coord) * 248.0 + 4.0) / 256.0;
    let lod = clamp(log2(max(footprint*2450.0, 1.0)), 0.0, 3.0);
    return ComplexionTile(tile_uv, start+tile.x+2*tile.y, lod);
}

// The mapping uses metric deformation gradients, not the constant colour
// swatch UVs. The gradient therefore rotates and stretches with the face.
// The last channel carries an independent, zero-centred oil variation.
fn face_relief(p: vec3f, start: i32, footprint: f32, n: vec3f, view: vec3f,
               dx: vec3f, dy: vec3f, rest_x: vec3f, rest_y: vec3f) -> vec4f {
    let fade = smoothstep(0.035, 0.084, p.z) * (1.0 - smoothstep(0.0011,0.0035,footprint))
             * smoothstep(0.14,0.42,dot(n,view));
    if (fade < 0.001) { return vec4f(n,0.0); }
    let tile = complexion_tile(p, start, footprint);
    let xy = textureSampleLevel(kit_normal, kit_sampler, tile.uv, tile.layer, tile.lod).rg * 2.0 - 1.0;
    let oil = textureSampleLevel(kit_orm, kit_sampler, tile.uv, tile.layer, tile.lod).g;
    let rx = cross(dy,n);
    let ry = cross(n,dx);
    let det = dot(rx,dx);
    let slope = (rx * dot(xy,rest_x.xy) + ry * dot(xy,rest_y.xy)) *
                (sign(det) / max(abs(det),1.0e-12));
    // Suppress subpixel pits before a distant face becomes a sparkling dot.
    let weight = fade * (1.0 - smoothstep(0.00037,0.00125,footprint));
    let delta = slope * min(weight, 0.22 * inverseSqrt(max(dot(slope,slope),1.0e-10)));
    return vec4f(normalize(n + delta), fade * (oil - 0.5));
}

// Resting corner, upper and lower margin and blink arc, in metres.
// Use the fitted orbital spacing of this head for both skin and motion.
fn fitted_lids(u: f32, side: f32, height_scale: f32) -> vec4f {
    let lake = exp(-pow(abs(u + 0.98) / 0.14, 2.0));
    let corner = 1.65753 + 0.00094*u + 0.00012*side - 0.00018*lake;
    let opening = pow(max(0.0, 1.0 - u*u), 0.70 - 0.115*u - 0.22*lake)
                * (0.001 * height_scale);
    let a = (vec3f(u) - vec3f(-0.785,-0.24,0.52)) / vec3f(0.209,0.265,0.255);
    let b = (vec2f(u) - vec2f(-0.70,0.43)) / vec2f(0.18,0.31);
    let upper = 4.88 - 1.84*u - 0.68*u*u - 0.06*side
              + dot(exp(-a*a), vec3f(-1.46,0.20+0.08*side,-0.30));
    let lower = -4.21 - 1.32*u + 0.44*u*u + 0.03*side
              + dot(exp(-b*b), vec2f(0.32,-0.12));
    return vec4f(corner, corner+opening*upper, corner+opening*lower,
                 pow(max(0.0, 1.0-u*u), 0.77));
}

fn complexion(p: vec3<f32>, base: vec3<f32>, start: i32, footprint: f32, fitted: bool, bare: f32) -> vec3<f32> {
    let front = smoothstep(0.023, 0.063, p.z);
    let amount = front * (1.0 - smoothstep(0.004, 0.009, footprint));
    if (amount < 0.001) { return base; }
    let tile = complexion_tile(p, start, footprint);
    let texel = textureSampleLevel(kit_albedo, kit_sampler, tile.uv, tile.layer, tile.lod).rgb;
    // The shared plate is neutral at its rim (193,137,108 sRGB).
    // Project relative pigment changes without replacing the wearer's tint.
    let pigment = select(texel, base * texel / vec3f(0.5333,0.2502,0.1500), fitted);
    let jaw = p.y - 0.036 * clamp((abs(p.x)/0.188-0.12)/0.28,0.0,1.0);
    let clean = bare * (1.0 - smoothstep(1.603,1.616,jaw));
    return mix(base, pigment * vec3(0.88,0.94,1.0), amount * (1.0-clean));
}

fn face_tone(p: vec3<f32>, footprint: f32, code: u32, mapped: bool, relief: bool) -> vec3<f32> {
    let uv = vec2(abs(p.x), p.y - 1.535);
    let eye = (uv - vec2(0.034, 0.121)) * vec2(37.0, 68.0);
    let cheek = (uv - vec2(0.054, 0.088)) * vec2(31.0, 44.0);
    let flush = max(0.0, 1.0-dot(cheek,cheek));
    let socket = max(0.0, 1.0-dot(eye,eye));
    let beard = select(0.0, 1.0-smoothstep(0.012,0.055,uv.y-uv.x*0.36), !mapped && (code & 3u) == 1u);
    let detail = 1.0-smoothstep(0.0006,0.0018,footprint);
    let grain = select((skin_grain(p)-0.5) * detail, 0.0, relief);
    let front = smoothstep(0.025, 0.096, p.z);
    let tint = (vec3(1.0) - socket*vec3(0.24,0.30,0.27) + flush*vec3(0.018,-0.052,-0.055))
        * (vec3(1.0) - beard*vec3(0.24,0.18,0.13));
    return mix(vec3(1.0),tint,front) * (1.0+grain*(0.12+0.29*beard));
}

fn hair_fibres(p: vec3<f32>, footprint: f32) -> f32 {
    let h = p.y - 1.72;
    let crown = smoothstep(-0.052,0.071,h);
    let sweep = h + 3.95*p.x*p.x - 0.25*p.x + p.z*0.39;
    let u = mix(p.x + 0.18*h + p.z, sweep, crown);
    let phase = u + 0.0013*sin(146.0*p.z+59.0*h) + 0.00046*sin(270.0*p.x+73.0*h);
    let bands = sin(1552.0*phase+1.5*cos(281.0*u))*0.25 + 0.18*sin(826.0*phase);
    let fibre = 0.31*sin(6126.0*phase + sin(984.0*u));
    return max(0.25, 0.80 + 0.40*crown + bands*(1.0-smoothstep(0.0011,0.0028,footprint))
        + fibre*(1.0-smoothstep(0.00025,0.00085,footprint)));
}

fn fabric_thread(p: vec3<f32>, footprint: f32) -> f32 {
    let weave = vec2(p.x + p.z * 0.62, p.y + 0.23*p.x) * 3391.0;
    let thread = sin(weave.x)*cos(weave.y) + 0.4*sin(weave.x-weave.y);
    return 1.0 + 0.087*thread*(1.0-smoothstep(0.00035,0.0012,footprint));
}

// Redistribute the key over small skin features. Normalising by (1+w)^2
// preserves the integral of the cosine lobe. Leave bounced and local light
// alone and cap subtraction where a contact shadow has occluded the key.
fn skin_diffusion(lit: vec3<f32>, s: Surface, visibility: f32) -> vec3<f32> {
    let nl = dot(s.n, look.key_dir.xyz);
    let width = vec3(0.48,0.37,0.31);
    let band = 1.0 + width;
    let wrap = max(vec3(0.0), vec3(nl) + width) / (band * band);
    let key = s.albedo * look.key.xyz * (visibility / LK_PI);
    let redistributed = (wrap - vec3(max(nl, 0.0))) * key;
    return lit + max(-0.24*lit, 0.83*redistributed);
}

// ---- (`--skin-real`, at launch; agents.rs `specialize_skin_real`) a generated person's skin ----
// Skin's reflectance (linear), its colour at luminance 1. On the screen it has to come out as the
// colour chart's two skin patches (ColorChecker 1 and 2, sRGB 115 82 68 and 194 150 130), whose red
// is 2.0 and 1.8 times their green. The view's contrast curve deepens a colour, the darker the more
// (measured in the game, 27 Dec 2026: those very ratios came out as 2.4 in the sun and 3.6 to 4.1
// in a car's shade, a sunburn), so these are paler: 2.1 in the sun, 2.0 to 2.6 in the shade.
const SKIN_CHROMA_DEEP = vec3<f32>(1.471, 0.892, 0.686);
const SKIN_CHROMA_FAIR = vec3<f32>(1.374, 0.916, 0.733);

// The head's, hands' and arms' swatches (eo-agents humans.rs); nothing else is stored there.
fn skin_real_swatch(uv: vec2f) -> bool {
    return uv.x < 0.25 && uv.y > 0.25;
}

fn skin_real_tone(c: vec3<f32>) -> vec3<f32> {
    let raw = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    // no skin reflects much over 0.42
    let y = select(raw, 0.3 + 0.12 * (1.0 - exp(-(raw - 0.3) / 0.12)), raw > 0.3);
    return mix(SKIN_CHROMA_DEEP, SKIN_CHROMA_FAIR, clamp((y - 0.10) / 0.25, 0.0, 1.0)) * y; // (the patches' own luminances)
}

fn skin_real_bump(n: vec3<f32>, q: vec3<f32>, strength: f32) -> vec3<f32> {
    let t = normalize(cross(n, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-4, 0.0, 0.0));
    let b = cross(n, t);
    let h = pp_real_vnoise(q);
    let slope = vec2<f32>(pp_real_vnoise(q + t * 0.35), pp_real_vnoise(q + b * 0.35)) - vec2<f32>(h);
    return normalize(n - (t * slope.x + b * slope.y) * strength);
}

// Colour, shine and relief that change from place to place, all from the bind pose's place
// (metres). `footprint` the pixel's size on it (m): each size of detail leaves before it
// would shimmer. `cooked` the swatch's roughness: a nail keeps its own shine.
fn skin_real(given: Surface, p: vec3<f32>, footprint: f32, cooked: f32) -> Surface {
    var s = given;
    let fine = 1.0 - smoothstep(0.0007, 0.002, footprint);
    let middle = 1.0 - smoothstep(0.002, 0.006, footprint);
    let broad = 1.0 - smoothstep(0.008, 0.03, footprint);
    let blood = (pp_real_vnoise(p * 55.0) - 0.5) * broad;
    let freckle = (pp_real_vnoise(p * 190.0 + vec3<f32>(7.1, 3.3, 9.7)) - 0.5) * middle;
    s.albedo *= vec3<f32>(1.0) + blood * vec3<f32>(0.12, -0.03, -0.04) + freckle * vec3<f32>(0.10);
    if (cooked < 0.45) {
        return s;
    }
    let head = smoothstep(1.50, 1.54, p.y);
    let front = head * smoothstep(0.05, 0.09, p.z);
    let cheek = front * max(0.0, 1.0 - length((vec2<f32>(abs(p.x), p.y) - vec2<f32>(0.048, 1.622)) * vec2<f32>(36.0, 44.0)));
    let nose = front * max(0.0, 1.0 - length((p.xy - vec2<f32>(0.0, 1.628)) * vec2<f32>(55.0, 36.0)));
    let forehead = front * max(0.0, 1.0 - length((p.xy - vec2<f32>(0.0, 1.697)) * vec2<f32>(20.0, 30.0)));
    let ear = head * smoothstep(0.064, 0.074, abs(p.x)) * smoothstep(1.595, 1.615, p.y) * smoothstep(1.69, 1.665, p.y);
    // the hands, held out low in the bind pose
    let hand = smoothstep(0.50, 0.58, abs(p.x)) * (1.0 - head);
    let red = clamp(cheek + nose + ear + 0.6 * hand, 0.0, 1.0);
    s.albedo *= mix(vec3<f32>(1.0), vec3<f32>(1.035, 0.965, 0.965), red);

    // Smoother where it is oily (nose, forehead), rougher on the cheek, broken up pore by pore.
    let pore = pp_real_vnoise(p * 430.0) - 0.5;
    let oil = pp_real_vnoise(p * 120.0 + vec3<f32>(2.9, 8.3, 1.7)) - 0.5;
    let base = mix(0.53, 0.50, head) + 0.04 * cheek - 0.09 * nose - 0.07 * forehead;
    s.rough = clamp(base + oil * 0.12 * middle + pore * 0.16 * fine, mix(0.40, 0.47, hand), 0.62);
    s.n = skin_real_bump(s.n, p * 430.0, 0.12 * fine);
    s.n = skin_real_bump(s.n, p * 150.0, 0.07 * middle);
    // pores and creases hold their own shade
    s.ao *= 1.0 + 0.28 * min(pore, 0.0) * fine + 0.08 * min(oil, 0.0) * middle;
    return s;
}

// The lips a little nearer the skin round them: the cast's ran to a painted red-orange.
fn skin_real_lips(albedo: vec3<f32>) -> vec3<f32> {
    let y = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(albedo, vec3<f32>(1.55, 0.84, 0.77) * y, 0.6);
}

// Hair as strands: they run from the crown's whorl down and round the head, in locks, strands and
// single hairs, each leaving before it would shimmer (`footprint`, metres a pixel). `hair_fibres`
// drew one smooth line pattern over the whole head, close by the grain of a turned wooden ball.
// `p` the bind pose's place (m).
fn skin_real_strands(round: vec2<f32>, down: f32) -> vec3<f32> {
    return vec3<f32>(
        pp_real_vnoise(vec3<f32>(round.x * 13.0, down * 42.0, round.y * 13.0)),
        pp_real_vnoise(vec3<f32>(round.x * 48.0, down * 85.0 + 5.0, round.y * 48.0)),
        pp_real_vnoise(vec3<f32>(round.x * 150.0, down * 120.0 + 9.0, round.y * 150.0)),
    ) - vec3<f32>(0.5);
}

fn skin_real_hair(given: Surface, p: vec3<f32>, footprint: f32) -> Surface {
    var s = given;
    // The view's contrast curve deepens a colour: an auburn six times as red as green came out so.
    let y = max(dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let paler = pow(max(s.albedo / y, vec3<f32>(1e-3)), vec3<f32>(0.55));
    s.albedo = paler * (y / dot(paler, vec3<f32>(0.2126, 0.7152, 0.0722)));
    let fade = vec3<f32>(1.0 - smoothstep(0.003, 0.009, footprint), 1.0 - smoothstep(0.0009, 0.0025, footprint), 1.0 - smoothstep(0.0003, 0.0009, footprint));
    if (fade.x <= 0.0) {
        return s;
    }
    let d = p - vec3<f32>(0.0, 1.66, -0.02);
    let r = length(d.xz);
    let down = r - d.y;
    let turn = 6.0 * (0.12 - min(down + 0.10, 0.12)) + 0.16 * (pp_real_vnoise(p * 30.0) - 0.5);
    let c = cos(turn);
    let q = sin(turn);
    let away = d.xz / max(r, 1e-3);
    let round = vec2<f32>(away.x * c - away.y * q, away.x * q + away.y * c);
    let here = skin_real_strands(round, down) * fade;
    let beside = skin_real_strands(round + vec2<f32>(-round.y, round.x) * 0.006, down) * fade;
    s.albedo *= max(0.3, 1.0 + dot(here, vec3<f32>(0.55, 0.75, 0.9)));
    s.rough = clamp(0.645 - 0.10 * (here.x + here.y), 0.56, 0.74);
    // each lock and strand is round across its run
    let across = cross(s.n, vec3<f32>(0.0, 1.0, 0.0));
    let slope = dot(beside - here, vec3<f32>(2.2, 1.1, 0.45));
    s.n = normalize(s.n - across / max(length(across), 1e-3) * slope);
    // between the locks it is darker
    s.ao *= 1.0 + 0.5 * min(here.x, 0.0) + 0.4 * min(here.y, 0.0);
    return s;
}
