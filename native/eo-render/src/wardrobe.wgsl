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

// (`--people-variety`) a city's clothes: mostly black, grey, navy, blue denim
// and muted colours; three tops in sixteen are light (white, off-white, grey).
const CLOSET_CITY: bool = false;
// (`--hair-break`) the hair in locks (agents.rs, the hair swatch).
const CLOSET_HAIR_BREAK: bool = false;
const CLOSET_CITY_TOP = array<vec3<f32>, 16>(
    vec3(0.018, 0.018, 0.019), vec3(0.022, 0.021, 0.022), // black
    vec3(0.048, 0.047, 0.046), vec3(0.075, 0.076, 0.078), // charcoal
    vec3(0.022, 0.032, 0.066), vec3(0.036, 0.054, 0.105), // navy
    vec3(0.200, 0.210, 0.218), vec3(0.360, 0.362, 0.365), // grey
    vec3(0.640, 0.640, 0.630), vec3(0.560, 0.550, 0.520), // white, off-white
    vec3(0.155, 0.255, 0.390), vec3(0.070, 0.130, 0.245), // chambray, blue
    vec3(0.104, 0.120, 0.080), vec3(0.090, 0.075, 0.060), // olive, brown
    vec3(0.200, 0.040, 0.050), vec3(0.020, 0.020, 0.024)  // wine, black
);
const CLOSET_CITY_BOTTOM = array<vec3<f32>, 8>(
    vec3(0.016, 0.016, 0.018), vec3(0.040, 0.040, 0.043),
    vec3(0.033, 0.055, 0.100), vec3(0.090, 0.140, 0.215),
    vec3(0.020, 0.026, 0.050), vec3(0.270, 0.215, 0.140),
    vec3(0.150, 0.150, 0.152), vec3(0.018, 0.018, 0.020)
);

const CLOSET_CITY_LIGHTEST: f32 = 0.65;
const CLOSET_CITY_DARKEST: f32 = 0.0;

fn cloth_line_city(c: vec3<f32>) -> vec3<f32> {
    if (CLOSET_CITY) {
        return clamp(c, vec3<f32>(CLOSET_CITY_DARKEST), vec3<f32>(CLOSET_CITY_LIGHTEST));
    }
    return c;
}

fn cloth_line(x: f32, width: f32, aa: f32) -> f32 {
    return 1.0 - smoothstep(width - aa, width + aa, abs(fract(x + 0.5) - 0.5));
}

// uv is the 2x2 clothing atlas. Bind coordinates in metres keep stripes in
// place as arms bend and the torso turns. Fade fine threads before aliasing.
fn dress_cloth(base: vec3<f32>, code: u32, uv: vec2<f32>, p: vec3<f32>, dist: f32) -> vec3<f32> {
    let lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
    // (`--people-variety`) the dyes are measured colours: the base cloth's folds
    // may darken one, never lift it past itself, and no cloth is lighter than
    // white cotton (`CLOSET_CITY_LIGHTEST`).
    let value = clamp(sqrt(lum * 5.5), 0.24, select(1.42, 1.0, CLOSET_CITY));
    if (uv.y >= 0.5) {
        var shoe = CLOSET_SHOE[(code >> 15u) & 7u] * (0.72 + 0.17 * f32((code >> 18u) & 3u));
        // (`--people-variety`) a sole under the upper (`p` from the ground, m):
        // pale foam under a dark shoe, black rubber under a pale one
        if (CLOSET_CITY && p.y < 0.03) {
            shoe = select(vec3<f32>(0.025), vec3<f32>(0.42, 0.41, 0.38), dot(shoe, vec3<f32>(0.33)) < 0.2);
        }
        // (`--people-variety`) shoes are never the trousers' own shade (within a
        // tenth), except black on black
        if (CLOSET_CITY) {
            let legs = CLOSET_CITY_BOTTOM[(code >> 8u) & 7u] * (0.82 + 0.024 * f32((code >> 11u) & 15u));
            let a = dot(shoe, vec3<f32>(0.2126, 0.7152, 0.0722));
            let b = dot(legs, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (max(a, b) > 0.03 && abs(a - b) <= 0.1 * max(a, b)) {
                shoe *= select(1.8, 0.45, a > 0.15);
            }
        }
        return cloth_line_city(mix(base, shoe * value, 0.78));
    }
    if (uv.x >= 0.5) {
        var lower = CLOSET_BOTTOM[(code >> 8u) & 7u] * (0.62 + 0.056 * f32((code >> 11u) & 15u));
        if (CLOSET_CITY) {
            lower = CLOSET_CITY_BOTTOM[(code >> 8u) & 7u] * (0.82 + 0.024 * f32((code >> 11u) & 15u));
        }
        return cloth_line_city(mix(base, lower * value, 0.87));
    }
    var kind = code >> 20u;
    var dye = CLOSET_TOP[code & 15u] * (0.64 + 0.05 * f32((code >> 4u) & 15u));
    if (CLOSET_CITY) {
        dye = CLOSET_CITY_TOP[code & 15u] * (0.82 + 0.024 * f32((code >> 4u) & 15u));
        // most tops plain: stripes, checks and blocks on about one in five.
        if (kind >= 7u && kind < 13u) {
            kind = kind - 7u;
        }
    }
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
    return cloth_line_city(mix(base, dye * value, 0.92 - 0.58 * smoothstep(0.52, 0.86, lum)));
}

// All fine detail is tied to the neutral surface. Limit it to close portraits.
// (`--cloth-detail`, cloth_detail.rs) What the generated clothes' geometry
// lacks, over the bind pose (metres, A-pose): folds at the elbows, waist, knees
// and ankles, a collar, a waistband, cuffs and a soft drape.
const CLOSET_DETAIL: bool = false;
fn cloth_grain(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let h = vec4<f32>(dot(i, vec3<f32>(1.0, 57.0, 113.0))) + vec4<f32>(0.0, 1.0, 57.0, 58.0);
    let a = fract(sin(h) * 43758.5453);
    let b = fract(sin(h + 113.0) * 43758.5453);
    return mix(mix(mix(a.x, a.y, u.x), mix(a.z, a.w, u.x), u.y), mix(mix(b.x, b.y, u.x), mix(b.z, b.w, u.x), u.y), u.z);
}

fn cloth_bell(x: f32, at: f32, half: f32) -> f32 {
    let t = (x - at) / half;
    return exp(-t * t);
}

// x: height off the body (m). y: how much a seam or edge darkens.
fn cloth_height(p: vec3<f32>) -> vec2<f32> {
    let shoulder = vec2<f32>(0.185, 1.435);
    let along = vec2<f32>(0.603, 1.061) - shoulder;
    let q = vec2<f32>(abs(p.x), p.y) - shoulder;
    let u = clamp(dot(q, along) / dot(along, along), 0.0, 1.0);
    let arm = (1.0 - smoothstep(0.06, 0.09, length(q - along * u))) * smoothstep(0.16, 0.20, abs(p.x));
    let body = 1.0 - arm;
    let wobble = cloth_grain(p * 23.0) * 4.0;
    var h = (cloth_grain(p * vec3<f32>(19.0, 8.0, 19.0)) - 0.5) * 0.006;
    var dark = 0.0;
    h += arm * cloth_bell(u, 0.52, 0.12) * 0.005 * sin(u * 150.0 + wobble);
    h += arm * smoothstep(0.90, 0.93, u) * 0.003;
    dark += arm * cloth_bell(u, 0.90, 0.010) * 0.25;
    h += body * cloth_bell(p.y, 1.07, 0.06) * 0.0045 * sin(p.y * 180.0 + 11.0 * p.x + wobble);
    h += body * cloth_bell(p.y, 0.995, 0.012) * 0.004;
    dark += body * cloth_bell(p.y, 0.972, 0.006) * 0.3;
    h += body * cloth_bell(p.y, 0.50, 0.08) * 0.005 * sin(p.y * 165.0 + 14.0 * p.x + wobble);
    h += body * cloth_bell(p.y, 0.14, 0.05) * 0.005 * sin(p.y * 220.0 + wobble);
    let neck = 1.0 - smoothstep(0.085, 0.11, length(p.xz));
    h += neck * cloth_bell(p.y, 1.452, 0.012) * 0.005;
    dark += neck * cloth_bell(p.y, 1.434, 0.006) * 0.25;
    return vec2<f32>(h, dark);
}

// The normal `n` bumped by the folds: `dpx`, `dpy` the surface's screen steps,
// `dlx`, `dly` the bind position's; w: what the albedo is to be multiplied by.
fn cloth_relief(n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, p: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>) -> vec4<f32> {
    // folds about 3.5 cm apart go to their mean once a pixel is near a third of that
    let resolved = 1.0 - smoothstep(0.006, 0.016, max(length(dpx), length(dpy)));
    let h0 = cloth_height(p);
    let mottle = 0.93 + 0.14 * cloth_grain(p * 95.0);
    let shade = mix(1.0, (1.0 + clamp(h0.x * 28.0, -0.14, 0.08)) * (1.0 - h0.y) * mottle, resolved);
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let det = dot(dpx, r1);
    if (abs(det) < 1e-14 || resolved <= 0.0) {
        return vec4<f32>(n, shade);
    }
    let grad = sign(det) * ((cloth_height(p + dlx).x - h0.x) * r1 + (cloth_height(p + dly).x - h0.x) * r2);
    return vec4<f32>(normalize(abs(det) * n - grad * resolved), shade);
}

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

// (`--people-variety`) a person's own hair colour, linear, by a mixed city's
// shares: black 34 %, dark brown 30, brown 14, light brown 7, blond 7,
// grey 5, white 1, red 2.
fn closet_hair(code: u32) -> vec3<f32> {
    let u = ((code * 2654435761u) >> 16u) % 100u;
    if (u < 34u) { return vec3(0.013, 0.011, 0.010); }
    if (u < 64u) { return vec3(0.032, 0.021, 0.014); }
    if (u < 78u) { return vec3(0.070, 0.043, 0.025); }
    if (u < 85u) { return vec3(0.135, 0.090, 0.050); }
    if (u < 92u) { return vec3(0.320, 0.230, 0.115); }
    if (u < 97u) { return vec3(0.210, 0.205, 0.200); }
    if (u < 98u) { return vec3(0.480, 0.470, 0.450); }
    return vec3(0.200, 0.070, 0.030);
}

// Tone from strand to strand, about 4 mm apart, gone to its mean once a pixel
// covers several.
fn hair_strands(p: vec3<f32>, footprint: f32) -> f32 {
    let u = (p.x + 0.7 * p.z + 0.15 * p.y) * 240.0;
    let i = floor(u);
    let a = fract(sin(i * 12.9898) * 43758.5453);
    let b = fract(sin((i + 1.0) * 12.9898) * 43758.5453);
    return 1.0 + (mix(a, b, fract(u)) - 0.5) * 0.6 * (1.0 - smoothstep(0.003, 0.012, footprint));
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
