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

// (`--people-surface`, people_surface.rs) no dyed cloth reads as a hole in a
// night frame or as a lamp.
const PEOPLE_CLOTH_DARKEST: f32 = 0.0;
const PEOPLE_CLOTH_LIGHTEST: f32 = 8.0;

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

// The ordinary fitted atlas has no separate lid, tooth or cavity masks.
// The material roles come from eo-agents' LocalCast::material_flags.
fn ag_fitted_surface(s: ptr<function, Surface>, role: u32, n: vec3f, view_dir: vec3f,
                     dx: vec3f, dy: vec3f, nx: vec3f, ny: vec3f) {
    if (role >= 1u && role <= 3u) {
        // The low tier uses a single dielectric lobe. Keep the mapped oil
        // variation and spread its peak over the unresolved skin relief.
        let r = (*s).rough;
        let dry = select(0.45 + 0.36 * r, 0.33 + 0.34 * r, role == 3u);
        (*s).rough = mix(dry, r, pp_real_sweat);
        if (role == 1u) {
            // Negative normal divergence indicates a recess. Estimate its
            // opening over 12 mm, fading away below pixel resolution.
            let area = dot(dx, dx) + dot(dy, dy);
            let bend = -(dot(dx, nx) + dot(dy, ny)) * 0.012 / max(area, 1e-9);
            let recess = smoothstep(0.10, 1.10, bend) * (1.0 - smoothstep(1e-6, 2.5e-5, area));
            (*s).ao *= 1.0 - 0.32 * recess;
            (*s).rough += 0.08 * recess;
        }
    } else if (role == 4u || role == 5u) {
        // A sphere tilted into the upper lid sees less sky. The corners
        // return light from the surrounding skin, including in shade.
        let lid = smoothstep(-0.12, 0.56, n.y);
        let corner = smoothstep(0.42, 0.86, abs(cross(n, view_dir).y));
        let opening = 1.0 - 0.42 * lid - 0.22 * corner;
        (*s).ao *= 0.77 * opening;
        (*s).albedo *= 1.0 - 0.44 * lid - 0.17 * corner;
        // Filter the water film over the pixel. The sclera has a broad
        // conjunctival lobe, while the cornea retains a small catchlight.
        let curve = dot(nx, nx) + dot(ny, ny);
        let film = select(0.38, 0.19, role == 5u) + 0.13 * lid;
        (*s).rough = sqrt(min(film * film + 0.16 * curve, 0.32));
    }
}

// The fitted crowd atlas contains a single hair swatch. Its ribbon U is
// across the lock and V is along it. Keep the pigment in that swatch and
// filter the fine bands out before they are narrower than two pixels.
fn fitted_fibres(uv: vec2f, dx: vec2f, dy: vec2f) -> vec2f {
    let width = abs(dx.x) + abs(dy.x);
    let across = 1.37 * (uv.x - 0.26);
    let along = 9.52 * (uv.y - 0.885);
    let flow = across + 0.014 * sin(7.0 * along + 8.0 * across);
    let lock = sin(64.0 * flow) * (1.0 - smoothstep(0.014, 0.030, width));
    let fibre = sin(205.0 * flow + 1.7 * lock) * (1.0 - smoothstep(0.004, 0.009, width));
    let grain = 0.48 * lock + 0.52 * fibre;
    return vec2f(1.0 + 0.34 * grain, 0.14 * grain);
}

fn fitted_hair_axis(dx: vec2f, dy: vec2f, px: vec3f, py: vec3f, n: vec3f) -> vec3f {
    let along = py * dx.x - px * dy.x;
    let tangent = along - n * dot(along, n);
    return tangent * inverseSqrt(max(dot(tangent, tangent), 1e-20));
}

fn fitted_hair_light(axis: vec3f, v: vec3f, l: vec3f, nl: f32, key: vec3f, pigment: vec3f) -> vec3f {
    let half_vector = l + v;
    let h = half_vector * inverseSqrt(max(dot(half_vector, half_vector), 1e-8));
    let t = dot(axis, h);
    let band = max(0.0, 1.0 - 8.0 * (t * t));
    let spec = (vec3f(0.006) + pigment * 0.026) * (band * band);
    return key * spec * clamp(nl * 4.0, 0.0, 1.0) * dot(axis, axis);
}

// Seeded resident cloth uses the fitted garment atlas. Its separate
// sleeve panel shares the top dye. The footwear and trim share swatches,
// so leave both authored. Apply only the plain colours, without a second
// procedural pattern over the mapped fabric.
fn resident_dye(base: vec3f, code: u32, uv: vec2f) -> vec3f {
    let garment = uv.x >= 0.5 && uv.y < 0.25;
    let sleeve = uv.x >= 0.875 && uv.y >= 0.75 && uv.y < 0.875;
    if (code == 0u || !(garment || sleeve)) { return base; }

    let slot = code & 15u;
    var swatch = select(CLOSET_TOP[slot], CLOSET_CITY_TOP[slot], CLOSET_CITY);
    if (slot == 14u) {
        // The fitted tops use the pattern bits for a plain saddle dye.
        // Spread the midtone from pale camel to dark coffee so two
        // walkers with the same top byte need not wear the same shade.
        let shade = f32((code >> 20u) & 15u) / 15.0;
        swatch = mix(vec3f(0.485, 0.334, 0.146), vec3f(0.117, 0.061, 0.046), shade);
    }
    let top = swatch * (0.64 + 0.05 * f32((code >> 4u) & 15u));
    let leg = (code >> 8u) & 7u;
    let lower = select(CLOSET_BOTTOM[leg], CLOSET_CITY_BOTTOM[leg], CLOSET_CITY) * (0.62 + 0.056 * f32((code >> 11u) & 15u));
    let dye = select(top, lower, garment && uv.x >= 0.75);
    // Compress the spread of the authored swatch values while retaining
    // local thread contrast, including on the lighter sleeve panels.
    let value = sqrt(dot(base, vec3f(0.2126, 0.7152, 0.0722)));
    return mix(base, dye * (1.5 * value / (value + 0.2)), 0.82);
}

// Fitted sweaters share the wardrobe palette and weave scale. Both
// representations pass the same rest position in metres. Fine patterns
// fade to the ray receiver's base dye before they become subpixel.
fn resident_fabric(base: vec3f, code: u32, uv: vec2f, p: vec3f, dist: f32) -> vec3f {
    let body = uv.x >= 0.5 && uv.x < 0.75 && uv.y < 0.25;
    let sleeve = uv.x >= 0.875 && uv.y >= 0.75 && uv.y < 0.875;
    let dyed = resident_dye(base, code, uv);
    if (code == 0u || dist >= 17.0 || !(body || sleeve)) { return dyed; }

    let kind = code >> 20u;
    let fade = 1.0 - smoothstep(6.0, 17.0, dist);
    if (kind >= 7u) {
        let weave = dress_cloth(base, code, vec2f(0.25), p, dist);
        return mix(dyed, weave, select(0.68, 0.53, kind >= 10u) * fade);
    }
    if (kind < 3u) { return dyed; }
    let value = sqrt(dot(base, vec3f(0.2126, 0.7152, 0.0722)));
    let yarn = select(vec3f(0.56, 0.509, 0.41), vec3f(0.036, 0.042, 0.065), CLOSET_TOP[code & 15u].g > 0.26);
    let pale = yarn * (1.5 * value / (value + 0.2));
    let aa = 0.0012 * dist;
    let rib = smoothstep(1.403 - aa, 1.414 + aa, p.y);
    let offset = abs(p.x) + 0.39 * (p.y - 1.23);
    let raglan = smoothstep(0.208 - aa, 0.225 + aa, offset);
    let cuff = smoothstep(0.55 - aa, 0.564 + aa, abs(p.x));
    let welt = abs(abs(p.y - 1.306) - 0.013);
    let stripe = 1.0 - smoothstep(0.003 - aa, 0.005 + aa, welt);
    let panel = select(raglan, max(stripe, cuff), kind >= 5u);
    let collar = select(0.0, rib, (kind & 1u) == 0u);
    return clamp(mix(dyed, pale, 0.64 * max(collar, panel) * fade), vec3f(PEOPLE_CLOTH_DARKEST), vec3f(PEOPLE_CLOTH_LIGHTEST));
}

// (`--people-unique`, eo-agents unique.rs) Each person's own hair colour and
// skin tone, from the clothing code. Ages: San Francisco adults, about 34 %
// 18-34, 27 % 35-49, 21 % 50-64, 18 % over 64 (US Census ACS, rounded). Grey:
// Panhard, Lozano and Loussouarn, British Journal of Dermatology 167 (2012):
// some grey in 74 % of people 45 to 65, about a quarter of the head on average.
// The natural colours' shares go with how dark the face's own groom is, so no
// dark face turns blond; those shares are a model, not a count.
const UNIQUE_PEOPLE: bool = false;

fn unique_draw(code: u32, salt: u32) -> f32 {
    var x = (code ^ (salt * 0x9e3779u)) * 0x2c1b3c6du;
    x = (x ^ (x >> 12u)) * 0x297a2d39u;
    return f32((x ^ (x >> 15u)) >> 8u) / 16777216.0;
}

fn unique_hair(base: vec3f, code: u32) -> vec3f {
    let own = dot(base, vec3f(0.2126, 0.7152, 0.0722));
    let c = unique_draw(code, 1u);
    // black, dark brown, brown, light brown, auburn, blond
    var colour = vec3f(0.006, 0.005, 0.004);
    let cut = select(select(vec3f(0.20, 0.48, 0.77), vec3f(0.30, 0.75, 0.93), own < 0.045), vec3f(0.62, 0.92, 1.0), own < 0.022);
    if (c >= cut.z) { colour = select(vec3f(0.11, 0.070, 0.038), vec3f(0.30, 0.21, 0.10), own >= 0.045 && c >= 0.83); }
    else if (c >= cut.y) { colour = vec3f(0.050, 0.030, 0.018); }
    else if (c >= cut.x) { colour = vec3f(0.018, 0.012, 0.008); }
    if (own >= 0.045 && c >= 0.77 && c < 0.83) { colour = vec3f(0.090, 0.030, 0.015); }
    let age = unique_draw(code, 2u);
    var share = 0.02;
    var most = 0.2;
    if (age >= 0.82) { share = 0.90; most = 1.0; }
    else if (age >= 0.61) { share = 0.70; most = 0.7; }
    else if (age >= 0.34) { share = 0.25; most = 0.35; }
    if (unique_draw(code, 3u) < share) {
        colour = mix(colour, vec3f(0.36, 0.35, 0.33), most * (0.25 + 0.75 * unique_draw(code, 4u)));
    }
    return colour;
}

// A tenth lighter to an eighth darker than the face's own skin.
fn unique_skin(skin: vec3f, code: u32) -> vec3f {
    let t = unique_draw(code, 5u) - 0.55;
    return clamp(skin * (vec3f(1.0) + t * vec3f(0.22, 0.25, 0.27)), vec3f(0.0), vec3f(0.6));
}
