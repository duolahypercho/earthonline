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

fn generated_lips(uv: vec2f) -> bool {
    return uv.x > 0.25 && uv.x < 0.5 && uv.y > 0.75;
}

fn generated_face(uv: vec2f) -> bool {
    return uv.x > 0.5 && uv.x < 0.75 && uv.y > 0.75;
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

fn generated_lid_delta(pos: vec3f, part: u32, fit: vec4f, close: f32) -> vec3f {
    if (close <= 0.0) { return vec3f(0.0); }
    let u = clamp((abs(pos.x)-fit.x)/fit.y,-1.0,1.0);
    let lid = fitted_lids(u, sign(pos.x), fit.w);
    // The near mesh uses the crowd's three-part eye. Collapse the
    // exposed white and iris behind the lids without adding baked gaze.
    if (part == 2u) {
        let rim = 1.0 - smoothstep(0.006, 0.013, abs(pos.y - lid.x));
        return vec3f(0.0, lid.x - pos.y, 0.001) * (close * rim);
    }
    if (part == 1u || part == 3u) {
        return vec3f(0.0, lid.x - pos.y, -0.009) * close;
    }
    if (part != 7u && part != 8u) { return vec3f(0.0); }
    let top = part == 7u;
    let margin = select(lid.z, lid.y, top);
    let d = abs(pos.y-margin);
    let follow = 1.0-smoothstep(0.0012,select(0.0073,0.0067,top),d);
    let contact = smoothstep(0.0,0.055+150.0*max(0.0,d-0.0006),1.0-u*u);
    let travel = close * follow * contact;
    let seam = lid.x - select(0.00081,0.00109,top)*lid.w;
    return vec3f(0.0, travel*(seam-margin), travel*lid.w*select(0.00225,0.00290,top));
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

fn hair_fibres(p: vec3<f32>, footprint: f32, fitted: bool) -> f32 {
    // At a distance there is no visible fibre pattern. The fitted scalp
    // must then return exactly its own swatch, as it does in the live pass.
    if (fitted && footprint >= 0.0028) { return 1.0; }
    let h = p.y - 1.72;
    let crown = smoothstep(-0.052,0.071,h);
    let sweep = h + 3.95*p.x*p.x - 0.25*p.x + p.z*0.39;
    let u = mix(p.x + 0.18*h + p.z, sweep, crown);
    let phase = u + 0.0013*sin(146.0*p.z+59.0*h) + 0.00046*sin(270.0*p.x+73.0*h);
    let bands = sin(1552.0*phase+1.5*cos(281.0*u))*0.25 + 0.18*sin(826.0*phase);
    let fibre = 0.31*sin(6126.0*phase + sin(984.0*u));
    let mean = select(0.80 + 0.40*crown, 1.0, fitted);
    return max(0.25, mean + bands*(1.0-smoothstep(0.0011,0.0028,footprint))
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
    var swatch = CLOSET_TOP[slot];
    if (slot == 14u) {
        // The fitted tops use the pattern bits for a plain saddle dye.
        // Spread the midtone from pale camel to dark coffee so two
        // walkers with the same top byte need not wear the same shade.
        let shade = f32((code >> 20u) & 15u) / 15.0;
        swatch = mix(vec3f(0.485, 0.334, 0.146), vec3f(0.117, 0.061, 0.046), shade);
    }
    let top = swatch * (0.64 + 0.05 * f32((code >> 4u) & 15u));
    let lower = CLOSET_BOTTOM[(code >> 8u) & 7u] * (0.62 + 0.056 * f32((code >> 11u) & 15u));
    let dye = select(top, lower, garment && uv.x >= 0.75);
    // Compress the spread of the authored swatch values while retaining
    // local thread contrast, including on the lighter sleeve panels.
    let value = sqrt(dot(base, vec3f(0.2126, 0.7152, 0.0722)));
    return mix(base, dye * (1.5 * value / (value + 0.2)), 0.82);
}

// Fitted sweaters share the generated palette and weave scale. Both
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
    return mix(dyed, pale, 0.64 * max(collar, panel) * fade);
}
