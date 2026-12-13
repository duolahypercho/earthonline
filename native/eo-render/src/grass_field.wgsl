// Lawn state in world metres. The blade roots and the filtered ground sample
// the same field. Shade here describes sheltered growth, not a lighting term.
// Actual crown cover, paved boundaries and survey wear stay with each site.
struct GrassField {
    moisture: f32,
    mow: f32,
    shade: f32,
    wear: f32,
    soil: f32,
    clump: f32,
    grain: vec2<f32>,
};

// Two independent channels from each integer corner, including negative cells.
fn grass_corner(p: vec2<i32>) -> vec2<f32> {
    let k = bitcast<vec2<u32>>(p);
    var h = (k.x * 0x9e3779b9u) ^ (k.y * 0x85ebca6bu) ^ 0x51e36179u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return unpack2x16unorm(h ^ (h >> 16u));
}

fn grass_noise(p: vec2<f32>) -> vec2<f32> {
    let i = vec2<i32>(floor(p));
    let t = fract(p);
    let u = t * t * (3.0 - 2.0 * t);
    let a = mix(grass_corner(i), grass_corner(i + vec2<i32>(1, 0)), u.x);
    let b = mix(grass_corner(i + vec2<i32>(0, 1)), grass_corner(i + vec2<i32>(1, 1)), u.x);
    return mix(a, b, u.y);
}

fn grass_field_filtered(p: vec2<f32>, footprint: f32) -> GrassField {
    // Broad watering zones bend the mowing passes. Direction changes slowly,
    // while the alternating lay fades out where a pixel spans a pass.
    let q = vec2<f32>(0.8 * p.x + 0.6 * p.y, 0.8 * p.y - 0.6 * p.x);
    let zone = grass_noise(q / 29.0);
    let grass_patch = grass_noise((p + 4.7 * zone) / 5.6);
    let grain = normalize(vec2<f32>(0.8, 0.6) + (zone.y - 0.5) * vec2<f32>(-0.52, 0.69));
    let lay = sin(q.y * 1.43 + 9.0 * zone.y + 0.83 * grass_patch.x);
    let mow = 0.5 + 0.5 * lay * (1.0 - smoothstep(0.35, 2.2, footprint));
    let shade = smoothstep(0.38, 0.86, 0.66 * zone.y + 0.34 * grass_patch.y);
    let moisture = smoothstep(0.16, 0.88, 0.57 * zone.x + 0.43 * grass_patch.x + 0.08 * shade);

    // Connected worn patches with smaller surviving tussocks. Filter the
    // ragged margins, keeping the large patches as the blades fade away.
    let rag = mix(grass_noise(q / 1.21 + grass_patch), vec2<f32>(0.5), smoothstep(0.22, 1.20, footprint));
    let fine = mix(grass_noise(p / 0.34), vec2<f32>(0.5), smoothstep(0.05, 0.34, footprint));
    let pressure = 0.55 * grass_patch.y + 0.27 * rag.x + 0.18 * fine.x + 0.13 * (0.5 - moisture);
    let wear = smoothstep(0.55, 0.79, pressure);
    let soil = smoothstep(0.69, 0.84, pressure + 0.075 * (rag.y - 0.5));
    let clump = smoothstep(0.15, 0.85, 0.63 * fine.y + 0.37 * rag.y);
    return GrassField(moisture, mow, shade, wear, soil, clump, grain);
}

fn grass_field(p: vec2<f32>) -> GrassField {
    return grass_field_filtered(p, 0.0);
}

// Relative reflectance for living blades. The ground adds its own bare earth.
fn grass_tint(g: GrassField) -> vec3<f32> {
    let live = mix(vec3<f32>(1.34, 1.02, 0.90), vec3<f32>(0.78, 0.93, 0.96), g.moisture);
    let worn = mix(live, vec3<f32>(1.46, 1.01, 0.84), 0.68 * g.wear);
    return worn * (0.95 + 0.045 * g.mow + 0.055 * g.clump - 0.05 * g.shade);
}

// Preserve the original density and height ceilings. Existing sheltered
// margins keep their taller blades. Worn ground retains scattered stubble.
fn grass_keep(g: GrassField, shelter: f32) -> f32 {
    let gaps = (1.0 - g.clump) * (0.085 + 0.12 * (1.0 - g.moisture));
    let thin = (1.0 - gaps) * (1.0 - 0.34 * g.wear) * (1.0 - 0.77 * g.soil);
    return mix(thin, 1.0, 0.62 * shelter);
}

fn grass_height(g: GrassField, shelter: f32) -> f32 {
    let growth = 0.69 + 0.14 * g.moisture + 0.09 * g.clump + 0.05 * g.shade + 0.03 * g.mow;
    return mix(growth * (1.0 - 0.21 * g.wear) * (1.0 - 0.27 * g.soil), 1.0, 0.74 * shelter);
}
