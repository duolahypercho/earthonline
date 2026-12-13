// Local to the planted apron of osm-green-w69422745. A soft inset from
// the Lyon Street boundary and the inner arc of the exhibition building.
// Only existing turf and lawn blades pass this test. Their masks still
// supply the actual path edges, including streamed sidewalks and ramps.
fn palace_lawn_weight(world: vec2<f32>) -> f32 {
    if (PALACE_GARDEN_INV == 0.0) { return 0.0; }
    let p = world * PALACE_GARDEN_INV;
    if (any(abs(p + vec2<f32>(2505.0, 2766.0)) > vec2<f32>(103.0, 137.0))) { return 0.0; }
    let lyon = -2405.6 + 0.162 * (p.y + 2639.1) - p.x;
    let arcade = 112.0 - length(p + vec2<f32>(2491.0, 2765.0));
    let south = -2639.1 - p.y + 0.115 * (p.x + 2405.6);
    let ends = min(south, p.y + 2899.0);
    let west = max(arcade, p.x + 2539.0);
    return smoothstep(0.0, 2.5, min(min(lyon, west), ends));
}

// Restrict the irrigated sward to the east bank of the Palace grounds.
fn palace_east(p: vec2<f32>) -> f32 {
    if (!PALACE_VERGE) { return 0.0; }
    return smoothstep(-2476.0, -2458.0, p.x * PALACE_GARDEN_INV) * palace_lawn_weight(p);
}

fn palace_chord_d2(delta: vec2<f32>, chord: vec2<f32>) -> f32 {
    let along = clamp(dot(delta, chord) / max(1e-8, dot(chord, chord)), 0.0, 1.0);
    let offset = delta - along * chord;
    return dot(offset, offset);
}

// Dry crowns, open patches and vigour. Sample in metres so a gap under the
// blades stays put when the camera moves or the geometry fades to the scan.
fn palace_lawn_mix(p: vec2<f32>) -> vec3<f32> {
    let damp = st_noise(p * 0.48);
    let clump = st_noise(p * 3.4);
    let stubble = st_noise(p * 18.7);
    let dry = smoothstep(0.36, 0.78, 0.53 * (1.0 - damp) + 0.33 * clump + 0.14 * stubble);
    let sparse = smoothstep(0.54, 0.84, 0.22 * dry + 0.45 * clump + 0.33 * stubble);
    return vec3<f32>(dry, sparse, 0.56 * damp + 0.44 * (1.0 - clump));
}

// Fractions of bare mineral soil and broken plant cover. Both shading and
// tuft growth query this field in world metres, before any blade animation.
fn palace_open_patch(east: f32, field: vec3<f32>) -> f32 {
    return smoothstep(0.10, 0.74, field.y + 0.18 * field.x) * (0.91 - 0.22 * east);
}

fn palace_worn_turf(p: vec2<f32>, east: f32, field: vec3<f32>) -> vec2<f32> {
    let d = palace_edge_distance(p);
    var wear = 0.0;
    if (d < 0.62) {
        // Footfall reaches past the raised apron. The flush lagoon walk
        // retains more grass. Vary the reach by clump, then fray the rim.
        let fleck = st_noise(p * 32.0);
        let breakage = 0.42 * field.x + 0.33 * field.y + 0.25 * fleck;
        let rim = mix(0.198, 0.024, east) + mix(0.245, 0.125, east) * breakage;
        let spread = mix(0.122, 0.072, east);
        wear = 1.0 - smoothstep(rim - spread, rim + spread, d);
    }
    return vec2<f32>(wear, max(wear, palace_open_patch(east, field)));
}

fn palace_soil_share(hollow: f32, wear: f32, gap: f32) -> f32 {
    let pockets = smoothstep(0.22, 0.96, hollow + 0.32 * gap);
    return mix(0.06 + 0.72 * pockets, 1.0, wear);
}

// Live pigment belongs to the leaves. Distant, unresolved stems use the
// same pigment at the mean seed value instead of tinting the soil green.
fn palace_living_leaf(east: f32, stress: f32, vigour: f32, seed: f32) -> vec3<f32> {
    let fresh = mix(vec3<f32>(0.211, 0.262, 0.071), vec3<f32>(0.039, 0.109, 0.027), east);
    let faded = mix(vec3<f32>(0.332, 0.280, 0.102), vec3<f32>(0.099, 0.128, 0.036), east);
    let phase = clamp(0.65 * stress + 0.30 * (1.0 - vigour) + 0.25 * seed, 0.0, 1.0);
    return mix(fresh, faded, phase);
}

// Mean-relative scans supply luminance detail only. The wet bank has
// darker litter than the dry arcade, including under dense live tufts.
fn palace_earth_bed(east: f32, dry: f32, wear: f32, soil: f32,
                    fibre: vec3<f32>, loam: vec3<f32>) -> vec3<f32> {
    let straw = mix(vec3<f32>(0.284, 0.210, 0.104), vec3<f32>(0.093, 0.071, 0.036), east);
    let earth = mix(vec3<f32>(0.132, 0.087, 0.047), vec3<f32>(0.050, 0.035, 0.022), east);
    let dust = mix(vec3<f32>(0.420, 0.275, 0.166), vec3<f32>(0.156, 0.105, 0.063), east);
    let thatch = straw * (0.85 + 0.30 * dry) * clamp(dot(fibre, CC0_LUMA), 0.21, 1.85);
    let dirt = mix(earth, dust, wear) * clamp(dot(loam, CC0_LUMA), 0.21, 1.85);
    return mix(thatch, dirt, soil);
}

// Rank thinning begins at 9.5 m. Approximate missing leaves only as the
// two geometry rings recede, retaining exposed gaps even at distance.
fn palace_turf_albedo(bed: vec3<f32>, leaves: vec3<f32>, metres: f32,
                      gap: f32, grain: f32) -> vec3<f32> {
    let missing = 0.55 * smoothstep(9.5, 18.2, metres) + 0.45 * smoothstep(30.0, 44.0, metres);
    let leaf_share = 0.80 * missing * (1.0 - gap);
    return mix(bed, leaves * (0.72 + 0.28 * grain), leaf_share);
}

fn palace_turf_mask(tone: vec3<f32>) -> f32 {
    // Classify before scanning. Bare soil within the lawn must not
    // accidentally turn off the treatment that exposed it.
    let green = (tone.g - tone.b) / max(0.015, tone.g);
    return smoothstep(0.15, 0.41, green) * smoothstep(0.73, 0.99, tone.g / max(0.015, tone.r));
}

// Linear diffuse reflectance. The same clumps of straw and green tillers
// continue through the transition from real blades to the scanned canopy.
fn palace_sward(p: vec2<f32>, dry: f32) -> vec3<f32> {
    let swath = st_noise(p * 0.48);
    let litter = st_noise(p * 4.2);
    let fines = st_noise(p * 18.7);
    // A mix of cut tillers and straw. Fine dry patches share the same
    // plant palette across the map, with local species and wear below.
    let cure = smoothstep(0.15, 0.89, 0.51 * swath + 0.29 * litter + 0.20 * fines + 0.36 * dry);
    let living = vec3<f32>(0.214, 0.222, 0.062);
    let cut = vec3<f32>(0.401, 0.282, 0.114);
    let blend = mix(living, cut, cure);
    let east = palace_east(p);
    let wear = smoothstep(0.49, 0.88, 0.56 * swath + 0.27 * litter + 0.17 * fines + 0.28 * dry);
    if (CINEMATIC_SURFACES && east > 0.0) {
        // Use the same irrigation and thatch fields for blades and the scan.
        // Keep straw in small broken islands. Edge wear is per stem below.
        let dryness = 0.49 * swath + 0.32 * litter + 0.19 * fines;
        let thatch = smoothstep(0.57, 0.86, dryness);
        let fresh = mix(vec3<f32>(0.028, 0.078, 0.018), vec3<f32>(0.052, 0.126, 0.031), swath);
        let lawn = mix(fresh, vec3<f32>(0.145, 0.123, 0.052), thatch);
        let grain = 0.86 + 0.20 * litter + 0.13 * fines;
        return mix(blend * grain, lawn * (0.67 + 0.38 * litter + 0.30 * fines), east);
    }
    let turf = mix(vec3<f32>(0.048, 0.120, 0.022), vec3<f32>(0.166, 0.140, 0.045), wear);
    return mix(blend, turf, east) * (0.86 + 0.20 * litter + 0.13 * fines);
}

fn palace_lawn_ground(s: ptr<function, Surface>, world: vec3<f32>, tone: vec3<f32>) -> f32 {
    let site = palace_lawn_weight(world.xz);
    let w = select(mix(0.68, 1.0, site), site, CINEMATIC_SURFACES);
    if (w <= 0.0) { return 0.0; }
    let grass = palace_turf_mask(tone);
    let old = (*s).albedo;
    let coverage = w * grass;
    // Keep scan variation, AO, fine normal and wetness response.
    let grain = clamp(dot(old, vec3<f32>(0.24, 0.65, 0.11)) * 4.5, 0.18, 1.52);
    let bed = palace_sward(world.xz, 0.14) * (0.79 + 0.36 * grain);
    (*s).albedo = mix(old, bed, coverage * 0.90);
    (*s).rough = mix((*s).rough, clamp(0.69 + 0.20 * (*s).rough - 0.09 * grain, 0.54, 0.90), coverage);
    return grass * palace_east(world.xz);
}

// Site frame of palace/hall.rs. The floor is stored as a footway so the
// player walks on its own triangles, including the stair and balcony.
fn palace_hall_floor(world: vec2<f32>) -> bool {
    if (PALACE_HALL_INV <= 0.0) { return false; }
    let rel = world + vec2<f32>(2552.1, 2755.5) / max(PALACE_HALL_INV, 0.001);
    if (any(abs(rel) > vec2<f32>(130.0, 169.0))) { return false; }
    let u = normalize(vec2<f32>(43.7, -7.0));
    let q = vec2<f32>(61.6 - dot(rel, u), dot(rel, vec2<f32>(-u.y, u.x)));
    let r2 = dot(q, q);
    return q.x > 0.0 && q.y >= -1.805 * q.x && q.y < 0.535 * q.x
        && r2 > 113.95 * 113.95 && r2 < 156.85 * 156.85;
}

fn palace_path_finish(s: ptr<function, Surface>, p: vec2<f32>, hall: bool) {
    if (hall) {
        // Preserve the scanned grain on the poured, foot-polished slab.
        let wear = st_noise(p * 0.34) * 0.56 + 0.44 * st_noise(p * 1.51);
        let grain = dot((*s).albedo, vec3<f32>(0.23, 0.68, 0.09));
        (*s).albedo = vec3<f32>(1.04, 1.0, 0.92) * (0.16 + 0.56 * grain) * (0.88 + 0.24 * wear);
        (*s).rough = clamp(0.52 + 0.35 * ((*s).rough - 0.5) - 0.18 * wear, 0.35, 0.71);
        (*s).n = normalize(mix((*s).n, vec3<f32>(0.0,1.0,0.0),0.46));
        return;
    }
    if (PALACE_GARDEN_INV > 0.0) {
        // A warmer mineral aggregate. Retain the selected scan's pores,
        // paver relief, traffic weathering and wetness-dependent response.
        let dry = 1.0 - clamp(skyu.wet.x, 0.0, 1.0);
        let dust = 0.77 + 0.38 * st_noise(p * 1.18);
        (*s).albedo *= vec3<f32>(1.) + vec3<f32>(0.41, 0.115, -0.055) * dust * (0.34 + 0.66 * dry);
        (*s).rough = mix((*s).rough, 0.78, dry * 0.13);
    }
}
