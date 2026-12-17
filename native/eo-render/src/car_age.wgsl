// (`--car-wear`, CM3's shader stage of Docs/CAR-MATERIALS-PLAN.md section 6.5; car_age.rs)
// Each car's age and dirt, appended after car_wear.wgsl with the switch. A car's levels come
// from the state table, one key per car from its paint code and model (`ag_age_key`):
// eo-agents `CarState::from_id(key)` and `Wear::of` on the game's date, made again when the
// date changes. The imperfection textures (wear-scan.png: R dust, G road-spray specks, B
// run-off streaks, A dried rain spots; wear-marks.png: R prints, G stone chips, B and A
// swirl directions; rank-equalised, so a threshold at 1 - c shows a share c) are projected
// from three sides in object space at each tell's tile, weighted by role and, where the bake
// is trusted, by CM8's dirt mask. The constants below are set from car-age.json.

@group(2) @binding(25) var ag_age_state: texture_2d<u32>;
@group(2) @binding(26) var ag_age_maps: texture_2d_array<f32>;

// (car_age.rs `KEYS_ROW`, `KEY_TEXELS`) the table: 64 keys a row, 3 texels each; the row
// after the keys holds the header [dark paint below, light metallic above, snapshot year,
// the textures are in (1) or not (0)].
const AG_AGE_KEYS_ROW: u32 = 64u;
const AG_AGE_KEY_TEXELS: u32 = 3u;
const AG_AGE_KEYS: u32 = 4096u;
// (car_age.rs `TOP`) the textures' finest level on the GPU, as a step down their 4096 chain
const AG_AGE_TOP: u32 = 1u;

// car-age.json's shader constants, as its records hold them (car_records.rs sets them from
// the records in force; each record names its source).
const AG_WEAR_DUST_COLOUR: vec3<f32> = vec3<f32>(0.2855, 0.238, 0.188);
const AG_WEAR_DUST_TILE_M: f32 = 1.0;
const AG_WEAR_DUST_SOFT: f32 = 0.15;
const AG_WEAR_DUST_GRAIN: f32 = 0.8;
const AG_WEAR_DUST_WET: f32 = 0.55;
const AG_WEAR_FILM_COLOUR: vec3<f32> = vec3<f32>(0.217, 0.1865, 0.1585);
const AG_WEAR_FILM_LOW_M: f32 = 0.4;
const AG_WEAR_FILM_TOP_M: f32 = 0.95;
const AG_WEAR_FILM_BEHIND_M: vec2<f32> = vec2<f32>(0.5, 1.0);
const AG_WEAR_FILM_SQUARE_BACK: f32 = 1.5;
const AG_WEAR_SPECKS_TILE_M: f32 = 0.5;
const AG_WEAR_STREAKS_TILE_M: f32 = 1.0;
const AG_WEAR_FILM_FALLOFF: f32 = 2.0;
const AG_WEAR_FILM_GRAIN: f32 = 0.8;
const AG_WEAR_FILM_WET: f32 = 0.6;
const AG_WEAR_SPOTS_TILE_M: f32 = 0.25;
const AG_WEAR_PRINTS_TILE_M: f32 = 0.244;
const AG_WEAR_PRINTS_BAND_M: vec2<f32> = vec2<f32>(0.8, 1.15);
const AG_WEAR_SWIRL_TILE_M: f32 = 1.0;
const AG_WEAR_CHIP_TILE_M: f32 = 1.0;
const AG_WEAR_CHIP_FRONT_M: f32 = 0.15;
const AG_WEAR_CHIP_LOW_M: f32 = 0.4;
const AG_WEAR_BUMPER_BAND_M: vec2<f32> = vec2<f32>(0.406, 0.508);
const AG_WEAR_DOOR_BAND_M: vec2<f32> = vec2<f32>(0.75, 1.0);
const AG_WEAR_PEEL_SHARE: f32 = 0.5;
const AG_WEAR_PEEL_TILE_M: f32 = 4.0;
const AG_WEAR_PEEL_MIP: f32 = 4.0;
const AG_WEAR_PEEL_CONTRAST: f32 = 1.765;
const AG_WEAR_TRIM_FADED: vec3<f32> = vec3<f32>(0.153, 0.153, 0.153);
const AG_WEAR_ROLE_DUST: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
const AG_WEAR_ROLE_FILM: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0);
const AG_WEAR_ROLE_SPOTS: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.5, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5);
const AG_WEAR_ROLE_PRINTS: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5);
const AG_WEAR_ROLE_SWIRLS: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0);
const AG_WEAR_ROLE_CHIPS: array<f32, 16> = array<f32, 16>(1.0, 0.5, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5);
const AG_WEAR_ROLE_DINGS: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
const AG_WEAR_ROLE_CLEARCOAT: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
const AG_WEAR_ROLE_SUN_FADE: array<f32, 16> = array<f32, 16>(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0);
const AG_WEAR_ROLE_MASK_TRUST: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
const AG_WEAR_TOP_RAMP: vec2<f32> = vec2<f32>(0.35, 0.8);
const AG_WEAR_DIRT_MASK: vec2<f32> = vec2<f32>(0.6, 0.8);
const AG_WEAR_DUST_OPACITY: f32 = 0.51;
const AG_WEAR_FILM_OPACITY: f32 = 0.9;
const AG_WEAR_DIRT_ROUGH: f32 = 0.9;
const AG_WEAR_DIRT_COAT: f32 = 0.9;
const AG_WEAR_STREAKS: f32 = 0.9;
const AG_WEAR_COAT_TOPS: vec2<f32> = vec2<f32>(0.0, 1.0);
const AG_WEAR_CHALK_SOFT: f32 = 0.15;
const AG_WEAR_CHALK_MIP: f32 = 6.0;
const AG_WEAR_CHALK_CONTRAST: f32 = 2.214;
const AG_WEAR_CHALK_TINT: vec3<f32> = vec3<f32>(0.75, 0.74, 0.7);
const AG_WEAR_CHALK_SCREEN: f32 = 0.12;
const AG_WEAR_CHALK_COAT: f32 = 0.5;
const AG_WEAR_CHALK_COAT_ROUGH: f32 = 0.4;
const AG_WEAR_PEEL_BAND: f32 = 0.3;
const AG_WEAR_PEEL_SOFT: f32 = 0.01;
const AG_WEAR_PEEL_TINT: vec3<f32> = vec3<f32>(0.62, 0.58, 0.52);
const AG_WEAR_PEEL_SCREEN: f32 = 0.6;
const AG_WEAR_PEEL_ROUGH: f32 = 0.75;
const AG_WEAR_CHIP_COLOUR: vec3<f32> = vec3<f32>(0.22, 0.22, 0.21);
const AG_WEAR_SPOT_COLOUR: vec3<f32> = vec3<f32>(0.35, 0.33, 0.3);
const AG_WEAR_SPOT_OPACITY: f32 = 0.45;
const AG_WEAR_SPOT_TOPS: vec2<f32> = vec2<f32>(0.5, 0.5);
const AG_WEAR_PRINT_COLOUR: vec3<f32> = vec3<f32>(0.3, 0.3, 0.3);
const AG_WEAR_PRINT_OPACITY: f32 = 0.12;
const AG_WEAR_PRINT_ROUGH: vec2<f32> = vec2<f32>(0.5, 0.5);
const AG_WEAR_SWIRL_REACH: f32 = 0.9;
const AG_WEAR_SWIRL_COAT_ROUGH: vec2<f32> = vec2<f32>(0.3, 0.7);
const AG_WEAR_FADE_SHARE: f32 = 0.85;
const AG_WEAR_LENS_YELLOW: vec3<f32> = vec3<f32>(0.75, 0.62, 0.35);
const AG_WEAR_LENS_ROUGH: vec2<f32> = vec2<f32>(0.35, 0.8);
const AG_WEAR_TYRE_BLOOM: vec3<f32> = vec3<f32>(0.06, 0.045, 0.03);
const AG_WEAR_TIERS_M: vec2<f32> = vec2<f32>(22.0, 60.0);

// The local position's screen derivatives, taken in uniform control flow (car_wear.wgsl
// `ag_wear_begin`): the projections' gradients.
var<private> ag_age_dx: vec3<f32>;
var<private> ag_age_dy: vec3<f32>;

// A car's state (eo-agents `Wear::pack` and `CarState`): levels 0..1 of each tell, the
// clear coat's failed share for each paint class, its marks' counts and seed, and its days
// since the wash and years. Other passes (the glass) read it too.
struct AgWearState {
    // dust on tops, dust on sides, road film, water spots
    lv0: vec4<f32>,
    // prints, swirls, stone chips, failed clear coat (a paint of neither class below)
    lv1: vec4<f32>,
    // faded trim, hazed lenses, bloomed tyres, 0
    lv2: vec4<f32>,
    // failed clear coat on dark paint, on light metallic paint, on any other
    coat: vec3<f32>,
    dings: u32,
    scuffs: u32,
    seed: u32,
    days_since_wash: f32,
    age_years: f32,
    model_year: f32,
};

// A car's key: its paint code and model hashed to the table's keys (two cars sharing one
// share a state).
fn ag_age_key(a: AgAgent) -> u32 {
    var x = (a.color & 0xffffffu) ^ (a.model * 0x9e3779b9u);
    x = x * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return x % AG_AGE_KEYS;
}

fn ag_age_texel(at: vec2<u32>) -> vec4<u32> {
    let size = textureDimensions(ag_age_state);
    if (at.x >= size.x || at.y >= size.y) {
        return vec4<u32>(0u);
    }
    return textureLoad(ag_age_state, at, 0);
}

// (car_age.rs `CLASSES`) the header row, after the private and the fleet keys
const AG_AGE_HEAD_ROW: u32 = 2u * AG_AGE_KEYS / AG_AGE_KEYS_ROW;

fn ag_age_header() -> vec4<f32> {
    return bitcast<vec4<f32>>(ag_age_texel(vec2<u32>(0u, AG_AGE_HEAD_ROW)));
}

// Whether model `m` is a fleet body (police, taxi, delivery van: car_age.rs `fleet_body`).
fn ag_age_fleet(m: u32) -> bool {
    let bits = ag_age_texel(vec2<u32>(1u + m / 128u, AG_AGE_HEAD_ROW));
    return ((bits[(m / 32u) % 4u] >> (m % 32u)) & 1u) != 0u;
}

fn ag_wear_state(a: AgAgent) -> AgWearState {
    let k = ag_age_key(a) + select(0u, AG_AGE_KEYS, ag_age_fleet(a.model));
    let at = vec2<u32>((k % AG_AGE_KEYS_ROW) * AG_AGE_KEY_TEXELS, k / AG_AGE_KEYS_ROW);
    let p = ag_age_texel(at);
    let t = ag_age_texel(at + vec2<u32>(1u, 0u));
    let c = ag_age_texel(at + vec2<u32>(2u, 0u));
    let lv2 = unpack4x8unorm(p.z);
    return AgWearState(
        unpack4x8unorm(p.x),
        unpack4x8unorm(p.y),
        vec4<f32>(lv2.xyz, 0.0),
        bitcast<vec3<f32>>(c.xyz),
        (p.z >> 24u) & 15u,
        (p.z >> 28u) & 15u,
        t.z,
        bitcast<f32>(t.x),
        bitcast<f32>(t.y),
        f32(t.w),
    );
}

// The failed clear coat of a car's paint (eo-agents `PaintClass::of`): linear colour `lin`.
fn ag_age_coat(st: AgWearState, lin: vec3<f32>, metallic: bool) -> f32 {
    let hd = ag_age_header();
    let y = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (y < hd.x) {
        return st.coat.x;
    }
    if (metallic && (y > hd.y || lin.b > max(lin.r, lin.g))) {
        return st.coat.y;
    }
    return st.coat.z;
}

// A role vector's weight for slot `slot` (0 paint, 1-14 the roles, 15 unpainted body).
// A role table's 16 slots as four vectors, taken from the record's array with constant
// indices (no array lives in the shader: a local array indexed per pixel cost the agents'
// pipelines about 15 ms at kit_street by being compiled in, run or not).
struct AgWearRole {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

const AG_WEAR_ROLE_DUST_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_DUST[0], AG_WEAR_ROLE_DUST[1], AG_WEAR_ROLE_DUST[2], AG_WEAR_ROLE_DUST[3]), vec4<f32>(AG_WEAR_ROLE_DUST[4], AG_WEAR_ROLE_DUST[5], AG_WEAR_ROLE_DUST[6], AG_WEAR_ROLE_DUST[7]), vec4<f32>(AG_WEAR_ROLE_DUST[8], AG_WEAR_ROLE_DUST[9], AG_WEAR_ROLE_DUST[10], AG_WEAR_ROLE_DUST[11]), vec4<f32>(AG_WEAR_ROLE_DUST[12], AG_WEAR_ROLE_DUST[13], AG_WEAR_ROLE_DUST[14], AG_WEAR_ROLE_DUST[15]));
const AG_WEAR_ROLE_FILM_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_FILM[0], AG_WEAR_ROLE_FILM[1], AG_WEAR_ROLE_FILM[2], AG_WEAR_ROLE_FILM[3]), vec4<f32>(AG_WEAR_ROLE_FILM[4], AG_WEAR_ROLE_FILM[5], AG_WEAR_ROLE_FILM[6], AG_WEAR_ROLE_FILM[7]), vec4<f32>(AG_WEAR_ROLE_FILM[8], AG_WEAR_ROLE_FILM[9], AG_WEAR_ROLE_FILM[10], AG_WEAR_ROLE_FILM[11]), vec4<f32>(AG_WEAR_ROLE_FILM[12], AG_WEAR_ROLE_FILM[13], AG_WEAR_ROLE_FILM[14], AG_WEAR_ROLE_FILM[15]));
const AG_WEAR_ROLE_SPOTS_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_SPOTS[0], AG_WEAR_ROLE_SPOTS[1], AG_WEAR_ROLE_SPOTS[2], AG_WEAR_ROLE_SPOTS[3]), vec4<f32>(AG_WEAR_ROLE_SPOTS[4], AG_WEAR_ROLE_SPOTS[5], AG_WEAR_ROLE_SPOTS[6], AG_WEAR_ROLE_SPOTS[7]), vec4<f32>(AG_WEAR_ROLE_SPOTS[8], AG_WEAR_ROLE_SPOTS[9], AG_WEAR_ROLE_SPOTS[10], AG_WEAR_ROLE_SPOTS[11]), vec4<f32>(AG_WEAR_ROLE_SPOTS[12], AG_WEAR_ROLE_SPOTS[13], AG_WEAR_ROLE_SPOTS[14], AG_WEAR_ROLE_SPOTS[15]));
const AG_WEAR_ROLE_PRINTS_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_PRINTS[0], AG_WEAR_ROLE_PRINTS[1], AG_WEAR_ROLE_PRINTS[2], AG_WEAR_ROLE_PRINTS[3]), vec4<f32>(AG_WEAR_ROLE_PRINTS[4], AG_WEAR_ROLE_PRINTS[5], AG_WEAR_ROLE_PRINTS[6], AG_WEAR_ROLE_PRINTS[7]), vec4<f32>(AG_WEAR_ROLE_PRINTS[8], AG_WEAR_ROLE_PRINTS[9], AG_WEAR_ROLE_PRINTS[10], AG_WEAR_ROLE_PRINTS[11]), vec4<f32>(AG_WEAR_ROLE_PRINTS[12], AG_WEAR_ROLE_PRINTS[13], AG_WEAR_ROLE_PRINTS[14], AG_WEAR_ROLE_PRINTS[15]));
const AG_WEAR_ROLE_SWIRLS_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_SWIRLS[0], AG_WEAR_ROLE_SWIRLS[1], AG_WEAR_ROLE_SWIRLS[2], AG_WEAR_ROLE_SWIRLS[3]), vec4<f32>(AG_WEAR_ROLE_SWIRLS[4], AG_WEAR_ROLE_SWIRLS[5], AG_WEAR_ROLE_SWIRLS[6], AG_WEAR_ROLE_SWIRLS[7]), vec4<f32>(AG_WEAR_ROLE_SWIRLS[8], AG_WEAR_ROLE_SWIRLS[9], AG_WEAR_ROLE_SWIRLS[10], AG_WEAR_ROLE_SWIRLS[11]), vec4<f32>(AG_WEAR_ROLE_SWIRLS[12], AG_WEAR_ROLE_SWIRLS[13], AG_WEAR_ROLE_SWIRLS[14], AG_WEAR_ROLE_SWIRLS[15]));
const AG_WEAR_ROLE_CHIPS_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_CHIPS[0], AG_WEAR_ROLE_CHIPS[1], AG_WEAR_ROLE_CHIPS[2], AG_WEAR_ROLE_CHIPS[3]), vec4<f32>(AG_WEAR_ROLE_CHIPS[4], AG_WEAR_ROLE_CHIPS[5], AG_WEAR_ROLE_CHIPS[6], AG_WEAR_ROLE_CHIPS[7]), vec4<f32>(AG_WEAR_ROLE_CHIPS[8], AG_WEAR_ROLE_CHIPS[9], AG_WEAR_ROLE_CHIPS[10], AG_WEAR_ROLE_CHIPS[11]), vec4<f32>(AG_WEAR_ROLE_CHIPS[12], AG_WEAR_ROLE_CHIPS[13], AG_WEAR_ROLE_CHIPS[14], AG_WEAR_ROLE_CHIPS[15]));
const AG_WEAR_ROLE_DINGS_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_DINGS[0], AG_WEAR_ROLE_DINGS[1], AG_WEAR_ROLE_DINGS[2], AG_WEAR_ROLE_DINGS[3]), vec4<f32>(AG_WEAR_ROLE_DINGS[4], AG_WEAR_ROLE_DINGS[5], AG_WEAR_ROLE_DINGS[6], AG_WEAR_ROLE_DINGS[7]), vec4<f32>(AG_WEAR_ROLE_DINGS[8], AG_WEAR_ROLE_DINGS[9], AG_WEAR_ROLE_DINGS[10], AG_WEAR_ROLE_DINGS[11]), vec4<f32>(AG_WEAR_ROLE_DINGS[12], AG_WEAR_ROLE_DINGS[13], AG_WEAR_ROLE_DINGS[14], AG_WEAR_ROLE_DINGS[15]));
const AG_WEAR_ROLE_CLEARCOAT_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_CLEARCOAT[0], AG_WEAR_ROLE_CLEARCOAT[1], AG_WEAR_ROLE_CLEARCOAT[2], AG_WEAR_ROLE_CLEARCOAT[3]), vec4<f32>(AG_WEAR_ROLE_CLEARCOAT[4], AG_WEAR_ROLE_CLEARCOAT[5], AG_WEAR_ROLE_CLEARCOAT[6], AG_WEAR_ROLE_CLEARCOAT[7]), vec4<f32>(AG_WEAR_ROLE_CLEARCOAT[8], AG_WEAR_ROLE_CLEARCOAT[9], AG_WEAR_ROLE_CLEARCOAT[10], AG_WEAR_ROLE_CLEARCOAT[11]), vec4<f32>(AG_WEAR_ROLE_CLEARCOAT[12], AG_WEAR_ROLE_CLEARCOAT[13], AG_WEAR_ROLE_CLEARCOAT[14], AG_WEAR_ROLE_CLEARCOAT[15]));
const AG_WEAR_ROLE_SUN_FADE_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_SUN_FADE[0], AG_WEAR_ROLE_SUN_FADE[1], AG_WEAR_ROLE_SUN_FADE[2], AG_WEAR_ROLE_SUN_FADE[3]), vec4<f32>(AG_WEAR_ROLE_SUN_FADE[4], AG_WEAR_ROLE_SUN_FADE[5], AG_WEAR_ROLE_SUN_FADE[6], AG_WEAR_ROLE_SUN_FADE[7]), vec4<f32>(AG_WEAR_ROLE_SUN_FADE[8], AG_WEAR_ROLE_SUN_FADE[9], AG_WEAR_ROLE_SUN_FADE[10], AG_WEAR_ROLE_SUN_FADE[11]), vec4<f32>(AG_WEAR_ROLE_SUN_FADE[12], AG_WEAR_ROLE_SUN_FADE[13], AG_WEAR_ROLE_SUN_FADE[14], AG_WEAR_ROLE_SUN_FADE[15]));
const AG_WEAR_ROLE_MASK_TRUST_V: AgWearRole = AgWearRole(vec4<f32>(AG_WEAR_ROLE_MASK_TRUST[0], AG_WEAR_ROLE_MASK_TRUST[1], AG_WEAR_ROLE_MASK_TRUST[2], AG_WEAR_ROLE_MASK_TRUST[3]), vec4<f32>(AG_WEAR_ROLE_MASK_TRUST[4], AG_WEAR_ROLE_MASK_TRUST[5], AG_WEAR_ROLE_MASK_TRUST[6], AG_WEAR_ROLE_MASK_TRUST[7]), vec4<f32>(AG_WEAR_ROLE_MASK_TRUST[8], AG_WEAR_ROLE_MASK_TRUST[9], AG_WEAR_ROLE_MASK_TRUST[10], AG_WEAR_ROLE_MASK_TRUST[11]), vec4<f32>(AG_WEAR_ROLE_MASK_TRUST[12], AG_WEAR_ROLE_MASK_TRUST[13], AG_WEAR_ROLE_MASK_TRUST[14], AG_WEAR_ROLE_MASK_TRUST[15]));

fn ag_wear_role(t: AgWearRole, slot: u32) -> f32 {
    let s = min(slot, 15u);
    let hi = s >> 2u;
    let q = select(select(select(t.d, t.c, hi == 2u), t.b, hi == 1u), t.a, hi == 0u);
    return q[s & 3u];
}

// A texture's layer `layer` from three sides at tile `tile` m, by weights `w` (sum 1).
fn ag_age_sample(p: vec3<f32>, w: vec3<f32>, tile: f32, layer: i32) -> vec4<f32> {
    let s = 1.0 / tile;
    let dx = ag_age_dx * s;
    let dy = ag_age_dy * s;
    var c = vec4<f32>(0.0);
    if (w.x > 0.0) {
        c = c + w.x * textureSampleGrad(ag_age_maps, kit_sampler, fract(p.zy * s), layer, dx.zy, dy.zy);
    }
    if (w.y > 0.0) {
        c = c + w.y * textureSampleGrad(ag_age_maps, kit_sampler, fract(p.xz * s), layer, dx.xz, dy.xz);
    }
    if (w.z > 0.0) {
        c = c + w.z * textureSampleGrad(ag_age_maps, kit_sampler, fract(p.xy * s), layer, dx.xy, dy.xy);
    }
    return c;
}

// The same at a fixed mip (the peel patches).
fn ag_age_sample_level(p: vec3<f32>, w: vec3<f32>, tile: f32, layer: i32, mip: f32) -> vec4<f32> {
    let s = 1.0 / tile;
    var c = vec4<f32>(0.0);
    if (w.x > 0.0) {
        c = c + w.x * textureSampleLevel(ag_age_maps, kit_sampler, fract(p.zy * s), layer, mip);
    }
    if (w.y > 0.0) {
        c = c + w.y * textureSampleLevel(ag_age_maps, kit_sampler, fract(p.xz * s), layer, mip);
    }
    if (w.z > 0.0) {
        c = c + w.z * textureSampleLevel(ag_age_maps, kit_sampler, fract(p.xy * s), layer, mip);
    }
    return c;
}

// A marked tell's share `c` of its channel `v` (each mark holds its rank, 0 between them),
// edge `soft`.
fn ag_age_mark(v: f32, c: f32, soft: f32) -> f32 {
    if (c <= 0.0) {
        return 0.0;
    }
    return smoothstep(1.0 - c - soft, 1.0 - c + soft, v) * step(1e-4, v);
}

// `c` screened with `tint` by `f` (a lighter, greyer film over it).
fn ag_age_screen(c: vec3<f32>, tint: vec3<f32>, f: f32) -> vec3<f32> {
    return vec3<f32>(1.0) - (vec3<f32>(1.0) - f * tint) * (vec3<f32>(1.0) - c);
}

// Before lighting: the car's age and dirt on its opaque surfaces (`ag_wear_surface`; the
// glass is CM5's). `cm8` the body's baked masks where it has them (weight 0 elsewhere).
// Order and amounts are the CM3 data half's preview (preview_wear.py), the look record's
// source: sun fade, failed clear coat (chalk, then peel), chips, road film, dust, spots,
// prints; then the clear coat over what is left.
fn ag_age_surface(g: ptr<function, AgSurf>, in: AgOut, a: AgAgent, cm8: AgWear) {
    let flags = (*g).m.flags;
    let role = (flags >> AG_ROLE_SHIFT) & 15u;
    if (role == AG_ROLE_GLASS || role == AG_ROLE_GLASS_TINT || role == AG_ROLE_INTERIOR) {
        return;
    }
    let paint = (flags & AG_M_PAINT) != 0u;
    let slot = select(select(15u, 0u, paint), role, role != 0u);
    let md = ag_models[a.model];
    let st = ag_wear_state(a);
    let hd = ag_age_header();
    let p = in.local;
    let nb = normalize(ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), (*g).n));
    let top = smoothstep(AG_WEAR_TOP_RAMP.x, AG_WEAR_TOP_RAMP.y, nb.y);
    let y = p.y - (md.wheel[0].y - md.wheel_radius);
    let dist = distance(in.world, frame.cam_pos.xyz);
    // within the far tier the textures; the marks fade out toward it (under a pixel)
    let textured = dist < AG_WEAR_TIERS_M.y && hd.w > 0.5;
    let fine = 1.0 - smoothstep(AG_WEAR_TIERS_M.x, AG_WEAR_TIERS_M.y, dist);
    var w = pow(abs(nb), vec3<f32>(4.0));
    w = w / max(w.x + w.y + w.z, 1e-4);
    w = select(w, vec3<f32>(0.0), w < vec3<f32>(0.02));
    w = w / max(w.x + w.y + w.z, 1e-4);
    // the channels' means past the textured tier (rank-equalised: 0.5; marks: none)
    var dust_v = 0.5;
    var film_v = 0.5;
    var spots_v = 0.0;
    var prints_v = 0.0;
    var chips_v = 0.0;
    var swirl_v = 0.0;
    var peel_v = 0.5;
    var region_v = 0.5;
    if (textured) {
        // one read for the channels that share a tile (the tiles are constants: folded)
        let scan = ag_age_sample(p, w, AG_WEAR_DUST_TILE_M, 0);
        dust_v = scan.r;
        var streak = scan.b;
        if (AG_WEAR_STREAKS_TILE_M != AG_WEAR_DUST_TILE_M) {
            streak = ag_age_sample(p, w, AG_WEAR_STREAKS_TILE_M, 0).b;
        }
        film_v = max(ag_age_sample(p, w, AG_WEAR_SPECKS_TILE_M, 0).g, AG_WEAR_STREAKS * streak);
        spots_v = ag_age_sample(p, w, AG_WEAR_SPOTS_TILE_M, 0).a;
        prints_v = ag_age_sample(p, w, AG_WEAR_PRINTS_TILE_M, 1).r;
        let marks = ag_age_sample(p, w, AG_WEAR_CHIP_TILE_M, 1);
        chips_v = marks.g;
        var swirl = marks.ba;
        if (AG_WEAR_SWIRL_TILE_M != AG_WEAR_CHIP_TILE_M) {
            swirl = ag_age_sample(p, w, AG_WEAR_SWIRL_TILE_M, 1).ba;
        }
        let sw = swirl * 2.0 - 1.0;
        swirl_v = length(sw);
        peel_v = ag_age_sample_level(p, w, AG_WEAR_PEEL_TILE_M, 0, max(AG_WEAR_PEEL_MIP - f32(AG_AGE_TOP), 0.0)).r;
        region_v = ag_age_sample_level(p, w, AG_WEAR_PEEL_TILE_M, 0, max(AG_WEAR_CHALK_MIP - f32(AG_AGE_TOP), 0.0)).r;
    }
    let wet = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
    // CM8's dirt mask where the bake is trusted (1 at its mean)
    let held = mix(1.0, AG_WEAR_DIRT_MASK.x + AG_WEAR_DIRT_MASK.y * cm8.m.a, ag_wear_role(AG_WEAR_ROLE_MASK_TRUST_V, slot) * cm8.w);
    var s = (*g).s;

    // sun: trim greys, lens covers yellow and haze, tyres bloom brown
    let fade = select(select(st.lv2.x, st.lv2.y, role == AG_ROLE_LENS), st.lv2.z, role == AG_ROLE_TYRE) * ag_wear_role(AG_WEAR_ROLE_SUN_FADE_V, slot);
    let faded = select(select(AG_WEAR_TRIM_FADED, AG_WEAR_LENS_YELLOW, role == AG_ROLE_LENS), AG_WEAR_TYRE_BLOOM, role == AG_ROLE_TYRE);
    s.albedo = mix(s.albedo, faded, fade * AG_WEAR_FADE_SHARE);
    if (role == AG_ROLE_LENS) {
        s.rough = mix(s.rough, AG_WEAR_LENS_ROUGH.x, fade * AG_WEAR_LENS_ROUGH.y);
    }

    // failed clear coat on the sun-facing tops (the paint's class from the car's paint code):
    // one broad region read from a coarse mip, soft-edged, all of it chalked; the base coat
    // bared only in a ragged band along its edge (the finer mip), by the peel share
    let coat_c = ag_age_coat(st, ag_unpack_srgb(a.color), s.metal > 0.1) * (AG_WEAR_COAT_TOPS.x + AG_WEAR_COAT_TOPS.y * top) * ag_wear_role(AG_WEAR_ROLE_CLEARCOAT_V, slot);
    let rv = saturate(0.5 + (region_v - 0.5) * AG_WEAR_CHALK_CONTRAST);
    let pv = saturate(0.5 + (peel_v - 0.5) * AG_WEAR_PEEL_CONTRAST);
    let chalk = select(coat_c, smoothstep(1.0 - coat_c - AG_WEAR_CHALK_SOFT, 1.0 - coat_c + AG_WEAR_CHALK_SOFT, rv), textured) * step(1e-4, coat_c);
    // the edge band: 1 mid-edge, 0 well inside and outside (its mean past the tier: the
    // share of a field at 1 - c that lies in the band, about 2 c (1 - c))
    let edge = select(2.0 * coat_c * (1.0 - coat_c), 4.0 * chalk * (1.0 - chalk), textured);
    let peel_c = AG_WEAR_PEEL_BAND * edge;
    let peel = select(peel_c, smoothstep(1.0 - peel_c - AG_WEAR_PEEL_SOFT, 1.0 - peel_c + AG_WEAR_PEEL_SOFT, pv), textured) * step(1e-4, peel_c);
    s.albedo = mix(s.albedo, ag_age_screen(s.albedo, AG_WEAR_CHALK_TINT, AG_WEAR_CHALK_SCREEN), chalk);
    s.albedo = mix(s.albedo, ag_age_screen(s.albedo, AG_WEAR_PEEL_TINT, AG_WEAR_PEEL_SCREEN), peel);

    // stone chips: the front's faces ahead of the front axle, and low on the body
    let front = max(max(md.wheel[0].z, md.wheel[1].z), max(md.wheel[2].z, md.wheel[3].z));
    let zone = max(select(0.0, 1.0, p.z > front && nb.z > 0.3), 1.0 - smoothstep(0.6 * AG_WEAR_CHIP_LOW_M, AG_WEAR_CHIP_LOW_M, y));
    let chip = ag_age_mark(chips_v, st.lv1.z * zone * ag_wear_role(AG_WEAR_ROLE_CHIPS_V, slot), 0.01) * fine;
    s.albedo = mix(s.albedo, AG_WEAR_CHIP_COLOUR, chip);

    // road film low on the body and dust over it, as densities whose mean is the level
    let film_h = pow(1.0 - smoothstep(AG_WEAR_FILM_LOW_M, AG_WEAR_FILM_TOP_M, y), AG_WEAR_FILM_FALLOFF);
    let film = saturate(saturate(st.lv0.z * film_h * held * ag_wear_role(AG_WEAR_ROLE_FILM_V, slot)) * (1.0 - 0.5 * AG_WEAR_FILM_GRAIN + AG_WEAR_FILM_GRAIN * film_v));
    let dust = saturate(saturate(mix(st.lv0.y, st.lv0.x, top) * held * ag_wear_role(AG_WEAR_ROLE_DUST_V, slot)) * (1.0 - 0.5 * AG_WEAR_DUST_GRAIN + AG_WEAR_DUST_GRAIN * dust_v));
    s.albedo = mix(s.albedo, AG_WEAR_FILM_COLOUR * mix(1.0, AG_WEAR_FILM_WET, wet), film * AG_WEAR_FILM_OPACITY);
    s.albedo = mix(s.albedo, AG_WEAR_DUST_COLOUR * mix(1.0, AG_WEAR_DUST_WET, wet), dust * AG_WEAR_DUST_OPACITY);

    // dried spots (gone while wet) and prints in the handles' band on steep faces
    let spot = ag_age_mark(spots_v, st.lv0.w * (AG_WEAR_SPOT_TOPS.x + AG_WEAR_SPOT_TOPS.y * top) * (1.0 - wet) * ag_wear_role(AG_WEAR_ROLE_SPOTS_V, slot), 0.02) * fine;
    s.albedo = mix(s.albedo, AG_WEAR_SPOT_COLOUR, spot * AG_WEAR_SPOT_OPACITY);
    let b = AG_WEAR_PRINTS_BAND_M;
    let band = smoothstep(b.x - 0.05, b.x + 0.05, y) * (1.0 - smoothstep(b.y - 0.05, b.y + 0.05, y)) * (1.0 - smoothstep(0.6, 0.8, abs(nb.y)));
    let print = ag_age_mark(prints_v, st.lv1.x * band * ag_wear_role(AG_WEAR_ROLE_PRINTS_V, slot), AG_WEAR_DUST_SOFT) * fine;
    s.albedo = mix(s.albedo, AG_WEAR_PRINT_COLOUR, print * AG_WEAR_PRINT_OPACITY);

    let dirty = max(dust, film);
    s.rough = mix(s.rough, AG_WEAR_DIRT_ROUGH, dirty);
    s.rough = mix(s.rough, AG_WEAR_PEEL_ROUGH, max(peel, chip));
    s.rough = mix(s.rough, AG_WEAR_PRINT_ROUGH.x, print * AG_WEAR_PRINT_ROUGH.y);
    s.metal = s.metal * (1.0 - max(dirty, max(peel, chip)));

    // the clear coat over it: hidden by dirt, gone where peeled or chipped, dulled where
    // chalked, rougher on wash swirls (their share past the fine tier)
    sky_coat = sky_coat * (1.0 - AG_WEAR_DIRT_COAT * dirty) * (1.0 - max(peel, chip)) * (1.0 - AG_WEAR_CHALK_COAT * chalk);
    let sw_c = st.lv1.y * ag_wear_role(AG_WEAR_ROLE_SWIRLS_V, slot) * AG_WEAR_SWIRL_REACH;
    let swirl = mix(sw_c, select(0.0, 1.0, swirl_v > 1.0 - sw_c && sw_c > 0.001), fine);
    sky_coat_rough = mix(sky_coat_rough, AG_WEAR_SWIRL_COAT_ROUGH.x, swirl * AG_WEAR_SWIRL_COAT_ROUGH.y);
    sky_coat_rough = mix(sky_coat_rough, AG_WEAR_CHALK_COAT_ROUGH, chalk);
    if (AG_AGE_VIEW == 1u) {
        // (car_age.rs `set_view`) the region channel, the failed coat, the bared base coat
        s.albedo = vec3<f32>(rv, chalk, peel);
        s.metal = 0.0;
        s.rough = 1.0;
        sky_coat = 0.0;
    }
    (*g).s = s;
}

// (car_age.rs `set_view`; evidence) 0 the layer, 1 a debug view: red the region channel,
// green the failed coat, blue the bared base coat.
const AG_AGE_VIEW: u32 = 0u;
