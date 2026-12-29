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
// the textures are in (1) or not (0)], then the models' measured handle centres.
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
const AG_WEAR_DUST_GRAIN: f32 = 0.3;
const AG_WEAR_DUST_WET: f32 = 0.55;
const AG_WEAR_FILM_COLOUR: vec3<f32> = vec3<f32>(0.217, 0.1865, 0.1585);
const AG_WEAR_FILM_LOW_M: f32 = 0.4;
const AG_WEAR_FILM_TOP_M: f32 = 0.95;
const AG_WEAR_FILM_BEHIND_M: vec2<f32> = vec2<f32>(0.5, 1.0);
const AG_WEAR_FILM_SQUARE_BACK: f32 = 1.5;
const AG_WEAR_FILM_BACK_RAMP: vec2<f32> = vec2<f32>(0.4, 0.7);
const AG_WEAR_SPECKS_TILE_M: f32 = 0.5;
const AG_WEAR_STREAKS_TILE_M: f32 = 1.0;
const AG_WEAR_FILM_FALLOFF: f32 = 2.0;
const AG_WEAR_FILM_GRAIN: f32 = 0.4;
const AG_WEAR_FILM_WET: f32 = 0.6;
const AG_WEAR_SPOTS_TILE_M: f32 = 0.25;
const AG_WEAR_PRINTS_TILE_M: f32 = 0.244;
const AG_WEAR_PRINTS_BAND_M: vec2<f32> = vec2<f32>(0.8, 1.15);
const AG_WEAR_PRINT_HANDLE_M: f32 = 0.12;
const AG_WEAR_STEEP_RAMP: vec2<f32> = vec2<f32>(0.6, 0.8);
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
const AG_WEAR_ROLE_DUST: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.15, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
const AG_WEAR_ROLE_FILM: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.15, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0);
const AG_WEAR_ROLE_SPOTS: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.5, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5);
const AG_WEAR_ROLE_PRINTS: array<f32, 16> = array<f32, 16>(1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5);
const AG_WEAR_ROLE_SWIRLS: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0);
const AG_WEAR_ROLE_CHIPS: array<f32, 16> = array<f32, 16>(1.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5);
const AG_WEAR_ROLE_DINGS: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
const AG_WEAR_ROLE_CLEARCOAT: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
const AG_WEAR_ROLE_SUN_FADE: array<f32, 16> = array<f32, 16>(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0);
const AG_WEAR_ROLE_MASK_TRUST: array<f32, 16> = array<f32, 16>(1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
const AG_WEAR_TOP_RAMP: vec2<f32> = vec2<f32>(0.35, 0.8);
const AG_WEAR_DIRT_MASK: vec2<f32> = vec2<f32>(0.6, 0.8);
const AG_WEAR_DUST_OPACITY: f32 = 0.12;
const AG_WEAR_FILM_OPACITY: f32 = 0.5;
const AG_WEAR_DIRT_ROUGH: f32 = 0.9;
const AG_WEAR_DIRT_COAT: f32 = 0.9;
const AG_WEAR_STREAKS: f32 = 0.9;
const AG_WEAR_COAT_TOPS: vec2<f32> = vec2<f32>(0.0, 0.0);
const AG_WEAR_CHALK_SOFT: f32 = 0.15;
const AG_WEAR_CHALK_MIP: f32 = 6.0;
const AG_WEAR_CHALK_CONTRAST: f32 = 2.214;
const AG_WEAR_METALLIC_FROM: f32 = 0.1;
const AG_WEAR_CHALK_TINT: vec3<f32> = vec3<f32>(0.75, 0.63, 0.49);
const AG_WEAR_CHALK_EDGE: f32 = 1.0;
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
const AG_WEAR_SPOT_COVER: f32 = 0.25;
const AG_WEAR_SPOT_TOPS: vec2<f32> = vec2<f32>(0.5, 0.5);
const AG_WEAR_PRINT_COLOUR: vec3<f32> = vec3<f32>(0.3, 0.3, 0.3);
const AG_WEAR_PRINT_OPACITY: f32 = 0.03;
const AG_WEAR_PRINT_ROUGH: vec2<f32> = vec2<f32>(0.35, 0.2);
const AG_WEAR_SWIRL_REACH: f32 = 0.9;
const AG_WEAR_SWIRL_COAT_ROUGH: vec2<f32> = vec2<f32>(0.3, 0.7);
const AG_WEAR_SWIRL_GLINT: f32 = 0.05;
const AG_WEAR_DING_SLOPE: f32 = 0.04;
const AG_WEAR_DING_RADIUS_M: f32 = 0.018;
const AG_WEAR_SCUFF_HALF_M: vec2<f32> = vec2<f32>(0.09, 0.018);
const AG_WEAR_SCUFF_COLOUR: vec3<f32> = vec3<f32>(0.34, 0.33, 0.31);
const AG_WEAR_SCUFF_OPACITY: f32 = 0.7;
const AG_WEAR_SCUFF_ROUGH: f32 = 0.8;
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
// (car_age.rs `HANDLE_ROWS`, `HANDLES_PER_ROW`) the measured door-handle centres: 4 texels a
// model (FL, FR, RL, RR xyz), 48 models a row; an absent handle is (0, 0, 0).
const AG_AGE_HANDLE_ROW: u32 = AG_AGE_HEAD_ROW + 1u;
const AG_AGE_HANDLES_ROW: u32 = 48u;

// (car_age.rs `OWN_ROW`) the cars with an edit of their own, by the instance's third clip byte
// (0: none); a car whose clip bytes are its panels (it has a palette) keeps its key's place.
const AG_AGE_OWN: u32 = (AG_AGE_HANDLE_ROW + 4u) * AG_AGE_KEYS_ROW;

fn ag_age_header() -> vec4<f32> {
    return bitcast<vec4<f32>>(ag_age_texel(vec2<u32>(0u, AG_AGE_HEAD_ROW)));
}

fn ag_age_handle(model: u32, i: u32) -> vec3<f32> {
    let at = vec2<u32>((model % AG_AGE_HANDLES_ROW) * 4u + min(i, 3u), AG_AGE_HANDLE_ROW + model / AG_AGE_HANDLES_ROW);
    return bitcast<vec3<f32>>(ag_age_texel(at).xyz);
}

// Whether model `m` is a fleet body (police, taxi, delivery van: car_age.rs `fleet_body`).
fn ag_age_fleet(m: u32) -> bool {
    let bits = ag_age_texel(vec2<u32>(1u + m / 128u, AG_AGE_HEAD_ROW));
    return ((bits[(m / 32u) % 4u] >> (m % 32u)) & 1u) != 0u;
}

fn ag_wear_state(a: AgAgent) -> AgWearState {
    let own = select(0u, (a.clip >> 16u) & 255u, ag_models[a.model].skeleton == 0u);
    let k = select(ag_age_key(a) + select(0u, AG_AGE_KEYS, ag_age_fleet(a.model)), AG_AGE_OWN + own, own != 0u);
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
    let light = metallic & ((y > hd.y) | (lin.b > max(lin.r, lin.g)));
    return select(select(st.coat.z, st.coat.y, light), st.coat.x, y < hd.x);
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

// A seeded unit draw (0..1) for mark `k` of a car (`seed` its packed low 32 bits).
fn ag_age_unit(seed: u32, k: u32) -> f32 {
    let q = f32(k);
    return st_hash(vec2<f32>(f32(seed & 0xffffu) + q * 1.37, f32(seed >> 16u) + q * 2.11));
}

// The smudge zone at body-local `p` around the model's measured handles (`model`):
// 1 at a handle, falling to 0 at `AG_WEAR_PRINT_HANDLE_M` from it.
fn ag_age_prints_at(p: vec3<f32>, model: u32) -> f32 {
    var m = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let d = length(p - ag_age_handle(model, i)) / AG_WEAR_PRINT_HANDLE_M;
        let e = saturate(1.0 - d);
        m = max(m, e * (2.0 - e));
    }
    return m;
}

// Road spray behind one wheel (`w` its pivot, `behind` the record's [near, far] metres
// behind it, `wr` the lateral reach): 1 on the body side beside the wheel's throw.
fn ag_age_spray(p: vec3<f32>, w: vec4<f32>, behind: vec2<f32>, wr: f32) -> f32 {
    let d = w.z - p.z;
    let along = smoothstep(0.0, behind.x, d) * (1.0 - smoothstep(behind.x, behind.y, d));
    let across = 1.0 - smoothstep(0.0, wr, abs(abs(p.x) - abs(w.x)));
    return along * across;
}

// A marked tell's share `c` of its channel `v` (each mark holds its rank, 0 between them),
// edge `soft`.
fn ag_age_mark(v: f32, c: f32, soft: f32) -> f32 {
    return select(smoothstep(1.0 - c - soft, 1.0 - c + soft, v) * step(1e-4, v), 0.0, c <= 0.0);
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
    // (and a mirror's silvered glass, agents_draw.wgsl AG_MIRROR_ROUGH: wiped, as the panes are)
    if (role == AG_ROLE_GLASS || role == AG_ROLE_GLASS_TINT || role == AG_ROLE_INTERIOR || (*g).s.rough <= 0.02) {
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
    var swirl2 = vec2<f32>(0.0);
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
        swirl2 = swirl * 2.0 - 1.0;
        swirl_v = length(swirl2);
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
    s.rough = select(s.rough, mix(s.rough, AG_WEAR_LENS_ROUGH.x, fade * AG_WEAR_LENS_ROUGH.y), role == AG_ROLE_LENS);

    // failed clear coat on the sun-facing tops (the paint's class from the car's paint code):
    // one broad region read from a coarse mip, soft-edged, all of it chalked; the base coat
    // bared only in a ragged band along its edge (the finer mip), by the peel share
    let coat_c = ag_age_coat(st, ag_unpack_srgb(a.color), s.metal /* CAR_PAINT_FLAKES */ > AG_WEAR_METALLIC_FROM) * (AG_WEAR_COAT_TOPS.x + AG_WEAR_COAT_TOPS.y * top) * ag_wear_role(AG_WEAR_ROLE_CLEARCOAT_V, slot);
    // the coarse region's edge gains the finer mip's deviation from the coarse mip, so it
    // breaks into the scan's grain instead of the mip's bilinear cells
    let rv = saturate(0.5 + (region_v - 0.5) * AG_WEAR_CHALK_CONTRAST + (peel_v - region_v) * AG_WEAR_CHALK_EDGE * fine);
    let pv = saturate(0.5 + (peel_v - 0.5) * AG_WEAR_PEEL_CONTRAST);
    let chalk = select(coat_c, smoothstep(1.0 - coat_c - AG_WEAR_CHALK_SOFT, 1.0 - coat_c + AG_WEAR_CHALK_SOFT, rv), textured) * step(1e-4, coat_c);
    // the edge band: 1 mid-edge, 0 well inside and outside (its mean past the tier: the
    // share of a field at 1 - c that lies in the band, about 2 c (1 - c))
    let edge = select(2.0 * coat_c * (1.0 - coat_c), 4.0 * chalk * (1.0 - chalk), textured);
    let peel_c = AG_WEAR_PEEL_BAND * edge * fine;
    let peel = select(peel_c, smoothstep(1.0 - peel_c - AG_WEAR_PEEL_SOFT, 1.0 - peel_c + AG_WEAR_PEEL_SOFT, pv), textured) * step(1e-4, peel_c);
    s.albedo = mix(s.albedo, ag_age_screen(s.albedo, AG_WEAR_CHALK_TINT, AG_WEAR_CHALK_SCREEN), chalk);
    s.albedo = mix(s.albedo, ag_age_screen(s.albedo, AG_WEAR_PEEL_TINT, AG_WEAR_PEEL_SCREEN), peel);

    // stone chips: the front's faces ahead of the front axle, and low on the body
    let front = max(max(md.wheel[0].z, md.wheel[1].z), max(md.wheel[2].z, md.wheel[3].z));
    let rear = min(min(md.wheel[0].z, md.wheel[1].z), min(md.wheel[2].z, md.wheel[3].z));
    let zone = max(select(0.0, 1.0, p.z > front && nb.z > 0.3), 1.0 - smoothstep(0.6 * AG_WEAR_CHIP_LOW_M, AG_WEAR_CHIP_LOW_M, y));
    let chip = ag_age_mark(chips_v, st.lv1.z * zone * ag_wear_role(AG_WEAR_ROLE_CHIPS_V, slot), 0.01) * fine;
    s.albedo = mix(s.albedo, AG_WEAR_CHIP_COLOUR, chip);

    // parking damage: seeded door dings in the door band and bumper scuffs in the bumper band
    let steep = 1.0 - smoothstep(AG_WEAR_STEEP_RAMP.x, AG_WEAR_STEEP_RAMP.y, abs(nb.y));
    let mark_role = ag_wear_role(AG_WEAR_ROLE_DINGS_V, slot) * fine * steep;
    let sx = select(-1.0, 1.0, nb.x >= 0.0);
    var ding_m = 0.0;
    let db = AG_WEAR_DOOR_BAND_M;
    if (st.dings > 0u && mark_role > 0.0 && abs(nb.x) > abs(nb.z) && y > db.x - AG_WEAR_DING_RADIUS_M && y < db.y + AG_WEAR_DING_RADIUS_M) {
        for (var k = 0u; k < st.dings; k = k + 1u) {
            let z0 = mix(rear, front, ag_age_unit(st.seed, k * 4u + 1u));
            let y0 = mix(db.x, db.y, ag_age_unit(st.seed, k * 4u + 2u));
            let side = select(-1.0, 1.0, ag_age_unit(st.seed, k * 4u + 3u) >= 0.5);
            if (sx == side) {
                let d = length(vec2<f32>(p.z - z0, p.y - y0)) / AG_WEAR_DING_RADIUS_M;
                // a door ding is a shallow dimple, seen in what the paint mirrors; only some broke
                // the paint, in a chip a few millimetres across at the bottom
                let chip_core = 1.0 - smoothstep(0.1, 0.18, d);
                ding_m = max(ding_m, chip_core * mark_role * step(0.6, ag_age_unit(st.seed, k * 4u + 4u)));
                if (d < 1.0 && d > 1e-4) {
                    let slope = AG_WEAR_DING_SLOPE * 2.6 * d * (1.0 - d * d) * mark_role;
                    let out = (ag_rotate(a.rot, vec3<f32>(0.0, 0.0, 1.0)) * (p.z - z0) + ag_rotate(a.rot, vec3<f32>(0.0, 1.0, 0.0)) * (p.y - y0)) / (d * AG_WEAR_DING_RADIUS_M);
                    s.n = normalize(s.n - out * slope);
                }
            }
        }
    }
    var scuff_m = 0.0;
    let sb = AG_WEAR_BUMPER_BAND_M;
    let sh = AG_WEAR_SCUFF_HALF_M;
    if (st.scuffs > 0u && mark_role > 0.0 && y > sb.x - sh.y && y < sb.y + sh.y) {
        let track = max(max(abs(md.wheel[0].x), abs(md.wheel[1].x)), max(abs(md.wheel[2].x), abs(md.wheel[3].x)));
        for (var k = 0u; k < st.scuffs; k = k + 1u) {
            let y0 = mix(sb.x, sb.y, ag_age_unit(st.seed, 80u + k * 5u + 1u));
            let kind = ag_age_unit(st.seed, 80u + k * 5u + 2u);
            let pick = ag_age_unit(st.seed, 80u + k * 5u + 3u);
            let along = (ag_age_unit(st.seed, 80u + k * 5u + 4u) - 0.5) * 2.0;
            if (kind < 0.5) {
                let side = select(-1.0, 1.0, pick >= 0.5);
                let z0 = md.center.z + along * md.radius;
                if (abs(nb.x) > abs(nb.z) && sx == side) {
                    let d = length(vec2<f32>((p.z - z0) / sh.x, (p.y - y0) / sh.y));
                    let e = saturate(1.0 - d);
                    scuff_m = max(scuff_m, e * (2.0 - e) * mark_role);
                }
            } else {
                let front_face = pick >= 0.5;
                let x0 = along * track;
                let facing = select(0.0, 1.0, nb.z > 0.0);
                let want = select(0.0, 1.0, front_face);
                if (abs(nb.z) >= abs(nb.x) && facing == want) {
                    let d = length(vec2<f32>((p.x - x0) / sh.x, (p.y - y0) / sh.y));
                    let e = saturate(1.0 - d);
                    scuff_m = max(scuff_m, e * (2.0 - e) * mark_role);
                }
            }
        }
    }
    s.albedo = mix(s.albedo, AG_WEAR_CHIP_COLOUR, ding_m);
    s.albedo = mix(s.albedo, AG_WEAR_SCUFF_COLOUR, scuff_m * AG_WEAR_SCUFF_OPACITY);

    // road film low on the body, behind each wheel's throw and on a square back's rear face,
    // and dust over it, as densities whose mean is the level
    let behind = AG_WEAR_FILM_BEHIND_M;
    let wr = max(md.wheel_radius, 0.2);
    let spray = max(
        max(ag_age_spray(p, md.wheel[0], behind, wr), ag_age_spray(p, md.wheel[1], behind, wr)),
        max(ag_age_spray(p, md.wheel[2], behind, wr), ag_age_spray(p, md.wheel[3], behind, wr))
    );
    let back = smoothstep(AG_WEAR_FILM_BACK_RAMP.x, AG_WEAR_FILM_BACK_RAMP.y, -nb.z);
    let boost = 1.0 + max(spray, (AG_WEAR_FILM_SQUARE_BACK - 1.0) * back);
    let film_h = pow(1.0 - smoothstep(AG_WEAR_FILM_LOW_M, AG_WEAR_FILM_TOP_M, y), AG_WEAR_FILM_FALLOFF);
    let film = saturate(saturate(st.lv0.z * film_h * boost * held * ag_wear_role(AG_WEAR_ROLE_FILM_V, slot)) * (1.0 - 0.5 * AG_WEAR_FILM_GRAIN + AG_WEAR_FILM_GRAIN * film_v));
    let dust = saturate(saturate(mix(st.lv0.y, st.lv0.x, top) * held * ag_wear_role(AG_WEAR_ROLE_DUST_V, slot)) * (1.0 - 0.5 * AG_WEAR_DUST_GRAIN + AG_WEAR_DUST_GRAIN * dust_v));
    s.albedo = mix(s.albedo, AG_WEAR_FILM_COLOUR * mix(1.0, AG_WEAR_FILM_WET, wet), film * AG_WEAR_FILM_OPACITY);
    s.albedo = mix(s.albedo, AG_WEAR_DUST_COLOUR * mix(1.0, AG_WEAR_DUST_WET, wet), dust * AG_WEAR_DUST_OPACITY);

    // dried spots (gone while wet) and prints at the measured handles on steep faces
    let spot_c = st.lv0.w * (AG_WEAR_SPOT_TOPS.x + AG_WEAR_SPOT_TOPS.y * top) * (1.0 - wet) * ag_wear_role(AG_WEAR_ROLE_SPOTS_V, slot);
    // a mipped mark map holds a mean, not ranks: thresholded, the spots covered 80 % of a
    // panel at 5 m (their 25 % of it up close), so past their size they show their mean cover
    let spot_px = max(length(ag_age_dx), length(ag_age_dy));
    let spot = mix(ag_age_mark(spots_v, spot_c, 0.02), AG_WEAR_SPOT_COVER * spot_c, smoothstep(0.00025, 0.001, spot_px)) * fine;
    s.albedo = mix(s.albedo, AG_WEAR_SPOT_COLOUR, spot * AG_WEAR_SPOT_OPACITY);
    let hb = AG_WEAR_PRINTS_BAND_M;
    var print = 0.0;
    if (textured && fine > 0.0 && st.lv1.x > 0.0 && y > hb.x - AG_WEAR_PRINT_HANDLE_M && y < hb.y + AG_WEAR_PRINT_HANDLE_M) {
        let print_c = st.lv1.x * ag_age_prints_at(p, a.model) * steep * ag_wear_role(AG_WEAR_ROLE_PRINTS_V, slot);
        print = ag_age_mark(prints_v, print_c, AG_WEAR_DUST_SOFT) * fine;
    }
    s.albedo = mix(s.albedo, AG_WEAR_PRINT_COLOUR, print * AG_WEAR_PRINT_OPACITY);

    // only the covered share hides the paint and its clear coat
    let dirty = max(dust * AG_WEAR_DUST_OPACITY, film * AG_WEAR_FILM_OPACITY);
    let damage = max(max(peel, chip), max(ding_m, scuff_m));
    s.rough = mix(s.rough, AG_WEAR_DIRT_ROUGH, dirty);
    s.rough = mix(s.rough, AG_WEAR_PEEL_ROUGH, max(peel, chip));
    s.rough = mix(s.rough, AG_WEAR_SCUFF_ROUGH, scuff_m);
    s.rough = mix(s.rough, AG_WEAR_PRINT_ROUGH.x, print * AG_WEAR_PRINT_ROUGH.y);
    s.metal = s.metal * (1.0 - max(dirty, damage));

    // the clear coat over it: hidden by dirt, gone where peeled or chipped, dulled where
    // chalked, rougher on wash swirls (their share past the fine tier)
    sky_coat = sky_coat * (1.0 - AG_WEAR_DIRT_COAT * dirty) * (1.0 - damage) * (1.0 - AG_WEAR_CHALK_COAT * chalk);
    let sw_c = st.lv1.y * ag_wear_role(AG_WEAR_ROLE_SWIRLS_V, slot) * AG_WEAR_SWIRL_REACH;
    let sw_sel = select(0.0, 1.0, swirl_v > 1.0 - sw_c && sw_c > 0.001);
    let swirl = mix(sw_c, sw_sel, fine);
    sky_coat_rough = mix(sky_coat_rough, AG_WEAR_SWIRL_COAT_ROUGH.x, swirl * AG_WEAR_SWIRL_COAT_ROUGH.y);
    // swirl glints: the direction channels (marks B, A as cos 2t, sin 2t) tilt the coat's
    // normal across each scratch, so its highlight glints along the scratch round the sun
    let sw_glint = sw_sel * fine;
    // (single scattered pixels: both sides computed and selected, agents_draw.wgsl `ag_cp_settle`)
    let sl = length(swirl2);
    let dir2 = swirl2 / max(sl, 1e-20);
    let hv2 = vec2<f32>(1.0 + dir2.x, dir2.y);
    let hl = length(hv2);
    let t2 = select(vec2<f32>(0.0, 1.0), hv2 / max(hl, 1e-4), hl > 1e-4);
    let tl = select(select(vec3<f32>(t2.x, t2.y, 0.0), vec3<f32>(t2.x, 0.0, t2.y), w.y >= w.z), vec3<f32>(0.0, t2.y, t2.x), (w.x >= w.y) & (w.x >= w.z));
    let tw = ag_rotate(a.rot, tl);
    let nrm = normalize(s.n);
    let tt = tw - nrm * dot(tw, nrm);
    let tlen = length(tt);
    let across = cross(nrm, tt / max(tlen, 1e-4));
    s.n = select(s.n, normalize(s.n + across * (AG_WEAR_SWIRL_GLINT * sw_glint)), textured & (sw_glint > 0.0) & (sl > 0.0) & (tlen > 1e-4));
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
