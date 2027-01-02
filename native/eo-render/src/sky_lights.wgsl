// the city's lights each frame, GPU-driven (appended to look_common.wgsl
// and sky_light's SkyLight record): (1) gather the street lamps near the
// camera and two low-beam headlamps per lit vehicle from the agent instances
// into one frame list (one invocation per lamp and per agent, an atomic
// append), (2) assign them to a froxel grid (16 x 9 tiles x 24 log-depth
// slices, one workgroup per cluster, at most 32 lights each), which the city
// shader loops over (sky_light.wgsl `sky_local_lights`). No CPU work per
// light per frame. The street lamps are the props slice's real ones (the
// JS district lights with the JS lamp-pool optics, `PropsGpu::lights_buffer`)
// where its tiles are resident, and the JS fallback placement elsewhere.

struct SkyLight {
    pos: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    range: f32,
    dir: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    size: f32,
    pad: f32,
};

struct LtAgent {
    pos: vec3<f32>,
    model: u32,
    rot: vec4<f32>,
    color: u32,
    flags: u32,
    anim: f32,
    steer: f32,
    speed: f32,
    scale: f32,
    clip_phase: f32,
    clip: u32,
};

// Mirrors agents_types.wgsl `AgModel` (eo-agents `GpuModel`, 144 bytes): it
// reads the same buffer, so its stride must match field for field (agents.rs
// test `every_model_mirror_is_the_agent_model`).
struct LtModel {
    meshes: vec4<u32>,
    wheel: array<vec4<f32>, 4>,
    center: vec3<f32>,
    radius: f32,
    model_class: u32,
    skeleton: u32,
    joints: u32,
    wheel_radius: f32,
    driver_door: vec4<f32>,
    pad: vec4<u32>,
};

struct LtParams {
    // x street lamps, y agents, z frame cap, w agents valid (1/0)
    counts: vec4<u32>,
    // x units per candela (lamps on), y headlamp units per candela (lamps on), z lamp reach m, w headlamp reach m
    scale: vec4<f32>,
    // props lamps: x units per JS candela (lamps on), y any props tile resident (1/0),
    // z the RP-8 pool peak in units (lamps on), w a tunnel bore's lamps' pool
    // peak in units (`--tunnels`: lit round the clock; 0 without bores)
    props: vec4<f32>,
    // the waterside cells: x, z of the grid's corner, cell m, unused
    water: vec4<f32>,
    // the waterside cells: columns, rows
    water_n: vec4<u32>,
    // (lighting, `--light-shadows`) SF's 3000 K LED lamps: rgb their colour at unit
    // luminance, w 1 on (0: the colours as given); `led_key` the JS street lamp role's
    // chromaticity key (largest channel 1), w the tolerance (sky.rs `led_params`).
    led: vec4<f32>,
    led_key: vec4<f32>,
    // (`--shop-light`, stage N1; shop_lights.rs) the shop windows' lights: x how
    // many, y units per candela (the lamps' scale times the rooms' dusk; 0 by
    // day or without them), z the drawn hour, w the eye distance they are gathered within.
    shops: vec4<f32>,
    // Half-open editor suffix before the signal lenses, and current units per candela.
    editor_slots: vec2<u32>,
    editor_scale: f32,
    editor_pad: u32,
// sf:SUPERMARKET|INTERIOR_VOLUMES_ALL+
    // (`--supermarket`, `--interior-volumes`) interior practicals (open day and night): x units per
    // candela (0 without them), y the eye distance they are gathered within.
    interior: vec4<f32>,
// sf:end
};

/// eo_render::props::GpuLampLight (64 bytes): a district street light's
/// luminaire with the JS lamp practical (a spot aimed down from a virtual
/// source `source_lift` m above the head; `lampPoolOptics`).
struct PropLamp {
    pos: vec3<f32>,
    range: f32,
    colour: vec3<f32>,
    intensity: f32,
    angle: f32,
    penumbra: f32,
    decay: f32,
    source_lift: f32,
    kind: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> skyu: Sky;
@group(0) @binding(1) var<storage, read> lt_lamps: array<SkyLight>;
@group(0) @binding(2) var<storage, read_write> lt_frame: array<SkyLight>;
@group(0) @binding(3) var<storage, read_write> lt_count: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> lt_clusters: array<u32>;
@group(0) @binding(5) var<storage, read> lt_agents: array<LtAgent>;
@group(0) @binding(6) var<storage, read> lt_models: array<LtModel>;
@group(0) @binding(7) var<uniform> lt: LtParams;
// The luminaires drawn this frame (near and far, to SPRITE_REACH): the fx
// pass draws each one's lens and air light, and under the far ones (past the
// clusters' reach, not shaded) the pool it throws on the street as a decal.
@group(0) @binding(8) var<storage, read_write> lt_sprites: array<SkyLight>;
// The props slice's lamp lights and `[slots in use, capacity, 0, 0]`.
@group(0) @binding(9) var<storage, read> lt_props: array<PropLamp>;
@group(0) @binding(10) var<storage, read> lt_props_n: array<u32>;
// Bit masks: the props tiles resident (STREET_TILE_M keys -128..127 on each
// axis, LT_TILE_WORDS words), then the waterside cells.
@group(0) @binding(11) var<storage, read> lt_mask: array<u32>;

/// eo_render::shop_lights::GpuShopLight (64 bytes): a shop window's light
/// just inside its glass, its trade's colour at unit luminance, its candela
/// while open, its axis out of the window, the glazed area it stands for,
/// its hours (open, hours lit from then, its level while closed).
struct ShopLamp {
    pos: vec3<f32>,
    range: f32,
    colour: vec3<f32>,
    candela: f32,
    dir: vec3<f32>,
    area: f32,
    open: f32,
    span: f32,
    security: f32,
    kind: u32,
};
@group(0) @binding(12) var<storage, read> lt_shops: array<ShopLamp>;
// Deterministic nearest-first permutation of `lt_frame[0..n]` written by `lights_rank` before `lights_cluster`.
@group(0) @binding(13) var<storage, read_write> lt_order: array<u32>;

const LT_TILE_WORDS: u32 = 2048u;

const LT_SPRITE_REACH: f32 = 4000.0;
const LT_SPRITE_CAP: u32 = 32768u;

const LT_CAP: u32 = 64u;
const LT_VEHICLE: u32 = 0u;
const LT_PERSON: u32 = 1u;

// Runtime feature bitmask carried in `lt.props.y` (exact integer in f32, zero `LtParams` size change):
// bit 0 = props tiles resident, bit 1 = `--neon-lights`, bit 2 = neon far reach (220 m),
// bit 3 = decoupled compute vehicle signal lights (`SkyOptions::vehicle_signal_lights`).
const LT_FLAG_TILES_ANY: u32 = 1u;
const LT_FLAG_NEON_ON: u32 = 2u;
const LT_FLAG_NEON_FAR: u32 = 4u;
const LT_FLAG_VEH_SIGNALS: u32 = 8u;
// (`--listed-lamps-once`; lamps_once.rs) a lamp made from a face (`security` 0.75) is lit,
// and interior lamps underground are not culled by the eye
const LT_FLAG_ADDED_LAMPS: u32 = 32u;
const LT_FLAG_ALL_INDOORS: u32 = 64u;
// (`--lamps-stay-on-their-storey`; storey_lamps.rs)
const LT_FLAG_STOREYS: u32 = 128u;
// (`--interior-light`) the rail's lamps: see `lights_agents`
const LT_FLAG_RAIL_BEAMS: u32 = 256u;
const LT_RAIL: u32 = 0x5241494cu; // eo_agents::rail::RAIL
const LT_STATION_BEAM: f32 = 0.3;
// A train below ground runs with its lamps on at any hour: 20,000 cd of low beam in the
// units of the lamps in lux (as the lens's face). 512: `lights_out`.
const LT_FLAG_RAIL_OUT: u32 = 512u;
const LT_BELOW_BEAM: f32 = 20000.0 * 6.2e-5; // 1 / lux_per_unit, as the faces and saloon lamps
const LT_RAIL_LEAD: u32 = 8388608u; // eo_agents::rail::LEAD
// (`--true-sources`) only what has lamps gives lamp light: see `lt_carries_lamps`
const LT_FLAG_LAMP_OWNERS: u32 = 1024u;

fn lt_props_flags() -> u32 {
    return u32(max(lt.props.y, 0.0) + 0.5);
}

/// eo_agents `GpuModel::carries_lamps`, of a model of the vehicles' class: a road vehicle on its
/// wheels, or a rail car. The class is every rigid body: a phone, a bag or a contact patch under
/// someone's feet each threw two headlamps and two tail lamps.
fn lt_carries_lamps(m: LtModel) -> bool {
    return (lt_props_flags() & LT_FLAG_LAMP_OWNERS) == 0u || m.wheel_radius > 0.05 || (m.skeleton == LT_RAIL && m.pad.x == 1u);
}

fn lt_neon_on() -> bool {
    return (lt_props_flags() & LT_FLAG_NEON_ON) != 0u;
}

fn lt_signal_lights_on() -> bool {
    return (lt_props_flags() & LT_FLAG_VEH_SIGNALS) != 0u;
}

fn lt_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn lt_view(p: vec3<f32>) -> vec3<f32> {
    let r = p - skyu.eye.xyz;
    return vec3<f32>(dot(r, skyu.cam_right.xyz), dot(r, skyu.cam_up.xyz), dot(r, skyu.cam_fwd.xyz));
}

/// In front of the camera, inside the cluster range and the widened frustum.
fn lt_visible(p: vec3<f32>, r: f32) -> bool {
    let v = lt_view(p);
    if (v.z < -r || v.z - r > skyu.cluster.y) {
        return false;
    }
    let z = max(v.z, 0.1);
    let hx = z * skyu.cluster.z * skyu.cluster.w + r * 1.5;
    let hy = z * skyu.cluster.z + r * 1.5;
    return abs(v.x) <= hx && abs(v.y) <= hy;
}

/// (`--lamp-units`) the units are drawn (compiled in and the sky flag on).
fn lt_units_on() -> bool {
    return LU_ON && (skyu.flags.x & LU_BIT) != 0u;
}

// sf:SOURCE_LIGHTING+
// A light record is a source only while it has positive power, color
// and reach. Inactive records must not evict a neighboring real lamp.
fn lt_powered(l: SkyLight) -> bool {
    return l.intensity > 0. && l.range > 0. && any(l.color > vec3f(0.));
}
// sf:end

// (`--stable-light-list`, light_list.rs; on) Which lights are kept when a list is full must not
// depend on the order the GPU's threads arrive in (it changes every frame, and the pools flashed).
// Every asking light is counted by its distance from the eye; `lights_rank` finds the reach at
// which the list is full and eases it; the next gather keeps what lies inside it, fading over the
// last 15 %. Words of the counter: 8 and 9 the frame's and the sprites' reach (kept over frames;
// 0: all), then 64 bins of each.
const LT_STABLE: bool = true;
const LT_REACH_WORD: u32 = 8u;
const LT_HIST_WORD: u32 = 10u;
const LT_BINS: u32 = 64u;
const LT_BINS_PER_OCTAVE: f32 = 6.0;
const LT_BIN_FROM_M: f32 = 8.0;
const LT_FRAME_MARGIN: u32 = 64u;
const LT_SPRITE_MARGIN: u32 = 1024u;
const LT_FADE_FROM: f32 = 0.85;

/// Count this light once. Return the source share and the reach that produced it.
fn lt_reach_share(which: u32, d: f32) -> vec2f {
    let bin = u32(clamp(log2(max(d, LT_BIN_FROM_M) / LT_BIN_FROM_M) * LT_BINS_PER_OCTAVE, 0.0, f32(LT_BINS - 1u)));
    atomicAdd(&lt_count[LT_HIST_WORD + which * LT_BINS + bin], 1u);
    let r = bitcast<f32>(atomicLoad(&lt_count[LT_REACH_WORD + which]));
    if (!(r > 0.0)) {
        return vec2f(1., 0.);
    }
    return vec2f(1.0 - smoothstep(LT_FADE_FROM * r, r, d), r);
}

/// The next frame's reach of list `which`, holding `cap` lights: in at once, out by 2 % a frame.
fn lt_reach_update(which: u32, cap: u32) {
    var cum = 0u;
    var target_m = 65536.0;
    for (var b = 0u; b < LT_BINS; b = b + 1u) {
        let v = atomicLoad(&lt_count[LT_HIST_WORD + which * LT_BINS + b]);
        if (cum + v > cap) {
            let part = f32(cap - cum) / f32(v);
            target_m = LT_BIN_FROM_M * exp2((f32(b) + part) / LT_BINS_PER_OCTAVE);
            break;
        }
        cum = cum + v;
    }
    let was = bitcast<f32>(atomicLoad(&lt_count[LT_REACH_WORD + which]));
    let prev = select(65536.0, was, was > 0.0);
    let next = select(min(target_m, prev * 1.02 + 0.5), target_m, target_m < prev);
    atomicStore(&lt_count[LT_REACH_WORD + which], bitcast<u32>(select(next, 0.0, next >= 65000.0)));
}

// sf:SOURCE_LIGHTING+
// The map fades at the receiver. Keep the whole lamp clustered if any
// point in its footprint could need the handoff. Only that loop knows
// whether the receiving street actually has a lit texel. Preserve map
// membership (.25) separately from the potential handoff (.125).
fn lt_pool_tag(l: SkyLight, radius: f32, d: f32, reach: f32) -> f32 {
    if (radius <= 0. || (l.kind != 0u && l.kind != 3u) || l.pad < -500.) { return l.pad; }
    let overlap = skyu.spare.w > 0. && (lt_view(l.pos).z + radius >= skyu.cluster.y - 4.
        || (reach > 0. && d + radius >= LT_FADE_FROM * reach));
    return select(.25, .375, overlap);
}
// sf:end

fn lt_push_frame(light: SkyLight, pool_radius: f32) {
    var l = light;
// sf:SOURCE_LIGHTING&GARAGE_LIGHTS+
    // Deck volumes carry a precomputed irradiance density in size and
    // geometry in color. Their zero intensity is intentional.
    if (l.kind != GL_DECK_KIND && !lt_powered(l)) { return; }
// sf:SOURCE_LIGHTING&!GARAGE_LIGHTS+
    if (!lt_powered(l)) { return; }
// sf:end
    // Past the cap a light is lost in arrival order, so the far ones take a ticket
    // (word 2) and stop at the cap less `LT_NEAR_KEEP`: the last places are the near
    // lights', whatever order the dispatches run in (eo-render `light_list`).
    let d = distance(l.pos, skyu.eye.xyz);
    var reach = 0.;
    if (LT_STABLE) {
        let fade = lt_reach_share(0u, d);
        if (fade.x <= 0.0) {
            return;
        }
        l.intensity *= fade.x;
        reach = fade.y;
    } else if (d > LT_NEAR_M) {
        if (atomicAdd(&lt_count[2], 1u) >= lt.counts.z - LT_NEAR_KEEP) {
            return;
        }
    }
// sf:SOURCE_LIGHTING+
    l.pad = lt_pool_tag(l, pool_radius, d, reach);
// sf:end
    let i = atomicAdd(&lt_count[0], 1u);
    if (i < lt.counts.z) {
        lt_frame[i] = l;
    }
}

fn lt_push(light: SkyLight) {
    lt_push_frame(light, 0.);
}

// Lights within this of the eye, and the places of the list kept for them.
const LT_NEAR_M: f32 = 80.0;
const LT_NEAR_KEEP: u32 = 256u;
// Word 3 of the counter is not cleared between frames: the last list's length,
// or `LT_HOLD` for the one frame that keeps the last list.
const LT_HOLD: u32 = 0xffffffffu;
const LT_HOLD_OVER: u32 = 16u;

/// (lighting, `--light-shadows`) A street lamp of the JS role (its colour's
/// chromaticity is the role's 0xffc46a) in SF's 3000 K LED colour at the same
/// luminance; any other light, and everything with the option off, as given.
fn lt_led(c: vec3<f32>) -> vec3<f32> {
    if (lt.led.w <= 0.0) {
        return c;
    }
    let k = c / max(max(c.r, max(c.g, c.b)), 1e-6);
    if (any(abs(k - lt.led_key.xyz) > vec3<f32>(lt.led_key.w))) {
        return c;
    }
    return lt.led.xyz * dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// (`--lamp-white-balance`, natural_sky.rs) The camera's balance toward the lamps, the lamp's
/// luminance kept.
fn lt_white(c: vec3<f32>) -> vec3<f32> {
    if (skyu.lamp_wb.w <= 0.0) {
        return c;
    }
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let b = c * skyu.lamp_wb.xyz;
    return b * (dot(c, lw) / max(dot(b, lw), 1e-9));
}

fn lt_bit(word: u32, bit: u32) -> bool {
    return ((lt_mask[word + bit / 32u] >> (bit % 32u)) & 1u) != 0u;
}

/// A props tile is resident where `p` stands: its real lamps are drawn there.
fn lt_props_tile(p: vec3<f32>) -> bool {
    if ((lt_props_flags() & LT_FLAG_TILES_ANY) == 0u) {
        return false;
    }
    let k = vec2<i32>(floor(p.xz / LT_TILE_M)) + vec2<i32>(128);
    if (any(k < vec2<i32>(0)) || any(k > vec2<i32>(255))) {
        return false;
    }
    return lt_bit(0u, u32(k.y * 256 + k.x));
}

/// `p` is in a cell within the waterside reach of the shore (eo-water's shore field).
fn lt_waterside(p: vec3<f32>) -> bool {
    let c = vec2<i32>(floor((p.xz - lt.water.xy) / max(lt.water.z, 1.0)));
    if (any(c < vec2<i32>(0)) || c.x >= i32(lt.water_n.x) || c.y >= i32(lt.water_n.y)) {
        return false;
    }
    return lt_bit(LT_TILE_WORDS, u32(c.y) * lt.water_n.x + u32(c.x));
}

// ---- (`--look cinematic`, stage L2; eo-sky `cine_lamps`, sky.rs `cine_lamps_wgsl`) ----
// The look's street lamps: each takes its street's colour from the palette
// grid (`lt.water.w` its cell, 0 off; `lt.water_n.zw` its columns and rows;
// its corner the waterside grid's) at the light's own luminance, its pool's
// axis along the street (a lean of `dir`, sky_light.wgsl `sky_cine_cobra`),
// and the cobra head's longer reach. Compiled out without the look (LT_CINE).

fn lt_cine_on() -> bool {
    return LT_CINE && lt.water.w > 0.0;
}

/// The street at `p`: x its tint (0-3), y 1 where a street is, zw its axis.
fn lt_cine_street(p: vec3<f32>) -> vec4<f32> {
    let c = vec2<i32>(floor((p.xz - lt.water.xy) / lt.water.w));
    if (any(c < vec2<i32>(0)) || c.x >= i32(lt.water_n.z) || c.y >= i32(lt.water_n.w)) {
        return vec4<f32>(0.0);
    }
    let i = u32(c.y) * lt.water_n.z + u32(c.x);
    let b = (lt_mask[LT_PALETTE_WORD + i / 4u] >> ((i % 4u) * 8u)) & 255u;
    if ((b & 128u) == 0u) {
        return vec4<f32>(0.0);
    }
    let a = f32((b >> 2u) & 15u) / 16.0 * 3.14159265;
    return vec4<f32>(f32(b & 3u), 1.0, cos(a), sin(a));
}

/// A colour of the JS street lamp role (0xffc46a), whatever its luminance.
fn lt_cine_key(c: vec3<f32>) -> bool {
    let k = c / max(max(c.r, max(c.g, c.b)), 1e-6);
    return all(abs(k - LT_CINE_KEY) <= vec3<f32>(LT_CINE_KEY_TOL));
}

/// A street luminaire under the look, its head `h` m over the street:
/// `tint` 4 its street's (else that tint), `round` no axis (a globe).
fn lt_aaa_street_color(head: vec3<f32>, lum: f32, warm_fixture: bool) -> vec3<f32> {
    // Authentic San Francisco night streetlamp color temperature contrast (`06b_night_street`):
    // crisp 5000K-5600K modern SFPUC cool white-blue LED cobras contrasting against 4100K clean
    // white commercial LEDs and rich 2350K-2600K warm golden historic/legacy lamps.
    if (warm_fixture) {
        let g = vec3<f32>(1.30, 0.72, 0.24);
        return g * (lum / dot(g, vec3<f32>(0.2126, 0.7152, 0.0722)));
    }
    let pole_cell = vec2<i32>(floor(head.xz / 24.0));
    let h = fract(sin(dot(vec2<f32>(pole_cell), vec2<f32>(12.9898, 78.233))) * 43758.5453);
    var c = vec3<f32>(0.78, 0.94, 1.24); // ~5100K crisp cool white-blue SF downtown LED (~56%)
    if (h > 0.56 && h <= 0.82) {
        c = vec3<f32>(0.96, 0.99, 1.05); // ~4100K clean neutral white LED (~26%)
    } else if (h > 0.82) {
        c = vec3<f32>(1.28, 0.72, 0.26); // ~2500K warm golden-amber accent / legacy (~18%)
    }
    return c * (lum / dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn lt_cine_lamp(l: ptr<function, SkyLight>, head: vec3<f32>, h: f32, tint: u32, round: bool) {
    let st = lt_cine_street(head);
    let t = select(tint, u32(st.x), tint > 3u);
    let lum = dot((*l).color, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (LT_AAA_NIGHT_LAMPS) {
        // Keep historic ornate round globes warm 2350K amber while modern downtown cobra & banner
        // poles (e.g. California St `06b_night_street`) emit SFPUC's multi-temp cool/neutral/warm LEDs.
        (*l).color = lt_aaa_street_color(head, lum, round);
    } else {
        (*l).color = LT_CINE_TINTS[t] * lum;
    }
// sf:NIGHT_LIGHT+
    // (`--night-light`, an append-only hunk of the night-light track) the street's own
    // palette (eo-sky `cine_lamps::street_tint`: SFPUC's 3000 K LED on most streets, the
    // 4000 K and the sodium heads its streets keep, a historic globe's 2700 K), as an eye
    // adapted to 3000 K sees it, in place of the per-pole mix (56 % at ~5100 K: SFPUC's
    // standard is 3000 K, eo-sky `lights::SF_LED_CCT_K`): warm pools against the night's fill.
    (*l).color = LT_CINE_TINTS[t] * lum;
// sf:end
    let ax = select(vec2<f32>(0.0), st.zw * LT_CINE_AXIS_TILT, st.y > 0.5 && !round);
    (*l).dir = normalize(vec3<f32>(ax.x, -1.0, ax.y));
    (*l).range = h * LT_CINE_RANGE_MH;
}

// ---- (`--night-photometry`; eo-sky `lit_fog::luminaire_shape`) ----
// A full-cutoff street luminaire (SF's LED cobra heads and the fallback's
// cobras and columns) sends little toward an eye near its horizontal plane:
// its candela falls from the batwing's peak to none at 90 deg from the
// nadir (IES cutoff classification), the shape the lit fog gives its tail.
// The sprite's lens, air light and glare take the luminaire's intensity
// toward the eye, not its nadir intensity (the lamps far down a long street
// no longer show at full strength and sum to a wedge); the lens never under
// `LT_EYE_LENS_FLOOR` of the nadir (INFERRED: the optics' edge and housing
// glow a few per cent, so a row of far lamps still reads as dots). A globe,
// a banner pendant, a landmark's and a bore's lamps keep their nadir.
const LT_EYE_FULL_DEG: f32 = 72.0;
const LT_EYE_TAIL_POWER: f32 = 3.0;
const LT_EYE_LENS_FLOOR: f32 = 0.03;

/// The luminaire at `head`'s intensity toward the eye over its nadir's, in [floor, 1].
fn lt_eye_share(head: vec3<f32>) -> f32 {
    let d = normalize(skyu.eye.xyz - head);
    let c = -d.y;
    if (c <= 0.0) {
        return LT_EYE_LENS_FLOOR;
    }
    let tail = pow(min(c / cos(LT_EYE_FULL_DEG * 0.017453292), 1.0), LT_EYE_TAIL_POWER);
    return clamp((1.0 + 1.5 * (1.0 - c * c)) * tail, LT_EYE_LENS_FLOOR, 1.0);
}

// A continuous night pool can extend past the authored radius in the
// near-city material pass. Keep the gather's record unchanged for other
// consumers of the same light.
fn lt_cell_reach(l: SkyLight) -> f32 {
// sf:SOURCE_LIGHTING&PHOTOREAL_CITY+
    if (smoothstep(0.35, 0.75, skyu.night.z) > 0.01) {
        if (l.kind == 0u || l.kind == 3u) { return 1.42 * l.range; }
        if (l.kind == SHOP_KIND && l.cos_outer >= 0.) { return 1.38 * l.range; }
    }
// sf:end
    return l.range;
}

// sf:LAMP_OWNERSHIP+
// (`--lamp-ownership`, with `--source-lighting`) Static lamps and their HLOD
// copies have the same input order, even with a recolored palette. Props and
// signal lenses have no static ID.
// The first eight counter words hold counts and indirect draw arguments.
var<private> lt_static_id: u32;
fn lt_claim_core() {
    if (lt_static_id == 0u) { return; }
    let index = lt_static_id - 1u;
    let word = LT_HIST_WORD + 2u * LT_BINS + (index >> 5u);
    if (word < arrayLength(&lt_count)) {
        atomicOr(&lt_count[word], 1u << (index & 31u));
    }
}

// One pass draws a lamp's lens: the one that shows more of the lamp, as it
// did before the switch, so the switch changes no lamp's brightness beyond
// taking the dimmer copy away. The far city's sprite shows the lamp's
// intensity times its fade-in between LT_FAR_LAMP_NEAR_M and
// LT_FAR_LAMP_FULL_M (hlod_lights.rs `NEAR_M`, `FULL_M`); the near lens shows
// LT_LENS_DISC of the intensity toward the eye (sky_fx.wgsl `sprite_fs`: its
// soft-edged disc). Where the two are equal the lamp changes hands, so there
// is no step there. Only a static lamp has a far sprite, and only while the
// far lamps are attached (sky.rs `set_far_lamps`: props flag bit 4).
const LT_FLAG_FAR_LAMPS: u32 = 16u;
const LT_FAR_LAMP_NEAR_M: f32 = 450.0;
const LT_FAR_LAMP_FULL_M: f32 = 650.0;
const LT_LENS_DISC: f32 = 0.648;

/// The share of the luminaire at `head`'s intensity its near lens sends the eye.
fn lt_lens_eye(head: vec3<f32>, cutoff: bool) -> f32 {
    if (LT_NIGHT_PHOTOMETRY && cutoff && (skyu.flags.x & LT_NIGHT_PHOTOMETRY_BIT) != 0u) {
        return lt_eye_share(head);
    }
    return 1.0;
}

/// The far sprite, not the near lens, draws this invocation's static lamp at `head`.
fn lt_far_lens(head: vec3<f32>, cutoff: bool) -> bool {
    if (lt_static_id == 0u || (lt_props_flags() & LT_FLAG_FAR_LAMPS) == 0u) {
        return false;
    }
    let far = smoothstep(LT_FAR_LAMP_NEAR_M, LT_FAR_LAMP_FULL_M, distance(head, skyu.eye.xyz));
    return far > LT_LENS_DISC * lt_lens_eye(head, cutoff);
}

// sf:end
/// A street lamp into the frame's lights (near) and the luminaires (to the
/// sprite reach). `head` is the luminaire (the lens; the source may stand
/// above it); `cutoff` a full-cutoff street luminaire (`--night-photometry`:
/// its sprite carries its intensity toward the eye, `lt_eye_share`).
fn lt_emit(l: SkyLight, head: vec3<f32>, cutoff: bool, lantern: bool, in_map: bool) {
// sf:SOURCE_LIGHTING+
    if (!lt_powered(l)) { return; }
// sf:end
    let reach = lt_cell_reach(l);
    let near = lt_visible(l.pos, reach);
    if (near) {
// sf:SOURCE_LIGHTING+
        // Only the frame copy carries the pool tag. The integer part
        // remains the shadow atlas slot and the sprite has separate flags.
        lt_push_frame(l, select(0., reach, in_map));
// sf:SOURCE_LIGHTING-
        lt_push(l);
// sf:end
    }
    // The luminaire (and, far, its pool) for the fx pass.
    let v = lt_view(head);
    if (v.z > 0.3 && v.z < LT_SPRITE_REACH) {
        let z = v.z;
        let by_water = lt_waterside(head);
        var shown = abs(v.x) <= z * skyu.cluster.z * skyu.cluster.w + l.range && abs(v.y) <= z * skyu.cluster.z + l.range;
        if (!shown && by_water) {
            // A waterside lamp over the frame's top whose image in the sea is in it.
            let m = lt_view(vec3<f32>(head.x, 2.0 * SKY_SEA_Y - head.y, head.z));
            shown = m.z > 0.3 && abs(m.x) <= m.z * skyu.cluster.z * skyu.cluster.w + l.range && abs(m.y) <= m.z * skyu.cluster.z + l.range;
        }
        var sprite_share = 1.0;
        if (shown && LT_STABLE) {
            sprite_share = lt_reach_share(1u, distance(l.pos, skyu.eye.xyz)).x;
            shown = sprite_share > 0.0;
        }
        if (shown) {
            let k = atomicAdd(&lt_count[1], 1u);
            if (k < LT_SPRITE_CAP) {
                var s = l;
                s.intensity = s.intensity * sprite_share;
                // bit 0: shaded by the clusters (no pool decal); bit 1: by the water (its glitter in the sea).
                var pooled = near && v.z - reach <= skyu.cluster.y;
// sf:SOURCE_LIGHTING+
                // Suppress only the second pool. Preserve the actual lens
                // and the glint of this lamp in water.
                pooled = pooled || (in_map && skyu.spare.w > 0.0) || (l.kind == 3u && l.size == 0.0);
// sf:end
                s.pad = select(0.0, 1.0, pooled) + select(0.0, 2.0, by_water);
                if (LT_NIGHT_PHOTOMETRY && cutoff && (skyu.flags.x & LT_NIGHT_PHOTOMETRY_BIT) != 0u) {
                    // (`--night-photometry`) its share toward the eye in the fraction (sky_fx.wgsl `fx_eye_share`).
                    s.pad = s.pad + 0.999 * (1.0 - lt_eye_share(head));
                }
                if (lantern) {
                    // (`--luminaires`) bit 2: a lantern drawn with its panes lit: its core
                    // the lamp inside (sky_fx.wgsl `sprite_vs`)
                    s.pad = s.pad + 4.0;
                }
// sf:LAMP_OWNERSHIP+
                // bit 3: the far sprite draws this lamp's lens (sky_fx.wgsl `sprite_vs`
                // leaves the lens out; the pool decal, glare and glitter stay). Else
                // this lens is the lamp's and the far sprite stands down. Outside the
                // sprite reach or over capacity nothing is marked: the far sprite stays.
                if (lt_far_lens(head, cutoff)) {
                    s.pad = s.pad + 8.0;
                } else {
                    lt_claim_core();
                }
// sf:end
                lt_sprites[k] = s;
            }
        }
    }
}

// ---- (`--lamp-bounce`; eo-sky `lamp_bounce`, sky.rs `lamp_bounce_wgsl`) ----
// A street lamp's pool lights what stands round it: the street returns
// `GROUND_REFLECTANCE` of the lamp's flux as an upward Lambertian emitter
// (one bounce of instant radiosity), standing LT_BOUNCE_DEPTH_MH mounting
// heights under the pool's centre so the pool reads as a disc at its own
// level and a point far off. Shaded as a light of a hemisphere's cone
// (sky_light.wgsl kinds from 3: smoothstep(0, 1, cos), ~ the cosine) with
// its lobe widened by `size` (the pool's diameter squared: a broad source,
// no glint); no shadow map (light_shadow.wgsl `ls_pads`: -1, the surface's
// occlusion only), no sprite, no lit fog, no streak. Near the eye only
// (faded out from LT_BOUNCE_NEAR_M to LT_BOUNCE_FAR_M, where the rig's
// unlit fill stands for the street's inter-reflection), so the clusters'
// cap never drops it in a far cluster and keeps it in the next.

fn lt_bounce_on() -> bool {
    return LT_LAMP_BOUNCE && (skyu.flags.x & LT_LAMP_BOUNCE_BIT) != 0u;
}

/// The pool of a street luminaire at `head`, `h` m over the street, of nadir
/// intensity `i_nadir` (irradiance units at 1 m) and colour `color`.
fn lt_bounce(head: vec3<f32>, h: f32, i_nadir: f32, color: vec3<f32>) {
    if (!lt_bounce_on() || h <= 0.0 || i_nadir <= 0.0) {
        return;
    }
    let pool = head - vec3<f32>(0.0, h, 0.0);
    let fade = smoothstep(LT_BOUNCE_FAR_M, LT_BOUNCE_NEAR_M, distance(pool, skyu.eye.xyz));
    if (fade <= 0.0) {
        return;
    }
    let d = LT_BOUNCE_DEPTH_MH * h;
    let reach = LT_BOUNCE_RANGE_MH * h;
    var b: SkyLight;
    b.pos = pool - vec3<f32>(0.0, d, 0.0);
    b.intensity = LT_BOUNCE_I_OVER_NADIR * i_nadir * fade;
    b.color = color;
    b.range = sqrt(reach * reach + d * d);
    b.dir = vec3<f32>(0.0, 1.0, 0.0);
    b.cos_outer = 0.0;
    b.cos_inner = 1.0;
    b.kind = LT_BOUNCE_KIND;
    b.size = 4.0 * d * d;
    b.pad = 0.0;
    if (lt_visible(b.pos, b.range)) {
        lt_push(b);
    }
}

@compute @workgroup_size(64)
fn lights_lamps(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= lt.counts.x) { return; }
    // These point lights follow the editor switch in every shader variant.
    // Keep the authored, street and signal branches on their existing schedule.
    if (i >= lt.editor_slots.x && i < lt.editor_slots.y) {
        if (lt.editor_scale > 0.0) {
            var point_light = lt_lamps[i];
            point_light.pad = 0.0;
            point_light.intensity *= lt.editor_scale;
            if (point_light.intensity > 0.0) {
                lt_emit(point_light, point_light.pos, false, false, false);
            }
        }
        return;
    }
    if (lt.scale.x <= 0.0) { return; }
    var l = lt_lamps[i];
    if (SG_ON && l.pad == SG_MARK) {
        // (`--signal-spill`, sky.rs `set_signal_lights`) a signal's lit lens: a spot of its
        // beam in its colour, in candela on the lamps' units per lux (lit day and night;
        // the gather runs at night); no sprite (its lens is the props' own), no pool, no unit.
        if ((skyu.flags.x & SG_BIT) == 0u) {
            return;
        }
        l.intensity = l.intensity * skyu.bloom_w2.z;
        l.pad = 0.0;
        if (lt_visible(l.pos, l.range)) {
            lt_push(l);
        }
        return;
    }
// sf:LAMP_OWNERSHIP+
    lt_static_id = i + 1u;
// sf:SOURCE_LIGHTING+
    // Explicit point and spot sources have their own power, colour and
    // cone. District ownership, pole failures and road tints do not apply.
    if (l.pad == LT_REGISTERED) {
        l.pad = 0.0;
        l.intensity *= lt.scale.x;
        lt_emit(l, l.pos, false, false, false);
        return;
    }
// sf:end
    // The fallback placement stands down where the props slice's real lamps are resident.
    if (lt_props_tile(l.pos)) {
// sf:LAMP_OWNERSHIP+
        // The district's real lamps stand here and draw their own lenses, so
        // this lamp's far sprite stands down, even where the district has no
        // socket. Past the change-over the far sprite stands for the place,
        // as it did before the switch (the real lenses have no far sprite).
        if (!lt_far_lens(l.pos, l.kind == 0u)) {
            lt_claim_core();
        }
// sf:end
        return;
    }
    l.intensity = l.intensity * lt.scale.x;
    if (LT_LAMP_SPREAD && l.kind == 0u) {
        // (`--lamp-spread`) the cobra head's reach (`size`: the head's height).
        l.range = l.size * LT_CINE_RANGE_MH;
    }
    // (`--lamp-units`) a street luminaire is a unit: on by its own control, its output (seeded where it stands).
    let units = lt_units_on() && l.kind == 0u;
    let seed = lu_seed_at(l.pos);
    let uf = lu_factor(seed, skyu.night.x, units);
    if (uf <= 0.0) {
        return;
    }
    l.intensity = l.intensity * uf;
    if (lt_cine_on() && l.kind == 0u && lt_cine_key(l.color)) {
        // (`--look cinematic`) its street's colour, axis and reach (`size`: the head's height).
        lt_cine_lamp(&l, l.pos, l.size, 4u, false);
    } else {
        l.color = lt_led(l.color);
    }
    l.color = l.color * lu_tint(seed, units); // (`--lamp-units`) its colour bin
    l.color = lt_white(l.color);
    if (skyu.fog2.z > 0.0 && l.kind == 0u) {
        // (`--night-colors`) a near street lamp is its district's, as the far ones (sky_common.wgsl)
        // a third of a district's heads are another lamp (a replaced head, a private one; inferred):
        // gold and white stand side by side on one street
        var tint = sky_district_lamp(l.pos.xz);
        if (lu_u01(seed ^ 977u) < 0.35) {
            tint = sky_lamp_type(lu_u01(seed ^ 1313u));
        }
        l.color = tint * dot(l.color, vec3<f32>(0.2126, 0.7152, 0.0722));
    }
    lt_emit(l, l.pos, l.kind == 0u, false, l.kind == 0u);
    if (LT_LAMP_BOUNCE && l.kind == 0u) {
        lt_bounce(l.pos, l.size, l.intensity, l.color); // (`--lamp-bounce`) its pool (`size`: the head's height)
    }
}

/// `lampPracticals.sourceLiftMH`: the JS lamp practical's virtual source
/// stands this many head heights over the head.
const LT_JS_SOURCE_LIFT_MH: f32 = 0.57;

/// The props slice's district lights: the JS lamp practical as three.js
/// draws it (a spot from the virtual source `source_lift` over the head,
/// aimed down, cone `angle`, `penumbra`, inverse square to `range`). Its
/// intensity is set so the pool's nadir is the RP-8 peak the fallback's
/// lamps give (`LAMP_POOL_PEAK_LUX`; the JS's own 150 cd in its units would
/// give 36-107 lux by head height); a lamp without a lift keeps the JS's.
@compute @workgroup_size(64)
fn lights_props(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= min(lt_props_n[0], arrayLength(&lt_props)) || (lt.props.x <= 0.0 && lt.props.w <= 0.0)) {
        return;
    }
    let p = lt_props[i];
    // a tunnel bore's lamp (pad0 1, `--tunnels`) is lit round the clock at the bore's own pool.
    let tunnel = p.pad0 == 1u;
    if (p.intensity <= 0.0 || select(lt.props.x, lt.props.w, tunnel) <= 0.0) {
        return;
    }
    if (p.pad0 == 2u) {
        // Bay Bridge Skyway. Each measured housing throws light forward and
        // across its own carriageway. Its head is also the emitter position.
        var l: SkyLight;
        l.pos = p.pos;
        l.range = p.range;
        l.color = p.colour;
        l.intensity = lt.props.z * p.intensity;
        let yaw = bitcast<f32>(p.pad1);
        let slope = bitcast<f32>(p.pad2);
        let horizontal = sqrt(max(0.0, 1.0 - slope * slope));
        l.dir = vec3<f32>(sin(yaw) * horizontal, slope, cos(yaw) * horizontal);
        l.cos_outer = cos(p.angle);
        l.cos_inner = cos(p.angle * (1.0 - p.penumbra));
        l.kind = 3u;
        l.size = 0.0;
        l.pad = 0.0;
        // Only the lens side of the shielded head is visible to the driver.
        if (dot(l.dir, skyu.eye.xyz - p.pos) > 0.0) {
            lt_emit(l, p.pos, true, false, false);
        } else if (lt_visible(l.pos, lt_cell_reach(l))) {
            lt_push(l);
        }
        return;
    }
    // (`--lamp-units`) a district light is a unit (its seed from its post's foot, eo-app props `pad1`;
    // its fixture's glass takes the same, props_draw.wgsl) and (`--luminaires`) a lantern of a
    // twin post carries its share of the post's light (`pad2`, f32 bits; 0: the whole).
// sf:SOURCE_LIGHTING+
    // Check the record before the fitted street distribution can
    // reconstruct nonzero reach and power from its mounting height.
    if (!(p.range > 0.0 && p.intensity > 0.0 && any(p.colour > vec3f(0.0)))) { return; }
// sf:end
    let units = lt_units_on() && !tunnel && p.kind != LT_LANDMARK;
    let uf = lu_factor(p.pad1, skyu.night.x, units) * select(1.0, bitcast<f32>(p.pad2), (LUM_ON || tunnel) && p.pad2 != 0u);
    if (uf <= 0.0) {
        return;
    }
    var l: SkyLight;
    l.pos = p.pos + vec3<f32>(0.0, p.source_lift, 0.0);
    let hs = p.source_lift / LT_JS_SOURCE_LIFT_MH + p.source_lift;
    l.intensity = select(p.intensity * lt.props.x, select(lt.props.z, lt.props.w, tunnel) * hs * hs, p.source_lift > 0.0) * uf;
    l.color = select(lt_led(p.colour), p.colour, tunnel);
    l.range = p.range;
    l.dir = vec3<f32>(0.0, -1.0, 0.0);
    l.cos_outer = cos(p.angle);
    l.cos_inner = cos(p.angle * (1.0 - p.penumbra));
    l.kind = 3u;
    l.size = p.source_lift;
    l.pad = 0.0;
    if (LT_LAMP_SPREAD && !lt_cine_on() && !tunnel && p.kind != LT_LANDMARK && p.source_lift > 0.0 && lt_cine_key(p.colour)) {
        // (`--lamp-spread`) the fallback's type III cobra head (kind 0) at its own
        // head: the batwing over the street, its nadir the RP-8 peak as before.
        let h = p.source_lift / LT_JS_SOURCE_LIFT_MH;
        l.pos = p.pos;
        l.intensity = lt.props.z * h * h * uf;
        l.kind = 0u;
        l.size = h;
        l.cos_outer = LT_CINE_COS_CUT;
        l.cos_inner = LT_CINE_COS_PEAK;
        l.range = h * LT_CINE_RANGE_MH;
    }
    if (lt_cine_on() && !tunnel && p.kind != LT_LANDMARK && p.source_lift > 0.0 && lt_cine_key(p.colour)) {
        // (`--look cinematic`) a cobra head (kind 0) at its own head, its
        // nadir the RP-8 peak as before; the historic and banner heads warm
        // white, a historic globe's pool round.
        let h = p.source_lift / LT_JS_SOURCE_LIFT_MH;
        l.pos = p.pos;
        l.intensity = lt.props.z * h * h * uf;
        l.color = p.colour;
        l.kind = 0u;
        l.size = h;
        l.cos_outer = LT_CINE_COS_CUT;
        l.cos_inner = LT_CINE_COS_PEAK;
        let warm = p.kind == LT_MODEL_HISTORIC || p.kind == LT_MODEL_BANNER;
        lt_cine_lamp(&l, p.pos, h, select(4u, 3u, warm), p.kind == LT_MODEL_HISTORIC);
    }
    l.color = l.color * lu_tint(p.pad1, units); // (`--lamp-units`) its colour bin
    if (!tunnel) {
        l.color = lt_white(l.color);
    }
    // (the modern street heads; a historic globe or banner head keeps its own warm white)
    if (skyu.fog2.z > 0.0 && !tunnel && (p.kind == LT_MODEL_COBRA || p.kind == LT_MODEL_EMBARCADERO)) {
        var tint = sky_district_lamp(p.pos.xz);
        if (lu_u01(p.pad1 ^ 977u) < 0.35) {
            tint = sky_lamp_type(lu_u01(p.pad1 ^ 1313u));
        }
        l.color = tint * dot(l.color, vec3<f32>(0.2126, 0.7152, 0.0722));
    }
    // (`--luminaires`: its sprite keeps its core over the fixture drawn with its glass lit:
    // the lamp seen through a lantern's clear panes, a cobra head's lens's glare)
    let lantern = LUM_ON && (skyu.flags.x & LUM_BIT) != 0u && !tunnel && (p.kind == LT_MODEL_HISTORIC || p.kind == LT_MODEL_BANNER);
    var in_map = false;
// sf:SOURCE_LIGHTING+
    // Mirror lamp_pools::Pool::district before the final gather. Bore,
    // elevated and decorative sources do not hand off to a ground map.
    let road = p.kind == LT_MODEL_HISTORIC || p.kind == LT_MODEL_BANNER || p.kind == LT_MODEL_COBRA || p.kind == LT_MODEL_EMBARCADERO;
    let share = select(1.0, bitcast<f32>(p.pad2), LUM_ON && p.pad2 != 0u);
    let reach = (p.source_lift / LT_JS_SOURCE_LIFT_MH) * LT_CINE_RANGE_MH;
    in_map = p.pad0 == 0u && road && reach > 0.0 && reach <= LT_TILE_M && share > 0.0 && share <= 1.0;
// sf:end
    lt_emit(l, p.pos, !tunnel && p.kind != LT_LANDMARK && p.kind != LT_MODEL_HISTORIC && p.kind != LT_MODEL_BANNER, lantern, in_map);
    if (LT_LAMP_BOUNCE && !tunnel && p.kind != LT_LANDMARK && p.source_lift > 0.0) {
        // (`--lamp-bounce`) its pool: the nadir at the RP-8 peak from its head's height.
        let hb = p.source_lift / LT_JS_SOURCE_LIFT_MH;
        lt_bounce(p.pos, hb, lt.props.z * hb * hb * uf, l.color);
    }
}

@compute @workgroup_size(64)
fn lights_agents(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let rail_on = (lt_props_flags() & LT_FLAG_RAIL_BEAMS) != 0u;
    // (by day only the trains below ground have lamps on)
    if (lt.counts.w == 0u || i >= lt.counts.y || (lt.scale.y <= 0.0 && !rail_on)) {
        return;
    }
    var a = lt_agents[i];
    // car-beam-site: a.flags = vehicle_lamp_flags(a.flags, a.color);
    let m = lt_models[a.model];
    if (m.model_class != LT_VEHICLE || !lt_carries_lamps(m)) {
        return;
    }
    // (`--interior-light`) The track, tunnel and station pieces are rail models of the
    // vehicles' class, and each threw two headlamps along the wall and the bed: only
    // rolling stock (`pad.x` 1) has lamps. In a station (`anim` 1 to 2, the platform
    // ramp) a train dips them.
    let beams = (lt_props_flags() & LT_FLAG_RAIL_BEAMS) != 0u && m.skeleton == LT_RAIL;
    // and of a train only the leading cab: the end that faces its travel
    if (beams && (m.pad.x != 1u || (a.clip & LT_RAIL_LEAD) == 0u)) {
        return;
    }
    let dip = select(1.0, mix(1.0, LT_STATION_BEAM, clamp(a.anim - 1.0, 0.0, 1.0)), beams);
    // `anim` is over 0 exactly where the car is below ground, in a bore or a station
    let below = beams && a.anim > 0.0;
    if (lt.scale.y <= 0.0 && !below) {
        return;
    }
    // A parked car (explicit LT_FLAG_PARKED, or legacy stopped/zero-speed)
    // has its driving lamps off, while emergency strobes & dual hazards still emit ground spill.
    let parked = ((a.flags & LT_FLAG_PARKED) != 0u) || (a.flags == 2u && a.speed == 0.0 && a.anim == 0.0);
    if (distance(a.pos, skyu.eye.xyz) > lt.scale.w + 20.0) {
        return;
    }
    if (parked) {
        lt_signal_lights(a, m, true, false);
        return;
    }
    var driver_spill = false;
    var rear_mask = 3u;
// sf:CAR_BEAMS+
    driver_spill = (a.flags & LT_CAR_DRIVEN) != 0u;
    rear_mask = lt_working_rear(a.flags);
// sf:end
    if (lt.scale.y > 0.0) {
        lt_signal_lights(a, m, false, driver_spill);
    }
    // The headlamps: at the body's own lenses (agents_lamps.wgsl `lt_head_lamp_at`);
    // aimed 14 m ahead and 1.15 m down (vehicle-presentation.js VEHICLE_LIGHTS),
    // cone 0.42 rad, penumbra 0.55.
    let head = lt_head_lamp_at(m);
    let lat = head.x;
    let up = head.y;
    let fwd = head.z;
    let axis = normalize(lt_rotate(a.rot, vec3<f32>(0.0, -0.0819, 1.0)));
    var outer = 0.42;
    var inner = 0.42 * 0.45;
    var high = 0.0;
    var beam_count = 2;
// sf:CAR_BEAMS+
    // (`--car-lights`) the beam's shape holds its own sides: a wide cone only ends it; a
    // driver's car whose switch is off or on the side lamps throws no beam
    outer = 0.7;
    inner = 0.5;
    high = select(0.0, 1.0, (a.flags & LT_CAR_HIGH) != 0u);
    if ((a.flags & (LT_CAR_DRIVEN | LT_CAR_LOW | LT_CAR_HIGH | LT_CAR_AUTO)) == LT_CAR_DRIVEN) {
        beam_count = 0;
    }
// sf:end
    for (var s = 0; s < beam_count; s = s + 1) {
        let side = select(-1.0, 1.0, s == 0);
// sf:CAR_BEAMS+
        // a broken headlamp throws nothing (bit 24 left, 25 right)
        if ((a.flags & (1u << (LT_CAR_BROKEN_SHIFT + u32(s)))) != 0u) {
            continue;
        }
// sf:end
        var l: SkyLight;
        l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(side * lat, up, fwd) * a.scale);
        l.intensity = lt.scale.y * (1.0 - skyu.extra.z) * dip; // (`--real-low-beam`, natural_sky.rs)
        if (below) {
            l.intensity = select(LT_BELOW_BEAM * dip, 0.0, (lt_props_flags() & LT_FLAG_RAIL_OUT) != 0u);
        }
        l.color = vec3<f32>(1.0, 0.96, 0.88) / 0.9667;
        l.range = lt.scale.w;
        l.dir = axis;
        l.cos_outer = cos(outer);
        l.cos_inner = cos(inner);
        l.kind = 1u;
        l.size = high;
// sf:CAR_BEAMS+
        // (lamp_beams.rs `LOW_REACH_M`, `HIGH_REACH_M`)
        l.range = select(70.0, 130.0, high > 0.5);
// sf:end
        l.pad = 0.0;
        if (lt_visible(l.pos + axis * l.range * 0.5, l.range * 0.6)) {
            lt_push(l);
        }
    }
    if (lt.scale.y <= 0.0) {
        return;
    }
    lt_rear_lamps(a, m, rear_mask); // (`--car-lamps`, agents_lamps.wgsl; nothing without it)
    // (round 2 integration) a car's rear lamps are lit once: by `--car-lamps` (each body's own
    // lamps, agents_lamps.wgsl) where it is compiled in, else by `--rear-lamps` (decoupled from
    // `agents_draw.wgsl` fragment shaders so it runs safely with `--tunnels` on Metal).
    if (RL_ON && (skyu.flags.x & RL_BIT) != 0u && !LT_CAR_LAMPS) {
        // (`--rear-lamps`) the tail lamps (SAE J585), the stop lamps while it brakes
        // (J586; the braking flag its drawn lenses light by, agents_draw.wgsl
        // `ag_lamp`), placed using per-body rear lamp / rear-axle coordinates (`lt_rear_lamp_at`).
        let rp = lt_rear_lamp_at(m);
        let cd = select(RL_TAIL_CD, RL_STOP_CD, (a.flags & 1u) != 0u);
        for (var s = 0; s < 2; s = s + 1) {
            let side = select(-1.0, 1.0, s == 0);
// sf:CAR_BEAMS+
            if ((rear_mask & (1u << u32(s))) == 0u) {
                continue;
            }
// sf:end
            var r: SkyLight;
            r.pos = a.pos + lt_rotate(a.rot, vec3<f32>(side * rp.x, rp.y, rp.z) * a.scale);
            r.intensity = cd * lt.scale.y / RL_LOW_BEAM_PEAK_CD;
            r.color = RL_RED;
            r.range = sqrt(cd / RL_REACH_LUX);
            r.dir = normalize(lt_rotate(a.rot, vec3<f32>(0.0, 0.0, -1.0)));
            r.cos_outer = cos(RL_OUTER_DEG * 0.017453292);
            r.cos_inner = cos(RL_INNER_DEG * 0.017453292);
            r.kind = NT_REAR_KIND;
            r.size = RL_LENS_AREA_M2;
            r.pad = 0.0;
            if (lt_visible(r.pos, r.range)) {
                lt_push(r);
            }
        }
    }
// sf:CAR_BEAMS+
    // (`--car-lights`) a driver's reversing and indicator lamps on the road and the car behind
    if (driver_spill) {
        lt_car_signal_spill(a, m, head);
    }
// sf:end
}

// sf:CAR_BEAMS+
// The recorded rear lamps and the stand-in rear pair share the switch,
// stop-lamp override and damage bits. A left lens is body +X.
fn lt_working_rear(flags: u32) -> u32 {
    if ((flags & (LT_CAR_DRIVEN | LT_CAR_SIDE | LT_CAR_AUTO | 1u)) == LT_CAR_DRIVEN) { return 0u; }
    return (~(flags >> (LT_CAR_BROKEN_SHIFT + 2u))) & 3u;
}

// (`--car-lights`) White pools behind a reversing car and amber ones beside a blinking
// indicator, at the lamp records' design candela spread as a point's.
fn lt_car_signal_spill(a: LtAgent, m: LtModel, head: vec3<f32>) {
    let rear = lt_rear_lamp_at(m);
    let blink = (a.flags & 131072u) != 0u;
    let reverse = (a.flags & 16u) != 0u;
    for (var k = 0u; k < 6u; k = k + 1u) {
        // 0, 1: rear indicators; 2, 3: front indicators; 4, 5: reversing lamps (left, right)
        let side = k & 1u;
        let front = k == 2u || k == 3u;
        let turning = blink && (a.flags & (4u << side)) != 0u;
        let lit = select(turning, reverse, k >= 4u);
        let broken = (a.flags & (1u << (LT_CAR_BROKEN_SHIFT + select(2u, 0u, front) + side))) != 0u;
        if (!lit || broken) {
            continue;
        }
        let x = select(-1.0, 1.0, side == 0u);
        var p = vec3<f32>(x * rear.x, rear.y, rear.z);
        if (front) {
            p = vec3<f32>(x * head.x, head.y, head.z);
        }
        let cd = select(select(CAR_TURN_REAR_CD_R, CAR_TURN_FRONT_CD_R, front), CAR_REVERSE_CD_R, k >= 4u);
        var l: SkyLight;
        l.pos = a.pos + lt_rotate(a.rot, (p + vec3<f32>(0.0, 0.0, select(-0.08, 0.08, front))) * a.scale);
        // half: a lamp throws into the half space before its lens
        l.intensity = 0.5 * cd * lt.scale.y / RL_LOW_BEAM_PEAK_CD;
        l.color = select(vec3<f32>(2.1, 0.77, 0.0), vec3<f32>(0.98, 1.0, 1.02), k >= 4u);
        l.range = 9.0;
        // that half space, tipped to the road: none of it falls back on the car's own body
        l.dir = normalize(lt_rotate(a.rot, vec3<f32>(0.0, -0.18, select(-1.0, 1.0, front))));
        l.cos_outer = 0.0;
        l.cos_inner = 0.6;
        l.kind = 2u;
        l.size = 0.01;
        l.pad = 0.0;
        if (lt_visible(l.pos, l.range)) {
            lt_push(l);
        }
    }
}
// sf:end

/// (`--shop-light`, stage N1) The shop windows' lights near the eye: lit
/// by their hours at the drawn hour (`Hours::level_at`), appended after every
/// other light (the frame list's cap drops them first), each a spot of its
/// window's lobe (sky_light.wgsl kinds 3 and up: full out along its axis, none
/// behind its glass), `size` its glazed area (rooms.wgsl reads the window's
/// luminance from it). No lens or pool is drawn for it (no sprite).
// sf:SUPERMARKET|INTERIOR_VOLUMES_ALL+
// (`--supermarket`, `--interior-volumes`) interior practical tube axes & hero shadow-caster flag.
const SHOP_INT_TUBE_Z: u32 = 32769u;
const SHOP_INT_TUBE_X: u32 = 32770u;
const SHOP_INT_TUBE_Y: u32 = 32771u;
const SHOP_INT_SHADE: u32 = 32772u;
const SHOP_INT_SHADOW_FLAG: u32 = 65536u;
const INTERIOR_SHADOW_LIGHT_KIND: u32 = 11u;

/// (`--supermarket`, `--interior-volumes`) An interior practical (open all day): lit
/// day and night at the indoor scale (`lt.interior.x`), its tube's axis carried by the cone's
/// cosines (`sky_sm_tube_axis` / `iv_tube_axis`). When bit 16 (`SHOP_INT_SHADOW_FLAG`) is set in
/// `p.kind`, emits `INTERIOR_SHADOW_LIGHT_KIND` (11) so `light_shadow.wgsl::ls_is_lamp` allocates
/// a cached shadow tile in `lx_light_shadow_atlas`.
fn lt_interior_shop(p: ShopLamp) {
    // (`--walk-in-shops`) above 1.5: a lamp in true candela on the daylight's lux scale (`interior.w`)
    let scale = select(select(lt.interior.z, lt.interior.x, p.security > 0.5), lt.interior.w, p.security > 1.5);
    if (scale <= 0.0) {
        return;
    }
    let underground = p.pos.y < 1.5;
    // (`--listed-lamps-once`)
    if (p.security == 0.75 && (lt_props_flags() & LT_FLAG_ADDED_LAMPS) == 0u) { return; }
    // only for an eye that is down there itself: the list is the whole frame's, and a street's
    // lamps and headlamps need its places
    let all = underground && skyu.eye.y < 1.5 && (lt_props_flags() & LT_FLAG_ALL_INDOORS) != 0u;
    // Underground multi-level stations (e.g. Embarcadero -1/-2/-3, 242 tubes): cull lights more than
    // one storey away vertically (10.5 m keeps Concourse + Muni atrium together while separating BART)
    // and past 48 m horizontally, and tighten standard ceiling bay range to 8.2 m so each Concourse
    // cluster holds ~4-8 nearby tubes instead of saturating all 32 slots. Above-ground interiors
    // (Bay Market, Toll Plaza, y >= 1.5 m) keep their exact full range.
    if (underground && !all && abs(p.pos.y - skyu.eye.y) > 10.5) {
        return;
    }
    let gather_r = select(lt.interior.y, min(lt.interior.y, 48.0), underground);
    if (!all && distance(p.pos, skyu.eye.xyz) > gather_r) {
        return;
    }
    var l: SkyLight;
    l.pos = p.pos;
    l.intensity = p.candela * scale;
    l.color = p.colour;
    let shadowed = (p.kind & SHOP_INT_SHADOW_FLAG) != 0u;
    l.range = select(p.range, select(min(p.range, 8.2), min(p.range, 10.0), shadowed), underground);
    l.dir = p.dir;
    let base_kind = p.kind & 65535u;
    if (base_kind == SHOP_INT_TUBE_Y) {
        l.cos_outer = -1.10;
        l.cos_inner = -0.40;
    } else if (base_kind == SHOP_INT_SHADE) {
        l.cos_outer = -0.01;
        l.cos_inner = 0.60;
    } else if (base_kind == SHOP_INT_TUBE_X) {
        l.cos_outer = -0.33;
        l.cos_inner = 0.45;
    } else {
        l.cos_outer = -0.30;
        l.cos_inner = 0.45;
    }
    l.kind = select(SHOP_KIND, INTERIOR_SHADOW_LIGHT_KIND, shadowed);
    l.size = p.area;
    l.pad = 0.0;
    // (`--lamps-stay-on-their-storey`) `open` holds the height below which it gives nothing;
    // a stair shaft's upright tube is never cut
    if (p.open < 0.0 && base_kind != SHOP_INT_TUBE_Y && (lt_props_flags() & LT_FLAG_STOREYS) != 0u) {
        l.pad = p.open - 1000.0;
    }
    if (all || lt_visible(l.pos, l.range)) {
        lt_push(l);
    }
}

// sf:end
// sf:GARAGE_LIGHTS+
/// (`--garage-lights`) Radiance units per candela at a metre this frame: the daylight's by day,
/// the lamps' at night (draw.wgsl `gl_units`, props_draw.wgsl `pr_sl_units`).
fn gl_lt_units() -> f32 {
    let w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
    return GL_DAY_UNITS * pow(max(skyu.bloom_w2.z / GL_DAY_UNITS, 1.0), w);
}

/// (`--garage-lights`) A garage luminaire (garage_lights.rs `shop_entries`): lit at all hours,
/// near the eye across and with the band it lights near the eye's height; a Lambertian
/// downlight on its storey alone (sky_light.wgsl, kind `GL_KIND`: `size` how far down it lights).
fn lt_garage(p: ShopLamp) {
    let e = skyu.eye.xyz;
    if (distance(p.pos.xz, e.xz) > GL_REACH_M || p.pos.y + 0.5 < e.y - GL_BAND_REACH_M || p.pos.y - p.area > e.y + GL_BAND_REACH_M) {
        return;
    }
    var l: SkyLight;
    l.pos = p.pos;
    l.intensity = p.candela * gl_lt_units();
    l.color = p.colour;
    l.range = p.range;
    l.dir = p.dir;
    l.cos_outer = 0.0;
    l.cos_inner = 1.0;
    l.kind = GL_KIND;
    l.size = p.area;
    l.pad = 0.0;
    if (lt_visible(l.pos - vec3<f32>(0.0, p.area * 0.5, 0.0), l.range)) {
        lt_push(l);
    }
}

/// (`--garage-lights`, the deck fill) A piece of a storey's deck (garage_lights.rs
/// `shop_entries`) within the clusters' reach: its light (lux, at this frame's units) in `size`,
/// its middle in `pos`, its axis and half height in `dir`, its walls in `color` (s at w 0 either
/// end, its half width) and the cone's cosines (their slopes); `intensity` 0 (sky_light.wgsl
/// `gl_deck_e` reads it alone); `range` the sphere round it.
fn lt_deck(p: ShopLamp) {
    let hy = 0.5 * (p.dir.y - p.pos.y);
    let hs = max(abs(p.colour.x) + abs(p.area) * p.colour.z, abs(p.colour.y) + abs(p.open) * p.colour.z);
    var l: SkyLight;
    l.pos = vec3<f32>(p.pos.x, p.pos.y + hy, p.pos.z);
    l.range = sqrt(hs * hs + p.colour.z * p.colour.z + hy * hy);
    if (!GL_DECK_ON || distance(l.pos, skyu.eye.xyz) - l.range > GL_DECK_REACH_M) {
        return;
    }
    l.intensity = 0.0;
    l.color = p.colour;
    l.dir = vec3<f32>(p.dir.x, hy, p.dir.z);
    l.cos_outer = p.area;
    l.cos_inner = p.open;
    l.kind = GL_DECK_KIND;
    l.size = p.candela * gl_lt_units();
    l.pad = 0.0;
    if (lt_visible(l.pos, l.range)) {
        lt_push(l);
    }
}

/// (`--garage-lights`, the deck fill) Whether the cluster (view-space box `lo`..`hi`) can hold
/// a point of the deck piece `l` (`lt_deck`): the sphere round the cluster against the box round
/// the piece in its own frame.
fn lt_deck_meets(l: SkyLight, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let cv = 0.5 * (lo + hi);
    let cr = 0.5 * length(hi - lo);
    let c = skyu.eye.xyz + skyu.cam_right.xyz * cv.x + skyu.cam_up.xyz * cv.y + skyu.cam_fwd.xyz * cv.z;
    let q = c - l.pos;
    let u = vec2<f32>(l.dir.x, l.dir.z);
    let s = dot(q.xz, u);
    let w = dot(q.xz, vec2<f32>(-u.y, u.x));
    let hw = l.color.z;
    let s0 = l.color.x - abs(l.cos_outer) * hw;
    let s1 = l.color.y + abs(l.cos_inner) * hw;
    let d = vec3<f32>(s - clamp(s, s0, s1), w - clamp(w, -hw, hw), q.y - clamp(q.y, -(l.dir.y + 0.06), l.dir.y + 0.06));
    return dot(d, d) <= cr * cr;
}

/// (`--garage-lights`) Whether the cluster (view-space box `lo`..`hi`) can hold a point the
/// luminaire `l` (`lt_garage`) lights (sky_light.wgsl, kind `GL_KIND`): one on its storey, from
/// its lens down `size` (the box's span of world heights against that slab), and with the deck
/// fill one no farther across from the eye than the handover's end (`gl_near`: past it the
/// deck's fill lights it): the box's nearest point to the eye, less the most the storey lies
/// above or below the eye, nearer than that.
fn lt_garage_meets(l: SkyLight, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let ay = vec3<f32>(skyu.cam_right.y, skyu.cam_up.y, skyu.cam_fwd.y);
    let yc = skyu.eye.y + dot(ay, 0.5 * (lo + hi));
    let yh = dot(abs(ay), 0.5 * (hi - lo));
    let s0 = l.pos.y - l.size;
    let s1 = l.pos.y;
    if (yc + yh < s0 || yc - yh > s1) {
        return false;
    }
    if (!GL_DECK_ON) {
        return true;
    }
    let q = clamp(vec3<f32>(0.0), lo, hi);
    let dy = max(abs(s0 - skyu.eye.y), abs(s1 - skyu.eye.y));
    return dot(q, q) - dy * dy <= GL_HAND_FAR_M * GL_HAND_FAR_M;
}

// sf:end
@compute @workgroup_size(64)
fn lights_shops(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
// sf:GARAGE_LIGHTS+
    if (i < min(u32(lt.shops.x), arrayLength(&lt_shops)) && lt_shops[i].kind == GL_ENTRY) {
        lt_garage(lt_shops[i]); // (`--garage-lights`) before the market's: lit all day, aimed down too
        return;
    }
    if (i < min(u32(lt.shops.x), arrayLength(&lt_shops)) && lt_shops[i].kind == GL_DECK_ENTRY) {
        lt_deck(lt_shops[i]); // (`--garage-lights`) the decks' fill
        return;
    }
// sf:end
// sf:SOURCE_LIGHTING&SUPERMARKET|SOURCE_LIGHTING&INTERIOR_VOLUMES_ALL+
    if (i < min(u32(lt.shops.x), arrayLength(&lt_shops))) {
        let tube = lt_shops[i];
        let kind = tube.kind & ~SHOP_INT_SHADOW_FLAG;
        if (kind == SHOP_INT_TUBE_X || kind == SHOP_INT_TUBE_Y || kind == SHOP_INT_TUBE_Z || kind == SHOP_INT_SHADE) {
            // The tag identifies the fixture. Its direction only shapes the
            // beam. An inactive tagged tube cannot become a shop window.
            if (tube.span >= 24.0) { lt_interior_shop(tube); }
            return;
        }
    }
// sf:!SOURCE_LIGHTING&SUPERMARKET|!SOURCE_LIGHTING&INTERIOR_VOLUMES_ALL+
    if (i < min(u32(lt.shops.x), arrayLength(&lt_shops)) && lt_shops[i].span >= 24.0 && lt_shops[i].dir.y < -0.5) {
        lt_interior_shop(lt_shops[i]); // (`--supermarket`, `--interior-volumes`) interior practicals: their own scale and reach
        return;
    }
// sf:end
    if (i >= min(u32(lt.shops.x), arrayLength(&lt_shops)) || lt.shops.y <= 0.0) {
        return;
    }
    let p = lt_shops[i];
    let is_neon = p.kind == SHOP_NEON_KIND || p.kind == SHOP_BOX_KIND;
    if (is_neon) {
        if (!lt_neon_on()) {
            return;
        }
        let since = (lt.shops.z - p.open) - floor((lt.shops.z - p.open) / 24.0) * 24.0;
        let level = select(p.security, 1.0, p.span >= 24.0 || since < p.span);
        let reach = select(NEON_REACH_NEAR, NEON_REACH_FAR, (lt_props_flags() & LT_FLAG_NEON_FAR) != 0u);
        if (level <= 0.0 || distance(p.pos, skyu.eye.xyz) > reach) {
            return;
        }
        var l: SkyLight;
        l.pos = p.pos;
        l.intensity = p.candela * level * lt.shops.y;
        l.color = p.colour;
        l.range = p.range;
        l.dir = p.dir;
        l.cos_outer = -0.35;
        l.cos_inner = 0.65;
        l.kind = NEON_KIND;
        l.size = p.area;
        l.pad = 0.0;
        if (lt_visible(l.pos, l.range)) {
            lt_push(l);
        }
        return;
    }
    if (lt.shops.w <= 0.0) {
        return;
    }
    let since = (lt.shops.z - p.open) - floor((lt.shops.z - p.open) / 24.0) * 24.0;
    let level = select(p.security, 1.0, p.span >= 24.0 || since < p.span);
    if (level <= 0.0 || distance(p.pos, skyu.eye.xyz) > lt.shops.w) {
        return;
    }
    var l: SkyLight;
    l.pos = p.pos;
    l.intensity = p.candela * level * lt.shops.y;
    l.color = p.colour;
    l.range = p.range;
    l.dir = p.dir;
    l.cos_outer = 0.0;
    l.cos_inner = 1.0;
    l.kind = SHOP_KIND;
    l.size = p.area;
    l.pad = 0.0;
    if (lt_visible(l.pos, lt_cell_reach(l))) {
        lt_push(l);
    }
}

// ---- deterministic nearest-first light ranking & clustering (even without `--light-shadows`) ----
// The atlas and unsaturated clusters use a common tier and eye-distance order.
// Source lighting resolves oversubscription locally, after the intersection tests.

const LT_SHOP_RANK_M2: f32 = 1.0e7;

fn lt_shop_tier(l: SkyLight) -> bool {
    return l.kind == SHOP_KIND || l.kind == NEON_KIND || l.kind == NT_SIGNAL_KIND || l.kind == NT_REAR_KIND || l.kind == LT_REAR_KIND || l.kind == 2u;
}

fn lt_rank_key(l: SkyLight) -> vec4<u32> {
    let d = l.pos - skyu.eye.xyz;
    let tier1 = lt_shop_tier(l);
    var d2 = select(dot(d, d), dot(d, d) + LT_SHOP_RANK_M2, tier1);
    if (LT_LAMP_BOUNCE && l.kind == LT_BOUNCE_KIND) {
        d2 = dot(d, d) + 2.0 * LT_SHOP_RANK_M2;
    }
    return vec4<u32>(bitcast<u32>(d2), bitcast<u32>(l.pos.x), bitcast<u32>(l.pos.y), bitcast<u32>(l.pos.z));
}

fn lt_rank_less(a: vec4<u32>, am: vec2<u32>, ai: u32, b: vec4<u32>, bm: vec2<u32>, bi: u32) -> bool {
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (a[k] != b[k]) {
            return a[k] < b[k];
        }
    }
    if (am.x != bm.x) {
        return am.x < bm.x;
    }
    if (am.y != bm.y) {
        return am.y < bm.y;
    }
    return ai < bi;
}

// sf:CAR_BEAMS+
// eo-player car_lights' flag bits
const LT_CAR_DRIVEN: u32 = 1048576u;
const LT_CAR_LOW: u32 = 2097152u;
const LT_CAR_HIGH: u32 = 4194304u;
const LT_CAR_SIDE: u32 = 8388608u;
const LT_CAR_AUTO: u32 = 268435456u;
const LT_CAR_BROKEN_SHIFT: u32 = 24u;
// car-lamp-flags
// car-lamp-cd
// sf:end
// sf:CLUSTER_FIT+
// (`--cluster-fit`, with `--source-lighting`) A light enters a cell only where
// its field can reach it. Three tests, each exact about where a light is zero
// and conservative about the cell: a light's sphere against the cell itself
// (the frustum slice between its four side planes: the box `lo`..`hi` round
// it is up to 3.4 times the cell's width at the frame's edge); a low beam's
// sideways wedge against the cell's ball (sky_light.wgsl kind 1: `side` is a
// smoothstep from `cos_outer` on the horizontal angle from the heading,
// widened by SKY_NL_BEAM_SIDE_WIDEN under `--night-light`); a kind 3 spot's
// cone against the ball (a smoothstep from `cos_outer` on the angle from its
// axis). And a full cell ranks a low beam by the most of its peak the cell can
// take (`lt_fit_share`): by its peak alone, 20,000 cd outranked every lamp in
// cells only the beam's 0.3-3 % stray reaches, and the lights a cell kept
// changed from one cell to the next.
const LT_FIT_HEAD_WIDEN: f32 = 1.5;
// The low beam over its cut-off (sky_light.wgsl `sky_head_glare`, SKY_HEAD_STRAY):
// x..y deg over the horizontal the fall's ends, z the stray share, w the glare's.
const LT_FIT_HEAD_STRAY: vec4<f32> = vec4<f32>(4.0, 10.0, 0.0031, 0.031);
// The low beam's near-field limit (sky_light.wgsl: x (d / 6.5)^2 inside 6.5 m), squared.
const LT_FIT_HEAD_NEAR_M2: f32 = 42.25;

/// The ball round a cell's box (view space): xyz its middle, w its radius.
fn lt_fit_ball(lo: vec3<f32>, hi: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(0.5 * (lo + hi), 0.5 * length(hi - lo));
}

/// Whether the sphere at `c` (view space) of radius `r` meets the cell whose
/// box is `lo`..`hi`: between its two depths and its four side planes through
/// the eye (x = k z, y = k z; the box's corners give each slope back).
fn lt_fit_cell(c: vec3<f32>, r: f32, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    if (c.z + r < lo.z || c.z - r > hi.z) {
        return false;
    }
    let k0 = vec2<f32>(lo.x / select(lo.z, hi.z, lo.x < 0.0), lo.y / select(lo.z, hi.z, lo.y < 0.0));
    let k1 = vec2<f32>(hi.x / select(hi.z, lo.z, hi.x < 0.0), hi.y / select(hi.z, lo.z, hi.y < 0.0));
    let under = k0 * c.z - c.xy;
    let over = c.xy - k1 * c.z;
    return all(under <= r * sqrt(vec2<f32>(1.0) + k0 * k0)) && all(over <= r * sqrt(vec2<f32>(1.0) + k1 * k1));
}

/// Whether the cone at `p` about the unit axis `a`, of half angle `t` (under a
/// quarter turn, where it is convex), can reach the ball: the ball's middle is
/// no further than its radius outside the cone's side.
fn lt_fit_cone(p: vec3<f32>, a: vec3<f32>, t: f32, ball: vec4<f32>) -> bool {
    let v = ball.xyz - p;
    let ax = dot(v, a);
    let perp = sqrt(max(dot(v, v) - ax * ax, 0.0));
    return perp * cos(t) - ax * sin(t) <= ball.w;
}

/// Whether the light's own field can reach the cell whose box is `lo`..`hi`.
fn lt_fit_light(l: SkyLight, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let ball = lt_fit_ball(lo, hi);
    let p = lt_view(l.pos);
    let a = vec3<f32>(dot(l.dir, skyu.cam_right.xyz), dot(l.dir, skyu.cam_up.xyz), dot(l.dir, skyu.cam_fwd.xyz));
    if (l.kind == 1u) {
        // the heading's wedge in the horizontal plane (the world's up, in view space)
        let up = vec3<f32>(skyu.cam_right.y, skyu.cam_up.y, skyu.cam_fwd.y);
        let ah = a - up * dot(a, up);
        let al = length(ah);
        if (al < 1e-3) {
            return true;
        }
        let v = ball.xyz - p;
        let t = min(acos(clamp(l.cos_outer, -1.0, 1.0)) * LT_FIT_HEAD_WIDEN, 1.5);
        return lt_fit_cone(vec3<f32>(0.0), ah / al, t, vec4<f32>(v - up * dot(v, up), ball.w));
    }
    if (l.kind == 3u && l.cos_outer > 0.0 && l.cos_outer < 1.0) {
        return lt_fit_cone(p, a / max(length(a), 1e-6), acos(l.cos_outer), ball);
    }
    return true;
}

/// The most of a low beam's peak a point of the cell can take, over the
/// inverse square the cell's rank already holds (`d2`: the light to the box,
/// squared): its vertical law (UN ECE R112 as sky_light.wgsl kind 1 shapes
/// it) over the ball's elevations from the lamp, and its near-field limit.
/// 1 for every other light.
fn lt_fit_share(l: SkyLight, d2: f32, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    if (l.kind != 1u) {
        return 1.0;
    }
    let near = max(d2, 0.04) / max(d2, LT_FIT_HEAD_NEAR_M2);
    let ball = lt_fit_ball(lo, hi);
    let v = ball.xyz - lt_view(l.pos);
    let dist = length(v);
    if (dist <= ball.w) {
        return near;
    }
    let up = vec3<f32>(skyu.cam_right.y, skyu.cam_up.y, skyu.cam_fwd.y);
    // degrees under the lamp's horizontal: the ball's middle, and its angular radius
    let mid = -asin(clamp(dot(v, up) / dist, -1.0, 1.0)) * 57.29578;
    let half = asin(clamp(ball.w / dist, 0.0, 1.0)) * 57.29578;
    let dep = vec2<f32>(mid - half, mid + half);
    var vert = 1.0;
    if (dep.y < 0.6) {
        // all of it over the cut-off: the glare zone, the stray light high over it
        vert = mix(LT_FIT_HEAD_STRAY.w, LT_FIT_HEAD_STRAY.z, smoothstep(LT_FIT_HEAD_STRAY.x, LT_FIT_HEAD_STRAY.y, -dep.y));
    } else if (dep.y < 1.3) {
        vert = mix(LT_FIT_HEAD_STRAY.w, 1.0, (dep.y - 0.6) / 0.7);
    } else if (dep.x > 2.5) {
        vert = (2.5 / dep.x) * (2.5 / dep.x);
    }
    // (`--car-lights`) a high beam (size 1; 0 without the switch) has no cut-off: over the
    // lamp it keeps its peak. No section marker here: they do not nest.
    if (l.size > 0.5) {
        vert = 1.0;
    }
    return vert * near;
}
// sf:end

/// Tightened cluster intersection test: vehicle headlights (`kind == 1`) project forward along
/// `l.dir`, and downward interior ceiling practicals (`kind == 4|11`, `cos_outer < 0`, `dir.y < -0.7`)
/// emit into the room below the ceiling rather than the slab above, cutting cross-level cluster
/// overlap ~3-4x while covering the full luminaire lobe.
fn lt_cluster_hit(l: SkyLight, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let is_head = l.kind == 1u;
    // (`--lamps-stay-on-their-storey`) no cell that lies wholly under the lamp's floor
    if (l.pad < -500.0) {
        let up = vec3f(skyu.cam_right.y, skyu.cam_up.y, skyu.cam_fwd.y);
        if (skyu.eye.y + dot(up, select(lo, hi, up >= vec3f(0.))) < l.pad + 1000.0) { return false; }
    }
// sf:SOURCE_LIGHTING+
    // Keep every point that can see a practical. The old displaced
    // sphere both clipped the sides of a tube's lobe and admitted cells
    // wholly behind it. Compare the largest possible axial projection
    // to the most permissive cutoff anywhere in the cell. A grazing
    // corner must survive even if the centre is outside the lobe.
    if (l.kind == SHOP_KIND || l.kind == 11u) {
        let p = lt_view(l.pos);
        let r = lt_cell_reach(l);
        let d = p - clamp(p, lo, hi);
        if (dot(d, d) > r * r) { return false; }
        if (l.cos_outer <= -1.) { return true; }
        let a = vec3f(dot(l.dir, skyu.cam_right.xyz), dot(l.dir, skyu.cam_up.xyz), dot(l.dir, skyu.cam_fwd.xyz));
        let axial = dot(a, select(lo, hi, a >= vec3f(0.)) - p);
        // Exterior shop spill can wrap to -0.22. The negative cutoff
        // makes a larger distance a conservative bound on the cone.
        let cutoff = select(-0.22, l.cos_outer, l.cos_outer < 0.);
        return axial >= cutoff * max(r, 0.2);
    }
// sf:CLUSTER_FIT+
    if (!lt_fit_light(l, lo, hi)) {
        return false;
    }
// sf:end
    var center = select(l.pos, l.pos + l.dir * (0.5 * l.range), is_head);
    var rad = select(l.range, 0.55 * l.range, is_head);
// sf:SOURCE_LIGHTING+
    rad = select(lt_cell_reach(l), 0.55 * l.range, is_head);
// sf:end
// sf:SOURCE_LIGHTING-
    let is_int_down = (l.kind == 4u || l.kind == 11u) && l.cos_outer < 0.0 && l.dir.y < -0.7;
    if (is_int_down) {
        center = l.pos + l.dir * (0.25 * l.range);
        rad = 0.88 * l.range;
    }
// sf:end
    let v = lt_view(center);
    let dd = v - clamp(v, lo, hi);
// sf:CLUSTER_FIT+
    if (!lt_fit_cell(v, rad, lo, hi)) {
        return false;
    }
// sf:end
    return dot(dd, dd) <= rad * rad;
}

var<workgroup> ltr_n: u32;
var<workgroup> ltr_keys: array<vec4<u32>, 64>;
var<workgroup> ltr_more: array<vec2<u32>, 64>;

@compute @workgroup_size(64)
fn lights_rank(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) {
        ltr_n = min(atomicLoad(&lt_count[0]), lt.counts.z);
    }
    // Every group needs its own length, but the frame has one history
    // and one reach update. The ramp must advance only once per frame.
    if (gid.x == 0u) {
        // A list that comes out empty right after a full one is a dropout, not a dark
        // street: that frame keeps the last list (its lights and cells still stand).
        let last = atomicLoad(&lt_count[3]);
        let hold = skyu.lights.x != 0u && ltr_n == 0u && last != LT_HOLD && last > LT_HOLD_OVER;
        atomicStore(&lt_count[3], select(ltr_n, LT_HOLD, hold));
        if (hold) {
            // Far tickets end with the gather. Carry the previous length
            // to the cluster dispatch without changing the active count
            // under the other rank groups. Keep the prior pool reach too.
            atomicStore(&lt_count[2], last);
        } else {
            let current = select(0u, atomicLoad(&lt_count[LT_REACH_WORD]), LT_STABLE);
            lt_clusters[arrayLength(&lt_clusters) - 1u] = current;
        }
        if (LT_STABLE) {
            lt_reach_update(0u, lt.counts.z - LT_FRAME_MARGIN);
            lt_reach_update(1u, LT_SPRITE_CAP - LT_SPRITE_MARGIN);
        }
    }
    let n = workgroupUniformLoad(&ltr_n);
    if (n == 0u) {
        return;
    }
    let i = gid.x;
    var ka = vec4<u32>(0u);
    var ma = vec2<u32>(0u);
    if (i < n) {
        let a = lt_frame[i];
        ka = lt_rank_key(a);
        ma = vec2<u32>(a.kind, bitcast<u32>(a.intensity));
    }
    var rank = 0u;
    for (var base = 0u; base < n; base = base + 64u) {
        let j = base + lid;
        if (j < n) {
            let b = lt_frame[j];
            ltr_keys[lid] = lt_rank_key(b);
            ltr_more[lid] = vec2<u32>(b.kind, bitcast<u32>(b.intensity));
        }
        workgroupBarrier();
        if (i < n) {
            let m = min(64u, n - base);
            for (var k = 0u; k < m; k = k + 1u) {
                if (lt_rank_less(ltr_keys[k], ltr_more[k], base + k, ka, ma, i)) {
                    rank = rank + 1u;
                }
            }
        }
        workgroupBarrier();
    }
    if (i < n) {
        lt_order[rank] = i;
    }
}

var<workgroup> ltc_hits: array<u32, 64>;
// sf:SOURCE_LIGHTING+
// Overflow only. Merge the best 32 with at most one 64-light batch.
// Each candidate refers to a rank in lt_order. The atlas keeps its
// original priority and shadow cache keys whatever this cell chooses.
var<workgroup> ltc_candidates: array<u32, 128>;
var<workgroup> ltc_keys: array<u32, 128>;

fn lt_cell_key(k: u32, lo: vec3f, hi: vec3f) -> u32 {
    let l = lt_frame[lt_order[k]];
    let p = lt_view(l.pos);
    let q = p - clamp(p, lo, hi);
    let d2 = dot(q, q);
    let reach = lt_cell_reach(l);
    let u = d2 / max(reach * reach, 1e-8);
    let w = max(1. - u * u, 0.);
    // Peak unoccluded irradiance over the box, using the shader's
    // inverse-square floor and squared window. Group similar powers by
    // exponent + two mantissa bits to avoid churn on tiny camera moves.
    let flux = l.intensity * dot(l.color, vec3f(0.2126, 0.7152, 0.0722));
    let power = max(0., flux * w * w / max(d2, 0.04));
// sf:SOURCE_LIGHTING&!CLUSTER_FIT+
    let bucket = bitcast<u32>(power) >> 21u;
// sf:CLUSTER_FIT+
    let bucket = bitcast<u32>(power * lt_fit_share(l, d2, lo, hi)) >> 21u;
// sf:SOURCE_LIGHTING+
    var tier = select(2u, 1u, lt_shop_tier(l));
    if (LT_LAMP_BOUNCE && l.kind == LT_BOUNCE_KIND) { tier = 0u; }
// sf:SOURCE_LIGHTING&GARAGE_LIGHTS+
    // A deck stores its irradiance in size, never in intensity.
    if (l.kind == GL_DECK_KIND) { tier = 3u; }
// sf:SOURCE_LIGHTING+
    // Only the deck needs reserved service. A shadow tile does not make a
    // weak tube more luminous. Break ties within a power bucket by class,
    // world position and finally unique gather rank (1024 frame lights).
    let deck = select(0u, 0x80000000u, tier == 3u);
    // A storage vec3 may lower to packed_float3 on Metal, whose size
    // differs from uint3. Reinterpret the three scalar lanes exactly.
    let b = vec3u(bitcast<u32>(l.pos.x), bitcast<u32>(l.pos.y), bitcast<u32>(l.pos.z));
    let tie = u32(sky_hash1(b.x ^ (b.y * 17u) ^ (b.z * 257u)) * 511.);
    return deck | (bucket << 21u) | (tier << 19u) | (tie << 10u) | (1023u - k);
}

fn lt_cell_trim(lid: u32, count: u32, lo: vec3f, hi: vec3f) {
    var ids = vec2u(0u);
    var keys = vec2u(0u);
    for (var j = 0u; j < 2u; j++) {
        let i = lid + 64u * j;
        if (i < count) {
            ids[j] = ltc_candidates[i];
            keys[j] = lt_cell_key(ids[j], lo, hi);
            ltc_keys[i] = keys[j];
        }
    }
    workgroupBarrier();
    var rank = vec2u(0u);
    for (var j = 0u; j < count; j++) {
        rank += select(vec2u(0u), vec2u(1u), vec2u(ltc_keys[j]) > keys);
    }
    if (lid < count && rank.x < LT_CAP) { ltc_candidates[rank.x] = ids.x; }
    if (lid + 64u < count && rank.y < LT_CAP) { ltc_candidates[rank.y] = ids.y; }
    workgroupBarrier();
}
// sf:end

@compute @workgroup_size(64)
fn lights_cluster(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) {
        if (atomicLoad(&lt_count[3]) == LT_HOLD) {
            // All groups preserve the previous cells. Publish the same
            // list to direct lighting and shadows once ranking has ended.
            ltr_n = LT_HOLD;
            if (wid.x == 0u) { atomicStore(&lt_count[0], atomicLoad(&lt_count[2])); }
        } else {
            ltr_n = min(atomicLoad(&lt_count[0]), lt.counts.z);
        }
    }
    let n = workgroupUniformLoad(&ltr_n);
    if (n == LT_HOLD) {
        return;
    }
    let g = skyu.lights.yzw;
    let c = wid.x;
    let tx = c % g.x;
    let ty = (c / g.x) % g.y;
    let tz = c / (g.x * g.y);
    let near = skyu.cluster.x;
    let far = skyu.cluster.y;
    // (the first slice reaches back to the lens: a hand or a head nearer than `near` is lit too)
    let z0 = select(near * pow(far / near, f32(tz) / f32(g.z)), 0.0, tz == 0u);
    let z1 = near * pow(far / near, f32(tz + 1u) / f32(g.z));
    let x0 = -1.0 + 2.0 * f32(tx) / f32(g.x);
    let x1 = -1.0 + 2.0 * f32(tx + 1u) / f32(g.x);
    let y1 = 1.0 - 2.0 * f32(ty) / f32(g.y);
    let y0 = 1.0 - 2.0 * f32(ty + 1u) / f32(g.y);
    let sx = skyu.cluster.z * skyu.cluster.w;
    let sy = skyu.cluster.z;
    let lo = vec3<f32>(min(x0 * z0, x0 * z1) * sx, min(y0 * z0, y0 * z1) * sy, z0);
    let hi = vec3<f32>(max(x1 * z0, x1 * z1) * sx, max(y1 * z0, y1 * z1) * sy, z1);
    let total = g.x * g.y * g.z;
    var count = 0u;
    for (var base = 0u; base < n; base = base + 64u) {
        let k = base + lid;
        var hit = 0u;
        var idx = 0u;
        if (k < n) {
            idx = lt_order[k];
            let l = lt_frame[idx];
            // (`--signal-spill`) a signal's beam has no shadow: it stays out of the clusters
            // and shows as its lens's reflection in the wet street (`sky_streaks.wgsl`).
            var meets = !(SG_ON && l.kind == NT_SIGNAL_KIND) && lt_cluster_hit(l, lo, hi);
// sf:GARAGE_LIGHTS+
            // (`--garage-lights`) ranked with the street lamps (nearest first, not the shops' tier); a deck
            // piece by its box, not its sphere; a luminaire only on its own storey near the eye
            meets = meets && (l.kind != GL_DECK_KIND || lt_deck_meets(l, lo, hi));
            meets = meets && (l.kind != GL_KIND || lt_garage_meets(l, lo, hi));
// sf:end
            if (meets) {
                hit = 1u;
            }
        }
        ltc_hits[lid] = hit;
        workgroupBarrier();
        for (var off = 1u; off < 64u; off = off * 2u) {
            var s = ltc_hits[lid];
            if (lid >= off) {
                s = s + ltc_hits[lid - off];
            }
            workgroupBarrier();
            ltc_hits[lid] = s;
            workgroupBarrier();
        }
        let slot = count + ltc_hits[lid] - 1u;
// sf:SOURCE_LIGHTING+
        if (hit == 1u) { ltc_candidates[slot] = k; }
        count += workgroupUniformLoad(&ltc_hits[63]);
        if (count > LT_CAP) {
            lt_cell_trim(lid, count, lo, hi);
            count = LT_CAP;
        }
// sf:SOURCE_LIGHTING-
        if (hit == 1u && slot < LT_CAP) {
            lt_clusters[total + c * LT_CAP + slot] = idx;
        }
        count = count + ltc_hits[63];
        workgroupBarrier();
        if (count >= LT_CAP) {
            break;
        }
// sf:end
    }
// sf:SOURCE_LIGHTING+
    if (lid < count) {
        lt_clusters[total + c * LT_CAP + lid] = lt_order[ltc_candidates[lid]];
    }
// sf:end
    if (lid == 0u) {
        lt_clusters[c] = min(count, LT_CAP);
        if (c == 0u) {
            // The luminaires' indirect draw: 12 vertices (lens + pool decal) x the frame's sprites.
            atomicStore(&lt_count[4], 12u);
            atomicStore(&lt_count[5], min(atomicLoad(&lt_count[1]), LT_SPRITE_CAP));
            atomicStore(&lt_count[6], 0u);
            atomicStore(&lt_count[7], 0u);
        }
    }
}
