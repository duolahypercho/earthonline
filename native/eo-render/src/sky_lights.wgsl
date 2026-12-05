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
// sf:SUPERMARKET+
    // (`--supermarket`) the walkable market's practicals (open day and night): x units per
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

const LT_CAP: u32 = 32u;
const LT_VEHICLE: u32 = 0u;
const LT_PERSON: u32 = 1u;

// Runtime feature bitmask carried in `lt.props.y` (exact integer in f32, zero `LtParams` size change):
// bit 0 = props tiles resident, bit 1 = `--neon-lights`, bit 2 = neon far reach (220 m),
// bit 3 = decoupled compute vehicle signal lights (`SkyOptions::vehicle_signal_lights`).
const LT_FLAG_TILES_ANY: u32 = 1u;
const LT_FLAG_NEON_ON: u32 = 2u;
const LT_FLAG_NEON_FAR: u32 = 4u;
const LT_FLAG_VEH_SIGNALS: u32 = 8u;

fn lt_props_flags() -> u32 {
    return u32(max(lt.props.y, 0.0) + 0.5);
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

fn lt_push(l: SkyLight) {
    let i = atomicAdd(&lt_count[0], 1u);
    if (i < lt.counts.z) {
        lt_frame[i] = l;
    }
}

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

/// A street lamp into the frame's lights (near) and the luminaires (to the
/// sprite reach). `head` is the luminaire (the lens; the source may stand
/// above it); `cutoff` a full-cutoff street luminaire (`--night-photometry`:
/// its sprite carries its intensity toward the eye, `lt_eye_share`).
fn lt_emit(l: SkyLight, head: vec3<f32>, cutoff: bool, lantern: bool) {
    let near = lt_visible(l.pos, l.range);
    if (near) {
        lt_push(l);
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
        if (shown) {
            let k = atomicAdd(&lt_count[1], 1u);
            if (k < LT_SPRITE_CAP) {
                var s = l;
                // bit 0: shaded by the clusters (no pool decal); bit 1: by the water (its glitter in the sea).
                s.pad = select(0.0, 1.0, near && v.z - l.range <= skyu.cluster.y) + select(0.0, 2.0, by_water);
                if (LT_NIGHT_PHOTOMETRY && cutoff && (skyu.flags.x & LT_NIGHT_PHOTOMETRY_BIT) != 0u) {
                    // (`--night-photometry`) its share toward the eye in the fraction (sky_fx.wgsl `fx_eye_share`).
                    s.pad = s.pad + 0.999 * (1.0 - lt_eye_share(head));
                }
                if (lantern) {
                    // (`--luminaires`) bit 2: a lantern drawn with its panes lit: its core
                    // the lamp inside (sky_fx.wgsl `sprite_vs`)
                    s.pad = s.pad + 4.0;
                }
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
    if (i >= lt.counts.x || lt.scale.x <= 0.0) {
        return;
    }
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
    // The fallback placement stands down where the props slice's real lamps are resident.
    if (lt_props_tile(l.pos)) {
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
    lt_emit(l, l.pos, l.kind == 0u, false);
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
            lt_emit(l, p.pos, true, false);
        } else if (lt_visible(l.pos, l.range)) {
            lt_push(l);
        }
        return;
    }
    // (`--lamp-units`) a district light is a unit (its seed from its post's foot, eo-app props `pad1`;
    // its fixture's glass takes the same, props_draw.wgsl) and (`--luminaires`) a lantern of a
    // twin post carries its share of the post's light (`pad2`, f32 bits; 0: the whole).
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
    // (`--luminaires`: its sprite keeps its core over the fixture drawn with its glass lit:
    // the lamp seen through a lantern's clear panes, a cobra head's lens's glare)
    let lantern = LUM_ON && (skyu.flags.x & LUM_BIT) != 0u && !tunnel && (p.kind == LT_MODEL_HISTORIC || p.kind == LT_MODEL_BANNER);
    lt_emit(l, p.pos, !tunnel && p.kind != LT_LANDMARK && p.kind != LT_MODEL_HISTORIC && p.kind != LT_MODEL_BANNER, lantern);
    if (LT_LAMP_BOUNCE && !tunnel && p.kind != LT_LANDMARK && p.source_lift > 0.0) {
        // (`--lamp-bounce`) its pool: the nadir at the RP-8 peak from its head's height.
        let hb = p.source_lift / LT_JS_SOURCE_LIFT_MH;
        lt_bounce(p.pos, hb, lt.props.z * hb * hb * uf, l.color);
    }
}

@compute @workgroup_size(64)
fn lights_agents(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (lt.counts.w == 0u || i >= lt.counts.y || lt.scale.y <= 0.0) {
        return;
    }
    let a = lt_agents[i];
    let m = lt_models[a.model];
    if (m.model_class != LT_VEHICLE) {
        return;
    }
    // A parked car (explicit LT_FLAG_PARKED, or legacy stopped/zero-speed)
    // has its driving lamps off, while emergency strobes & dual hazards still emit ground spill.
    let parked = ((a.flags & LT_FLAG_PARKED) != 0u) || (a.flags == 2u && a.speed == 0.0 && a.anim == 0.0);
    if (distance(a.pos, skyu.eye.xyz) > lt.scale.w + 20.0) {
        return;
    }
    if (parked) {
        lt_signal_lights(a, m, true);
        return;
    }
    lt_signal_lights(a, m, false);
    // The headlamps: above the front wheels' pivots, at the nose; aimed 14 m
    // ahead and 1.15 m down (vehicle-presentation.js VEHICLE_LIGHTS), cone
    // 0.42 rad, penumbra 0.55.
    let fl = m.wheel[0].xyz;
    var lat = abs(fl.x) * 0.78;
    var up = fl.y + 0.28;
    var fwd = fl.z + 0.8;
    if (lat < 0.2) {
        lat = 0.62;
        up = 0.7;
        fwd = m.center.z + m.radius * 0.85;
    }
    let axis = normalize(lt_rotate(a.rot, vec3<f32>(0.0, -0.0819, 1.0)));
    let outer = 0.42;
    for (var s = 0; s < 2; s = s + 1) {
        let side = select(-1.0, 1.0, s == 0);
        var l: SkyLight;
        l.pos = a.pos + lt_rotate(a.rot, vec3<f32>(side * lat, up, fwd) * a.scale);
        l.intensity = lt.scale.y;
        l.color = vec3<f32>(1.0, 0.96, 0.88) / 0.9667;
        l.range = lt.scale.w;
        l.dir = axis;
        l.cos_outer = cos(outer);
        l.cos_inner = cos(outer * 0.45);
        l.kind = 1u;
        l.size = 0.0;
        l.pad = 0.0;
        if (lt_visible(l.pos + axis * l.range * 0.5, l.range * 0.6)) {
            lt_push(l);
        }
    }
    lt_rear_lamps(a, m); // (`--car-lamps`, agents_lamps.wgsl; nothing without it)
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
}

/// (`--shop-light`, stage N1) The shop windows' lights near the eye: lit
/// by their hours at the drawn hour (`Hours::level_at`), appended after every
/// other light (the frame list's cap drops them first), each a spot of its
/// window's lobe (sky_light.wgsl kinds 3 and up: full out along its axis, none
/// behind its glass), `size` its glazed area (rooms.wgsl reads the window's
/// luminance from it). No lens or pool is drawn for it (no sprite).
// sf:SUPERMARKET+
// (`--supermarket`) shop_lights.rs `INTERIOR_TUBE_*_KIND`: a market practical's tube axis.
const SHOP_INT_TUBE_Z: u32 = 32769u;
const SHOP_INT_TUBE_X: u32 = 32770u;
const SHOP_INT_TUBE_Y: u32 = 32771u;

/// (`--supermarket`) A market practical (a shop light open all day, aimed down): lit day and
/// night at the indoor scale (`lt.interior.x`), its tube's axis carried by the cone's cosines
/// (sky_light.wgsl `sky_sm_tube_axis`): a vertical cooler bar -1.10..-0.40, a troffer along
/// the market's x -0.33..0.45, along its z (and the rest) -0.30..0.45.
fn lt_interior_shop(p: ShopLamp) {
    if (lt.interior.x <= 0.0 || distance(p.pos, skyu.eye.xyz) > lt.interior.y) {
        return;
    }
    var l: SkyLight;
    l.pos = p.pos;
    l.intensity = p.candela * lt.interior.x;
    l.color = p.colour;
    l.range = p.range;
    l.dir = p.dir;
    if (p.kind == SHOP_INT_TUBE_Y) {
        l.cos_outer = -1.10;
        l.cos_inner = -0.40;
    } else if (p.kind == SHOP_INT_TUBE_X) {
        l.cos_outer = -0.33;
        l.cos_inner = 0.45;
    } else {
        l.cos_outer = -0.30;
        l.cos_inner = 0.45;
    }
    l.kind = SHOP_KIND;
    l.size = p.area;
    l.pad = 0.0;
    if (lt_visible(l.pos, l.range)) {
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
// sf:SUPERMARKET+
    if (i < min(u32(lt.shops.x), arrayLength(&lt_shops)) && lt_shops[i].span >= 24.0 && lt_shops[i].dir.y < -0.5) {
        lt_interior_shop(lt_shops[i]); // (`--supermarket`) the market's practicals: their own scale and reach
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
    if (lt_visible(l.pos, l.range)) {
        lt_push(l);
    }
}

// ---- deterministic nearest-first light ranking & clustering (even without `--light-shadows`) ----
// Eliminates froxel-grid block artefacts and frame-to-frame TAA flicker when >32 lights overlap
// a cluster by sorting `lt_frame[0..n]` by priority tier (streetlamps/headlights -> shops/neon/
// rear-lamps/signals -> bounce) and distance to the eye before filling each froxel deterministically.

const LT_SHOP_RANK_M2: f32 = 1.0e7;

fn lt_rank_key(l: SkyLight) -> vec4<u32> {
    let d = l.pos - skyu.eye.xyz;
    let tier1 = l.kind == SHOP_KIND || l.kind == NEON_KIND || l.kind == NT_SIGNAL_KIND || l.kind == NT_REAR_KIND || l.kind == LT_REAR_KIND || l.kind == 2u;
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

/// Tightened cluster intersection test: vehicle headlights (`kind == 1`) project forward along
/// `l.dir`, so culling against their forward bounding sphere (`center = pos + dir * 0.5 * r`,
/// `radius = 0.55 * r`) cuts behind-car froxel overlap ~4x while covering the low-beam cone.
fn lt_cluster_hit(l: SkyLight, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let is_head = l.kind == 1u;
    let center = select(l.pos, l.pos + l.dir * (0.5 * l.range), is_head);
    let rad = select(l.range, 0.55 * l.range, is_head);
    let v = lt_view(center);
    let dd = v - clamp(v, lo, hi);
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

@compute @workgroup_size(64)
fn lights_cluster(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) {
        ltr_n = min(atomicLoad(&lt_count[0]), lt.counts.z);
    }
    let n = workgroupUniformLoad(&ltr_n);
    let g = skyu.lights.yzw;
    let c = wid.x;
    let tx = c % g.x;
    let ty = (c / g.x) % g.y;
    let tz = c / (g.x * g.y);
    let near = skyu.cluster.x;
    let far = skyu.cluster.y;
    let z0 = near * pow(far / near, f32(tz) / f32(g.z));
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
        if (hit == 1u && slot < LT_CAP) {
            lt_clusters[total + c * LT_CAP + slot] = idx;
        }
        count = count + ltc_hits[63];
        workgroupBarrier();
        if (count >= LT_CAP) {
            break;
        }
    }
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
