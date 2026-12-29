// the sky/weather/night/finish uniform (eo-render/src/sky.rs SkyUniform)
// and helpers shared by the city shader, the sky pass, the volume pass, the
// resolve, the bloom and post. Appended to look_common.wgsl (look.rs
// look_common_source); bindings are declared by each consumer.

struct Sky {
    // unjittered view-projection (absolute world) of this frame and the last
    vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    // xyz eye, w world seconds (wrapped to a day)
    eye: vec4<f32>,
    prev_eye: vec4<f32>, // xyz previous eye, w fair-weather cumulus density
    // xy this frame's jitter (NDC), zw the last frame's
    jitter: vec4<f32>,
    // x TAA on, y history valid (the frames of history since the last cut, 0 = none), z blend (new frame weight), w frame dt (s)
    taa: vec4<f32>,
    // full-resolution width, height, 1/width, 1/height
    res: vec4<f32>,
    // low deck: base m, top m, coverage, opacity
    cloud0: vec4<f32>,
    // extinction 1/m, high deck altitude m, high opacity, beam floor (covered sun)
    cloud1: vec4<f32>,
    // drift offsets (m): low u, low v, high u, high v
    cloud2: vec4<f32>,
    // marine layer: sigma 1/m (inland), top m, swing m, offshore sigma 1/m
    cloud3: vec4<f32>,
    // marine drift offset u, v (m); haze sigma at the ground 1/m; haze scale height m
    cloud4: vec4<f32>,
    // key (sun or moon) radiance for the volume, w 1 when the moon keys
    sun_rad: vec4<f32>,
    // sky ambient at the cloud tops (irradiance / pi), w city glow on the bases
    amb_top: vec4<f32>,
    // ambient under the decks (ground bounce, city glow colour), w cloud steps
    amb_base: vec4<f32>,
    // wetness, puddle fill, rain mm/h, seconds (animation clock, wrapped)
    wet: vec4<f32>,
    // rain: near live fraction, far live fraction, fall speed m/s, streak strength
    rain: vec4<f32>,
    // wind x, z m/s, gust, lightning flash 0..1
    wind: vec4<f32>,
    // x frame lights cap, y/z/w cluster grid
    lights: vec4<u32>,
    // cluster near m, far m, tan(fov_y / 2), aspect
    cluster: vec4<f32>,
    // Camera basis for the clusters. cam_up.w blends to the registered porch lens.
    cam_fwd: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    // lamps on, dusk, nightness, vehicle lamps
    night: vec4<f32>,
    // toward the moon xyz, w disc radiance
    moon: vec4<f32>,
    // star level, sky rotation (rad), moon illuminated fraction, moon waxing (1/0)
    stars: vec4<f32>,
    // bloom: threshold, knee width, strength gain, on
    bloom: vec4<f32>,
    // mip weights 0..3
    bloom_w: vec4<f32>,
    // mip 4 weight, source ceiling (x threshold), units per lux (lamps), lamp haze gain
    bloom_w2: vec4<f32>,
    // x stage bits (SKY_*), y frame index, z ssr usable (1/0), w volume usable (1/0)
    flags: vec4<u32>,
    // x the weather's mean direct-beam transmission (the sun every pass
    // takes under a continuous deck: `sky_cloud_transmittance`), y, z, w unused
    beam: vec4<f32>,
    // the twilight light on the clouds from the sky toward the set sun (rgb)
    twi: vec4<f32>,
    // toward the sun xyz (even under the horizon), w the sky's scale (look units per unit solar illuminance)
    atmo: vec4<f32>,
    // x the atmosphere tables on (1/0), y their share of the sky (day and twilight 1, deep night 0), z the aerosol (haze) density x, w the clouds' sun scale
    atmo2: vec4<f32>,
    // aerial perspective: x the weather veils (1/0), y clear air's aerosol extinction (1/m), z, w the weather's range-fog near / far (m)
    atmo3: vec4<f32>,
    // the sun's key light as it reaches the ground through the atmosphere,
    // past the rig's horizon envelope (sea glint): rgb in key units (as `look.key`), w the
    // refracted elevation's sine. Zero once the disc's upper limb has set.
    sun_glint: vec4<f32>,
    // the physical daylight (eo-look `phys`): rgb a white sun at the top of the atmosphere x the
    // Sun's colour, in look units (the sky tables are per unit solar illuminance), w its weight
    // (0: the tables keep the look's dome anchor, `vol_atmo_gain`)
    atmo4: vec4<f32>,
    // the medium the tables integrate: x aerosol scattering, y aerosol absorption (1/km at the
    // ground, 550 nm, x the haze), z the aerosol's scale height (km), w the aerial-perspective
    // volume on (1/0)
    atmo_m: vec4<f32>,
    // rgb the aerosol's spectral factor per channel, w the aerial-perspective volume's reach (km)
    atmo_s: vec4<f32>,
    // rgb Rayleigh scattering at sea level (1/km), w its scale height (km)
    atmo_r: vec4<f32>,
    // rgb ozone's peak absorption (1/km), w (`--haze-medium`) the cinematic haze's scale height (m), 0 its own
    atmo_o: vec4<f32>,
    // the second high deck (eo_sky::clouds::Decks::cirrus): x height (m), y opacity; unread
    cirrus: vec4<f32>,
    // (`--far-street-light`) the far streets' lamp light: rgb colour x units per lux x lamps on, w on (sky.rs)
    spare: vec4<f32>,
    // natural_sky.rs: x the `--natural-twilight` share of this hour, y the `--fog-billows` strength,
    // z the `--true-sky-level` share, w `--natural-twilight` whatever the hour
    natural: vec4<f32>,
    // natural_sky.rs: rgb the `--lamp-white-balance` gains, w their share (1, 1, 1, 0 off)
    lamp_wb: vec4<f32>,
    // natural_sky.rs `extra`: x `--station-rider-light`, y `--lamp-pool-gaps`, z the share off
    // each headlamp (`--real-low-beam`), w `--lamp-lens-spill`
    extra: vec4<f32>,
    // natural_sky.rs `extra2`: rgb the low sun's preset gains, w their share
    extra2: vec4<f32>,
    // natural_sky.rs `more`: x the fog's softened sun shadow, y the bay's lamp columns, z the wet road's film,
    // w the far lamps' pools
    more: vec4<f32>,
    // natural_sky.rs `more2`: x the lamps' trails on the wet road (-1 paints the wet surfaces), y `--sun-exposure`, z w `--true-sunset`
    more2: vec4<f32>,
    // natural_sky.rs `lamps`: x `--lamp-optics`, y the twilight's aerosol share
    lamps: vec4<f32>,
    // natural_sky.rs `fog2`: x the fog top's drop with the billows (m), y the morning's share, z `--night-colors`, w the camera by a lit street
    fog2: vec4<f32>,
    // (`--sky-ground-light`) rgb the ground's albedo under the air (`at_ms_main`), w bit 1 on;
    // w bit 2 (`--sky-fit`) the clear sky held inside the CIE clear skies (`at_fit_on`)
    atmo_g: vec4<f32>,
};

const SKY_CLOUDS: u32 = 1u;
const SKY_CLOUD_SHADOWS: u32 = 2u;
const SKY_FOG: u32 = 4u;
const SKY_SHAFTS: u32 = 8u;
const SKY_MOON_STARS: u32 = 16u;
const SKY_LIGHTS: u32 = 32u;
const SKY_WET: u32 = 64u;
const SKY_RAIN: u32 = 128u;
const SKY_SSR: u32 = 256u;
const SKY_TAA: u32 = 512u;
const SKY_BLOOM: u32 = 1024u;
const SKY_SPRITES: u32 = 4096u;
const SKY_CONTACT: u32 = 8192u;
// the fair-weather cumulus field (off by default: `EO_CUMULUS=1`, sky.rs `SkyOptions::cumulus`)
const SKY_CUMULUS: u32 = 16384u;
/// (`--weather snow`) Explicit winter snowfall particle mode (encoded via `skyu.rain.w < 0.0`
/// so all 32 `skyu.flags.x` bits remain collision-free; never emitted by the natural SF schedule).
fn sky_snow_on(rain: vec4<f32>) -> bool {
    return rain.w < 0.0;
}
// a low-deck cloud over the ground hazed by its own depth (`--cloud-depth-haze`, off by
// default; off, the ground's whole aerial perspective is in front of it, as before; sky.rs
// `SkyOptions::cloud_depth_haze`)
const SKY_CLOUD_DEPTH_HAZE: u32 = 2048u;
// the cinematic look (`--look cinematic`, sky.rs `SkyOptions::cinematic`; the cinematic look
// plan's stage L4): the golden haze and the shade in it (sky_volume.wgsl `vol_aerial`, the
// shafts); its code is compiled out with SF_CINEMATIC.
const SKY_CINEMATIC: u32 = 131072u;
// the damp street (`--weather damp`, stage L3; sky.rs `SKY_DAMP_BIT`): the film's drying
// patches (sky_light.wgsl `sky_damp_left`); never set by another weather.
const SKY_DAMP: u32 = 262144u;
// (`--volumetric-clouds`, `--weather-fx`: carried in `skyu.cirrus.zw` because all 32 bits of `skyu.flags.x` are occupied)
fn sky_vol_clouds_on(cirrus: vec4<f32>) -> bool {
    return cirrus.z > 0.5;
}
fn sky_weather_fx_on(cirrus: vec4<f32>) -> bool {
    return cirrus.w > 0.5;
}

/// World metres one cloud-sheet tile spans (eo-sky clouds.rs).
const SKY_LOW_TILE: f32 = 3200.0;
const SKY_HIGH_TILE: f32 = 10000.0;
const SKY_MARINE_TILE: f32 = 9600.0;
/// the cloud-shadow map (clouds.rs): texels a side, metres a texel (a 32 km
/// window about the eye, wrapped: a texel is anchored to the world point it stands for).
const SKY_CSHADOW_RES: f32 = 384.0;
const SKY_CSHADOW_TEXEL: f32 = 83.333336;

/// the cloud-shadow map's transmittance toward the key `l` at a world point
/// (read with a repeating sampler): the map is made for the sea-level point on the
/// point's own key ray; faded out toward the window's edge and under a sun within a
/// few degrees of the horizon (the shadows then land tens of km away).
fn sky_cshadow_at(m: texture_2d<f32>, smp: sampler, world: vec3<f32>, l: vec3<f32>, eye: vec3<f32>, sea_y: f32) -> f32 {
    let g = world.xz - l.xz * (world.y - sea_y) / max(l.y, 0.02);
    let s = textureSampleLevel(m, smp, g / (SKY_CSHADOW_RES * SKY_CSHADOW_TEXEL), 0.0).r;
    let fade = (1.0 - smoothstep(0.42, 0.48, length(g - eye.xz) / (SKY_CSHADOW_RES * SKY_CSHADOW_TEXEL))) * smoothstep(0.03, 0.09, l.y);
    // the forward-scattered light under a cumulus core keeps it from going to nothing
    // LIGHT-LEDGER(cloud-shadow-floor) (not gated by --true-dark yet: no shared switch reaches this file)
    return mix(1.0, max(s, 0.1), fade);
}

/// Henyey-Greenstein phase.
fn sky_hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

/// The cloud phase (sky-atmosphere.js CLOUD_MARCH): 0.85 HG(0.76) + 0.15 HG(-0.25).
fn sky_cloud_phase(c: f32, k: f32) -> f32 {
    return 0.85 * sky_hg(c, 0.76 * k) + 0.15 * sky_hg(c, -0.25 * k);
}

/// Interleaved gradient noise (Jimenez 2014), 0..1.
fn sky_ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn sky_hash1(n: u32) -> f32 {
    var h = n;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h) / 4294967296.0;
}

fn sky_on(bits: u32, flag: u32) -> bool {
    return (bits & flag) != 0u;
}

/// The JS post chain's aerial path density (post-chain.js aerial stage): the
/// haze thins with height (scale height 400 m, a 20 m dead band), so a ray
/// climbing or falling |dh| metres crosses (1 - e^-u) / u of the range fog's
/// view depth, u = (|dh| - 20) / 400.
// The aerosol left above a marine inversion, as a share of the layer's under it: about 0.01
// against 0.068 /km (photo.rs `SF_AEROSOL_EXT_PER_KM`) at 550 nm; an assumed round figure for
// free-tropospheric air, not a measurement over this coast.
const SKY_ABOVE_BANK_SHARE: f32 = 0.15;

/// (`thin_fog`, a marine bank) What is left of the city's aerosol on a path from `eye_y` that climbs `dh`: all of it
/// under the inversion, `SKY_ABOVE_BANK_SHARE` over it (sky_volume.wgsl `vol_aerial` has the same law).
/// `lid`: the inversion (m); `on`: the switch with a bank up. (No uniform is read here: this file is in passes without the sky.)
// (`--lamp-optics`, natural_sky.rs) The street lamps' pools at dusk, as a share of their night
// strength: they stand in the night rig's units, hundreds of times the dusk sky's, so at full
// strength streets were white and the walls beside them black to the meter. By eye (inferred):
// a quarter until the sky is nearly dark.
fn sky_dusk_lamp_share(sun_y: f32, on: f32) -> f32 {
    return mix(1.0, mix(0.25, 1.0, smoothstep(-0.035, -0.14, sun_y)), clamp(on, 0.0, 1.0));
}

// (`--night-colors`, natural_sky.rs) The street lamps' light by district, as linear colour at
// luminance 1: high-pressure sodium (2100 K), 3000 K LED (the city's own conversion, SFPUC: about
// 18,500 lamps), 4000 K LED and metal halide. The city utility's lamps are about 60 % of the city's
// (a press figure), so the sodium share is taken from the rest; the shares and the districts'
// size (about 350 m) are INFERRED. `h` 0..1 picks the type.
fn sky_lamp_type(h: f32) -> vec3<f32> {
    var c = vec3<f32>(1.0, 0.64, 0.33); // 3000 K
    if (h < 0.30) {
        c = vec3<f32>(1.0, 0.40, 0.07); // sodium
    } else if (h > 0.90) {
        c = vec3<f32>(0.62, 1.0, 0.78); // metal halide, greenish
    } else if (h > 0.76) {
        c = vec3<f32>(0.86, 0.94, 1.0); // 4000 K and up
    }
    return c / dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sky_night_hash(x: f32, y: f32) -> f32 {
    return fract(sin(x * 127.1 + y * 311.7) * 43758.5453);
}

// The district's own lamp: one type over a neighbourhood block of the utility's circuits.
fn sky_district_lamp(xz: vec2<f32>) -> vec3<f32> {
    let cell = floor(xz / 350.0);
    return sky_lamp_type(sky_night_hash(cell.x, cell.y));
}

// (`--night-colors`) the share of the night's air light kept over far land, so that it joins the
// sky's foot (measured in the frame: 70 of 550).
const SKY_NIGHT_AIR_SHARE: f32 = 0.13;
// a lit city's glow on its own air and roofs: the lamp mix, a little brown toward violet, never a
// saturated blue (by eye from the two night photographs: roofs and sky neutral to brown-violet).
const SKY_NIGHT_GLOW_TINT: vec3<f32> = vec3<f32>(1.08, 0.96, 1.02);

// `c`'s light in the glow's colour.
fn sky_night_glow(c: vec3<f32>) -> vec3<f32> {
    return SKY_NIGHT_GLOW_TINT * dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// 0 until the sun is 6 degrees under, 1 past 12.
fn sky_dark_weight(sun_y: f32) -> f32 {
    return smoothstep(-0.10, -0.22, sun_y);
}

// The sky's colour held to a clear twilight's, on the scene's linear light: the tables drew the
// blue hour at xy 0.18-0.22, 0.14-0.20 and the film curve pushed it on to the blue primary, where a
// real zenith is about 0.24-0.26, 0.24-0.27. A blue past 1.7 of its luminance goes over to the
// colour that the curve brings to that. After dark under `--night-colors` the sky takes the city's
// navy violet, and gets back the lift the camera gives up by a lit street (`fog2.w`).
fn sky_twilight_colour(c: vec3<f32>, up: f32, natural_w: f32, sun_y: f32, night_colors: f32, lit_lift: f32) -> vec3<f32> {
    var out = c;
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let y = dot(c, lw);
    if (!(y > 0.0)) {
        return c;
    }
    let w = natural_w * (1.0 - smoothstep(0.03, 0.10, sun_y));
    if (w > 0.0) {
        // (where the blue meets the rose band the colour is a soft mauve, not a violet)
        let real = mix(vec3<f32>(0.85, 0.99, 1.54), vec3<f32>(1.14, 0.96, 1.34), smoothstep(0.80, 1.15, c.r / y));
        let k = w * smoothstep(1.5, 2.3, c.b / y);
        out = mix(out, real * (y / dot(real, lw)), k);
    }
    let night = night_colors * sky_dark_weight(sun_y);
    if (night > 0.0) {
        // navy violet above, warmer and brighter toward the horizon over the lit city (two night
        // photographs: display (36,33,56) and (22,24,36), some 1.5 to 2.5 x what stood here)
        let foot = exp(-max(up, 0.0) / 0.07);
        let hue = mix(vec3<f32>(0.84, 0.94, 1.78), vec3<f32>(1.10, 0.95, 1.28), foot);
        let lift = hue * (dot(out, lw) / dot(hue, lw) * mix(1.5, 2.4, foot));
        out = mix(out, lift, night) * exp2(1.9 * lit_lift * night);
    }
    return out;
}

// (`--night-colors`) the night's navy violet and its lift are the clear sky's alone, so they are
// taken where its light is made (look_sky.wgsl's dome, sky_volume.wgsl's table sky and skyglow):
// clouds, lamp glows, air light, stars and the moon keep their colour and get no lift, and a
// cloud's transmittance dims the graded sky behind it. Linear in `c` once the night is in.
fn sky_night_clear(c: vec3<f32>, up: f32, natural_w: f32, sun_y: f32, night_colors: f32, lit_lift: f32) -> vec3<f32> {
    let night = night_colors * sky_dark_weight(sun_y);
    if (!(night > 0.0)) {
        return c;
    }
    return sky_twilight_colour(c, up, natural_w * night, sun_y, night_colors, lit_lift);
}

fn sky_above_bank(eye_y: f32, dh: f32, lid: f32, on: f32) -> f32 {
    if (!(on > 0.0)) {
        return 1.0;
    }
    let lo = min(eye_y, eye_y + dh);
    let hi = max(eye_y, eye_y + dh);
    let under = select(clamp((lid - lo) / max(hi - lo, 1e-3), 0.0, 1.0), 1.0, hi <= lid);
    return mix(1.0, mix(SKY_ABOVE_BANK_SHARE, 1.0, under), min(on, 1.0));
}

fn sky_path_density(dh: f32) -> f32 {
    let u = max(abs(dh) - 20.0, 0.0) / 400.0;
    return select(1.0, (1.0 - exp(-u)) / u, u > 1e-2);
}

// the city's skyglow: the street and window light of a lit city
// scattered back by the air over it (light pollution). Over San Francisco the
// night sky is never black: a dull orange-grey dome brightest at the horizon
// over the city and fading upward (Falchi et al. 2016, the World Atlas of
// artificial sky brightness: the Bay Area at 10-40 x the natural zenith),
// darker over the open Pacific. Radiance in the look's units, x the weather's
// urban glow over clear's (`g`: the uniform's `amb_top.w`, 0 by day, on through nautical
// twilight); the dome's own JS glow term stays (a narrow band at the horizon).
// Drawn by the volume pass (sky pixels, and as a veil over distant ground).
// the centre of the lit city moved toward downtown and SoMa (the
// densest light), from (-2,000, -300).
const SKY_CITY_CENTRE: vec2<f32> = vec2<f32>(0.0, -1200.0);
// the city's light on a cloud base or the fog over the city, at a
// glow of 1 (clear): ~2 x the skyglow at the horizon, lamp colour.
const SKY_CITY_BASE_RGB: vec3<f32> = vec3<f32>(0.105, 0.080, 0.054);
const SKY_GLOW_RGB: vec3<f32> = vec3<f32>(0.0310, 0.0242, 0.0180);

fn sky_city_glow(d: vec3<f32>, eye: vec3<f32>, g: f32) -> vec3<f32> {
    if (g <= 0.0) {
        return vec3<f32>(0.0);
    }
    let el = clamp(d.y, 0.0, 1.0);
    // Brightest at the horizon (the long path through the lit low air), ~1/5 of it overhead.
    let shape = 0.28 + 0.72 * exp(-el / 0.14); // zenith floor 0.2 -> 0.28
    let to = SKY_CITY_CENTRE - eye.xz;
    let r = length(to);
    let h = length(d.xz);
    var along = 0.0;
    if (h > 1e-4 && r > 1.0) {
        along = dot(d.xz / h, to / r);
    }
    // Inside the city the glow stands all round; from its edge (Ocean Beach)
    // it is a dome over the city and the sky over the sea is darker.
    let inside = 1.0 - smoothstep(3000.0, 9000.0, r);
    // a dome over the city (brightest low toward it, x1.6 there),
    // dark low over the open Pacific (0.16 looking straight away from it).
    // 0.05 looking straight away from the city (0.16: the empty Pacific horizon glowed)
    let toward = mix(0.05 + 1.55 * pow(0.5 + 0.5 * along, 3.0), 1.0, 0.75 * inside);
    let w = mix(toward, 0.55 + 0.45 * inside, smoothstep(0.15, 0.85, el));
    return SKY_GLOW_RGB * (g * shape * w);
}

// fair-weather cumulus come in fields and clear gaps, not one even
// scatter (an even field repeated every 3.2 km tile read as a pattern toward
// the horizon). The low deck's cover is modulated by the sheet's marine
// channel read over a 14 km tile: x 0.25 .. 1.75 (mean 1: the deck's mean
// cover is unchanged); a stratus deck (cover over 0.75) is not modulated.
// `big` is that channel at `(xz + drift) / SKY_CLUSTER_TILE`.
const SKY_CLUSTER_TILE: f32 = 13984.0;

fn sky_cluster_cover(cov: f32, big: f32) -> f32 {
    let stratus = clamp((cov - 0.75) / 0.2, 0.0, 1.0);
    // x 3 big^2 (mean 1, as before): most of a clear sky is empty, with a
    // few fields of cumulus (r3 x 0.25 .. 1.75 spread them evenly everywhere).
    // x (0.15 + 2.55 big^2), mean 1: a thin scatter between the fields instead of
    // none (x 3 big^2 left most clear-day cards with no cloud in view at all).
    // x 1.45 for a cumulus field: the domes stand on 0.4-0.6 of their footprint, so the
    // sheet's cover over-states what is seen (clear cards showed a cloud or two).
    // x 1.25 (1.45 made the cells big enough to tower)
    return mix(cov * 1.25 * (0.15 + 2.55 * big * big), cov, stratus);
}

// the cumulus weather map, for the march, its light taps and the cloud
// shadows alike. Cells of two sizes: the sheet's coverage at its 3.2 km tile and
// again at 2.6 x that, the larger where a ~14 km size field (the high deck's
// channel, offset) is high, so a field holds big cumulus beside small ones
// instead of one stamped size. The fields of cloud and clear sky are drawn out
// 2.5 : 1 along a NW-SE line (cloud streets on the onshore wind). Returns the
// sheet's rank (x) and the field's cover (y, `sky_cluster_cover`). `xz` carries
// the drift; `lod` is the 3.2 km sheet's mip.
fn sky_cumulus(sheet: texture_2d<f32>, smp: sampler, xz: vec2<f32>, cov: f32, lod: f32) -> vec2<f32> {
    let stratus = clamp((cov - 0.75) / 0.2, 0.0, 1.0);
    let q = vec2<f32>(dot(xz, vec2<f32>(0.8, -0.6)) / 2.5, dot(xz, vec2<f32>(0.6, 0.8)));
    // fields 0.55 x the tile (~8 km, streets ~19 km long): several in every view
    let big = textureSampleLevel(sheet, smp, q / (SKY_CLUSTER_TILE * 0.55), max(lod - 1.3, 0.0)).b;
    let sz = textureSampleLevel(sheet, smp, xz / SKY_CLUSTER_TILE + vec2<f32>(0.37, 0.11), max(lod - 2.1, 0.0)).g;
    let w = smoothstep(0.3, 0.7, sz) * (1.0 - stratus);
    // only the cell size(s) this place uses: one read where the size field is settled
    // (the same mix(a, b, w); the march reads this at every step)
    var r = 0.0;
    if (w < 1.0) {
        r = textureSampleLevel(sheet, smp, xz / SKY_LOW_TILE, lod).r * (1.0 - w);
    }
    if (w > 0.0) {
        r = r + textureSampleLevel(sheet, smp, xz / (SKY_LOW_TILE * 2.6) + vec2<f32>(0.5, 0.21), max(lod - 1.4, 0.0)).r * w;
    }
    return vec2<f32>(r, sky_cluster_cover(cov, big));
}
