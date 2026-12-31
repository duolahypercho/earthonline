//! City-wide sky and night-light rules matched to photographs, all off unless asked for.
//!
//! `--natural-twilight`: with the sun low the spectral sky tables
//! (sky_atmo_luts.wgsl `at_sp_agx_grade`) boosted chroma by about 1.5 and
//! painted a tangerine horizon and a sapphire blue hour, over air with 85 % of
//! its aerosol taken out. Twin Peaks photographs at sunset and dusk
//! (2016-08-28, 2006-10-27, Wikimedia Commons) show a pale peach to pink
//! horizon over blue-grey haze. The switch keeps more of the weather's own
//! aerosol and fades those grades out, and follows the sun's height: all of it
//! from 1 to 5 degrees up (the sunset), none once the sun is 2 degrees down,
//! where the first version turned the blue hour grey (the film's 11-ferry sky
//! fell from saturation 0.81 to 0.41; its photograph is deep blue). Through
//! twilight it only calms the red and magenta texels and keeps the upper sky
//! blue. It acts with the sun under about 17 degrees; midday is unchanged.
//!
//! `--fog-billows`: the marine layer's top (sky_volume.wgsl `vol_main`) was an
//! almost flat sheet. The switch raises it in rounded cells of about 800, 400,
//! 200 and 60 m that roll with the clock, shades each by its neighbour toward
//! the sun, and marches it with more steps.
//!
//! `--true-sky-level`: the spectral tables lift the day sky to 1.6 - 1.8 times
//! their own radiance and whiten it, so a sky stood 1.3 - 1.9 times as bright
//! as a sunlit wall where photographs of San Francisco streets (2011 - 2026,
//! Wikimedia Commons) read about 0.7, and large parts of it clipped. The
//! switch takes the lift out, halves the whitening and rolls the glow round
//! the sun off, so only the sun's own surround burns.
//!
//! `--lamp-white-balance`: the street lamps are drawn as a dark-adapted eye
//! sees them (adaptation 0.66), and lamp-lit paving came out at blue over red
//! 0.02 where night photographs read 0.5 - 0.6. A camera balances further
//! toward the lamps: the switch divides the lamp light by a share
//! (`LAMP_WHITE_SHARE`) of the dominant 3000 K lamp's remaining tint, each
//! lamp keeping its luminance, so 2700 K, 4000 K and sodium stay apart.
//!
//! `--dusk-contrast`: from sunset to full night the frame read as one grey.
//! Measured on the film's dusk frames (sun 1.7 degrees down), by the display's
//! rank in each frame's recorded luminance: pale towers stood as bright as the
//! sky beside them (a wall under a sky cannot pass about 0.3 of it), the rig's
//! fill was 0.53 of its sunset level where the twilight light (`twilight_lux`)
//! is 0.23, and the meter lifted the canyon frame by 2.0 EV and the skyline by
//! 1.1 EV. Lit windows stood 2 - 3 times the sky, about as real offices do, and
//! clipped only through that lift. The switch holds the rig's fill to the
//! twilight's fall (`fill_factor`) and the meter's lift to `DUSK_LIFT_EV`.
//!
//! `--low-sun-balance`: under a low sun everything read yellow. The play look
//! multiplies the scene by the hour's grade-key preset before the tone curve
//! (`cine_post::wb_preset_with`: about blue over red 0.88 at golden hour), and
//! its white balance took only a little of the sunlit cast (r1: sunlit paving of
//! 08-embarcadero still (184, 141, 90), blue over red 0.21 linear, where the
//! photograph's paving reads 0.84). With the sun low the switch puts a camera's
//! fixed preset (`LOW_SUN_KELVIN`) in place of the warm one on every surface;
//! the sky's pixels keep theirs. Lab toggles `low_sun_balance` (percent) and
//! `low_sun_kelvin`.
//!
//! `--lamp-lens-spill`: a flashing turn lamp's light was a point that shone all
//! round from inside the car's tail (160 - 240 cd), so it filled the cabin and
//! the road under the car with orange. With the switch it shines back and
//! down from just behind the lens.
//!
//! `--fog-billows` also softens the sun's shadow in the bank (`fog_soft_shadow`):
//! the shadow maps drew straight-edged wedges and the terrain's triangles on
//! the fog, where drops scatter light into a shadow many times over.
//!
//! `--lamp-optics`: street lamps drew as hard white dots and solid white
//! balls: a lamp's lens stood hundreds of times over the display's white at
//! every distance, so every channel clipped and the far ones were one dot.
//! With the switch a lens or lit glass past `LAMP_CAP_X` times the bloom's
//! threshold is compressed (`lamp_level`: still brighter nearer), the core is
//! smaller with a soft glow of the lamp's own colour round it, and a lit glass
//! darkens toward its rim. The camera's glare pass is as before.
//!
//! `earth_shadow` (with `--natural-twilight`): after sunset the band over the
//! horizon away from the sun drew as (41, 76, 145) under a pink of (165, 113,
//! 139), saturation 0.72 and a third of its light, where an evening photograph
//! from Twin Peaks reads (187, 193, 206), saturation 0.09 and 0.8 of the pink.
//!
//! `twilight_aerosol` (with `--natural-twilight`): the share of the weather's
//! aerosol kept under a low sun. 0.62 put a veil over the city from Twin Peaks
//! (a visual range of about 59 km at the clear day's 0.087 / km); the default
//! `TWILIGHT_AEROSOL` gives about the coast's median 80 km (IMPROVE Point Reyes).
//!
//! `--station-rider-light`: people in a station drew near-black. On the
//! 06-tram frame the platform reads 2,151 cd/m2 and a yellow shirt on it 375:
//! about a seventh of the floor's light on the person once both albedos are
//! allowed for. The first attempt (lighting a waiting rider by the station's
//! interior volume) changed nothing, so the switch now raises the dim light of
//! anyone below ground by `STATION_PEOPLE_GAIN` (lab toggle
//! `station_people_gain`), leaving what is already as bright as the floor:
//! a stand-in for the ceiling luminaires their shaders do not receive.
//!
//! `--lamp-pool-gaps`: the cobra heads' pools overlapped into one sheet
//! (worked on a row of 8.5 m heads 28 m apart: 3.3 to 1 brightest to darkest
//! along the road, where cut-off heads show about 6 to 10). The switch cuts the
//! pool off faster away from the nadir (cos^1.5: 7.9 to 1), the nadir kept.
//!
//! `--real-low-beam`: each headlamp's peak was 20,000 cd, the top of a real
//! low beam's 10,000 - 20,000; the switch takes `REAL_LOW_BEAM_CD`. The lab's
//! toggle `low_beam_cd` is the candela itself, so 0 shows what the headlamps
//! light and what they do not.
//!
//! Strengths reach the shaders in `Sky::natural` (x the sunset part, y billows, z
//! sky level, w the twilight switch whatever the hour) and `Sky::lamp_wb` (the lamps' channel gains), and the lab sets them
//! with the toggles `natural_twilight`, `fog_billows`, `true_sky_level`,
//! `lamp_white`, `dusk_contrast`, `low_sun_balance`, `station_rider_light` and `lamp_pool_gaps`
//! (percent; `Sky::extra` x and y).

use std::sync::OnceLock;

/// `[on, off]` of the two switches.
pub const TWILIGHT: [&str; 2] = ["--natural-twilight", "--no-natural-twilight"];
/// See `TWILIGHT`.
pub const BILLOWS: [&str; 2] = ["--fog-billows", "--no-fog-billows"];

/// `--fog-sea` (fog_sea.rs): a fog layer seen from above as a sea of billows.
pub const FOG_SEA: [&str; 2] = ["--fog-sea", "--no-fog-sea"];

/// `--dusk-clouds` (fog_sea.rs): no cloud darker than the twilight round it lights it.
pub const DUSK_CLOUDS: [&str; 2] = ["--dusk-clouds", "--no-dusk-clouds"];

/// See `TWILIGHT`.
pub const SKY_LEVEL: [&str; 2] = ["--true-sky-level", "--no-true-sky-level"];
/// See `TWILIGHT`.
pub const LAMP_WHITE: [&str; 2] = ["--lamp-white-balance", "--no-lamp-white-balance"];
/// The share of the 3000 K lamp's remaining tint the switch balances out.
pub const LAMP_WHITE_SHARE: f64 = 0.55;

/// See `TWILIGHT`.
pub const DUSK: [&str; 2] = ["--dusk-contrast", "--no-dusk-contrast"];
/// The rig's fill (sky lobe and ambient, look units) at sunset in clear weather.
pub const FILL_SUNSET: f64 = 0.31;
/// The least the twilight's fall takes the fill down to: the city's own glow.
pub const FILL_FLOOR: f64 = 0.035;
/// The twilight's fall is taken to this power: photographs exposed for the
/// city hold unlit walls at 0.02 - 0.09 of the sky's display luminance and
/// asphalt at 0.03 - 0.06, which the full fall with a tight meter left black.
pub const FILL_FALL_POWER: f64 = 0.6;
/// The most the meter lifts the frame over the hour's exposure (EV): in early
/// civil twilight, and from 6 degrees under. (The first value, 0.25, took about
/// 1.8 EV off the film's dusk and left the streets black.)
pub const DUSK_LIFT_EV: [f64; 2] = [1.4, 1.0];

/// See `TWILIGHT`.
pub const LOW_BALANCE: [&str; 2] = ["--low-sun-balance", "--no-low-sun-balance"];
/// The colour temperature the camera is set to under a low sun: its sunny
/// preset (K).
pub const LOW_SUN_KELVIN: u32 = 5200;
/// See `TWILIGHT`.
pub const RIDER_LIGHT: [&str; 2] = ["--station-rider-light", "--no-station-rider-light"];
/// See `TWILIGHT`.
pub const POOL_GAPS: [&str; 2] = ["--lamp-pool-gaps", "--no-lamp-pool-gaps"];
/// See `TWILIGHT`.
pub const LOW_BEAM: [&str; 2] = ["--real-low-beam", "--no-real-low-beam"];
/// A headlamp's low-beam peak with `--real-low-beam` (cd).
pub const REAL_LOW_BEAM_CD: f64 = 12_000.0;
/// See `TWILIGHT`.
pub const LAMP_OPTICS: [&str; 2] = ["--lamp-optics", "--no-lamp-optics"];
/// A lamp's lens is compressed past this many times the bloom's threshold.
pub const LAMP_CAP_X: f64 = 1.2;
/// (`--lamp-optics`) the far lamps' pools on the streets past the near lights, per cent of
/// the lamp map's own light (lab toggle `far_pool_gain`): a stylised lift, not photometry.
pub const FAR_POOL_GAIN_PCT: u32 = 250;
/// The share of the weather's aerosol `--natural-twilight` keeps under a low sun.
pub const TWILIGHT_AEROSOL: f64 = 0.43;
/// See `TWILIGHT`.
pub const LENS_SPILL: [&str; 2] = ["--lamp-lens-spill", "--no-lamp-lens-spill"];

const PAIRS: &[[&str; 2]] = &[NEUTRAL_AGX, CANOPY_BOUNCE, NIGHT_ADAPTATION, SHADE_TRANSPORT,
     TWILIGHT, BILLOWS, FOG_SEA, DUSK_CLOUDS, SKY_LEVEL, LAMP_WHITE, DUSK, LOW_BALANCE, RIDER_LIGHT, POOL_GAPS, LOW_BEAM, LENS_SPILL, LAMP_OPTICS, LAMPS_COME_ON, NIGHT_COLORS, SUN_EXPOSURE, TRUE_SUNSET, NIGHT_EXPOSURE, CALIBRATED_NIGHT, crate::far_sun_shade::SWITCHES, ROOM_EXPOSURE, ROOM_LOCAL_EXPOSURE];

pub fn accepts(arg: &str) -> bool {
    PAIRS.iter().any(|p| p.contains(&arg))
}

/// Values selected by the launch arguments, before live edits.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + '_ {
    PAIRS.iter().map(|&pair| (&pair[0][2..], requested(args.iter(), pair)))
}

/// Whether the last form of `pair` in `args` is its on form.
fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>, pair: [&str; 2]) -> bool {
    args.filter(|a| pair.contains(&a.as_ref())).last().is_some_and(|a| a.as_ref() == pair[0])
}

/// `--natural-twilight` on the command line (off).
pub fn twilight_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), TWILIGHT))
}

/// `--fog-billows` on the command line (off).
pub fn billows_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), BILLOWS))
}

/// `--true-sky-level` on the command line (off).
pub fn sky_level_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), SKY_LEVEL))
}

/// `--lamp-white-balance` on the command line (off).
pub fn lamp_white_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LAMP_WHITE))
}

/// `--dusk-contrast` on the command line (off).
pub fn dusk_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), DUSK))
}

/// `--dusk-contrast`'s strength (0 off).
pub fn dusk_strength() -> f64 {
    strength("dusk_contrast", dusk_on()).min(1.0) as f64
}

/// How much of the dusk rule the sun's altitude takes: all of it from sunset to
/// 6 degrees under, none above 2 degrees up or in full night (9 degrees under).
pub fn dusk_weight(sun_alt_deg: f64) -> f64 {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_alt_deg - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    s(-9.0, -6.0) * (1.0 - s(0.0, 2.0))
}

/// The factor on the rig's fill, whose sky lobe and ambient are `fill` now.
pub fn fill_factor(sun_alt_deg: f64, fill: f64, strength: f64) -> f64 {
    let w = strength * dusk_weight(sun_alt_deg);
    if w <= 0.0 || fill <= 0.0 {
        return 1.0;
    }
    let fall = eo_sky::night::twilight_lux(sun_alt_deg.min(0.0)) / eo_sky::night::twilight_lux(0.0);
    let target = (FILL_SUNSET * fall.powf(FILL_FALL_POWER)).max(FILL_FLOOR);
    1.0 - w * (1.0 - (target / fill).min(1.0))
}

/// The meter's lift limit (EV) from `limit`.
pub fn meter_lift(limit: f64, sun_alt_deg: f64, strength: f64) -> f64 {
    let w = strength * dusk_weight(sun_alt_deg);
    if w <= 0.0 {
        return limit;
    }
    let deep = ((-2.0 - sun_alt_deg) / 4.0).clamp(0.0, 1.0);
    let most = DUSK_LIFT_EV[0] + (DUSK_LIFT_EV[1] - DUSK_LIFT_EV[0]) * deep;
    // at sunset the sky is still bright: the full lift only once the sun is 1.6 degrees under
    let most = most * (0.5 + 0.5 * (-sun_alt_deg / 1.6).clamp(0.0, 1.0));
    let most = crate::lab::toggle_u32("dusk_lift_centi", (most * 100.0) as u32) as f64 / 100.0;
    limit + (limit.min(most) - limit) * w
}

/// `--low-sun-balance` on the command line (off).
pub fn low_balance_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LOW_BALANCE))
}

/// `--low-sun-balance`'s strength (0 off).
pub fn low_balance_strength() -> f64 {
    strength("low_sun_balance", low_balance_on()).min(1.0) as f64
}

/// The channel gains of a camera set to `kelvin` (linear sRGB, unit
/// luminance for a neutral).
pub fn kelvin_gains(kelvin: f64) -> [f64; 3] {
    let [x, y] = eo_sky::lights::planckian_xy(kelvin);
    let c = eo_sky::lights::xyz_to_linear_srgb([x / y, 1.0, (1.0 - x - y) / y]);
    let g = c.map(|v| 1.0 / v.max(1e-3));
    let l = eo_look::math::luminance(g);
    g.map(|v| v / l)
}

/// `Sky::extra2`: the preset's gains and its share at this sun altitude: all of
/// it from 3 to 11 degrees up (a low sun's light is warm), 0.3 of it from 13.5, none
/// from 22 (the light is daylight and the camera already balances for it: at
/// full strength all day every shaded face turned blue) or 2 degrees down.
pub fn surface_balance(sun_alt_deg: f64, strength: f64, kelvin: f64) -> [f32; 4] {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_alt_deg - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let w = strength * s(-2.0, 3.0) * (1.0 - 0.7 * s(11.0, 13.5)) * (1.0 - s(14.0, 22.0));
    if !(w > 0.0) {
        return [1.0, 1.0, 1.0, 0.0];
    }
    let g = kelvin_gains(kelvin);
    [g[0] as f32, g[1] as f32, g[2] as f32, w as f32]
}

/// `Sky::extra2` for a frame, by the sine of the sun's altitude.
pub fn extra2(sun_y: f64) -> [f32; 4] {
    let kelvin = crate::lab::toggle_u32("low_sun_kelvin", LOW_SUN_KELVIN).clamp(2000, 12000) as f64;
    surface_balance(sun_y.clamp(-1.0, 1.0).asin().to_degrees(), low_balance_strength(), kelvin)
}

/// `--lamp-lens-spill` on the command line (off).
pub fn lens_spill_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LENS_SPILL))
}

/// `--lamp-optics` on the command line (off).
pub fn lamp_optics_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LAMP_OPTICS))
}

/// How bright a lamp's lens is drawn, in bloom thresholds, for `level` of them
/// (the shaders' own curve): as it is up to `LAMP_CAP_X`, past it the fifth
/// root, so nearer lamps stay brighter.
pub fn lamp_level(level: f64) -> f64 {
    if level <= LAMP_CAP_X { level } else { LAMP_CAP_X * (level / LAMP_CAP_X).powf(0.2) }
}

/// `--fog-sea` on the command line (off).
pub fn fog_sea_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), FOG_SEA))
}

/// The sea's share, 0 to 1 (lab toggle `fog_sea`, per cent).
pub fn fog_sea() -> f32 {
    strength("fog_sea", fog_sea_on()).min(1.0)
}

/// `--dusk-clouds` on the command line (off).
pub fn dusk_clouds_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), DUSK_CLOUDS))
}

/// Its share (lab toggle `dusk_clouds`, per cent; on from 50).
pub fn dusk_clouds() -> f32 {
    strength("dusk_clouds", dusk_clouds_on()).min(1.0)
}

/// `Sky::lamps`: x `--lamp-optics`, y the aerosol share of `--natural-twilight`, z the slate
/// earth's shadow (with it), w the fog on thin far things (with the billows).
pub fn lamps() -> [f32; 4] {
    let aerosol = crate::lab::toggle_u32("twilight_aerosol", (TWILIGHT_AEROSOL * 100.0) as u32).min(100) as f32 / 100.0;
    let shadow = strength("earth_shadow", strength("natural_twilight", twilight_on()) > 0.0).min(1.0);
    let thin = strength("thin_fog", strength("fog_billows", billows_on()) > 0.0).min(1.0);
    [strength("lamp_optics", lamp_optics_on()).min(1.0), aerosol, shadow, thin]
}

/// `Sky::more`: x how far the fog's sun shadow is softened (with the billows). The water's
/// live strengths (lab toggles `water_streaks`, `road_film`, per cent): y the bay's lamp
/// columns (`--long-reflections`), z the wet asphalt's share of mirroring film between the
/// puddles (`--standing-water`), w how many times the far lamps' pools are lifted.
pub fn more() -> [f32; 4] {
    let streaks = if crate::long_reflections::on() { strength("water_streaks", true) } else { 0.0 };
    let film = if crate::pbr_pipeline::standing_water() { crate::lab::toggle_u32("road_film", 60).min(100) as f32 / 100.0 } else { 0.0 };
    let pools = crate::lab::toggle_u32("far_pool_gain", if lamp_optics_on() { FAR_POOL_GAIN_PCT } else { 100 }).min(800) as f32 / 100.0;
    [strength("fog_soft_shadow", strength("fog_billows", billows_on()) > 0.0).min(1.0), streaks, film, pools]
}

/// `Sky::more2`: x (`--standing-water`) the lamps' trails on the wet road (lab toggle
/// `wet_streaks`, per cent), or -1 with `wet_debug`, which paints each wet ground surface by
/// its class and tilt; y `--sun-exposure`, z (`--true-sunset`) the share of homes lit, w the switch.
pub fn more2(sun_y: f64) -> [f32; 4] {
    let wet = if !crate::pbr_pipeline::standing_water() {
        0.0
    } else if crate::lab::toggle_u32("wet_debug", 0) == 1 {
        -1.0
    } else {
        crate::lab::toggle_u32("wet_streaks", 160).min(400) as f32 / 100.0
    };
    // (`--true-wet-streaks`, true_streaks.rs) -2: no gain, its own rule
    let wet = if wet >= 0.0 && crate::true_streaks::on() { -2.0 } else { wet };
    let sunset = strength("true_sunset", eo_look::phys::true_sunset_on()).min(1.0);
    let homes = sunset * home_lights_share(sun_y.clamp(-1.0, 1.0).asin().to_degrees()) as f32;
    [wet, strength("sun_exposure", sun_exposure_on()).min(1.0), homes, sunset]
}

/// How many times the light of a dim person below ground `--station-rider-light` raises.
pub const STATION_PEOPLE_GAIN: f64 = 4.0;

/// The billows' own marine top stands lower in the morning, metres: at the preset's
/// height the Golden Gate's towers (227 m) stood inside the bank and the camera at
/// 228 m looked through its upper edge, where morning photographs show the tower
/// tops clear.
pub const FOG_TOP_DROP_M: f64 = 60.0;

/// The morning's weight by the hour: 1 to 10 h, 0 from 14 h on (the evening bank
/// stays as it was).
pub fn morning_weight(hour: f64) -> f32 {
    let t = ((hour.rem_euclid(24.0) - 10.0) / 4.0).clamp(0.0, 1.0);
    (1.0 - t * t * (3.0 - 2.0 * t)) as f32
}

/// `Sky::fog2`: x the fog top's drop (m; lab toggle `fog_top_drop_m`), y the
/// morning's share of the bank's changes (billow shade, fogged cables; lab toggle
/// `fog_morning`, per cent). Both 0 in the evening.
pub fn fog2(hour: f64, eye: [f64; 3]) -> [f32; 4] {
    let morning = morning_weight(hour);
    let billows = strength("fog_billows", billows_on()) > 0.0;
    let dflt = if billows { (FOG_TOP_DROP_M as f32 * morning) as u32 } else { 0 };
    let drop = crate::lab::toggle_u32("fog_top_drop_m", dflt).min(200) as f32;
    let share = crate::lab::toggle_u32("fog_morning", (morning * 100.0) as u32).min(100) as f32 / 100.0;
    [drop, share, strength("night_colors", night_colors_on()).min(1.0), street_weight(eye)]
}

/// The share of the street haze's clear-day part left past the lit fog's froxels
/// under `--natural-twilight` (lab toggle `far_haze_clear_pct`; 100 as before).
/// The atmosphere's aerosol is already there; with the whole street layer on top
/// of it the bay, the far shore and the hills beyond were one flat sheet, where
/// a clear evening (30-60 km visual range) shows them as separate layers.
pub const FAR_HAZE_CLEAR_PCT: u32 = 20;

/// lumen_haze.wgsl `parts.w`: the clear street haze's share taken off the far part.
pub fn far_haze_cut() -> f32 {
    let on = strength("natural_twilight", twilight_on()) > 0.0;
    let pct = crate::lab::toggle_u32("far_haze_clear_pct", if on { FAR_HAZE_CLEAR_PCT } else { 100 }).min(100);
    1.0 - pct as f32 / 100.0
}

/// `--lamps-come-on` (with `--lamp-units`, on in the high presets): each street
/// lamp by its own light level instead of nearly all in three degrees of sun.
pub const LAMPS_COME_ON: [&str; 2] = ["--lamps-come-on", "--no-lamps-come-on"];

/// `--lamps-come-on` on the command line (off).
pub fn lamps_come_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LAMPS_COME_ON))
}

/// The darkest sky share a lamp's own photocell sees (a lamp deep among tall
/// buildings or under a tree; inferred): its level is crossed that much earlier.
pub const LAMP_DEEPEST_SKY_SHARE: f64 = 0.1;

/// The share of street lamps on. A photocontrol switches at 1.5 fc +- 0.5 fc on
/// its own cell (ANSI C136.10, as Riverside Public Utilities spec. 1-6.3 and
/// other utility specifications cite it), off at up to 1.5 x that; its cell sees
/// the sky's share its place leaves it. So the open sky's levels are log-uniform
/// from 1 fc to 2 fc / `LAMP_DEEPEST_SKY_SHARE` (215 down to 11 lx: about 20
/// minutes of an evening here), on the clear twilight of the AMS civil-twilight
/// anchors (eo-sky `night::twilight_lux`) dimmed by the weather (`dome`).
pub fn lamp_share(sun_alt_deg: f64, dome: f64, morning: bool) -> f64 {
    use eo_sky::night::{FOOTCANDLE_LX, PHOTOCELL_OFF_OVER_ON, PHOTOCELL_ON_FC};
    let k = if morning { PHOTOCELL_OFF_OVER_ON } else { 1.0 };
    let lo = PHOTOCELL_ON_FC[0] * FOOTCANDLE_LX * k;
    let hi = PHOTOCELL_ON_FC[1] * FOOTCANDLE_LX * k / LAMP_DEEPEST_SKY_SHARE;
    let lux = eo_sky::night::twilight_lux(sun_alt_deg.clamp(-18.0, 12.0)) * dome.clamp(1e-3, 1.0);
    ((hi / lux).ln() / (hi / lo).ln()).clamp(0.0, 1.0)
}

/// `--night-colors`: the city's lights in their sources' own colours, by
/// building, floor and district, instead of near one warm white.
pub const NIGHT_COLORS: [&str; 2] = ["--night-colors", "--no-night-colors"];

/// The street lamps by 70 m plan cell, for `street_weight`.
type LampCells = std::collections::HashMap<(i32, i32), Vec<[f32; 3]>>;
static STREET_LAMPS: std::sync::Mutex<Option<LampCells>> = std::sync::Mutex::new(None);
const STREET_CELL_M: f64 = 70.0;

/// The city's street lamps as the sky's gather has them (sky.rs `set_lamps`).
pub fn note_street_lamps(lamps: impl Iterator<Item = [f64; 3]>) {
    let mut cells = LampCells::new();
    for p in lamps {
        let key = ((p[0] / STREET_CELL_M).floor() as i32, (p[2] / STREET_CELL_M).floor() as i32);
        cells.entry(key).or_default().push([p[0] as f32, p[1] as f32, p[2] as f32]);
    }
    *STREET_LAMPS.lock().unwrap_or_else(|e| e.into_inner()) = Some(cells);
}

/// 0..1: the camera stands by a lit street, from the lamps within 70 m and
/// 30 m of its height (a view from a hill or a roof has none). It moves
/// smoothly with the camera.
pub fn street_weight(eye: [f64; 3]) -> f32 {
    let held = STREET_LAMPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(cells) = held.as_ref() else { return 0.0 };
    let (cx, cz) = ((eye[0] / STREET_CELL_M).floor() as i32, (eye[2] / STREET_CELL_M).floor() as i32);
    let mut sum = 0.0;
    for x in cx - 1..=cx + 1 {
        for z in cz - 1..=cz + 1 {
            for p in cells.get(&(x, z)).into_iter().flatten() {
                let d = (p[0] as f64 - eye[0]).hypot(p[2] as f64 - eye[2]);
                let high = (1.0 - ((p[1] as f64 - eye[1]).abs() - 15.0) / 15.0).clamp(0.0, 1.0);
                sum += (1.0 - d / STREET_CELL_M).max(0.0).powi(2) * high;
            }
        }
    }
    let t = ((sum - 0.3) / 1.7).clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)) as f32
}

/// `lamp_white_balance`'s share under `--night-colors` (0.55 without it).
pub const NIGHT_COLORS_WHITE_SHARE: f64 = 0.2;

/// `--night-colors` on the command line (off).
pub fn night_colors_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), NIGHT_COLORS))
}

/// `--sun-exposure`: with the sun up the meter's lift is held near the hour's
/// exposure, the sunlit walls' (hyper_tonemap.wgsl).
pub const SUN_EXPOSURE: [&str; 2] = ["--sun-exposure", "--no-sun-exposure"];

/// `--sun-exposure` on the command line (off).
pub fn sun_exposure_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), SUN_EXPOSURE))
}

/// `--true-sunset`: the direct sun's curve to the horizon (eo-look
/// `phys::sunset_beam`), the sunset's exposure (eo-sky
/// `frame::sunset_exposure_limit`), the homes' lights spread over the hour
/// before and no green in the evening's clouds (sky_resolve.wgsl).
pub const TRUE_SUNSET: [&str; 2] = ["--true-sunset", "--no-true-sunset"];

/// The share of homes with a light on by the sun's altitude: none at 11 deg,
/// all at 1.5 (about an hour of a winter evening).
pub fn home_lights_share(sun_alt_deg: f64) -> f64 {
    let t = ((11.0 - sun_alt_deg) / 9.5).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `--night-exposure`: at night the meter exposes for the lamplit street
/// (cine_camera.wgsl) and coloured lights keep their colour over white
/// (hyper_tonemap.wgsl).
pub const NIGHT_EXPOSURE: [&str; 2] = ["--night-exposure", "--no-night-exposure"];

/// Feed the exposed Rec.709 signal straight to the Blender transform.
pub const NEUTRAL_AGX: [&str; 2] = ["--neutral-agx", "--no-neutral-agx"];

pub fn neutral_agx() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), NEUTRAL_AGX))
}

pub const CANOPY_BOUNCE: [&str; 2] = ["--canopy-bounce", "--no-canopy-bounce"];

pub fn canopy_bounce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), CANOPY_BOUNCE))
}

pub const NIGHT_ADAPTATION: [&str; 2] = ["--night-adaptation", "--no-night-adaptation"];

pub fn night_adaptation() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), NIGHT_ADAPTATION))
}

pub const SHADE_TRANSPORT: [&str; 2] = ["--shade-transport", "--no-shade-transport"];

pub fn shade_transport() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), SHADE_TRANSPORT))
}

/// Match radiance and automatic exposure to the shared night light rig.
pub const CALIBRATED_NIGHT: [&str; 2] = ["--calibrated-night", "--no-calibrated-night"];

pub fn calibrated_night() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), CALIBRATED_NIGHT))
}

/// The night meter's strength (0 without the switch; lab toggle `night_exposure`).
pub fn night_exposure() -> f32 {
    static ON: OnceLock<bool> = OnceLock::new();
    strength("night_exposure", *ON.get_or_init(|| requested(std::env::args(), NIGHT_EXPOSURE))).min(1.0)
}

/// `--room-exposure`: for an eye in a room, a photographer's exposure of the room itself:
/// its own surfaces metered (not the window), a soft film curve and a balance by the cast of
/// its light (cine_camera.wgsl, hyper_tonemap.wgsl).
pub const ROOM_EXPOSURE: [&str; 2] = ["--room-exposure", "--no-room-exposure"];

/// The room exposure's strength (0 without the switch; lab toggle `room_exposure`).
pub fn room_exposure() -> f32 {
    static ON: OnceLock<bool> = OnceLock::new();
    let asked = || crate::room_base::part(crate::rt_gi::process_args(), ROOM_EXPOSURE[0], ROOM_EXPOSURE[1]);
    strength("room_exposure", *ON.get_or_init(asked)).min(1.0)
}

/// `--room-local-exposure`: in a room each area of the picture is brought toward the room's own
/// level, as an eye does, its detail kept (hyper_tonemap.wgsl `cam_room_local`).
pub const ROOM_LOCAL_EXPOSURE: [&str; 2] = ["--room-local-exposure", "--no-room-local-exposure"];

/// The local exposure's strength (0 without the switch; lab toggle `room_local`).
pub fn room_local_exposure() -> f32 {
    static ON: OnceLock<bool> = OnceLock::new();
    let asked = || crate::room_base::part(crate::rt_gi::process_args(), ROOM_LOCAL_EXPOSURE[0], ROOM_LOCAL_EXPOSURE[1]);
    strength("room_local", *ON.get_or_init(asked)).min(1.0)
}

/// `--station-rider-light` on the command line (off).
pub fn rider_light_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), RIDER_LIGHT))
}

/// `--lamp-pool-gaps` on the command line (off).
pub fn pool_gaps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), POOL_GAPS))
}

/// `--real-low-beam` on the command line (off).
pub fn low_beam_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args(), LOW_BEAM))
}

/// `Sky::extra` for a frame: x riders lit by their station, y the pool gaps, z
/// the share taken off each headlamp, w the turn lamps' spill behind the lens.
pub fn extra() -> [f32; 4] {
    let gain = crate::lab::toggle_u32("station_people_gain", (STATION_PEOPLE_GAIN * 100.0) as u32) as f32 / 100.0;
    let riders = strength("station_rider_light", rider_light_on()).min(1.0);
    // 0 off; else the gain's share of the way from 1 (as before)
    let riders = if riders > 0.0 { 1.0 + (gain.max(1.0) - 1.0) * riders } else { 0.0 };
    let peak = eo_sky::photometry::LOW_BEAM_PEAK_CD;
    let off = (1.0 - low_beam_cd(peak) / peak).clamp(0.0, 1.0) as f32;
    [riders, strength("lamp_pool_gaps", pool_gaps_on()), off, strength("lamp_lens_spill", lens_spill_on()).min(1.0)]
}

/// A headlamp's low-beam peak this frame (cd), from the built-in `peak`.
pub fn low_beam_cd(peak: f64) -> f64 {
    let asked = if low_beam_on() { REAL_LOW_BEAM_CD } else { peak };
    crate::lab::toggle_u32("low_beam_cd", asked as u32) as f64
}

fn strength(toggle: &str, on: bool) -> f32 {
    crate::lab::toggle_u32(toggle, if on { 100 } else { 0 }).min(200) as f32 / 100.0
}

/// How much of the sunset part of the twilight rule the hour takes, by the sine
/// of the sun's altitude: all of it from 1 to 5 degrees up, none above 17 or
/// once the sun is 2 degrees down.
pub fn low_sun_weight(sun_y: f64) -> f64 {
    let s = |e0: f64, e1: f64| {
        let t = ((sun_y - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // (by the sun's height: the haze and the greying belong to the sunset, and the blue
    // hour keeps its blue: from about 1 degree up, gone by 2 down)
    s(-0.035, 0.0175) * (1.0 - s(0.08, 0.30))
}

/// `Sky::natural` for a frame. x and z are stepped in 64ths, so the sky
/// tables they key are not rebuilt for every small move of the sun.
pub fn uniform(sun_y: f64) -> [f32; 4] {
    let step = |v: f64| ((v * 64.0).round() / 64.0) as f32;
    let all = strength("natural_twilight", twilight_on()).min(1.0) as f64;
    let t = all * low_sun_weight(sun_y);
    let level = strength("true_sky_level", sky_level_on()).min(1.0) as f64;
    [step(t), strength("fog_billows", billows_on()), step(level), step(all)]
}

/// The lamps' channel gains at `k` of the balance (0: none) for a dominant
/// lamp of linear colour `lamp`; w is `k`.
pub fn gains(lamp: [f64; 3], k: f64) -> [f32; 4] {
    if k <= 0.0 {
        return [1.0, 1.0, 1.0, 0.0];
    }
    let g = lamp.map(|c| c.max(1e-3).powf(-k));
    let y = eo_look::math::luminance([lamp[0] * g[0], lamp[1] * g[1], lamp[2] * g[2]]) / eo_look::math::luminance(lamp);
    [(g[0] / y) as f32, (g[1] / y) as f32, (g[2] / y) as f32, k as f32]
}

/// `Sky::lamp_wb` for a frame.
pub fn lamp_gains() -> [f32; 4] {
    // (`--night-colors`) the lamps' colours are the point: the camera goes less of the way to white
    let share = if night_colors_on() { NIGHT_COLORS_WHITE_SHARE } else { LAMP_WHITE_SHARE };
    let k = strength("lamp_white", lamp_white_on()).min(1.0) as f64 * share;
    gains(eo_sky::lights::led_street_lamp_color(), k)
}

/// `c` under the lamps' gains at its own luminance (the shaders' `lt_white`).
pub fn balanced(c: [f64; 3], g: [f32; 4]) -> [f64; 3] {
    if g[3] <= 0.0 {
        return c;
    }
    let b = [c[0] * g[0] as f64, c[1] * g[1] as f64, c[2] * g[2] as f64];
    let k = eo_look::math::luminance(c) / eo_look::math::luminance(b).max(1e-9);
    b.map(|v| v * k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_night_gpu_preserves_day_manual_and_highlight_protection() {
        let meter = crate::wgsl!("cine_camera.wgsl");
        let start = meter.find("fn cam_calibrated_correction(").unwrap();
        let end = start + meter[start..].find("\n}").unwrap() + 2;
        let src = meter[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    results[0] = vec4f(cam_calibrated_correction(3., .5, false),
                       cam_calibrated_correction(3., -.5, false),
                       cam_calibrated_correction(-2., -.5, false),
                       cam_calibrated_correction(3., -.5, true));
    results[1] = vec4f(cam_calibrated_correction(2., sin(radians(-6.)), false),
                       cam_calibrated_correction(2., 0., false),
                       cam_calibrated_correction(14., -1., false),
                       cam_calibrated_correction(0., -.5, false));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            eprintln!("No GPU adapter for night meter");
            return;
        };
        for (got, expected) in rows[0].into_iter().zip([3., 0., -2., 3., 1., 2., 0., 0.]) {
            assert!((got - expected).abs() < 1e-4, "{rows:?}");
        }
    }

    #[test]
    fn night_adaptation_is_bounded_monotone_and_automatic_only() {
        let meter = crate::wgsl!("cine_camera.wgsl");
        let start = meter.find("fn cam_calibrated_correction(").unwrap();
        let end = meter.find("fn cam_night_share(").unwrap();
        let src = meter[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    results[0] = vec4f(cam_adapted_correction(3., .5, false),
                       cam_adapted_correction(3., -.5, true),
                       cam_adapted_correction(-2., -.5, false),
                       cam_adapted_correction(0., -.5, false));
    results[1] = vec4f(cam_adapted_correction(.25, -.5, false),
                       cam_adapted_correction(2., -.5, false),
                       cam_adapted_correction(16., -.5, false),
                       cam_adapted_correction(2., sin(radians(-6.)), false));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else { return };
        let [day, manual, stop_down, zero, low, mid, high, twilight] = rows[0];
        assert_eq!([day, manual, stop_down, zero], [3., 3., -2., 0.]);
        assert!(0. < low && low < 0.25 && low < mid && mid < high && high <= 1.);
        assert!(mid < twilight && twilight < 2.);
    }

    #[test]
    fn natural_sky_switches_read_the_last_form() {
        for pair in [NEUTRAL_AGX, NIGHT_ADAPTATION, CANOPY_BOUNCE, SHADE_TRANSPORT] {
            assert!(pair.iter().all(|s| accepts(s)));
            assert!(!requested(pair.into_iter(), pair));
            assert!(requested(pair.into_iter().rev(), pair));
        }
        let on = |a: &[&str]| requested(a.iter(), TWILIGHT);
        assert!(!on(&[]));
        assert!(on(&["--natural-twilight"]));
        assert!(!on(&["--natural-twilight", "--no-natural-twilight"]));
        assert!(!on(&["--fog-billows"]));
        assert!(CALIBRATED_NIGHT.iter().all(|s| accepts(s)));
        assert!(!requested(CALIBRATED_NIGHT.into_iter(), CALIBRATED_NIGHT));
        assert!(requested(CALIBRATED_NIGHT.into_iter().rev(), CALIBRATED_NIGHT));
        assert!(accepts("--no-fog-billows") && !accepts("--fog"));
        assert!(accepts("--true-sky-level") && accepts("--no-lamp-white-balance"));
        assert!(accepts("--dusk-contrast") && accepts("--no-low-sun-balance"));
        assert!(accepts("--station-rider-light") && accepts("--lamp-pool-gaps") && accepts("--real-low-beam") && accepts("--lamp-lens-spill") && accepts("--lamp-optics"));
    }

    #[test]
    fn natural_sky_leaves_the_high_sun_alone_and_is_off_by_default() {
        assert_eq!(low_sun_weight(0.5), 0.0);
        assert_eq!(low_sun_weight(0.03), 1.0);
        // the film's dusk, 1.7 degrees down: almost none of the sunset part
        assert!(low_sun_weight(-0.0295) < 0.05);
        assert_eq!(low_sun_weight(-0.05), 0.0);
        let _toggles = crate::lab::test_toggles();
        assert_eq!(uniform(0.0), [0.0; 4]);
        assert_eq!(extra(), [0.0; 4]);
        assert_eq!(low_beam_cd(20_000.0), 20_000.0);
        assert_eq!(lamp_gains(), [1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn natural_sky_lamp_balance_keeps_each_lamps_light() {
        let led = eo_sky::lights::led_street_lamp_color();
        let g = gains(led, 0.8);
        let y = eo_look::math::luminance;
        for c in [led, eo_sky::cine_lamps::LampTint::Sodium.colour()] {
            let b = balanced(c, g);
            assert!((y(b) - y(c)).abs() < 1e-6, "luminance");
            assert!(b[2] / b[0] > c[2] / c[0], "bluer");
        }
        let (led, na) = (balanced(led, g), balanced(eo_sky::cine_lamps::LampTint::Sodium.colour(), g));
        assert!(na[2] / na[0] < led[2] / led[0], "sodium stays the warmer");
    }

    #[test]
    fn natural_sky_dusk_follows_the_twilight_and_leaves_day_and_night() {
        assert_eq!(fill_factor(10.0, 0.4, 1.0), 1.0);
        assert_eq!(fill_factor(-15.0, 0.09, 1.0), 1.0);
        assert_eq!(fill_factor(-1.69, 0.18, 0.0), 1.0);
        // the film's dusk: the fill 0.18 comes down to 0.31 x (112 / 490 lx)^0.6
        let k = fill_factor(-1.69, 0.18, 1.0);
        assert!((0.55..0.85).contains(&k), "{k}");
        // never up
        assert_eq!(fill_factor(-4.0, 0.01, 1.0), 1.0);
        assert_eq!(meter_lift(3.0, 30.0, 1.0), 3.0);
        assert_eq!(meter_lift(3.0, -1.69, 1.0), DUSK_LIFT_EV[0]);
        assert_eq!(meter_lift(3.0, -6.0, 1.0), DUSK_LIFT_EV[1]);
        assert_eq!(meter_lift(0.1, -1.69, 1.0), 0.1);
    }

    #[test]
    fn natural_sky_low_sun_balance_leaves_night_and_noon() {
        let off = [1.0, 1.0, 1.0, 0.0];
        assert_eq!(surface_balance(-6.0, 1.0, 5200.0), off);
        assert_eq!(surface_balance(60.0, 1.0, 5200.0), off);
        assert_eq!(surface_balance(10.0, 0.0, 5200.0), off);
        let g = surface_balance(6.0, 1.0, 5200.0);
        assert!(g[3] == 1.0 && g[2] > g[1] && g[1] > g[0], "{g:?}");
        // a warm light is cooled, D65 about left alone
        let d65 = kelvin_gains(6500.0);
        assert!((d65[2] / d65[0] - 1.0).abs() < 0.06, "{d65:?}");
    }

    #[test]
    fn natural_sky_lamp_level_keeps_nearer_lamps_brighter() {
        assert_eq!(lamp_level(1.0), 1.0);
        assert_eq!(lamp_level(LAMP_CAP_X), LAMP_CAP_X);
        let (near, far) = (lamp_level(3000.0), lamp_level(30.0));
        assert!(far > LAMP_CAP_X && near > far && near < 20.0, "{near} {far}");
    }

    #[test]
    fn natural_sky_wire_shader_validates_with_the_fogged_cables() {
        let src = format!(
            "{}\nconst LM_WIRE_JOINTS: bool = false;\nconst LM_WIRE_ROUND: bool = true;\nconst LM_WIRE_AERIAL_VERTEX: bool = false;\n{}",
            crate::look::city_shader_source_wire(),
            crate::wgsl!("landmarks_wire.wgsl")
        );
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn natural_sky_leaves_the_evening_bank_alone() {
        assert_eq!(morning_weight(7.6), 1.0);
        assert_eq!(morning_weight(18.84258), 0.0);
    }

    #[test]
    fn natural_sky_lamps_come_on_over_twenty_minutes() {
        assert_eq!(lamp_share(2.0, 1.0, false), 0.0);
        assert_eq!(lamp_share(-5.0, 1.0, false), 1.0);
        // evening: the sun falls about a degree in five minutes here
        let first = (0..800).map(|i| -(i as f64) * 0.01).find(|&a| lamp_share(a, 1.0, false) > 0.0).unwrap();
        let last = (0..800).map(|i| -(i as f64) * 0.01).find(|&a| lamp_share(a, 1.0, false) >= 1.0).unwrap();
        assert!(first - last > 3.0 && first - last < 5.0, "{first} {last}");
        assert!(lamp_share(-2.0, 1.0, true) > lamp_share(-2.0, 1.0, false));
    }
}

#[cfg(test)]
mod balance_by_sun_tests {
    #[test]
    fn natural_sky_balance_is_whole_at_sunrise_and_gone_by_day() {
        let w = |alt: f64| super::surface_balance(alt, 1.0, 5200.0)[3];
        assert_eq!(w(7.0), 1.0);
        assert!((w(13.7) - 0.3).abs() < 1e-6);
        assert_eq!(w(29.5), 0.0);
    }
}

#[cfg(test)]
mod street_weight_tests {
    #[test]
    fn natural_sky_street_weight_is_for_a_camera_among_lamps() {
        // a street of heads 8 m up, 30 m apart
        super::note_street_lamps((-5..=5).flat_map(|i| [[f64::from(i) * 30.0, 8.0, -7.0], [f64::from(i) * 30.0, 8.0, 7.0]]));
        assert_eq!(super::street_weight([0.0, 1.6, 0.0]), 1.0);
        assert_eq!(super::street_weight([0.0, 270.0, 0.0]), 0.0);
        assert_eq!(super::street_weight([900.0, 1.6, 900.0]), 0.0);
    }
}
