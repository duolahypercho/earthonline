//! (CM3, `--car-wear`) Each car's age and dirt (Docs/CAR-MATERIALS-PLAN.md, step CM3).
//!
//! A car's small state comes from its id alone, so every client and the server agree: its
//! model year (drawn from San Francisco's registration mix), its age, how often it is washed and
//! where in that cycle it is, whether it is washed at home, how far it is driven, and the draw
//! that decides when its clear coat fails. The world adds the date (a rain calendar every client
//! derives from the date) and whether the street is wet.
//!
//! From the state, [`Wear::of`] gives one level per tell: dust on tops and sides, road film,
//! water spots, fingerprints, wash swirls, stone chips, door dings and bumper scuffs, clear-coat
//! failure, faded trim, hazed lenses and bloomed tyres. Each level is a share of the matching
//! texture to show (`vehicle-wear-textures.json`: rank-equalised masks, so the level is the
//! covered share) or a count of marks. The shader's imperfections layer (after CM2) projects
//! the textures from three sides in object space, weights them by the body's baked masks (CM8)
//! and by role ([`WearData::role`]), and reads the levels from a 16-byte record per car
//! ([`Wear::pack`]). CM11 adds its contact marks through [`CarState::scuffs`].
//!
//! Every number is in `data/car-age.json` (the material record shape of CM2,
//! `eo_assets::material_record`), each with its source.
use crate::automotive::masks::MaskFile;
use anyhow::{Context, Result, bail, ensure};
use eo_assets::material_record::{Record, RecordSet};
use serde::Deserialize;
use std::path::{Path, PathBuf};

pub const CAR_AGE: &str = include_str!("../../data/car-age.json");
pub const WEAR_TEXTURES: &str = include_str!("../../data/vehicle-wear-textures.json");

/// Role slots of the role vectors: 0 the painted body, 1-14 the vehicle roles, 15 an unpainted body part.
pub const SLOTS: usize = 16;
pub const SLOT_PAINT: usize = 0;
pub const SLOT_UNPAINTED: usize = 15;

/// The tells, in the order of the role vectors in `car/wear/roles`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tell {
    Dust,
    Film,
    Spots,
    Prints,
    Swirls,
    Chips,
    Dings,
    Clearcoat,
    SunFade,
}

impl Tell {
    pub const ALL: [Tell; 9] = [Tell::Dust, Tell::Film, Tell::Spots, Tell::Prints, Tell::Swirls, Tell::Chips, Tell::Dings, Tell::Clearcoat, Tell::SunFade];
    fn key(self) -> &'static str {
        match self {
            Tell::Dust => "dust",
            Tell::Film => "film",
            Tell::Spots => "spots",
            Tell::Prints => "prints",
            Tell::Swirls => "swirls",
            Tell::Chips => "chips",
            Tell::Dings => "dings",
            Tell::Clearcoat => "clearcoat",
            Tell::SunFade => "sun_fade",
        }
    }
}

/// Every number of `car-age.json`, read once.
#[derive(Clone, Debug)]
pub struct WearData {
    pub first_year: u16,
    pub last_year: u16,
    pub snapshot_year: f64,
    /// Shares of the model years `first_year..=last_year`, summing to 1.
    pub year_shares: Vec<f64>,
    pub sale_before: f64,
    pub sale_after: f64,
    /// A fleet body's model year is one of the last this many (a police car's service life).
    pub fleet_years: f64,
    pub wash_days: Vec<f64>,
    pub wash_shares: Vec<f64>,
    /// A fleet car's (police, taxi, delivery van) wash intervals and their shares.
    pub fleet_wash_days: Vec<f64>,
    pub fleet_wash_shares: Vec<f64>,
    pub home_share: f64,
    pub wet_days: [f64; 12],
    pub cleaning_days: [f64; 12],
    pub resistant_share: f64,
    pub dust_rate: f64,
    pub dust_side: f64,
    pub film_days: f64,
    pub film_wet_weight: f64,
    /// The most the film hides of the paint (the film level is this times its growth).
    pub film_cover: f64,
    pub spot_events: f64,
    pub tap_level: f64,
    pub print_days: f64,
    /// The most of the handle band the prints cover.
    pub print_cover: f64,
    /// The gloss share one wash takes, after reflow.
    pub swirl_loss: f64,
    pub miles_by_age: Vec<f64>,
    /// The chip level at 20 years' miles (lifetime density over the texture's).
    pub chip_lifetime: f64,
    pub mileage_spread: [f64; 2],
    pub ding_rate: f64,
    pub scuff_rate: f64,
    pub coat_shape: f64,
    pub coat_era: [u16; 2],
    pub coat_era_scale: f64,
    pub coat_modern_scale: f64,
    pub coat_dark: f64,
    pub coat_light_metallic: f64,
    pub coat_climate: f64,
    pub coat_spread: f64,
    pub coat_max_area: f64,
    pub dark_below: f64,
    pub light_above: f64,
    pub uv_per_year: f64,
    pub fade_per_dose: f64,
    pub fade_max: f64,
    pub lens_years: f64,
    pub tyre_bloom_days: f64,
    roles: [[f32; SLOTS]; 9],
    mask_trust: [f32; SLOTS],
}

fn rec<'a>(set: &'a RecordSet, id: &str) -> Result<&'a Record> {
    set.get(id).with_context(|| format!("car-age.json: no record {id}"))
}

fn group<'a>(r: &'a Record, group: &str) -> &'a std::collections::BTreeMap<String, eo_assets::material_record::Param> {
    match group {
        "wet" => &r.wet,
        "age" => &r.age,
        _ => &r.params,
    }
}

fn num(r: &Record, g: &str, name: &str) -> Result<f64> {
    group(r, g).get(name).with_context(|| format!("{}.{g}.{name}: missing", r.id))?.number().with_context(|| format!("{}.{g}.{name}", r.id))
}

fn list(r: &Record, g: &str, name: &str) -> Result<Vec<f64>> {
    group(r, g).get(name).with_context(|| format!("{}.{g}.{name}: missing", r.id))?.value.components().with_context(|| format!("{}.{g}.{name}", r.id))
}

fn pair(r: &Record, g: &str, name: &str) -> Result<[f64; 2]> {
    let v = list(r, g, name)?;
    ensure!(v.len() == 2 && v[0] <= v[1], "{}.{g}.{name}: a [low, high] pair, not {v:?}", r.id);
    Ok([v[0], v[1]])
}

/// The Weibull scale that fails a share `p` by 10 years at shape `k`.
fn weibull_scale(p: f64, k: f64) -> f64 {
    10.0 / (-(1.0 - p).ln()).powf(1.0 / k)
}

impl WearData {
    pub fn compiled() -> Result<Self> {
        Self::parse(CAR_AGE).context("eo-agents/data/car-age.json")
    }

    pub fn parse(text: &str) -> Result<Self> {
        let set = RecordSet::parse(text)?;
        ensure!(set.set == "car-age", "car-age.json: set {:?}", set.set);
        for (w, r, _) in set.shader_constants() {
            ensure!(w.starts_with("AG_WEAR_"), "{}: shader constant {w} is not AG_WEAR_ (the CM3 layer's prefix)", r.id);
        }
        let fleet = rec(&set, "car/wear/fleet")?;
        let (first, last) = (num(fleet, "params", "model_year_first")?, num(fleet, "params", "model_year_last")?);
        ensure!(first.fract() == 0.0 && last.fract() == 0.0 && first < last, "model years {first}..{last}");
        let mut year_shares = list(fleet, "params", "model_year_shares")?;
        ensure!(year_shares.len() as f64 == last - first + 1.0, "{} model-year shares for {first}..={last}", year_shares.len());
        let sum: f64 = year_shares.iter().sum();
        ensure!((sum - 1.0).abs() < 1e-3 && year_shares.iter().all(|s| *s >= 0.0), "model-year shares sum to {sum}");
        year_shares.iter_mut().for_each(|s| *s /= sum);

        let washing = rec(&set, "car/wear/washing")?;
        let wash_days = list(washing, "params", "interval_days")?;
        let mut wash_shares = list(washing, "params", "interval_shares")?;
        ensure!(wash_days.len() == wash_shares.len() && wash_days.iter().all(|d| *d > 0.0), "wash intervals and shares differ in length");
        let sum: f64 = wash_shares.iter().sum();
        ensure!((sum - 1.0).abs() < 1e-3, "wash shares sum to {sum}");
        wash_shares.iter_mut().for_each(|s| *s /= sum);
        let fleet_wash_days = list(washing, "params", "fleet_interval_days")?;
        let mut fleet_wash_shares = list(washing, "params", "fleet_interval_shares")?;
        ensure!(fleet_wash_days.len() == fleet_wash_shares.len() && fleet_wash_days.iter().all(|d| *d > 0.0), "fleet wash intervals and shares differ in length");
        let sum: f64 = fleet_wash_shares.iter().sum();
        ensure!((sum - 1.0).abs() < 1e-3, "fleet wash shares sum to {sum}");
        fleet_wash_shares.iter_mut().for_each(|s| *s /= sum);

        let rain = rec(&set, "car/wear/rain")?;
        let month = |name: &str| -> Result<[f64; 12]> {
            let v = list(rain, "params", name)?;
            ensure!(v.len() == 12, "car/wear/rain.{name}: 12 months, not {}", v.len());
            Ok(std::array::from_fn(|i| v[i]))
        };
        let (wet_days, cleaning_days) = (month("wet_days")?, month("cleaning_days")?);
        ensure!(wet_days.iter().zip(&cleaning_days).all(|(w, c)| c <= w), "a cleaning rain is a wet day too");

        let dust = rec(&set, "car/wear/dust")?;
        let film = rec(&set, "car/wear/road-film")?;
        let spots = rec(&set, "car/wear/water-spots")?;
        let prints = rec(&set, "car/wear/fingerprints")?;
        let swirls = rec(&set, "car/wear/swirls")?;
        let (retained, cycles) = (num(swirls, "age", "lab_retained")?, num(swirls, "age", "lab_cycles")?);
        let swirl_loss = (1.0 - retained.powf(1.0 / cycles)) * (1.0 - num(swirls, "age", "reflow")?) / num(swirls, "age", "washes_per_cycle")?;
        let chips = rec(&set, "car/wear/chips")?;
        let dings = rec(&set, "car/wear/dings")?;
        let coat = rec(&set, "car/wear/clearcoat")?;
        let shape = num(coat, "age", "shape")?;
        let era = pair(coat, "age", "era_model_years")?;
        let fade = rec(&set, "car/wear/sun-fade")?;

        let roles = rec(&set, "car/wear/roles")?;
        let slots = |name: &str| -> Result<[f32; SLOTS]> {
            let v = list(roles, "params", name)?;
            ensure!(v.len() == SLOTS, "car/wear/roles.{name}: {SLOTS} slots, not {}", v.len());
            Ok(std::array::from_fn(|i| v[i] as f32))
        };
        let mut role = [[0.0; SLOTS]; 9];
        for (i, t) in Tell::ALL.iter().enumerate() {
            role[i] = slots(t.key())?;
        }
        Ok(Self {
            first_year: first as u16,
            last_year: last as u16,
            snapshot_year: num(fleet, "params", "snapshot_year")?,
            year_shares,
            sale_before: num(fleet, "params", "sale_start_years_before")?,
            sale_after: num(fleet, "params", "sale_end_years_after")?,
            fleet_years: num(fleet, "params", "fleet_body_model_years")?,
            wash_days,
            wash_shares,
            fleet_wash_days,
            fleet_wash_shares,
            home_share: num(washing, "params", "home_share")?,
            wet_days,
            cleaning_days,
            resistant_share: num(rain, "params", "resistant_share")?,
            dust_rate: num(dust, "age", "rate_top")?,
            dust_side: num(dust, "age", "side_factor")?,
            film_days: num(film, "age", "days_to_form")?,
            film_wet_weight: num(film, "age", "wet_day_weight")?,
            film_cover: num(film, "params", "max_cover")?,
            spot_events: num(spots, "age", "events_to_cover")?,
            tap_level: num(spots, "params", "tap_level")?,
            print_days: num(prints, "age", "days_to_cover")?,
            print_cover: num(prints, "params", "max_cover")?,
            swirl_loss,
            miles_by_age: list(chips, "age", "miles_by_age")?,
            chip_lifetime: num(chips, "age", "lifetime_per_dm2")? / num(chips, "params", "texture_per_dm2")?,
            mileage_spread: pair(chips, "age", "mileage_spread")?,
            ding_rate: num(dings, "age", "ding_rate")?,
            scuff_rate: num(dings, "age", "scuff_rate")?,
            coat_shape: shape,
            coat_era: [era[0] as u16, era[1] as u16],
            coat_era_scale: weibull_scale(num(coat, "age", "era_fail_10y")?, shape),
            coat_modern_scale: weibull_scale(num(coat, "age", "modern_fail_10y")?, shape),
            coat_dark: num(coat, "age", "dark_factor")?,
            coat_light_metallic: num(coat, "age", "light_metallic_factor")?,
            coat_climate: num(coat, "age", "climate_factor")?,
            coat_spread: num(coat, "age", "spread_years")?,
            coat_max_area: num(coat, "age", "max_area")?,
            dark_below: num(coat, "age", "dark_below")?,
            light_above: num(coat, "age", "light_above")?,
            uv_per_year: num(fade, "age", "uv_per_year")?,
            fade_per_dose: num(fade, "age", "fade_per_dose")?,
            fade_max: num(fade, "age", "max_change")?,
            lens_years: num(fade, "age", "lens_years")?,
            tyre_bloom_days: num(fade, "age", "tyre_bloom_days")?,
            roles: role,
            mask_trust: slots("mask_trust")?,
        })
    }

    /// How much of `tell` a role slot takes (0..=1).
    pub fn role(&self, tell: Tell, slot: usize) -> f32 {
        self.roles[tell as usize][slot]
    }

    /// How far the body's baked masks (CM8) steer a role slot (0: the projection only).
    pub fn mask_trust(&self, slot: usize) -> f32 {
        self.mask_trust[slot]
    }

    /// The miles a car of `age` years has driven, from the yearly table (past its end, the last
    /// year's ratio carries on).
    pub fn miles(&self, age: f64) -> f64 {
        let t = &self.miles_by_age;
        let n = t.len();
        let ratio = t[n - 1] / t[n - 2];
        let year = |k: usize| if k < n { t[k] } else { t[n - 1] * ratio.powi((k + 1 - n) as i32) };
        let whole = age.max(0.0).floor() as usize;
        (0..whole).map(year).sum::<f64>() + year(whole) * age.max(0.0).fract()
    }
}

/// The CM3 salt: each draw of a car's state is its own stream of the id's hash.
const SALT: u64 = 0x434d_335f_5745_4152; // "CM3_WEAR"
const RAIN_SALT: u64 = 0x434d_335f_5241_494e; // "CM3_RAIN"

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A uniform draw in (0, 1) from a seed and a stream.
fn unit(seed: u64, stream: u64) -> f64 {
    ((mix64(seed ^ mix64(stream ^ SALT)) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn pick(shares: &[f64], u: f64) -> usize {
    let mut acc = 0.0;
    for (i, s) in shares.iter().enumerate() {
        acc += s;
        if u < acc {
            return i;
        }
    }
    shares.len() - 1
}

/// A Poisson count of mean `mean` from one uniform draw (inverse CDF).
fn poisson(mean: f64, u: f64) -> u32 {
    let mut p = (-mean).exp();
    let (mut cdf, mut k) = (p, 0u32);
    while u > cdf && k < 255 {
        k += 1;
        p *= mean / k as f64;
        cdf += p;
    }
    k
}

/// A car's small state, from its id alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarState {
    pub id: u32,
    pub seed: u64,
    pub model_year: u16,
    /// Years since it was first sold (the fleet's mix is a steady state: this does not grow
    /// with the game's calendar).
    pub age_years: f32,
    pub wash_interval_days: f32,
    /// Where in its wash cycle it was on day 0 (0..1).
    pub wash_phase: f32,
    /// Washed at home most often (tap-water spots when left to dry).
    pub home_wash: bool,
    /// Its miles against the national table.
    pub mileage: f32,
    /// The draw (0..1) that sets when its clear coat fails.
    pub coat_draw: f32,
    /// (CM11) contact marks to add to its bumper scuffs; 0 until the crash step writes them.
    pub scuffs: u8,
}

impl CarState {
    /// The state of the car with sim id `id`.
    pub fn from_id(id: u32, d: &WearData) -> Self {
        Self::drawn(id, d, false)
    }

    /// A fleet car's (police, taxi, delivery van): one of the last `fleet_years` model years,
    /// washed on the fleet's intervals at a depot or a vendor, never at home.
    pub fn fleet_from_id(id: u32, d: &WearData) -> Self {
        Self::drawn(id, d, true)
    }

    fn drawn(id: u32, d: &WearData, fleet: bool) -> Self {
        let seed = mix64(u64::from(id) ^ SALT);
        let k = pick(&d.year_shares, unit(seed, 1));
        let back = (unit(seed, 1) * d.fleet_years.max(1.0)).floor() as u16;
        let year = if fleet { d.last_year.saturating_sub(back).max(d.first_year) } else { d.first_year + k as u16 };
        let start = f64::from(year) - d.sale_before;
        let end = (f64::from(year) + d.sale_after).min(d.snapshot_year).max(start);
        let sold = start + unit(seed, 2) * (end - start);
        let interval = if fleet { d.fleet_wash_days[pick(&d.fleet_wash_shares, unit(seed, 3))] } else { d.wash_days[pick(&d.wash_shares, unit(seed, 3))] };
        let [lo, hi] = d.mileage_spread;
        Self {
            id,
            seed,
            model_year: year,
            age_years: (d.snapshot_year - sold).max(0.0) as f32,
            wash_interval_days: interval as f32,
            wash_phase: unit(seed, 4) as f32,
            home_wash: !fleet && unit(seed, 5) < d.home_share,
            mileage: (lo + unit(seed, 6) * (hi - lo)) as f32,
            coat_draw: unit(seed, 7) as f32,
            scuffs: 0,
        }
    }

    /// Days since its last wash on game day `day` (days since 1970-01-01), at most its age.
    pub fn days_since_wash(&self, day: i64) -> f64 {
        let t = f64::from(self.wash_interval_days);
        let since = (day as f64 + f64::from(self.wash_phase) * t).rem_euclid(t);
        since.min(f64::from(self.age_years) * 365.25)
    }

    /// The inputs of [`Wear::of`] on `day` with the calendar `rain` (built for that day) and the
    /// street's wetness `wet` (0..1, from the weather).
    pub fn inputs(&self, day: i64, rain: &RainCalendar, wet: f32, paint: PaintClass) -> WearInputs {
        debug_assert_eq!(rain.today, day);
        let since = self.days_since_wash(day);
        WearInputs {
            age_years: f64::from(self.age_years),
            model_year: self.model_year,
            days_since_wash: since,
            wet_days_since_wash: f64::from(rain.wet_days_within(since)),
            days_since_cleaning_rain: rain.days_since_cleaning().min(since),
            washes: f64::from(self.age_years) * 365.25 / f64::from(self.wash_interval_days),
            home_wash: self.home_wash,
            mileage: f64::from(self.mileage),
            coat_draw: f64::from(self.coat_draw),
            paint,
            wet,
            seed: self.seed,
            scuffs: self.scuffs,
        }
    }
}

/// A paint's class for clear-coat failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaintClass {
    Dark,
    LightMetallic,
    Other,
}

impl PaintClass {
    /// From the paint's linear colour and whether it is a metallic or pearl.
    pub fn of(linear: [f32; 3], metallic: bool, d: &WearData) -> Self {
        let [r, g, b] = linear.map(f64::from);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if y < d.dark_below {
            PaintClass::Dark
        } else if metallic && (y > d.light_above || b > r.max(g)) {
            PaintClass::LightMetallic
        } else {
            PaintClass::Other
        }
    }
}

/// Everything a car's levels depend on (from [`CarState::inputs`], or set by hand for a preview).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WearInputs {
    pub age_years: f64,
    pub model_year: u16,
    pub days_since_wash: f64,
    pub wet_days_since_wash: f64,
    pub days_since_cleaning_rain: f64,
    pub washes: f64,
    pub home_wash: bool,
    pub mileage: f64,
    pub coat_draw: f64,
    pub paint: PaintClass,
    pub wet: f32,
    pub seed: u64,
    pub scuffs: u8,
}

/// A car's level of each tell: shares 0..=1 of the matching texture, or counts of marks.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Wear {
    pub dust_top: f32,
    pub dust_side: f32,
    pub film: f32,
    pub spots: f32,
    pub prints: f32,
    pub swirls: f32,
    pub chips: f32,
    pub dings: u8,
    pub scuffs: u8,
    pub clearcoat: f32,
    pub trim_fade: f32,
    pub lens_haze: f32,
    pub tyre_bloom: f32,
    pub wet: f32,
}

fn grow(x: f64) -> f32 {
    (1.0 - (-x.max(0.0)).exp()) as f32
}

fn unorm8(x: f32) -> u32 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u32
}

/// The most spots and chips a live setting may ask for. The shader draws a mark where its texture
/// is over 1 - level: at 1 that is every texel a mark's blurred copy touches, so from some metres
/// away chips on 0.6 % of the paint fill 18 % of it, in squares (at 0.9, 1 % at every distance).
const MARKS_MOST: f32 = 0.9;

impl Wear {
    pub fn of(i: &WearInputs, d: &WearData) -> Self {
        let t = i.days_since_wash.max(0.0);
        let rained = i.days_since_cleaning_rain.clamp(0.0, t);
        let dust_days = d.resistant_share * t + (1.0 - d.resistant_share) * rained;
        let age = i.age_years.max(0.0);
        let rain_spots = grow(i.wet_days_since_wash / d.spot_events);
        let tap = if i.home_wash { d.tap_level as f32 } else { 0.0 };
        let chips = (d.miles(age) * i.mileage / d.miles(d.miles_by_age.len() as f64) * d.chip_lifetime) as f32;
        let era = (d.coat_era[0]..=d.coat_era[1]).contains(&i.model_year);
        let factor = d.coat_climate
            * match i.paint {
                PaintClass::Dark => d.coat_dark,
                PaintClass::LightMetallic if era => d.coat_light_metallic,
                _ => 1.0,
            };
        let scale = if era { d.coat_era_scale } else { d.coat_modern_scale } / factor;
        let onset = scale * (-(1.0 - i.coat_draw.clamp(1e-12, 1.0 - 1e-12)).ln()).powf(1.0 / d.coat_shape);
        let clearcoat = if age > onset { d.coat_max_area as f32 * grow((age - onset) / d.coat_spread) } else { 0.0 };
        let dings = poisson(d.ding_rate * age, unit(i.seed, 8));
        let scuffs = poisson(d.scuff_rate * age, unit(i.seed, 9)) + u32::from(i.scuffs);
        Self {
            dust_top: grow(d.dust_rate * dust_days),
            dust_side: grow(d.dust_rate * d.dust_side * dust_days),
            film: grow((t + d.film_wet_weight * i.wet_days_since_wash) / d.film_days) * d.film_cover as f32,
            spots: rain_spots.max(tap),
            prints: grow(t / d.print_days) * d.print_cover as f32,
            swirls: (1.0 - (1.0 - d.swirl_loss).powf(i.washes.max(0.0))) as f32,
            chips: chips.clamp(0.0, 1.0),
            dings: dings.min(15) as u8,
            scuffs: scuffs.min(15) as u8,
            clearcoat,
            trim_fade: grow(d.uv_per_year * age * d.fade_per_dose / d.fade_max),
            lens_haze: grow(age / d.lens_years),
            tyre_bloom: grow(t / d.tyre_bloom_days),
            wet: i.wet.clamp(0.0, 1.0),
        }
    }

    /// The car as an edit asks for it: `dirt` times what has settled on it since its last wash,
    /// `age` times what its years have done (1 and 1: as it is).
    pub fn times(mut self, dirt: f32, age: f32) -> Self {
        for level in [&mut self.dust_top, &mut self.dust_side, &mut self.film, &mut self.prints, &mut self.tyre_bloom] {
            *level = (*level * dirt).clamp(0.0, 1.0);
        }
        for level in [&mut self.swirls, &mut self.clearcoat, &mut self.trim_fade, &mut self.lens_haze] {
            *level = (*level * age).clamp(0.0, 1.0);
        }
        for (level, by) in [(&mut self.spots, dirt), (&mut self.chips, age)] {
            *level = (*level * by).clamp(0.0, MARKS_MOST.max(*level));
        }
        for count in [&mut self.dings, &mut self.scuffs] {
            *count = (f32::from(*count) * age).round().min(15.0) as u8;
        }
        self
    }

    /// The 16 bytes the shader reads per car: eight-bit levels, four-bit counts, the seed's low
    /// 16 bits (where the dings and scuffs sit) and a byte kept for CM11's paint transfer.
    pub fn pack(&self, seed: u64) -> [u32; 4] {
        [
            unorm8(self.dust_top) | unorm8(self.dust_side) << 8 | unorm8(self.film) << 16 | unorm8(self.spots) << 24,
            unorm8(self.prints) | unorm8(self.swirls) << 8 | unorm8(self.chips) << 16 | unorm8(self.clearcoat) << 24,
            unorm8(self.trim_fade) | unorm8(self.lens_haze) << 8 | unorm8(self.tyre_bloom) << 16 | u32::from(self.dings.min(15)) << 24 | u32::from(self.scuffs.min(15)) << 28,
            (seed & 0xffff) as u32 | unorm8(self.wet) << 16,
        ]
    }

    /// [`Wear::pack`] read back (levels to the nearest 1/255).
    pub fn unpack(p: [u32; 4]) -> Self {
        let b = |w: u32, s: u32| ((w >> s) & 0xff) as f32 / 255.0;
        Self {
            dust_top: b(p[0], 0),
            dust_side: b(p[0], 8),
            film: b(p[0], 16),
            spots: b(p[0], 24),
            prints: b(p[1], 0),
            swirls: b(p[1], 8),
            chips: b(p[1], 16),
            clearcoat: b(p[1], 24),
            trim_fade: b(p[2], 0),
            lens_haze: b(p[2], 8),
            tyre_bloom: b(p[2], 16),
            dings: ((p[2] >> 24) & 15) as u8,
            scuffs: ((p[2] >> 28) & 15) as u8,
            wet: b(p[3], 16),
        }
    }
}

/// (year, month 1-12, day) of a day count since 1970-01-01 (proleptic Gregorian).
pub fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn month_days(year: i64, month: u32) -> f64 {
    match month {
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29.0,
        2 => 28.0,
        4 | 6 | 9 | 11 => 30.0,
        _ => 31.0,
    }
}

/// Whether game day `day` was wet (0.01 in or more) and whether it rained enough to clean
/// (0.10 in or more), from the month's normals and a hash of the date every client shares.
pub fn rain_on(day: i64, d: &WearData) -> (bool, bool) {
    let (y, m, _) = civil(day);
    let n = month_days(y, m);
    let u = unit(day as u64 ^ RAIN_SALT, 0);
    let i = (m - 1) as usize;
    (u < d.wet_days[i] / n, u < d.cleaning_days[i] / n)
}

/// The rain of the days before one game day, for every car's levels that day.
#[derive(Clone, Debug)]
pub struct RainCalendar {
    pub today: i64,
    /// Wet days counted back from today: `wet_before[k]` is the count over the last k days.
    wet_before: Vec<u32>,
    since_cleaning: f64,
}

impl RainCalendar {
    /// Days of history kept (beyond any wash interval in the data).
    pub const DAYS: usize = 1100;

    pub fn new(today: i64, d: &WearData) -> Self {
        let mut wet_before = Vec::with_capacity(Self::DAYS + 1);
        wet_before.push(0);
        let mut since_cleaning = Self::DAYS as f64;
        for k in 0..Self::DAYS {
            let (wet, clean) = rain_on(today - k as i64, d);
            if clean && since_cleaning >= Self::DAYS as f64 {
                since_cleaning = k as f64;
            }
            let last = *wet_before.last().unwrap();
            wet_before.push(last + u32::from(wet));
        }
        Self { today, wet_before, since_cleaning }
    }

    /// Wet days among the last `days` days (today counted as day 0).
    pub fn wet_days_within(&self, days: f64) -> u32 {
        let k = (days.max(0.0).ceil() as usize).min(Self::DAYS);
        self.wet_before[k]
    }

    /// Days since the last cleaning rain (0 when it rained enough today).
    pub fn days_since_cleaning(&self) -> f64 {
        self.since_cleaning
    }
}

/// The imperfection textures' pin (`data/vehicle-wear-textures.json`).
#[derive(Clone, Debug, Deserialize)]
pub struct WearTextures {
    pub root: String,
    pub root_env: String,
    pub size: u32,
    pub files: WearFiles,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WearFiles {
    pub scan: MaskFile,
    pub marks: MaskFile,
}

/// What registration found for the imperfection textures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextureState {
    /// Both files are here and correct.
    Present,
    /// Neither is here: cars are drawn without the layer's textures.
    NotFetched,
}

impl WearTextures {
    pub fn compiled() -> Result<Self> {
        let t: Self = serde_json::from_str(WEAR_TEXTURES).context("eo-agents/data/vehicle-wear-textures.json")?;
        ensure!(t.root_env == eo_data::external::VEHICLE_MASKS.env, "the wear textures sit in the masks' folder");
        Ok(t)
    }

    /// The textures' folder: the masks' folder (CM8), whose `wear/` holds them.
    pub fn root(repo_root: &Path) -> Option<PathBuf> {
        crate::automotive::masks::root(repo_root)
    }

    /// Registration of the textures in the masks' folder `root`: `NotFetched` when neither file
    /// is there; refused when one is missing, or either is not the pinned file or not a
    /// `size` x `size` RGBA PNG at 8 bits.
    pub fn verify(&self, root: Option<&Path>) -> Result<TextureState> {
        let Some(root) = root else { return Ok(TextureState::NotFetched) };
        let files = [&self.files.scan, &self.files.marks];
        let mut here = [false; 2];
        for (k, f) in files.iter().enumerate() {
            let p = f.at(root).with_context(|| format!("wear textures: {} leaves the masks' folder", f.path))?;
            here[k] = p.exists();
        }
        match here {
            [false, false] => return Ok(TextureState::NotFetched),
            [true, true] => {}
            _ => bail!("wear textures: only one of {} and {} is in {} (fetch them with build_wear.py --fetch)", files[0].path, files[1].path, root.display()),
        }
        for f in files {
            let asset = eo_assets::AssetRef { url: f.path.clone(), sha256: f.sha256.clone(), bytes: f.bytes, storey: None };
            let png = eo_assets::glb::read_verified(&f.at(root).unwrap(), &asset).with_context(|| "wear textures (build_wear.py --fetch gets the pinned ones)")?;
            let info = png::Decoder::new(std::io::Cursor::new(&png[..])).read_info().with_context(|| format!("wear textures: {} is not a PNG", f.path))?;
            let info = info.info();
            ensure!(
                (info.width, info.height) == (self.size, self.size) && info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight,
                "wear textures: {} is {}x{} {:?} {:?}, not {}x{} RGBA at 8 bits",
                f.path,
                info.width,
                info.height,
                info.color_type,
                info.bit_depth,
                self.size,
                self.size
            );
        }
        Ok(TextureState::Present)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> WearData {
        WearData::compiled().unwrap()
    }

    /// The coordinator's rule: the file parses as CM2's record shape (every number sourced,
    /// bounds kept, each shader constant once), and its constants carry the layer's prefix.
    #[test]
    fn car_wear_records_parse_as_material_records() {
        let set = RecordSet::parse(CAR_AGE).unwrap();
        assert_eq!(set.set, "car-age");
        assert!(set.records.iter().all(|r| r.master == "imperfections"));
        let consts: Vec<_> = set.shader_constants().map(|(w, _, _)| w).collect();
        assert!(consts.len() >= 20 && consts.iter().all(|w| w.starts_with("AG_WEAR_")), "{consts:?}");
        // An unsourced number is refused, as in every record set.
        let bad = CAR_AGE.replacen("\"source\": \"estimate, measured in CM3: per role against approved photographs of older cars\",", "", 1);
        assert!(RecordSet::parse(&bad).is_err(), "the role vectors lean on their record's source");
        data();
    }

    #[test]
    fn car_wear_state_is_the_same_from_the_same_id() {
        let d = data();
        for id in [0u32, 1, 7, 4096, u32::MAX] {
            assert_eq!(CarState::from_id(id, &d), CarState::from_id(id, &d));
        }
        let a = CarState::from_id(10, &d);
        let b = CarState::from_id(11, &d);
        assert_ne!(a.seed, b.seed);
        assert_ne!((a.age_years, a.wash_phase), (b.age_years, b.wash_phase));
    }

    /// Over many ids, the model years come out in the table's shares, and the wash intervals
    /// and home washing in the survey's.
    #[test]
    fn car_wear_states_match_the_tables_over_many_ids() {
        let d = data();
        let n = 200_000u32;
        let mut years = vec![0u32; d.year_shares.len()];
        let mut washes = vec![0u32; d.wash_days.len()];
        let (mut home, mut age_sum) = (0u32, 0.0f64);
        for id in 0..n {
            let s = CarState::from_id(id.wrapping_mul(2_654_435_761), &d);
            years[(s.model_year - d.first_year) as usize] += 1;
            washes[d.wash_days.iter().position(|w| *w as f32 == s.wash_interval_days).unwrap()] += 1;
            home += u32::from(s.home_wash);
            age_sum += f64::from(s.age_years);
            let y = f64::from(s.model_year);
            assert!(f64::from(s.age_years) >= 0.0 && f64::from(s.age_years) <= d.snapshot_year - y + d.sale_before + 1e-4, "{s:?}");
        }
        let within = |got: u32, share: f64, what: &str| {
            let want = share * f64::from(n);
            let sd = (want * (1.0 - share)).sqrt().max(1.0);
            assert!((f64::from(got) - want).abs() < 5.0 * sd, "{what}: {got} against {want:.0}");
        };
        for (k, s) in d.year_shares.iter().enumerate() {
            within(years[k], *s, &format!("model year {}", d.first_year as usize + k));
        }
        for (k, s) in d.wash_shares.iter().enumerate() {
            within(washes[k], *s, &format!("wash every {} days", d.wash_days[k]));
        }
        within(home, d.home_share, "home washing");
        // The table's mean age: the year's age (snapshot - model year) plus the sale window's mean.
        let mean_table: f64 = d.year_shares.iter().enumerate().map(|(k, s)| s * (d.snapshot_year - f64::from(d.first_year) - k as f64)).sum();
        let mean = age_sum / f64::from(n);
        assert!((mean - mean_table).abs() < 0.6, "mean age {mean:.2} against the table's {mean_table:.2}");
        // Washes a year, against the survey's US mean of 13.6 among car-wash users.
        let per_year: f64 = d.wash_days.iter().zip(&d.wash_shares).map(|(t, s)| s * 365.0 / t).sum();
        assert!((per_year - 13.6).abs() / 13.6 < 0.2, "{per_year:.1} washes a year");
    }

    fn inputs(age: f64, since: f64) -> WearInputs {
        WearInputs {
            age_years: age,
            model_year: 2026 - age as u16,
            days_since_wash: since,
            wet_days_since_wash: 0.0,
            days_since_cleaning_rain: since,
            washes: age * 365.25 / 30.0,
            home_wash: false,
            mileage: 1.0,
            coat_draw: 0.5,
            paint: PaintClass::Other,
            wet: 0.0,
            seed: 42,
            scuffs: 0,
        }
    }

    /// Dirt grows with the days since the wash, and wear with age; a fresh wash on a new car
    /// shows nothing.
    #[test]
    fn car_wear_grows_with_days_and_years() {
        let d = data();
        let fresh = Wear::of(&inputs(0.0, 0.0), &d);
        assert_eq!((fresh.dust_top, fresh.film, fresh.spots, fresh.prints, fresh.swirls, fresh.chips, fresh.clearcoat), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
        let mut last = fresh;
        for since in [1.0, 7.0, 30.0, 90.0, 180.0, 365.0] {
            let w = Wear::of(&inputs(5.0, since), &d);
            assert!(w.dust_top >= last.dust_top && w.film >= last.film && w.prints >= last.prints && w.tyre_bloom >= last.tyre_bloom, "{since}: {w:?}");
            assert!(w.dust_side < w.dust_top, "sides gather less dust than tops");
            last = w;
        }
        let mut last = fresh;
        for age in [1.0, 3.0, 8.0, 15.0, 25.0, 40.0] {
            let w = Wear::of(&inputs(age, 30.0), &d);
            assert!(w.swirls >= last.swirls && w.chips >= last.chips && w.trim_fade >= last.trim_fade && w.lens_haze >= last.lens_haze && w.clearcoat >= last.clearcoat, "{age}: {w:?}");
            last = w;
        }
        // A cleaning rain takes the removable dust; the resistant share stays.
        let mut rained = inputs(5.0, 60.0);
        rained.days_since_cleaning_rain = 0.0;
        let (dry, after) = (Wear::of(&inputs(5.0, 60.0), &d), Wear::of(&rained, &d));
        assert!(after.dust_top < 0.3 * dry.dust_top && after.dust_top > 0.0, "{} after rain, {} before", after.dust_top, dry.dust_top);
        // Rain since the wash leaves spots and adds film.
        let mut wet = inputs(5.0, 60.0);
        wet.wet_days_since_wash = 6.0;
        let w = Wear::of(&wet, &d);
        assert!(w.spots > 0.8 && w.film > dry.film && w.film <= d.film_cover as f32);
    }

    /// Dark paint and the 1989-2004 era fail sooner; a modern light paint seldom does by 10 years.
    #[test]
    fn car_wear_clear_coat_fails_by_era_and_colour() {
        let d = data();
        let share_failed = |year: u16, paint: PaintClass, age: f64| {
            let n = 20_000;
            (0..n)
                .filter(|k| {
                    let mut i = inputs(age, 30.0);
                    i.model_year = year;
                    i.paint = paint;
                    i.coat_draw = (f64::from(*k) + 0.5) / f64::from(n);
                    Wear::of(&i, &d).clearcoat > 0.0
                })
                .count() as f64
                / f64::from(n)
        };
        let modern = share_failed(2015, PaintClass::Other, 10.0);
        let era = share_failed(1995, PaintClass::Other, 10.0);
        assert!((modern - 0.015).abs() < 0.002 && (era - 0.05).abs() < 0.003, "modern {modern}, era {era}");
        assert!(share_failed(1995, PaintClass::Dark, 15.0) > share_failed(1995, PaintClass::Other, 15.0));
        assert!(share_failed(1995, PaintClass::LightMetallic, 15.0) > share_failed(1995, PaintClass::Other, 15.0));
        assert_eq!(share_failed(2015, PaintClass::LightMetallic, 15.0), share_failed(2015, PaintClass::Other, 15.0), "the light-metallic factor is the era's");
        let dark = PaintClass::of([0.02, 0.02, 0.03], false, &d);
        let silver = PaintClass::of([0.55, 0.56, 0.58], true, &d);
        let white = PaintClass::of([0.8, 0.8, 0.8], false, &d);
        assert_eq!((dark, silver, white), (PaintClass::Dark, PaintClass::LightMetallic, PaintClass::Other));
    }

    /// Roles: the cabin takes nothing; glass, lenses and chrome take no clear-coat failure and
    /// do not trust the baked masks (CM8's dark recesses); lenses haze and tyres bloom.
    #[test]
    fn car_wear_roles_mask_each_tell() {
        let d = data();
        let (glass, tint, tyre, chrome, lens, interior, trim) = (1, 2, 3, 5, 6, 7, 9);
        for t in Tell::ALL {
            assert_eq!(d.role(t, interior), 0.0, "{t:?} inside the cabin");
            assert_eq!(d.role(t, SLOT_PAINT), if t == Tell::SunFade { 0.0 } else { 1.0 }, "{t:?} on paint");
            for s in 0..SLOTS {
                assert!((0.0..=1.0).contains(&d.role(t, s)));
            }
        }
        for s in [glass, tint, chrome, lens, tyre, trim] {
            assert_eq!(d.role(Tell::Clearcoat, s), 0.0, "slot {s} has no clear coat");
        }
        for s in [glass, tint, lens] {
            assert_eq!(d.role(Tell::Swirls, s), 0.0, "slot {s} is too hard for wash swirls");
        }
        for s in [glass, tint, chrome, lens, interior] {
            assert_eq!(d.mask_trust(s), 0.0, "slot {s} takes the projection only");
        }
        assert_eq!((d.role(Tell::SunFade, lens), d.role(Tell::SunFade, tyre), d.role(Tell::SunFade, trim)), (1.0, 1.0, 1.0));
        assert_eq!(d.mask_trust(SLOT_PAINT), 1.0);
    }

    /// The rain calendar: the same days for everyone, and San Francisco's normals over the years.
    #[test]
    fn car_wear_rain_follows_the_normals() {
        let d = data();
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(20_819), (2027, 1, 1));
        assert_eq!(civil(-1), (1969, 12, 31));
        let (mut wet, mut clean) = ([0u32; 12], [0u32; 12]);
        let years = 400;
        let start = 0i64;
        for day in start..start + years * 365 + years / 4 {
            let (w, c) = rain_on(day, &d);
            assert!(!c || w);
            let m = (civil(day).1 - 1) as usize;
            wet[m] += u32::from(w);
            clean[m] += u32::from(c);
        }
        for m in 0..12 {
            let (w, c) = (f64::from(wet[m]) / years as f64, f64::from(clean[m]) / years as f64);
            assert!((w - d.wet_days[m]).abs() < 0.6 && (c - d.cleaning_days[m]).abs() < 0.6, "month {}: {w:.2} wet, {c:.2} cleaning days", m + 1);
        }
        let cal = RainCalendar::new(20_800, &d);
        assert_eq!(cal.wet_days_within(0.0), 0);
        assert!(cal.wet_days_within(365.0) > 40 && cal.wet_days_within(365.0) < 110);
        let again = RainCalendar::new(20_800, &d);
        assert_eq!((cal.wet_days_within(200.0), cal.days_since_cleaning()), (again.wet_days_within(200.0), again.days_since_cleaning()));
    }

    #[test]
    fn car_wear_packs_into_sixteen_bytes() {
        let d = data();
        let s = CarState::from_id(123, &d);
        let cal = RainCalendar::new(20_800, &d);
        let mut w = Wear::of(&s.inputs(20_800, &cal, 0.25, PaintClass::Other), &d);
        w.dings = 3;
        w.scuffs = 15;
        let back = Wear::unpack(w.pack(s.seed));
        for (a, b) in [(w.dust_top, back.dust_top), (w.film, back.film), (w.spots, back.spots), (w.swirls, back.swirls), (w.chips, back.chips), (w.lens_haze, back.lens_haze), (w.wet, back.wet)] {
            assert!((a - b).abs() <= 0.5 / 255.0 + 1e-6, "{a} {b}");
        }
        assert_eq!((back.dings, back.scuffs), (3, 15));
        assert_eq!(w.pack(s.seed)[3] & 0xffff, (s.seed & 0xffff) as u32);
        // CM11's marks add to the drawn scuffs.
        let mut hit = s;
        hit.scuffs = 2;
        let i = hit.inputs(20_800, &cal, 0.0, PaintClass::Other);
        assert_eq!(Wear::of(&i, &d).scuffs, (Wear::of(&s.inputs(20_800, &cal, 0.0, PaintClass::Other), &d).scuffs + 2).min(15));
    }

    /// A live setting makes marks more, never so many that their blurred copies fill the paint; at 1
    /// every level is as it was.
    #[test]
    fn car_wear_live_marks_stay_marks() {
        let mut w = Wear { chips: 0.5, spots: 0.4, ..Wear::default() };
        assert_eq!(w.times(1.0, 1.0), w);
        let most = w.times(3.0, 3.0);
        assert_eq!((most.chips, most.spots), (MARKS_MOST, MARKS_MOST));
        assert_eq!(w.times(0.0, 0.0).chips, 0.0);
        w.chips = 0.97; // the car's own miles
        assert_eq!((w.times(1.0, 1.0).chips, w.times(1.0, 3.0).chips), (0.97, 0.97));
    }

    /// The textures' pin, and registration: absent is drawn without them; present must be the
    /// pinned 4096 x 4096 RGBA files; a planted wrong file is refused.
    #[test]
    fn car_wear_textures_register_or_refuse() {
        let t = WearTextures::compiled().unwrap();
        assert_eq!(t.size, 4096);
        assert_eq!((t.files.scan.path.as_str(), t.files.marks.path.as_str()), ("wear/wear-scan.png", "wear/wear-marks.png"));
        let scratch = std::env::temp_dir().join(format!("eo-wear-textures-{}", std::process::id()));
        std::fs::create_dir_all(scratch.join("wear")).unwrap();
        assert_eq!(t.verify(Some(&scratch)).unwrap(), TextureState::NotFetched);
        assert_eq!(t.verify(None).unwrap(), TextureState::NotFetched);
        std::fs::write(scratch.join("wear/wear-scan.png"), b"not the texture").unwrap();
        assert!(t.verify(Some(&scratch)).unwrap_err().to_string().contains("only one"));
        std::fs::write(scratch.join("wear/wear-marks.png"), b"not the texture").unwrap();
        assert!(t.verify(Some(&scratch)).is_err());
        std::fs::remove_dir_all(&scratch).ok();
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        match WearTextures::root(&repo) {
            Some(r) if r.join(&t.files.scan.path).is_file() => assert_eq!(t.verify(Some(&r)).unwrap(), TextureState::Present),
            r => eprintln!("wear textures are not fetched into {r:?}; skipped"),
        }
    }

    /// The preview's levels (Blender, cm3/tools): set `EO_WEAR_PREVIEW_OUT` to a file to write
    /// them. Ages 0, 3, 8, 15 years by 1, 30, 180 days since a wash, dry, with a rain-wet week
    /// in the 180-day column, for a modern car and an era car.
    #[test]
    #[ignore = "writes the preview's levels when EO_WEAR_PREVIEW_OUT is set"]
    fn car_wear_preview_levels() {
        let Some(out) = std::env::var_os("EO_WEAR_PREVIEW_OUT") else { return };
        let d = data();
        let mut rows = vec![];
        for age in [0.0, 3.0, 8.0, 15.0] {
            for since in [1.0f64, 30.0, 180.0] {
                // Monthly washes; two wet days a month since the wash; the last cleaning rain at most 20 days ago.
                let mut i = inputs(age, since);
                i.wet_days_since_wash = (since / 30.0 * 2.0).round();
                i.days_since_cleaning_rain = since.min(20.0);
                i.coat_draw = 0.02;
                let w = Wear::of(&i, &d);
                rows.push(serde_json::json!({"age": age, "days": since, "wear": {
                    "dust_top": w.dust_top, "dust_side": w.dust_side, "film": w.film, "spots": w.spots, "prints": w.prints,
                    "swirls": w.swirls, "chips": w.chips, "dings": w.dings, "scuffs": w.scuffs, "clearcoat": w.clearcoat,
                    "trim_fade": w.trim_fade, "lens_haze": w.lens_haze, "tyre_bloom": w.tyre_bloom}}));
            }
        }
        std::fs::write(out, serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    }
}
