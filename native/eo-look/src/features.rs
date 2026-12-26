//! The daylight, ambient, sky and cloud work's kill switches, read from the
//! command line (eo-app passes them through): each restores the output
//! before its feature, and `--no-gg2-daylight` restores all of them at once.

use std::sync::OnceLock;

/// Which of the daylight work's features are on (all by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DaylightFeatures {
    /// The sky light's ground is the land cover's albedo round the eye
    /// (`phys::ground_albedo_at`), not the city's everywhere. `--no-ground-albedo`.
    pub ground_albedo: bool,
    /// A shot's `day_of_year` places the sun on the photograph's date. `--no-photo-date`.
    pub photo_date: bool,
    /// A clear day's sky is cloudless, cirrus or fair cumulus by the day's
    /// draw (eo-sky `clouds::sky_state`). `--no-clear-sky-state`.
    pub clear_sky_state: bool,
    /// A cirrus day's high deck is fibrous ice cloud at cirrus height. `--no-cirrus`.
    pub cirrus: bool,
    /// The volumetric cloudscape's cumulus cover takes the day's sky state as the
    /// low deck does (eo-sky `clouds::volumetric_decks`): a cloudless or cirrus
    /// day leaves it as little cumulus as it leaves the low deck.
    /// `--no-vol-sky-state` (the weather's cover whatever the day's sky).
    pub vol_sky_state: bool,
    /// The clear day's aerosol is San Francisco's measured column (eo-sky
    /// `frame::CLEAR_DAY_AOD_550`, 0.087 at 550 nm) instead of the clean
    /// coastal medium's 0.048. `--no-measured-aerosol`.
    pub measured_aerosol: bool,
    /// The camera's white balance (`--white-balance`) takes a high sun's warmth
    /// out as a camera's daylight balance does (eo-render `cine_post::wb_warm_degree`):
    /// sunlit grey reads neutral at noon, a golden hour keeps its warmth.
    /// `--no-wb-high-sun`.
    pub wb_high_sun: bool,
}

impl DaylightFeatures {
    pub const ALL: Self = Self { ground_albedo: true, photo_date: true, clear_sky_state: true, cirrus: true, vol_sky_state: true, measured_aerosol: true, wb_high_sun: true };
    pub const NONE: Self = Self { ground_albedo: false, photo_date: false, clear_sky_state: false, cirrus: false, vol_sky_state: false, measured_aerosol: false, wb_high_sun: false };

    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-gg2-daylight") {
            return Self::NONE;
        }
        Self {
            ground_albedo: !has("--no-ground-albedo"),
            photo_date: !has("--no-photo-date"),
            clear_sky_state: !has("--no-clear-sky-state"),
            cirrus: !has("--no-cirrus"),
            vol_sky_state: !has("--no-vol-sky-state"),
            measured_aerosol: !has("--no-measured-aerosol"),
            wb_high_sun: !has("--no-wb-high-sun"),
        }
    }
}

static FEATURES: OnceLock<DaylightFeatures> = OnceLock::new();

/// The process's features (from `std::env::args` on first use).
pub fn daylight() -> DaylightFeatures {
    *FEATURES.get_or_init(|| DaylightFeatures::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// Pin the features before anything reads them (a test, a tool); false when
/// the process already reads others.
pub fn pin_daylight(f: DaylightFeatures) -> bool {
    *FEATURES.get_or_init(|| f) == f
}

/// The switches `daylight` reads (eo-app accepts them).
pub const SWITCHES: &[&str] = &["--no-gg2-daylight", "--no-ground-albedo", "--no-photo-date", "--no-clear-sky-state", "--no-cirrus", "--no-vol-sky-state", "--no-measured-aerosol", "--no-wb-high-sun"];

/// (`--sky-fit`, off by default; `--no-sky-fit` the tables before) The clear
/// sky's luminance distribution is held inside the CIE clear skies' span
/// (`atmosphere::cie_clear_fit_gain`), on the CPU's daylight and the GPU's sky
/// tables alike. The last of the two on the command line wins.
pub const SKY_FIT_SWITCHES: &[&str] = &["--sky-fit", "--no-sky-fit"];

/// `--sky-fit` from a command line (off unless asked; the last of the pair wins).
pub fn sky_fit_from_args(args: &[String]) -> bool {
    args.iter().rev().find(|a| SKY_FIT_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == "--sky-fit")
}

static SKY_FIT: OnceLock<bool> = OnceLock::new();

/// The process's `--sky-fit` (from `std::env::args` on first use).
pub fn sky_fit() -> bool {
    *SKY_FIT.get_or_init(|| sky_fit_from_args(&std::env::args().collect::<Vec<_>>()))
}

/// (`--overcast-sky-light`, off by default; `--no-overcast-sky-light` the frame before) Under
/// cloud by day the physical daylight gives way to the browser rig's hemisphere, ambient and
/// rim lights, whose colours are not the sky's (the hemisphere's sky colour has blue over
/// green 3). With the switch they keep their brightness and take the colour of the sky the
/// frame draws (eo-sky `frame::apply_overcast_sky_light`). The last of the two on the
/// command line wins.
pub const OVERCAST_SKY_LIGHT_SWITCHES: &[&str] = &["--overcast-sky-light", "--no-overcast-sky-light"];

/// `--overcast-sky-light` from a command line (off unless asked; the last of the pair wins).
pub fn overcast_sky_light_from_args(args: &[String]) -> bool {
    args.iter().rev().find(|a| OVERCAST_SKY_LIGHT_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == "--overcast-sky-light")
}

static OVERCAST_SKY_LIGHT: OnceLock<bool> = OnceLock::new();

/// The process's `--overcast-sky-light` (from `std::env::args` on first use).
pub fn overcast_sky_light() -> bool {
    *OVERCAST_SKY_LIGHT.get_or_init(|| overcast_sky_light_from_args(&std::env::args().collect::<Vec<_>>()))
}

/// (`--overcast-measured`, off by default; `--no-overcast-measured` the frame before) A dry
/// daytime overcast sky is drawn at the luminance the deck and the meter give it, without
/// the photographic look's display lift of the sky pixels (sky_resolve.wgsl `rs_photo_sky`:
/// x 1.38 at the horizon to x 1.58 overhead, a target of sRGB 228-244, not a measurement).
/// Measured against the CIE standard overcast sky over a horizontal surface of known
/// albedo (rounds/r2/sky). The last of the two on the command line wins.
pub const OVERCAST_MEASURED_SWITCHES: &[&str] = &["--overcast-measured", "--no-overcast-measured"];

/// `--overcast-measured` from a command line (off unless asked; the last of the pair wins).
pub fn overcast_measured_from_args(args: &[String]) -> bool {
    args.iter().rev().find(|a| OVERCAST_MEASURED_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == "--overcast-measured")
}

static OVERCAST_MEASURED: OnceLock<bool> = OnceLock::new();

/// The process's `--overcast-measured` (from `std::env::args` on first use).
pub fn overcast_measured() -> bool {
    *OVERCAST_MEASURED.get_or_init(|| overcast_measured_from_args(&std::env::args().collect::<Vec<_>>()))
}

/// (`--deck-law`, off by default; `--no-deck-law` the frame before) A dry continuous cloud deck
/// seen from under it is drawn from its optical depth: the CIE standard overcast sky's
/// distribution (CIE S 011/E:2003 type 1) over the zenith luminance whose horizontal illuminance
/// is the sky light the ground gets, each cell by its two-stream diffuse transmittance (the
/// deck's optical depth from measured coastal stratus). The march's own light came out flat from
/// 25 to 80 deg where the standard rises 1.6 x (rounds/r2/sky). The last of the two wins.
pub const DECK_LAW_SWITCHES: &[&str] = &["--deck-law", "--no-deck-law"];

/// `--deck-law` from a command line (off unless asked; the last of the pair wins).
pub fn deck_law_from_args(args: &[String]) -> bool {
    args.iter().rev().find(|a| DECK_LAW_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == "--deck-law")
}

static DECK_LAW: OnceLock<bool> = OnceLock::new();

/// The process's `--deck-law` (from `std::env::args` on first use).
pub fn deck_law() -> bool {
    *DECK_LAW.get_or_init(|| deck_law_from_args(&std::env::args().collect::<Vec<_>>()))
}

/// (`--spectral-air`, off by default; `--no-spectral-air` the frame before) The clear air's
/// aerial perspective is drawn per wavelength: Koschmieder's law in each colour channel,
/// L = L_far (1 - exp(-tau(lambda))) laid over the scene x exp(-tau(lambda)) (the
/// dichromatic atmospheric scattering model, Narasimhan & Nayar 2003), with tau from the
/// atmosphere tables' own Rayleigh coefficients and the measured aerosol column's Angstrom law
/// (`atmosphere::RAYLEIGH_SEA_LEVEL`, `Atmosphere::aerosol_spectral`). Before it, one
/// luminance transmittance laid the horizon sky's colour over every distance, so the haze
/// on a hill 2 km off had the white of the horizon at 40 km. The last of the two wins.
pub const SPECTRAL_AIR_SWITCHES: &[&str] = &["--spectral-air", "--no-spectral-air"];

/// `--spectral-air` from a command line (off unless asked; the last of the pair wins).
pub fn spectral_air_from_args(args: &[String]) -> bool {
    args.iter().rev().find(|a| SPECTRAL_AIR_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == "--spectral-air")
}

static SPECTRAL_AIR: OnceLock<bool> = OnceLock::new();

/// The process's `--spectral-air` (from `std::env::args` on first use).
pub fn spectral_air() -> bool {
    *SPECTRAL_AIR.get_or_init(|| spectral_air_from_args(&std::env::args().collect::<Vec<_>>()))
}

/// The colour and camera track's switch names (the roll-up first, then the
/// kill switches); eo-app accepts them. `--no-gg3` (every round-3 track's
/// roll-up) turns the colour track off too.
pub const GG3_SWITCHES: &[&str] = &["--no-gg3-colour", "--no-sun-spectrum2", "--no-sky-calibration", "--no-camera-style", "--no-meter-highlights", "--no-haze-visibility"];

/// Which of the colour and camera track's features are on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourFeatures {
    /// The direct sun's colour from its spectrum through the air
    /// (`spectral::beam_srgb`), not the three channels. `--no-sun-spectrum2`.
    pub sun_spectrum2: bool,
    /// The scene meter drops its highlight hold (eo-sky
    /// `night::scene_meter_factor`): it puts the frame's mean luminance at
    /// the meter's grey, K = 12.5 (ISO 2720 gives K, the calibration
    /// constant; averaging the whole frame is the averaging meter type, a
    /// choice the standard does not prescribe). `--no-meter-highlights`
    /// keeps the hold. The centre weighting goes too only once T1's
    /// scene_meter.rs writes the meter uniform's `grey.y` from
    /// `night::meter_averaging()` (a hand-off); until then this switch
    /// changes the hold alone. Measured on the acceptance views: the hold
    /// never bound by day, so on and off match within the noise floor.
    pub meter_highlights: bool,
}

impl ColourFeatures {
    pub const ALL: Self = Self { sun_spectrum2: true, meter_highlights: true };
    pub const NONE: Self = Self { sun_spectrum2: false, meter_highlights: false };

    /// From the command line.
    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-gg3-colour") || has("--no-gg3") {
            return Self::NONE;
        }
        Self { sun_spectrum2: !has("--no-sun-spectrum2"), meter_highlights: !has("--no-meter-highlights") }
    }
}

static COLOUR: OnceLock<ColourFeatures> = OnceLock::new();

/// The process's colour features (from `std::env::args` on first use).
pub fn colour() -> ColourFeatures {
    *COLOUR.get_or_init(|| ColourFeatures::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// Pin the colour features before anything reads them (a test, a tool).
pub fn pin_colour(f: ColourFeatures) -> bool {
    *COLOUR.get_or_init(|| f) == f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_roll_up_switch_turns_every_feature_off() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(DaylightFeatures::from_args(&a(&["eo-app"])), DaylightFeatures::ALL);
        assert_eq!(DaylightFeatures::from_args(&a(&["eo-app", "--no-gg2-daylight"])), DaylightFeatures::NONE);
        let f = DaylightFeatures::from_args(&a(&["eo-app", "--no-cirrus"]));
        assert!(!f.cirrus && f.ground_albedo && f.clear_sky_state);
    }

    #[test]
    fn the_colour_roll_ups_turn_every_colour_feature_off() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(ColourFeatures::from_args(&a(&["eo-app"])), ColourFeatures::ALL);
        assert_eq!(ColourFeatures::from_args(&a(&["eo-app", "--no-gg3-colour"])), ColourFeatures::NONE);
        assert_eq!(ColourFeatures::from_args(&a(&["eo-app", "--no-gg3"])), ColourFeatures::NONE);
        let f = ColourFeatures::from_args(&a(&["eo-app", "--no-sun-spectrum2"]));
        assert!(!f.sun_spectrum2 && f.meter_highlights);
        // the registry holds kill switches only
        for s in GG3_SWITCHES {
            assert!(s.starts_with("--no-"), "{s}");
        }
    }
}

#[cfg(test)]
mod sky_fit_switch_tests {
    use super::*;

    #[test]
    fn the_sky_fit_is_off_unless_asked_and_the_last_switch_wins() {
        let v = |a: &[&str]| sky_fit_from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!v(&["eo-app", "--play-look"]));
        assert!(v(&["eo-app", "--play-look", "--sky-fit"]));
        assert!(!v(&["eo-app", "--sky-fit", "--no-sky-fit"]));
        assert!(v(&["eo-app", "--no-sky-fit", "--sky-fit"]));
    }

    #[test]
    fn overcast_measured_is_off_unless_asked_and_the_last_switch_wins() {
        let v = |a: &[&str]| overcast_measured_from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!v(&["eo-app", "--play-look"]));
        assert!(v(&["eo-app", "--play-look", "--overcast-measured"]));
        assert!(!v(&["eo-app", "--overcast-measured", "--no-overcast-measured"]));
        assert!(v(&["eo-app", "--no-overcast-measured", "--overcast-measured"]));
    }

    #[test]
    fn deck_law_is_off_unless_asked_and_the_last_switch_wins() {
        let v = |a: &[&str]| deck_law_from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!v(&["eo-app", "--play-look"]));
        assert!(v(&["eo-app", "--play-look", "--deck-law"]));
        assert!(!v(&["eo-app", "--deck-law", "--no-deck-law"]));
        assert!(v(&["eo-app", "--no-deck-law", "--deck-law"]));
    }

    #[test]
    fn spectral_air_is_off_unless_asked_and_the_last_switch_wins() {
        let v = |a: &[&str]| spectral_air_from_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!v(&["eo-app", "--play-look"]));
        assert!(v(&["eo-app", "--play-look", "--spectral-air"]));
        assert!(!v(&["eo-app", "--spectral-air", "--no-spectral-air"]));
        assert!(v(&["eo-app", "--no-spectral-air", "--spectral-air"]));
    }
}
