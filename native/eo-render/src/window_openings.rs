//! (`--open-windows`, `--insect-screens`, both off by default) Some windows stand open, by how each
//! kind opens, and many homes have insect screens. Both change what a `--real-windows` pane passes and
//! mirrors (window_openings.wgsl), so without `--real-windows` neither does anything.
//!
//! How many stand open follows the outdoor temperature, the hour and the building's use. Once a
//! frame this works out those shares for the place, the day and the hour (`Look.lx`, `LX_OPENINGS`);
//! the shader compares them with a draw that belongs to the window and the day.
//!
//! Homes: Rijal, Humphreys and Nicol 2018, "Development of a window opening algorithm based on
//! adaptive thermal comfort to predict occupant behavior in Japanese dwellings", Japan Architectural
//! Review 1(3):310, equation 11 (25,212 records, 120 dwellings, 4 years): logit p = 0.241 To - 5.6.
//! Offices: Nicol 2001, UK surveys of naturally ventilated offices, logit p = -3.73 + 0.118 To, as
//! reprinted in table 2-9 of "Occupant window opening behaviour" (Sheffield, etheses 8187).

use eo_data::planet::LocalFrame;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switches, each with the form that takes it out again.
pub const OPEN_SWITCHES: [&str; 2] = ["--open-windows", "--no-open-windows"];
pub const SCREEN_SWITCHES: [&str; 2] = ["--insect-screens", "--no-insect-screens"];

/// `Look.lx` rows: (homes' share open, offices', the day, 0), (homes with screens, share of windows
/// that open into the room, 0, 0).
pub const ROWS: usize = 2;
pub type Rows = [[f32; 4]; ROWS];

/// Whether `args` turn `switch` on (neither form: off; the last of the two wins).
fn asked(args: &[String], switch: [&str; 2]) -> bool {
    args.iter().rev().find(|a| switch.contains(&a.as_str())).is_some_and(|a| a == switch[0])
}

fn asked_at_start() -> [bool; 2] {
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        [asked(&args, OPEN_SWITCHES), asked(&args, SCREEN_SWITCHES)]
    })
}

/// `--open-windows`, or a live A/B job's `open_windows` (lab.rs), with the real glass it needs.
pub fn open_windows() -> bool {
    crate::lab::toggle_bool("open_windows", asked_at_start()[0]) && crate::rooms::real_windows()
}

/// `--insect-screens`, or a live A/B job's `insect_screens`, with the real glass it needs.
pub fn insect_screens() -> bool {
    crate::lab::toggle_bool("insect_screens", asked_at_start()[1]) && crate::rooms::real_windows()
}

pub fn on() -> bool {
    open_windows() || insect_screens()
}

/// The constants window_openings.wgsl reads. With both switches out its calls are compiled out.
pub fn wgsl_constants() -> String {
    let (open, screens) = (open_windows(), insect_screens());
    format!(
        "const WO_ON: bool = {};\nconst WO_OPEN: bool = {open};\nconst WO_SCREENS: bool = {screens};\nconst WO_ROW: u32 = {}u;\n",
        open || screens,
        crate::look::LX_OPENINGS
    )
}

/// Mean daily high and low of each month, degrees C: NOAA climate normals 1991-2020, San Francisco
/// Downtown (USW00023272).
const SAN_FRANCISCO: [[f64; 2]; 12] = [
    [14.3, 8.1],
    [15.8, 8.8],
    [16.7, 9.4],
    [17.2, 9.8],
    [17.8, 10.8],
    [19.2, 11.7],
    [19.1, 12.4],
    [19.9, 13.1],
    [21.2, 13.1],
    [21.0, 12.4],
    [17.6, 10.4],
    [14.4, 8.3],
];

/// Where the eye stands: degrees north and east, or none for San Francisco's own map.
type Place = Option<[f64; 2]>;

/// The usual high and low of a day of the year.
fn day_range(at: Place, day: f64) -> [f64; 2] {
    let Some([lat, _]) = at else {
        // between the middles of the months
        let m = (day - 1.0).rem_euclid(365.0) / 365.0 * 12.0 - 0.5;
        let (a, b) = (m.floor().rem_euclid(12.0) as usize, (m.floor() + 1.0).rem_euclid(12.0) as usize);
        return [0, 1].map(|k| SAN_FRANCISCO[a][k] + (SAN_FRANCISCO[b][k] - SAN_FRANCISCO[a][k]) * (m - m.floor()));
    };
    // estimate: no table of the world's climate is in the engine. The year's mean falls with latitude
    // from 27.5 C at the equator (Singapore 27.5, Cairo 22, Tokyo 16, Berlin 10, Helsinki 6.5: within
    // about 3 K), the summer stands 0.2 K a degree of latitude over it, warmest in late July or, south
    // of the equator, late January, and the day swings 4.5 K about its mean.
    let year = 27.5 - 27.4 * lat.to_radians().sin().powi(2);
    let mean = year + 0.2 * lat * ((day - 205.0) / 365.0 * std::f64::consts::TAU).cos();
    [mean + 4.5, mean - 4.5]
}

/// The outdoor air, degrees C, on a usual day: coldest at 6, warmest at 15 o'clock.
/// estimate: half a cosine up and half a cosine down.
pub fn outdoor_c(at: Place, day: f64, hour: f64) -> f64 {
    let [high, low] = day_range(at, day);
    let since = (hour - 6.0).rem_euclid(24.0);
    let phase = if since < 9.0 { since / 9.0 } else { 1.0 - (since - 9.0) / 15.0 };
    low + (high - low) * (0.5 - 0.5 * (phase * std::f64::consts::PI).cos())
}

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The share of homes' openable windows that stand open. The survey says how likely a room has a
/// window open; Californian homes open fewer: on a summer day about a quarter have the kitchen's open
/// at any one hour (LBNL-59620, table I-1), where the survey gives 0.66 at 26 C. So 0.4 of it.
pub fn homes_open(outdoor_c: f64) -> f64 {
    0.4 * logistic(0.241 * outdoor_c - 5.6)
}

/// The share of offices' openable-looking windows that stand open at `hour`.
/// estimate: half of them can be opened at all, and after hours one in ten is forgotten open.
pub fn offices_open(outdoor_c: f64, hour: f64) -> f64 {
    let ramp = |from: f64, to: f64| ((hour - from) / (to - from)).clamp(0.0, 1.0);
    let staffed = ramp(7.5, 9.0) * (1.0 - ramp(17.0, 19.0));
    0.5 * logistic(0.118 * outdoor_c - 3.73) * (0.1 + 0.9 * staffed)
}

/// The share of homes with insect screens. estimate: no survey of them was found. Screens come with
/// most American windows, but where summers are too cool for insects (San Francisco's warmest month
/// averages 17 C) old sashes mostly go without; where nights stay warm nearly every home has them.
fn screened(at: Place) -> f64 {
    let warmest = (0..12).map(|m| day_range(at, 15.0 + 30.4 * f64::from(m))).map(|[h, l]| 0.5 * (h + l)).fold(f64::MIN, f64::max);
    let west_europe = at.is_some() && opens_inward(at) > 0.5;
    let k = ((warmest - 17.0) / 7.0).clamp(0.0, 1.0);
    (0.3 + 0.5 * k) * if west_europe { 0.3 } else { 1.0 }
}

/// The share of windows that open into the room. Continental Europe's tilt and turn or open inward;
/// the Americas, Britain, Ireland, Japan and most places the last two built up slide or swing out.
/// estimate: the outline of the continent, not a survey of its windows.
fn opens_inward(at: Place) -> f64 {
    let Some([lat, lon]) = at else { return 0.0 };
    let isles = (49.9..61.0).contains(&lat) && (-11.0..1.8).contains(&lon);
    let continent = (35.5..72.0).contains(&lat) && (-10.0..60.0).contains(&lon);
    if continent && !isles { 0.95 } else { 0.0 }
}

pub fn rows(at: Place, day: f64, hour: f64) -> Rows {
    let t = outdoor_c(at, day, hour);
    [
        [homes_open(t) as f32, offices_open(t, hour) as f32, day.floor() as f32, 0.0],
        [screened(at) as f32, opens_inward(at) as f32, 0.0, 0.0],
    ]
}

/// The region the eye stands in (degrees as bits; not a number: San Francisco's own map).
static PLACE: [AtomicU64; 2] = [const { AtomicU64::new(f64::NAN.to_bits()) }; 2];

/// Said once a frame, before the look's uniforms are written.
pub(crate) fn stand_at(frame: Option<&LocalFrame>) {
    let at = frame.and_then(|f| f.world([0.0; 3]).geodetic()).map_or([f64::NAN; 2], |p| [p.lat(), p.lon()]);
    PLACE.iter().zip(at).for_each(|(to, x)| to.store(x.to_bits(), Ordering::Relaxed));
}

/// This frame's rows, at the sun model's day.
pub fn rows_now(hour: f64) -> Rows {
    let at = [0, 1].map(|k: usize| f64::from_bits(PLACE[k].load(Ordering::Relaxed)));
    rows((!at[0].is_nan()).then_some(at), eo_look::sun::day_of_year(), hour)
}

#[cfg(test)]
#[path = "window_openings_tests.rs"]
mod tests;
