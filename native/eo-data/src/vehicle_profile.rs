//! One file a car (`data/vehicle-profiles/<body>.json`): what its model cannot say. The rest
//! (seats, wheel, hinges, mirrors, lamps) is read from the model's nodes (eo-agents
//! vehicle_rig.rs). Files are read live (a change shows within [`RECHECK`]); a binary run
//! away from its checkout, or with `--no-live-data`, keeps the copies built into it.
//!
//! Space: the body's own, metres. +x left (the driver's side), +y up, +z nose, ground y = 0.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

include!(concat!(env!("OUT_DIR"), "/vehicle_profiles.rs"));

/// The folder, under `native/`.
pub const DIR: &str = "eo-data/data/vehicle-profiles";
pub const SCHEMA: &str = "eo-vehicle-profile/1";
/// How often the folder is looked at again.
pub const RECHECK: Duration = Duration::from_millis(500);

pub type Point = [f32; 3];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Sedan,
    Wagon,
    Van,
    Suv,
    Pickup,
    Bus,
    Patrol,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Abilities {
    pub interior: bool,
    pub enter: bool,
    pub carjack: bool,
    pub seats: u8,
}

impl Default for Abilities {
    fn default() -> Self {
        Self { interior: true, enter: true, carjack: true, seats: 5 }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Driving {
    /// The record of eo-player data/vehicles.json the car drives by.
    pub record: String,
    pub sound_set: Option<String>,
    pub crash_class: Option<String>,
    pub payload_kg: Option<u16>,
    /// Fuel tank, litres (HUD's gauge; unset: its default for the kind).
    pub tank_l: Option<f32>,
    /// Length, width, height.
    pub size_m: Option<[f64; 3]>,
    /// Tyre radius, front and rear axle z, front and rear track.
    pub wheels_m: Option<[f64; 5]>,
    pub clearance_m: Option<f64>,
    /// A car's own numbers over `record`'s, by the record's names (`curb_lb`, `power_hp`,
    /// `gears`, `brake_mps2`, `spring`, ...): a new car needs no record and no code.
    pub params: BTreeMap<String, crate::material_record::Value>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Pedals {
    pub throttle: Option<Point>,
    pub brake: Option<Point>,
    pub clutch: Option<Point>,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Screen {
    pub center: Point,
    /// Half width and half height.
    pub half: [f32; 2],
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Points {
    pub eye: Option<Point>,
    pub shifter: Option<Point>,
    pub pedals: Option<Pedals>,
    /// Where the hands sit on the rim as clock hours: right hand, left hand.
    pub grip_clock: Option<[f32; 2]>,
    pub seats: BTreeMap<String, Point>,
    pub screen: Option<Screen>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpeningKind {
    Door,
    Slide,
    Trunk,
    Bonnet,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct OpeningSpec {
    pub kind: Option<OpeningKind>,
    /// The opening's size; its sign follows the model's.
    pub angle_deg: Option<f32>,
    pub axis: Option<Point>,
    pub slide_m: Option<Point>,
    pub handle: Option<Point>,
    pub inner_handle: Option<Point>,
    pub sill: Option<Point>,
    pub seat: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Looks {
    /// `private` or `fleet` (how often it is washed).
    pub wear: Option<String>,
    /// `parcel` or `taxi`.
    pub livery: Option<String>,
    /// A pickup's bed starts this far behind the driver's seat.
    pub bed_behind_cab_m: Option<f32>,
}

/// How often the car is met in the streets. With `--newest-cars` only the cars that say so here
/// drive and park (`StreetFleet`).
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Street {
    /// Its share of the traffic of each kind (`sedan`, `taxi`, `truck`, `bus`, `police`).
    pub traffic: BTreeMap<String, u8>,
    /// Its share of the parked cars in each of the kerbs' four street classes (eo-props `class_band`).
    pub kerb: Option<[f64; 4]>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: String,
    pub body: String,
    #[serde(rename = "type")]
    pub kind: Kind,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub abilities: Abilities,
    #[serde(default)]
    pub driving: Driving,
    #[serde(default)]
    pub points: Points,
    #[serde(default)]
    pub openings: BTreeMap<String, OpeningSpec>,
    #[serde(default)]
    pub looks: Looks,
    #[serde(default)]
    pub street: Street,
}

impl Profile {
    /// One file's text; `body` is its name without `.json`.
    pub fn parse(body: &str, text: &str) -> Result<Self> {
        let p: Self = serde_json::from_str(text).with_context(|| format!("vehicle profile {body}"))?;
        ensure!(p.schema == SCHEMA, "vehicle profile {body}: schema is {:?}, not {SCHEMA:?}", p.schema);
        ensure!(p.body == body, "vehicle profile {body}: it names itself {:?}", p.body);
        ensure!(!p.driving.record.is_empty(), "vehicle profile {body}: no driving.record");
        Ok(p)
    }
}

pub type Profiles = BTreeMap<String, Arc<Profile>>;

/// The cars that make up the streets' traffic and kerbs, by their profiles' `street` shares.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreetFleet {
    /// By traffic kind: each body named as often as its share.
    pub traffic: BTreeMap<String, Vec<String>>,
    pub kerb: BTreeMap<String, [f64; 4]>,
}

impl StreetFleet {
    pub fn of(profiles: &Profiles) -> Self {
        let mut fleet = Self::default();
        for (body, p) in profiles {
            for (kind, share) in &p.street.traffic {
                fleet.traffic.entry(kind.clone()).or_default().extend((0..*share).map(|_| body.clone()));
            }
            if let Some(kerb) = p.street.kerb {
                fleet.kerb.insert(body.clone(), kerb);
            }
        }
        fleet
    }

    /// Whether `body` is met in the streets at all.
    pub fn has(&self, body: &str) -> bool {
        self.kerb.contains_key(body) || self.traffic.values().flatten().any(|b| b == body)
    }
}

/// (`--newest-cars`) The streets' fleet as read once at the first call; None with the switch off:
/// every body of the catalogue as before.
pub fn street_fleet() -> Option<&'static StreetFleet> {
    static FLEET: OnceLock<StreetFleet> = OnceLock::new();
    crate::drive_next::on("newest-cars").then(|| FLEET.get_or_init(|| StreetFleet::of(&refreshed().0)))
}

struct State {
    profiles: Arc<Profiles>,
    revision: u64,
    checked: Option<Instant>,
    stamp: Stamp,
}

fn state() -> &'static Mutex<State> {
    static S: OnceLock<Mutex<State>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(State { profiles: Arc::new(built_in()), revision: 0, checked: None, stamp: Vec::new() }))
}

fn built_in() -> Profiles {
    BUILTIN.iter().filter_map(|(file, text)| {
        let body = file.strip_suffix(".json")?;
        let p = Profile::parse(body, text).inspect_err(|e| eprintln!("data: {e:#}")).ok()?;
        Some((body.to_owned(), Arc::new(p)))
    }).collect()
}

fn dir() -> PathBuf {
    crate::native_dir().join(DIR)
}

/// The files of the folders and when they were written.
type Stamp = Vec<(PathBuf, SystemTime, u64)>;

fn stamp(dirs: &[PathBuf]) -> Stamp {
    dirs.iter().flat_map(|dir| {
        let mut files: Stamp = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| {
            let e = e.ok()?;
            let file = e.path();
            file.extension().filter(|x| *x == "json")?;
            let m = e.metadata().ok()?;
            Some((file, m.modified().ok()?, m.len()))
        }).collect();
        files.sort();
        files
    }).collect()
}

/// The files read over `base` (a later folder's car stands over an earlier one of its name): one
/// that cannot be read or parsed keeps the profile `last` had.
fn read(stamp: &Stamp, base: Profiles, last: &Profiles) -> Profiles {
    stamp.iter().fold(base, |mut all, (file, ..)| {
        let body = file.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_owned();
        let p = std::fs::read_to_string(file).with_context(|| file.display().to_string()).and_then(|t| Profile::parse(&body, &t));
        match p {
            Ok(p) => {
                all.insert(body, Arc::new(p));
            }
            Err(e) => {
                eprintln!("data: {e:#}; the profile it had stands");
                if let Some(p) = last.get(&body) {
                    all.insert(body, p.clone());
                }
            }
        }
        all
    })
}

/// Folders of profiles beside the game's own.
static EXTRA: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Read the profiles of `dir` too: a car added by its file alone, without a build.
pub fn add_dir(dir: PathBuf) {
    EXTRA.lock().unwrap_or_else(|e| e.into_inner()).push(dir);
    state().lock().unwrap_or_else(|e| e.into_inner()).checked = None;
}

fn refreshed() -> (Arc<Profiles>, u64) {
    let extra = EXTRA.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let live = crate::tables::live_here();
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if (live || !extra.is_empty()) && s.checked.is_none_or(|at| at.elapsed() >= RECHECK) {
        s.checked = Some(Instant::now());
        let dirs: Vec<PathBuf> = live.then(dir).into_iter().chain(extra).collect();
        let now = stamp(&dirs);
        if !now.is_empty() && now != s.stamp {
            let base = if live { Profiles::new() } else { built_in() };
            let profiles = read(&now, base, &s.profiles);
            if profiles != *s.profiles {
                s.profiles = Arc::new(profiles);
                s.revision += 1;
            }
            s.stamp = now;
        }
    }
    (s.profiles.clone(), s.revision)
}

/// Every car's profile as it is now.
pub fn all() -> Arc<Profiles> {
    refreshed().0
}

/// `body`'s profile; None for a car that has none.
pub fn get(body: &str) -> Option<Arc<Profile>> {
    all().get(body).cloned()
}

/// Counts up whenever a file's change altered a profile.
pub fn revision() -> u64 {
    refreshed().1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_profile_built_in_parses_and_names_itself() {
        assert!(!BUILTIN.is_empty());
        for (file, text) in BUILTIN {
            Profile::parse(file.trim_end_matches(".json"), text).unwrap();
        }
    }

    /// `--newest-cars`: every kind of traffic has a car, a share counts, and a car without one is out.
    #[test]
    fn newest_cars_fill_every_kind_and_leave_the_rest_off_the_streets() {
        let fleet = StreetFleet::of(&built_in());
        for kind in ["sedan", "taxi", "truck", "bus", "police"] {
            assert!(fleet.traffic.get(kind).is_some_and(|p| !p.is_empty()), "{kind}");
        }
        assert_eq!(fleet.traffic["sedan"].iter().filter(|b| *b == "sedan").count(), 4);
        assert!(fleet.kerb.values().all(|w| w.iter().all(|w| *w >= 0.0)) && fleet.kerb.values().map(|w| w[1]).sum::<f64>() > 10.0);
        for off in ["pickup", "compactSuv", "taxi", "coupe", "compactHatch"] {
            assert!(!fleet.has(off), "{off}");
        }
        assert!(fleet.has("cityBus") && !fleet.kerb.contains_key("cityBus"));
    }

    /// The numbers moved here from code keep their values.
    #[test]
    fn the_pickups_bed_and_the_fleets_washing_are_in_the_files() {
        let all = built_in();
        for (body, p) in &all {
            assert_eq!(p.looks.bed_behind_cab_m, (body == "pickup").then_some(1.3), "{body}");
            let fleet = body.starts_with("patrol") || body == "deliveryVan" || body == "cityBus";
            assert_eq!(p.looks.wear.as_deref() == Some("fleet"), fleet, "{body}");
        }
    }

    #[test]
    fn a_key_no_one_reads_is_refused() {
        let text = r#"{"schema": "eo-vehicle-profile/1", "body": "x", "type": "sedan", "driving": {"record": "vehicle/sedan"}, "pionts": {}}"#;
        assert!(format!("{:#}", Profile::parse("x", text).unwrap_err()).contains("pionts"));
        assert!(Profile::parse("y", text).is_err(), "a file under another car's name");
    }

    #[test]
    fn a_broken_file_keeps_the_profile_it_had() {
        let dir = std::env::temp_dir().join(format!("eo-profiles-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = r#"{"schema": "eo-vehicle-profile/1", "body": "x", "type": "van", "driving": {"record": "vehicle/van"}}"#;
        std::fs::write(dir.join("x.json"), good).unwrap();
        let dirs = [dir.clone()];
        let first = read(&stamp(&dirs), Profiles::new(), &Profiles::new());
        std::fs::write(dir.join("x.json"), "{").unwrap();
        let second = read(&stamp(&dirs), Profiles::new(), &first);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(first, second);
        assert_eq!(second["x"].kind, Kind::Van);
    }
}
