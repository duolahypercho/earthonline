//! How each car drives, read from `data/vehicles.json` and changed while the game runs.
//!
//! One record a car (`vehicle/sedan`, `vehicle/taxi`), in the record form the materials use
//! (`eo_data::material_record`): each value with its bounds, unit and source. [`of`] gives a
//! car's settings now. An edit ([`edit`], [`undo`], [`redo`]) is checked, takes effect at the
//! next fixed step and counts [`revision`] up; a car on the road then takes its new settings and
//! keeps its pose, speed and gear.
//!
//! What a body's mesh decides (its size, wheels and clearance) is not here: `fleet.rs`.
use anyhow::{Context, Result, ensure};
use eo_data::material_live::{Fields, LiveRecords, Saved};
use eo_data::material_record::{Param, Record, RecordSet, Value};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

/// The table, under `native/`.
pub const PATH: &str = "eo-player/data/vehicles.json";
/// The record of what every car shares: the driving model's switches and the air.
pub const ALL: &str = "vehicle/all";

/// A car with settings of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Car {
    Sedan,
    SedanLuxe,
    Hatchback,
    HatchbackSport,
    Van,
    WorkshopCoupe,
    Wagon,
    Coupe,
    MidEngineCoupe,
    CompactSuv,
    FullSizeSuv,
    Minivan,
    Pickup,
    Taxi,
    PatrolSedan,
    PatrolSuv,
    BoxTruck,
    CityBus,
}

/// What makes a car's pull and top speed. Until `vehicle/all` `own_drive` is on, a car that uses
/// another's record has these from that record, as it had before it had its own; an edit of its
/// own counts either way.
const ENGINE: [&str; 15] = [
    "power_hp", "torque_lb_ft", "torque_rpm", "rated_rpm", "torque_curve", "low_torque_share", "launch_rpm", "limiter_rpm",
    "gears", "reverse_gear", "final_drive", "shift_s", "automatic", "drag_area_m2", "governed_mph",
];

/// Every car and its record, in the enum's order.
pub const CARS: [(Car, &str); 18] = [
    (Car::Sedan, "vehicle/sedan"),
    (Car::SedanLuxe, "vehicle/sedan_luxe"),
    (Car::Hatchback, "vehicle/hatchback"),
    (Car::HatchbackSport, "vehicle/hatchback_sport"),
    (Car::Van, "vehicle/van"),
    (Car::WorkshopCoupe, "vehicle/workshop_coupe"),
    (Car::Wagon, "vehicle/wagon"),
    (Car::Coupe, "vehicle/coupe"),
    (Car::MidEngineCoupe, "vehicle/mid_engine_coupe"),
    (Car::CompactSuv, "vehicle/compact_suv"),
    (Car::FullSizeSuv, "vehicle/full_size_suv"),
    (Car::Minivan, "vehicle/minivan"),
    (Car::Pickup, "vehicle/pickup"),
    (Car::Taxi, "vehicle/taxi"),
    (Car::PatrolSedan, "vehicle/patrol_sedan"),
    (Car::PatrolSuv, "vehicle/patrol_suv"),
    (Car::BoxTruck, "vehicle/box_truck"),
    (Car::CityBus, "vehicle/city_bus"),
];

impl Car {
    pub fn record(self) -> &'static str {
        CARS[self as usize].1
    }
}

/// Up to `N` numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct List<T, const N: usize> {
    len: u8,
    at: [T; N],
}

impl<T: Copy, const N: usize> List<T, N> {
    fn of(values: &[T], empty: T) -> Result<Self> {
        ensure!((1..=N).contains(&values.len()), "1 to {N} entries, not {}", values.len());
        let mut at = [empty; N];
        at[..values.len()].copy_from_slice(values);
        Ok(Self { len: values.len() as u8, at })
    }
}

impl<T, const N: usize> std::ops::Deref for List<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.at[..usize::from(self.len)]
    }
}

/// A line through points (x, y), level before the first and after the last.
pub type Curve = List<[f64; 2], 16>;

impl Curve {
    pub fn at(&self, x: f64) -> f64 {
        let next = self.iter().position(|p| x < p[0]).unwrap_or(self.len());
        match (next.checked_sub(1).map(|i| self[i]), self.get(next)) {
            (Some(a), Some(b)) => a[1] + (b[1] - a[1]) * ((x - a[0]) / (b[0] - a[0])),
            (Some(a), None) => a[1],
            (None, _) => self[0][1],
        }
    }
}

/// One car's settings. The record's notes say what each is; pairs are in the table's order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The record the numbers stand on.
    pub car: Car,
    /// The profile whose own numbers are over it (profiled.rs); None: an old fleet car.
    pub profile: Option<&'static str>,
    pub curb_lb: f64,
    pub front_share: f64,
    pub cg_height_m: f64,
    pub cargo_height_m: f64,
    /// Pitch, yaw, roll.
    pub inertia_scale: [f64; 3],
    pub drag_area_m2: f64,
    /// Front and rear axle.
    pub downforce_area_m2: [f64; 2],
    pub power_hp: f64,
    pub torque_lb_ft: f64,
    pub torque_rpm: f64,
    pub rated_rpm: f64,
    pub torque_curve: Curve,
    pub low_torque_share: [f64; 2],
    pub launch_rpm: f64,
    pub limiter_rpm: f64,
    pub idle_rpm: [f64; 2],
    pub driveline_efficiency: f64,
    pub engine_brake_mps2: f64,
    pub engine_inertia_kgm2: f64,
    pub gears: List<f64, 12>,
    pub reverse_gear: f64,
    pub final_drive: f64,
    /// Where the car's speed limiter cuts the engine; 0 has none.
    pub governed_mph: f64,
    /// `shift_s` in fixed steps.
    pub shift_ticks: u8,
    pub automatic: bool,
    pub upshift_share: [f64; 2],
    pub downshift_share: [f64; 2],
    pub front_torque_share: f64,
    pub tyre_grip: f64,
    /// Front and rear.
    pub cornering_stiffness: [f64; 2],
    pub rolling_resistance: f64,
    pub load_sensitivity: f64,
    pub slide_grip_share: f64,
    /// Where side grip peaks, and where the tyre only slides.
    pub slide_angle_deg: [f64; 2],
    pub wheel_inertia_kgm2: f64,
    pub abs: bool,
    pub traction_control: bool,
    pub abs_corner_share: f64,
    pub brake_mps2: f64,
    pub handbrake_front_share: f64,
    pub spring: f64,
    /// Bump and rebound.
    pub damping: [f64; 2],
    pub travel_m: f64,
    pub bump_stop: [f64; 4],
    pub anti_roll: [f64; 4],
    pub turning_circle_ft: f64,
    pub front_tyre_width_m: f64,
    pub steer_s: [f64; 3],
    pub steer_accel_mps2: [f64; 2],
    pub steering_curve: Curve,
    pub reverse_accel_mps2: f64,
    pub reverse_speed_mps: [f64; 2],
    /// Whether tyres slide, lock and spin: for this car, or for all (`vehicle/all`).
    pub tyre_slip: bool,
    /// `vehicle/all`: whether each car has its own [`ENGINE`], limiter and wheels.
    pub own_drive: bool,
    /// `vehicle/all`.
    pub air_density: f64,
    /// `vehicle/all`: grip and rolling resistance off the paving, over those on it.
    pub bare_ground: [f64; 2],
    /// `vehicle/all`: whether a crash changes the driving, and the crush where power starts to
    /// fall and where it is gone, over the class's barrier test (wreck.rs).
    pub crash_drive: bool,
    pub crash_power_crush: [f64; 2],
    /// `vehicle/all`: whether cars fold in a crash, and the share of the closing speed (m/s)
    /// they spring back with (crumple.rs).
    pub crash_crumple: bool,
    pub crash_bounce: Curve,
    /// `vehicle/all`: how unevenly fronts fold (crash_marks.rs `Uneven`).
    pub crash_uneven: [f64; 3],
    /// `vehicle/all`: the speed (m/s) and the pull (m/s^2) of an automatic
    /// creeping with both pedals up.
    pub creep: [f64; 2],
    /// `vehicle/all`, with `tyre_slip`: `bare_ground` for grass and loose ground.
    pub loose_ground: [f64; 2],
    /// `vehicle/all`: the fastest a car pitches, rad/s.
    pub pitch_rate_max: f64,
}

/// A record's values, each read once.
struct Reader<'a> {
    record: &'a Record,
    /// The record its [`ENGINE`] is read from.
    engine: &'a Record,
    engine_edits: Fields,
    edits: Fields,
    read: BTreeSet<&'static str>,
}

impl<'a> Reader<'a> {
    fn new(record: &'a Record) -> Self {
        Self { record, engine: record, engine_edits: Fields::new(), edits: Fields::new(), read: BTreeSet::new() }
    }

    fn param(&mut self, name: &'static str) -> Result<&'a Param> {
        self.read.insert(name);
        if self.edits.contains_key(name) {
            return self.record.param(name);
        }
        // Borrow the tuned engine as a unit. Suspension, steering and brakes
        // always come from the car itself.
        let source = if ENGINE.contains(&name) {
            if self.engine_edits.contains_key(name) {
                return self.engine.param(name);
            }
            self.engine
        } else {
            self.record
        };
        let own = format!("own_{name}");
        if source.params.contains_key(&own) && !source.taken.contains(&own) {
            return source.param(&own);
        }
        source.param(name)
    }

    fn number(&mut self, name: &'static str) -> Result<f64> {
        self.param(name)?.number().with_context(|| format!("{}.{name}", self.record.id))
    }

    fn switch(&mut self, name: &'static str) -> Result<bool> {
        let v = self.number(name)?;
        ensure!(v == 0.0 || v == 1.0, "{}.{name} is 0 or 1, not {v}", self.record.id);
        Ok(v == 1.0)
    }

    fn list(&mut self, name: &'static str) -> Result<&'a [f64]> {
        match &self.param(name)?.value {
            Value::Vector(v) => Ok(v),
            v => anyhow::bail!("{}.{name} is a list, not {v:?}", self.record.id),
        }
    }

    fn some<const N: usize>(&mut self, name: &'static str) -> Result<[f64; N]> {
        let v = self.list(name)?;
        v.try_into().map_err(|_| anyhow::anyhow!("{}.{name} is {N} numbers, not {}", self.record.id, v.len()))
    }

    fn curve(&mut self, name: &'static str) -> Result<Curve> {
        let id = &self.record.id;
        let v = self.list(name)?;
        let points: Vec<[f64; 2]> = v.chunks(2).filter_map(|p| p.try_into().ok()).collect();
        ensure!(points.len() * 2 == v.len(), "{id}.{name} is pairs of numbers");
        ensure!(points.windows(2).all(|p| p[0][0] < p[1][0]), "{id}.{name}: the first number of each pair rises");
        List::of(&points, [0.0; 2]).with_context(|| format!("{id}.{name}"))
    }

    fn done(self) -> Result<()> {
        let extra: Vec<_> = self.record.params.keys().filter(|k| !self.read.contains(k.as_str()) && !k.strip_prefix("own_").is_some_and(|name| self.read.contains(name))).collect();
        ensure!(extra.is_empty(), "{}: nothing reads {extra:?}", self.record.id);
        Ok(())
    }
}

/// What every car shares.
#[derive(Clone, Copy)]
struct Shared {
    own_drive: bool,
    tyre_slip: bool,
    air_density: f64,
    bare_ground: [f64; 2],
    crash_drive: bool,
    crash_power_crush: [f64; 2],
    crash_crumple: bool,
    crash_bounce: Curve,
    crash_uneven: [f64; 3],
    creep: [f64; 2],
    loose_ground: [f64; 2],
    pitch_rate_max: f64,
}

impl Shared {
    fn read(record: &Record) -> Result<Self> {
        let mut r = Reader::new(record);
        let s = Self {
            own_drive: r.switch("own_drive")?,
            tyre_slip: r.switch("tyre_slip")?,
            air_density: r.number("air_density")?,
            bare_ground: r.some("bare_ground")?,
            crash_drive: r.switch("crash_drive")?,
            crash_power_crush: r.some("crash_power_crush")?,
            crash_crumple: r.switch("crash_crumple")?,
            crash_bounce: r.curve("crash_bounce")?,
            crash_uneven: r.some("crash_uneven")?,
            creep: r.some("creep")?,
            loose_ground: r.some("loose_ground")?,
            pitch_rate_max: r.number("pitch_rate_max")?,
        };
        r.done()?;
        ensure!(s.crash_power_crush[0] < s.crash_power_crush[1], "{ALL}.crash_power_crush: power falls before it is gone");
        ensure!(s.crash_bounce.iter().all(|p| p[1] < 1.0), "{ALL}.crash_bounce: a crash gives back less than it takes");
        Ok(s)
    }
}

impl Settings {
    /// How unevenly the cars fold: not at all without `crash_crumple`.
    pub fn uneven(&self) -> crate::crash_marks::Uneven {
        let [lean, bow, point] = if self.crash_crumple { self.crash_uneven } else { [0.0; 3] };
        crate::crash_marks::Uneven { lean, bow, point }
    }

    fn read(car: Car, mut r: Reader, shared: Shared) -> Result<Self> {
        let record = r.record;
        let limited = shared.own_drive || r.edits.contains_key("governed_mph");
        let ticks = (r.number("shift_s")? / crate::tuning::FIXED_STEP_S).round();
        let s = Self {
            car,
            profile: None,
            curb_lb: r.number("curb_lb")?,
            front_share: r.number("front_share")?,
            cg_height_m: r.number("cg_height_m")?,
            cargo_height_m: r.number("cargo_height_m")?,
            inertia_scale: r.some("inertia_scale")?,
            drag_area_m2: r.number("drag_area_m2")?,
            downforce_area_m2: r.some("downforce_area_m2")?,
            power_hp: r.number("power_hp")?,
            torque_lb_ft: r.number("torque_lb_ft")?,
            torque_rpm: r.number("torque_rpm")?,
            rated_rpm: r.number("rated_rpm")?,
            torque_curve: r.curve("torque_curve")?,
            low_torque_share: r.some("low_torque_share")?,
            launch_rpm: r.number("launch_rpm")?,
            limiter_rpm: r.number("limiter_rpm")?,
            idle_rpm: r.some("idle_rpm")?,
            driveline_efficiency: r.number("driveline_efficiency")?,
            engine_brake_mps2: r.number("engine_brake_mps2")?,
            engine_inertia_kgm2: r.number("engine_inertia_kgm2")?,
            gears: List::of(r.list("gears")?, 0.0).with_context(|| format!("{}.gears", record.id))?,
            reverse_gear: r.number("reverse_gear")?,
            final_drive: r.number("final_drive")?,
            governed_mph: r.number("governed_mph")? * f64::from(u8::from(limited)),
            shift_ticks: ticks.clamp(1.0, 255.0) as u8,
            automatic: r.switch("automatic")?,
            upshift_share: r.some("upshift_share")?,
            downshift_share: r.some("downshift_share")?,
            front_torque_share: r.number("front_torque_share")?,
            tyre_grip: r.number("tyre_grip")?,
            cornering_stiffness: r.some("cornering_stiffness")?,
            rolling_resistance: r.number("rolling_resistance")?,
            load_sensitivity: r.number("load_sensitivity")?,
            slide_grip_share: r.number("slide_grip_share")?,
            slide_angle_deg: r.some("slide_angle_deg")?,
            wheel_inertia_kgm2: r.number("wheel_inertia_kgm2")?,
            abs: r.switch("abs")?,
            traction_control: r.switch("traction_control")?,
            abs_corner_share: r.number("abs_corner_share")?,
            brake_mps2: r.number("brake_mps2")?,
            handbrake_front_share: r.number("handbrake_front_share")?,
            spring: r.number("spring")?,
            damping: r.some("damping")?,
            travel_m: r.number("travel_m")?,
            bump_stop: r.some("bump_stop")?,
            anti_roll: r.some("anti_roll")?,
            turning_circle_ft: r.number("turning_circle_ft")?,
            front_tyre_width_m: r.number("front_tyre_width_m")?,
            steer_s: r.some("steer_s")?,
            steer_accel_mps2: r.some("steer_accel_mps2")?,
            steering_curve: r.curve("steering_curve")?,
            reverse_accel_mps2: r.number("reverse_accel_mps2")?,
            reverse_speed_mps: r.some("reverse_speed_mps")?,
            tyre_slip: r.switch("tyre_slip")? || shared.tyre_slip,
            own_drive: shared.own_drive,
            air_density: shared.air_density,
            bare_ground: shared.bare_ground,
            crash_drive: shared.crash_drive,
            crash_power_crush: shared.crash_power_crush,
            crash_crumple: shared.crash_crumple,
            crash_bounce: shared.crash_bounce,
            crash_uneven: shared.crash_uneven,
            creep: shared.creep,
            loose_ground: shared.loose_ground,
            pitch_rate_max: shared.pitch_rate_max,
        };
        r.done()?;
        let id = &record.id;
        ensure!(s.torque_rpm < s.rated_rpm, "{id}: torque_rpm is below rated_rpm");
        ensure!(s.gears.windows(2).all(|g| g[0] > g[1]), "{id}.gears fall from first gear on");
        ensure!(s.bump_stop[0] < 1.0, "{id}.bump_stop starts within the travel");
        ensure!(s.anti_roll[2] <= 1.0 && s.anti_roll[3] <= 1.0, "{id}.anti_roll: the front share and the load moved are shares");
        ensure!(s.slide_angle_deg[0] < s.slide_angle_deg[1], "{id}.slide_angle_deg: grip peaks before the tyre slides");
        ensure!(s.reverse_speed_mps[0] < s.reverse_speed_mps[1], "{id}.reverse_speed_mps: power fades before it is gone");
        ensure!(s.torque_curve.iter().chain(s.steering_curve.iter()).all(|p| p[1] <= 1.5), "{id}: a curve's second number is a share");
        Ok(s)
    }
}

/// Every car's settings, read out of a set of records.
#[derive(Clone, Debug, PartialEq)]
pub struct Table([Settings; CARS.len()]);

impl Table {
    pub fn read(set: &RecordSet) -> Result<Self> {
        Self::build(set, None, |_| Fields::new())
    }

    /// Whether the cars can be read with their own engines and with those of the cars they use.
    fn check(set: &RecordSet) -> Result<()> {
        [false, true].into_iter().try_for_each(|on| Self::build(set, Some(on), |_| Fields::new()).map(|_| ()))
    }

    /// `own` in place of the switch `own_drive`; `edits` are a record's live ones.
    fn build(set: &RecordSet, force: Option<bool>, edits: impl Fn(&str) -> Fields) -> Result<Self> {
        let get = |id: &str| set.get(id).with_context(|| format!("no record {id}"));
        let mut shared = Shared::read(get(ALL)?)?;
        if let Some(own_drive) = force {
            shared.own_drive = own_drive;
        }
        let read = |&(car, id): &(Car, &str)| {
            let record = get(id)?;
            let engine = match &record.uses {
                Some(used) if !shared.own_drive => get(used)?,
                _ => record,
            };
            let engine_edits = if engine.id == id { Fields::new() } else { edits(&engine.id) };
            Settings::read(car, Reader { engine, engine_edits, edits: edits(id), ..Reader::new(record) }, shared)
        };
        let all = CARS.iter().map(read).collect::<Result<Vec<_>>>()?;
        let extra: Vec<_> = set.records.iter().map(|r| r.id.as_str()).filter(|id| *id != ALL && !CARS.iter().any(|(_, c)| c == id)).collect();
        ensure!(extra.is_empty(), "no car drives by {extra:?}");
        Ok(Self(all.try_into().expect("one a car")))
    }

    pub fn of(&self, car: Car) -> &Settings {
        &self.0[car as usize]
    }
}

/// `base`'s settings as they are now with `over` in place of its values, each checked as a live
/// edit is. A profile names its engine record explicitly, including on a body
/// outside the closed player models. Keep that choice when those models share engines.
pub(super) fn over(base: Car, body: &'static str, over: &Fields) -> Result<Settings> {
    let records = records();
    let (_, set) = records.sets().next().context("no vehicle records")?;
    let get = |id: &str| set.get(id).with_context(|| format!("no record {id}"));
    let mut shared = Shared::read(get(ALL)?)?;
    shared.own_drive = true;
    let mut record = get(base.record())?.clone();
    for (name, value) in over {
        let p = record.params.get_mut(name).with_context(|| format!("{body}: no setting {name}"))?;
        p.accepts(value).with_context(|| format!("{body}: {name}"))?;
        p.value = value.clone();
    }
    let mut edits = records.edits(&record.id);
    edits.extend(over.clone());
    let reader = Reader { edits, ..Reader::new(&record) };
    let settings = Settings::read(base, reader, shared)?;
    Ok(Settings { profile: Some(body), ..settings })
}

struct Live {
    records: Mutex<LiveRecords>,
    now: RwLock<Arc<Table>>,
    revision: AtomicU64,
}

fn live() -> &'static Live {
    static LIVE: OnceLock<Live> = OnceLock::new();
    LIVE.get_or_init(|| {
        let read = |text: &str| -> Result<Live> {
            let set = RecordSet::parse(text)?;
            let table = Table::read(&set)?;
            let mut records = LiveRecords::default();
            records.add(PATH, set, Table::check)?;
            Ok(Live { records: Mutex::new(records), now: RwLock::new(Arc::new(table)), revision: AtomicU64::new(0) })
        };
        // No car can be built without its numbers. A broken file leaves the program's own copy.
        eo_data::tables::parsed("eo-player/data/vehicles.json", read).unwrap_or_else(|e| panic!("native/{PATH}: {e:#}"))
    })
}

/// A car's settings now.
pub fn of(car: Car) -> Settings {
    *live().now.read().unwrap_or_else(|e| e.into_inner()).of(car)
}

/// Counts up at every edit.
pub fn revision() -> u64 {
    live().revision.load(Ordering::Acquire)
}

/// The records themselves, to list and describe. Hold it briefly.
pub fn records() -> MutexGuard<'static, LiveRecords> {
    live().records.lock().unwrap_or_else(|e| e.into_inner())
}

/// Change the records, then have every car drive by them.
fn change<T>(with: impl FnOnce(&mut LiveRecords) -> Result<T>) -> Result<T> {
    let mut records = records();
    let before = records.revision();
    let out = with(&mut records)?;
    if records.revision() != before {
        let (_, set) = records.sets().next().expect("one set");
        // An edit can be right for the car's own engine and wrong for the one it has now.
        let table = match Table::build(set, None, |id| records.edits(id)) {
            Ok(table) => Arc::new(table),
            Err(e) => {
                records.undo()?;
                return Err(e);
            }
        };
        *live().now.write().unwrap_or_else(|e| e.into_inner()) = table;
        live().revision.fetch_add(1, Ordering::Release);
    }
    Ok(out)
}

/// What the launch line's switches (`--crash-drive`, `--car-own-drive`) gave every car.
static STARTED: Mutex<Fields> = Mutex::new(Fields::new());

/// Make `id` the table's record with exactly `edits` over it (empty: as the table has it, and
/// for [`ALL`] as the launch line has it, so one value changed there leaves the switches on).
/// Returns whether anything changed.
pub fn replace(id: &str, edits: &Fields) -> Result<bool> {
    let mut all = if id == ALL { STARTED.lock().unwrap_or_else(|e| e.into_inner()).clone() } else { Fields::new() };
    all.extend(edits.iter().map(|(k, v)| (k.clone(), v.clone())));
    change(|r| r.replace(id, &all))
}

/// Change some values of `id`, over the edits it has.
pub fn edit(id: &str, edits: &Fields) -> Result<bool> {
    change(|r| r.set(id, edits))
}

/// Take the last edit back.
pub fn undo() -> Result<Option<String>> {
    change(LiveRecords::undo)
}

/// Make the edit taken back again.
pub fn redo() -> Result<Option<String>> {
    change(LiveRecords::redo)
}

/// Write the edits into the table of the checkout whose `native/` folder this is.
pub fn save(native: &Path) -> Result<Vec<Saved>> {
    records().save(native)
}

/// Turn a switch every car shares on or off.
fn set_shared(name: &str, on: bool) {
    let switch = Fields::from([(name.to_owned(), Value::Number(f64::from(u8::from(on))))]);
    edit(ALL, &switch).expect("a switch of the table's own");
    STARTED.lock().unwrap_or_else(|e| e.into_inner()).extend(switch);
}

/// (`--car-tyre-slip`) Turn the sliding tyre on or off for every car.
pub fn set_tyre_slip(on: bool) {
    set_shared("tyre_slip", on);
}

/// The fleet setting, independent of a single vehicle opting into sliding tyres.
pub fn tyre_slip() -> bool {
    let records = records();
    let (_, set) = records.sets().next().expect("one vehicle set");
    Reader::new(set.get(ALL).expect("shared vehicle settings"))
        .switch("tyre_slip").expect("validated tyre setting")
}

/// (`--car-own-drive`) Whether every car has its own engine, gears, drag, speed limiter and wheels.
pub fn set_own_drive(on: bool) {
    set_shared("own_drive", on);
}

pub fn own_drive() -> bool {
    of(Car::Sedan).own_drive
}

/// (`--crash-drive`) Whether a crash changes how cars drive.
pub fn set_crash_drive(on: bool) {
    set_shared("crash_drive", on);
}

/// [`Settings::uneven`] as it is now.
pub fn crash_uneven() -> crate::crash_marks::Uneven {
    of(Car::Sedan).uneven()
}

/// (`--crash-crumple`) Whether cars fold in a crash.
pub fn set_crash_crumple(on: bool) {
    set_shared("crash_crumple", on);
}
