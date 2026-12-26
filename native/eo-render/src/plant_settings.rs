//! Live plant settings (eo-data `scoped`, records in eo-assets `data/settings.json`): the choices
//! an owner of a place makes about its plants, read where they are placed or drawn.
//!
//! * `plant/wind.sway` (city, world): how far wind moves plants, read once a frame;
//! * `plant/placed.*` (object, asset, place, world): the size of a placed plant and whether it moves;
//! * `grass/stand.height_scale`, `grass/wild.cured`, `weeds/joints.amount` (place, world): read as
//!   the near ground's cells are planted; a change plants them again.
//!
//! With nothing set every number is the plant's own, and each read costs one atomic load.
//!
//! (The module is declared by `veg_family::catalog`.)

use eo_data::geo::GeoFrame;
use eo_data::material_live::{self, LiveRecords};
use eo_data::material_record::Value;
use eo_data::scoped::{Here, Layer};
use eo_landmarks::vegetation as veg;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::props::GpuPropInstance;
use crate::props_lib2::{CUT_TURF, WORN_TURF_BASE, vegetation_models as vm};

pub const SWAY: &str = "plant/wind.sway";
pub const PLACED_SCALE: &str = "plant/placed.height_scale";
pub const PLACED_MOVES: &str = "plant/placed.moves";
pub const GRASS_HEIGHT: &str = "grass/stand.height_scale";
pub const GRASS_CURED: &str = "grass/wild.cured";
pub const WEEDS: &str = "weeds/joints.amount";
const RECORDS: [&str; 5] = ["plant/wind", "plant/placed", "grass/stand", "grass/wild", "weeds/joints"];
/// The settings a near ground cell is planted by.
const PLANTED: [&str; 3] = [GRASS_HEIGHT, GRASS_CURED, WEEDS];

/// What holds everywhere in the city, under the edits so far.
type Everywhere = fn(&LiveRecords) -> Here<'static>;

struct City {
    everywhere: Everywhere,
    frame: GeoFrame,
}
static CITY: OnceLock<City> = OnceLock::new();

/// The city the plants stand in. Without it only world, asset and object settings reach them.
pub fn set_city(everywhere: Everywhere, frame: GeoFrame) {
    CITY.get_or_init(|| City { everywhere, frame });
    let mut s = material_live::store();
    for record in RECORDS {
        s.set_drawn(record);
    }
}

/// What holds at (x, z) metres: the city and the point on the Earth.
pub fn ground<'a>(s: &LiveRecords, x: f64, z: f64) -> Here<'a> {
    let Some(city) = CITY.get() else { return Here::default() };
    let (lat, lon) = city.frame.lat_lon(x, z);
    Here { at: Some([lat, lon]), ..(city.everywhere)(s) }
}

/// Run `read` on the store's settings; None while nothing is set anywhere.
pub fn with_settings<R>(read: impl FnOnce(&LiveRecords) -> R) -> Option<R> {
    if material_live::scoped_revision() == 0 {
        return None;
    }
    let mut s = material_live::store();
    if let Err(e) = s.add_settings() {
        eprintln!("plant settings: {e:#}");
        return None;
    }
    Some(read(&s))
}

/// `setting` at `here`, `own` where nothing sets it.
pub fn number(s: &LiveRecords, setting: &str, here: &Here, own: f64) -> f64 {
    s.resolve_number(setting, here, own).unwrap_or_else(|e| {
        eprintln!("plant settings: {e:#}");
        own
    })
}

/// A placed plant's size over its own, and whether it moves (None: nothing says).
pub fn placed(s: &LiveRecords, here: &Here) -> (f32, Option<bool>) {
    let moves = match s.resolve(PLACED_MOVES, here, &Value::Own) {
        Ok(f) => match f.value {
            Value::Flag(on) => Some(on),
            _ => None,
        },
        Err(e) => {
            eprintln!("plant settings: {e:#}");
            None
        }
    };
    (number(s, PLACED_SCALE, here, 1.0) as f32, moves)
}

/// How far the wind moves plants over what the weather gives. 1: as before.
pub fn sway() -> f32 {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static VALUE: AtomicU32 = AtomicU32::new(0);
    let now = material_live::scoped_revision();
    if now == 0 {
        return 1.0;
    }
    if SEEN.load(Ordering::Acquire) != now {
        let v = with_settings(|s| {
            let here = CITY.get().map_or_else(Here::default, |c| (c.everywhere)(s));
            number(s, SWAY, &here, 1.0) as f32
        });
        VALUE.store(v.unwrap_or(1.0).to_bits(), Ordering::Release);
        SEEN.store(now, Ordering::Release);
    }
    f32::from_bits(VALUE.load(Ordering::Acquire))
}

/// Which of the planted settings `layer` sets, and a stamp of what it sets (0: nothing).
pub fn planted(layer: &Layer) -> (u32, u32) {
    let mut bits = 0;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    for (scope, edits) in &layer.at {
        for (k, name) in PLANTED.iter().enumerate() {
            let Some(value) = edits.values.get(*name) else { continue };
            bits |= 1 << k;
            // (an area's shape moves what its values reach)
            (scope, name, format!("{value:?} {:?} {:?}", edits.outline, edits.blend_m)).hash(&mut hash);
        }
    }
    (bits, if bits == 0 { 0 } else { hash.finish() as u32 | 1 })
}

fn planted_now() -> (u32, u32) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static STATE: AtomicU64 = AtomicU64::new(0);
    let now = material_live::scoped_revision();
    if now == 0 {
        return (0, 0);
    }
    if SEEN.load(Ordering::Acquire) != now {
        let (bits, stamp) = with_settings(|s| planted(s.layer())).unwrap_or_default();
        STATE.store(u64::from(bits) << 32 | u64::from(stamp), Ordering::Release);
        SEEN.store(now, Ordering::Release);
    }
    let state = STATE.load(Ordering::Acquire);
    ((state >> 32) as u32, state as u32)
}

/// What the near ground's planting depends on besides what it always did: 0 with none set, so
/// clearing every setting is the planting of before.
pub fn planting_epoch() -> u32 {
    planted_now().1
}

/// The part of the wild grass that is cured at (x, z): `own`, the season's, where unset.
pub fn cured(x: f64, z: f64, own: f64) -> f64 {
    if planted_now().0 & 2 == 0 {
        return own;
    }
    with_settings(|s| number(s, GRASS_CURED, &ground(s, x, z), own)).unwrap_or(own)
}

/// Whether the render model is a grass or turf plant, the ones `height_scale` stands taller.
pub fn is_grass(model: u32) -> bool {
    let meadow = |k: u8| model == vm::V_MEADOW + u32::from(k);
    model == vm::V_GRASS
        || model == vm::V_TUFT
        || [veg::MEADOW_SWARD, veg::MEADOW_OATS, veg::MEADOW_FESCUE, veg::MEADOW_ANNUAL].into_iter().any(meadow)
        || model == CUT_TURF
        || (WORN_TURF_BASE..WORN_TURF_BASE + 5).contains(&model)
}

/// Stand the grass of `instances` as tall as `s` asks where each stands. `here`: what holds at a
/// plant's (x, z).
pub fn grass_heights<'a>(s: &LiveRecords, instances: &mut [GpuPropInstance], here: impl Fn(f64, f64) -> Here<'a>) {
    for i in instances.iter_mut().filter(|i| is_grass(i.model)) {
        let k = number(s, GRASS_HEIGHT, &here(f64::from(i.pos[0]), f64::from(i.pos[2])), 1.0) as f32;
        if k != 1.0 {
            i.scale[1] *= k;
        }
    }
}

/// [`grass_heights`] for a planted cell; does nothing with no height set.
pub fn plant_cell(instances: &mut [GpuPropInstance]) {
    if planted_now().0 & 1 != 0 {
        with_settings(|s| grass_heights(s, instances, |x, z| ground(s, x, z)));
    }
}

/// Whether the joint weed whose place hashes to `place` is among the `amount` kept. A smaller
/// amount keeps some of what a larger one keeps, and no other.
pub fn keeps(place: u64, amount: f64) -> bool {
    // (the top 24 bits, as a number in 0 to 1)
    amount >= 1.0 || ((place >> 40) as f64) < amount * f64::from(1u32 << 24)
}

/// The share of the joint weeds kept at each point, while one is set.
pub fn weed_amounts(points: impl Iterator<Item = [f64; 2]>) -> Option<Vec<f64>> {
    if planted_now().0 & 4 == 0 {
        return None;
    }
    with_settings(|s| points.map(|[x, z]| number(s, WEEDS, &ground(s, x, z), 1.0)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::material_record::{Apply, Reach};

    fn settings(at: &str) -> LiveRecords {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        for record in RECORDS {
            s.set_drawn(record);
        }
        s.set_layer(Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() }).unwrap();
        s
    }

    #[test]
    fn plant_settings_name_their_unit_bounds_and_scopes() {
        let s = settings("{}");
        let places = vec![Reach::Place, Reach::World];
        let placed = vec![Reach::Object, Reach::Asset, Reach::Place, Reach::World];
        for (name, unit, bounds, scopes) in [
            (SWAY, Some("ratio"), Some([0.0, 4.0]), vec![Reach::City, Reach::World]),
            (PLACED_SCALE, Some("ratio"), Some([0.1, 10.0]), placed.clone()),
            (PLACED_MOVES, None, None, placed),
            (GRASS_HEIGHT, Some("ratio"), Some([0.25, 2.0]), places.clone()),
            (GRASS_CURED, Some("share"), Some([0.0, 1.0]), places.clone()),
            (WEEDS, Some("share"), Some([0.0, 1.0]), places),
        ] {
            let (_, p) = s.setting(name).unwrap_or_else(|| panic!("no setting {name}"));
            assert_eq!((p.unit.as_deref(), p.bounds, &p.scopes, &p.value, p.apply), (unit, bounds, &scopes, &Value::Own, Apply::Live), "{name}");
            assert!(p.note.is_some(), "{name} says what it does");
        }
        assert!(s.check_layer(Layer { at: serde_json::from_str(r#"{"object/a": {"grass/wild.cured": 0.5}}"#).unwrap(), ..Layer::default() }).is_err());
        assert!(s.check_layer(Layer { at: serde_json::from_str(r#"{"world": {"weeds/joints.amount": 1.5}}"#).unwrap(), ..Layer::default() }).is_err());
    }

    #[test]
    fn grass_height_changes_the_grass_of_its_place_only_and_clearing_restores_the_bytes() {
        let area = r#"{"area/yard": {"outline": [[37.0,-122.0],[37.001,-122.0],[37.001,-121.999],[37.0,-121.999]], "grass/stand.height_scale": 0.5}}"#;
        let grass = |x: f32, model: u32| GpuPropInstance { pos: [x, 0.0, 0.0], yaw: 0.0, scale: [1.0; 3], model, variant: 0, lamp: 7, slope: 0.0, pad: 0 };
        // (x picks a point inside or outside the area)
        let before = [grass(0.0, vm::V_TUFT), grass(1.0, vm::V_TUFT), grass(0.0, vm::V_FLOWER)];
        let here = |x: f64, _: f64| Here { at: Some(if x == 0.0 { [37.0005, -121.9995] } else { [37.01, -121.9995] }), ..Default::default() };
        let mut got = before;
        grass_heights(&settings(area), &mut got, here);
        assert_eq!(got[0].scale, [1.0, 0.5, 1.0]);
        assert_eq!(got[1..], before[1..], "the grass outside, and what is no grass");
        let mut cleared = before;
        grass_heights(&settings("{}"), &mut cleared, here);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&cleared), bytemuck::cast_slice::<_, u8>(&before));
        assert_eq!(planted(settings("{}").layer()), (0, 0));
        let (bits, stamp) = planted(settings(area).layer());
        assert!(bits == 1 && stamp != 0 && planted(settings(&area.replace("0.5", "0.6")).layer()).1 != stamp);
        // a setting no cell is planted by plants nothing again
        assert_eq!(planted(settings(r#"{"world": {"plant/wind.sway": 2}}"#).layer()), (0, 0));
    }

    #[test]
    fn fewer_weeds_are_some_of_the_weeds_there_were() {
        let places: Vec<u64> = (0..4096u64).map(|k| k.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let kept = |a| places.iter().copied().filter(|&p| keeps(p, a)).collect::<Vec<_>>();
        assert_eq!((kept(1.0).len(), kept(0.0).len()), (places.len(), 0));
        let (half, quarter) = (kept(0.5), kept(0.25));
        assert!((half.len() as f64 / places.len() as f64 - 0.5).abs() < 0.03);
        assert!(quarter.iter().all(|p| half.contains(p)));
    }
}
