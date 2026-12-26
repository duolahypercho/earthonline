//! Live wall settings: how worn and how faded a kit building's walls are (`wall/weather.wear`,
//! `.paint_fade`), set in the running game for a building, block, drawn area, city or the world
//! (eo-data `scoped`).
//!
//! Both numbers are already in the 16 bytes each building has in the weathering shader's table
//! (eo-kit `appearance::pack_appearance`). An edit is resolved here, once a building, and only the
//! rows it changes are written again: no shader, field or binding is for this. With no edit the
//! uploads are as before, and a frame costs one atomic read.
//!
//! Not reached: buildings built in Blender, which carry their own numbers, and the far layer
//! (past the kit's 520 m), which has none.

use eo_data::geo::GeoFrame;
use eo_data::material_live::{self, LiveRecords};
use eo_data::scoped::Here;
use eo_kit::city::KitCity;
use std::collections::HashMap;
use std::sync::OnceLock;

const RECORD: &str = "wall/weather";
/// The setting in the fraction of a row's x, and the one in its y's.
const SETTINGS: [&str; 2] = ["wall/weather.wear", "wall/weather.paint_fade"];

/// A packed number is below 1, for the whole numbers beside it are other codes: `pack_appearance`'s
/// own limit, repeated because every edit of eo-kit's source cooks the city again.
const FRACTION_MAX: f64 = 0.999;

type Row = [f32; 4];

/// What holds everywhere in the city, under the edits so far: its id, its climate.
type Everywhere = fn(&LiveRecords) -> Here<'static>;

struct Place {
    everywhere: Everywhere,
    frame: GeoFrame,
}
static PLACE: OnceLock<Place> = OnceLock::new();

/// The city the kit draws. Without it no wall takes a setting.
pub fn set_city(everywhere: Everywhere, frame: GeoFrame) {
    PLACE.get_or_init(|| Place { everywhere, frame });
    material_live::store().set_drawn(RECORD);
}

/// What holds everywhere in the city on show, for a setting that no single place takes; the
/// world's alone without a city.
pub(crate) fn everywhere(s: &LiveRecords) -> Here<'static> {
    PLACE.get().map_or_else(Here::default, |p| (p.everywhere)(s))
}

/// One tile's buildings as its upload holds them.
struct Tile {
    /// The table's row of `own[0]`.
    first: u32,
    own: Vec<Row>,
    /// Which of `own` are buildings: (index, city building).
    buildings: Vec<(u32, u32)>,
    /// What the table holds where an edit made it another.
    edited: Option<Vec<Row>>,
}

#[derive(Default)]
pub(crate) struct WallRows {
    tiles: HashMap<u32, Tile>,
    /// The settings' revision the table was last written at.
    seen: u64,
}

impl WallRows {
    /// Tile `tile`'s rows go up with its pack, from row `first`. `buildings` are the table's row
    /// and the city's building of each.
    pub fn uploads(&mut self, tile: u32, first: u32, own: &[Row], buildings: impl Iterator<Item = (u32, u32)>) {
        let buildings = buildings.map(|(row, b)| (row - first, b)).collect();
        let edited = self.tiles.remove(&tile).and_then(|t| t.edited);
        self.tiles.insert(tile, Tile { first, own: own.to_vec(), buildings, edited });
    }

    /// Once a frame, after the uploads: `landed` are the tiles whose rows went up in this one.
    /// `write` puts rows into the table.
    pub fn update(&mut self, landed: &[u32], kit: impl FnOnce() -> Option<std::sync::Arc<KitCity>>, write: impl FnMut(u32, &[Row])) {
        let now = material_live::scoped_revision();
        if now == self.seen && (now == 0 || landed.is_empty()) {
            return;
        }
        let (Some(place), Some(kit)) = (PLACE.get(), kit()) else { return };
        let mut s = material_live::store();
        if let Err(e) = s.add_settings() {
            eprintln!("wall settings: {e:#}");
            return;
        }
        // (the store's own: an edit may have come since `now`)
        let now = s.scoped_revision();
        let city = (place.everywhere)(&s);
        self.write(&s, now, landed, |b| here(&kit, place, city, b), write);
    }

    fn write<'a>(&mut self, s: &LiveRecords, now: u64, landed: &[u32], here: impl Fn(u32) -> Here<'a>, mut write: impl FnMut(u32, &[Row])) {
        // a landed tile's rows are its own again
        for t in landed {
            if let Some(t) = self.tiles.get_mut(t) {
                t.edited = None;
            }
        }
        let all = now != self.seen;
        self.seen = now;
        let mut one = |t: &mut Tile| {
            let mut rows = t.own.clone();
            if now != 0 {
                for &(row, b) in &t.buildings {
                    edit(&mut rows[row as usize], s, &here(b));
                }
            }
            if rows != *t.edited.as_ref().unwrap_or(&t.own) {
                write(t.first, &rows);
                t.edited = (rows != t.own).then_some(rows);
            }
        };
        if all {
            self.tiles.values_mut().for_each(one);
        } else {
            landed.iter().for_each(|t| {
                if let Some(t) = self.tiles.get_mut(t) {
                    one(t);
                }
            });
        }
    }
}

/// Building `b`, and where its middle is.
fn here<'a>(kit: &'a KitCity, place: &Place, city: Here<'a>, b: u32) -> Here<'a> {
    let Some(rec) = kit.records.get(b as usize) else { return Here::default() };
    let [x, z] = eo_kit::appearance::polygon_centroid(&rec.polygon);
    let (lat, lon) = place.frame.lat_lon(x, z);
    Here { building: Some(&rec.id), at: Some([lat, lon]), ..city }
}

/// `row` with what is set at `here` in its two fractions; as it is where nothing is.
fn edit(row: &mut Row, s: &LiveRecords, here: &Here) {
    for (v, setting) in row.iter_mut().zip(SETTINGS) {
        let whole = f64::from(v.floor());
        let own = f64::from(*v) - whole;
        // (the table's bounds are 0..1 and a row keeps under 1, as `pack_appearance` does)
        match s.resolve_number(setting, here, own) {
            Ok(set) if set != own => *v = (whole + set.clamp(0.0, FRACTION_MAX)) as f32,
            Ok(_) => {}
            Err(e) => eprintln!("wall settings: {e:#}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::scoped::Layer;

    #[test]
    fn the_limit_is_the_packs_own() {
        let worn = eo_kit::appearance::Appearance { year_built: 1900.0, year_source: "", age_years: 126.0, maintenance: 0.0, coastal: false, grime_seed: 5, wear: 1.0, paint: 1.0 };
        let row = eo_kit::appearance::pack_appearance(&worn, 0.0, [0.0; 2], 0.6, 2.5);
        assert_eq!((row[0], row[1]), ((5.0 + FRACTION_MAX) as f32, FRACTION_MAX as f32));
    }

    fn settings(at: &str) -> LiveRecords {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        s.set_layer(Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() }).unwrap();
        s
    }

    /// Buildings b10, b11 in tile 1 and b20 in tile 2, a gap's row between the first two.
    fn walls() -> (WallRows, [Vec<Row>; 2]) {
        let (gap, code) = ([0.0, 0.0, 0.0, 524_800.0], f32::from_bits(0xc020_0401));
        let rows = [vec![[7.25, 341.5, 12.5, code], gap, [63.999, 15.0, -3.0, 524_801.0]], vec![[0.125, 0.75, 1.0, 524_802.0]]];
        let mut w = WallRows::default();
        w.uploads(1, 100, &rows[0], [(100, 10), (102, 11)].into_iter());
        w.uploads(2, 200, &rows[1], [(200, 20)].into_iter());
        (w, rows)
    }

    const AT: [f64; 2] = [48.85, 2.35];
    fn at(b: u32) -> Here<'static> {
        let building = Some(match b { 10 => "b10", 11 => "b11", 20 => "b20", _ => panic!("building {b}") });
        Here { building, city: Some("paris"), at: Some([AT[0], AT[1] + f64::from(b) * 0.001]), ..Here::default() }
    }

    fn written(w: &mut WallRows, s: &LiveRecords, revision: u64, landed: &[u32]) -> Vec<(u32, Vec<Row>)> {
        let mut out = vec![];
        w.write(s, revision, landed, at, |first, rows| out.push((first, rows.to_vec())));
        out.sort_by_key(|o| o.0);
        out
    }

    #[test]
    fn with_no_edit_no_wall_is_written_again() {
        let (mut w, _) = walls();
        // the process's store has no edit here, so nothing below is even asked for
        w.update(&[1, 2], || panic!("the city"), |_, _| panic!("a write"));
        let s = settings("{}");
        assert_eq!(written(&mut w, &s, 0, &[1, 2]), vec![]);
        // an edit somewhere else
        let s = settings(r#"{"building/elsewhere": {"wall/weather.wear": 1}, "city/lyon": {"wall/weather.wear": 1}}"#);
        assert_eq!(written(&mut w, &s, 1, &[1, 2]), vec![]);
        assert!(w.tiles.values().all(|t| t.edited.is_none()));
    }

    #[test]
    fn an_edit_changes_its_own_buildings_two_numbers_and_goes_away() {
        let (mut w, own) = walls();
        let one = settings(r#"{"building/b11": {"wall/weather.wear": 0.5}}"#);
        let mut want = own[0].clone();
        want[2][0] = 63.5;
        assert_eq!(written(&mut w, &one, 1, &[]), vec![(100, want.clone())], "one building, the rest of its row and tile as they were");
        assert_eq!(written(&mut w, &one, 2, &[]), vec![], "the same again is not written");
        // its tile comes in again, with its own numbers
        w.uploads(1, 100, &own[0], [(100, 10), (102, 11)].into_iter());
        assert_eq!(written(&mut w, &one, 2, &[1]), vec![(100, want)]);

        let city = settings(r#"{"city/paris": {"wall/weather.paint_fade": 1}}"#);
        let got = written(&mut w, &city, 3, &[]);
        let whole = |v: f32, share: f64| (f64::from(v.floor()) + share) as f32;
        assert_eq!(got[0].1[0], [own[0][0][0], whole(341.5, FRACTION_MAX), own[0][0][2], own[0][0][3]]);
        assert_eq!((got[0].1[0][1].floor(), got[0].1[0][3].to_bits()), (341.0, 0xc020_0401), "the codes beside it are whole");
        assert_eq!((got[0].1[1], got[0].1[2][0]), (own[0][1], own[0][2][0]), "no building, and the wear is its own again");
        assert_eq!((got.len(), got[1].0, got[1].1[0][1]), (2, 200, whole(0.75, FRACTION_MAX)));

        assert_eq!(written(&mut w, &settings("{}"), 0, &[]), vec![(100, own[0].clone()), (200, own[1].clone())], "cleared: every byte as it came");
    }

    #[test]
    fn a_drawn_area_reaches_the_buildings_inside_it() {
        let (mut w, own) = walls();
        let s = settings(r#"{"area/yard": {"outline": [[48.84, 2.3595], [48.84, 2.3605], [48.86, 2.3605], [48.86, 2.3595]], "wall/weather.wear": 0}}"#);
        let got = written(&mut w, &s, 1, &[]);
        assert_eq!((got.len(), got[0].1[0][0], got[0].1[2]), (1, 7.0, own[0][2]));
    }
}
