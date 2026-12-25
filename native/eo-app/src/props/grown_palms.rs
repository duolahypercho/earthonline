//! (`--grown-palms`) Which grown palm stands for each palm the city draws: the
//! street list's and the park survey's (`Model::Palm`), Dolores Park's palm
//! specimens and the corridor's surveyed palms (eo-landmarks palms.rs). Places,
//! yaws and drawn heights stay as they are; only the model changes (eo-props
//! `palm_kinds` picks the kind and the variant, eo-render grows them).
//!
//! The corridor's palms were landmark meshes, drawn at any distance, so they stay
//! resident here: one block of the instance arena for the whole run (with the yards'
//! fences), no tile's. Their collision still goes by tile (solids.rs `stand`).

use std::collections::{HashMap, HashSet};

use eo_landmarks::palms::CorridorPalm;
use eo_props::palm_kinds::{Places, table};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib::{NONE, PropLibrary};
use eo_render::props_lib2::{grown_palm_base, vegetation_models::V_SPECIMEN};

/// A palm with no list record this near a corridor palm (m) is that tree again: one is drawn.
pub const SAME_PALM_M: f64 = 2.0;
/// Another list record this near a corridor palm (m) repeats it (the list repeats a few
/// records at one point; eo-landmarks `corridor_sites` keeps one by the same distance).
const REPEAT_M: f64 = 1.0;
/// A park specimen is the palm of the row nearest it within this (m): the planting
/// nudges a row off the paving by up to 3.2 m.
const RECORD_M: f64 = 4.0;

pub struct GrownPalms {
    /// The first grown model.
    base: u32,
    /// The drawn height (m at scale 1) of each model a grown one takes the place of.
    tops: HashMap<u32, f32>,
    places: Places,
    /// The park's palms: the drawn point, and the kind where a record names the species.
    specimens: Vec<([f64; 2], Option<usize>)>,
    corridor: Vec<CorridorPalm>,
    /// The corridor's points, by 16 m cell.
    near: HashMap<(i32, i32), Vec<[f64; 2]>>,
    /// The corridor palms' list records.
    records: HashSet<u32>,
}

fn cell(x: f64, z: f64) -> (i32, i32) {
    ((x / 16.0).floor() as i32, (z / 16.0).floor() as i32)
}

/// A stable draw for the palm at a place.
fn draw(x: f32, z: f32) -> u32 {
    let h = ((x * 10.0).round() as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((z * 10.0).round() as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 33) as u32
}

/// The park's palms on the drawn plan, each with its kind where a record names its species
/// (`vegetation::DOLORES_PALM_RECORDS` and `DOLORES_PALM_SPECIES`, off with
/// `--no-dolores-palm-records`).
fn park_records() -> Vec<([f64; 2], Option<usize>)> {
    use eo_landmarks::vegetation as v;
    if !v::dolores_palm_records() {
        return vec![];
    }
    let scale = eo_data::groundscale::scale();
    let named = |row: [f64; 2]| {
        let record = v::DOLORES_PALM_RECORDS.iter().find(|f| f.row == row).and_then(|f| match f.record {
            v::PalmRecord::DataSf { species, .. } | v::PalmRecord::Plan { species, .. } => Some(species),
            v::PalmRecord::Osm { species, .. } => species,
        });
        record.or_else(|| v::DOLORES_PALM_SPECIES.iter().find(|s| s.0 == row).map(|s| s.1)).map(|s| table().kind_of(s))
    };
    v::DOLORES_PARK_PLANTS
        .iter()
        .filter(|r| {
            let code = v::DOLORES_PALM_RECORDS.iter().find(|f| f.row == [r.0, r.1]).map_or(r.2, |f| f.code);
            code.checked_sub(100).is_some_and(|k| table().specimen(k).is_some())
        })
        .map(|r| ([r.0 * scale, r.1 * scale], named([r.0, r.1])))
        .collect()
}

/// The highest point of a model's near level over its origin.
fn top(lib: &PropLibrary, model: u32) -> Option<f32> {
    let m = lib.models.get(model as usize)?.meshes[0];
    let g = lib.meshes.get(m as usize).filter(|_| m != NONE)?;
    let ranges = [(g.first, g.count), (g.cut_first, g.cut_count)];
    let y = ranges
        .into_iter()
        .flat_map(|(first, count)| lib.indices[first as usize..(first + count) as usize].iter())
        .map(|&i| lib.vertices[(g.base_vertex + i as i32) as usize].pos[1])
        .fold(0.0f32, f32::max);
    (y > 0.5).then_some(y)
}

impl GrownPalms {
    pub fn new(lib: &PropLibrary, places: Places, corridor: &[CorridorPalm]) -> Self {
        let mut tops = HashMap::new();
        let specimens = (0..eo_landmarks::vegetation::PARK_SPECIMENS).filter(|&k| table().specimen(k).is_some()).map(|k| V_SPECIMEN + k as u32);
        for model in specimens.chain([eo_props::Model::Palm as u32]) {
            if let Some(y) = top(lib, model) {
                // a palm GLB absent leaves a bare 1 m stub under `Model::Palm`, whose instances are
                // scaled for the 10 m palm
                let y = if model == eo_props::Model::Palm as u32 && y < 5.0 { 10.0 } else { y };
                tops.insert(model, y);
            }
        }
        Self::of(grown_palm_base(lib.models.len()), tops, places, corridor)
    }

    fn of(base: u32, tops: HashMap<u32, f32>, places: Places, corridor: &[CorridorPalm]) -> Self {
        let mut near: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
        let records = corridor.iter().map(|p| p.id).collect();
        for &p in corridor {
            near.entry(cell(p.x, p.z)).or_default().push([p.x, p.z]);
        }
        Self { base, tops, places, specimens: park_records(), corridor: corridor.to_vec(), near, records }
    }

    fn model(&self, kind: usize, height: f32, draw: u32) -> (u32, f32) {
        let t = table();
        let (v, s) = t.pick(kind, height, draw);
        (self.base + t.first(kind) + v, s)
    }

    /// Whether list tree `id` stands as a corridor palm: its far card is hidden, the resident
    /// palm being drawn at any distance.
    pub fn stands(&self, id: u32) -> bool {
        self.records.contains(&id)
    }

    /// The corridor palms' list records.
    pub fn records(&self) -> impl Iterator<Item = u32> + '_ {
        self.records.iter().copied()
    }

    /// Whether a corridor palm stands within `reach` of `(x, z)`.
    fn within(&self, x: f64, z: f64, reach: f64) -> bool {
        let (cx, cz) = cell(x, z);
        (cx - 1..=cx + 1).any(|a| (cz - 1..=cz + 1).any(|b| self.near.get(&(a, b)).is_some_and(|v| v.iter().any(|p| (p[0] - x).hypot(p[1] - z) < reach))))
    }

    /// Whether a palm the walk places at `(x, z)`, of list record `id` if it has one, is a
    /// corridor palm again: by its record wherever the walk moved it, else by its place.
    pub fn is_copy(&self, id: Option<u32>, x: f64, z: f64) -> bool {
        match id {
            Some(id) => self.records.contains(&id) || self.within(x, z, REPEAT_M),
            None => self.within(x, z, SAME_PALM_M),
        }
    }

    /// Gives every palm among `instances` its grown model, at its place, turned as it was and as
    /// tall as it was drawn. Returns how many.
    pub fn take(&self, instances: &mut [GpuPropInstance]) -> usize {
        let t = table();
        let mut n = 0;
        for i in instances {
            let Some(&old) = self.tops.get(&i.model) else { continue };
            let [x, _, z] = i.pos;
            let kind = if i.model == eo_props::Model::Palm as u32 {
                self.places.kind_at(x as f64, z as f64)
            } else {
                // the species its record names, else the kind its specimen code is
                let at = [x as f64, z as f64];
                let off = |r: &([f64; 2], Option<usize>)| (r.0[0] - at[0]).hypot(r.0[1] - at[1]);
                let row = self.specimens.iter().filter(|r| off(r) < RECORD_M).min_by(|a, b| off(a).total_cmp(&off(b)));
                let Some(k) = row.and_then(|r| r.1).or_else(|| t.specimen((i.model - V_SPECIMEN) as u8)) else { continue };
                k
            };
            let (model, s) = self.model(kind, old * i.scale[1], draw(x, z));
            *i = GpuPropInstance { pos: i.pos, yaw: i.yaw, scale: [s; 3], model, variant: 0, lamp: 0, slope: 0.0, pad: 0 };
            n += 1;
        }
        n
    }

    /// The corridor palms, standing on the ground they were given.
    pub fn corridor(&self) -> impl Iterator<Item = GpuPropInstance> + '_ {
        self.corridor.iter().map(move |p| {
            let kind = self.places.kind_at(p.x, p.z);
            let d = draw(p.x as f32, p.z as f32);
            let (model, s) = self.model(kind, p.height_m as f32, d);
            let yaw = (d >> 8 & 0xffff) as f32 / 65536.0 * std::f32::consts::TAU;
            GpuPropInstance { pos: [p.x as f32, p.ground as f32, p.z as f32], yaw, scale: [s; 3], model, ..Default::default() }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_landmarks::vegetation as v;

    fn palms(places: Places, corridor: &[CorridorPalm]) -> GrownPalms {
        let tops = HashMap::from([(eo_props::Model::Palm as u32, 10.0), (V_SPECIMEN + v::PARK_DATE_PALM as u32, v::PARK_DATE_PALM_TOP_M), (V_SPECIMEN + v::PARK_FAN_PALM_TALL as u32, 31.75)]);
        GrownPalms::of(5000, tops, places, corridor)
    }

    fn drawn(i: &GpuPropInstance) -> (usize, f32) {
        let t = table();
        let m = i.model - 5000;
        let kind = (0..t.kinds.len()).rfind(|&k| t.first(k) <= m).unwrap();
        (kind, t.kinds[kind].heights_m[(m - t.first(kind)) as usize] * i.scale[1])
    }

    #[test]
    fn every_palm_keeps_its_place_its_turn_and_its_height_and_nothing_else_changes() {
        let t = table();
        let mut places = Places::default();
        let robusta = t.kind("washingtonia-robusta").unwrap();
        places.add([40.0, 0.0], robusta);
        let g = palms(places, &[]);
        let at = |model: u32, x: f32, s: f32| GpuPropInstance { pos: [x, 1.0, 0.0], yaw: 0.7, scale: [s; 3], model, variant: 5, lamp: 9, ..Default::default() };
        let other = at(eo_props::Model::Bollard as u32, 3.0, 1.0);
        let before = [at(eo_props::Model::Palm as u32, 0.0, 1.4), at(eo_props::Model::Palm as u32, 41.0, 1.1), at(V_SPECIMEN + v::PARK_DATE_PALM as u32, 80.0, 1.24), at(V_SPECIMEN + v::PARK_FAN_PALM_TALL as u32, 90.0, 1.0), other];
        let mut after = before;
        assert_eq!(g.take(&mut after), 4);
        assert_eq!(after[4].model, other.model);
        assert_eq!((after[4].variant, after[4].lamp), (5, 9));
        let id = |s: &str| t.kind(s).unwrap();
        let want = [(id("phoenix-canariensis"), 14.0), (robusta, 11.0), (id("phoenix-canariensis"), v::PARK_DATE_PALM_TOP_M * 1.24), (robusta, 31.75)];
        for (k, (b, a)) in before.iter().zip(&after).take(4).enumerate() {
            assert_eq!((a.pos, a.yaw), (b.pos, b.yaw));
            let (kind, h) = drawn(a);
            assert_eq!(kind, want[k].0, "{k}");
            assert!((h - want[k].1).abs() < 0.01, "{k}: {h} m, drawn {} m before", want[k].1);
        }
    }

    #[test]
    fn the_corridor_plants_each_surveyed_palm_once() {
        let palm = |x: f64, id: u32| CorridorPalm { x, z: 5.0, ground: 2.0, height_m: 13.0, id };
        let corridor: Vec<CorridorPalm> = (0..40).map(|i| palm(i as f64 * 9.0, i)).collect();
        let g = palms(Places::default(), &corridor);
        let all: Vec<GpuPropInstance> = g.corridor().collect();
        assert_eq!(all.len(), corridor.len());
        for p in &corridor {
            let here: Vec<_> = all.iter().filter(|i| i.pos[0] == p.x as f32 && i.pos[2] == p.z as f32).collect();
            assert_eq!(here.len(), 1);
            assert_eq!(here[0].pos[1], 2.0);
            assert!((drawn(here[0]).1 - 13.0).abs() < 0.01);
            // its own record is that tree wherever the walk moved it; a repeat of it at its
            // point too; another record a few metres off is another tree
            assert!(g.is_copy(Some(p.id), p.x + 7.0, p.z));
            assert!(g.is_copy(Some(p.id + 1000), p.x + 0.5, p.z) && !g.is_copy(Some(p.id + 1000), p.x + 1.5, p.z));
            assert!(g.is_copy(None, p.x + 1.5, p.z) && !g.is_copy(None, p.x + 4.0, p.z + 3.0));
            assert!(g.stands(p.id) && !g.stands(p.id + 1000));
        }
        // a row takes more than one variant
        let variants: std::collections::BTreeSet<u32> = all.iter().map(|i| i.model).collect();
        assert!(variants.len() >= 2, "{variants:?}");
    }

    /// The Dolores rows their records name Chilean wine palms are grown as that kind, though
    /// the table draws them with the date palm's code.
    #[test]
    fn a_park_palm_takes_the_kind_its_record_names() {
        use eo_landmarks::vegetation as v;
        if !v::dolores_palm_records() {
            return;
        }
        let g = palms(Places::default(), &[]);
        let scale = eo_data::groundscale::scale();
        let jubaea = table().kind("jubaea-chilensis").unwrap();
        let canary = table().kind("phoenix-canariensis").unwrap();
        let mut seen = 0;
        for f in v::DOLORES_PALM_RECORDS.iter().filter(|f| f.code == 100 + v::PARK_DATE_PALM) {
            let want = match f.record {
                v::PalmRecord::Osm { species: Some("Jubaea chilensis"), .. } => jubaea,
                _ => canary,
            };
            seen += (want == jubaea) as usize;
            // where the planting may have nudged it
            let mut one = [GpuPropInstance { pos: [(f.row[0] * scale) as f32 + 1.6, 0.0, (f.row[1] * scale) as f32], scale: [1.0; 3], model: V_SPECIMEN + v::PARK_DATE_PALM as u32, ..Default::default() }];
            assert_eq!(g.take(&mut one), 1);
            assert_eq!(drawn(&one[0]).0, want, "{:?}", f.row);
        }
        assert_eq!(seen, 4);
    }

    /// The park's fan palms by the city's plan of it: Guadalupe palms by the playground, Mexican
    /// fan palms where Figure 12 marks them, a date palm in the promenade's circle; a palm no
    /// record names keeps its code's kind though a named one stands a few metres off.
    #[test]
    fn the_parks_fan_palms_are_the_kinds_the_citys_plan_names() {
        use eo_landmarks::vegetation as v;
        if !v::dolores_palm_records() {
            return;
        }
        let g = GrownPalms::of(5000, (0..v::PARK_SPECIMENS).filter(|&k| table().specimen(k).is_some()).map(|k| (V_SPECIMEN + k as u32, 10.0)).collect(), Places::default(), &[]);
        let scale = eo_data::groundscale::scale();
        let mut n = HashMap::new();
        for r in v::DOLORES_PARK_PLANTS {
            let code = v::DOLORES_PALM_RECORDS.iter().find(|f| f.row == [r.0, r.1]).map_or(r.2, |f| f.code);
            if code < 100 || table().specimen(code - 100).is_none() {
                continue;
            }
            let mut one = [GpuPropInstance { pos: [(r.0 * scale) as f32, 0.0, (r.1 * scale) as f32], scale: [1.0; 3], model: V_SPECIMEN + (code - 100) as u32, ..Default::default() }];
            assert_eq!(g.take(&mut one), 1);
            *n.entry(table().kinds[drawn(&one[0]).0].id.as_str()).or_insert(0) += 1;
            let want = match [r.0, r.1] {
                [-678.18, 2015.78] => "phoenix-canariensis",
                p if v::DOLORES_PALM_SPECIES.iter().any(|s| s.0 == p) => "washingtonia-robusta",
                _ if matches!(r.2, 100 | 106 | 109) => "brahea-edulis",
                _ => continue,
            };
            assert_eq!(table().kinds[drawn(&one[0]).0].id, want, "{r:?}");
        }
        eprintln!("the park's palms: {n:?}");
        assert!(!n.contains_key("washingtonia-filifera"), "{n:?}: the plan names none");
    }

    /// The corridor on the city's own data: every palm drawn today (the landmark's surveyed
    /// ones and the walk's) has one grown palm for it, and none stands twice.
    #[test]
    fn the_citys_corridor_keeps_its_palms_once_each() {
        let paths = eo_data::DataPaths::discover().expect("the repo's data");
        let pw = eo_props::load_world(&paths).expect("the props world");
        let js = &pw.js.trees;
        let st = js.stride.max(3);
        let palm_form = js.forms.iter().position(|f| f == "palm").expect("a palm form");
        let list: Vec<(f64, f64, Option<f64>, Option<f64>, u32)> = (0..js.data.len() / st)
            .filter(|&i| js.data[i * st + 2] as usize == palm_form)
            .map(|i| {
                let d = &js.data[i * st..i * st + st];
                let dm = |k: usize| (st > k && d[k] > 0).then(|| d[k] as f64 / 10.0);
                (d[0] as f64 / 10.0, d[1] as f64 / 10.0, dm(3), dm(4), i as u32)
            })
            .collect();
        let centre = eo_data::groundscale::plan(eo_landmarks::ferry_building::spec().tower.centre_surveyed);
        let sites = eo_landmarks::palms::corridor_sites(&list, centre);
        let sites: Vec<_> = sites.into_iter().filter(|s| !pw.street.buildings.contains(s.x, s.z)).collect();
        let corridor: Vec<CorridorPalm> = sites.iter().map(|s| CorridorPalm { x: s.x, z: s.z, ground: 0.0, height_m: s.height_m.unwrap_or(13.0), id: s.id }).collect();
        let g = palms(Places::of_list(&pw.js, &eo_data::tree_sizes::TreeSizes::load(&paths).unwrap()), &corridor);
        // the walk's palms of every tile the corridor's palms or their neighbours stand in
        let keys: std::collections::BTreeSet<(i32, i32)> = sites.iter().flat_map(|s| [-40.0, 0.0, 40.0].into_iter().flat_map(move |dx| [-40.0, 0.0, 40.0].into_iter().map(move |dz| eo_street::tile_key(s.x + dx, s.z + dz)))).collect();
        let (mut walk, mut dropped, mut by_record, mut moved) = (vec![], 0usize, 0usize, 0usize);
        for &key in &keys {
            let plan = pw.plan_tile(key);
            let ids: HashMap<(u64, u64), u32> = plan.trees.iter().filter_map(|&(id, at)| at.map(|a| ((a[0].to_bits(), a[1].to_bits()), id))).collect();
            for p in plan.props.iter().filter(|p| p.model == eo_props::Model::Palm) {
                let id = ids.get(&(p.pos[0].to_bits(), p.pos[2].to_bits())).copied();
                if g.is_copy(id, p.pos[0], p.pos[2]) {
                    dropped += 1;
                    if let Some(site) = id.and_then(|id| sites.iter().find(|s| s.id == id)) {
                        by_record += 1;
                        moved += ((site.x - p.pos[0]).hypot(site.z - p.pos[2]) >= SAME_PALM_M) as usize;
                    }
                } else {
                    // another tree: not one of the corridor's records
                    assert!(id.is_none_or(|id| !g.stands(id)));
                    walk.push([p.pos[0], p.pos[2]]);
                }
            }
        }
        let grown: Vec<GpuPropInstance> = g.corridor().collect();
        eprintln!("corridor: {} surveyed palms, {} walk palms in its {} tiles: {dropped} are corridor palms ({by_record} by record, {moved} of them moved {SAME_PALM_M} m or more), {} others", sites.len(), dropped + walk.len(), keys.len(), walk.len());
        assert_eq!(grown.len(), sites.len());
        for (s, i) in sites.iter().zip(&grown) {
            assert_eq!([i.pos[0], i.pos[2]], [s.x as f32, s.z as f32]);
        }
        for (n, a) in sites.iter().enumerate() {
            assert!(sites[n + 1..].iter().all(|b| (a.x - b.x).hypot(a.z - b.z) >= REPEAT_M), "two corridor palms at one point");
            assert!(walk.iter().all(|w| (a.x - w[0]).hypot(a.z - w[1]) >= REPEAT_M), "a walk palm left inside a corridor palm");
        }
    }

    /// cook() and the loader call what the tests above cover.
    #[test]
    fn the_props_cook_is_wired_to_the_grown_palms() {
        let src = include_str!("../props.rs");
        for call in ["g.is_copy(", "g.take(&mut instances)", "g.corridor()", "ps.stand(", "g.stands(id)", "g.records()"] {
            assert!(src.contains(call), "props.rs no longer calls {call}");
        }
    }
}
