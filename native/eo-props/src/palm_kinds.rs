//! (`--grown-palms`, off by default; `--no-grown-palms`) The kinds of palm the
//! city plants, one record each (`data/sf-palm-kinds-v1.json`, its sources in
//! the record), which record a list species takes, which variant of it stands
//! for a palm of a height, and which kind stands where. The renderer grows each
//! kind's variants (eo-render `props_lib2/vegetation_models/grown_palm.rs`);
//! eo-app gives every palm it draws one of them. A new kind of palm is a new
//! record: nothing here or there names one.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The records, as shipped (the renderer's library key hashes them).
pub const DATA: &str = include_str!("../data/sf-palm-kinds-v1.json");

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Set with the command line, before the world and the props library are built.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// (`--grown-palms`) whether the palms are the grown ones.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// A frond's build: leaflets along a rachis, or segments of a fan on a petiole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Form {
    Pinnate,
    Fan,
}

/// The trunk's surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Bark {
    /// Diamond scars of the cut leaf bases.
    Diamond,
    /// Rings of fallen leaves' scars.
    Ringed,
    /// The leaf sheaths' brown fibre.
    Fibre,
}

/// One kind of palm. Metres, degrees, linear colours.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kind {
    pub id: String,
    /// The list's species that are this kind: the start of the name ("Genus species" or "Genus").
    pub names: Vec<String>,
    /// Keys of the file's `sources`.
    pub sources: Vec<String>,
    /// What no source gives, with why.
    pub inferred: Vec<String>,
    /// Which of `sources` gives each number that one gives, by the field's name.
    pub sourced: HashMap<String, String>,
    /// Every other field of the record: no source read gives it.
    pub unsourced: Vec<String>,
    /// The park specimen codes (eo-landmarks `vegetation::PARK_*`) drawn as this kind where no
    /// record names the plant's species.
    pub specimens: Vec<u8>,
    pub form: Form,
    /// Live fronds in the crown; a leaf's length (youngest and lowest the shortest: the rachis
    /// with its petiole, or a fan's petiole with what of the blade lies beyond it), the
    /// petiole's share of it and the longest spine on it. A fan is drawn as a petiole
    /// `petiole_share` of that long and a blade of radius `leaflet_m` on its end.
    pub fronds: u32,
    pub frond_m: [f32; 2],
    pub petiole_share: f32,
    pub spine_m: f32,
    /// The youngest and the oldest frond's angle over the level at its base, and how far
    /// each then bends down to its tip.
    pub elevation_deg: [f32; 2],
    pub arch_deg: [f32; 2],
    /// Dead fronds hanging under the crown.
    pub dead_fronds: u32,
    /// Pinnate: leaflets on each side of the rachis; fan: segments of the blade. Their longest
    /// length and width (the fan's blade radius is `leaflet_m`).
    pub leaflets: u32,
    pub leaflet_m: f32,
    pub leaflet_width_m: f32,
    /// Pinnate: the planes the leaflets stand in and the angle they spread over; fan:
    /// `plane_spread_deg` is the angle the segments spread over.
    pub planes: u32,
    pub plane_spread_deg: f32,
    /// The V: how far each side of the leaf stands up from flat.
    pub fold_deg: f32,
    /// Pinnate: the leaflets' angle forward from square to the rachis.
    pub rake_deg: f32,
    /// Fan: the share of the blade's radius that is joined, in its middle and at its two sides
    /// (0 for a pinnate leaf).
    pub split: [f32; 2],
    /// How far the leaflets' or segments' tips hang, as a share of their length.
    pub leaflet_droop: f32,
    pub stems: u32,
    pub trunk_d_m: f32,
    pub bark: Bark,
    /// The swelling of leaf bases under the crown, and the cut bases standing on it.
    pub boss_d_m: f32,
    pub boss_h_m: f32,
    pub boots: u32,
    /// The smooth green sheath column under the crown (0: none).
    pub crownshaft_m: f32,
    /// How far down the trunk the dead leaves' thatch hangs (0: none).
    pub skirt_m: f32,
    pub fruit_stalks: u32,
    pub fruit_m: f32,
    /// The share of the variants that carry fruit.
    pub female_share: f32,
    pub leaf: [f32; 3],
    pub old_leaf: [f32; 3],
    pub dead_leaf: [f32; 3],
    pub stem: [f32; 3],
    /// The tint of the bark's scanned or baked map.
    pub trunk: [f32; 3],
    pub boot: [f32; 3],
    pub fruit: [f32; 3],
    /// The variants: one at each of these heights (ground to the crown's top), in order.
    pub heights_m: Vec<f32>,
}

#[derive(Debug, serde::Deserialize)]
struct File {
    default: String,
    default_place: String,
    sources: HashMap<String, String>,
    kinds: Vec<Kind>,
}

/// The parsed records.
#[derive(Debug)]
pub struct Table {
    pub kinds: Vec<Kind>,
    pub sources: HashMap<String, String>,
    /// The kind of a species no record names.
    pub default: usize,
    /// The kind of a palm no list record stands near.
    pub default_place: usize,
}

impl Table {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let f: File = serde_json::from_str(text)?;
        let find = |id: &str| f.kinds.iter().position(|k| k.id == id).ok_or_else(|| anyhow::anyhow!("palm kinds: no record {id}"));
        let (default, default_place) = (find(&f.default)?, find(&f.default_place)?);
        for k in &f.kinds {
            anyhow::ensure!(k.heights_m.len() >= 4 && k.heights_m.windows(2).all(|w| w[0] < w[1]), "palm kind {}: at least four variant heights, rising", k.id);
            anyhow::ensure!(k.sources.iter().all(|s| f.sources.contains_key(s)), "palm kind {}: a source the file does not give", k.id);
            anyhow::ensure!(k.fronds > 0 && k.leaflets > 0 && k.stems > 0 && k.planes > 0, "palm kind {}: empty", k.id);
        }
        Ok(Self { default, default_place, sources: f.sources, kinds: f.kinds })
    }

    /// The record of a list species ("Phoenix canariensis :: Canary Island Date Palm"): the
    /// longest name that starts it.
    pub fn kind_of(&self, species: &str) -> usize {
        let mut best = (0, self.default);
        for (i, k) in self.kinds.iter().enumerate() {
            for n in &k.names {
                if n.len() > best.0 && species.starts_with(n.as_str()) {
                    best = (n.len(), i);
                }
            }
        }
        best.1
    }

    pub fn kind(&self, id: &str) -> Option<usize> {
        self.kinds.iter().position(|k| k.id == id)
    }

    /// The kind of a park specimen code; None for a code that is no palm.
    pub fn specimen(&self, code: u8) -> Option<usize> {
        self.kinds.iter().position(|k| k.specimens.contains(&code))
    }

    /// The models all the kinds' variants take.
    pub fn models(&self) -> u32 {
        self.kinds.iter().map(|k| k.heights_m.len() as u32).sum()
    }

    /// The models before `kind`'s first.
    pub fn first(&self, kind: usize) -> u32 {
        self.kinds[..kind].iter().map(|k| k.heights_m.len() as u32).sum()
    }

    /// Which variant of `kind` stands `height` m tall, and its uniform scale: of the two
    /// variants nearest in height, `draw` takes either when both reach it within
    /// `SHARE_SCALE`, so a row of one height is not one tree repeated.
    pub fn pick(&self, kind: usize, height: f32, draw: u32) -> (u32, f32) {
        let h = &self.kinds[kind].heights_m;
        let off = |v: usize| (height / h[v]).ln().abs();
        let mut order: Vec<usize> = (0..h.len()).collect();
        order.sort_by(|&a, &b| off(a).total_cmp(&off(b)));
        let near: Vec<usize> = order.iter().copied().filter(|&v| (SHARE_SCALE[0]..=SHARE_SCALE[1]).contains(&(height / h[v]))).collect();
        let v = if near.is_empty() { order[0] } else { near[draw as usize % near.len()] };
        (v as u32, (height / h[v]).clamp(SCALE[0], SCALE[1]))
    }
}

/// The scales at which a variant may stand for another height, so another variant than the
/// nearest is taken (INFERRED: a frond's length stays within the records' own range).
pub const SHARE_SCALE: [f32; 2] = [0.84, 1.18];
/// The uniform scale's limits (young palms below, the tallest records above).
pub const SCALE: [f32; 2] = [0.45, 1.35];

/// The shipped records.
pub fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| Table::parse(DATA).expect("sf-palm-kinds-v1.json"))
}

/// The places' grid (m).
const CELL_M: f64 = 16.0;
/// A drawn palm takes the kind of the list palm this near (m): the street walk moves a tree
/// from its surveyed point to its kerb slot.
pub const NEAR_M: f64 = 12.0;

/// Which kind of palm stands where: the list's palm records on the drawn plan.
#[derive(Debug, Default)]
pub struct Places {
    cells: HashMap<(i32, i32), Vec<([f64; 2], u8)>>,
}

impl Places {
    pub fn add(&mut self, at: [f64; 2], kind: usize) {
        self.cells.entry(((at[0] / CELL_M).floor() as i32, (at[1] / CELL_M).floor() as i32)).or_default().push((at, kind as u8));
    }

    /// The kind of the nearest record within `NEAR_M` of `(x, z)`, else `default_place`.
    pub fn kind_at(&self, x: f64, z: f64) -> usize {
        let (cx, cz) = ((x / CELL_M).floor() as i32, (z / CELL_M).floor() as i32);
        let mut best = (NEAR_M, table().default_place);
        for gx in cx - 1..=cx + 1 {
            for gz in cz - 1..=cz + 1 {
                for &(p, k) in self.cells.get(&(gx, gz)).map(Vec::as_slice).unwrap_or_default() {
                    let d = (p[0] - x).hypot(p[1] - z);
                    if d < best.0 {
                        best = (d, k as usize);
                    }
                }
            }
        }
        best.1
    }

    /// The props list's palms (`js.trees`, the form `palm`), each with the species of the
    /// DataSF record at its point (`sizes`, the list of eo-data `TreeSizes`).
    pub fn of_list(js: &crate::JsProps, sizes: &eo_data::tree_sizes::TreeSizes) -> Self {
        let (t, table) = (&js.trees, table());
        let palm = t.forms.iter().position(|f| f == "palm");
        let st = t.stride.max(3);
        let gs = eo_data::groundscale::scale();
        let mut out = Self::default();
        for d in t.data.chunks_exact(st).filter(|d| Some(d[2] as usize) == palm) {
            let at = [d[0] as f64 / 10.0, d[1] as f64 / 10.0];
            let kind = sizes.nearest(at[0] / gs, at[1] / gs, 1.5).map_or(table.default, |i| table.kind_of(&sizes.species[sizes.trees[i].species as usize]));
            out.add(at, kind);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_records_parse_and_name_the_citys_palms() {
        let t = table();
        assert!(t.kinds.len() >= 8);
        for k in &t.kinds {
            assert!(k.heights_m.len() >= 4, "{}", k.id);
            assert!(!k.sources.is_empty() && !k.inferred.is_empty(), "{}", k.id);
        }
        let of = |s: &str| t.kinds[t.kind_of(s)].id.as_str();
        assert_eq!(of("Phoenix canariensis :: Canary Island Date Palm"), "phoenix-canariensis");
        assert_eq!(of("Phoenix dactylifera :: Date Palm"), "phoenix-dactylifera");
        assert_eq!(of("Washingtonia robusta :: Mexican Fan Palm"), "washingtonia-robusta");
        assert_eq!(of("Washingtonia filifera :: California Fan Palm"), "washingtonia-filifera");
        assert_eq!(of("Arecastrum romanzoffianum :: Queen Palm"), "syagrus-romanzoffiana");
        assert_eq!(of("Lophostemon confertus :: Brisbane Box"), "washingtonia-robusta");
        assert_eq!(t.first(1), t.kinds[0].heights_m.len() as u32);
        assert_eq!(t.first(t.kinds.len()), t.models());
    }

    /// Every field of a record is either given by a named source or listed as not.
    #[test]
    fn every_field_is_sourced_or_listed_as_not() {
        let t = table();
        let file: serde_json::Value = serde_json::from_str(DATA).unwrap();
        let about = ["id", "names", "sources", "inferred", "sourced", "unsourced", "specimens"];
        for (k, raw) in t.kinds.iter().zip(file["kinds"].as_array().unwrap()) {
            for field in raw.as_object().unwrap().keys().filter(|f| !about.contains(&f.as_str())) {
                assert!(k.sourced.contains_key(field) != k.unsourced.contains(field), "{}: {field} is in neither list, or both", k.id);
            }
            assert!(k.sourced.values().all(|s| k.sources.contains(s)), "{}: a field's source the record does not list", k.id);
        }
    }

    #[test]
    fn a_palm_keeps_its_height_and_a_row_takes_more_than_one_variant() {
        let t = table();
        let k = t.kind("phoenix-canariensis").unwrap();
        let mut seen = std::collections::HashSet::new();
        for draw in 0..8 {
            let (v, s) = t.pick(k, 13.0, draw);
            assert!((t.kinds[k].heights_m[v as usize] * s - 13.0).abs() < 1e-4);
            assert!((SHARE_SCALE[0]..=SHARE_SCALE[1]).contains(&s));
            seen.insert(v);
        }
        assert!(seen.len() >= 2, "{seen:?}");
        // far under the shortest: the shortest, at the least scale.
        assert_eq!(t.pick(k, 1.0, 3), (0, SCALE[0]));
    }

    #[test]
    fn a_drawn_palm_takes_the_nearest_records_kind() {
        let mut p = Places::default();
        let k = table().kind("washingtonia-robusta").unwrap();
        p.add([100.0, 50.0], k);
        assert_eq!(p.kind_at(105.0, 55.0), k);
        assert_eq!(p.kind_at(140.0, 50.0), table().default_place);
    }
}
