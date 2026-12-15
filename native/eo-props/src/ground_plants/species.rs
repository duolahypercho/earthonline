//! The ground plants' species table (`data/sf-ground-plants-v1.json`, written
//! by `scripts/world-data/build-sf-ground-plants.py` with its NOTICE): one
//! parameter set per plant, every value a range the generator draws a variant
//! from. Which values are cited and which INFERRED is recorded per species in
//! the table (`sources`, `inferred`).

use serde::Deserialize;
use std::sync::OnceLock;

/// The table, compiled in (its digest is checked against its NOTICE by a test).
pub const TABLE_JSON: &str = include_str!("../../data/sf-ground-plants-v1.json");
pub const TABLE_NOTICE: &str = include_str!("../../data/sf-ground-plants-v1.NOTICE.txt");

/// How a plant grows (the generator has one growth rule per form).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Form {
    /// Petioles from a bulb, each with three heart-shaped leaflets (Oxalis).
    Trifoliate,
    /// Basal leaves radiating flat from a crown, flowers on scapes (dandelion, plantain).
    Rosette,
    /// Grass blades from a small base (annual bluegrass).
    Tuft,
    /// A low dome of moss shoots.
    Cushion,
    /// Dry leaves lying on the ground.
    Litter,
    /// Many low branched stems ending in flower clusters (sweet alyssum).
    Mat,
    /// Leafy stems from a base, flowers at their tops (sow-thistle, red valerian).
    Upright,
    /// Arching strap leaves in fans, umbels on tall scapes (agapanthus).
    Strap,
    /// Stems arching up from a base with flower spikes (salvia, lavender).
    Spikes,
    /// A branched woody shrub, leaves along every twig (rosemary, ceanothus).
    Mound,
    /// Fleshy stems ending in rosettes (aeonium).
    Succulent,
    /// A climbing patch on a wall (ivy).
    Vine,
    /// Not a plant: the soil and mulch of a planting bed.
    Bed,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Flower {
    /// cup, head, spike, panicle, cluster, umbel, axil, lavender, cyme.
    pub kind: String,
    /// Inflorescences (scapes, spikes, clusters) per plant.
    pub count: [f32; 2],
    /// Flowers drawn per inflorescence.
    pub florets: [f32; 2],
    /// A flower's (or head's, spike's, panicle's) size, m.
    pub size_m: [f32; 2],
    /// A scape's or stalk's length, m (0: none).
    pub scape_m: [f32; 2],
    pub petals: u32,
    pub srgb: Vec<[u8; 3]>,
    pub bloom_months: Vec<u8>,
    pub peak_months: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Species {
    pub id: String,
    pub latin: String,
    pub common: String,
    pub form: Form,
    pub uses: Vec<String>,
    pub height_m: [f32; 2],
    pub spread_m: [f32; 2],
    pub stems: [f32; 2],
    pub leaves: [f32; 2],
    pub leaf_len_m: [f32; 2],
    pub leaf_wid_m: [f32; 2],
    pub leaf_shape: String,
    pub leaf_srgb: Vec<[u8; 3]>,
    pub stem_srgb: [u8; 3],
    pub flower: Option<Flower>,
    pub lean_deg: f32,
    /// The variant colouring's lattice (m; divides the props' 32 m fine cell).
    pub cell_m: f32,
    /// The pool's size (variants baked).
    pub variants: u32,
    /// (the regional look, `region::Look::apply`; not in the table) the share of the
    /// leaves grown cured to straw, each leaf by its own draw. 0: none (the table's plant).
    #[serde(default)]
    pub dry_share: f32,
}

#[derive(Deserialize)]
struct File {
    species: Vec<Species>,
}

/// Every species, in table order (a species' index is its render range's place).
pub fn table() -> &'static [Species] {
    static T: OnceLock<Vec<Species>> = OnceLock::new();
    T.get_or_init(|| serde_json::from_str::<File>(TABLE_JSON).expect("sf-ground-plants-v1.json").species)
}

/// The species index of `id`.
pub fn index(id: &str) -> Option<usize> {
    table().iter().position(|s| s.id == id)
}

pub fn lin(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

pub fn lin3(c: [u8; 3]) -> [f32; 3] {
    c.map(lin)
}

/// Coarse redwood bark mulch and organic humus tones (sRGB) for sidewalk
/// planting beds (`Form::Bed`), spanning dark humus crevices to weathered
/// russet redwood bark chips without flat tan or near-black crushing.
pub const BED_MULCH_SRGB: [[u8; 3]; 5] = [
    [74, 52, 38],  // damp humus / dark aged redwood bark
    [94, 65, 45],  // coarse weathered russet redwood bark
    [62, 46, 34],  // deep organic mulch crevice
    [118, 82, 56], // sun-warmed fibrous cedar-redwood chip
    [84, 59, 42],  // rich loamy bark mulch earth
];

impl Species {
    pub fn native_grass(&self) -> bool {
        matches!(self.id.as_str(), "red-fescue" | "california-oatgrass")
    }

    /// Whether the plant is drawn with flowers at some time of year.
    pub fn flowers(&self) -> bool {
        self.flower.as_ref().is_some_and(|f| !f.bloom_months.is_empty())
    }

    /// The variants that flower (the first ones of the pool) and those that do not.
    pub fn bloom_pool(&self) -> u32 {
        if self.flowers() { self.variants * 2 / 3 } else { 0 }
    }

    pub fn used_for(&self, what: &str) -> bool {
        self.uses.iter().any(|u| u == what)
    }

    /// The share of plants in flower on day `day` of the year (1-365): the peak
    /// months' 0.85, the other bloom months' 0.45, none else, eased between
    /// the months' middles so a date step never flips a street at once.
    pub fn bloom_share(&self, day: f64) -> f32 {
        let Some(f) = self.flower.as_ref() else { return 0.0 };
        let month_share = |m: i32| {
            let m = (m.rem_euclid(12) + 1) as u8;
            if f.peak_months.contains(&m) {
                0.85
            } else if f.bloom_months.contains(&m) {
                0.45
            } else {
                0.0
            }
        };
        // month k (0-based) is centred on day 30.42 k + 15.2.
        let t = ((day - 1.0).rem_euclid(365.0) / (365.0 / 12.0)) - 0.5;
        let k = t.floor();
        let u = (t - k) as f32;
        let (a, b) = (month_share(k as i32), month_share(k as i32 + 1));
        a + (b - a) * u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_matches_its_notice_digest() {
        use sha2::Digest;
        let got: String = sha2::Sha256::digest(TABLE_JSON.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        assert!(TABLE_NOTICE.contains(&format!("sha256 {got}")), "sf-ground-plants-v1.json is not the file its NOTICE records (regenerate both with the script)");
    }

    #[test]
    fn every_species_reads_and_its_lattice_divides_the_fine_cell() {
        let t = table();
        assert!(t.len() >= 16);
        for s in t {
            assert!(s.height_m[0] <= s.height_m[1] && s.spread_m[0] <= s.spread_m[1], "{}", s.id);
            let n = 32.0 / s.cell_m;
            assert!((n - n.round()).abs() < 1e-4, "{}: cell {} m does not divide 32 m", s.id, s.cell_m);
            assert!(!s.leaf_srgb.is_empty() && s.variants >= 4, "{}", s.id);
        }
    }

    #[test]
    fn oxalis_flowers_january_to_april_and_not_in_summer() {
        let ox = &table()[index("oxalis").unwrap()];
        assert!(ox.bloom_share(60.0) > 0.6, "early March");
        assert!(ox.bloom_share(200.0) == 0.0, "July");
        let ag = &table()[index("agapanthus").unwrap()];
        assert!(ag.bloom_share(200.0) > 0.6 && ag.bloom_share(30.0) == 0.0);
    }
}
