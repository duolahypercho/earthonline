//! The hero street-tree species `--arbor` grows (first batch: the six most
//! planted in San Francisco's street-tree list after the date palm), their
//! habit as the growth rules read it.
//!
//! Sizes: each species' nominal height and crown diameter are the medians of
//! its genus class in the street-tree list the walk places (`props-js.json.gz`
//! `trees`, DataSF tkzw-k3nq, PDDL; crowns and heights as recorded): Platanus
//! 8.5 m / 4.8 m (q75 6.0 m), Tristaniopsis 8.0 / 3.0 (q75 4.8), Metrosideros
//! 10.2 / 4.8 (q75 6.3), Ficus 11.2 / 5.4 (q75 6.6), Lophostemon 9.4 / 4.2
//! (q75 6.0), Magnolia 7.6 / 3.0 (q75 4.4). A crown here sits between the median and
//! the upper quartile: a placed tree is scaled to its own recorded size (the
//! same size its ez form would draw), and a crown grown near the typical size
//! keeps its leaves near their true size. The trunk's parameters (its
//! diameter, flare, buttress lobes and bark) are in `trunk_params.rs`; which
//! species a surveyed tree draws as is `routing.rs`.
//!
//! Habits are from the sources the species table cites (eo-props
//! `sf-tree-species-v1.json`, the V2 table): NCSU Extension Gardener Plant
//! Toolbox, SelecTree (Cal Poly), Landcare Research's NZ Myrtaceae key, RHS,
//! Stanford's tree encyclopedia. The plane's pollard form is the legacy street
//! tree list's own class, not DataSF's: the list (`props-js.json.gz` `trees`,
//! written by the earlier browser version's exporter, `data.rs`) takes its trees
//! from DataSF but gives each a form class of the exporter's own, and 8,881 of
//! its 9,028 Platanus are "pollard" (147 "round"); the
//! DataSF inventory (tkzw-k3nq, `sf-tree-sizes.json.gz`) records species, DBH,
//! plot, site and planting date, and no form; the species table gives the
//! plane's pruning as "crown-raised". Angles and counts are modelling values
//! read from those descriptions, not measurements.

/// The hero species, in the leaf-card atlas's tile order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Taxon {
    LondonPlane = 0,
    WaterGum = 1,
    NzChristmasTree = 2,
    IndianLaurelFig = 3,
    BrisbaneBox = 4,
    SouthernMagnolia = 5,
}

pub const TAXA: [Taxon; 6] = [Taxon::LondonPlane, Taxon::WaterGum, Taxon::NzChristmasTree, Taxon::IndianLaurelFig, Taxon::BrisbaneBox, Taxon::SouthernMagnolia];

/// How the crown is built on the trunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Habit {
    /// Cut back every few years to knuckles on a few scaffold limbs, each knuckle a
    /// fist of straight shoots (SF's London planes).
    Pollard,
    /// A central leader to the top, limbs off it in tiers (`whorl` > 1) or a spiral.
    Leader { whorl: u32 },
    /// The trunk forks low into a few spreading scaffold limbs (deliquescent).
    Fork,
}

#[derive(Clone, Debug)]
pub struct ArborSpecies {
    pub taxon: Taxon,
    /// The leaf-card provenance's key for the species.
    pub key: &'static str,
    pub latin: &'static str,
    /// The street-tree list's genus class (`trees.species`).
    pub genus: &'static str,
    pub height_m: f64,
    /// Crown diameter.
    pub crown_m: f64,
    /// The crown's lowest leaves, as a share of the height.
    pub crown_base: f64,
    /// Where the crown is widest (share of the crown's own height), and its profile's
    /// superellipse exponents below and above that (2 an ellipse, higher boxier, lower pointed).
    pub widest: f64,
    pub bottom_p: f64,
    pub top_p: f64,
    pub habit: Habit,
    /// Stems from the ground, per variant (a multi-stemmed variant forks at the root).
    pub stems: [u32; 3],
    /// Where the trunk forks (Fork), the pollard's limbs leave (Pollard) or the leader's
    /// first limbs stand (Leader), as a share of the height.
    pub fork: f64,
    /// Scaffold limbs (range), their angle from the vertical (degrees, range), and how
    /// much their tips turn up per metre (negative: droop).
    pub limbs: (u32, u32),
    pub limb_rise_deg: (f64, f64),
    pub limb_up: f64,
    /// Second-order branches per metre of limb and their angle off it (degrees).
    pub branch_per_m: f64,
    pub branch_angle_deg: f64,
    /// Twigs per metre of second-order branch.
    pub twig_per_m: f64,
    /// The leafy shell: cards stand where the crown's normalised radius is over this.
    pub shell: f64,
    /// The crown's cover the near level aims for (opaque leaf area over its side silhouette;
    /// at least the ez rule's `minCover`): denser for the fig, more open for the plane.
    pub cover: f64,
    /// The crown's gaps (one to three holes where a limb was lost or cut back) at this share of
    /// their size: a card spray's reach to twice it, less in a dense evergreen's crown.
    pub gaps: f64,
    pub sources: &'static [&'static str],
}

/// The species' habits.
pub fn species(t: Taxon) -> &'static ArborSpecies {
    &SPECIES[t as usize]
}

static SPECIES: [ArborSpecies; 6] = [
    ArborSpecies {
        taxon: Taxon::LondonPlane,
        key: "london-plane",
        latin: "Platanus x hispanica",
        genus: "Platanus",
        height_m: 8.5,
        crown_m: 5.6,
        crown_base: 0.36,
        widest: 0.5,
        bottom_p: 2.4,
        top_p: 2.8,
        habit: Habit::Pollard,
        stems: [1, 1, 1],
        fork: 0.36,
        limbs: (4, 6),
        limb_rise_deg: (24.0, 42.0),
        limb_up: 0.02,
        branch_per_m: 0.0,
        branch_angle_deg: 0.0,
        twig_per_m: 1.6,
        shell: 0.22,
        cover: 4.8,
        gaps: 0.40,
        sources: &["https://plants.ces.ncsu.edu/plants/platanus-x-acerifolia/", "legacy street tree list props-js.json.gz (form 'pollard', the earlier browser version's exporter; DataSF tkzw-k3nq has no form)"],
    },
    ArborSpecies {
        taxon: Taxon::WaterGum,
        key: "water-gum",
        latin: "Tristaniopsis laurina",
        genus: "Tristaniopsis",
        height_m: 8.0,
        crown_m: 4.0,
        crown_base: 0.32,
        widest: 0.55,
        bottom_p: 2.0,
        top_p: 1.9,
        habit: Habit::Fork,
        stems: [1, 2, 2],
        fork: 0.3,
        limbs: (3, 4),
        limb_rise_deg: (14.0, 30.0),
        limb_up: 0.03,
        branch_per_m: 2.6,
        branch_angle_deg: 34.0,
        twig_per_m: 3.6,
        shell: 0.22,
        cover: 4.8,
        gaps: 0.38,
        sources: &["https://selectree.calpoly.edu/tree-detail/tristaniopsis-laurina", "https://anbg.gov.au/gnp/gnp10/tristaniopsis-laurina.html"],
    },
    ArborSpecies {
        taxon: Taxon::NzChristmasTree,
        key: "nz-christmas-tree",
        latin: "Metrosideros excelsa",
        genus: "Metrosideros",
        height_m: 9.5,
        crown_m: 6.2,
        crown_base: 0.25,
        widest: 0.45,
        bottom_p: 1.8,
        top_p: 2.2,
        habit: Habit::Fork,
        stems: [1, 2, 3],
        fork: 0.22,
        limbs: (4, 6),
        limb_rise_deg: (38.0, 58.0),
        limb_up: 0.06,
        branch_per_m: 2.6,
        branch_angle_deg: 38.0,
        twig_per_m: 3.2,
        shell: 0.24,
        cover: 5.2,
        gaps: 0.38,
        sources: &["https://keys.landcareresearch.co.nz/nzmyrtaceae/key/nzmyrtaceae/Media/Html/entities/Metrosideros_excelsa.htm", "https://www.rhs.org.uk/Plants/11097/wd/Details"],
    },
    ArborSpecies {
        taxon: Taxon::IndianLaurelFig,
        key: "indian-laurel-fig",
        latin: "Ficus microcarpa",
        genus: "Ficus",
        height_m: 10.5,
        crown_m: 6.4,
        crown_base: 0.3,
        widest: 0.55,
        bottom_p: 2.4,
        top_p: 2.6,
        habit: Habit::Fork,
        stems: [1, 1, 1],
        fork: 0.3,
        limbs: (4, 6),
        limb_rise_deg: (32.0, 50.0),
        limb_up: 0.04,
        branch_per_m: 3.0,
        branch_angle_deg: 36.0,
        twig_per_m: 3.5,
        shell: 0.25,
        cover: 5.3,
        gaps: 0.32,
        sources: &["https://plants.ces.ncsu.edu/plants/ficus-microcarpa/"],
    },
    ArborSpecies {
        taxon: Taxon::BrisbaneBox,
        key: "brisbane-box",
        latin: "Lophostemon confertus",
        genus: "Lophostemon",
        height_m: 9.5,
        crown_m: 5.0,
        crown_base: 0.32,
        widest: 0.45,
        bottom_p: 2.0,
        top_p: 1.7,
        // a street tree's dense oval crown of glossy evergreen leaves: its branches in
        // pseudo-whorls of two up the leader (in threes the crown stood in tiers with bare
        // trunk between), many short shoots, foliage well into the crown
        habit: Habit::Leader { whorl: 2 },
        stems: [1, 1, 1],
        fork: 0.30,
        limbs: (12, 16),
        limb_rise_deg: (36.0, 54.0),
        limb_up: 0.06,
        branch_per_m: 3.0,
        branch_angle_deg: 40.0,
        twig_per_m: 4.4,
        shell: 0.20,
        cover: 5.0,
        gaps: 0.35,
        sources: &["https://keys.landcareresearch.co.nz/nzmyrtaceae/key/nzmyrtaceae/Media/Html/entities/Lophostemon_confertus.htm", "https://trees.stanford.edu/ENCYC/TRIcon.htm"],
    },
    ArborSpecies {
        taxon: Taxon::SouthernMagnolia,
        key: "southern-magnolia",
        latin: "Magnolia grandiflora",
        genus: "Magnolia",
        height_m: 8.0,
        crown_m: 4.2,
        crown_base: 0.28,
        widest: 0.28,
        bottom_p: 2.0,
        top_p: 1.35,
        habit: Habit::Leader { whorl: 1 },
        stems: [1, 1, 1],
        fork: 0.28,
        limbs: (10, 14),
        limb_rise_deg: (55.0, 72.0),
        limb_up: 0.09,
        branch_per_m: 2.8,
        branch_angle_deg: 40.0,
        twig_per_m: 4.0,
        shell: 0.18,
        cover: 5.4,
        gaps: 0.32,
        sources: &["https://plants.ces.ncsu.edu/plants/magnolia-grandiflora/"],
    },
];
