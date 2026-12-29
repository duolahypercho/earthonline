//! The coastal tree stands, ground vegetation and hill rock placed on the
//! land-cover classes, slopes and aspects of the headlands, bluffs and the
//! Presidio. Pure rules: the app hands in a sampler of the drawn ground
//! ([`Site`]: height, normal, tone, cover, rock type) and gets back plants
//! ([`Plant`]); eo-render's props library has the models
//! (`props_lib2/vegetation_models.rs`).
//!
//! Two layers, both deterministic in world position (a hash of the lattice
//! cell, never of the camera or the call), so a tile planned twice is the same:
//!
//! * the coarse layer ([`plant_coarse`], per 128 m props tile): coastal trees
//!   where the land cover says tree outside the mapped woods (the mapped
//!   woods' trees come from the park-tree lattice, re-speciated by
//!   [`coastal_tree`]), coastal scrub shrubs, and rock outcrops on steep
//!   slopes and mapped bare rock;
//! * the fine layer ([`plant_fine`], per 32 m cell near the eye): grass
//!   bunches, short tufts and (in the bloom season) wildflower clumps.
//!
//! Sources for the rules (numbers that are not published are INFERRED):
//! * Presidio forest: planted 1880s-1940s; about 75,000 trees, five species
//!   90 % (Monterey cypress, Monterey pine, blue gum, blackwood acacia, coast
//!   redwood), blue gum nearly half (NPS Presidio Forest; Presidio Trust
//!   forestry fact sheet, June 2023). Shares here: blue gum 0.45, cypress
//!   0.30, pine 0.25 (INFERRED from those words; the acacia and redwood are
//!   not drawn), cypress dominant on the exposed bluffs within
//!   [`BLUFF_CYPRESS_M`] of the shore (INFERRED from "broad-spreading,
//!   especially on exposed headlands", conifers.org).
//! * Marin Headlands: "Cool, windy, foggy conditions keep the Headlands
//!   largely treeless"; coastal scrub of coyote brush, California sage and
//!   poison oak on steep rocky soils, darker in the gullies; grassland on the
//!   ridges (NPS Golden Gate, Scrublands and Prairies pages). So the
//!   land-cover "tree" class north of the strait is drawn as dense coastal
//!   scrub, not forest (the reference sheet's note that ESA WorldCover counts
//!   the dense scrub there as tree is UNVERIFIED against imagery).
//! * Wildflowers: annuals "carpet" the grasslands in spring; rain falls almost
//!   all between November and April (NPS Golden Gate, Prairies; Weather). The
//!   bloom window here is days [`BLOOM_DAYS`] (March to mid-June, INFERRED).
//! * Rock: radiolarian chert underlies about half the Marin Headlands (NPS,
//!   Chert), "prevailingly dull brownish red" (USGS Geolex, Ingleside chert);
//!   "blue-green serpentinite" and grey-green serpentine outcrops in the cliffs
//!   between Fort Point and Baker Beach (Presidio Trust, Marshall's Beach; NPS,
//!   Baker Beach and Serpentinite). Colours are the Munsell chips those words
//!   name (chert 10R 3/3 dusky red, serpentinite 5G 4/2 greyish green, the
//!   Franciscan sandstone elsewhere 5Y 5/2 olive grey), as sRGB, INFERRED.
//!
//! Scale: every plant and rock is drawn at its real (published) size, not at
//! the 1.25 height scale of the terrain under it, as every model in the game is
//! (`eo_data::groundscale`: the plan and the terrain heights are scaled, the
//! models stay real size). So a 16 m cypress on a Marin hill drawn 1.25 times
//! its real height reads a fifth smaller against the hill than in life; scaling
//! the vegetation with the terrain is the owner's call (the plan's rule 4). The
//! test `plants_stand_at_real_size` holds it.

/// What the drawn ground carries at a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    /// A mown park or garden lawn: nothing drawn above it (the trees are the park's).
    Lawn,
    /// Unmown grassland (open ground, coastal prairie).
    WildGrass,
    /// Coastal scrub (a mapped scrub or heath, the land cover's shrubland).
    Scrub,
    /// Marin's dense coastal scrub (the land cover's tree class north of the strait).
    TallScrub,
    /// Dune scrub (low, grey-green, open sand between).
    DuneScrub,
    /// A mapped wood: its trees come from the park-tree lattice; understorey here.
    WoodGreen,
    /// Tree cover outside the mapped woods (south of the strait): coastal trees here.
    Wood,
    /// Bare earth: sparse tufts, a few stones.
    Bare,
    /// Mapped bare rock: outcrops.
    Rock,
    /// A face too steep for sand that the beach's sand tone runs up (Baker
    /// Beach's and Marshall's cliffs): outcrop with scrub between.
    Cliff,
}

/// The rock a slope is cut in (its colour). The app reads it from the city's bedrock
/// map where a bedrock unit is mapped (`--no-city-lithology`: the boxes alone; eo-data
/// `lithology`, Docs/HILLS-PLAN.md H7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lithology {
    Chert,
    Serpentinite,
    Sandstone,
    /// Franciscan greenstone (altered pillow basalt), as the bedrock map has it on the
    /// city's hills.
    Greenstone,
}

/// The drawn ground at a point, as the app samples it.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    /// The drawn ground's height (m).
    pub y: f64,
    /// The drawn ground's unit normal.
    pub normal: [f64; 3],
    /// The ground's own colour there (linear), what a grass blade takes.
    pub ground: [f32; 3],
    /// What grows there; None: nothing (paved, built, water, sand, a footprint).
    pub cover: Option<Cover>,
    pub lithology: Lithology,
    /// Distance to the shoreline (m), for the bluff cypress.
    pub shore_m: f64,
    /// Ground curvature: positive in hollows and gullies (m of height below
    /// the mean of a ring 12 m out), negative on ridges.
    pub hollow_m: f64,
}

impl Site {
    /// Slope angle (degrees).
    pub fn slope_deg(&self) -> f64 {
        self.normal[1].clamp(-1.0, 1.0).acos().to_degrees()
    }
    /// The ground's gradient (dy/dx, dy/dz), held under 3.9 (75 degrees).
    pub fn grad(&self) -> [f32; 2] {
        let ny = self.normal[1].max(0.25);
        [(-self.normal[0] / ny).clamp(-3.9, 3.9) as f32, (-self.normal[2] / ny).clamp(-3.9, 3.9) as f32]
    }
    /// How much the slope faces north (+1 a north face, -1 south; 0 flat or east/west).
    pub fn north(&self) -> f64 {
        // world z points south: a north-facing slope's normal has -z.
        let h = (self.normal[0] * self.normal[0] + self.normal[2] * self.normal[2]).sqrt();
        if h < 1e-6 { 0.0 } else { -self.normal[2] / h * h.min(0.7) / 0.7 }
    }
}

/// Park bank and woodland forms in shared render-library order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BankForm { Cattail, Willow, Fern, Rush }

/// What a plant is (the app maps it to a render model).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `eo_props::eztree::COASTAL_TREES[i]`: 0 cypress, 1 pine, 2 blue gum, then the hill
    /// parks' own ([`TREE_SPECIES`]: 3 blue gum of a stand, 4 wind-shorn cypress, 5 old pine,
    /// 6 windbreak cypress, 7 coast live oak, 8 multi-stem live oak, 9 blackwood acacia,
    /// 10 arroyo willow).
    Tree(u8),
    /// `COASTAL_SHRUBS[i]`: 0 coyote brush, 1 California sagebrush.
    Shrub(u8),
    Grass,
    Tuft,
    /// 0 yellow, 1 violet.
    Flower(u8),
    /// A cultivated annual in the mapped Conservatory carpet beds.
    Bedding(u8),
    /// A strip of clipped turf along a maintained lawn edge.
    CutTurf,
    /// Small tillers on the eroded margins of the running track.
    WornTurf(u8),
    Verge(crate::park_verge_life::Form),
    /// Inferred flowering colony beside North Lake.
    SeepMonkeyflower(u8),
    /// A measured portion of the low Polo Fields canopy.
    TeaTree(u8),
    /// A foraging Anna's hummingbird beside a patch of flowers.
    Hummingbird,
    /// Upright resting or swimming mallard, drake (0) or hen (1).
    Mallard(u8),
    /// One of the rock shapes (0, 1 bedded).
    Rock(u8),
    /// A meadow patch (`--no-grass2` off): one of [`MEADOW_SWARD`] .. [`MEADOW_THATCH`].
    Meadow(u8),
    /// Curated botanical park specimen (`--no-dolores-foliage` off): [`PARK_FAN_PALM_STOUT`] .. [`PARK_FLAX_AGAVE`].
    ParkSpecimen(u8),
    Bank(BankForm),
    /// A second branching specimen of the indicated coastal species.
    ForkedTree(u8),
}

/// Curated park botanical specimen indices (`Kind::ParkSpecimen`, `vegetation_models::V_SPECIMEN`).
pub const PARK_FAN_PALM_STOUT: u8 = 0;
pub const PARK_FAN_PALM_TALL: u8 = 1;
pub const PARK_DATE_PALM: u8 = 2;
pub const PARK_BLOSSOM_TREE: u8 = 3;
pub const PARK_SHRUB_HEDGE: u8 = 4;
pub const PARK_FLAX_AGAVE: u8 = 5;
pub const PARK_FAN_PALM_STOUT_B: u8 = 6;
pub const PARK_FAN_PALM_MED: u8 = 7;
pub const PARK_EUCALYPTUS_WEEPING: u8 = 8;
pub const PARK_FAN_PALM_STOUT_C: u8 = 9;
pub const PARK_SPECIMENS: u8 = 10;

/// One placed plant or rock.
#[derive(Clone, Copy, Debug)]
pub struct Plant {
    pub kind: Kind,
    pub pos: [f64; 3],
    pub yaw: f64,
    pub scale: [f32; 3],
    /// Uniform in [0, 1): the order the GPU thins it in with distance.
    pub rank: f32,
    /// Linear colour multiplier on the model (the shader packs it sRGB x 4).
    pub tint: [f32; 3],
    /// The ground's gradient under it (dy/dx, dy/dz): everything but the trees
    /// is sheared onto its slope by the shader (props_types.wgsl `pr_veg_grad`).
    pub grad: [f32; 2],
    /// The grass blades' tip colour (the lamp word's alpha, props_draw.wgsl): [`TIP_NONE`]
    /// none (every other plant, and `--no-grass-color-variety`), else [`meadow_tip`].
    pub tip: u8,
}

/// The kill switches this module's plants answer to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Switches {
    /// `--no-coastal-trees`: the mapped woods keep the park species; no coastal stands.
    pub coastal_trees: bool,
    /// `--no-ground-cover`: no grass, tufts, flowers or scrub.
    pub ground_cover: bool,
    /// `--no-hill-rock`: no rock outcrops.
    pub hill_rock: bool,
}

impl Switches {
    pub const ALL: Switches = Switches { coastal_trees: true, ground_cover: true, hill_rock: true };
    pub const NONE: Switches = Switches { coastal_trees: false, ground_cover: false, hill_rock: false };

    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-gg2-vegetation") {
            return Self::NONE;
        }
        Switches { coastal_trees: !has("--no-coastal-trees"), ground_cover: !has("--no-ground-cover"), hill_rock: !has("--no-hill-rock") }
    }

    pub fn any(&self) -> bool {
        self.coastal_trees || self.ground_cover || self.hill_rock
    }
}

/// The switches of this process (read once from the command line).
pub fn switches() -> Switches {
    static S: std::sync::OnceLock<Switches> = std::sync::OnceLock::new();
    *S.get_or_init(|| Switches::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// The switch names (eo-app accepts them; `--no-hill-rock`, which `Switches`
/// also reads, is in `hill_rock::SWITCHES`).
pub const SWITCHES: &[&str] = &["--no-gg2-vegetation", "--no-coastal-trees", "--no-ground-cover"];

/// The coastal-vegetation track's switch names (the roll-up first); eo-app
/// accepts these names and [`Gg3::from_args`] resolves them.
pub const GG3_SWITCHES: &[&str] = &["--no-gg3-vegetation", "--no-naip-planting", "--no-cliff-rock-cover", "--no-far-species", "--no-far-tree-light", "--no-bloom-date", "--no-grass-color-variety"];

/// The round-3 vegetation features, each with its `--no-` switch
/// ([`GG3_SWITCHES`]); `--no-gg3-vegetation` (or `--no-gg3`) turns them all off,
/// which restores the round-2 planting and far trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gg3 {
    /// `--no-naip-planting`: where scrub, trees and grass stand from the 0.6 m NAIP image ([`naip_class`]).
    pub naip_planting: bool,
    /// `--no-cliff-rock-cover`: no plant on a cliff over a beach, mapped bare rock or a sand cliff ([`plantable`]).
    pub cliff_rock_cover: bool,
    /// `--no-far-species`: the far trees take the near tier's coastal species and forms.
    pub far_species: bool,
    /// `--no-far-tree-light`: the far tree cards lit as a leaf volume (sphere normal from the eye, leaf transmission).
    pub far_tree_light: bool,
    /// `--no-bloom-date`: the cited bloom window ([`BLOOM_DAYS_CITED`]) and the flower heads in their own colour.
    pub bloom_date: bool,
    /// `--no-grass-color-variety`: the meadow's colour mosaic ([`meadow_tint`]): off, every
    /// bunch takes the ground's tone with the round-2 +-28 % value and cast.
    pub grass_color_variety: bool,
}

impl Gg3 {
    pub const ALL: Gg3 = Gg3 { naip_planting: true, cliff_rock_cover: true, far_species: true, far_tree_light: true, bloom_date: true, grass_color_variety: true };
    pub const NONE: Gg3 = Gg3 { naip_planting: false, cliff_rock_cover: false, far_species: false, far_tree_light: false, bloom_date: false, grass_color_variety: false };

    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-gg3-vegetation") || has("--no-gg3") {
            return Self::NONE;
        }
        Gg3 {
            naip_planting: !has("--no-naip-planting"),
            cliff_rock_cover: !has("--no-cliff-rock-cover"),
            far_species: !has("--no-far-species"),
            far_tree_light: !has("--no-far-tree-light"),
            bloom_date: !has("--no-bloom-date"),
            grass_color_variety: !has("--no-grass-color-variety"),
        }
    }
}

/// The second grass pass's switch names (the roll-up first); eo-app accepts
/// them, [`Grass2::from_args`] reads them. `--no-grass2` restores the first
/// pass's meadow (`--no-grass-color-variety` on, bunches and tufts on the
/// ground tone).
pub const GRASS2_SWITCHES: &[&str] = &["--no-grass2", "--no-meadow-cover", "--no-meadow-types", "--no-blade-shading"];

/// The second grass pass's features, each with its `--no-` switch ([`GRASS2_SWITCHES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grass2 {
    /// `--no-meadow-cover`: a meadow patch (a matted thatch and short-sward mat
    /// with blades over it) in every 1 m cell of grass and scrub cover, in place
    /// of the scattered bunches and tufts ([`plant_meadow`]).
    pub cover: bool,
    /// `--no-meadow-types`: the local types (wild oats, fescue tussocks, clover
    /// and forbs, ice plant, thatch) placed by slope, aspect, bluff edge and
    /// scrub, and low scrub mounds in the scrub's gaps; off, every patch is sward.
    pub types: bool,
    /// `--no-blade-shading`: the blades' leaf optics in props_draw.wgsl
    /// (transmission, midrib and curl normals, clump occlusion, waxy sheen).
    pub blade_shading: bool,
}

impl Grass2 {
    pub const ALL: Grass2 = Grass2 { cover: true, types: true, blade_shading: true };
    pub const NONE: Grass2 = Grass2 { cover: false, types: false, blade_shading: false };

    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-grass2") {
            return Self::NONE;
        }
        Grass2 { cover: !has("--no-meadow-cover"), types: !has("--no-meadow-types"), blade_shading: !has("--no-blade-shading") }
    }
}

/// The second grass pass's switches of this process (read once from the command line).
pub fn grass2() -> Grass2 {
    static S: std::sync::OnceLock<Grass2> = std::sync::OnceLock::new();
    *S.get_or_init(|| Grass2::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// The third grass pass's switch names (the roll-up first); eo-app accepts
/// them, [`Grass3::from_args`] reads them. `--no-grass3` restores the second
/// pass's output. Every feature acts inside the second pass's meadow cover
/// (`--no-meadow-cover` or `--no-grass2` leave nothing for it to change).
pub const GRASS3_SWITCHES: &[&str] = &["--no-grass3", "--no-scrub-mounds", "--no-scrub-bloom", "--no-bare-ground", "--no-meadow-breakup", "--no-mat-free-meadow", "--no-dolores-foliage"];

/// The near-plant detail pass's switch names (the roll-up first); eo-app
/// accepts them, [`PlantDetail::from_args`] reads them. `--no-plant-detail`
/// restores every plant below as it was drawn before 2026-12-09 (the owner's
/// "all leaves are too flat" at the North Lake bank).
pub const PLANT_DETAIL_SWITCHES: &[&str] = &[
    "--no-plant-detail",
    "--fern-pinnae",
    "--no-fern-pinnae",
    "--ivy-albedo",
    "--no-ivy-albedo",
    "--verge-bark",
    "--no-verge-bark",
    "--bank-casters",
    "--no-bank-casters",
    "--shrub-leaves",
    "--no-shrub-leaves",
    "--plant-cast-rule",
    "--no-plant-cast-rule",
    "--plant-bark",
    "--no-plant-bark",
];

/// The near-plant detail pass's features, each opt-in by its own switch with its `--no-` form
/// (S16; [`PLANT_DETAIL_SWITCHES`]). Every one but the plant cast rule changes only
/// the plant models the render library cooks (eo-render props_lib2) or the bank
/// plants' sizes, and `PropLibrary::key_with` hashes that set ([`Self::key`]); the
/// cast rule is read by the props cull each frame and changes no cooked model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlantDetail {
    /// `--no-fern-pinnae`: the sword fern (`BankForm::Fern`) carries the
    /// species' own pinnae (size, count and outline from the published flora
    /// description, each pinna with its own bent normals), slim rachises,
    /// curled croziers, and the bank and woodland ferns stand at their real
    /// frond length; off, the broad grass-blade pinnae and the 2.7x instances.
    pub fern_pinnae: bool,
    /// `--no-ivy-albedo`: the woodland ivy mats take the ivy row of the
    /// ground-plants table (`sf-ground-plants-v1.json`) for their leaf colour
    /// and a tint centred on 1; off, the near-black hand-set greens.
    pub ivy_albedo: bool,
    /// `--no-verge-bark`: the verge roots and fallen logs draw the scanned
    /// bark of the vegetation atlas on tapered limbs; off, flat pale tubes.
    pub verge_bark: bool,
    /// `--no-bank-casters`: bank ferns and mossy root flares cast into the
    /// near sun cascade, so the ground under them is shaded; off, no shadow.
    pub bank_casters: bool,
    /// `--shrub-leaves` (opt-in, off in every look): coyote brush's near
    /// level is leaves on twigs instead of photo cards (the sage keeps its
    /// cards). Held back on 2026-12-09: in the play look at the North Lake bank
    /// the near level drew as a dark solid mass with thick, blunt shoots, worse
    /// than the cards (vegetation-fix-evidence pairs-r2 lake-bank-0, -6).
    pub shrub_leaves: bool,
    /// `--no-plant-cast-rule` (G2, the plant slice of the vegetation plan's
    /// V2a): every plant model whose own table casts into no sun cascade (ivy,
    /// the verge's grasses and herbs, the tea-tree hedge, turf, grass bunches,
    /// tufts, wildflowers, meadows, ground plants) casts into the near one once
    /// its drawn height reaches two of that cascade's texels over the height its
    /// receiver bias hides (eo-render props_lib2 `plant_cast_h0`, props_cull.wgsl
    /// `pr_plant_casts`); plants standing in water (cattail, rush) never. Off,
    /// each model casts as its own table says.
    pub plant_cast_rule: bool,
    /// `--plant-bark` (opt-in, off in every look until its blind rounds pass): one
    /// procedural-wood path (eo-render props_lib2/wood.rs, the vegetation plan's G4) for the
    /// bank willow's limbs and wands, the verge's roots and fallen logs (where `--verge-bark`
    /// draws them) and the Polo Field tea-tree hedge's stems: each limb one welded surface, the atlas's scanned bark in
    /// metres with a radius floor, the wind weights written, the tint of the plant's bark
    /// class measured on photographs; off, each keeps its wood as drawn before.
    pub plant_bark: bool,
}

impl PlantDetail {
    pub const ALL: PlantDetail =
        PlantDetail { fern_pinnae: true, ivy_albedo: true, verge_bark: true, bank_casters: true, shrub_leaves: true, plant_cast_rule: true, plant_bark: true };
    pub const NONE: PlantDetail =
        PlantDetail { fern_pinnae: false, ivy_albedo: false, verge_bark: false, bank_casters: false, shrub_leaves: false, plant_cast_rule: false, plant_bark: false };

    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-plant-detail") {
            return Self::NONE;
        }
        // (S16) every part off unless its own switch, the last of `--<part>` and `--no-<part>`
        // deciding, until its captures, bench and gate.
        let last = |on: &str, off: &str| {
            args.iter()
                .rev()
                .find_map(|a| if a == on { Some(true) } else if a == off { Some(false) } else { None })
                .unwrap_or(false)
        };
        PlantDetail {
            fern_pinnae: last("--fern-pinnae", "--no-fern-pinnae"),
            ivy_albedo: last("--ivy-albedo", "--no-ivy-albedo"),
            verge_bark: last("--verge-bark", "--no-verge-bark"),
            bank_casters: last("--bank-casters", "--no-bank-casters"),
            shrub_leaves: last("--shrub-leaves", "--no-shrub-leaves"),
            plant_cast_rule: last("--plant-cast-rule", "--no-plant-cast-rule"),
            plant_bark: last("--plant-bark", "--no-plant-bark"),
        }
    }

    /// The set as bytes, for cache keys: the parts the library cooks (the plant cast
    /// rule is a cull switch and cooks the same models on and off; `plant_bark` is
    /// keyed on its own by eo-render `PropLibrary::key_with`, so with it off the key
    /// is as before).
    pub fn key(self) -> [u8; 5] {
        [self.fern_pinnae as u8, self.ivy_albedo as u8, self.verge_bark as u8, self.bank_casters as u8, self.shrub_leaves as u8]
    }
}

/// The near-plant detail switches of this process (read once from the command line).
pub fn plant_detail() -> PlantDetail {
    static S: std::sync::OnceLock<PlantDetail> = std::sync::OnceLock::new();
    *S.get_or_init(|| PlantDetail::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// A western sword fern's (*Polystichum munitum*) leaf, petiole and blade: arching, 5-18 dm
/// (Flora of North America vol. 2,
/// http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=200004619).
pub const SWORD_FERN_LEAF_M: [f32; 2] = [0.5, 1.8];

/// The bank fern model's (`BankForm::Fern`, eo-render `vegetation_models.rs`) shortest and
/// longest frond at instance scale 1 over its three levels (its centre line, crown to tip);
/// a test there keeps this in step with the model.
pub const FERN_MODEL_FROND_M: [f32; 2] = [0.4196, 1.0945];

/// The per-axis instance scales the sword fern is drawn between under the near-plant pass:
/// at the low end the model's shortest frond ([`FERN_MODEL_FROND_M`]) is the published
/// leaf's shortest ([`SWORD_FERN_LEAF_M`]), at the high end its longest the longest. A line
/// scaled by (x, y, z) is at least its least axis and at most its greatest times its own
/// length, so with every axis in here each drawn frond is inside 5-18 dm.
pub const SWORD_FERN_SCALE: [f32; 2] = [SWORD_FERN_LEAF_M[0] / FERN_MODEL_FROND_M[0], SWORD_FERN_LEAF_M[1] / FERN_MODEL_FROND_M[1]];

/// A sword fern instance's scale under the near-plant pass. With `fern_pinnae` each axis `k`
/// is mapped linearly from its placement's own range `range[k]` (the scale its noises give
/// at 0 and at 1) onto [`SWORD_FERN_SCALE`], so every frond drawn stays inside the published
/// leaf while the ferns keep their order and spread of sizes (a hard clamp piled most of
/// them on one size). Without (`--no-fern-pinnae`), the scale as given.
pub fn sword_fern_scale(scale: [f32; 3], range: [[f32; 2]; 3], detail: PlantDetail) -> [f32; 3] {
    if !detail.fern_pinnae {
        return scale;
    }
    let [lo, hi] = SWORD_FERN_SCALE;
    std::array::from_fn(|k| {
        let [a, b] = range[k];
        // (the clamp only for the f32 rounding of a noise at its ends.)
        lo + (hi - lo) * ((scale[k] - a) / (b - a)).clamp(0.0, 1.0)
    })
}

/// A test's check that the sword ferns' scales `scales` under the near-plant pass keep their
/// variety: every axis inside [`SWORD_FERN_SCALE`]; at most 1 % of them share one scale (the
/// hard clamp put 21-26 % on one); no tenth of the range holds more than 25 % of an axis (the
/// clamp put 57-68 % on one end); the middle 90 % of their mean scale spans at least half
/// the range; and the fronds drawn reach both ends of the published leaf (the model's
/// shortest frond at its least axis within 2 % of 5 dm, its longest at its greatest axis
/// within 2 % of 18 dm).
#[cfg(test)]
pub(crate) fn assert_sword_fern_sizes_vary(scales: &[[f32; 3]], what: &str) {
    let [lo, hi] = SWORD_FERN_SCALE;
    let n = scales.len();
    assert!(n > 100, "{what}: {n} ferns");
    for s in scales {
        assert!(s.iter().all(|v| (lo - 1e-6..=hi + 1e-6).contains(v)), "{what}: {s:?}");
    }
    let mut counts = std::collections::HashMap::new();
    for s in scales {
        *counts.entry(s.map(f32::to_bits)).or_insert(0usize) += 1;
    }
    let same = counts.values().copied().max().unwrap_or(0);
    assert!(same * 100 <= n, "{what}: {same} of {n} ferns share one scale");
    for k in 0..3 {
        let mut bins = [0usize; 10];
        for s in scales {
            bins[(((s[k] - lo) / (hi - lo) * 10.0) as usize).min(9)] += 1;
        }
        assert!(bins.iter().all(|&b| b * 4 <= n), "{what}: axis {k} tenths {bins:?}");
    }
    let mut mean: Vec<f32> = scales.iter().map(|s| (s[0] + s[1] + s[2]) / 3.0).collect();
    mean.sort_by(f32::total_cmp);
    let (p05, p95) = (mean[n / 20], mean[n - 1 - n / 20]);
    assert!(p95 - p05 >= 0.5 * (hi - lo), "{what}: mean scale 5-95 % {p05}..{p95}");
    let shortest = scales.iter().map(|s| FERN_MODEL_FROND_M[0] * s.iter().copied().fold(f32::MAX, f32::min)).fold(f32::MAX, f32::min);
    let longest = scales.iter().map(|s| FERN_MODEL_FROND_M[1] * s.iter().copied().fold(0.0, f32::max)).fold(0.0, f32::max);
    assert!(shortest <= 1.02 * SWORD_FERN_LEAF_M[0] && longest >= 0.98 * SWORD_FERN_LEAF_M[1], "{what}: fronds {shortest}..{longest} m");
}

/// Kill switch restoring Mission Dolores Park's legacy random tree lattice without curated
/// OSM/DataSF palms, mature perimeter groves, or playground border plantings.
pub const DOLORES_FOLIAGE_SWITCH: &str = "--no-dolores-foliage";

/// Whether curated Mission Dolores Park foliage is active (`--no-dolores-foliage` not set).
pub fn dolores_foliage() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !std::env::args().any(|a| a == DOLORES_FOLIAGE_SWITCH))
}

/// Kill switch restoring the curated Dolores palms as drawn before 2026-12-09: the rows of
/// [`DOLORES_PARK_PLANTS`] that [`DOLORES_PALM_RECORDS`] corrects keep their hand-set kind and
/// scale, and the park's stout fan palms keep their dry-thatch skirt (eo-render
/// `vegetation_models.rs`; `PropLibrary::key_with` hashes the switch).
pub const DOLORES_PALM_RECORDS_SWITCH: &str = "--no-dolores-palm-records";

/// Whether the Dolores palm rows follow their records (`--no-dolores-palm-records` not set).
pub fn dolores_palm_records() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !std::env::args().any(|a| a == DOLORES_PALM_RECORDS_SWITCH))
}

/// The third grass pass's features, each with its `--no-` switch ([`GRASS3_SWITCHES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grass3 {
    /// `--no-scrub-mounds`: lumpy coastal scrub mounds (coyote brush, California
    /// sagebrush, bush lupine; 0.5-1.5 m tall, leaf clumps) where the land cover
    /// and the NAIP image show scrub and on the Marin headland's seaward slopes
    /// ([`scrub_share`], [`MEADOW_COYOTE`] ..).
    pub scrub: bool,
    /// `--no-scrub-bloom`: in the bloom window the bush lupine mounds carry
    /// their yellow flower spikes, the lupines grouped in stands (off: coyote brush there).
    pub bloom: bool,
    /// `--no-bare-ground`: eroded ground (steep faces and red-brown soil in the
    /// NAIP image, [`bare_soil`]) stays bare red-brown soil with sparse grass
    /// instead of carrying the meadow; the terrain draws its soil there.
    pub bare: bool,
    /// `--no-meadow-breakup`: the meadow's type and cure fields domain-warped into
    /// irregular shapes and mixed at their edges, the patch levels' distances
    /// jittered per patch (no level band across the view) and the mats' rims
    /// lobed so the terrain's tone shows between them.
    pub breakup: bool,
    /// `--no-mat-free-meadow`: the meadow and bare-soil patches draw no ground
    /// disc ("mat") under their blades; the terrain under them is the meadow's
    /// floor. Each mat was an opaque disc about 1.9 m across in its own
    /// colour, darkened to 0.6 within 5-26 m of the eye: on a slope the mats
    /// overlapped as dark plates with hard rims (the hills loop's A/B,
    /// Docs/HILLS-PLAN.md stage H1). The bluff patches'
    /// (buckwheat, bluff herbs) mats go too.
    pub mats_free: bool,
}

impl Grass3 {
    pub const ALL: Grass3 = Grass3 { scrub: true, bloom: true, bare: true, breakup: true, mats_free: true };
    pub const NONE: Grass3 = Grass3 { scrub: false, bloom: false, bare: false, breakup: false, mats_free: false };

    pub fn from_args(args: &[String]) -> Self {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-grass3") {
            return Self::NONE;
        }
        Grass3 { scrub: !has("--no-scrub-mounds"), bloom: !has("--no-scrub-bloom"), bare: !has("--no-bare-ground"), breakup: !has("--no-meadow-breakup"), mats_free: !has("--no-mat-free-meadow") }
    }
}

/// The third grass pass's switches of this process (read once from the command
/// line), with the second pass's meadow cover they act in.
pub fn grass3() -> Grass3 {
    static S: std::sync::OnceLock<Grass3> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let g = Grass3::from_args(&std::env::args().collect::<Vec<_>>());
        if grass2().cover { g } else { Grass3::NONE }
    })
}

/// (Docs/HILLS-PLAN.md stage H6b) The switch that keeps the city's hill parks on the
/// third pass's short meadow patches instead of the annual grassland's standing canopy
/// ([`MEADOW_ANNUAL`]); eo-app accepts it, [`city_grass`] reads it.
pub const CITY_GRASS_SWITCH: &str = "--no-city-grass";

/// Whether this process plants the city's annual grassland ([`CITY_GRASS_SWITCH`] not
/// given; read once from the command line). The app's planting context passes it on
/// ([`Extra::annual`]).
pub fn city_grass() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !std::env::args().any(|a| a == CITY_GRASS_SWITCH))
}

/// The round-3 switches of this process (read once from the command line).
pub fn gg3() -> Gg3 {
    static S: std::sync::OnceLock<Gg3> = std::sync::OnceLock::new();
    *S.get_or_init(|| Gg3::from_args(&std::env::args().collect::<Vec<_>>()))
}

/// Whether a cover carries plants (`--no-cliff-rock-cover`: every cover but a
/// lawn does, as in round 2). A cliff over a beach (eo-app's cliff band, the
/// ground the sand limit takes from the beach: steeper than
/// `ground_cover::SAND_SLOPE_MAX`) and mapped bare rock are rock cover: the
/// rock layer dresses them, nothing grows on them. Sand, paving, paths,
/// buildings and water never reach here (the site is None there).
pub fn plantable(cover: Cover, g3: Gg3) -> bool {
    match cover {
        Cover::Lawn => false,
        Cover::Cliff | Cover::Rock => !g3.cliff_rock_cover,
        _ => true,
    }
}

/// The bloom window, days of the year, before `--no-bloom-date` (round 2's,
/// INFERRED from the NPS words "spring"; March to mid-June).
pub const BLOOM_DAYS: (f64, f64) = (60.0, 170.0);
/// The bloom window of the headlands' spring wildflowers, days of the year:
/// 1 March to 31 May. The California Native Plant Society's Calscape pages
/// (read 18 Nov 2026) give California poppy (Eschscholzia californica)
/// flowers "from February to September, though primarily in spring" and sky
/// lupine (Lupinus nanus) the season "Spring, Summer"; the window is the
/// spring both share, taken as the meteorological spring, March to May
/// (INFERRED: the month bounds of "spring"; the Jepson eFlora treatments
/// could not be re-read past their bot check). The poppy's tail past May is
/// sparse on the summer-dry headlands and is not drawn.
pub const BLOOM_DAYS_CITED: (f64, f64) = (60.0, 151.0);

/// How much of a 0.6 m NAIP box is tall woody canopy (scrub, tree crowns),
/// low cover (grass, herbs; the summer image's cured annual grass), and bare
/// ground (paving, rock, sand, eroded soil): shares of the pixels it could
/// read (shadow and water are left out).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Naip {
    pub canopy: f32,
    pub low: f32,
    pub bare: f32,
    /// The part of `low` that passed the green test (bright, green over red):
    /// in the summer image the annual grass has cured, so a bright green pixel
    /// on the headlands is sunlit evergreen scrub (coyote brush, lupine) that the
    /// canopy rule misses (its misses are "sunlit scrub brighter than 0.38").
    pub lush: f32,
    /// Red-brown soil: the pixels that are not green, red over green by
    /// [`NAIP_SOIL_RG`] and not pale ([`NAIP_BARE_V`]): eroded Tamalpais soil
    /// (5YR hue), where cured grass is a yellower tan (red near green).
    pub soil: f32,
    /// Warm bare ground: not green and red over green by [`NAIP_WARM_RG`]
    /// (thin, eroded soil showing through; on a knoll top, [`bare_soil`]).
    pub warm: f32,
    /// The pixels clearly green (excess green over [`NAIP_GREEN_STRICT`] of the
    /// chromatic sum and green over red), at any brightness: living leaves (the
    /// second flora pass's knoll: `crate::flora2::knoll`).
    pub green: f32,
}

/// Red over green past which a non-green pixel is warm (soil showing): over
/// the cured grass's median (1.00) by its spread; the headland knoll tops the
/// photographs show bare read 1.08-1.14 in the image (probed). INFERRED.
pub const NAIP_WARM_RG: f32 = 1.06;

/// Red over green past which a non-green pixel is red-brown soil, not cured
/// grass ([`Naip::soil`]). The Tamalpais series' eroded B2t horizon, dry 5YR 4/4
/// (sRGB 126, 90, 68, terrain_detail.rs `SOIL_ERODED_SRGB`), is 1.40; the
/// cured grass's red over green median on the headlands is 1.00, its p90
/// 1.09 ([`MEADOW_LEAN`]'s measurement). INFERRED between them.
pub const NAIP_SOIL_RG: f32 = 1.16;

/// Excess green over the chromatic sum past which a pixel is clearly green
/// ([`Naip::green`]): the summer image's grey sage scrub and the dark chert faces
/// both read about 0.03-0.04 (probed at the Battery Spencer knoll), living green
/// leaves past 0.08 (INFERRED between).
pub const NAIP_GREEN_STRICT: f32 = 0.06;

/// One NAIP pixel's class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NaipClass {
    Canopy,
    Low,
    Bare,
    /// Shadow, water, too dark to read.
    Unknown,
}

// The classifier. Green vegetation is excess green ExG = 2g - r - b over 0
// on the chromatic coordinates (r = R / (R + G + B), ...; Woebbecke, Meyer,
// Von Bargen and Mortensen 1995, Trans. ASAE 38(1) 259-269) with green over
// red (the sign of VARI = (G - R) / (G + R - B), Gitelson, Kaufman, Stark
// and Rundquist 2002, Remote Sens. Environ. 80, 76-87). What separates woody
// canopy from grass in the summer image is brightness: a shrub or crown is
// self-shaded, a sward is not. The brightness is V = (R + G + B) / 765,
// averaged over the 5 x 5 pixels round the pixel (the JPEG's and the
// canopy's pixel noise). The three brightness thresholds were chosen on a
// hand-labelled set of NAIP cells (16 x 16 pixels, labelled from the image
// only: Marin scrub, cypress and pine, cured grass, trails and the battery's
// concrete; 316 cells) as the best mean pixel recall, and checked on a
// held-out set (the Baker bluff, Lincoln Park, the chert faces west of
// Kirby Cove; 72 cells). Held-out pixel recall: canopy 0.66, low 0.98, bare
// 0.94 (round-3 first rule: 0.61, 0.92, 0.98); held-out cells (canopy where
// its share is a third or more): canopy 43 of 54, low 4 of 4, bare 13 of 14.
// The misses are sunlit scrub and crowns brighter than 0.38. A per-pixel
// texture (luma spread in 3 x 3 or 5 x 5) does not separate the classes at
// 0.6 m (5 x 5 spread medians: canopy 0.020-0.025, grass 0.010-0.023), so
// none is used.

/// A green pixel darker than this (5 x 5 mean V) is canopy, else low cover.
pub const NAIP_CANOPY_V: f32 = 0.38;
/// A pixel that misses the green test but is darker than this (5 x 5 mean V)
/// and greener than blue (B < G) is canopy too: the evergreen sage scrub's
/// grey-green, where the summer's cured grass is a brighter tan.
pub const NAIP_SAGE_V: f32 = 0.39;
/// Not green and brighter than this (5 x 5 mean V): bare (paving, pale rock,
/// sand, the battery's concrete; the cured grass's median is 0.44-0.53).
pub const NAIP_BARE_V: f32 = 0.55;
/// Darker than this (one pixel) and not green: unknown (shadow, water);
/// darker than [`NAIP_SHADOW_V`]: unknown whatever its hue (INFERRED: deep shadow).
pub const NAIP_DARK_V: f32 = 0.30;
pub const NAIP_SHADOW_V: f32 = 0.20;
/// Not green on ground steeper than this (degrees): an eroded face or rock,
/// not cured grass (INFERRED: the steepest grassland slopes of the headlands
/// are about 35 degrees; the red-brown chert faces are steeper).
pub const NAIP_BARE_SLOPE_DEG: f64 = 35.0;

/// The class of one NAIP pixel (sRGB bytes as delivered), with the mean
/// brightness of the 5 x 5 pixels round it (`v5`, 0-1) and the ground's
/// slope (degrees). NAIP is a summer image: a tan, non-green pixel on gentle
/// ground is cured annual grass (green in spring: the season model colours
/// it, not this).
pub fn naip_class(rgb: [u8; 3], v5: f32, slope_deg: f64) -> NaipClass {
    let [r, g, b] = rgb.map(|c| c as f32);
    let s = r + g + b;
    if s < 1.0 {
        return NaipClass::Unknown;
    }
    let exg = (2.0 * g - r - b) / s;
    let v = s / 765.0;
    if v < NAIP_SHADOW_V {
        return NaipClass::Unknown;
    }
    if exg > 0.0 && g > r {
        return if v5 < NAIP_CANOPY_V { NaipClass::Canopy } else { NaipClass::Low };
    }
    if b < g && v5 < NAIP_SAGE_V {
        return NaipClass::Canopy;
    }
    if v < NAIP_DARK_V {
        return NaipClass::Unknown;
    }
    // bright, or grey-blue (serpentinite, concrete in the sky's light): bare.
    if v5 > NAIP_BARE_V || (b >= g && b >= r) || slope_deg > NAIP_BARE_SLOPE_DEG {
        return NaipClass::Bare;
    }
    NaipClass::Low
}

/// The shares of a box of NAIP pixels (None: nothing readable). `px` is a
/// `w` x `h` block, row-major, that holds the box and a margin of two pixels
/// on every side (the 5 x 5 brightness windows); a pixel outside the image
/// is None. Only the box's pixels are counted.
pub fn naip_shares(px: &[Option<[u8; 3]>], w: usize, h: usize, slope_deg: f64) -> Option<Naip> {
    if w < 5 || h < 5 || px.len() != w * h {
        return None;
    }
    let v: Vec<Option<f32>> = px.iter().map(|p| p.map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 765.0)).collect();
    let mut n = [0u32; 4];
    let (mut lush, mut soil, mut warm, mut greens) = (0u32, 0u32, 0u32, 0u32);
    for j in 2..h - 2 {
        for i in 2..w - 2 {
            let Some(p) = px[j * w + i] else { continue };
            let (mut sum, mut k) = (0.0f32, 0u32);
            for dj in 0..5 {
                for di in 0..5 {
                    if let Some(x) = v[(j + dj - 2) * w + i + di - 2] {
                        sum += x;
                        k += 1;
                    }
                }
            }
            let v5 = sum / k as f32;
            let class = naip_class(p, v5, slope_deg);
            n[class as usize] += 1;
            let [r, g, b] = p.map(|c| c as f32);
            let green = 2.0 * g - r - b > 0.0 && g > r;
            if 2.0 * g - r - b > NAIP_GREEN_STRICT * (r + g + b) && g > r && class != NaipClass::Unknown {
                greens += 1;
            }
            if class == NaipClass::Low && green {
                lush += 1;
            }
            if matches!(class, NaipClass::Low | NaipClass::Bare) && !green && r > b && v5 <= NAIP_BARE_V {
                if r >= NAIP_SOIL_RG * g {
                    soil += 1;
                }
                if r >= NAIP_WARM_RG * g {
                    warm += 1;
                }
            }
        }
    }
    let known = (n[0] + n[1] + n[2]) as f32;
    (known > 0.0).then(|| Naip { canopy: n[0] as f32 / known, low: n[1] as f32 / known, bare: n[2] as f32 / known, lush: lush as f32 / known, soil: soil as f32 / known, warm: warm as f32 / known, green: greens as f32 / known })
}

/// What a planting pass reads besides the ground: the round-3 switches and
/// the NAIP shares at a point (`naip`: None outside the image or without it).
pub struct Extra<'a> {
    pub g3: Gg3,
    /// The second grass pass ([`Grass2`]).
    pub g2: Grass2,
    /// The third grass pass ([`Grass3`]).
    pub g3x: Grass3,
    /// The flora pass ([`crate::flora::Flora`]).
    pub fl: crate::flora::Flora,
    /// The shares round a point in a box of about the given side (m).
    pub naip: Box<dyn Fn(f64, f64, f64) -> Option<Naip> + 'a>,
    /// (`--no-city-grass`: never) Whether a point is the city's open ground, where the
    /// meadow's grass patches stand as the annual grassland's canopy ([`MEADOW_ANNUAL`])
    /// while the grasses stand: eo-app answers outside the survey's image box, where the
    /// hill builder's planting map is read. The Golden Gate's tuned meadow is never here.
    pub annual: Box<dyn Fn(f64, f64) -> bool + 'a>,
}

impl Extra<'_> {
    /// Round 2's planting (no NAIP, every round-3 switch off).
    pub fn none() -> Extra<'static> {
        Extra { g3: Gg3::NONE, g2: Grass2::NONE, g3x: Grass3::NONE, fl: crate::flora::Flora::NONE, naip: Box::new(|_, _, _| None), annual: Box::new(|_, _| false) }
    }
    fn at(&self, x: f64, z: f64, side: f64) -> Option<Naip> {
        if self.g3.naip_planting { (self.naip)(x, z, side) } else { None }
    }
}

/// A tree needs this much canopy in the NAIP box round its trunk (a 6 m box:
/// a crown is 8-16 m across, so its trunk box is crown where a tree stands;
/// INFERRED).
pub const NAIP_TREE_CANOPY: f32 = 0.3;
/// The box a tree's canopy is read in (m).
pub const NAIP_TREE_BOX_M: f64 = 6.0;
/// The box a shrub or grass bunch reads (m; at the 1.25 ground scale 2.4 m
/// real: five NAIP columns by three rows, eo-app `naip_at`).
pub const NAIP_PLANT_BOX_M: f64 = 3.0;
/// Cypress dominate the stands this near the shore (m, INFERRED).
pub const BLUFF_CYPRESS_M: f64 = 160.0;
/// The coarse layer's tree lattice (m): the park-tree lattice's own pitch (tile-trees.js).
pub const TREE_PITCH_M: f64 = 14.0;
/// The shrub lattice (m): a coyote brush mound is 2.6 m across at scale 1 (coastal.rs), so a
/// 3.4 m pitch at the scrub's full chance gives a closed canopy with gaps (INFERRED).
pub const SHRUB_PITCH_M: f64 = 3.4;
/// Minimum clearance from non-plantable hardscape (`site` returning `None`) for shrub centers
/// so bush canopies do not sprawl over concrete sidewalks or cobblestone plazas (m).
pub const SHRUB_CLEARANCE_M: f64 = 0.5;

/// True when `(x, z)` and the four cardinal points at [`SHRUB_CLEARANCE_M`] around it are
/// all valid ground sites (not hardscape, water, or building footprints).
fn shrub_clearance_ok(site: &dyn Fn(f64, f64) -> Option<Site>, x: f64, z: f64) -> bool {
    let r = SHRUB_CLEARANCE_M;
    site(x, z).is_some()
        && site(x + r, z).is_some()
        && site(x - r, z).is_some()
        && site(x, z + r).is_some()
        && site(x, z - r).is_some()
}
/// How far a grass bunch, tuft or flower clump stands into the ground (m).
pub const GRASS_SINK_M: f64 = 0.07;
/// The fine layer's lattice (m): one grass patch (1.1 m across) a cell, so the
/// patches overlap into a sward.
pub const GRASS_PITCH_M: f64 = 1.0;
/// Grass blade tint over the ground tone: 1 / (the atlas grass cell's mean
/// linear albedo 0.311, measured over its texels with alpha over 0.5, x the
/// card's mean linear vertex shade, about 0.57: tips at sRGB 200-255, the base
/// at three quarters of that, `vegetation_models::GRASS_BASE_SHADE_PER_4`), so
/// a bunch's mean albedo is the ground tone's (the ground's tone is what the
/// grass is) and its lit tips a little over it.
pub const GRASS_GAIN: f32 = 5.6;
/// Leaf tints of the coastal trees and shrubs (`Kind::Tree`, `Kind::Shrub`
/// order): what brings each species' mean leaf albedo (its cooked leaf
/// vertex colour times the atlas cell's mean linear colour, measured with
/// `eo-props --example coastal_preview`) to a green leaf's visible reflectance,
/// about 0.03-0.05 blue, 0.06-0.10 green, 0.03-0.05 red (the general
/// green-vegetation curve; the conifers at its dark end, the blue gum's
/// glaucous leaf and the sage's grey hairs bluer and lighter: INFERRED).
/// Targets (linear r, g, b): cypress 0.035/0.060/0.030, pine 0.040/0.065/0.030,
/// blue gum 0.050/0.075/0.060, coyote brush 0.040/0.075/0.030, sage 0.070/0.085/0.050.
///
/// The shrubs' blue is then cut to what the frame needs (calibrated in the
/// render, not from a photograph): a shrub's leaves sit mostly in its own
/// shade, lit by the blue sky, so the albedo targets drew coyote brush at
/// sRGB (87, 104, 88) and the sage, whose atlas cell (the pine needles, mean
/// linear 0.118/0.181/0.030) needs a blue gain near three to reach its target,
/// lavender at (124, 125, 142) on the Marin slopes (linear r/g 0.67 and 0.99,
/// b/g 0.69 and 1.32, against the targets' 0.53 and 0.82, 0.40 and 0.59). Each
/// channel's gain is scaled by target ratio over drawn ratio (green kept), so
/// blue gain over green gain falls from 3.3 to 1.9 for coyote brush and from 2.4
/// to 1.1 for the sage (see the test `shrub_leaves_are_green_not_blue`).
///
/// The hill parks' species (3-10) by the same rule, each measured the same way (the
/// cooked near tier's mean leaf vertex colour times its atlas cell's mean: pine
/// 0.118/0.181/0.030, ash 0.102/0.204/0.045, oak 0.126/0.225/0.044, aspen
/// 0.083/0.214/0.030), to targets: the stand gum the blue gum's; the wind-shorn
/// and windbreak cypress the cypress's; the old pine the pine's; coast live oak
/// 0.030/0.050/0.022 (dark, glossy, olive: INFERRED); blackwood acacia
/// 0.032/0.052/0.030 (dark, dull: INFERRED); arroyo willow 0.055/0.085/0.040
/// (light, grey-backed: INFERRED).
pub const TREE_LEAF_TINT: [[f32; 3]; TREE_SPECIES] = tree_table([
    [1.19, 1.08, 3.31],
    [1.13, 1.04, 2.88],
    [1.58, 1.00, 2.96],
    [1.57, 1.00, 3.05],
    [1.22, 1.09, 3.41],
    [1.27, 1.16, 3.51],
    [1.22, 1.10, 3.43],
    [1.06, 0.82, 3.05],
    [1.05, 0.82, 3.13],
    [1.27, 0.89, 3.69],
    [1.95, 0.97, 4.97],
]);
/// The coastal tree species (`Kind::Tree`; eo-props `COASTAL_TREES`): the eleven
/// species, then the second builds of six of them (eo-props coastal.rs `VARIANTS`).
pub const TREE_SPECIES: usize = 17;
/// The eleven species before their second builds.
pub const TREE_BASE_SPECIES: usize = 11;
/// Each tree model's species (a second build's is the species it builds again).
pub const TREE_BASE_OF: [u8; TREE_SPECIES] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 3, 0, 1, 7, 9];

/// A per-species table over every model: the species' row for its second builds too.
pub const fn tree_table<T: Copy, const N: usize>(base: [T; N]) -> [T; TREE_SPECIES] {
    let mut out = [base[0]; TREE_SPECIES];
    let mut i = 0;
    while i < TREE_SPECIES {
        out[i] = base[TREE_BASE_OF[i] as usize];
        i += 1;
    }
    out
}

/// The model a tree of species `sp` (0-10) is drawn as: a second build for half
/// the trees of the six species that have one (`draw` its own hash).
pub fn tree_model(sp: u8, draw: f64) -> u8 {
    if draw < 0.5 {
        return sp;
    }
    (TREE_BASE_SPECIES..TREE_SPECIES).find(|&m| TREE_BASE_OF[m] == sp).map(|m| m as u8).unwrap_or(sp)
}
pub const SHRUB_LEAF_TINT: [[f32; 3]; 2] = [[1.27, 0.98, 1.89], [1.30, 1.15, 1.24]];
/// The shrubs' measured mean leaf albedo before their tint (`Kind::Shrub`
/// order): the cooked leaf vertex colour (`eo-props --example coastal_preview`,
/// near tier; coarse and distant within 3 %) times the atlas cell's mean linear
/// colour over its texels with alpha over 0.5 (coyote brush: aspen
/// 0.083/0.214/0.030 x vertex 0.295/0.354/0.295; sage: pine 0.118/0.181/0.030
/// x vertex 0.377/0.406/0.580).
pub const SHRUB_LEAF_ALBEDO: [[f32; 3]; 2] = [[0.0246, 0.0756, 0.0090], [0.0445, 0.0733, 0.0176]];

pub use crate::hill_rock::{CHERT_SRGB, ROCK_PITCH_M, ROCK_SHADE, ROCK_SHEAR, SANDSTONE_SRGB, SERPENTINITE_SRGB, outcrop_patch, rock_seat};

/// A hash of a lattice cell and a salt, uniform in [0, 1).
pub fn hash(ix: i64, iz: i64, salt: u32) -> f64 {
    let mut h = (ix as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (iz as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ (salt as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Smooth value noise in [0, 1] at `cell` metres.
pub fn field(x: f64, z: f64, cell: f64, salt: u32) -> f64 {
    let (gx, gz) = (x / cell, z / cell);
    let (ix, iz) = (gx.floor(), gz.floor());
    let (fx, fz) = (gx - ix, gz - iz);
    let (ux, uz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let (ix, iz) = (ix as i64, iz as i64);
    let a = hash(ix, iz, salt);
    let b = hash(ix + 1, iz, salt);
    let c = hash(ix, iz + 1, salt);
    let d = hash(ix + 1, iz + 1, salt);
    (a + (b - a) * ux) * (1.0 - uz) + (c + (d - c) * ux) * uz
}

pub(crate) fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// The coastal species and its scale for a tree of a mapped wood (the
/// park-tree lattice's own point, `hash` its cell's draw): (species index,
/// uniform scale, height factor).
pub fn coastal_tree(x: f64, z: f64, shore_m: f64, draw: f64) -> (u8, f32, f32) {
    let (ix, iz) = ((x * 4.0).floor() as i64, (z * 4.0).floor() as i64);
    let bluff = 1.0 - smoothstep(BLUFF_CYPRESS_M * 0.5, BLUFF_CYPRESS_M * 1.5, shore_m);
    // blue gum 0.45, cypress 0.30, pine 0.25 inland; the bluffs mostly cypress.
    let cypress = 0.30 + 0.55 * bluff;
    let gum = 0.45 * (1.0 - bluff);
    let species = if draw < cypress {
        0
    } else if draw < cypress + gum {
        2
    } else {
        1
    };
    let s = 0.78 + 0.4 * hash(ix, iz, 71) as f32;
    // the exposed bluff trees are lower for their spread (wind-shorn, INFERRED).
    let h = 1.0 - 0.22 * bluff as f32;
    (species, s, h)
}

/// A point inside the Presidio: the Main Post's parade ground (37.7989 N,
/// 122.4662 W, Presidio Trust maps); the largest park green round it is the
/// Presidio's mapped polygon (eo-app props/vegetation.rs reads the same point).
pub const PRESIDIO_POINT: (f64, f64) = (37.7989, -122.4662);

/// Game x, z of a geographic point (lat, lon): the surveyed frame times the ground-plan scale.
pub fn game_xz(lat: f64, lon: f64) -> (f64, f64) {
    let f = eo_data::Frame::sf();
    let s = eo_data::groundscale::scale();
    ((lon - f.center_lon) * f.m_per_deg_lon * s, (f.center_lat - lat) * f.m_per_deg_lat * s)
}

type ShoreFn = Box<dyn Fn(f64, f64) -> f64 + Send + Sync>;
static SHORE: std::sync::OnceLock<ShoreFn> = std::sync::OnceLock::new();

/// Install the distance to the shoreline (m, at game x, z) for the far tier's
/// bluff cypress (the first install wins). The app installs the citywide shore
/// field's magnitude once the water is loaded.
pub fn install_shore_distance(f: ShoreFn) {
    let _ = SHORE.set(f);
}

/// The installed shore distance at (x, z), if any.
pub fn shore_distance(x: f64, z: f64) -> Option<f64> {
    SHORE.get().map(|f| f(x, z))
}

/// The near tier's coastal species' mature size at scale 1 (height, half
/// crown, m; `Kind::Tree` order): eo-props eztree/coastal.rs (cypress 16 m and
/// 10 m, pine 24 m and 7 m, blue gum 34 m and 7.5 m), so a far card is the
/// tree the near tier draws.
pub const FAR_TREE_SIZE: [(f32, f32); TREE_SPECIES] = tree_table([(16.0, 10.0), (24.0, 7.0), (34.0, 7.5), (38.0, 6.5), (11.0, 9.0), (26.0, 9.0), (20.0, 5.5), (12.0, 8.0), (10.0, 6.5), (13.0, 4.5), (7.0, 4.0)]);
/// The species' leaf albedo targets (linear; [`TREE_LEAF_TINT`]'s notes): the
/// far card's crown colour.
pub const FAR_TREE_ALBEDO: [[f32; 3]; TREE_SPECIES] = tree_table([
    [0.035, 0.060, 0.030],
    [0.040, 0.065, 0.030],
    [0.050, 0.075, 0.060],
    [0.050, 0.075, 0.060],
    [0.035, 0.060, 0.030],
    [0.040, 0.065, 0.030],
    [0.035, 0.060, 0.030],
    [0.030, 0.050, 0.022],
    [0.030, 0.050, 0.022],
    [0.032, 0.052, 0.030],
    [0.055, 0.085, 0.040],
]);

/// A tree species' far card form (hlod_trees.wgsl `FT_FORM_MASK`): 1 cypress,
/// 2 pine, 3 blue gum (the shader's silhouettes), 0 the round crown (the oaks,
/// the acacia, the willow).
pub fn far_card_form(sp: u8) -> u32 {
    match TREE_BASE_OF[sp as usize] {
        0 | 4 | 6 => 1,
        1 | 5 => 2,
        2 | 3 => 3,
        _ => 0,
    }
}

/// A far card's form for a coastal tree (`--no-far-species`: not used): the
/// species ([`coastal_tree`], the near tier's own draw), its size and crown
/// colour (sRGB bytes) varied as the near tier's tint is.
pub fn far_form(x: f64, z: f64, shore_m: f64, draw: f64) -> (u8, f32, f32, [u8; 3]) {
    let (sp, s, hf) = coastal_tree(x, z, shore_m, draw);
    let (h, c) = FAR_TREE_SIZE[sp as usize];
    (sp, h * s * hf, c * s, far_tint(sp, x, z))
}

/// A tree's own hue (game x, z): a gain on each leaf channel about 1, red and
/// blue within +-6 %, so neighbours of one species differ in their green as
/// well as in their light (INFERRED: a stand's crowns differ by age, vigour
/// and light; the near tier and the far card take the same).
pub fn tree_hue(x: f64, z: f64) -> [f32; 3] {
    let (ix, iz) = ((x * 8.0) as i64, (z * 8.0) as i64);
    [1.0 + 0.12 * (hash(ix, iz, 98) as f32 - 0.5), 1.0, 1.0 + 0.12 * (hash(ix, iz, 99) as f32 - 0.5)]
}

/// A far card's crown colour (sRGB bytes) for coastal species `sp` at (x, z):
/// its leaf albedo target varied as the near tier's tint is (`far_form`'s).
pub fn far_tint(sp: u8, x: f64, z: f64) -> [u8; 3] {
    let a = FAR_TREE_ALBEDO[sp as usize];
    let v = far_tint_gain(x, z);
    [a[0] * v, a[1] * v, a[2] * v].map(srgb_byte)
}

/// A far card's light gain at (x, z): the near tier's 0.85 + 0.3 draw.
pub fn far_tint_gain(x: f64, z: f64) -> f32 {
    0.85 + 0.3 * hash((x * 8.0) as i64, (z * 8.0) as i64, 92) as f32
}

/// A linear value as an sRGB byte.
pub fn srgb_byte(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let e = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (e * 255.0).round() as u8
}

/// The coarse layer over [x0, x1) x [z0, z1): coastal trees on unmapped tree
/// cover, shrubs, rock outcrops.
pub fn plant_coarse(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, sw: Switches, out: &mut Vec<Plant>) {
    plant_coarse_with(x0, z0, x1, z1, site, sw, &Extra::none(), out)
}

/// Whether the NAIP image lets a tree stand at (x, z) (no image there, or
/// enough canopy round the trunk).
pub fn naip_tree_ok(ex: &Extra, x: f64, z: f64) -> bool {
    ex.at(x, z, NAIP_TREE_BOX_M).is_none_or(|n| n.canopy >= NAIP_TREE_CANOPY)
}

/// `plant_coarse` with the round-3 rules: nothing on rock cover
/// ([`plantable`]); within the NAIP image, trees only under mapped canopy and
/// the scrub where the image shows canopy (closed patches with open grass
/// between, as the NPS describes the headlands), not by a noise field.
#[allow(clippy::too_many_arguments)]
pub fn plant_coarse_with(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, sw: Switches, ex: &Extra, out: &mut Vec<Plant>) {
    let g3 = ex.g3;
    // trees (the park-tree lattice's pitch, its jitter, a grove field).
    if sw.coastal_trees {
        lattice(x0, z0, x1, z1, TREE_PITCH_M, 1, &mut |x, z, ix, iz| {
            let Some(s) = site(x, z) else { return };
            if s.cover != Some(Cover::Wood) || s.slope_deg() > 42.0 || !naip_tree_ok(ex, x, z) {
                return;
            }
            let grove = 0.55 + 0.45 * field(x, z, 70.0, 11);
            if hash(ix, iz, 3) >= 0.8 * grove {
                return;
            }
            let (sp, sc, hf) = coastal_tree(x, z, s.shore_m, hash(ix, iz, 4));
            let v = 0.85 + 0.3 * hash(ix, iz, 6) as f32;
            out.push(Plant { kind: Kind::Tree(sp), pos: [x, s.y - 0.08, z], yaw: hash(ix, iz, 5) * std::f64::consts::TAU, scale: [sc, sc * hf, sc], rank: hash(ix, iz, 8) as f32, tint: TREE_LEAF_TINT[sp as usize].map(|c| c * v), grad: [0.0; 2], tip: TIP_NONE });
        });
        if dolores_foliage() {
            plant_dolores_park(x0, z0, x1, z1, site, out);
        }
    }
    if sw.ground_cover {
        lattice(x0, z0, x1, z1, SHRUB_PITCH_M, 2, &mut |x, z, ix, iz| {
            let Some(s) = site(x, z) else { return };
            let Some(cover) = s.cover else { return };
            if !plantable(cover, g3) {
                return;
            }
            let slope = s.slope_deg();
            // a patch field (about 30 m) so the scrub reads as a mosaic, darker and denser in hollows and on north faces.
            let patch = field(x, z, 30.0, 21);
            let shelter = (s.north() * 0.25 + (s.hollow_m * 0.35).clamp(-0.3, 0.4)) as f64;
            // within the NAIP image: the scrub where the image shows canopy, closed where
            // it is dense (a shrub at nearly every 3.4 m point, grown to close the gaps),
            // none on the open grass and bare ground between. Under the mapped woods the
            // canopy is the trees': the understorey keeps its round-2 share there.
            let naip = ex.at(x, z, NAIP_PLANT_BOX_M).filter(|_| !matches!(cover, Cover::Wood | Cover::WoodGreen));
            // the second flora pass (`--no-knoll-ground`): no scrub on the bare knoll.
            let (kt, kf) = crate::flora2::knoll_site(site, &s, x, z, naip);
            if hash(ix, iz, 201) < kt.max(kf) {
                return;
            }
            let chance = if let Some(n) = naip {
                0.02 + 0.98 * smoothstep(0.12, 0.55, n.canopy as f64)
            } else {
                match cover {
                    Cover::TallScrub => 0.62 + 0.3 * patch + shelter,
                    Cover::Scrub => 0.5 + 0.35 * patch + shelter,
                    Cover::DuneScrub => 0.2 + 0.35 * patch,
                    Cover::WildGrass => (smoothstep(0.38, 0.72, patch) * 0.8 + shelter * 0.8).max(0.0),
                    Cover::Wood | Cover::WoodGreen => 0.12 + 0.12 * patch,
                    Cover::Bare | Cover::Rock => 0.05,
                    // scrub in the cliff's gaps between the outcrops (the rock layer's patches).
                    Cover::Cliff => 0.45 * (1.0 - outcrop_patch(x, z, cover)) * (0.6 + 0.4 * patch),
                    Cover::Lawn => 0.0,
                }
            } * (1.0 - smoothstep(38.0, 55.0, slope) * if cover == Cover::Cliff { 0.6 } else { 1.0 });
            if hash(ix, iz, 3) >= chance {
                return;
            }
            if !shrub_clearance_ok(site, x, z) {
                return;
            }
            // closed scrub: the mounds in a dense patch a third wider (not taller), so neighbours touch.
            let close = naip.map(|n| 1.0 + 0.35 * smoothstep(0.4, 0.8, n.canopy as f64) as f32).unwrap_or(1.0);
            let sage = match cover {
                Cover::DuneScrub => 0.7,
                _ => 0.22 + 0.2 * field(x, z, 18.0, 23),
            };
            let kind = if hash(ix, iz, 4) < sage { Kind::Shrub(1) } else { Kind::Shrub(0) };
            let big = match cover {
                Cover::TallScrub => 1.15,
                Cover::DuneScrub => 0.75,
                Cover::Wood | Cover::WoodGreen => 0.85,
                _ => 1.0,
            } as f32;
            let sc = big * (0.75 + 0.6 * hash(ix, iz, 5) as f32);
            let wide = 0.85 + 0.35 * hash(ix, iz, 9) as f32;
            // hollow-grown scrub a touch darker; each mound its own shade (INFERRED variation).
            let v = 0.82 + 0.3 * hash(ix, iz, 6) as f32 - (s.hollow_m.clamp(0.0, 1.0) * 0.1) as f32;
            // the mound follows the slope (the shear); sunk a little so no edge floats.
            let sink = 0.06 + 0.06 * sc as f64;
            let mut base = SHRUB_LEAF_TINT[if kind == Kind::Shrub(1) { 1 } else { 0 }];
            if g3.grass_color_variety {
                // the scrub's own mosaic: olive (warmer, coyote brush in sun) to grey-green
                // (sage, lizardtail) by a 25 m patch and each mound (+-10 % red, +-12 % blue, INFERRED).
                let o = (1.4 * (field(x, z, 25.0, 68) - 0.5) + 0.6 * (hash(ix, iz, 69) - 0.5)).clamp(-1.0, 1.0) as f32;
                base = [base[0] * (1.0 + 0.1 * o), base[1], base[2] * (1.0 - 0.12 * o)];
            }
            out.push(Plant { kind, pos: [x, s.y - sink, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc * wide * close, sc, sc * wide * close], rank: hash(ix, iz, 8) as f32, tint: base.map(|c| c * v), grad: s.grad(), tip: TIP_NONE });
        });
    }
    // rock outcrops (crate::hill_rock), after the trees and scrub as before.
    if sw.hill_rock {
        crate::hill_rock::plant(x0, z0, x1, z1, site, out);
    }
}

/// Curated Mission Dolores Park trees, palms, spring blossom trees and playground-border
/// shrubs (`--no-dolores-foliage` disables them and restores the random park-tree lattice).
///
/// Sources: OpenStreetMap `natural=tree` nodes inside Mission Dolores Park (`way/23871270`,
/// ODbL) and SF DPW Street Tree Map (`sf-tree-sizes.json.gz`, PDDL) Dolores Street median &
/// perimeter palms, supplemented with site-verified foreground playground-rim fan palms,
/// Helen Diller Playground garden-bed shrubs/flax, SE spring ornamental cherry-plums and
/// mature perimeter canopy.
///
/// Coordinates are 1:1 surveyed metres (`x` east, `z` south from 37.778 N, 122.4194 W),
/// scaled onto the drawn ground plan via `eo_data::groundscale::scale()`.
/// Kind code: `0..17` -> `Kind::Tree(code)`, `100..109` -> `Kind::ParkSpecimen(code - 100)`.
#[rustfmt::skip]
pub const DOLORES_PARK_PLANTS: &[(f64, f64, u8, f32, f32)] = &[
    (-627.02, 1845.48,   7, 1.70, 1.34),
    (-640.12, 1846.95,   7, 1.62, 1.27),
    (-634.50, 1847.50,   8, 1.54, 1.30),
    (-653.34, 1848.23,   8, 1.75, 1.37),
    (-658.50, 1848.60,   7, 1.64, 1.38),
    (-665.48, 1849.05,   8, 1.68, 1.32),
    (-588.61, 1849.58,   7, 1.04, 1.04),
    (-671.50, 1849.60,   8, 1.62, 1.36),
    (-679.46, 1850.11,   8, 1.74, 1.37),
    (-585.60, 1850.60, 102, 1.20, 1.20),
    (-647.00, 1852.00,   8, 1.60, 1.34),
    (-718.65, 1852.22,   8, 0.92, 0.68),
    (-600.94, 1852.22,   8, 1.03, 1.03),
    (-739.71, 1853.63, 102, 1.62, 1.48),
    (-676.00, 1854.00,   8, 1.56, 1.30),
    (-663.79, 1854.04,   8, 1.58, 1.32),
    (-746.00, 1861.50, 102, 1.36, 1.28),
    (-583.30, 1866.00, 101, 1.15, 1.18),
    (-585.78, 1867.18,   8, 1.05, 1.05),
    (-583.40, 1879.80, 102, 1.19, 1.19),
    (-586.61, 1891.56,   8, 0.96, 0.96),
    (-583.50, 1891.90, 101, 0.99, 1.01),
    (-612.98, 1895.66,   8, 1.02, 1.02),
    (-772.10, 1899.80, 101, 0.98, 1.00),
    (-723.69, 1901.20,   7, 0.95, 0.95),
    (-583.54, 1910.14, 101, 1.03, 1.03),
    (-581.60, 1910.20, 101, 1.13, 1.16),
    (-754.17, 1914.23,   7, 1.57, 1.31),
    (-755.94, 1921.39,   4, 1.30, 1.31),
    (-778.18, 1923.46,   8, 1.25, 1.34),
    (-752.93, 1926.61,   8, 1.27, 1.20),
    (-581.94, 1929.42, 101, 1.01, 1.01),
    (-580.00, 1931.60, 102, 1.18, 1.18),
    (-758.00, 1934.00,   4, 1.38, 1.30),
    (-750.90, 1940.96,   8, 1.47, 1.20),
    (-753.10, 1945.13,   8, 1.55, 1.28),
    (-582.89, 1945.48, 102, 1.00, 1.00),
    (-580.40, 1947.20, 102, 1.29, 1.29),
    (-750.92, 1950.40,   4, 1.26, 1.20),
    (-751.80, 1955.50,   4, 1.33, 1.22),
    (-604.36, 1957.68,   8, 1.12, 1.12),
    (-578.10, 1959.96, 102, 0.96, 0.96),
    (-749.62, 1960.14,   4, 1.42, 1.36),
    (-576.20, 1961.80, 102, 1.26, 1.26),
    (-592.69, 1962.83,   8, 1.08, 1.08),
    (-563.40, 1964.30, 102, 1.23, 1.23),
    (-562.80, 1968.10, 102, 1.29, 1.29),
    (-756.00, 1970.00,   0, 1.44, 1.42),
    (-580.58, 1975.03, 101, 0.91, 0.91),
    (-577.80, 1976.30, 102, 1.25, 1.25),
    (-605.18, 1976.61,   8, 1.04, 1.04),
    (-751.03, 1977.06,   8, 1.27, 1.12),
    (-592.10, 1977.84,   7, 0.97, 0.97),
    (-767.67, 1979.85,   4, 1.37, 1.36),
    (-677.52, 1982.94, 102, 1.18, 1.18),
    (-748.17, 1983.12,   7, 1.26, 1.33),
    (-672.68, 1983.23, 102, 1.22, 1.22),
    (-680.50, 1983.60, 102, 0.96, 0.96),
    (-686.78, 1984.53, 100, 0.78, 0.74),
    (-669.26, 1985.58, 102, 1.16, 1.16),
    (-664.00, 1987.30, 101, 0.76, 0.76),
    (-676.00, 1990.50, 102, 1.14, 1.14),
    (-663.18, 1990.67, 102, 1.18, 1.18),
    (-672.50, 1991.50, 102, 1.22, 1.22),
    (-577.40, 1991.50, 102, 1.21, 1.21),
    (-575.30, 1992.20, 102, 1.18, 1.18),
    (-666.00, 1994.50, 102, 1.20, 1.20),
    (-745.74, 1994.98,   8, 1.48, 1.18),
    (-610.44, 1997.12,   7, 1.18, 1.06),
    (-752.00, 1998.00,   7, 1.38, 1.24),
    (-595.98, 1998.18, 102, 1.10, 1.10),
    (-667.44, 1998.65, 101, 0.74, 0.76),
    (-672.24, 1999.23, 102, 1.18, 1.18),
    (-660.18, 1999.23, 101, 0.68, 0.70),
    (-647.61, 1999.58, 102, 1.20, 1.20),
    (-654.69, 2002.75, 102, 1.24, 1.24),
    (-703.84, 2002.97,   8, 0.82, 0.78),
    (-658.64, 2003.40, 101, 0.72, 0.74),
    (-662.86, 2003.54, 101, 0.74, 0.76),
    (-743.80, 2004.32,   7, 1.24, 1.27),
    (-595.92, 2004.63, 102, 1.10, 1.10),
    (-675.00, 2013.50, 104, 1.06, 0.93),
    (-595.34, 2014.48, 102, 1.08, 1.08),
    (-681.50, 2015.50, 104, 1.08, 0.95),
    (-678.18, 2015.78, 100, 0.91, 0.91),
    (-677.50, 2017.50, 105, 1.12, 0.99),
    (-594.69, 2021.10, 102, 1.06, 1.06),
    (-562.14, 2021.48,   8, 1.20, 1.12),
    (-754.00, 2022.00,   4, 1.48, 1.34),
    (-574.92, 2027.20, 102, 1.25, 1.25),
    (-586.84, 2028.66,   7, 1.00, 0.94),
    (-561.91, 2028.69,   7, 1.08, 1.01),
    (-572.60, 2029.10, 101, 1.06, 0.96),
    (-670.03, 2030.54, 100, 0.93, 0.93),
    (-681.36, 2032.18, 100, 0.95, 0.95),
    (-743.99, 2034.77,   7, 1.36, 1.32),
    (-673.81, 2034.99, 107, 0.86, 0.86),
    (-560.94, 2036.35,   8, 1.00, 0.94),
    (-668.86, 2037.35, 107, 1.02, 1.02),
    (-574.86, 2039.39, 102, 1.08, 1.08),
    (-683.01, 2039.68, 100, 0.88, 0.88),
    (-673.57, 2040.86, 100, 0.77, 0.77),
    (-572.00, 2040.90, 101, 1.12, 1.18),
    (-750.00, 2042.00,   8, 1.40, 1.22),
    (-586.72, 2042.26, 107, 1.19, 1.19),
    (-560.49, 2045.29, 107, 1.22, 1.22),
    (-719.78, 2046.47,   4, 1.17, 1.17),
    (-596.53, 2047.58,   8, 0.95, 0.95),
    (-759.60, 2049.37,   0, 1.50, 1.31),
    (-572.56, 2050.88, 107, 1.18, 1.18),
    (-570.70, 2052.00, 101, 0.92, 0.82),
    (-763.18, 2055.19,   7, 1.58, 1.26),
    (-584.30, 2057.91, 101, 1.10, 1.14),
    (-742.93, 2058.75,   8, 1.54, 1.26),
    (-595.62, 2062.62,   8, 0.97, 0.97),
    (-571.74, 2063.42, 107, 1.12, 1.12),
    (-752.00, 2064.00,   7, 1.34, 1.14),
    (-569.60, 2064.90, 101, 1.16, 1.20),
    (-759.46, 2065.78,   0, 1.41, 1.64),
    (-594.66, 2071.15,   8, 1.01, 1.01),
    (-740.95, 2071.77,   8, 1.55, 1.46),
    (-583.83, 2073.15, 101, 0.94, 0.84),
    (-579.00, 2074.00, 101, 1.10, 1.14),
    (-570.62, 2077.32, 101, 0.98, 0.90),
    (-568.30, 2078.90, 101, 1.14, 1.18),
    (-741.48, 2079.86,   0, 1.55, 1.38),
    (-583.24, 2080.13, 101, 0.90, 0.80),
    (-576.50, 2082.50, 101, 1.12, 1.18),
    (-748.00, 2084.00,   4, 1.42, 1.28),
    (-662.00, 2084.50, 107, 1.04, 1.10),
    (-573.50, 2090.50, 101, 1.14, 1.22),
    (-695.75, 2090.57, 109, 0.94, 0.90),
    (-582.59, 2090.86, 101, 0.94, 0.86),
    (-658.00, 2091.00, 104, 1.16, 1.02),
    (-754.00, 2092.00,   0, 1.52, 1.46),
    (-597.02, 2092.10,   8, 1.06, 0.95),
    (-654.50, 2092.50, 105, 1.18, 1.04),
    (-656.50, 2093.50, 106, 0.96, 0.98),
    (-651.00, 2093.80, 104, 1.14, 1.00),
    (-626.00, 2094.50, 107, 1.08, 1.14),
    (-613.86, 2094.54, 107, 0.90, 0.90),
    (-607.26, 2094.82,   7, 1.16, 1.04),
    (-593.55, 2095.46, 107, 0.90, 0.90),
    (-601.26, 2096.10, 106, 0.92, 0.92),
    (-648.00, 2096.20, 109, 0.88, 0.84),
    (-696.94, 2096.90, 106, 0.92, 0.84),
    (-584.50, 2098.00, 101, 0.96, 0.86),
    (-570.50, 2098.00, 101, 1.08, 1.12),
    (-592.18, 2099.16, 106, 0.94, 0.94),
    (-599.16, 2100.72,   7, 1.02, 0.91),
    (-637.70, 2101.80, 106, 0.98, 1.02),
    (-700.38, 2102.83, 106, 1.06, 1.08),
    (-696.20, 2104.18, 100, 1.04, 1.02),
    (-567.50, 2105.50, 101, 1.02, 0.98),
    (-630.50, 2108.20, 109, 0.92, 0.88),
    (-695.74, 2109.58, 109, 0.90, 0.86),
    (-752.00, 2110.00,   8, 1.44, 1.24),
    (-579.94, 2111.49,   4, 1.55, 1.32),
    (-701.39, 2111.92, 106, 0.94, 0.92),
    (-708.26, 2112.38, 100, 0.88, 0.94),
    (-568.14, 2114.18,   4, 1.60, 1.32),
    (-704.46, 2114.50, 109, 0.88, 0.86),
    (-565.50, 2116.30, 102, 1.12, 1.12),
    (-584.50, 2121.00, 108, 1.30, 1.32),
    (-593.50, 2120.50, 108, 1.20, 1.22),
    (-591.74, 2122.31,   7, 1.48, 1.12),
    (-603.00, 2123.72,   7, 1.31, 1.18),
    (-606.90, 2124.08,   8, 1.08, 1.06),
    (-578.00, 2126.00, 108, 1.26, 1.28),
    (-756.00, 2125.00,   4, 1.48, 1.32),
    (-692.69, 2126.44, 100, 0.90, 0.94),
    (-567.66, 2126.90,   8, 1.68, 1.32),
    (-612.20, 2127.00, 102, 1.18, 1.14),
    (-589.65, 2128.27,   8, 1.58, 1.12),
    (-611.80, 2129.50,   8, 0.94, 0.74),
    (-605.50, 2129.00,   7, 0.96, 0.84),
    (-584.50, 2129.00,   8, 1.52, 1.12),
    (-565.70, 2129.20, 102, 1.24, 1.24),
    (-610.50, 2130.70,   8, 1.04, 0.82),
    (-691.86, 2131.18, 106, 0.98, 0.98),
    (-689.38, 2132.78, 109, 0.88, 0.92),
    (-601.50, 2134.20, 103, 1.62, 1.54),
    (-700.00, 2135.12, 100, 1.02, 0.94),
    (-686.20, 2135.50, 106, 1.08, 1.14),
    (-595.50, 2136.00, 103, 1.44, 1.36),
    (-702.25, 2138.46, 109, 0.90, 0.92),
    (-696.82, 2138.63, 100, 0.96, 1.00),
    (-689.08, 2139.58, 100, 1.02, 0.96),
    (-680.80, 2138.50, 106, 1.08, 1.14),
    (-565.48, 2140.86,   8, 1.65, 1.32),
    (-685.72, 2140.92, 109, 0.92, 0.90),
    (-694.51, 2141.03, 106, 0.84, 0.82),
    (-672.43, 2141.95, 105, 1.12, 0.98),
    (-682.40, 2142.80, 100, 0.92, 0.84),
    (-563.10, 2142.20, 102, 1.29, 1.29),
    (-671.00, 2142.80, 104, 1.08, 0.96),
    (-654.50, 2142.80,   8, 1.24, 0.96),
    (-587.19, 2143.32,   7, 1.13, 1.03),
    (-640.80, 2143.20,   7, 1.18, 0.94),
    (-579.06, 2144.38,   7, 1.25, 1.13),
    (-594.74, 2144.55,   7, 1.27, 1.16),
    (-685.00, 2144.20, 104, 1.06, 0.92),
    (-683.20, 2144.60, 105, 1.04, 0.88),
    (-681.50, 2144.80, 104, 1.04, 0.92),
    (-676.00, 2144.90, 104, 1.08, 0.96),
    (-575.80, 2145.20, 102, 1.21, 1.21),
    (-679.20, 2145.50, 104, 1.08, 0.96),
    (-647.50, 2144.80,   8, 1.32, 1.02),
    (-676.60, 2145.60, 104, 1.04, 0.92),
    (-677.60, 2146.20, 105, 1.08, 0.92),
    (-674.23, 2146.37, 109, 0.94, 0.90),
    (-659.40, 2147.40, 104, 1.72, 1.98),
    (-634.50, 2146.50,   8, 1.14, 0.90),
    (-584.01, 2147.02,   8, 1.27, 1.16),
    (-590.97, 2147.42,   8, 1.09, 0.99),
    (-671.93, 2147.77, 104, 1.12, 0.98),
    (-670.40, 2148.90, 104, 1.12, 0.98),
    (-668.40, 2149.40, 105, 1.14, 0.96),
    (-666.80, 2149.70, 104, 1.10, 0.96),
    (-656.20, 2149.20, 104, 1.92, 2.28),
    (-632.80, 2149.40, 104, 1.44, 1.56),
    (-642.40, 2149.60, 104, 1.72, 1.96),
    (-638.00, 2149.60, 104, 1.58, 1.78),
    (-660.80, 2149.90, 105, 1.34, 1.14),
    (-646.20, 2150.00, 104, 1.84, 2.16),
    (-594.81, 2150.35,   4, 1.31, 1.19),
    (-652.40, 2150.00, 104, 2.10, 2.48),
    (-649.00, 2150.40, 104, 1.78, 2.08),
    (-588.08, 2151.00,   7, 1.30, 1.19),
    // Continuous asymmetric Phormium tenax flax drifts weaving in front of the Metrosideros trees
    // (west drift near bridge, lower mid dip, bold lush east fountain drift matching 14-dolores-palms-slope-2017.jpg).
    (-659.40, 2151.20, 105, 1.46, 1.24),
    (-657.60, 2151.90, 105, 1.18, 0.96),
    (-655.90, 2152.70, 105, 1.54, 1.34),
    (-654.10, 2153.20, 105, 1.22, 1.02),
    (-652.40, 2153.80, 105, 1.58, 1.38),
    (-650.50, 2153.90, 105, 1.08, 0.86),
    (-648.60, 2154.10, 105, 1.36, 1.14),
    (-646.80, 2153.80, 105, 1.14, 0.92),
    (-644.60, 2153.70, 105, 1.48, 1.26),
    (-642.60, 2153.30, 105, 1.66, 1.48),
    (-640.50, 2153.00, 105, 1.56, 1.40),
    (-638.50, 2152.60, 105, 1.72, 1.54),
    (-636.40, 2152.20, 105, 1.44, 1.24),
    (-634.30, 2151.90, 105, 1.26, 1.04),
    (-631.80, 2151.60, 105, 1.38, 1.16),
    (-565.66, 2153.64,   8, 1.15, 1.04),
    (-594.50, 2153.76,   7, 1.27, 1.16),
    (-582.89, 2153.76,   7, 1.13, 1.03),
    (-562.80, 2155.10, 102, 1.22, 1.22),
    (-752.90, 2156.40, 101, 0.99, 1.01),
    (-590.73, 2157.15,   4, 1.34, 1.22),
    (-585.78, 2158.21,   8, 1.30, 1.18),
    (-564.18, 2164.49,   7, 1.11, 1.01),
    (-561.00, 2166.70, 102, 1.29, 1.29),
    (-752.40, 2168.20, 101, 0.96, 0.98),
    (-583.86, 2181.24,   7, 1.06, 0.96),
    (-600.56, 2181.74,   7, 1.21, 1.10),
    (-613.47, 2183.97,   4, 1.30, 1.18),
    (-658.75, 2186.37,   7, 1.06, 0.96),
    (-677.92, 2188.19,   7, 1.16, 1.06),
    (-689.68, 2189.10,   4, 1.07, 0.97),
    (-708.34, 2190.70,   4, 1.06, 0.97),
    (-720.85, 2191.50,   7, 1.19, 1.08),
];

/// The record a Dolores row of [`DOLORES_PALM_RECORDS`] or [`DOLORES_PALM_RECORDS_HELD`] stands on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PalmRecord {
    /// A record of the DataSF street tree list (dataset tkzw-k3nq, San Francisco Public Works,
    /// PDDL 1.0; `public/data/sf/sf-tree-sizes.json.gz`): its tree id, its point (1:1 metres,
    /// the file's decimetres over 10) and its species as the list names it.
    DataSf { treeid: u32, x: f64, z: f64, species: &'static str },
    /// An OpenStreetMap `natural=tree` node (ODbL 1.0; the bbbike snapshot
    /// `external/osm/SanFrancisco.osm.gz`, sha256 adf13b0a70df1c2d…): its id, latitude and
    /// longitude, and its `species`, `leaf_type` and `height` (metres) tags.
    Osm { node: u64, lat: f64, lon: f64, species: Option<&'static str>, leaf_type: &'static str, height_m: Option<f32> },
    /// The city's own plan of the park's trees: San Francisco Planning Department, case
    /// 2011.1355E, the 2013 appeal packet's environmental document and its Figure 12, Proposed
    /// Tree Plan (a public record; facts only). It gives a place in words or on the drawing,
    /// `place`, so the point is the row's own.
    Plan { x: f64, z: f64, species: &'static str, place: &'static str },
}

/// A latitude and longitude in the table's frame: the city's survey frame
/// ([`eo_data::Frame::sf`], the one the list's points are in), 1:1 metres, `x` east, `z` south.
pub fn sf_plan_xz(lat: f64, lon: f64) -> [f64; 2] {
    let f = eo_data::Frame::sf();
    [(lon - f.center_lon) * f.m_per_deg_lon, (f.center_lat - lat) * f.m_per_deg_lat]
}

impl PalmRecord {
    /// The record's point in the table's frame ([`sf_plan_xz`]).
    pub fn xz(&self) -> [f64; 2] {
        match *self {
            PalmRecord::DataSf { x, z, .. } | PalmRecord::Plan { x, z, .. } => [x, z],
            PalmRecord::Osm { lat, lon, .. } => sf_plan_xz(lat, lon),
        }
    }
}

/// How big a corrected Dolores row draws: a uniform scale either way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PalmSize {
    /// The record's height (metres): the scale that stands the model's top
    /// ([`specimen_top_m`]) that far over the ground. Its crown is the model's at that height
    /// (INFERRED: no record of the crown's spread).
    Height(f32),
    /// INFERRED, no height recorded: the scale the table gives the other rows of the record's
    /// DataSF planting series already drawn as the new kind (their median,
    /// [`PHOENIX_SERIES_SCALE`]). The height it gives is not a record's.
    Series(f32),
}

/// One row of [`DOLORES_PARK_PLANTS`] corrected by its record (`--no-dolores-palm-records` off).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PalmRecordFix {
    /// The row's surveyed point, as the table gives it.
    pub row: [f64; 2],
    /// The row's kind code and scale in the table (what `--no-dolores-palm-records` draws).
    pub was: (u8, f32, f32),
    /// The record within 1 m of the row.
    pub record: PalmRecord,
    /// The kind code the record's species takes (a fan palm, or the date palm: the one
    /// feather-palm model).
    pub code: u8,
    pub size: PalmSize,
}

/// A Dolores row its record contradicts that [`DOLORES_PALM_RECORDS`] leaves as the table
/// draws it until the owner decides: `why` says what the record says and why it is not followed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PalmRecordHeld {
    /// The row's surveyed point, as the table gives it.
    pub row: [f64; 2],
    /// The record within 1 m of the row.
    pub record: PalmRecord,
    pub why: &'static str,
}

/// The date palm model's top over its base at scale 1 (eo-render `vegetation_models.rs`
/// `date_palm`, its cook seed and near level; a test there keeps the two in step), metres.
pub const PARK_DATE_PALM_TOP_M: f32 = 11.67;

/// How far a standing park specimen's base sinks under the ground ([`plant_dolores_park`]; a hedge or flax 0.15), metres.
const SPECIMEN_SINK_M: f64 = 0.16;

/// A specimen kind code's model top at scale 1 (metres), where a record's height can size it.
pub fn specimen_top_m(code: u8) -> Option<f32> {
    (code == 100 + PARK_DATE_PALM).then_some(PARK_DATE_PALM_TOP_M)
}

/// The scale the table gives the Dolores St median's Canary Island date palms of DataSF
/// planting series 234347-234358 (site `Median : Yard`, DBH 22-45 in) already drawn as the
/// date palm: 234347 1.18, 234348 1.26, 234354 1.12, 234355 1.24, 234356 1.29, 234357 1.22 and
/// 234358 1.29, their median (a test recomputes it from the table and the list). INFERRED: the
/// series' other five, 234349-234353, have no recorded height and take it, a top of 14.31 m;
/// the table's own scales for them were hand-set for the 31.75 m fan palm.
pub const PHOENIX_SERIES_SCALE: f32 = 1.24;

/// The Dolores palm rows whose kind or size their record contradicts (2026-12-09). A row's
/// record is the DataSF list's record or OSM `natural=tree` node within 1 m of it; its species
/// (the species table, eo-props `sf-tree-species-v1.json`, for a named species; else the
/// node's `leaf_type`) makes it a fan palm, a feather palm or no palm, and a node's `height`
/// tag gives its top. A row is corrected where the drawn kind is a palm or the record's is, and
/// the two differ, or where the record's height is not the drawn top; a test joins every row
/// of the table to both datasets and checks each such row is here or in
/// [`DOLORES_PALM_RECORDS_HELD`]. Every other row is drawn as the table gives it.
///
/// * DataSF 234349-234353, Canary Island date palms (feather) on the Dolores St median, drawn
///   as the 31 m tall fan palm (tops 25.9-37.9 m, non-uniform scales hand-set for that model):
///   the date palm at [`PHOENIX_SERIES_SCALE`] (an INFERRED size, see there). Their OSM twins
///   2-3 m away (9756158405-409) keep their own rows: an open question for the owner.
/// * OSM 9756178633-636, young Chilean wine palms (*Jubaea chilensis*, feather, `height` 8 and
///   9), drawn 12.2-12.7 m tall: the date palm (the one feather-palm model; Jubaea has none of
///   its own, an open question for the owner) at their tagged height.
/// * The palm in the circle of the 19th Street Promenade, drawn as a stout fan palm: a Canary
///   Island date palm of 1913 by the city's plan of the park. INFERRED: its size, that of the
///   Dolores St median's palms of the same kind and years ([`PHOENIX_SERIES_SCALE`]).
#[rustfmt::skip]
pub const DOLORES_PALM_RECORDS: &[PalmRecordFix] = &[
    PalmRecordFix { row: [-572.60, 2029.10], was: (101, 1.06, 0.96), record: PalmRecord::DataSf { treeid: 234349, x: -572.6, z: 2029.1, species: "Phoenix canariensis :: Canary Island Date Palm" }, code: 100 + PARK_DATE_PALM, size: PalmSize::Series(PHOENIX_SERIES_SCALE) },
    PalmRecordFix { row: [-572.00, 2040.90], was: (101, 1.12, 1.18), record: PalmRecord::DataSf { treeid: 234350, x: -572.0, z: 2040.9, species: "Phoenix canariensis :: Canary Island Date Palm" }, code: 100 + PARK_DATE_PALM, size: PalmSize::Series(PHOENIX_SERIES_SCALE) },
    PalmRecordFix { row: [-570.70, 2052.00], was: (101, 0.92, 0.82), record: PalmRecord::DataSf { treeid: 234351, x: -570.7, z: 2052.0, species: "Phoenix canariensis :: Canary Island Date Palm" }, code: 100 + PARK_DATE_PALM, size: PalmSize::Series(PHOENIX_SERIES_SCALE) },
    PalmRecordFix { row: [-569.60, 2064.90], was: (101, 1.16, 1.20), record: PalmRecord::DataSf { treeid: 234352, x: -569.6, z: 2064.9, species: "Phoenix canariensis :: Canary Island Date Palm" }, code: 100 + PARK_DATE_PALM, size: PalmSize::Series(PHOENIX_SERIES_SCALE) },
    PalmRecordFix { row: [-568.30, 2078.90], was: (101, 1.14, 1.18), record: PalmRecord::DataSf { treeid: 234353, x: -568.3, z: 2078.9, species: "Phoenix canariensis :: Canary Island Date Palm" }, code: 100 + PARK_DATE_PALM, size: PalmSize::Series(PHOENIX_SERIES_SCALE) },
    PalmRecordFix { row: [-595.98, 1998.18], was: (102, 1.10, 1.10), record: PalmRecord::Osm { node: 9756178636, lat: 37.759929, lon: -122.4261736, species: Some("Jubaea chilensis"), leaf_type: "palm", height_m: Some(9.0) }, code: 100 + PARK_DATE_PALM, size: PalmSize::Height(9.0) },
    PalmRecordFix { row: [-595.92, 2004.63], was: (102, 1.10, 1.10), record: PalmRecord::Osm { node: 9756178635, lat: 37.7598707, lon: -122.4261729, species: Some("Jubaea chilensis"), leaf_type: "palm", height_m: Some(8.0) }, code: 100 + PARK_DATE_PALM, size: PalmSize::Height(8.0) },
    PalmRecordFix { row: [-595.34, 2014.48], was: (102, 1.08, 1.08), record: PalmRecord::Osm { node: 9756178634, lat: 37.7597816, lon: -122.4261662, species: Some("Jubaea chilensis"), leaf_type: "palm", height_m: Some(8.0) }, code: 100 + PARK_DATE_PALM, size: PalmSize::Height(8.0) },
    PalmRecordFix { row: [-594.69, 2021.10], was: (102, 1.06, 1.06), record: PalmRecord::Osm { node: 9756178633, lat: 37.7597217, lon: -122.4261589, species: Some("Jubaea chilensis"), leaf_type: "palm", height_m: Some(8.0) }, code: 100 + PARK_DATE_PALM, size: PalmSize::Height(8.0) },
    PalmRecordFix { row: [-678.18, 2015.78], was: (100, 0.91, 0.91), record: PalmRecord::Plan { x: -678.18, z: 2015.78, species: "Phoenix canariensis", place: "center of promenade (1913)" }, code: 100 + PARK_DATE_PALM, size: PalmSize::Series(PHOENIX_SERIES_SCALE) },
];

/// Dolores palm rows whose species the city's plan of the park names ([`PalmRecord::Plan`]) and
/// whose drawn model and size stay: the species picks the grown palm's kind (`--grown-palms`,
/// eo-app `grown_palms`). Figure 12 marks eight Mexican fan palms between the playground and
/// Dolores St; these two rows stand among them (two more there already are that kind).
pub const DOLORES_PALM_SPECIES: &[([f64; 2], &str)] = &[([-592.18, 2099.16], "Washingtonia robusta"), ([-601.26, 2096.10], "Washingtonia robusta")];

/// The Dolores palm rows a record within 1 m contradicts that are drawn as the table gives
/// them, with or without `--no-dolores-palm-records`, until the owner decides (2026-12-09
/// review): following the record would take a guess the data does not settle.
#[rustfmt::skip]
pub const DOLORES_PALM_RECORDS_HELD: &[PalmRecordHeld] = &[
    PalmRecordHeld {
        row: [-583.40, 1879.80],
        record: PalmRecord::DataSf { treeid: 25011, x: -583.4, z: 1879.8, species: "Brahea edulis :: Guadalupe Palm" },
        why: "drawn as the date palm; the record names a fan palm, but its own trunk is a date palm's: DBH 50 in, where 85 of the list's 97 Guadalupe palms with a DBH are under 50 in (median 13 in), and it is one of the median's DataSF 25007-25015 (odd ids, site Median : Cutout) whose other four are Canary Island date palms of DBH 50-90 in; no OSM node within 3 m. Keep the date palm, or draw a fan palm?",
    },
    PalmRecordHeld {
        row: [-560.49, 2045.29],
        record: PalmRecord::Osm { node: 13083732761, lat: 37.759503, lon: -122.4257702, species: None, leaf_type: "broadleaved", height_m: None },
        why: "drawn as the medium fan palm; the node is a broadleaf street tree with no species or height. DataSF 5473, 3.27 m away, is a Saint Mary magnolia (Magnolia grandiflora, DBH 3 in, planted 2016-06-08) that the street tree list (eo-props props-js) also holds, 6.4 m tall, so the row may double a street-walk tree, and no park kind is a magnolia. Drop the row, or draw which broadleaf at what size?",
    },
];

/// A table row's kind code and scale: with `records`, as its record in
/// [`DOLORES_PALM_RECORDS`] gives them, a uniform scale (a row with none as the table gives
/// it); without (`--no-dolores-palm-records`), the table's.
fn dolores_row(px: f64, pz: f64, code: u8, sc_xz: f32, sc_y: f32, records: bool) -> (u8, f32, f32) {
    let Some(f) = records.then(|| DOLORES_PALM_RECORDS.iter().find(|f| f.row == [px, pz])).flatten() else {
        return (code, sc_xz, sc_y);
    };
    let s = match f.size {
        PalmSize::Height(h) => ((h as f64 + SPECIMEN_SINK_M) / specimen_top_m(f.code).expect("a sized code has a model top") as f64) as f32,
        PalmSize::Series(s) => s,
    };
    (f.code, s, s)
}

/// Places the curated Mission Dolores Park trees, palms, spring blossom trees and
/// playground-border shrubs inside `[x0, x1) x [z0, z1)` using surveyed 1:1 coordinates
/// scaled onto the runtime ground plan. Tile ownership is decided on the canonical scaled
/// coordinate before any small curb/median unpaved nudge, preventing duplicates across
/// 128 m tile boundaries. The rows [`DOLORES_PALM_RECORDS`] corrects follow their records
/// unless `--no-dolores-palm-records` is given.
fn plant_dolores_park(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, out: &mut Vec<Plant>) {
    plant_dolores_park_with(x0, z0, x1, z1, site, dolores_palm_records(), out)
}

/// [`plant_dolores_park`] with the palm rows' records on or off (`records`).
fn plant_dolores_park_with(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, records: bool, out: &mut Vec<Plant>) {
    let scale = eo_data::groundscale::scale();
    // Fast bbox reject in scaled world metres for tiles outside Mission Dolores Park + Dolores St median.
    if x1 <= -790.0 * scale || x0 >= -555.0 * scale || z1 <= 1835.0 * scale || z0 >= 2205.0 * scale {
        return;
    }
    const NUDGES: &[[f64; 2]] = &[
        [0.0, 0.0],
        [-1.6, 0.0],
        [1.6, 0.0],
        [0.0, -1.6],
        [0.0, 1.6],
        [-3.2, 0.0],
        [3.2, 0.0],
        [0.0, 3.2],
        [0.0, -3.2],
    ];
    let check_hardscape = crate::dolores_park::enabled();
    for (idx, &(px, pz, code, sc_xz, sc_y)) in DOLORES_PARK_PLANTS.iter().enumerate() {
        let (code, sc_xz, sc_y) = dolores_row(px, pz, code, sc_xz, sc_y, records);
        let (wx0, wz0) = (px * scale, pz * scale);
        if wx0 < x0 || wx0 >= x1 || wz0 < z0 || wz0 >= z1 {
            continue;
        }
        let mut chosen: Option<(f64, f64, Site)> = None;
        for &[dx, dz] in NUDGES {
            let (wx, wz) = (wx0 + dx, wz0 + dz);
            if check_hardscape && crate::dolores_park::is_hardscape(wx, wz) {
                continue;
            }
            if let Some(s) = site(wx, wz) {
                chosen = Some((wx, wz, s));
                break;
            }
        }
        let Some((wx, wz, s)) = chosen else { continue };
        let h_yaw = hash(idx as i64, 71, 311);
        let h_var = hash(idx as i64, 72, 311) as f32;
        let h_warm = hash(idx as i64, 74, 311) as f32;
        let h_rank = hash(idx as i64, 73, 311) as f32;
        let yaw = (h_yaw + idx as f64 * 0.618_033_988_75).fract() * std::f64::consts::TAU;
        if code >= 100 {
            let sp = (code - 100).min(PARK_SPECIMENS - 1);
            let is_low = matches!(sp, PARK_SHRUB_HEDGE | PARK_FLAX_AGAVE);
            let sink = if is_low { 0.15 } else { SPECIMEN_SINK_M };
            let tint = match sp {
                PARK_BLOSSOM_TREE => {
                    let v = 0.92 + 0.14 * h_var;
                    [v, v * 0.97, v * 1.01]
                }
                PARK_FAN_PALM_TALL => {
                    let v = 0.88 + 0.20 * h_var;
                    [v * 0.99, v, v * 0.96]
                }
                PARK_FAN_PALM_STOUT | PARK_FAN_PALM_STOUT_B | PARK_FAN_PALM_STOUT_C | PARK_FAN_PALM_MED => {
                    let v = 0.84 + 0.18 * h_var;
                    let w = 0.94 + 0.12 * h_warm;
                    [v * w, v, v * (0.98 - 0.06 * h_warm)]
                }
                PARK_EUCALYPTUS_WEEPING => {
                    let v = 0.92 + 0.16 * h_var;
                    [v * 1.03, v, v * 0.94]
                }
                PARK_DATE_PALM => {
                    let v = 0.86 + 0.18 * h_var;
                    [v * 0.95, v, v * 0.96]
                }
                PARK_SHRUB_HEDGE => {
                    // Near-neutral tint so glossy emerald leaves and crimson Metrosideros blooms stay true.
                    let v = 0.88 + 0.18 * h_var;
                    [v * 0.98, v * 1.01, v * 0.98]
                }
                _ => {
                    // Rich California olive-emerald flax (never neon-lime).
                    let v = 0.78 + 0.18 * h_var;
                    [v * 0.95, v * 0.99, v * 0.92]
                }
            };
            let grad = if is_low {
                let g = s.grad();
                [g[0] * 0.72, g[1] * 0.72]
            } else {
                [0.0, 0.0]
            };
            out.push(Plant {
                kind: Kind::ParkSpecimen(sp),
                pos: [wx, s.y - sink, wz],
                yaw,
                scale: [sc_xz, sc_y, sc_xz],
                rank: h_rank,
                tint,
                grad,
                tip: TIP_NONE,
            });
        } else {
            let sp = (code as usize).min(TREE_SPECIES - 1);
            let v = if matches!(sp, 7 | 8) { 0.76 + 0.22 * h_var } else { 0.84 + 0.24 * h_var };
            let se_warm = if px > -602.0 && pz > 2110.0 && pz < 2138.0 { [1.16f32, 0.98, 0.74] } else { [1.0, 1.0, 1.0] };
            let base = TREE_LEAF_TINT[sp];
            out.push(Plant {
                kind: Kind::Tree(sp as u8),
                pos: [wx, s.y - 0.14, wz],
                yaw,
                scale: [sc_xz, sc_y, sc_xz],
                rank: h_rank,
                tint: [base[0] * v * se_warm[0], base[1] * v * se_warm[1], base[2] * v * se_warm[2]],
                grad: [0.0, 0.0],
                tip: TIP_NONE,
            });
        }
    }
}

/// The fine layer over [x0, x1) x [z0, z1): grass bunches, short tufts and,
/// on `day_of_year` inside the bloom window, wildflowers.
pub fn plant_fine(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, day_of_year: f64, sw: Switches, out: &mut Vec<Plant>) {
    plant_fine_with(x0, z0, x1, z1, site, day_of_year, sw, &Extra::none(), out)
}

/// How far into its bloom window a day is (0 out of it, 1 in its middle;
/// three-week ramps at each end).
pub fn bloom(day_of_year: f64, g3: Gg3) -> f64 {
    let (a, b) = if g3.bloom_date { BLOOM_DAYS_CITED } else { BLOOM_DAYS };
    smoothstep(a, a + 21.0, day_of_year) * (1.0 - smoothstep(b - 21.0, b, day_of_year))
}

/// `plant_fine` with the round-3 rules: nothing on rock cover; within the
/// NAIP image the sward on the low cover (and in the scrub's gaps), tufts on
/// the bare ground, and in the bloom window the wildflowers on the open grass.
#[allow(clippy::too_many_arguments)]
pub fn plant_fine_with(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, day_of_year: f64, sw: Switches, ex: &Extra, out: &mut Vec<Plant>) {
    if !sw.ground_cover {
        return;
    }
    let g3 = ex.g3;
    let bloom = bloom(day_of_year, g3);
    // the flora pass (`--no-grass-ramp`): the guide's month table for the meadow's cure.
    let season = if ex.fl.ramp { crate::flora::grass_cure(day_of_year) } else { eo_look::season::dryness(day_of_year) as f64 };
    lattice(x0, z0, x1, z1, GRASS_PITCH_M, 4, &mut |x, z, ix, iz| {
        let Some(s) = site(x, z) else { return };
        let Some(cover) = s.cover else { return };
        if !plantable(cover, g3) {
            return;
        }
        let slope = s.slope_deg();
        let patch = field(x, z, 9.0, 41);
        let naip = ex.at(x, z, NAIP_PLANT_BOX_M).filter(|_| !matches!(cover, Cover::Wood | Cover::WoodGreen | Cover::Lawn));
        // (grass, tuft, flower) chances by cover; within the NAIP image by what it shows:
        // a near-continuous sward on the low cover (the 1.3 m patches overlap at 0.9),
        // grass at the scrub's edges and gaps, sparse tufts on bare ground, and the
        // spring flowers on the open grass (INFERRED shares).
        let (g, t, f) = if let Some(n) = naip {
            let (c, l, b) = (n.canopy as f64, n.low as f64, n.bare as f64);
            (0.92 * l + 0.45 * c, 0.12 * b + 0.05 * l, 0.16 * l)
        } else {
            match cover {
                Cover::WildGrass => (0.6 + 0.3 * patch, 0.1, 0.06),
                Cover::Scrub | Cover::TallScrub => (0.45 + 0.3 * patch, 0.1, 0.03),
                Cover::DuneScrub => (0.08, 0.35 + 0.2 * patch, 0.02),
                // a mown lawn carries nothing a bunch or tuft would draw (its blades are under 5 cm).
                Cover::Lawn => return,
                Cover::Wood | Cover::WoodGreen => (0.06, 0.18 * patch, 0.0),
                Cover::Bare => (0.04, 0.1 * patch, 0.01),
                Cover::Rock => (0.1, 0.08, 0.02),
                Cover::Cliff => (0.12 * (1.0 - outcrop_patch(x, z, cover)), 0.12, 0.01),
            }
        };
        let steep = 1.0 - 0.6 * smoothstep(40.0, 60.0, slope);
        let r = hash(ix, iz, 3);
        let flowers = f * bloom * smoothstep(0.35, 0.8, field(x, z, 14.0, 43));
        if ex.fl.bluff && ex.g2.cover && serpentine_bluff(&s, z) && matches!(cover, Cover::Cliff | Cover::Bare | Cover::Rock) {
            // the flora pass: the serpentine bluff faces' sparse low scrub over the rock
            // (20-50 % plant cover, field guide 1.4, estimate), none on the steepest faces.
            let share = 0.45 * (1.0 - outcrop_patch(x, z, cover)) * (1.0 - smoothstep(48.0, 62.0, slope)) + 0.1;
            if hash(ix, iz, 151) < share {
                let cured = meadow_cured(x, z, &s, season, ex.g3x.breakup);
                let kind = crate::flora::bluff_kind(x, z, ix, iz);
                let sc = 0.7 + 0.3 * hash(ix, iz, 4) as f32;
                let plant = Plant { kind: Kind::Meadow(kind), pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc; 3], rank: hash(ix, iz, 8) as f32, tint: meadow_patch_tint(kind, cured, 0.93 + 0.14 * hash(ix, iz, 20) as f32), grad: s.grad(), tip: TIP_NONE };
                out.push(plant);
                if ex.fl.flowers {
                    push_bloom(&plant, kind, 0.35, day_of_year, false, out);
                }
            }
            return;
        }
        // the second flora pass (`--no-knoll-ground`): the bare knoll's top and cut face
        // carry sparse cured grass and, on the face, chert rubble; nothing else.
        let (kt, kf) = crate::flora2::knoll_site(site, &s, x, z, naip);
        if hash(ix, iz, 202) < kt.max(kf) {
            let k = kt + kf;
            let grass = (crate::flora2::KNOLL_GRASS.0 * kt + crate::flora2::KNOLL_GRASS.1 * kf) / k.max(1e-9);
            let r = hash(ix, iz, 203);
            if r < grass {
                // cured annual grass in sparse seed-stalk tufts, bleached with the season
                let k = crate::flora::MEADOW_SEED_STALKS;
                let sc = 0.55 + 0.35 * hash(ix, iz, 112) as f32;
                let tint = crate::flora::bleached_tint(meadow_patch_tint(k, 1.0, 0.9 + 0.2 * hash(ix, iz, 20) as f32), MEADOW_LIVE[k as usize], crate::flora::grass_bleach(day_of_year));
                out.push(Plant { kind: Kind::Meadow(k), pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc; 3], rank: hash(ix, iz, 8) as f32, tint, grad: s.grad(), tip: TIP_NONE });
            } else if r < grass + crate::flora2::KNOLL_RUBBLE * kf / k.max(1e-9) {
                let (a, b) = crate::flora2::KNOLL_RUBBLE_M;
                let size = ((a + (b - a) * hash(ix, iz, 204).powf(1.5)) * 1.25) as f32;
                let tint = crate::flora::CHERT_RIBBON_SRGB.map(|c| srgb_to_linear(c) / crate::hill_rock::ROCK_SHADE * (0.8 + 0.4 * hash(ix, iz, 205) as f32));
                out.push(Plant { kind: Kind::Rock((hash(ix, iz, 206) * 2.0) as u8 % 2), pos: [x + hash(ix, iz, 207) - 0.5, s.y - 0.25 * size as f64, z + hash(ix, iz, 208) - 0.5], yaw: hash(ix, iz, 209) * std::f64::consts::TAU, scale: [size, size * 0.55, size * 0.8], rank: hash(ix, iz, 8) as f32, tint, grad: s.grad(), tip: crate::flora::TIP_RIBBON });
            }
            return;
        }
        if ex.g2.cover && meadow_ground(cover, naip) {
            // the third pass: bare eroded ground stays bare (a sparse tuft in some
            // cells), and the scrub stands as mounds in place of the meadow patch.
            if ex.g3x.bare && hash(ix, iz, 110) < bare_soil_with(x, z, &s, naip, ex.fl.chert) {
                // scrub stands over the soil on a ridge's flanks (the seaward slopes'
                // mounds with the eroded soil between: the photographs' foreground),
                // not on its flatter top or on a steep face.
                let flank = smoothstep(16.0, 26.0, slope) * (1.0 - smoothstep(36.0, 44.0, slope));
                if ex.g3x.scrub && hash(ix, iz, 113) < scrub_share(x, z, &s, cover, naip, ex.g3x) * scrub_terrain(&s, ex.fl) * MOUNDS_PER_CELL * flank {
                    let n0 = out.len();
                    plant_mound(x, z, ix, iz, &s, bloom, ex.g3x, ex.fl, day_of_year, out);
                    if out.get(n0).is_some_and(|p| !shrub_clearance_ok(site, p.pos[0], p.pos[2])) {
                        out.truncate(n0);
                    }
                }
                if ex.fl.flowers && slope < 50.0 {
                    // the flora pass: the cut face's sparse mustard in its stands (in bloom).
                    let (a, b) = crate::flora::MUSTARD_BLOOM;
                    let on = smoothstep(a - 10.0, a + 5.0, day_of_year) * (1.0 - smoothstep(b - 5.0, b + 10.0, day_of_year));
                    if on > 0.5 && warped(x, z, 7.0, 161) > crate::flora::MUSTARD_STAND && hash(ix, iz, 170) < crate::flora::MUSTARD_FACE_SHARE {
                        let n0 = out.len();
                        push_mustard(x, z, ix, iz, &s, out);
                        if out.get(n0).is_some_and(|p| site(p.pos[0], p.pos[2]).is_none()) {
                            out.truncate(n0);
                        }
                    }
                }
                {
                    let cured = meadow_cured(x, z, &s, season, ex.g3x.breakup);
                    let sc = 0.8 + 0.4 * hash(ix, iz, 112) as f32;
                    out.push(Plant { kind: Kind::Meadow(MEADOW_BARE), pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc; 3], rank: hash(ix, iz, 8) as f32, tint: meadow_patch_tint(MEADOW_BARE, cured, 0.9 + 0.2 * hash(ix, iz, 20) as f32), grad: s.grad(), tip: TIP_NONE });
                }
                return;
            }
            // the flora pass's chert ground: the warm shoulders the old bare rule stripped
            // (the overlook's disturbed ground) are dense scrub, not bare and not meadow.
            let shoulder = ex.fl.chert && ex.g3x.bare && bare_soil(x, z, &s, naip) > crate::flora::SHOULDER_MIN;
            if ex.fl.flowers && shoulder && slope < 45.0 {
                // the flora pass's flowers: the overlook's annual mustard in its spring
                // bloom, clustered and sparse among the shoulder's scrub.
                let (a, b) = crate::flora::MUSTARD_BLOOM;
                let on = smoothstep(a - 10.0, a + 5.0, day_of_year) * (1.0 - smoothstep(b - 5.0, b + 10.0, day_of_year));
                if on > 0.5 && warped(x, z, 7.0, 161) > crate::flora::MUSTARD_STAND && hash(ix, iz, 162) < crate::flora::MUSTARD_SHARE {
                    let n0 = out.len();
                    push_mustard(x, z, ix, iz, &s, out);
                    if out.get(n0).is_some_and(|p| site(p.pos[0], p.pos[2]).is_none()) {
                        out.truncate(n0);
                    }
                    return;
                }
            }
            if ex.g3x.scrub && shoulder && slope < 50.0 && hash(ix, iz, 152) < crate::flora::SHOULDER_SCRUB {
                // wind-pruned low on the exposed shoulder (prostrate coyote brush 0.3-0.6 m, REF).
                let n0 = out.len();
                plant_mound(x, z, ix, iz, &s, bloom, ex.g3x, ex.fl, day_of_year, out);
                if out.get(n0).is_some_and(|p| !shrub_clearance_ok(site, p.pos[0], p.pos[2])) {
                    out.truncate(n0);
                } else {
                    for p in &mut out[n0..] {
                        p.scale = [p.scale[0] * 0.8, p.scale[1] * crate::flora::SHOULDER_LOW, p.scale[2] * 0.8];
                    }
                }
                return;
            }
            if ex.g3x.scrub && hash(ix, iz, 113) < scrub_share(x, z, &s, cover, naip, ex.g3x) * scrub_terrain(&s, ex.fl) * MOUNDS_PER_CELL {
                let n0 = out.len();
                plant_mound(x, z, ix, iz, &s, bloom, ex.g3x, ex.fl, day_of_year, out);
                if out.get(n0).is_some_and(|p| !shrub_clearance_ok(site, p.pos[0], p.pos[2])) {
                    out.truncate(n0);
                }
                return;
            }
            // the second pass: a continuous meadow (a patch in every cell), the
            // spring flowers over it where the first pass drew them.
            if r < flowers {
                let tint = meadow_tint(x, z, ix, iz, &s, cover, season, bloom).0.map(|c| (c * GRASS_GAIN).min(4.0));
                let sc = 0.75 + 0.55 * hash(ix, iz, 4) as f32;
                out.push(Plant { kind: Kind::Flower(if field(x, z, 25.0, 47) < 0.6 { 0 } else { 1 }), pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc; 3], rank: hash(ix, iz, 8) as f32, tint, grad: s.grad(), tip: TIP_NONE });
            }
            if ex.fl.bluff && serpentine_bluff(&s, z) {
                // the flora pass: the serpentine bluff's low scrub in place of the meadow.
                let cured = meadow_cured(x, z, &s, season, ex.g3x.breakup);
                let kind = crate::flora::bluff_kind(x, z, ix, iz);
                let sc = 0.85 + 0.3 * hash(ix, iz, 4) as f32;
                let plant = Plant { kind: Kind::Meadow(kind), pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc; 3], rank: hash(ix, iz, 8) as f32, tint: meadow_patch_tint(kind, cured, 0.93 + 0.14 * hash(ix, iz, 20) as f32), grad: s.grad(), tip: TIP_NONE };
                out.push(plant);
                if ex.fl.flowers {
                    push_bloom(&plant, kind, 0.35, day_of_year, false, out);
                }
                return;
            }
            let n0 = out.len();
            plant_meadow(x, z, ix, iz, &s, cover, naip, season, ex.g2, ex.g3x.breakup, out);
            // Keep any companion scrub shrub pushed by `plant_meadow` clear of hardscape edges.
            if out.len() > n0 + 1 && matches!(out.last().map(|p| p.kind), Some(Kind::Shrub(_))) {
                let p = out[out.len() - 1];
                if !shrub_clearance_ok(site, p.pos[0], p.pos[2]) {
                    out.pop();
                }
            }
            // (`--no-city-grass`) the city's open grassland: its grass patches stand as the
            // annual grassland's canopy while the grasses stand (before the ramp's bleach).
            let mut annual = false;
            if naip.is_some() && ex.g2.types {
                let stand = annual_stand(day_of_year);
                if stand > ANNUAL_STAND_MIN && (ex.annual)(x, z) {
                    annual = annual_patch(out.get_mut(n0), x, z, ix, iz, &s, season, stand, ex.g3x.breakup);
                }
            }
            if ex.fl.ramp {
                // September and October's bleached grey-tan on the patch (the city's annual
                // canopy: after the first rains, [`annual_bleach`]).
                if let Some(Plant { kind: Kind::Meadow(k), tint, .. }) = out.get_mut(n0) {
                    let bleach = if *k == MEADOW_ANNUAL { annual_bleach(day_of_year) } else { crate::flora::grass_bleach(day_of_year) };
                    *tint = crate::flora::bleached_tint(*tint, MEADOW_LIVE[*k as usize], bleach);
                }
                // the annual grasses' seed stalks over the open grassland (not the scrub's
                // cells: those returned above), in stands, cured with the season.
                // (the city's annual canopy carries its own heads: no stalks over it.)
                let share = crate::flora::seed_stalks(day_of_year) * smoothstep(0.3, 0.65, warped(x, z, 6.0, 144)) * (1.0 - smoothstep(30.0, 45.0, slope));
                if !annual && hash(ix, iz, 145) < share {
                    let cured = meadow_cured(x, z, &s, season, ex.g3x.breakup);
                    let k = crate::flora::MEADOW_SEED_STALKS;
                    let sc = 0.8 + 0.45 * hash(ix, iz, 146) as f32;
                    let (jx, jz) = (hash(ix, iz, 147) - 0.5, hash(ix, iz, 148) - 0.5);
                    let (px, pz) = (x + jx * 0.6, z + jz * 0.6);
                    if site(px, pz).is_some() {
                        let tint = crate::flora::bleached_tint(meadow_patch_tint(k, cured + 0.1, 1.0), MEADOW_LIVE[k as usize], crate::flora::grass_bleach(day_of_year));
                        out.push(Plant { kind: Kind::Meadow(k), pos: [px, s.y - GRASS_SINK_M, pz], yaw: hash(ix, iz, 149) * std::f64::consts::TAU, scale: [sc; 3], rank: hash(ix, iz, 150) as f32, tint, grad: s.grad(), tip: TIP_NONE });
                    }
                }
            }
            return;
        }
        let kind = if r < flowers {
            Kind::Flower(if field(x, z, 25.0, 47) < 0.6 { 0 } else { 1 })
        } else if r < flowers + g * steep {
            Kind::Grass
        } else if r < flowers + (g + t) * steep {
            Kind::Tuft
        } else {
            return;
        };
        let sc = 0.75 + 0.55 * hash(ix, iz, 4) as f32;
        let tall = 0.8 + 0.45 * hash(ix, iz, 9) as f32;
        // the blade takes the ground's tone (see GRASS_GAIN), each bunch a little different.
        // value +-28 %, and a drier (redder) or greener cast per bunch (INFERRED spread): past
        // 25 m a bunch is the ground's tone (props_draw.wgsl) and this its only mark.
        let w = 0.72 + 0.56 * hash(ix, iz, 20) as f32;
        let (tint, tip) = if g3.grass_color_variety {
            let m = meadow_tint(x, z, ix, iz, &s, cover, season, bloom);
            (m.0.map(|c| c * GRASS_GAIN), m.1)
        } else {
            let dry = (hash(ix, iz, 24) as f32 - 0.5) * 0.24;
            ([s.ground[0] * GRASS_GAIN * w * (1.0 + dry), s.ground[1] * GRASS_GAIN * w, s.ground[2] * GRASS_GAIN * w * (1.0 - dry)], TIP_NONE)
        };
        let tint = match kind {
            Kind::Flower(_) => tint.map(|c| c.min(4.0)),
            _ => tint,
        };
        // sunk 7 cm: the atlas cell's root rows (a third of the tips' value) go under the
        // ground instead of drawing a dark crescent round the bunch's foot.
        out.push(Plant { kind, pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc, sc * tall, sc], rank: hash(ix, iz, 8) as f32, tint, grad: s.grad(), tip });
    });
}

/// (`--corridor-grass`) Layered urban open-parcel ground cover across Market Street's
/// surveyed vacant/unbuilt parcels (`in_market_vacant_parcel`): compacted earth/gravel
/// micro-detail mats (`MEADOW_BARE`), curled dry thatch (`MEADOW_THATCH`), and curb/wall-
/// hugging dry California grasses (`MEADOW_FESCUE`, `MEADOW_OATS`, `MEADOW_SEED_STALKS`).
/// Strictly GPU-instanced botanical models, gated by `ground_cover::corridor_grass()`,
/// with `O(1)` early return outside the surveyed Market Street parcels.
///
/// `site(x, z)` returns `Some((ground_y, grad, near_hardscape_edge))` only for open unpaved
/// parcel ground clear of buildings, sidewalks, curbs, roadways, and mapped grass lawns.
pub fn plant_corridor_vacant_ground(
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    site: &dyn Fn(f64, f64) -> Option<(f64, [f32; 2], bool)>,
    day_of_year: f64,
    out: &mut Vec<Plant>,
) {
    if !crate::ground_cover::corridor_grass() {
        return;
    }
    let s = eo_data::groundscale::scale();
    // Fast bbox reject against Market Street open/vacant parcels (raw x in 1730..2012, z in -1542..-1240).
    if x1 < 1730.0 * s || x0 > 2012.0 * s || z1 < -1542.0 * s || z0 > -1240.0 * s {
        return;
    }
    // Unwatered urban coastal lot dryness (0.50 in spring -> 0.80 in late summer/autumn).
    let summer = smoothstep(95.0, 225.0, day_of_year) * (1.0 - smoothstep(295.0, 345.0, day_of_year));
    let base_cured = 0.50 + 0.30 * summer;
    let step = 0.86;
    const LOT_SINK_M: f64 = 0.014; // shallow root seat so urban grass tussocks stand cleanly above earth
    let ix0 = (x0 / step).floor() as i64;
    let ix1 = (x1 / step).ceil() as i64;
    let iz0 = (z0 / step).floor() as i64;
    let iz1 = (z1 / step).ceil() as i64;
    for iz in iz0..iz1 {
        for ix in ix0..ix1 {
            let x = (ix as f64 + 0.12 + 0.76 * hash(ix, iz, 701)) * step;
            let z = (iz as f64 + 0.12 + 0.76 * hash(ix, iz, 702)) * step;
            if x < x0 || x >= x1 || z < z0 || z >= z1 || !crate::ground_cover::in_market_vacant_parcel(x, z) {
                continue;
            }
            let Some((y, grad, near_edge)) = site(x, z) else { continue };
            let colony = 0.62 * warped(x, z, 4.2, 709) + 0.38 * field(x, z, 1.9, 711);
            let r = hash(ix, iz, 703);
            let yaw = hash(ix, iz, 704) * std::f64::consts::TAU;
            let rank = hash(ix, iz, 705) as f32;
            let gain = 0.84 + 0.28 * hash(ix, iz, 706) as f32;
            let cured = (base_cured + (hash(ix, iz, 707) - 0.5) * 0.22).clamp(0.34, 0.92);

            if near_edge {
                // Curb & building-wall seam: dense multi-height dry California coastal grasses & thatch hugging the edge.
                let kind = if r < 0.44 {
                    MEADOW_FESCUE
                } else if r < 0.76 {
                    MEADOW_OATS
                } else if r < 0.92 {
                    MEADOW_THATCH
                } else {
                    MEADOW_BARE
                };
                let sc_xz = 0.86 + 0.44 * hash(ix, iz, 708) as f32;
                let sc_y = sc_xz * (0.82 + 0.38 * hash(ix, iz, 712) as f32);
                out.push(Plant {
                    kind: Kind::Meadow(kind),
                    pos: [x, y - LOT_SINK_M, z],
                    yaw,
                    scale: [sc_xz, sc_y, sc_xz],
                    rank,
                    tint: meadow_patch_tint(kind, cured, gain),
                    grad,
                    tip: TIP_NONE,
                });
                if (kind == MEADOW_FESCUE || kind == MEADOW_OATS) && hash(ix, iz, 713) < 0.42 {
                    let k_st = crate::flora::MEADOW_SEED_STALKS;
                    let ssc = 0.72 + 0.42 * hash(ix, iz, 714) as f32;
                    out.push(Plant {
                        kind: Kind::Meadow(k_st),
                        pos: [x, y - LOT_SINK_M, z],
                        yaw: hash(ix, iz, 715) * std::f64::consts::TAU,
                        scale: [ssc, ssc * 0.95, ssc],
                        rank,
                        tint: meadow_patch_tint(k_st, (cured + 0.08).min(0.95), gain),
                        grad,
                        tip: TIP_NONE,
                    });
                }
            } else if colony > 0.30 {
                // Cohesive interior California dry-grass / oat-fescue meadow colonies (~55-65% parcel cover).
                let dense_core = colony > 0.50;
                let kind = if dense_core {
                    if r < 0.44 {
                        MEADOW_FESCUE
                    } else if r < 0.74 {
                        MEADOW_OATS
                    } else {
                        MEADOW_THATCH
                    }
                } else if r < 0.48 {
                    MEADOW_FESCUE
                } else if r < 0.80 {
                    MEADOW_THATCH
                } else {
                    MEADOW_OATS
                };
                let sc_xz = if dense_core { 0.90 + 0.45 * hash(ix, iz, 708) as f32 } else { 0.78 + 0.38 * hash(ix, iz, 708) as f32 };
                let sc_y = sc_xz * if dense_core { 0.80 + 0.40 * hash(ix, iz, 712) as f32 } else { 0.68 + 0.34 * hash(ix, iz, 712) as f32 };
                out.push(Plant {
                    kind: Kind::Meadow(kind),
                    pos: [x, y - LOT_SINK_M, z],
                    yaw,
                    scale: [sc_xz, sc_y, sc_xz],
                    rank,
                    tint: meadow_patch_tint(kind, cured, gain),
                    grad,
                    tip: TIP_NONE,
                });
                if dense_core && hash(ix, iz, 716) < 0.30 {
                    let k_st = crate::flora::MEADOW_SEED_STALKS;
                    let ssc = 0.68 + 0.38 * hash(ix, iz, 717) as f32;
                    out.push(Plant {
                        kind: Kind::Meadow(k_st),
                        pos: [x, y - LOT_SINK_M, z],
                        yaw: hash(ix, iz, 718) * std::f64::consts::TAU,
                        scale: [ssc, ssc * 0.92, ssc],
                        rank,
                        tint: meadow_patch_tint(k_st, (cured + 0.08).min(0.95), gain),
                        grad,
                        tip: TIP_NONE,
                    });
                }
            } else if colony > 0.18 {
                // Transition apron: low curled dry thatch & compacted dark earth/gravel mats.
                if r < 0.76 {
                    let kind = if r < 0.46 { MEADOW_THATCH } else { MEADOW_BARE };
                    let sc = 0.85 + 0.42 * hash(ix, iz, 708) as f32;
                    out.push(Plant {
                        kind: Kind::Meadow(kind),
                        pos: [x, y - LOT_SINK_M, z],
                        yaw,
                        scale: [sc, sc * 0.82, sc],
                        rank,
                        tint: meadow_patch_tint(kind, (cured + 0.10).min(0.95), gain * 0.90),
                        grad,
                        tip: TIP_NONE,
                    });
                }
            } else if r < 0.48 {
                // Compacted earth/gravel interior paths between grass colonies: rich bare-earth micro-detail.
                let sc = 0.82 + 0.40 * hash(ix, iz, 708) as f32;
                out.push(Plant {
                    kind: Kind::Meadow(MEADOW_BARE),
                    pos: [x, y - LOT_SINK_M, z],
                    yaw,
                    scale: [sc, sc * 0.78, sc],
                    rank,
                    tint: meadow_patch_tint(MEADOW_BARE, (cured + 0.12).min(0.95), gain * 0.88),
                    grad,
                    tip: TIP_NONE,
                });
            }
        }
    }
}

/// The meadow patch types (`Kind::Meadow`), in the render models' order
/// (eo-render props_lib2/vegetation_models.rs `V_MEADOW`). Each patch is a
/// matted mat of dead thatch and short sward about 1.6 m across (the cells are
/// 1 m apart, so the mats overlap into a continuous cover) with its type's
/// plants over it. The headlands' grassland is coastal prairie invaded by
/// European annuals (wild oats, Avena barbata and A. fatua), with native
/// perennial bunchgrasses (red fescue, Festuca rubra; Pacific reedgrass) on
/// the steeper and fog-side slopes, clovers and forbs in the moist swales,
/// coyote brush and sagebrush scrub, and ice plant (Carpobrotus edulis)
/// sheets on the disturbed bluff edges (NPS Golden Gate, "Coastal Prairie",
/// "Coastal Scrub" and "Invasive Plants: Iceplant" pages; Ford and Hayes 2007,
/// "Northern coastal scrub and coastal prairie", in Terrestrial Vegetation of
/// California, 3rd ed., UC Press). Shares and placement weights are INFERRED.
pub const MEADOW_SWARD: u8 = 0;
/// Wild oats: tall (0.6-1.0 m) culms with drooping spikelets, over sward.
pub const MEADOW_OATS: u8 = 1;
/// Fine fescue and bunchgrass tussocks: blue-grey-green fountains of fine blades.
pub const MEADOW_FESCUE: u8 = 2;
/// Clover and broad-leaved forbs, low and dark green.
pub const MEADOW_CLOVER: u8 = 3;
/// Ice plant: a mat of fleshy three-sided leaves, green with red tips.
pub const MEADOW_ICE_PLANT: u8 = 4;
/// Dead thatch: matted pale straw with a little green sward through it.
pub const MEADOW_THATCH: u8 = 5;
/// The third pass's coastal scrub mounds (`Grass3::scrub`): rounded, lumpy
/// shrubs of small leaves in clumps, 1 m tall and 1.6 m across at scale 1
/// (planted 0.5-1.5 m tall). Northern coastal scrub on the headlands is coyote
/// brush (Baccharis pilularis) with California sagebrush (Artemisia
/// californica) and bush lupine (Lupinus arboreus) (NPS Golden Gate "Coastal
/// Scrub"; Ford and Hayes 2007). Coyote brush: bright green, small toothed leaves.
pub const MEADOW_COYOTE: u8 = 6;
/// California sagebrush: grey-green, fine and feathery.
pub const MEADOW_SAGEBRUSH: u8 = 7;
/// Bush lupine in flower: grey-green palmate leaves under clustered spikes
/// of yellow flowers (the yellow form of Lupinus arboreus, the common one on
/// the Marin headlands' bluffs: Calscape, Jepson eFlora; spring bloom).
pub const MEADOW_LUPINE: u8 = 8;
/// Bare eroded soil (`Grass3::bare`): a ragged mat of red-brown soil (the
/// Tamalpais series' eroded horizon) with a few sparse tufts of short grass.
pub const MEADOW_BARE: u8 = 9;
/// The flora pass's scrub species follow (`crate::flora::MEADOW_POISON_OAK` .. `MEADOW_TOYON`),
/// then the flora pass's grassland, bluff and flower types (`crate::flora::MEADOW_SEED_STALKS`
/// .. `MEADOW_BLOOM`), then:
///
/// The city's annual grassland (`--no-city-grass`, Docs/HILLS-PLAN.md stage H6b): a
/// standing canopy of wild oats and the other annual grasses over their own cured
/// leaves, about 0.4-0.9 m tall, with nodding panicles and spikes, darker down in the
/// canopy (eo-render `vegetation_models::annual`). It replaces the short sward, oats,
/// thatch and fescue patches on the open grassland of the city's hill parks (Bernal Heights,
/// McLaren Park, Twin Peaks, Corona Heights), outside the survey's image, while the
/// grasses stand ([`annual_stand`]). Slender and common wild oats (Avena barbata,
/// A. fatua) grow in nearly every grassland of the state, on poor and sandy soils
/// as well (Cal-IPC "Avena barbata" profile, read 25 Nov 2026); wild oat grows to
/// about 1.2 m, its spikelets hanging "like pendants from the flowering branches"
/// (UC IPM Weed Gallery, "Wild oat", read 25 Nov 2026). The hills' thin-soiled,
/// windy slopes stand lower: 0.4-0.9 m (INFERRED).
pub const MEADOW_ANNUAL: u8 = 19;
pub const MEADOW_TYPES: u8 = 20;

/// Each type's living tissue in its green state (linear albedo, the mean of its
/// blades' vertex colours, eo-render) and cured (or, for ice plant, drought-
/// reddened), and how far it follows the season's curing (0 never, 1 fully).
/// Green leaf visible reflectance 0.04-0.10 with the green peak and red over
/// blue, dry grass 0.15-0.30 red over green (USGS Spectral Library v7, Kokaly
/// et al. 2017, doi:10.5066/F7RR1WDJ; Woolley 1971, Plant Physiol. 47,
/// 656-662). The fescue's glaucous wax is bluer (the blue-green of red fescue
/// leaves); clover leaves are darker (horizontal, thick mesophyll); ice plant
/// reddens under drought (betalain pigments). Values INFERRED inside those ranges.
pub const MEADOW_LIVE: [[f32; 3]; MEADOW_TYPES as usize] = [
    [0.060, 0.095, 0.032],
    [0.072, 0.104, 0.036],
    [0.066, 0.092, 0.074],
    [0.032, 0.070, 0.020],
    [0.062, 0.112, 0.030],
    [0.060, 0.095, 0.032],
    // the scrub's leaves: coyote brush a glossy bright green, sagebrush grey-green,
    // lupine leaves grey-green (green leaf 0.04-0.12 in the green, USGS v7; the
    // photographs' sunlit coyote brush is the brightest green on the headland:
    // INFERRED inside the range), the bare patch's sparse grass the sward's.
    [0.066, 0.150, 0.026],
    [0.088, 0.112, 0.066],
    [0.070, 0.124, 0.046],
    [0.060, 0.095, 0.032],
    // the flora pass's species (`crate::flora::SPECIES`, their leaf colours linear).
    [0.127, 0.205, 0.038],
    [0.053, 0.091, 0.021],
    [0.040, 0.065, 0.021],
    [0.032, 0.061, 0.021],
    // seed stalks (the wild oats'), coast buckwheat's pale woolly leaves (140-170,
    // 150-175, 135-160) estimate, low end), the bluff herbs (the seaside daisy's
    // (90-120, 120-140, 90-110) estimate).
    [0.072, 0.104, 0.036],
    [0.230, 0.262, 0.205],
    [0.110, 0.200, 0.110],
    // the mustard's leaves (the measured near-field green (90,103,43) [P:spencer]), the bloom's white.
    [0.102, 0.136, 0.024],
    [0.8, 0.8, 0.8],
    // the city's annual grassland: the wild oats' green.
    [0.072, 0.104, 0.036],
];
pub const MEADOW_CURED: [[f32; 3]; MEADOW_TYPES as usize] = [
    [0.215, 0.178, 0.100],
    [0.280, 0.228, 0.112],
    [0.150, 0.135, 0.100],
    [0.075, 0.072, 0.036],
    [0.150, 0.075, 0.040],
    [0.215, 0.178, 0.100],
    [0.066, 0.150, 0.026],
    [0.088, 0.112, 0.066],
    [0.070, 0.124, 0.046],
    [0.215, 0.178, 0.100],
    [0.127, 0.205, 0.038],
    [0.053, 0.091, 0.021],
    [0.040, 0.065, 0.021],
    [0.032, 0.061, 0.021],
    [0.280, 0.228, 0.112],
    [0.250, 0.230, 0.180],
    [0.150, 0.170, 0.100],
    [0.102, 0.136, 0.024],
    [0.8, 0.8, 0.8],
    // the city's annual grassland: the wild oats' straw (the canopy's lit top; its
    // depth is in the model's vertex colours).
    [0.280, 0.228, 0.112],
];
/// The scrub is evergreen (its summer dullness is the dust and the older leaves: not drawn).
pub const MEADOW_CURE: [f32; MEADOW_TYPES as usize] = [1.0, 1.0, 0.55, 0.35, 0.4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.3, 0.0, 0.0, 1.0];
/// Dead thatch, weathered pale straw (linear albedo; dry grass litter 0.15-0.25
/// in the visible, USGS v7 "dry grass" and litter spectra; INFERRED): the mat's
/// and the lying blades' colour (eo-render bakes it in the dead material).
pub const MEADOW_THATCH_ALBEDO: [f32; 3] = [0.165, 0.155, 0.112];

/// Whether a cell carries the continuous meadow (`Grass2::cover`): grass and
/// scrub cover, and the land cover's bare class inside the NAIP image. The
/// 10 m land cover's bare class ("bare / sparse vegetation") takes in the
/// headland tops, which photographs show under grass; and the NAIP image is a
/// summer one, whose cured grass is as bright as bare soil, so its bare share
/// cannot tell the two apart: there the patch leans to thatch
/// ([`meadow_kind`]), so a bright summer cell reads as dead grass, not dirt.
/// Mapped paths, trails and paving never reach here (the site is None); outside
/// the image the bare class stays bare.
pub fn meadow_ground(cover: Cover, naip: Option<Naip>) -> bool {
    match cover {
        Cover::WildGrass | Cover::Scrub | Cover::TallScrub => true,
        Cover::Bare => naip.is_some(),
        _ => false,
    }
}

/// The share of a patch's sward that has cured (0 green .. 1 cured): the
/// season's dryness leaned by the same patch field, aspect, slope and hollows
/// as [`meadow_tint`], without its per-bunch term (a patch's mat is smooth
/// with its neighbours).
///
/// `breakup` (`Grass3::breakup`): the patch field domain-warped ([`warped`]).
pub fn meadow_cured(x: f64, z: f64, s: &Site, season: f64, breakup: bool) -> f64 {
    let d0 = season.clamp(0.0, 1.0);
    let f = |c: f64, k: u32| if breakup { warped(x, z, c, k) } else { field(x, z, c, k) };
    let p = 0.65 * (f(32.0, 61) - 0.5) + 0.35 * (f(11.0, 62) - 0.5);
    let patch = 2.0 * smoothstep(-0.22, 0.22, p) - 1.0;
    let lean = MEADOW_LEAN * patch - 0.1 * s.north() + 0.06 * smoothstep(10.0, 35.0, s.slope_deg()) - 0.12 * (s.hollow_m * 0.5).clamp(-1.0, 1.0);
    let cured = smoothstep(0.42, 0.7, d0 + lean);
    (0.35 * d0 + 0.65 * cured).clamp(0.0, 1.0)
}

/// The patch type at a cell. Each type has a weight from the site (slope,
/// aspect, hollow, distance to the shore edge, scrub nearby, bare ground in
/// the NAIP box, the cure) times its own patch field, cubed so one type holds
/// an area and the edges between them mix (INFERRED rules from the habitat
/// notes at [`MEADOW_SWARD`]):
/// * oats: gentle, sun-facing (south and west) open ground, away from scrub;
/// * fescue tussocks: steeper slopes, the fog-side north faces and the scrub's edges;
/// * clover and forbs: moist hollows and north faces on gentle ground;
/// * ice plant: within about 45 m of the shore on the bluff top and its face;
/// * thatch: dry, trampled and eroded ground (the NAIP's bare share).
///
/// `breakup` (`Grass3::breakup`): the type fields domain-warped ([`warped`])
/// into lobed patches and the weights squared, not cubed, so neighbouring
/// types mix over a wider edge instead of meeting in blobs (the camouflage
/// pattern the 40-100 m slopes drew).
#[allow(clippy::too_many_arguments)]
pub fn meadow_kind(x: f64, z: f64, ix: i64, iz: i64, s: &Site, cover: Cover, naip: Option<Naip>, cured: f64, breakup: bool) -> u8 {
    let field = |x: f64, z: f64, c: f64, k: u32| if breakup { warped(x, z, c, k) } else { field(x, z, c, k) };
    let slope = s.slope_deg();
    let north = s.north();
    let wet = (s.hollow_m * 0.5).clamp(-1.0, 1.0);
    let edge = 1.0 - smoothstep(12.0, 45.0, s.shore_m);
    let in_scrub: f64 = if matches!(cover, Cover::Scrub | Cover::TallScrub) { 1.0 } else { 0.0 };
    let scrub = in_scrub.max(naip.map(|n| smoothstep(0.08, 0.4, n.canopy as f64)).unwrap_or(0.0));
    let bare = naip.map(|n| smoothstep(0.3, 0.8, n.bare as f64)).unwrap_or(0.0);
    let gentle = 1.0 - smoothstep(25.0, 42.0, slope);
    let w = [
        0.6 * gentle.max(0.35),
        1.5 * (0.45 + 0.6 * (-north).max(0.0) + 0.3 * cured) * gentle * (1.0 - 0.7 * scrub) * smoothstep(0.35, 0.7, field(x, z, 14.0, 91)),
        (0.3 + 0.9 * smoothstep(18.0, 38.0, slope) + 0.6 * scrub + 0.4 * north.max(0.0)) * smoothstep(0.3, 0.65, field(x, z, 8.0, 92)),
        1.3 * (0.25 + 0.6 * north.max(0.0) + 0.8 * wet.max(0.0)) * gentle * smoothstep(0.45, 0.75, field(x, z, 6.0, 93)),
        2.2 * edge * (0.35 + 0.65 * smoothstep(12.0, 32.0, slope)) * smoothstep(0.3, 0.55, field(x, z, 9.0, 94)),
        (0.2 + 0.5 * cured + 0.4 * bare) * smoothstep(0.4, 0.75, field(x, z, 11.0, 95)),
    ]
    .map(|v: f64| if breakup { v.max(0.0).powi(2) } else { v.max(0.0).powi(3) });
    let sum: f64 = w.iter().sum();
    if sum <= 0.0 {
        return MEADOW_SWARD;
    }
    let mut r = hash(ix, iz, 96) * sum;
    for (k, v) in w.iter().enumerate() {
        if r < *v {
            return k as u8;
        }
        r -= v;
    }
    MEADOW_SWARD
}

/// A meadow patch's tint: the multiplier that takes its type's green-state
/// blades ([`MEADOW_LIVE`], the vertex colours) to its cure (wild oats cure
/// earliest, the annuals' seed set; INFERRED), a little value spread per patch.
pub fn meadow_patch_tint(kind: u8, cured: f64, w: f32) -> [f32; 3] {
    let k = kind.min(MEADOW_TYPES - 1) as usize;
    let lead = if kind == MEADOW_OATS || kind == MEADOW_ANNUAL { 0.15 } else { 0.0 };
    let d = ((cured + lead).clamp(0.0, 1.0) as f32) * MEADOW_CURE[k];
    let c = mix3(MEADOW_LIVE[k], MEADOW_CURED[k], d);
    [0, 1, 2].map(|i| (c[i] / MEADOW_LIVE[k][i] * w).min(3.9))
}

/// One meadow patch at a fine cell (`Grass2::cover`), its type
/// ([`meadow_kind`]; all sward with `--no-meadow-types`) and, in the scrub and
/// at its edges (`Grass2::types`), now and then a low coyote brush or sage
/// mound between the coarse layer's shrubs.
#[allow(clippy::too_many_arguments)]
pub fn plant_meadow(x: f64, z: f64, ix: i64, iz: i64, s: &Site, cover: Cover, naip: Option<Naip>, season: f64, g2: Grass2, breakup: bool, out: &mut Vec<Plant>) {
    let cured = meadow_cured(x, z, s, season, breakup);
    let kind = if g2.types { meadow_kind(x, z, ix, iz, s, cover, naip, cured, breakup) } else { MEADOW_SWARD };
    let sc = 0.88 + 0.24 * hash(ix, iz, 4) as f32;
    // the sward's height in clumps (a 3 m field and each patch), so the canopy is lumpy, not mown.
    let tall = (0.6 + 0.7 * field(x, z, 3.0, 106) + 0.3 * hash(ix, iz, 9)) as f32;
    let w = 0.93 + 0.14 * hash(ix, iz, 20) as f32;
    out.push(Plant { kind: Kind::Meadow(kind), pos: [x, s.y - GRASS_SINK_M, z], yaw: hash(ix, iz, 7) * std::f64::consts::TAU, scale: [sc, sc * tall, sc], rank: hash(ix, iz, 8) as f32, tint: meadow_patch_tint(kind, cured, w), grad: s.grad(), tip: TIP_NONE });
    if !g2.types {
        return;
    }
    let in_scrub = matches!(cover, Cover::Scrub | Cover::TallScrub);
    let canopy = naip.map(|n| n.canopy as f64).unwrap_or(if in_scrub { 0.5 } else { 0.0 });
    let chance = 0.16 * smoothstep(0.05, 0.3, canopy) * (1.0 - smoothstep(0.6, 0.9, canopy)) * (1.0 - smoothstep(35.0, 50.0, s.slope_deg()));
    if hash(ix, iz, 97) < chance {
        let sage = hash(ix, iz, 98) < 0.25 + 0.2 * field(x, z, 18.0, 23);
        let k = if sage { 1 } else { 0 };
        let v = 0.82 + 0.3 * hash(ix, iz, 99) as f32;
        let o = (1.4 * (field(x, z, 25.0, 68) - 0.5)) as f32;
        let b = SHRUB_LEAF_TINT[k];
        let tint = [b[0] * (1.0 + 0.1 * o) * v, b[1] * v, b[2] * (1.0 - 0.12 * o) * v];
        let h = 0.3 + 0.2 * hash(ix, iz, 100) as f32;
        let wd = 0.45 + 0.3 * hash(ix, iz, 101) as f32;
        let (jx, jz) = (hash(ix, iz, 102) - 0.5, hash(ix, iz, 103) - 0.5);
        out.push(Plant { kind: Kind::Shrub(k as u8), pos: [x + jx * 0.6, s.y - 0.08, z + jz * 0.6], yaw: hash(ix, iz, 104) * std::f64::consts::TAU, scale: [wd, h, wd], rank: hash(ix, iz, 105) as f32, tint, grad: s.grad(), tip: TIP_NONE });
    }
}

/// How far the annual grasses stand on a day of the year (0 .. 1): heading from
/// March, at full height from May through the summer (standing dead straw once
/// cured), flattened by the autumn rains before the November flush (the field
/// guide's month table, [`crate::flora::grass_cure`]'s source: March "grass
/// heading", April "seed heads up", October "flattened"; the ramps' days INFERRED
/// from those words).
pub fn annual_stand(day_of_year: f64) -> f64 {
    let d = day_of_year.rem_euclid(365.0);
    smoothstep(60.0, 120.0, d) * (1.0 - smoothstep(285.0, 320.0, d))
}

/// How bleached the city's annual canopy is on a day (0 .. 1): the grey of weathered
/// standing straw once the first rains have wetted it, October into November (as the
/// stand is flattened, [`annual_stand`]), not from September. The field guide's month
/// table, as recorded at [`crate::flora::grass_cure`] and [`crate::flora::grass_bleach`],
/// gives the Marin headlands "September-October bleached, grey-tan" and October
/// "flattened"; for the city's hill parks September stays the summer's golden-tan and
/// the grey follows the rains (Docs/HILLS-PLAN.md H6b round 2, the owner's reading of
/// the city's grassland; the days INFERRED from the table's October rains).
pub fn annual_bleach(day_of_year: f64) -> f64 {
    let d = day_of_year.rem_euclid(365.0);
    smoothstep(275.0, 305.0, d) * (1.0 - smoothstep(320.0, 340.0, d))
}

/// The stand below which the city's grassland keeps the short meadow patches (the
/// winter's new flush under last year's flattened thatch; INFERRED).
pub const ANNUAL_STAND_MIN: f64 = 0.2;
/// The canopy's height at the start of heading, a share of its summer height (INFERRED).
pub const ANNUAL_STAND_LOW: f64 = 0.5;
/// The annual canopy's height factor over its model (culms 0.42-0.78 m, eo-render
/// `vegetation_models::annual`) in clumps: 0.85 .. 1.2, so the culms stand 0.36-0.94 m
/// ([`MEADOW_ANNUAL`]'s 0.4-0.9 m, INFERRED).
pub const ANNUAL_TALL: (f64, f64) = (0.85, 1.2);

/// (`--no-city-grass`) A meadow patch of the city's open grassland as the annual
/// grassland's canopy ([`MEADOW_ANNUAL`]): a sward, wild oats, thatch or fescue patch
/// (the headlands' blue-green red fescue tussocks on the fog-side slopes are the Golden
/// Gate's; the city's hill parks are annual grassland, INFERRED from [`MEADOW_ANNUAL`]'s
/// sources); the clover and forbs of the swales, ice plant and the scrub keep theirs. Its height
/// in clumps (a 4 m field and the patch), lower on steep slopes and ridge crests
/// (thin, dry soil; INFERRED a quarter and a tenth), and by the season's stand.
/// Whether the patch became the canopy (its own heads: the flora pass's seed stalks
/// then stand elsewhere only).
#[allow(clippy::too_many_arguments)]
fn annual_patch(p: Option<&mut Plant>, x: f64, z: f64, ix: i64, iz: i64, s: &Site, season: f64, stand: f64, breakup: bool) -> bool {
    let Some(p) = p else { return false };
    if !matches!(p.kind, Kind::Meadow(MEADOW_SWARD | MEADOW_OATS | MEADOW_THATCH | MEADOW_FESCUE)) {
        return false;
    }
    let cured = meadow_cured(x, z, s, season, breakup);
    let w = 0.93 + 0.14 * hash(ix, iz, 20) as f32;
    let (lo, hi) = ANNUAL_TALL;
    let tall = lo + (hi - lo) * (0.75 * field(x, z, 4.0, 211) + 0.25 * hash(ix, iz, 212));
    let soil = 1.0 - 0.25 * smoothstep(25.0, 40.0, s.slope_deg()) - 0.1 * smoothstep(0.5, 2.0, -s.hollow_m);
    let h = (tall * soil * (ANNUAL_STAND_LOW + (1.0 - ANNUAL_STAND_LOW) * stand)) as f32;
    let sc = p.scale[0];
    p.kind = Kind::Meadow(MEADOW_ANNUAL);
    p.scale = [sc, sc * h, sc];
    p.tint = meadow_patch_tint(MEADOW_ANNUAL, cured, w);
    true
}

/// One annual mustard clump (the flora pass's flowers, `crate::flora::MEADOW_MUSTARD`), 0.55-1.05 m.
fn push_mustard(x: f64, z: f64, ix: i64, iz: i64, s: &Site, out: &mut Vec<Plant>) {
    let h = (0.55 + 0.5 * hash(ix, iz, 163)) as f32;
    let (jx, jz) = (hash(ix, iz, 164) - 0.5, hash(ix, iz, 165) - 0.5);
    out.push(Plant { kind: Kind::Meadow(crate::flora::MEADOW_MUSTARD), pos: [x + jx * 0.6, s.y - GRASS_SINK_M, z + jz * 0.6], yaw: hash(ix, iz, 166) * std::f64::consts::TAU, scale: [h * (0.9 + 0.3 * hash(ix, iz, 167) as f32), h, h], rank: hash(ix, iz, 168) as f32, tint: [(0.9 + 0.2 * hash(ix, iz, 169)) as f32; 3], grad: s.grad(), tip: TIP_NONE });
}

/// The flora pass's bloom over a host (`crate::flora::bloom_of`): the bloom model
/// at the host's place and size (`host_h`: the host model's height at scale 1),
/// tinted the flower colour, its share of heads by the season's strength (the
/// rank: the GPU thins it like the host).
fn push_bloom(host: &Plant, kind: u8, host_h: f32, day_of_year: f64, female: bool, out: &mut Vec<Plant>) {
    let Some((c, amount)) = crate::flora::bloom_of(kind, day_of_year, female) else { return };
    if (host.rank as f64) > amount {
        return;
    }
    let lin = c.map(|v| {
        let s = v as f32 / 255.0;
        (if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }) / crate::flora::BLOOM_WHITE
    });
    let mut p = *host;
    p.kind = Kind::Meadow(crate::flora::MEADOW_BLOOM);
    p.scale = [host.scale[0] * host_h.max(0.3), host.scale[1] * host_h, host.scale[2] * host_h.max(0.3)];
    p.tint = lin;
    out.push(p);
}

/// The flora pass's ground-shape weight on the scrub share
/// ([`crate::flora::terrain_weight`]; 1 without `Flora::species`).
fn scrub_terrain(s: &Site, fl: crate::flora::Flora) -> f64 {
    let w = if fl.species { crate::flora::terrain_weight(s) } else { 1.0 };
    // the serpentine bluff's coyote brush is sparse (`Flora::bluff`; guide 6: "sparse coyote brush").
    if fl.bluff && s.lithology == Lithology::Serpentinite && s.shore_m < crate::flora::BLUFF_SHORE_M { w * 0.35 } else { w }
}

/// The serpentine bluff's ground (`Flora::bluff`): serpentinite south of the strait within
/// [`crate::flora::BLUFF_SHORE_M`] of the shore. Its low coast bluff scrub is the sea
/// bluffs'; the city's inland serpentinite the bedrock map adds (Potrero Hill, the Hunters
/// Point ridge) keeps its grassland and its own rock.
pub fn serpentine_bluff(s: &Site, z: f64) -> bool {
    s.lithology == Lithology::Serpentinite && z > marin_z() && s.shore_m < crate::flora::BLUFF_SHORE_M
}

/// Mounds a 1 m cell carries where the scrub is closed: a mound is 1.3-2.2 m
/// across (2-3 m2), so half the cells give a closed canopy with dark gaps.
pub const MOUNDS_PER_CELL: f64 = 0.5;

/// The game z north of which the ground is the Marin Headlands' (37.8135 N, the
/// strait's mid-line under the bridge; eo-render terrain_detail `MARIN_LAT`).
pub(crate) fn marin_z() -> f64 {
    static Z: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *Z.get_or_init(|| game_xz(37.8135, -122.4783).1)
}

/// A field warped by two others (`Grass3::breakup`): its patches have
/// irregular, lobed outlines instead of the value noise's rounded cells.
pub fn warped(x: f64, z: f64, cell: f64, salt: u32) -> f64 {
    let wx = (field(x, z, cell * 0.7, salt + 500) - 0.5) * cell * 1.1;
    let wz = (field(x, z, cell * 0.7, salt + 501) - 0.5) * cell * 1.1;
    0.75 * field(x + wx, z + wz, cell, salt) + 0.25 * field(x - wz, z + wx, cell * 0.37, salt + 502)
}

/// How much of a cell is bare eroded soil (0-1; the chance its cell stays
/// bare): within the NAIP image (none outside it), a steep face the image
/// shows bare (past 36 degrees non-green ground is eroded, not grass: the
/// classifier's `NAIP_BARE_SLOPE_DEG`; the photographs' knoll faces) or
/// red-brown soil in the image ([`Naip::soil`]), or a knoll top or ridge
/// whose image is warm bare ground ([`Naip::warm`]: the eroded knoll tops),
/// less where the image shows any green.
pub fn bare_soil(x: f64, z: f64, s: &Site, naip: Option<Naip>) -> f64 {
    bare_soil_with(x, z, s, naip, false)
}

/// [`bare_soil`], or with the flora pass's chert ground (`shrunk`,
/// `crate::flora::Flora::chert`) the bare rule shrunk: steeper faces, more
/// soil in the image, and only the most convex knoll tops (3-5 m over their
/// ring, not the 1.5-3.5 m of the overlook's rounded shoulders: the summer
/// image's cured grass is as warm as soil, so the warm share on a shoulder
/// stripped the scrub there; INFERRED from the Battery Spencer photograph,
/// where the ground before the eye is scrub and the knoll beyond is bare).
pub fn bare_soil_with(x: f64, z: f64, s: &Site, naip: Option<Naip>, shrunk: bool) -> f64 {
    let Some(n) = naip else { return 0.0 };
    let slope = s.slope_deg();
    let (fa, sa, ra, wa) = if shrunk { ([40.0, 50.0], [0.2, 0.55], [3.0, 5.0], [0.45, 0.8]) } else { ([36.0, 46.0], [0.12, 0.45], [1.5, 3.5], [0.4, 0.8]) };
    let face = smoothstep(fa[0], fa[1], slope) * smoothstep(0.45, 0.85, n.bare as f64);
    let soil = smoothstep(sa[0], sa[1], n.soil as f64);
    // a knoll top or ridge (the ground 2-4 m over the mean of a ring 12 m out) whose
    // image is warm bare ground: wind and foot traffic strip the thin soil there.
    let ridge = smoothstep(ra[0], ra[1], -s.hollow_m) * smoothstep(wa[0], wa[1], n.warm as f64);
    let green = smoothstep(0.1, 0.4, (n.canopy + n.lush) as f64);
    // a ragged edge: the soil breaks into the sward along a warped field.
    let edge = 0.75 + 0.5 * warped(x, z, 5.0, 114);
    (face.max(soil).max(ridge) * (1.0 - green) * edge).clamp(0.0, 0.97)
}

/// How much of a cell the coastal scrub holds (0-1): the NAIP image's canopy
/// and bright green (summer) share, the mapped scrub where the image is not
/// read, and on the Marin headland's seaward (south-facing) slopes, where the
/// scrub runs down to the bluffs (the photographs from Battery Spencer), a
/// share of its own; broken by a warped patch field into stands with grass
/// between (NPS: "closed patches with open grass between"). Steep faces past
/// 50 degrees carry none.
pub fn scrub_share(x: f64, z: f64, s: &Site, cover: Cover, naip: Option<Naip>, g: Grass3) -> f64 {
    let slope = s.slope_deg();
    let mapped = match cover {
        Cover::TallScrub => 0.75,
        Cover::Scrub => 0.6,
        _ => 0.0,
    };
    // where the image's canopy is closed the coarse layer's shrubs already close it
    // (`plant_coarse_with`): the mounds fill its edges, gaps and the bright scrub it misses.
    let image = naip.map(|n| smoothstep(0.1, 0.5, (n.canopy + n.lush) as f64) * (1.0 - 0.85 * smoothstep(0.55, 0.9, n.canopy as f64))).unwrap_or(mapped);
    let marin = smoothstep(0.0, 60.0, marin_z() - z);
    let south = smoothstep(0.05, 0.3, -s.north());
    let seaward = 0.8 * marin * south * smoothstep(5.0, 14.0, slope);
    let p = if g.breakup { warped(x, z, 9.0, 115) } else { field(x, z, 9.0, 115) };
    let stands = smoothstep(0.3, 0.55, p);
    (image.max(seaward).max(mapped * 0.8) * (0.3 + 0.7 * stands) * (1.0 - smoothstep(44.0, 52.0, slope))).clamp(0.0, 1.0)
}

/// One coastal scrub mound at a fine cell (`Grass3::scrub`): coyote brush,
/// sagebrush in its own patches, bush lupine in stands (in flower in the bloom
/// window, `Grass3::bloom`; coyote brush out of it), 0.5-1.5 m tall.
#[allow(clippy::too_many_arguments)]
pub fn plant_mound(x: f64, z: f64, ix: i64, iz: i64, s: &Site, bloom: f64, g: Grass3, fl: crate::flora::Flora, day_of_year: f64, out: &mut Vec<Plant>) {
    let lupine = g.bloom && bloom > 0.3 && warped(x, z, 11.0, 116) > 0.62;
    if fl.species {
        // the flora pass: the species by the ground, each its own form and height.
        let (kind, h) = crate::flora::pick(x, z, ix, iz, s, lupine);
        let form = crate::flora::species(kind).expect("a scrub species").form;
        let sy = h / form.h;
        let sx = sy * (0.85 + 0.3 * hash(ix, iz, 120) as f32);
        let (jx, jz) = (hash(ix, iz, 121) - 0.5, hash(ix, iz, 122) - 0.5);
        let grad = s.grad();
        let dx = jx * 0.7;
        let dz = jz * 0.7;
        let dy = dx * grad[0] as f64 + dz * grad[1] as f64;
        let slope_sink = 0.14 + 0.24 * grad[0].hypot(grad[1]) as f64;
        let v = (0.88 + 0.22 * hash(ix, iz, 123) + 0.16 * (field(x, z, 25.0, 124) - 0.5)) as f32;
        let season = if kind == crate::flora::MEADOW_POISON_OAK { crate::flora::poison_oak_season(day_of_year) } else { [1.0; 3] };
        let plant = Plant { kind: Kind::Meadow(kind), pos: [x + dx, s.y + dy - slope_sink, z + dz], yaw: hash(ix, iz, 125) * std::f64::consts::TAU, scale: [sx, sy, sx * (0.85 + 0.3 * hash(ix, iz, 126) as f32)], rank: hash(ix, iz, 127) as f32, tint: season.map(|c| c * v), grad, tip: TIP_NONE };
        out.push(plant);
        if fl.flowers {
            push_bloom(&plant, kind, form.h, day_of_year, hash(ix, iz, 128) < 0.5, out);
        }
        return;
    }
    let sage = !lupine && warped(x, z, 16.0, 117) < 0.2;
    let kind = if lupine {
        MEADOW_LUPINE
    } else if sage {
        MEADOW_SAGEBRUSH
    } else {
        MEADOW_COYOTE
    };
    // taller where the scrub is older (a 20 m field), each mound its own size.
    let h = (0.5 + 0.55 * field(x, z, 20.0, 118) + 0.45 * hash(ix, iz, 119)) as f32;
    let w = (0.8 + 0.5 * hash(ix, iz, 120)) as f32 * (0.85 + 0.25 * h);
    let (jx, jz) = (hash(ix, iz, 121) - 0.5, hash(ix, iz, 122) - 0.5);
    let grad = s.grad();
    let dx = jx * 0.7;
    let dz = jz * 0.7;
    let dy = dx * grad[0] as f64 + dz * grad[1] as f64;
    let slope_sink = 0.14 + 0.24 * grad[0].hypot(grad[1]) as f64;
    // each mound its own value, and a 25 m field of lighter and darker stands.
    let v = (0.82 + 0.26 * hash(ix, iz, 123) + 0.2 * (field(x, z, 25.0, 124) - 0.5)) as f32;
    out.push(Plant { kind: Kind::Meadow(kind), pos: [x + dx, s.y + dy - slope_sink, z + dz], yaw: hash(ix, iz, 125) * std::f64::consts::TAU, scale: [w, h, w * (0.85 + 0.3 * hash(ix, iz, 126) as f32)], rank: hash(ix, iz, 127) as f32, tint: [v; 3], grad, tip: TIP_NONE });
}

/// The lamp word's alpha for a plant with no tip colour (what every instance carried before).
pub const TIP_NONE: u8 = 255;

/// The meadow's end members (linear albedo). Green and cured annual grass are
/// the far layer's (`eo_render::farshore::FAR_GRASS_GREEN` / `FAR_GRASS_GOLDEN`,
/// repeated here: this crate does not depend on eo-render), so the near sward
/// and the far land agree. Grey-green bunchgrass and sage-edge grass, and the
/// brown of thatch and trampled soil, sit in the green-vegetation and dry
/// grass / soil ranges of the USGS Spectral Library v7 (Kokaly et al. 2017,
/// doi:10.5066/F7RR1WDJ: green grass visible reflectance about 0.04-0.10, dry
/// grass 0.15-0.25 red over green, soils 0.10-0.20 with red over blue);
/// the exact values are INFERRED inside those ranges.
pub const MEADOW_GREEN: [f32; 3] = [0.065, 0.100, 0.034];
pub const MEADOW_GOLDEN: [f32; 3] = [0.215, 0.165, 0.092];
pub const MEADOW_SAGE: [f32; 3] = [0.080, 0.100, 0.050];
pub const MEADOW_BROWN: [f32; 3] = [0.115, 0.085, 0.056];

/// How far a bunch's dryness leans off the season's (0-1 green to golden):
/// the spread measured on the NAIP summer image of the headlands
/// (EO_SURVEY_ROOT/A1, 0.6 m, all 20 tiles at 1/8 resolution, open low
/// vegetation only: shadow, water, bright bare ground and dark canopy left
/// out): red over green p10 0.86, median 1.00, p90 1.09, and 28 % green
/// (r/g under 0.95), 60 % olive, 12 % tan. The end members' r/g run 0.65 to
/// 1.30, so the image's p10-p90 spread is about +-0.18 of dryness; the
/// patch field carries most of it, slope, aspect and hollows the rest.
pub const MEADOW_LEAN: f64 = 0.3;

/// Linear luminance (Rec. 709).
fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
}

/// A grass bunch's colour in the meadow (`--no-grass-color-variety` off: the
/// ground's tone with a per-bunch value and cast). `season` is the season
/// model's dryness on the day (`eo_look::season::dryness`, 0 green .. 1
/// golden): read as the share of the sward that has cured, not as one olive
/// over all of it, so a patch is green or cured and the season moves the
/// line between them (spring mostly green with the first cured patches,
/// late summer golden with green left in the hollows). Where the line falls
/// is leaned by a patch field of 11 m and 32 m octaves (whole areas greener or
/// drier), the slope's aspect (south faces cure first, north faces and
/// the fog side stay green: INFERRED), steepness (thinner soil) and hollows
/// (wetter); then grey-green bunchgrass patches (more under the scrub),
/// browner thatch patches where it is dry, and each bunch its own value and
/// cast. The value follows the ground's tone (its mottle). Returns the linear
/// albedo (before `GRASS_GAIN`) and its tip word ([`meadow_tip`]).
#[allow(clippy::too_many_arguments)]
pub fn meadow_tint(x: f64, z: f64, ix: i64, iz: i64, s: &Site, cover: Cover, season: f64, bloom: f64) -> ([f32; 3], u8) {
    let g = s.ground;
    let d0 = season.clamp(0.0, 1.0);
    // patches: two octaves, sharpened so an area reads as one lean, not as noise.
    let p = 0.65 * (field(x, z, 32.0, 61) - 0.5) + 0.35 * (field(x, z, 11.0, 62) - 0.5);
    let patch = 2.0 * smoothstep(-0.22, 0.22, p) - 1.0;
    let slope = s.slope_deg();
    let lean = MEADOW_LEAN * patch - 0.1 * s.north() + 0.06 * smoothstep(10.0, 35.0, slope) - 0.12 * (s.hollow_m * 0.5).clamp(-1.0, 1.0) + 0.12 * (hash(ix, iz, 24) - 0.5);
    // cured or green by patch (a soft line), part of the season's mean kept: in the
    // green season only the driest patches on steep south faces begin to turn.
    let cured = smoothstep(0.42, 0.7, d0 + lean);
    let d = (0.35 * d0 + 0.65 * cured).clamp(0.0, 1.0);
    let at = |d: f64| mix3(MEADOW_GREEN, MEADOW_GOLDEN, d as f32);
    let mut c = at(d);
    // grey-green bunchgrass (fescue, needlegrass) in patches, and at the scrub's edges.
    let scrubby = matches!(cover, Cover::Scrub | Cover::TallScrub | Cover::DuneScrub);
    let sage = smoothstep(0.62, 0.85, field(x, z, 15.0, 64)) * 0.4 + if scrubby { 0.15 } else { 0.0 };
    c = mix3(c, MEADOW_SAGE, (sage * (1.0 - 0.5 * d)) as f32);
    // brown thatch and trampled soil, a patch here and there, more where it is dry.
    let brown = smoothstep(0.72, 0.88, field(x, z, 20.0, 63)) * (0.25 + 0.5 * d);
    c = mix3(c, MEADOW_BROWN, brown as f32);
    // relative to the ground: the ground's own tone where the bunch sits at the season's
    // mean, shifted by the end members' ratios where it leans; the ground's value (its
    // mottle) kept, the golden grass a little lighter than the green.
    let m = at(d0);
    let f = [0, 1, 2].map(|k| g[k] * c[k] / m[k].max(1e-4));
    let v = lum(g) * (lum(c) / lum(m).max(1e-4)).powf(0.3) / lum(f).max(1e-5);
    let w = 0.8 + 0.4 * hash(ix, iz, 20) as f32;
    (f.map(|k| k * v * w), meadow_tip(ix, iz, d, bloom))
}

/// A grass bunch's tip word (the lamp alpha, props_draw.wgsl): kind in the top
/// two bits (0 straw seed heads, 1 yellow, 2 purple, 3 white flowers), amount
/// 0-62 in the low six (63 with kind 3 is [`TIP_NONE`]). Seed heads and
/// awns are lighter than the stems, more so once the grass has cured; one
/// bunch in about 60 carries flower tints (more in the bloom window): yellow
/// (gumplant, mustards, poppies' gold), purple (lupine, asters), white
/// (yarrow, cow parsnip), the headlands' common colours (NPS Golden Gate
/// "Wildflowers", species list; shares INFERRED).
pub fn meadow_tip(ix: i64, iz: i64, dryness: f64, bloom: f64) -> u8 {
    let r = hash(ix, iz, 65);
    let share = 0.012 + 0.03 * bloom;
    if r < share {
        let k = 1 + (hash(ix, iz, 66) * 3.0) as u8 % 3;
        return (k << 6) | 40;
    }
    let a = (0.2 + 0.5 * dryness) * (0.7 + 0.6 * hash(ix, iz, 67));
    (a.clamp(0.0, 1.0) * 62.0).round() as u8
}

/// A jittered lattice of pitch `p` over [x0, x1) x [z0, z1): `f(x, z, ix, iz)`
/// once per cell whose jittered point falls inside (world-anchored, so
/// adjacent rectangles tile without seams or repeats).
pub(crate) fn lattice(x0: f64, z0: f64, x1: f64, z1: f64, p: f64, salt: u32, f: &mut dyn FnMut(f64, f64, i64, i64)) {
    for iz in (z0 / p).floor() as i64 - 1..=(z1 / p).ceil() as i64 {
        for ix in (x0 / p).floor() as i64 - 1..=(x1 / p).ceil() as i64 {
            let (cx, cz) = (ix.wrapping_mul(7919) ^ salt as i64, iz);
            let x = (ix as f64 + 0.1 + hash(cx, cz, 1) * 0.8) * p;
            let z = (iz as f64 + 0.1 + hash(cx, cz, 2) * 0.8) * p;
            if x < x0 || x >= x1 || z < z0 || z >= z1 {
                continue;
            }
            f(x, z, cx, cz);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plant_detail_switches_parse_as_documented() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // (S16) by default every part is off; each turns on by its own switch.
        assert_eq!(PlantDetail::from_args(&args(&[])), PlantDetail::NONE);
        let all = ["--fern-pinnae", "--ivy-albedo", "--verge-bark", "--bank-casters", "--shrub-leaves", "--plant-cast-rule", "--plant-bark"];
        assert_eq!(PlantDetail::from_args(&args(&all)), PlantDetail::ALL);
        assert_eq!(PlantDetail::from_args(&args(&[&all[..], &["--no-plant-detail"]].concat())), PlantDetail::NONE);
        assert!(PlantDetail::from_args(&args(&["--plant-bark"])).plant_bark && !PlantDetail::from_args(&args(&["--plant-bark"])).shrub_leaves);
        let one = |s: &str| PlantDetail::from_args(&args(&[s]));
        assert!(one("--fern-pinnae").fern_pinnae && !one("--fern-pinnae").ivy_albedo);
        assert!(one("--ivy-albedo").ivy_albedo && one("--verge-bark").verge_bark && one("--bank-casters").bank_casters);
        assert!(!PlantDetail::from_args(&args(&["--fern-pinnae", "--no-fern-pinnae"])).fern_pinnae, "the last form decides");
        // the plant cast rule: off by default, on by its own switch, and outside the library's
        // key (a cull switch: the same models cook on and off).
        assert!(!PlantDetail::from_args(&args(&[])).plant_cast_rule && one("--plant-cast-rule").plant_cast_rule);
        assert_eq!(PlantDetail { plant_cast_rule: false, ..one("--plant-cast-rule") }, PlantDetail::from_args(&args(&[])));
        assert_eq!(one("--plant-cast-rule").key(), PlantDetail::from_args(&args(&[])).key());
        // every name eo-app accepts is one the parser reads: an on form alone, an off form after
        // every part is on.
        for s in PLANT_DETAIL_SWITCHES {
            let changed = if s.starts_with("--no-") {
                PlantDetail::from_args(&args(&[&all[..], &[s]].concat())) != PlantDetail::ALL
            } else {
                one(s) != PlantDetail::NONE
            };
            assert!(changed, "{s} changes nothing");
        }
    }

    #[test]
    fn sword_fern_scale_keeps_the_fronds_inside_the_published_leaf() {
        let on = PlantDetail { fern_pinnae: true, ..PlantDetail::NONE };
        let range = [[1.1, 2.7], [1.0, 1.9], [1.1, 2.7]];
        // off (and with only the other parts on): the scale as given, bit for bit.
        for s in [[0.5, 0.4, 0.5], [2.7, 1.86, 2.7], [1.3, 1.2, 1.3]] {
            assert_eq!(sword_fern_scale(s, range, PlantDetail::NONE), s);
            assert_eq!(sword_fern_scale(s, range, PlantDetail { fern_pinnae: false, ..PlantDetail::ALL }), s);
        }
        // on: the range's ends onto the published leaf's scales, the middle onto the middle.
        let [lo, hi] = SWORD_FERN_SCALE;
        assert!((FERN_MODEL_FROND_M[0] * lo - SWORD_FERN_LEAF_M[0]).abs() < 1e-6 && (FERN_MODEL_FROND_M[1] * hi - SWORD_FERN_LEAF_M[1]).abs() < 1e-6);
        assert_eq!(sword_fern_scale([1.1, 1.0, 1.1], range, on), [lo; 3]);
        assert_eq!(sword_fern_scale([2.7, 1.9, 2.7], range, on), [hi; 3]);
        let mid = sword_fern_scale([1.9, 1.45, 1.9], range, on);
        assert!(mid.iter().all(|m| (m - 0.5 * (lo + hi)).abs() < 1e-5), "{mid:?}");
        // monotone on each axis, and every axis inside (so every frond inside 5-18 dm).
        let mut last = [0.0f32; 3];
        for i in 0..=20 {
            let t = i as f32 / 20.0;
            let c = sword_fern_scale([1.1 + 1.6 * t, 1.0 + 0.9 * t, 1.1 + 1.6 * t], range, on);
            assert!((0..3).all(|k| c[k] >= last[k] && (lo..=hi).contains(&c[k])), "{t}: {c:?}");
            last = c;
        }
    }

    fn flat(cover: Cover) -> impl Fn(f64, f64) -> Option<Site> {
        move |_x, _z| Some(Site { y: 10.0, normal: [0.0, 1.0, 0.0], ground: [0.1, 0.12, 0.06], cover: Some(cover), lithology: Lithology::Chert, shore_m: 500.0, hollow_m: 0.0 })
    }

    #[test]
    fn meadow_follows_the_season_and_varies_in_patches() {
        let site = |ground: [f32; 3]| Site { y: 10.0, normal: [0.0, 1.0, 0.0], ground, cover: Some(Cover::WildGrass), lithology: Lithology::Chert, shore_m: 500.0, hollow_m: 0.0 };
        let mean_rg = |season: f64| {
            let s = site(mix3(MEADOW_GREEN, MEADOW_GOLDEN, season as f32));
            let (mut sum, mut lo, mut hi) = (0.0, f32::MAX, f32::MIN);
            for k in 0..400 {
                let (x, z) = ((k % 20) as f64 * 7.0, (k / 20) as f64 * 7.0);
                let (c, tip) = meadow_tint(x, z, k % 20, k / 20, &s, Cover::WildGrass, season, 0.0);
                assert_ne!(tip, TIP_NONE);
                let rg = c[0] / c[1];
                (sum, lo, hi) = (sum + rg, lo.min(rg), hi.max(rg));
            }
            (sum / 400.0, lo, hi)
        };
        let (spring, _, _) = mean_rg(0.0);
        let (early, s_lo, s_hi) = mean_rg(0.4);
        let (summer, _, _) = mean_rg(1.0);
        assert!(spring < early && early < summer, "spring {spring} early summer {early} summer {summer}");
        assert!(spring < summer, "spring {spring} summer {summer}");
        assert!(s_hi - s_lo > 0.2, "a meadow has drier and greener patches: {s_lo}..{s_hi}");
        // a south face cures sooner than a north face.
        let face = |nz: f64| {
            let mut s = site(mix3(MEADOW_GREEN, MEADOW_GOLDEN, 0.5));
            s.normal = [0.0, 0.85, nz];
            (0..100).map(|k| { let c = meadow_tint(k as f64 * 9.0, 0.0, k, 0, &s, Cover::WildGrass, 0.5, 0.0).0; c[0] / c[1] }).sum::<f32>()
        };
        assert!(face(0.5) > face(-0.5));
    }

    #[test]
    fn switches_follow_the_command_line() {
        let a = |v: &[&str]| Switches::from_args(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(a(&["eo-app"]), Switches::ALL);
        assert_eq!(a(&["eo-app", "--no-gg2-vegetation"]), Switches::NONE);
        assert!(!a(&["--no-ground-cover"]).ground_cover);
        assert!(a(&["--no-ground-cover"]).hill_rock);
        assert!(!a(&["--no-hill-rock"]).hill_rock);
        assert!(!a(&["--no-coastal-trees"]).coastal_trees);
    }

    #[test]
    fn nothing_is_planted_with_every_switch_off() {
        let mut out = vec![];
        plant_coarse(0.0, 0.0, 128.0, 128.0, &flat(Cover::Wood), Switches::NONE, &mut out);
        plant_fine(0.0, 0.0, 32.0, 32.0, &flat(Cover::WildGrass), 100.0, Switches::NONE, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn layers_tile_without_seams_and_repeat_exactly() {
        let s = flat(Cover::WildGrass);
        let mut whole = vec![];
        plant_fine(0.0, 0.0, 64.0, 32.0, &s, 100.0, Switches::ALL, &mut whole);
        let mut halves = vec![];
        plant_fine(0.0, 0.0, 32.0, 32.0, &s, 100.0, Switches::ALL, &mut halves);
        plant_fine(32.0, 0.0, 64.0, 32.0, &s, 100.0, Switches::ALL, &mut halves);
        assert_eq!(whole.len(), halves.len());
        let key = |p: &Plant| ((p.pos[0] * 1000.0) as i64, (p.pos[2] * 1000.0) as i64);
        let mut a: Vec<_> = whole.iter().map(key).collect();
        let mut b: Vec<_> = halves.iter().map(key).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b);
        // grassland: most lattice cells carry a bunch or a tuft.
        let cells = (64.0 * 32.0) / (GRASS_PITCH_M * GRASS_PITCH_M);
        assert!(whole.len() as f64 > cells * 0.5, "{} of {cells}", whole.len());
    }

    #[test]
    fn flowers_only_in_the_bloom_window() {
        let s = flat(Cover::WildGrass);
        let count = |day: f64| {
            let mut out = vec![];
            plant_fine(0.0, 0.0, 200.0, 200.0, &s, day, Switches::ALL, &mut out);
            out.iter().filter(|p| matches!(p.kind, Kind::Flower(_))).count()
        };
        assert!(count(110.0) > 50);
        assert_eq!(count(265.0), 0);
    }

    #[test]
    fn steep_slopes_carry_rock_and_flat_lawns_none() {
        let steep = |_x: f64, _z: f64| {
            let a = 50f64.to_radians();
            Some(Site { y: 0.0, normal: [a.sin(), a.cos(), 0.0], ground: [0.1; 3], cover: Some(Cover::WildGrass), lithology: Lithology::Serpentinite, shore_m: 50.0, hollow_m: 0.0 })
        };
        let mut out = vec![];
        plant_coarse(0.0, 0.0, 128.0, 128.0, &steep, Switches::ALL, &mut out);
        let rocks: Vec<_> = out.iter().filter(|p| matches!(p.kind, Kind::Rock(_))).collect();
        assert!(rocks.len() > 30, "{}", rocks.len());
        // serpentinite takes the two unbedded shapes and its greyish green.
        assert!(rocks.iter().all(|p| matches!(p.kind, Kind::Rock(2) | Kind::Rock(3))));
        assert!(rocks.iter().all(|p| p.tint[1] > p.tint[0]));
        let mut lawn = vec![];
        plant_coarse(0.0, 0.0, 128.0, 128.0, &flat(Cover::Lawn), Switches::ALL, &mut lawn);
        assert!(lawn.is_empty());
    }

    /// The coast bluff flora keeps to the bluff band (H7): the bedrock map's inland
    /// serpentinite (Potrero Hill) is serpentinite rock, not the sea bluff's scrub.
    #[test]
    fn the_bluff_flora_keeps_to_the_shore() {
        let z = marin_z() + 3000.0;
        let site = |lithology: Lithology, shore_m: f64| Site { y: 30.0, normal: [0.0, 1.0, 0.0], ground: [0.1; 3], cover: Some(Cover::WildGrass), lithology, shore_m, hollow_m: 0.0 };
        assert!(serpentine_bluff(&site(Lithology::Serpentinite, 50.0), z));
        assert!(!serpentine_bluff(&site(Lithology::Serpentinite, crate::flora::BLUFF_SHORE_M + 1.0), z));
        assert!(!serpentine_bluff(&site(Lithology::Serpentinite, 50.0), marin_z() - 10.0));
        assert!(!serpentine_bluff(&site(Lithology::Greenstone, 50.0), z));
        let fl = crate::flora::Flora::ALL;
        assert_eq!(scrub_terrain(&site(Lithology::Serpentinite, 900.0), fl), scrub_terrain(&site(Lithology::Sandstone, 900.0), fl));
        assert!(scrub_terrain(&site(Lithology::Serpentinite, 50.0), fl) < scrub_terrain(&site(Lithology::Sandstone, 50.0), fl));
    }

    #[test]
    fn woods_by_the_shore_are_mostly_cypress() {
        let mut n = [0usize; 3];
        for i in 0..2000 {
            let (sp, s, h) = coastal_tree(i as f64 * 3.1, 7.0, 20.0, hash(i, 0, 1));
            n[sp as usize] += 1;
            assert!((0.78..=1.18).contains(&s) && h < 1.0);
        }
        assert!(n[0] > 1500, "{n:?}");
        let mut m = [0usize; 3];
        for i in 0..2000 {
            m[coastal_tree(0.0, 0.0, 2000.0, hash(i, 0, 1)).0 as usize] += 1;
        }
        // inland: blue gum the largest share (about 0.45).
        assert!(m[2] > m[0] && m[2] > m[1] && (800..1000).contains(&m[2]), "{m:?}");
    }

    #[test]
    fn plants_stand_at_real_size() {
        // the trees' scale is natural spread about the published size (0.78-1.18), not the
        // terrain's 1.25 height scale (see the module notes).
        let mut sum = 0.0;
        for i in 0..4000 {
            let (_, s, h) = coastal_tree(i as f64 * 2.3, i as f64 * 0.7, 2000.0, hash(i, 3, 1));
            assert!((0.78..=1.18).contains(&s) && h == 1.0);
            sum += s as f64;
        }
        assert!((sum / 4000.0 - 0.98).abs() < 0.02);
    }

    #[test]
    fn shrub_leaves_are_green_not_blue() {
        // the measured albedo times the tint: green over red over blue, the sage greyer
        // (its red and blue nearer its green) than the coyote brush.
        let lit: Vec<[f32; 3]> = (0..2).map(|k| [0, 1, 2].map(|c| SHRUB_LEAF_ALBEDO[k][c] * SHRUB_LEAF_TINT[k][c])).collect();
        for c in &lit {
            assert!(c[1] > c[0] && c[0] > c[2], "{c:?}");
        }
        assert!(lit[1][0] / lit[1][1] > lit[0][0] / lit[0][1] && lit[1][2] / lit[1][1] > lit[0][2] / lit[0][1]);
        // blue held under a third of green before the sky's blue fill (it lit lavender at
        // the target's 0.59).
        assert!(lit[1][2] / lit[1][1] < 0.34, "{:?}", lit[1]);
    }

    #[test]
    fn outcrops_fill_whole_patches_with_proud_blocks() {
        let cliff = |_x: f64, _z: f64| {
            let a = 45f64.to_radians();
            Some(Site { y: 20.0, normal: [a.sin(), a.cos(), 0.0], ground: [0.3; 3], cover: Some(Cover::Cliff), lithology: Lithology::Serpentinite, shore_m: 60.0, hollow_m: 0.0 })
        };
        let mut out = vec![];
        plant_coarse(0.0, 0.0, 256.0, 256.0, &cliff, Switches::ALL, &mut out);
        let rocks: Vec<_> = out.iter().filter(|p| matches!(p.kind, Kind::Rock(_))).collect();
        // inside the patches nearly every 5 m cell carries a block of 3.2 m or more (they overlap).
        let (mut inside, mut hit) = (0, 0);
        for iz in 0..51 {
            for ix in 0..51 {
                let (x, z) = (ix as f64 * 5.0 + 2.5, iz as f64 * 5.0 + 2.5);
                if outcrop_patch(x, z, Cover::Cliff) > 0.99 {
                    inside += 1;
                    if rocks.iter().any(|p| (p.pos[0] - x).abs() < 5.0 && (p.pos[2] - z).abs() < 5.0) {
                        hit += 1;
                    }
                }
            }
        }
        assert!(inside > 300 && hit as f64 > 0.95 * inside as f64, "{hit} of {inside}");
        for p in &rocks {
            // a third of the slope sheared, the block taller than half its width.
            let g = (p.grad[0] * p.grad[0] + p.grad[1] * p.grad[1]).sqrt();
            assert!((g - ROCK_SHEAR).abs() < 0.01, "{g}");
            assert!(p.scale[1] > 0.5 * p.scale[2] && p.scale[2] >= 4.5);
            // sunk at least so the downhill edge meets the ground.
            let (_, sink) = rock_seat([1.0, 0.0], p.scale[2], p.scale[1] / p.scale[2]);
            assert!(((20.0 - p.pos[1]) - sink).abs() < 1e-6 && sink > 0.0);
        }
        // scrub grows in the gaps, not on the blocks' patches.
        let shrubs: Vec<_> = out.iter().filter(|p| matches!(p.kind, Kind::Shrub(_))).collect();
        assert!(!shrubs.is_empty() && shrubs.iter().all(|p| outcrop_patch(p.pos[0], p.pos[2], Cover::Cliff) < 1.0));
    }

    #[test]
    fn round_three_switches_follow_the_command_line() {
        let a = |v: &[&str]| Gg3::from_args(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(a(&["eo-app"]), Gg3::ALL);
        assert_eq!(a(&["eo-app", "--no-gg3-vegetation"]), Gg3::NONE);
        assert_eq!(a(&["eo-app", "--no-gg3"]), Gg3::NONE);
        assert!(!a(&["--no-naip-planting"]).naip_planting && a(&["--no-naip-planting"]).cliff_rock_cover);
        assert!(!a(&["--no-cliff-rock-cover"]).cliff_rock_cover);
        assert!(!a(&["--no-far-species"]).far_species && !a(&["--no-far-tree-light"]).far_tree_light && !a(&["--no-bloom-date"]).bloom_date);
        for s in GG3_SWITCHES {
            assert!(s.starts_with("--no-"));
        }
    }

    #[test]
    fn naip_pixels_classify_by_index_brightness_and_slope() {
        // the hand-labelled cells' median colours (A1, 0.6 m; the classifier notes),
        // with their own brightness as the 5 x 5 mean.
        let c = |p: [u8; 3], slope: f64| naip_class(p, (p[0] as f32 + p[1] as f32 + p[2] as f32) / 765.0, slope);
        // Kirby Cove's grey-green scrub (the slope round-3's first rule called grass),
        // the scrub west of it, the cypress and pine wood, the scrub by the battery.
        assert_eq!(c([87, 93, 87], 25.0), NaipClass::Canopy);
        assert_eq!(c([68, 83, 74], 20.0), NaipClass::Canopy);
        assert_eq!(c([59, 76, 65], 20.0), NaipClass::Canopy);
        assert_eq!(c([84, 91, 83], 15.0), NaipClass::Canopy);
        // cured grass on Kirby's slope and by the road, green grass on the ridge.
        assert_eq!(c([118, 116, 105], 25.0), NaipClass::Low);
        assert_eq!(c([147, 134, 122], 15.0), NaipClass::Low);
        assert_eq!(c([110, 115, 98], 20.0), NaipClass::Low);
        // the battery's concrete, Lincoln Park's road, a chert face (by its slope).
        assert_eq!(c([169, 157, 143], 15.0), NaipClass::Bare);
        assert_eq!(c([172, 173, 176], 5.0), NaipClass::Bare);
        assert_eq!(c([140, 124, 112], 40.0), NaipClass::Bare);
        assert_eq!(c([140, 124, 112], 10.0), NaipClass::Low);
        // a known miss: sunlit scrub on the Baker bluff reads as grass.
        assert_eq!(c([100, 105, 89], 15.0), NaipClass::Low);
        // the sea in shadow.
        assert_eq!(c([40, 50, 70], 0.0), NaipClass::Unknown);
        // shares count only the box inside the 2-pixel margin.
        let (w, h) = (7, 5);
        let mut px = vec![Some([68u8, 83, 74]); w * h];
        px[0] = Some([169, 157, 143]); // in the margin: not counted
        px[w - 1] = Some([169, 157, 143]);
        px[2 * w + 4] = None;
        let n = naip_shares(&px, w, h, 5.0).unwrap();
        assert!((n.canopy - 1.0).abs() < 1e-6, "{n:?}");
        assert!(naip_shares(&vec![Some([40, 50, 70]); 25], 5, 5, 0.0).is_none());
        assert!(naip_shares(&vec![None; 9], 3, 3, 0.0).is_none());
    }

    #[test]
    fn rock_cover_carries_no_plant_and_naip_places_the_scrub() {
        let all = Switches::ALL;
        let none = |_: f64, _: f64, _: f64| None;
        // a cliff over a beach and mapped bare rock: rock only (hill_rock), no plant.
        for cover in [Cover::Cliff, Cover::Rock] {
            let mut out = vec![];
            let ex = Extra { g3: Gg3::ALL, g2: Grass2::NONE, g3x: Grass3::NONE, fl: crate::flora::Flora::NONE, naip: Box::new(none), annual: Box::new(|_, _| false) };
            plant_coarse_with(0.0, 0.0, 128.0, 128.0, &flat(cover), all, &ex, &mut out);
            plant_fine_with(0.0, 0.0, 32.0, 32.0, &flat(cover), 100.0, all, &ex, &mut out);
            assert!(out.iter().all(|p| matches!(p.kind, Kind::Rock(_))), "{cover:?}");
            // round 2 (the switch off) planted there.
            let mut old = vec![];
            plant_fine(0.0, 0.0, 32.0, 32.0, &flat(cover), 100.0, all, &mut old);
            assert!(!old.is_empty());
        }
        // the image's canopy: closed scrub; its open grass: none.
        let count = |n: Naip| {
            let ex = Extra { g3: Gg3::ALL, g2: Grass2::NONE, g3x: Grass3::NONE, fl: crate::flora::Flora::NONE, naip: Box::new(move |_, _, _| Some(n)), annual: Box::new(|_, _| false) };
            let mut out = vec![];
            plant_coarse_with(0.0, 0.0, 128.0, 128.0, &flat(Cover::TallScrub), all, &ex, &mut out);
            out.iter().filter(|p| matches!(p.kind, Kind::Shrub(_))).count()
        };
        let cells = (128.0 * 128.0 / (SHRUB_PITCH_M * SHRUB_PITCH_M)) as usize;
        assert!(count(Naip { canopy: 1.0, low: 0.0, bare: 0.0, ..Default::default() }) > cells * 9 / 10);
        assert!(count(Naip { canopy: 0.0, low: 1.0, bare: 0.0, ..Default::default() }) < cells / 20);
        // and the sward on the open grass.
        let ex = Extra { g3: Gg3::ALL, g2: Grass2::NONE, g3x: Grass3::NONE, fl: crate::flora::Flora::NONE, naip: Box::new(|_, _, _| Some(Naip { canopy: 0.0, low: 1.0, bare: 0.0, ..Default::default() })), annual: Box::new(|_, _| false) };
        let mut out = vec![];
        plant_fine_with(0.0, 0.0, 32.0, 32.0, &flat(Cover::WildGrass), 265.0, all, &ex, &mut out);
        assert!(out.iter().filter(|p| p.kind == Kind::Grass).count() > 32 * 32 * 8 / 10);
    }

    #[test]
    fn the_cited_bloom_window_is_march_to_may() {
        assert_eq!(bloom(103.0, Gg3::ALL), 1.0); // 13 Apr, the headland photograph
        assert_eq!(bloom(40.0, Gg3::ALL), 0.0);
        assert_eq!(bloom(160.0, Gg3::ALL), 0.0); // 9 Jun: past May
        assert!(bloom(160.0, Gg3::NONE) > 0.0); // round 2's window ran to mid-June
        assert_eq!(bloom(265.0, Gg3::ALL), 0.0);
    }

    #[test]
    fn far_forms_are_the_near_tiers_trees() {
        for i in 0..500 {
            let (sp, h, c, rgb) = far_form(i as f64 * 7.3, 11.0, 2000.0, hash(i, 2, 3));
            let (h0, c0) = FAR_TREE_SIZE[sp as usize];
            assert!(h >= h0 * 0.78 - 1e-3 && h <= h0 * 1.18 + 1e-3 && c <= c0 * 1.18 + 1e-3);
            // green over red over (or near) blue: a leaf, not a grey card.
            assert!(rgb[1] > rgb[0] && rgb[1] > rgb[2], "{rgb:?}");
        }
    }

    #[test]
    fn grass_takes_the_ground_tone() {
        let mut out = vec![];
        plant_fine(0.0, 0.0, 32.0, 32.0, &flat(Cover::WildGrass), 265.0, Switches::ALL, &mut out);
        let mean: f32 = out.iter().map(|p| p.tint[1]).sum::<f32>() / out.len() as f32;
        assert!((mean / (0.12 * GRASS_GAIN) - 1.0).abs() < 0.05, "{mean}");
    }

    #[test]
    fn grass3_rolls_up_and_reads_each_switch() {
        let a = |v: &[&str]| Grass3::from_args(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(a(&[]), Grass3::ALL);
        assert_eq!(a(&["--no-grass3"]), Grass3::NONE);
        assert_eq!(a(&["--no-bare-ground"]), Grass3 { bare: false, ..Grass3::ALL });
        assert_eq!(a(&["--no-scrub-mounds", "--no-meadow-breakup"]), Grass3 { scrub: false, breakup: false, ..Grass3::ALL });
        assert_eq!(a(&["--no-mat-free-meadow"]), Grass3 { mats_free: false, ..Grass3::ALL });
    }

    #[test]
    fn the_city_grassland_stands_as_the_annual_canopy_only_where_gated() {
        // flat open grassland the image shows cured (the city planting map's shares).
        let n = Naip { canopy: 0.0, low: 1.0, bare: 0.0, ..Default::default() };
        let site = |_x: f64, _z: f64| Some(Site { y: 10.0, normal: [0.0, 1.0, 0.0], ground: [0.2, 0.16, 0.09], cover: Some(Cover::WildGrass), lithology: Lithology::Sandstone, shore_m: 800.0, hollow_m: 0.0 });
        let run = |gate: bool, day: f64| {
            let ex = Extra { g3: Gg3::ALL, g2: Grass2::ALL, g3x: Grass3::ALL, fl: crate::flora::Flora::ALL, naip: Box::new(move |_, _, _| Some(n)), annual: Box::new(move |_, _| gate) };
            let mut out = vec![];
            plant_fine_with(0.0, 0.0, 32.0, 32.0, &site, day, Switches::ALL, &ex, &mut out);
            out
        };
        let (off, on) = (run(false, 200.0), run(true, 200.0));
        // the same plants in the same places (the gate off is the third pass's output):
        // only the grass patches' type, height and tint change, and the flora pass's seed
        // stalks leave the canopy's cells (it carries its own heads).
        let stalk = |p: &&Plant| p.kind == Kind::Meadow(crate::flora::MEADOW_SEED_STALKS);
        let (s0, s1) = (off.iter().filter(stalk).count(), on.iter().filter(stalk).count());
        assert!(s1 < s0 / 4, "{s1} of {s0} stalks");
        let off: Vec<Plant> = off.iter().filter(|p| !stalk(p)).copied().collect();
        let on: Vec<Plant> = on.iter().filter(|p| !stalk(p)).copied().collect();
        assert_eq!(off.len(), on.len());
        let mut annual = 0;
        for (a, b) in off.iter().zip(&on) {
            assert_eq!(a.pos, b.pos);
            match (a.kind, b.kind) {
                (Kind::Meadow(k), Kind::Meadow(MEADOW_ANNUAL)) => {
                    assert!(matches!(k, MEADOW_SWARD | MEADOW_OATS | MEADOW_THATCH | MEADOW_FESCUE), "{k}");
                    let h = b.scale[1] / b.scale[0];
                    assert!(h >= ANNUAL_TALL.0 as f32 - 1e-3 && h <= ANNUAL_TALL.1 as f32 + 1e-3, "{h}");
                    annual += 1;
                }
                (x, y) => assert_eq!(x, y),
            }
        }
        let patches = on.iter().filter(|p| matches!(p.kind, Kind::Meadow(_))).count();
        assert!(annual as f64 > 0.6 * patches as f64, "{annual} of {patches}");
        assert!(!off.iter().any(|p| p.kind == Kind::Meadow(MEADOW_ANNUAL)));
        // in the winter's flush (the grasses flattened) the city keeps the short patches.
        assert!(!run(true, 10.0).iter().any(|p| p.kind == Kind::Meadow(MEADOW_ANNUAL)));
        assert_eq!(annual_stand(10.0), 0.0);
        assert_eq!(annual_stand(200.0), 1.0);
        assert!(annual_stand(340.0) < ANNUAL_STAND_MIN && annual_stand(100.0) > 0.5);
        // fully cured, the canopy's top is the wild oats' straw (the tint is over its green).
        let t = meadow_patch_tint(MEADOW_ANNUAL, 1.0, 1.0);
        for i in 0..3 {
            assert!((t[i] * MEADOW_LIVE[MEADOW_ANNUAL as usize][i] - MEADOW_CURED[MEADOW_OATS as usize][i]).abs() < 1e-4);
        }
        assert!(CITY_GRASS_SWITCH.starts_with("--no-"));
        // late September: the city's canopy still golden (unbleached), the headlands' grey-tan.
        assert_eq!(annual_bleach(265.0), 0.0);
        assert!(crate::flora::grass_bleach(265.0) > 0.5 && annual_bleach(300.0) > 0.5);
        let sept = run(true, 265.0);
        let t = sept.iter().find(|p| p.kind == Kind::Meadow(MEADOW_ANNUAL)).map(|p| p.tint).unwrap();
        let c = [0, 1, 2].map(|i| t[i] * MEADOW_LIVE[MEADOW_ANNUAL as usize][i]);
        assert!(c[2] / c[0] < 0.5, "{c:?}");
    }

    #[test]
    fn eroded_ground_is_bare_and_scrub_keeps_off_cliffs() {
        let site = |ny: f64, hollow: f64| Site { y: 0.0, normal: [0.0, ny, (1.0 - ny * ny).sqrt()], ground: [0.1; 3], cover: Some(Cover::Bare), lithology: Lithology::Chert, shore_m: 400.0, hollow_m: hollow };
        let n = |bare: f32, warm: f32, lush: f32| Some(Naip { canopy: 0.0, low: 1.0 - bare, bare, lush, soil: 0.0, warm, green: lush });
        let steep = site(50f64.to_radians().cos(), 0.0);
        let gentle = site(10f64.to_radians().cos(), 0.0);
        let knoll = site(10f64.to_radians().cos(), -4.0);
        // a steep face the image shows bare, and a warm bare knoll top, are mostly bare soil;
        let mean = |s: &Site, nn: Option<Naip>| (0..400).map(|k| bare_soil(k as f64 * 3.1, k as f64 * 1.7, s, nn)).sum::<f64>() / 400.0;
        assert!(mean(&steep, n(1.0, 0.0, 0.0)) > 0.6);
        assert!(mean(&knoll, n(0.0, 1.0, 0.0)) > 0.6);
        // gentle cured grass, green scrub and ground outside the image are not.
        assert_eq!(mean(&gentle, n(0.0, 1.0, 0.0)), 0.0);
        assert!(mean(&knoll, n(0.0, 1.0, 0.6)) < 0.05);
        assert_eq!(mean(&steep, None), 0.0);
        // no mound on a face past 52 degrees, however scrubby.
        let cliff = site(55f64.to_radians().cos(), 0.0);
        assert_eq!(scrub_share(0.0, 0.0, &cliff, Cover::TallScrub, n(0.0, 0.0, 1.0), Grass3::ALL), 0.0);
    }

    /// The palm class a Dolores table kind code draws: `palm-fan` (the fan palms),
    /// `palm-feather` (the date palm, the one feather-palm model) or `no-palm` (every other
    /// specimen and the coastal trees).
    fn dolores_code_palm(code: u8) -> &'static str {
        if code < 100 {
            return "no-palm";
        }
        match code - 100 {
            PARK_DATE_PALM => "palm-feather",
            PARK_FAN_PALM_STOUT | PARK_FAN_PALM_TALL | PARK_FAN_PALM_STOUT_B | PARK_FAN_PALM_MED | PARK_FAN_PALM_STOUT_C => "palm-fan",
            _ => "no-palm",
        }
    }

    /// Whether a record's palm class (`palm` for an OSM `leaf_type=palm` with no species) is
    /// the one a row draws.
    fn dolores_palm_agrees(drawn: &str, record: &str) -> bool {
        if record == "palm" { drawn != "no-palm" } else { drawn == record }
    }

    /// An OSM `natural=tree` node: latitude, longitude and tags.
    type OsmTree = (f64, f64, std::collections::HashMap<String, String>);

    /// The data the Dolores palm rows are joined to, read once for every test.
    struct DoloresData {
        /// Every name of the species table (eo-props `sf-tree-species-v1.json`) to its palm
        /// class: `palm-fan`, `palm-feather`, else `no-palm`.
        species: std::collections::HashMap<String, &'static str>,
        /// The DataSF list (`sf-tree-sizes.json.gz`).
        list: eo_data::tree_sizes::TreeSizes,
        /// The OSM snapshot's `natural=tree` nodes about the table (x -800..-540, z 1820..2220)
        /// and the records' own nodes; None where `external/osm/SanFrancisco.osm.gz` is not set
        /// up (as on CI).
        osm: Option<std::collections::HashMap<u64, OsmTree>>,
    }

    impl DoloresData {
        /// A record's palm class by species name (None: not in the species table).
        fn class_of(&self, name: &str) -> Option<&'static str> {
            self.species.get(name).copied()
        }
        /// An OSM node's palm class: its `species` tag's, else its `leaf_type`'s (`palm`
        /// unspecified; `broadleaved` and `needleleaved` no palm). None: neither tag.
        fn osm_class(&self, tags: &std::collections::HashMap<String, String>) -> Option<&'static str> {
            if let Some(c) = tags.get("species").and_then(|s| self.class_of(s)) {
                return Some(c);
            }
            match tags.get("leaf_type")?.as_str() {
                "palm" => Some("palm"),
                "broadleaved" | "needleleaved" => Some("no-palm"),
                _ => None,
            }
        }
        /// The records within `r` metres of a point: (name, palm class, height tag).
        fn records_near(&self, p: [f64; 2], r: f64) -> Vec<(String, &'static str, Option<f32>)> {
            let mut out = vec![];
            for t in self.list.trees.iter().filter(|t| (t.x - p[0]).hypot(t.z - p[1]) <= r) {
                if let Some(c) = self.class_of(&self.list.species[t.species as usize]) {
                    out.push((format!("DataSF {}", t.treeid), c, None));
                }
            }
            for (id, (lat, lon, tags)) in self.osm.iter().flatten() {
                let [x, z] = sf_plan_xz(*lat, *lon);
                if (x - p[0]).hypot(z - p[1]) <= r {
                    if let Some(c) = self.osm_class(tags) {
                        out.push((format!("OSM {id}"), c, tags.get("height").and_then(|h| h.parse().ok())));
                    }
                }
            }
            out
        }
    }

    fn dolores_data() -> &'static DoloresData {
        static D: std::sync::OnceLock<DoloresData> = std::sync::OnceLock::new();
        D.get_or_init(|| {
            let paths = eo_data::DataPaths::discover().unwrap();
            let table: serde_json::Value = serde_json::from_slice(&std::fs::read(paths.repo_root.join("native/eo-props/data/sf-tree-species-v1.json")).unwrap()).unwrap();
            let mut species = std::collections::HashMap::new();
            for row in table["rows"].as_array().unwrap() {
                let class = match row["leaf"]["type"].as_str().unwrap() {
                    "palm-fan" => "palm-fan",
                    "palm-feather" => "palm-feather",
                    _ => "no-palm",
                };
                species.insert(row["key"].as_str().unwrap().to_string(), class);
                for n in row["names"].as_array().unwrap() {
                    species.insert(n.as_str().unwrap().to_string(), class);
                }
            }
            let list = eo_data::tree_sizes::TreeSizes::load(&paths).unwrap();
            let osm = osm_trees(&paths.repo_root.join(eo_data::external::DIR).join("osm/SanFrancisco.osm.gz"));
            DoloresData { species, list, osm }
        })
    }

    /// The snapshot's `natural=tree` nodes about the Dolores table and every node a record
    /// names (None, with a note, where the git-ignored snapshot is not set up).
    fn osm_trees(path: &std::path::Path) -> Option<std::collections::HashMap<u64, OsmTree>> {
        use std::io::BufRead;
        let Ok(file) = std::fs::File::open(path) else {
            eprintln!("dolores palm records: no OSM snapshot at {} (python3 scripts/setup-assets.py); the OSM side not checked", path.display());
            return None;
        };
        let named: std::collections::HashSet<u64> = DOLORES_PALM_RECORDS.iter().map(|f| f.record).chain(DOLORES_PALM_RECORDS_HELD.iter().map(|h| h.record)).filter_map(|r| match r {
            PalmRecord::Osm { node, .. } => Some(node),
            PalmRecord::DataSf { .. } | PalmRecord::Plan { .. } => None,
        }).collect();
        let near = |lat: f64, lon: f64| {
            let [x, z] = sf_plan_xz(lat, lon);
            (-800.0..=-540.0).contains(&x) && (1820.0..=2220.0).contains(&z)
        };
        let attr = |line: &str, k: &str| -> Option<String> {
            let i = line.find(&format!(" {k}=\""))? + k.len() + 3;
            Some(line[i..i + line[i..].find('"')?].to_string())
        };
        let mut out = std::collections::HashMap::new();
        let mut cur: Option<(u64, f64, f64, std::collections::HashMap<String, String>)> = None;
        for line in std::io::BufReader::new(flate2::read::MultiGzDecoder::new(file)).lines() {
            let line = line.unwrap();
            let t = line.trim_start();
            if let Some((_, _, _, tags)) = cur.as_mut() {
                if t.starts_with("<tag ") {
                    tags.insert(attr(t, "k").unwrap(), attr(t, "v").unwrap());
                    continue;
                }
                let (id, lat, lon, tags) = cur.take().unwrap();
                if tags.get("natural").map(String::as_str) == Some("tree") || named.contains(&id) {
                    out.insert(id, (lat, lon, tags));
                }
            }
            if t.starts_with("<way ") {
                break;
            }
            if t.starts_with("<node ") && !t.ends_with("/>") {
                let id: u64 = attr(t, "id").unwrap().parse().unwrap();
                let (lat, lon): (f64, f64) = (attr(t, "lat").unwrap().parse().unwrap(), attr(t, "lon").unwrap().parse().unwrap());
                if near(lat, lon) || named.contains(&id) {
                    cur = Some((id, lat, lon, Default::default()));
                }
            }
        }
        Some(out)
    }

    /// The table's rows that a record within 1 m contradicts, drawn with the records on or off:
    /// the drawn kind or the record's is a palm and the two differ, or the record's `height`
    /// is not what the row's correction stands it at.
    fn dolores_contradicted(records: bool) -> Vec<([f64; 2], String)> {
        let d = dolores_data();
        let mut out = vec![];
        for &(px, pz, code, sc_xz, sc_y) in DOLORES_PARK_PLANTS {
            let (now, ..) = dolores_row(px, pz, code, sc_xz, sc_y, records);
            let drawn = dolores_code_palm(now);
            for (name, class, height) in d.records_near([px, pz], 1.0) {
                if drawn == "no-palm" && class == "no-palm" {
                    continue;
                }
                let sized = |h: f32| records && DOLORES_PALM_RECORDS.iter().any(|f| f.row == [px, pz] && f.size == PalmSize::Height(h));
                if !dolores_palm_agrees(drawn, class) || height.is_some_and(|h| !sized(h)) {
                    out.push(([px, pz], format!("{name} ({class}{}) under a {drawn} row", height.map(|h| format!(", height {h}")).unwrap_or_default())));
                }
            }
        }
        out
    }

    /// Whether a record is checked here (an OSM node only where the snapshot is set up; the
    /// city's plan is a drawing, no dataset to join).
    fn dolores_checked(r: &PalmRecord) -> bool {
        match r {
            PalmRecord::DataSf { .. } => true,
            PalmRecord::Osm { .. } => dolores_data().osm.is_some(),
            PalmRecord::Plan { .. } => false,
        }
    }

    /// Every row of the table a DataSF record or OSM node within 1 m contradicts (palm against
    /// no palm, fan against feather, or a `height` the drawn top is not) is corrected by
    /// [`DOLORES_PALM_RECORDS`] or held by [`DOLORES_PALM_RECORDS_HELD`]; each corrected row was
    /// contradicted before; each held one still is.
    #[test]
    fn dolores_palm_rows_a_record_contradicts_are_all_corrected_or_held() {
        let rows = |v: Vec<([f64; 2], String)>| -> std::collections::BTreeMap<[u64; 2], Vec<String>> {
            let mut m: std::collections::BTreeMap<[u64; 2], Vec<String>> = Default::default();
            for (p, why) in v {
                m.entry(p.map(f64::to_bits)).or_default().push(why);
            }
            m
        };
        let key = |p: [f64; 2]| p.map(f64::to_bits);
        let held: std::collections::BTreeSet<[u64; 2]> = DOLORES_PALM_RECORDS_HELD.iter().filter(|h| dolores_checked(&h.record)).map(|h| key(h.row)).collect();
        let fixed: std::collections::BTreeSet<[u64; 2]> = DOLORES_PALM_RECORDS.iter().filter(|f| dolores_checked(&f.record)).map(|f| key(f.row)).collect();
        let on = rows(dolores_contradicted(true));
        let off = rows(dolores_contradicted(false));
        for (p, why) in &on {
            assert!(held.contains(p), "({}, {}): {why:?}, and the row is neither corrected nor held", f64::from_bits(p[0]), f64::from_bits(p[1]));
        }
        for p in &held {
            assert!(on.contains_key(p), "({}, {}) is held, but no record contradicts it", f64::from_bits(p[0]), f64::from_bits(p[1]));
        }
        let want_off: std::collections::BTreeSet<[u64; 2]> = held.union(&fixed).copied().collect();
        assert_eq!(off.keys().copied().collect::<std::collections::BTreeSet<_>>(), want_off, "without the records: {off:?}");
        eprintln!("dolores palm records: {} rows corrected, {} held, OSM {}", fixed.len(), held.len(), if dolores_data().osm.is_some() { "checked" } else { "not set up" });
    }

    /// Each corrected or held row names a DataSF record or an OSM node within 1 m of it. A
    /// DataSF record is the list's: the same id, point and species. A corrected row's new kind
    /// draws the record's palm class; a row sized by `height` has that record, and a row
    /// sized by its series takes [`PHOENIX_SERIES_SCALE`], the median scale of its series' other
    /// rows drawn as the date palm. A held row's reason states the list's numbers.
    #[test]
    fn dolores_palm_records_name_a_record_within_1m_of_their_kind() {
        assert!(DOLORES_PALM_RECORDS_SWITCH.starts_with("--no-"));
        for list in [SWITCHES, GG3_SWITCHES, GRASS3_SWITCHES, PLANT_DETAIL_SWITCHES] {
            assert!(!list.contains(&DOLORES_PALM_RECORDS_SWITCH));
        }
        let d = dolores_data();
        let tree = |id: u32| d.list.trees.iter().find(|t| t.treeid == id as i64).unwrap_or_else(|| panic!("DataSF {id} is not in the list"));
        let check = |row: [f64; 2], record: &PalmRecord| -> Option<&'static str> {
            let at: Vec<_> = DOLORES_PARK_PLANTS.iter().filter(|r| [r.0, r.1] == row).collect();
            assert_eq!(at.len(), 1, "{row:?}: one table row at its point");
            let [x, z] = record.xz();
            let dist = (x - row[0]).hypot(z - row[1]);
            assert!(dist <= 1.0, "{row:?}: {record:?} is {dist:.2} m from the row");
            match *record {
                PalmRecord::DataSf { treeid, x, z, species } => {
                    let t = tree(treeid);
                    assert!((t.x - x).abs() < 0.051 && (t.z - z).abs() < 0.051, "DataSF {treeid}: the list puts it at ({}, {})", t.x, t.z);
                    assert_eq!(d.list.species[t.species as usize], species, "DataSF {treeid}");
                    Some(d.class_of(species).unwrap_or_else(|| panic!("{species} is not in the species table")))
                }
                PalmRecord::Osm { species: Some(s), .. } | PalmRecord::Plan { species: s, .. } => Some(d.class_of(s).unwrap_or_else(|| panic!("{s} is not in the species table"))),
                PalmRecord::Osm { leaf_type, .. } => Some(match leaf_type {
                    "palm" => "palm",
                    _ => "no-palm",
                }),
            }
        };
        let mut seen = std::collections::HashSet::new();
        for f in DOLORES_PALM_RECORDS {
            assert!(seen.insert(f.row.map(f64::to_bits)), "{f:?}: one record per row");
            let r = DOLORES_PARK_PLANTS.iter().find(|r| [r.0, r.1] == f.row).unwrap();
            assert_eq!((r.2, r.3, r.4), f.was, "{f:?}: the table row as it was");
            let class = check(f.row, &f.record).unwrap();
            assert!(dolores_palm_agrees(dolores_code_palm(f.code), class), "{f:?}: its kind draws the record's {class}");
            match (f.size, f.record) {
                (PalmSize::Height(h), PalmRecord::Osm { height_m, .. }) => {
                    assert_eq!(height_m, Some(h), "{f:?}: the height is the record's");
                    assert!(specimen_top_m(f.code).is_some(), "{f:?}: the model's top is known");
                }
                (PalmSize::Height(_), _) => panic!("{f:?}: a height with no record of it"),
                (PalmSize::Series(s), PalmRecord::DataSf { treeid, .. }) => {
                    assert_eq!(s, PHOENIX_SERIES_SCALE, "{f:?}");
                    assert!((234347..=234358).contains(&treeid) && f.code == 100 + PARK_DATE_PALM, "{f:?}: a row of the series");
                }
                (PalmSize::Series(s), PalmRecord::Plan { species, .. }) => {
                    assert_eq!((s, species, f.code), (PHOENIX_SERIES_SCALE, "Phoenix canariensis", 100 + PARK_DATE_PALM), "{f:?}: the series' own kind");
                }
                (PalmSize::Series(_), _) => panic!("{f:?}: a series scale with no DataSF series"),
            }
        }
        // the series' scale: the table's rows on its other records, drawn as the date palm.
        let mut series: Vec<f32> = vec![];
        for id in 234347u32..=234358 {
            let t = tree(id);
            assert_eq!(d.list.species[t.species as usize], "Phoenix canariensis :: Canary Island Date Palm", "DataSF {id}");
            let r = DOLORES_PARK_PLANTS.iter().find(|r| (r.0 - t.x).hypot(r.1 - t.z) < 0.051).unwrap_or_else(|| panic!("DataSF {id}: no row"));
            if DOLORES_PALM_RECORDS.iter().any(|f| f.row == [r.0, r.1]) {
                continue;
            }
            assert_eq!((r.2, r.3), (100 + PARK_DATE_PALM, r.4), "DataSF {id}: a date palm row at a uniform scale");
            series.push(r.4);
        }
        series.sort_by(f32::total_cmp);
        assert_eq!(series.len(), 7);
        assert_eq!(series[series.len() / 2], PHOENIX_SERIES_SCALE, "the series' median scale, {series:?}");
        for h in DOLORES_PALM_RECORDS_HELD {
            assert!(seen.insert(h.row.map(f64::to_bits)), "{h:?}: one record per row");
            let r = DOLORES_PARK_PLANTS.iter().find(|r| [r.0, r.1] == h.row).unwrap();
            let class = check(h.row, &h.record).unwrap();
            assert!(!dolores_palm_agrees(dolores_code_palm(r.2), class), "{h:?}: the record contradicts the row");
            assert!(!h.why.is_empty());
        }
        // DataSF 25011's reason: its DBH, its species' DBHs in the list, its id series.
        let brahea = tree(25011);
        assert_eq!(brahea.dbh_in, Some(50.0));
        let mut dbh: Vec<f64> = d.list.trees.iter().filter(|t| d.list.species[t.species as usize] == "Brahea edulis :: Guadalupe Palm").filter_map(|t| t.dbh_in).filter(|&v| v > 0.0).collect();
        dbh.sort_by(f64::total_cmp);
        assert_eq!((dbh.len(), dbh.iter().filter(|&&v| v < 50.0).count(), dbh[dbh.len() / 2]), (97, 85, 13.0));
        for id in [25007u32, 25009, 25013, 25015] {
            let t = tree(id);
            assert_eq!(d.list.species[t.species as usize], "Phoenix canariensis :: Canary Island Date Palm", "DataSF {id}");
            assert!(t.dbh_in.is_some_and(|v| (50.0..=90.0).contains(&v)), "DataSF {id}: DBH {:?}", t.dbh_in);
        }
        // OSM 13083732761's: DataSF 5473, a Saint Mary magnolia 3.27 m away.
        let magnolia = tree(5473);
        let [x, z] = DOLORES_PALM_RECORDS_HELD[1].record.xz();
        assert!(((magnolia.x - x).hypot(magnolia.z - z) - 3.27).abs() < 0.01);
        assert_eq!(d.list.species[magnolia.species as usize], "Magnolia grandiflora 'Saint Mary' :: Saint Mary Magnolia");
        assert_eq!((magnolia.dbh_in, magnolia.planted), (Some(3.0), Some(20160608)));
    }

    /// With the records (`--no-dolores-palm-records` off) only the corrected rows change, and
    /// only in kind, a uniform scale and their kind's tint and sink; off restores the table
    /// exactly. A row sized by its record stands its top at the record's height over the ground.
    #[test]
    fn dolores_palm_records_change_only_their_rows_and_off_restores_the_table() {
        let scale = eo_data::groundscale::scale();
        let ground = 35.0;
        let flat_lawn = |_x: f64, _z: f64| {
            Some(Site { y: ground, normal: [0.0, 1.0, 0.0], ground: [0.06, 0.10, 0.04], cover: Some(Cover::Lawn), lithology: Lithology::Sandstone, shore_m: 1500.0, hollow_m: 0.0 })
        };
        let (bx0, bz0, bx1, bz1) = (-960.0 * scale, 1760.0 * scale, -480.0 * scale, 2320.0 * scale);
        let (mut off, mut on) = (Vec::new(), Vec::new());
        plant_dolores_park_with(bx0, bz0, bx1, bz1, &flat_lawn, false, &mut off);
        plant_dolores_park_with(bx0, bz0, bx1, bz1, &flat_lawn, true, &mut on);
        assert_eq!(off.len(), DOLORES_PARK_PLANTS.len());
        assert_eq!(on.len(), DOLORES_PARK_PLANTS.len());
        let kind = |code: u8| if code >= 100 { Kind::ParkSpecimen(code - 100) } else { Kind::Tree(code) };
        let mut changed = 0;
        for ((row, a), b) in DOLORES_PARK_PLANTS.iter().zip(&off).zip(&on) {
            assert_eq!(a.kind, kind(row.2), "{row:?}");
            assert_eq!(a.scale, [row.3, row.4, row.3], "{row:?}");
            let Some(f) = DOLORES_PALM_RECORDS.iter().find(|f| f.row == [row.0, row.1]) else {
                assert_eq!(format!("{a:?}"), format!("{b:?}"), "{row:?}: a row with no correction draws as before");
                continue;
            };
            changed += 1;
            assert_eq!(b.kind, kind(f.code), "{row:?}");
            assert_eq!((a.pos[0], a.pos[2], a.yaw, a.rank), (b.pos[0], b.pos[2], b.yaw, b.rank), "{row:?}: the same point, yaw and rank");
            assert!(b.scale[0] == b.scale[1] && b.scale[1] == b.scale[2], "{row:?}: a uniform scale, {:?}", b.scale);
            match f.size {
                PalmSize::Series(s) => assert_eq!(b.scale[1], s, "{row:?}"),
                PalmSize::Height(h) => {
                    let top = b.pos[1] + (b.scale[1] * specimen_top_m(f.code).unwrap()) as f64;
                    assert!((top - ground - h as f64).abs() < 0.01, "{row:?}: top {:.3} m over the ground, the record {h} m", top - ground);
                }
            }
        }
        assert_eq!(changed, DOLORES_PALM_RECORDS.len());
        for h in DOLORES_PALM_RECORDS_HELD {
            assert_eq!(dolores_row(h.row[0], h.row[1], 0, 1.0, 1.0, true), (0, 1.0, 1.0), "{h:?}: a held row is drawn as the table gives it");
        }
    }

    /// The live placement reads the switch: in this process (no `--no-dolores-palm-records`)
    /// `plant_dolores_park` draws the rows with their records.
    #[test]
    fn dolores_park_plants_follow_the_palm_records_by_default() {
        assert!(dolores_palm_records());
        let scale = eo_data::groundscale::scale();
        let flat_lawn = |_x: f64, _z: f64| {
            Some(Site { y: 35.0, normal: [0.0, 1.0, 0.0], ground: [0.06, 0.10, 0.04], cover: Some(Cover::Lawn), lithology: Lithology::Sandstone, shore_m: 1500.0, hollow_m: 0.0 })
        };
        let (bx0, bz0, bx1, bz1) = (-960.0 * scale, 1760.0 * scale, -480.0 * scale, 2320.0 * scale);
        let (mut live, mut on) = (Vec::new(), Vec::new());
        plant_dolores_park(bx0, bz0, bx1, bz1, &flat_lawn, &mut live);
        plant_dolores_park_with(bx0, bz0, bx1, bz1, &flat_lawn, true, &mut on);
        assert_eq!(format!("{live:?}"), format!("{on:?}"));
    }

    /// The OSM nodes [`DOLORES_PALM_RECORDS`] and [`DOLORES_PALM_RECORDS_HELD`] name are the
    /// snapshot's (`external/osm/SanFrancisco.osm.gz`, git-ignored: where it is not set up the
    /// test says so and checks nothing): the same point and tags.
    #[test]
    fn dolores_palm_records_osm_nodes_are_the_snapshots() {
        let Some(osm) = &dolores_data().osm else { return };
        for rec in DOLORES_PALM_RECORDS.iter().map(|f| f.record).chain(DOLORES_PALM_RECORDS_HELD.iter().map(|h| h.record)) {
            let PalmRecord::Osm { node: id, lat: la, lon: lo, species, leaf_type, height_m } = rec else { continue };
            let (lat, lon, tags) = osm.get(&id).unwrap_or_else(|| panic!("OSM node {id} is not in the snapshot"));
            assert_eq!((*lat, *lon), (la, lo), "OSM node {id}");
            assert_eq!(tags.get("natural").map(String::as_str), Some("tree"), "OSM node {id}");
            assert_eq!(tags.get("species").map(String::as_str), species, "OSM node {id}");
            assert_eq!(tags.get("leaf_type").map(String::as_str), Some(leaf_type), "OSM node {id}");
            assert_eq!(tags.get("height").map(|h| h.parse::<f32>().unwrap()), height_m, "OSM node {id}");
        }
    }

    #[test]
    fn dolores_park_foliage_tiles_deterministically_without_duplicates() {
        assert!(DOLORES_FOLIAGE_SWITCH.starts_with("--no-"));
        assert!(GRASS3_SWITCHES.contains(&DOLORES_FOLIAGE_SWITCH));
        let scale = eo_data::groundscale::scale();
        let flat_lawn = |_x: f64, _z: f64| {
            Some(Site { y: 35.0, normal: [0.0, 1.0, 0.0], ground: [0.06, 0.10, 0.04], cover: Some(Cover::Lawn), lithology: Lithology::Sandstone, shore_m: 1500.0, hollow_m: 0.0 })
        };
        // Partition Mission Dolores Park across 128 m tiles and verify exact count parity with one big box
        // (the park's box surveyed, on the process's ground plan).
        let (bx0, bz0, bx1, bz1) = (-960.0 * scale, 1760.0 * scale, -480.0 * scale, 2320.0 * scale);
        let mut whole = Vec::new();
        plant_dolores_park(bx0, bz0, bx1, bz1, &flat_lawn, &mut whole);
        assert_eq!(whole.len(), DOLORES_PARK_PLANTS.len(), "every curated plant places on open ground");
        let mut tiled = Vec::new();
        for ix in (bx0 / 128.0).floor() as i64..(bx1 / 128.0).ceil() as i64 {
            for iz in (bz0 / 128.0).floor() as i64..(bz1 / 128.0).ceil() as i64 {
                let (x0, z0) = (ix as f64 * 128.0, iz as f64 * 128.0);
                plant_dolores_park(x0, z0, x0 + 128.0, z0 + 128.0, &flat_lawn, &mut tiled);
            }
        }
        assert_eq!(tiled.len(), whole.len(), "tiling neither drops nor duplicates plants");
        // Verify trees and palms stand plumb and all coordinates are finite.
        let (mut palms, mut blossoms, mut shrubs) = (0usize, 0usize, 0usize);
        for p in &whole {
            assert!(p.pos.iter().all(|v| v.is_finite()) && p.scale.iter().all(|v| v.is_finite() && *v > 0.0));
            match p.kind {
                Kind::Tree(_) => assert_eq!(p.grad, [0.0, 0.0]),
                Kind::ParkSpecimen(s) if !matches!(s, PARK_SHRUB_HEDGE | PARK_FLAX_AGAVE) => {
                    assert_eq!(p.grad, [0.0, 0.0]);
                    if s == PARK_BLOSSOM_TREE {
                        blossoms += 1;
                    } else {
                        palms += 1;
                    }
                }
                Kind::ParkSpecimen(_) => shrubs += 1,
                _ => {}
            }
        }
        assert!(palms >= 80, "expected >=80 palms, got {palms}");
        assert!(blossoms >= 2, "expected >=2 spring blossom trees, got {blossoms}");
        assert!(shrubs >= 20, "expected >=20 garden hedge/flax plantings, got {shrubs}");
        // Far away tile emits nothing.
        let mut far = Vec::new();
        plant_dolores_park(0.0, 0.0, 128.0 * scale, 128.0 * scale, &flat_lawn, &mut far);
        assert!(far.is_empty());
    }

    #[test]
    fn shrubs_and_grass_keep_clear_of_hardscape_boundary() {
        // Hardscape for x < 0, open scrub/grassland for x >= 0.
        let boundary = |x: f64, _z: f64| {
            (x >= 0.0).then_some(Site {
                y: 20.0,
                normal: [0.0, 1.0, 0.0],
                ground: [0.15, 0.14, 0.08],
                cover: Some(Cover::Scrub),
                lithology: Lithology::Sandstone,
                shore_m: 800.0,
                hollow_m: 0.0,
            })
        };
        let n = Naip { canopy: 0.45, low: 0.55, bare: 0.0, ..Default::default() };
        let ex = Extra {
            g3: Gg3::ALL,
            g2: Grass2::ALL,
            g3x: Grass3::ALL,
            fl: crate::flora::Flora::ALL,
            naip: Box::new(move |_, _, _| Some(n)),
            annual: Box::new(|_, _| false),
        };
        let mut coarse = Vec::new();
        plant_coarse_with(-32.0, 0.0, 32.0, 64.0, &boundary, Switches::ALL, &ex, &mut coarse);
        assert!(!coarse.is_empty());
        for p in &coarse {
            assert!(p.pos[0] >= SHRUB_CLEARANCE_M - 1e-9, "coarse shrub too close to hardscape: x={}", p.pos[0]);
        }
        let mut fine = Vec::new();
        plant_fine_with(-8.0, 0.0, 16.0, 32.0, &boundary, 150.0, Switches::ALL, &ex, &mut fine);
        assert!(!fine.is_empty());
        for p in &fine {
            assert!(p.pos[0] >= 0.0, "fine plant crossed onto hardscape: kind={:?} x={}", p.kind, p.pos[0]);
            let is_shrub = matches!(p.kind, Kind::Shrub(_))
                || matches!(p.kind, Kind::Meadow(k) if crate::flora::is_shrub(k));
            if is_shrub {
                assert!(p.pos[0] >= SHRUB_CLEARANCE_M - 1e-9, "fine shrub too close to hardscape: kind={:?} x={}", p.kind, p.pos[0]);
            }
        }
    }

    #[test]
    fn corridor_vacant_ground_populates_market_parcel_and_respects_kill_switch() {
        let s = eo_data::groundscale::scale();
        let (x0, z0) = (1750.0 * s, -1500.0 * s);
        let (x1, z1) = (1800.0 * s, -1450.0 * s);
        let open_site = |x: f64, z: f64| -> Option<(f64, [f32; 2], bool)> {
            let near_edge = (x - x0).abs() < 2.0 || (z - z0).abs() < 2.0;
            Some((12.0, [0.0, 0.0], near_edge))
        };

        let mut off = Vec::new();
        crate::ground_cover::with_corridor_grass(false, || {
            plant_corridor_vacant_ground(x0, z0, x1, z1, &open_site, 180.0, &mut off);
        });
        assert!(off.is_empty(), "corridor_grass OFF must emit zero vacant-ground plants");

        let mut on = Vec::new();
        crate::ground_cover::with_corridor_grass(true, || {
            plant_corridor_vacant_ground(x0, z0, x1, z1, &open_site, 180.0, &mut on);
        });
        assert!(on.len() >= 100, "expected rich Market St vacant-parcel ground cover, got {}", on.len());
        assert!(
            on.iter().all(|p| matches!(p.kind, Kind::Meadow(_))),
            "vacant-parcel ground cover must use GPU-instanced Kind::Meadow models only"
        );
        // Non-corridor cell emits nothing even when ON.
        let mut far = Vec::new();
        crate::ground_cover::with_corridor_grass(true, || {
            plant_corridor_vacant_ground(0.0, 0.0, 64.0 * s, 64.0 * s, &open_site, 180.0, &mut far);
        });
        assert!(far.is_empty(), "non-corridor cells must stay untouched");
    }

}
