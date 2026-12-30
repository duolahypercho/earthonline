//! the meshes the street-furniture walk, the ez-tree trees and the
//! street overhead add to the props library (`props_lib.rs` calls
//! [`cook_extras`]). Nothing here runs on the render thread.
//!
//! * Furniture kinds with a JS GLB (`STREET_PROP_ASSETS_V1`, read with the
//!   digest check, never modified): level 0 is the GLB as the JS loads it
//!   (the hydrant's albedo repainted off-white, the pay station stretched and
//!   repainted charcoal, as `street-prop-assets.js` does at load), levels 1
//!   and 2 are this module's own vertex-clustered reductions of it (the JS
//!   draws its procedural catalogue there; most kinds are `nearOnly`, so they
//!   stop at the JS near ring, 120 m, with a dithered fade).
//! * Kinds the JS builds in code (`buildCatalogueGeometry`): planter,
//!   standpipe, wall meter, scaffold, barricade, poster hoarding, pedestrian
//!   signal post, signal cabinet, at the JS dimensions and palette (simplified
//!   where the JS bakes per-vertex weathering; the poster bills are plain tones).
//! * Street trees: one render model per `STREET_TREE_SPECIES` entry, levels
//!   near / window / far from `eo_props::eztree` (`buildStreetTreeGeometry`;
//!   window and far by the species' silhouette, as the JS rings draw them),
//!   bark opaque and leaves alpha-tested on the JS vegetation atlas; under
//!   `--tree-crowns` the window and far forms add a crown core (`CrownCores`).
//! * The overhead (`street-overhead.js`): span and support poles (tapered
//!   tubes at `STREET_OVERHEAD`'s radii), the distribution pole and cobra arm
//!   GLBs, the controller cabinet, the corner sign cluster, the lantern GLB
//!   and one model per `SIGN_VARIANTS` entry (`createSignAssemblyGeometry`:
//!   post, plates with band and rules; printed stacks on the printed atlas).
//! * Stand-ins (the section at the end): a GLB kind whose file is absent from
//!   the checkout (furniture, the signal head's housing, the palm, the overhead's
//!   distribution pole, cobra arm and lantern) gets a procedural model of the San
//!   Francisco design at the GLB's dimensions, three levels, base dirt in its
//!   vertex colours. Nothing of it runs when the GLB is there. Only with
//!   `LibExtras::stand_ins` (eo-app `--stand-ins`); without it the furniture
//!   kinds `furniture_models` draws (`--no-furniture-models`: the grey
//!   proxies as before).

use crate::props_lib::*;
use eo_props::{JsProps, Model};

/// Street furniture drawn in code where a kind's GLB is missing (`--no-furniture-models`: boxes).
pub mod furniture_models;
pub mod yard_items;
/// The backs of the houses round the rear yards: back stairs, doors, downspouts (`--no-yard-stairs` off).
pub mod yard_backs;
/// The Golden Gate's coastal trees, scrub, grass, wildflowers and hill rock (render ids from `VEG_BASE`).
pub mod vegetation_models;
/// Procedural 512px alpha-cutout PBR botanical textures and seamless bark maps for curated park specimens.
pub mod park_botanical_atlas;
/// (`--arbor`) the arbor street trees (render ids from `ARBOR_BASE`, the library's last meshes).
pub mod arbor_models;
/// (`--grown-trees`) the pollarded planes' hero level: each one's close mesh (`meshes[3]`, to 20 m).
pub mod arbor_hero;
pub(crate) mod survey_models;
pub mod tree_volume;
pub(crate) mod leaf_light; // (`--leaf-light`)
pub(crate) mod woodland_light;
/// First dense survey-tree model. Reserve the Arbor range even when Arbor is off.
pub const SURVEY_BASE: u32 = arbor_models::ARBOR_BASE + arbor_models::ARBOR_MODELS;
/// The street's ground plants (eo-props `ground_plants`; `--basin-plants` .. `--wall-ivy`), after the yards' models.
pub mod ground_plant_models;
pub mod chain_link_models; // the chain-link fence (`--underpass-dressing`)
/// Universal switchback terrace border hedges & lush flowering bushes (`--switchback-streets`).
pub mod switchback_plants;
mod conservatory_models;
mod monkeyflower;
mod tea_tree;
// the one procedural-wood path (`--plant-bark`; the verge's `--verge-bark` wood)
mod wood;

/// (`--foliage-photoreal` / `--no-foliage-photoreal`) Photorealistic multi-bounce foliage light
/// transport, dual-sided backlit leaf translucency, waxy cuticle grazing Fresnel sheen, and
/// organic botanical cluster variation (`props_leaf_pbr.wgsl`, `props_draw.wgsl`,
/// `// sf:FOLIAGE_PHOTOREAL+`). Strictly off by default on `medium`; enabled by `--play`,
/// `--play-look`, or `--foliage-photoreal`, disabled by a trailing `--no-foliage-photoreal`.
pub const FOLIAGE_PHOTOREAL_SWITCH: &str = "--foliage-photoreal";
pub const NO_FOLIAGE_PHOTOREAL_SWITCH: &str = "--no-foliage-photoreal";
pub const FOLIAGE_PHOTOREAL_SWITCHES: [&str; 2] = [FOLIAGE_PHOTOREAL_SWITCH, NO_FOLIAGE_PHOTOREAL_SWITCH];

static FOLIAGE_PHOTOREAL_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

thread_local! {
    static FOLIAGE_PHOTOREAL_SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Evaluates `--foliage-photoreal` / `--no-foliage-photoreal` against CLI arguments:
/// enabled automatically under `--play` / `--play-look` unless disabled afterward,
/// and strictly off on default `medium` runs.
pub fn foliage_photoreal_in_args<S: AsRef<str>>(args: &[S]) -> bool {
    let mut on = false;
    for a in args {
        match a.as_ref() {
            "--play" | "--play-look" | FOLIAGE_PHOTOREAL_SWITCH => on = true,
            NO_FOLIAGE_PHOTOREAL_SWITCH => on = false,
            _ => {}
        }
    }
    on
}

/// Whether `--foliage-photoreal` is enabled for foliage shader assembly (`// sf:FOLIAGE_PHOTOREAL+`).
pub fn foliage_photoreal_enabled() -> bool {
    if let Some(v) = FOLIAGE_PHOTOREAL_SCOPED.with(|s| s.get()) {
        return v;
    }
    match FOLIAGE_PHOTOREAL_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static FROM_ARGS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FROM_ARGS.get_or_init(|| {
                let args: Vec<String> = std::env::args().collect();
                foliage_photoreal_in_args(&args)
            })
        }
    }
}

/// Process-wide setter for `foliage_photoreal_enabled()`.
pub fn set_foliage_photoreal(on: bool) {
    FOLIAGE_PHOTOREAL_OVERRIDE.store(i8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide override for `foliage_photoreal_enabled()` (`None` restores CLI arg detection).
pub fn set_foliage_photoreal_override(override_on: Option<bool>) {
    let v = match override_on {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    FOLIAGE_PHOTOREAL_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Runs `body` on this thread with `foliage_photoreal_enabled()` set to `on`.
pub fn with_foliage_photoreal<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = FOLIAGE_PHOTOREAL_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FOLIAGE_PHOTOREAL_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Render model ids past `eo_props::BASE_MODEL_COUNT` (instances carry these).
/// `TREE_BASE` remains 36 to match `props_types.wgsl` `PR_TREE_BASE` and `PR_OH_BASE`.
pub const TREE_BASE: u32 = eo_props::BASE_MODEL_COUNT as u32;
pub const MAX_TREE_SPECIES: u32 = 32;
pub const OH_BASE: u32 = TREE_BASE + MAX_TREE_SPECIES;
pub const OH_POLE_STEEL: u32 = OH_BASE;
pub const OH_POLE_WOOD: u32 = OH_BASE + 1;
pub const OH_DIST_POLE: u32 = OH_BASE + 2;
pub const OH_COBRA_ARM: u32 = OH_BASE + 3;
pub const OH_CABINET: u32 = OH_BASE + 4;
pub const OH_CORNER_SIGN: u32 = OH_BASE + 5;
pub const OH_LANTERN: u32 = OH_BASE + 6;
pub const OH_SIGN_BASE: u32 = OH_BASE + 7;
pub const MAX_SIGN_VARIANTS: u32 = 32;
/// The moored boats (`eo_props::boats::BODIES` order), after the vegetation models
/// (which follow the sign variants).
/// (props_types.wgsl `pr_afloat_on` checks `BOAT_BASE .. BOAT_BASE + BODIES.len()`.)
pub const BOAT_BASE: u32 = vegetation_models::VEG_BASE + vegetation_models::COUNT;
/// The SFMTA sign plates' Blender models (`eo_props::sign_models`), one per inventory face and
/// wear variant: `sign_model_id(face, wear)` for a `Model::SignPlate` instance of that face
/// (eo-app `--no-sign-models`: none).
pub const SIGN_MODEL_BASE: u32 = BOAT_BASE + eo_props::boats::BODIES.len() as u32;
pub const MAX_SIGN_FACES: u32 = 32;
/// Wear variants per face (`eo_props::sign_models::WEAR`).
pub const SIGN_WEARS: u32 = eo_props::sign_models::WEAR.len() as u32;
/// The signal poles' Blender models (`eo_props::signal_poles`), one per finish and part: render
/// model `SIGNAL_POLE_BASE + Piece::model()` (eo-app `--no-signal-poles`: none, the poles and
/// arms built in code).
pub const SIGNAL_POLE_BASE: u32 = SIGN_MODEL_BASE + MAX_SIGN_FACES * SIGN_WEARS;
pub const SIGNAL_POLE_MODELS: u32 = (eo_props::signal_poles::FINISHES.len() * eo_props::signal_poles::PARTS.len()) as u32;
/// (`--no-signal-luminaires` off) the cobra and banner street lights standing on a signal mast
/// pole (`eo_props::signal_lamps`): their own meshes without their post's base, the post inside
/// the pole. `SIGNAL_LAMP_BASE + 0` the cobra light, `+ 1` the banner light.
pub const SIGNAL_LAMP_BASE: u32 = SIGNAL_POLE_BASE + SIGNAL_POLE_MODELS;
pub const SIGNAL_LAMP_MODELS: u32 = 2;
/// (`--wall-meter-model`) Flush recessed PG&E stucco meter cabinet door (`wallMeterRecessed-v1.glb`)
/// for zero-lot-line SF rowhouse fronts (`Model::WallMeter` with `variant == VARIANT_RECESSED`).
pub const WALL_METER_RECESSED: u32 = SIGNAL_LAMP_BASE + SIGNAL_LAMP_MODELS;
/// Historic SF teal-blue double-globe Embarcadero streetlamp (`lampEmbarcadero-v1.glb`).
pub const LAMP_EMBARCADERO: u32 = WALL_METER_RECESSED + 1;
/// Modular Ferry Building south-arcade outdoor café patio (`ferryCafePatio-v1.glb`).
pub const FERRY_CAFE_PATIO: u32 = LAMP_EMBARCADERO + 1;
/// Flush circular cast-iron Embarcadero tree grate (`embarcaderoTreeGrate-v1.glb`).
pub const EMBARCADERO_TREE_GRATE: u32 = FERRY_CAFE_PATIO + 1;
/// (`--vlog-street-assets`) SF residential Recology 3-bin wheeled cart cluster (`recologyCartCluster-v1.glb`).
pub const RECOLOGY_CART_CLUSTER: u32 = EMBARCADERO_TREE_GRATE + 1;
/// (`--vlog-street-assets`) Historic SF red cast-iron Gamewell fire-alarm box (`sfGamewellBox-v1.glb`).
pub const SF_GAMEWELL_BOX: u32 = RECOLOGY_CART_CLUSTER + 1;
/// (`--vlog-street-assets`) SF hunter-green domed JCDecaux street kiosk (`sfKioskJCDecaux-v1.glb`).
pub const SF_KIOSK_JCDECAUX: u32 = SF_GAMEWELL_BOX + 1;
/// (`--vlog-street-assets`) SF Shared Spaces redwood curbside cafe parklet (`sfCafeParklet-v1.glb`).
pub const SF_CAFE_PARKLET: u32 = SF_KIOSK_JCDECAUX + 1;
/// (`--vlog-street-assets`) SF high-pressure white AWSS fire hydrant (`sfAwssHydrant-v1.glb`).
pub const SF_AWSS_HYDRANT: u32 = SF_CAFE_PARKLET + 1;
/// (`--vlog-street-assets`) SF Bigbelly solar compactor trash/recycling duo (`sfBigbellyBin-v1.glb`).
pub const SF_BIGBELLY_BIN: u32 = SF_AWSS_HYDRANT + 1;
/// The rear-yard fence (props_yards.rs, eo-app `--yard-detail`), after the SF street-vlog prop slots.
pub const YARD_FENCE: u32 = SF_BIGBELLY_BIN + 1;
/// The rear yards' objects (`yard_items.rs`; `--yard-detail` with the canopy map, off with `--no-yard-objects`).
pub const YARD_ITEM_BASE: u32 = YARD_FENCE + 1;
/// The backs of the yards' houses (`yard_backs.rs`; with the objects' switch's plants, off with `--no-yard-stairs`).
pub const YARD_BACK_BASE: u32 = YARD_ITEM_BASE + yard_items::COUNT;
pub const BEDDING_BASE: u32 = ground_plant_models::GROUND_PLANT_BASE + ground_plant_models::COUNT;
pub const HUMMINGBIRD: u32 = BEDDING_BASE + 3;
pub const MALLARD_BASE: u32 = HUMMINGBIRD + 1;
pub const CUT_TURF: u32 = MALLARD_BASE + 2;
pub const MONKEYFLOWER_BASE: u32 = CUT_TURF + 1;
pub const TEA_TREE_BASE: u32 = MONKEYFLOWER_BASE + 3;
pub const WORN_TURF_BASE: u32 = TEA_TREE_BASE + 5;
pub const VERGE_LIFE_BASE: u32 = WORN_TURF_BASE + 5;
/// The chain-link fence's models (`--underpass-dressing`, `chain_link_models`).
pub const CHAIN_LINK_BASE: u32 = VERGE_LIFE_BASE + eo_landmarks::park_verge_life::FORMS.len() as u32;
/// Universal switchback terrace hedges & flowering bushes (`--switchback-streets`, `switchback_plants`).
pub const SWITCHBACK_PLANT_BASE: u32 = CHAIN_LINK_BASE + chain_link_models::COUNT;
/// The decorative Grant Avenue variant of the historic column light.
pub const GRANT_LAMP: u32 = SWITCHBACK_PLANT_BASE + switchback_plants::COUNT;
/// 1898 2F Grand Nave circular State of California Great Seal marble mosaic (`ferryGreatSeal-v1.glb`).
pub const FERRY_GREAT_SEAL: u32 = GRANT_LAMP + 1;
/// 1F Great Nave open-alcove artisan marketplace stall (`ferryMarketStall-v1.glb`).
pub const FERRY_MARKET_STALL: u32 = FERRY_GREAT_SEAL + 1;
/// Central Crossing overhead double-sided amber-LED departures signboard (`ferryDeparturesSign-v1.glb`).
pub const FERRY_DEPARTURES_SIGN: u32 = FERRY_MARKET_STALL + 1;
/// Bayfront East Pier weathered cedar waterfront dining pergola (`ferryBayPatio-v1.glb`).
pub const FERRY_BAY_PATIO: u32 = FERRY_DEPARTURES_SIGN + 1;
/// Ornate 1898 cast-bronze Ferry Building historic landmark plaque & sandstone plinth (`ferryBronzePlaque-v1.glb`).
pub const FERRY_BRONZE_PLAQUE: u32 = FERRY_BAY_PATIO + 1;
/// 1F Great Nave honey-oak & Carrara marble gourmet bakery and espresso counter (`ferryGourmetCounter-v1.glb`).
pub const FERRY_GOURMET_COUNTER: u32 = FERRY_BRONZE_PLAQUE + 1;
/// 1F Great Nave Parisian woven-rattan bistro dining set & A-frame menu chalkboard (`ferryBistroSet-v1.glb`).
pub const FERRY_BISTRO_SET: u32 = FERRY_GOURMET_COUNTER + 1;
pub const RENDER_MODEL_COUNT: usize = FERRY_BISTRO_SET as usize + 1;
/// A pole lamp leaves out the triangles of its light's mesh wholly below this (m over its foot):
/// the district lights' base cover (`lampCobra-v2`, `lampBanner-v2`: 0.185 m round to 0.39 m
/// up, wider than the mast pole). The post (one tube from 0.3 m inside the cover to its top)
/// is kept: it stands inside the pole.
pub const SIGNAL_LAMP_CUT_M: f32 = 0.385;

/// The render model of an inventory face's wear variant.
pub fn sign_model_id(face: u32, wear: u32) -> u32 {
    SIGN_MODEL_BASE + face * SIGN_WEARS + wear
}
/// The sign models' level edges (metres): the plates with their bolts and brackets to 25 m,
/// the plates to 90 m, their outlines to the code-built plate's 180 m.
pub const SIGN_MODEL_LOD: [f32; 4] = [25.0, 90.0, 180.0, 180.0];
/// The boats' level edges (metres): full body to 70 m, the reduced one to 260 m, the
/// silhouette to 3 km (a 10 m hull is a few pixels there).
pub const BOAT_LOD: [f32; 4] = [70.0, 260.0, 0.0, 3000.0];
/// The authored walkable geometry is visible at deck and dock distances.
pub(crate) const BOAT_INTERIOR_EDGE_M: f32 = 24.0;
/// The signal poles' level edges (metres): the poles and the arm tube as the code-built ones
/// (their bolts, handholes and caps to 40 m); the arm's root, its end cap and the head mounts at
/// their full detail to 40 m, reduced to 120 m, gone past 220 m.
pub const SIGNAL_POLE_LOD: [f32; 4] = [40.0, 160.0, 400.0, 400.0];
pub const SIGNAL_HARDWARE_LOD: [f32; 4] = [40.0, 120.0, 220.0, 220.0];
/// The pull box's (one level, flush with the sidewalk): gone past 90 m, where its lid is under
/// a pixel or two at the play camera's field of view.
pub const PULL_BOX_LOD: [f32; 4] = [90.0, 90.0, 90.0, 90.0];
/// Nominal size of the cabinet mesh (width X, height, depth Z), the JS `signalCabinetNear` shell.
pub const CABINET_NOMINAL: [f32; 3] = [0.74, 1.43, 0.5];
/// The fraction of a level's edge distance over which two levels cross-fade (dithered).
pub const FADE_BAND: f32 = 0.12;

/// `DETECTABLE_WARNING_PAD` (street-surface-detail.js): the dome base diameter and height
/// the middle of the standard's range (`detectable-warning-dome-geometry`), the pitch its
/// widest SF spacing (`spacingSF`, the JS counts domes from it), the panel depth
/// (`detectable-warning-size` `depthMin`). Every value through `caMetric`.
pub fn dome_standards(ca: &eo_data::CaStandards) -> anyhow::Result<[f32; 4]> {
    let base = ca.metric_range("detectable-warning-dome-geometry", "baseDia")?;
    let height = ca.metric_range("detectable-warning-dome-geometry", "height")?;
    let pitch = ca.metric_range("detectable-warning-dome-geometry", "spacingSF")?;
    let depth = ca.metric_key("detectable-warning-size", "depthMin")?;
    Ok([((base[0] + base[1]) / 2.0) as f32, ((height[0] + height[1]) / 2.0) as f32, pitch[1] as f32, depth as f32])
}

/// Inputs beyond the JS props export.
#[derive(Clone, Copy, Default)]
pub struct LibExtras<'a> {
    pub ez: Option<&'a eo_props::eztree::EzLibrary>,
    pub signs: Option<&'a eo_props::sign_atlas::SignAtlases>,
    pub overhead: Option<&'a eo_props::overhead::OverheadJs>,
    /// A GLB kind absent from the checkout takes its procedural stand-in (the
    /// section at the end; eo-app `--stand-ins`, on in the high and hyper
    /// tiers). Off (the default): the grey proxy boxes, the box round the
    /// signal lenses, the bare palm trunk and the plain distribution pole as
    /// before the stand-ins, and no cobra arm or lantern without their GLBs.
    /// With every GLB present it changes nothing. `PropLibrary::key_with`
    /// hashes it only when on.
    pub stand_ins: bool,
    /// The street trees' window and far forms take a crown core
    /// (`eo_props::eztree::crown_core`, eo-app `--tree-crowns`): an opaque leaf
    /// mass inside their cards, so a crown past 70 m reads full. Off (the
    /// default): the forms as before. `PropLibrary::key_with` hashes it only when on.
    pub tree_crowns: bool,
    /// (`--species-lod`, `eo_props::eztree::species_lod_enabled`) each street
    /// species' window and far forms are its own (the cook bakes every species
    /// at every ring); off, they are the export's silhouette 0 (street-ash) for
    /// every species, so every tree past 70 m and every tree's sun shadow (the
    /// cascades draw the window and far forms) was one tree. `key_with` hashes it
    /// only when on.
    pub species_lod: bool,
    pub bedding: bool,
    pub bed_edges: bool,
    pub cycle_verge: bool,
    pub bank_flowers: bool,
    pub polo_hedge: bool,
    pub verge_life: bool,
    pub turf_fibres: bool,
    pub park_birds: bool,
    /// The moored boats' bodies (`eo_props::boats`; eo-app `--no-boats` leaves them out):
    /// render models `BOAT_BASE + i`, the three levels from the body's three GLBs.
    pub boats: Option<&'a [eo_props::boats::Body]>,
    /// Close-interaction GLBs in the same body order. The three ordinary levels stay in place.
    pub boat_interiors: Option<&'a [eo_props::data::StreetProp]>,
    /// (`--luminaires`) the district lights' GLBs draw their lit glass with a
    /// material of its own (`P_LAMP_GLOW`). Off (the default): one material as
    /// before; `PropLibrary::key_with` hashes it only when on.
    pub luminaires: bool,
    /// (with `luminaires`; eo-app `--no-pole-lamps` leaves it out) the distribution poles' cobra
    /// arms draw their lit glass too: the arm's mount over the pole's foot (m), for the lens's
    /// height (the arm's own model starts at its mount). None (the default): the arm all one
    /// material as before; `PropLibrary::key_with` hashes it only when given.
    pub arm_lamp_m: Option<f32>,
    /// The SFMTA sign plates' Blender models (`eo_props::sign_models`; eo-app
    /// `--no-sign-models` leaves them out): render models `SIGN_MODEL_BASE + face`.
    /// None (the default): no such models; `PropLibrary::key_with` hashes them only when given.
    pub sign_models: Option<&'a eo_props::sign_models::SignModels>,
    /// The signal poles' Blender models (`eo_props::signal_poles`; eo-app `--no-signal-poles`
    /// leaves them out): render models `SIGNAL_POLE_BASE + Piece::model()`. None (the default): no such
    /// models; `PropLibrary::key_with` hashes them only when given.
    pub signal_poles: Option<&'a eo_props::signal_poles::SignalPoles>,
    /// The mast arms' Street Name signs (`eo_props::sign_atlas::arm_name_signs`; eo-app
    /// `--no-arm-name-signs` leaves them out): their cells drawn into the sign face atlas's free
    /// rows (big layer 1) and their faces appended to the plates' face list (after the
    /// inventory's). None (the default): the face atlas and list as before; the key hashes them
    /// only when given.
    pub name_signs: Option<&'a eo_props::sign_atlas::ArmNameSigns>,
    /// (with the signal poles; eo-app `--no-signal-luminaires` leaves them out) the street lights
    /// standing on a mast pole: render models `SIGNAL_LAMP_BASE + k` from the district lights'
    /// own meshes. Off (the default): none; `PropLibrary::key_with` hashes it only when on.
    pub pole_lamps: bool,
    /// (with the signal poles; eo-app `--no-arm-far` leaves it off) the rising arms drawn as far
    /// as the poles and the heads they carry (`SIGNAL_POLE_LOD`); off, to the hardware's
    /// `SIGNAL_HARDWARE_LOD` as before. `PropLibrary::key_with` hashes it only when on.
    pub rising_arm_far: bool,
    /// (eo-app `--arbor`) the arbor street trees (`arbor_models`): render models
    /// `ARBOR_BASE + slot`, the library's last meshes. None (the default): no such models, the
    /// library as before; `PropLibrary::key_with` hashes them only when given.
    pub arbor: Option<&'a eo_props::arbor::ArborLibrary>,
    /// (eo-app `--grown-trees`, with `arbor`) the pollarded London planes grown to the leaf
    /// (eo-props `arbor::hero3`), each drawn as its slot's close level to `arbor_hero::HERO_RANGE_M`
    /// (`arbor_hero`). None (the default): no close level, the library as before; the key hashes
    /// them only when given.
    pub heroes: Option<&'a [eo_props::arbor::hero3::HeroForm]>,
    /// (eo-app `--leaf-pbr`, with `arbor`) the arbor leaves' materials carry their optics and
    /// their alpha-tested parts draw in the leaf pipeline (props.rs, props_leaf_pbr.wgsl). Off
    /// (the default): the regular cut-out pipeline; the key hashes it only when on.
    pub leaf_pbr: bool,
    /// (eo-app `--tree-impostors`) the street trees (the ez species' and the arbor models) leave
    /// the camera where their mid level ends (`TREE_MID_END_M`; their models' `cast[2]`:
    /// props_cull.wgsl `ti:`), fading out over the band before it, where their impostors fade in
    /// (tree_impostors.rs); their sun casters keep their draw distance. Off (the default): no model
    /// carries one, the library as before; the key hashes it only when on.
    pub tree_impostors: bool,
    /// (eo-app `--switchback-streets`) universal trimmed boxwood border hedges, flowering
    /// hydrangeas, and hillside shrubs rooted on switchback terraces (`switchback_plants`).
    /// Off (the default): 0 meshes cooked and `PropLibrary::key_with` unchanged.
    pub switchback_plants: bool,
    /// (eo-app `--vlog-street-assets`) citywide SF street-vlog 4K hero props (`sf-vlog-props-v1`):
    /// Recology 3-bin cluster, Gamewell call box, JCDecaux kiosk, SF cafe parklet, AWSS hydrant,
    /// and Bigbelly solar bin duo. Off on default `medium` (0 extra meshes/BC7 layers, `.eopl` key unchanged).
    pub vlog_street_assets: bool,
    /// (eo-app `--street-props-4k`) Cycles-baked 4K PBR hero upgrades for the 10 highest-visibility
    /// recurring sidewalk furniture assets (`sf-street-props-4k-v1`). Off on default `medium`
    /// (exact `street-props-v2` parity, 0 extra BC7 VRAM, `.eopl` key unchanged).
    pub street_props_4k: bool,
}

/// The street trees' mid level's end (m, the props' 3D distance to the bounding sphere): their
/// far form from here, or (`--tree-impostors`) their impostor.
pub const TREE_MID_END_M: f32 = 200.0;

/// What `cook_extras` reports back to the library.
#[derive(Default)]
pub struct ExtraInfo {
    pub tree_species: Vec<String>,
    /// Per species: (height m, max half crown m) for the card-tree fallback.
    pub tree_dims: Vec<[f32; 2]>,
    /// Hero prop GLBs whose native 4K PBR maps are cooked to cached BC7 arrays under `SF_PHOTOREAL`.
    pub hero_pbr: Vec<HeroPbrAsset>,
    /// (`--grown-palms`) the grown palms' meshes, three levels a variant; empty without it.
    pub palms: Vec<[u32; 3]>,
}

pub(crate) struct Out<'a> {
    pub b: Builder,
    pub meshes: &'a mut Vec<GpuPropMesh>,
    pub v: &'a mut Vec<PropVertex>,
    pub i: &'a mut Vec<u32>,
    pub models: &'a mut Vec<GpuPropModel>,
    pub materials: &'a mut Vec<PropMaterial>,
    pub layers: &'a mut Vec<[Vec<u8>; 3]>,
    pub sources: &'a mut Vec<String>,
    pub missing: &'a mut Vec<String>,
}

impl Out<'_> {
    /// Close the builder's geometry as one mesh.
    fn finish(&mut self) -> u32 {
        self.b.bake_solid_prop_mesh(Some(self.materials));
        let b = &mut self.b;
        let base_vertex = self.v.len() as i32;
        self.v.append(&mut b.v);
        let first = self.i.len() as u32;
        let count = b.opaque.len() as u32;
        self.i.append(&mut b.opaque);
        let cut_first = self.i.len() as u32;
        let cut_count = b.cut.len() as u32;
        self.i.append(&mut b.cut);
        self.meshes.push(GpuPropMesh { first, count, cut_first, cut_count, base_vertex, ..Default::default() });
        self.meshes.len() as u32 - 1
    }

    /// The bounding sphere of meshes (box centre, farthest vertex).
    fn sphere(&self, meshes: &[u32]) -> ([f32; 3], f32) {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        let verts = |m: u32| {
            let g = self.meshes[m as usize];
            let ids: Vec<u32> = self.i[g.first as usize..(g.first + g.count) as usize].iter().chain(self.i[g.cut_first as usize..(g.cut_first + g.cut_count) as usize].iter()).copied().collect();
            ids.into_iter().map(move |k| (g.base_vertex + k as i32) as usize)
        };
        for &m in meshes {
            for k in verts(m) {
                let p = self.v[k].pos;
                for a in 0..3 {
                    mn[a] = mn[a].min(p[a]);
                    mx[a] = mx[a].max(p[a]);
                }
            }
        }
        if mn[0] > mx[0] {
            return ([0.0; 3], 0.5);
        }
        let c = [(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, (mn[2] + mx[2]) / 2.0];
        let mut r = 0.0f32;
        for &m in meshes {
            for k in verts(m) {
                let p = self.v[k].pos;
                r = r.max(((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt());
            }
        }
        (c, r.max(0.05))
    }

    /// (`--tree-impostors`) Model `id` leaves the camera at its mid level's end (`lod[1]`),
    /// its impostor's place (props_cull.wgsl `ti:`, `casts.z`); its sun casters keep its draw distance.
    pub(crate) fn camera_end(&mut self, id: u32) {
        self.models[id as usize].cast[2] = 1;
    }

    fn set(&mut self, id: u32, meshes: [u32; 3], lod: [f32; 4], cast: u32, pad: f32) {
        let (c, r) = self.sphere(&meshes);
        self.models[id as usize] = GpuPropModel { meshes: [meshes[0], meshes[1], meshes[2], NONE], lod, center: c, radius: r + pad, cast: [cast, 0, 0, 0] };
    }

    /// The highest point (model metres over its origin, the ground) of a model's levels.
    fn top(&self, meshes: &[u32]) -> f32 {
        let mut y = 0.0f32;
        for &m in meshes.iter().filter(|&&m| m != NONE) {
            let g = self.meshes[m as usize];
            for ids in [g.first..g.first + g.count, g.cut_first..g.cut_first + g.cut_count] {
                for k in &self.i[ids.start as usize..ids.end as usize] {
                    y = y.max(self.v[(g.base_vertex + *k as i32) as usize].pos[1]);
                }
            }
        }
        y
    }

    /// (G2, eo-app `--no-plant-cast-rule`) Marks every plant model for the plant cast rule
    /// (props_cull.wgsl `pr_plant_casts`): `cast[1]` takes [`CAST_PLANT`] (and [`CAST_EMERGENT`]
    /// for one standing in water) and `cast[3]` its drawn height (the f32's bits, metres: the top
    /// of its three levels). Run once the library's last model is set. It changes no cascade a
    /// model casts into by itself: with the rule off (props.rs `F_PLANT_CAST` clear) the cull
    /// reads `cast[0]` only, as before.
    pub(crate) fn plant_casters(&mut self) -> PlantCasterCount {
        let mut n = PlantCasterCount::default();
        for id in 0..self.models.len() as u32 {
            let flags = plant_cast_flags(id);
            let m = self.models[id as usize];
            if flags == 0 || m.meshes[..3].iter().all(|&k| k == NONE) {
                continue;
            }
            let top = self.top(&m.meshes[..3]);
            let model = &mut self.models[id as usize];
            model.cast[1] = flags;
            model.cast[3] = top.to_bits();
            n.plants += 1;
            if flags & CAST_EMERGENT != 0 {
                n.emergent += 1;
            } else if m.cast[0] == 0 {
                n.ruled += 1;
            }
        }
        self.sources.push(format!(
            "plant cast rule: {} plant models, {} of them casting by the rule alone, {} standing in water never (props_lib2.rs plant_casters)",
            n.plants, n.ruled, n.emergent
        ));
        n
    }
}

/// (G2) `GpuPropModel::cast[1]` bit: the model is a plant (props_cull.wgsl `PR_CAST_PLANT`).
pub const CAST_PLANT: u32 = 1;
/// (G2) `GpuPropModel::cast[1]` bit: a plant standing in shallow water (the bank's cattail and
/// rush, `vegetation_models::bank_cast`), which the plant cast rule never casts: its shadow
/// would fall on the water plane (props_cull.wgsl `PR_CAST_EMERGENT`).
pub const CAST_EMERGENT: u32 = 2;

/// What [`Out::plant_casters`] marked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlantCasterCount {
    /// Plant models (emergent ones included).
    pub plants: u32,
    /// Plants whose own table casts into no cascade: the rule's reach.
    pub ruled: u32,
    /// Plants standing in water.
    pub emergent: u32,
}

/// The plant cast rule's flags for render model `id` ([`CAST_PLANT`], [`CAST_EMERGENT`]; 0 for
/// anything that is not a plant): the street trees and palms, the ez-tree species, the
/// vegetation models but the rock blocks, the ground plants and bedding, the cut and worn turf,
/// the monkeyflower and the tea-tree hedge, the verge's plants, leaf litter, logs and root
/// flares (not its paper, cups, birds, benches, lamps and bollards), the switchback plants and
/// the arbor trees.
pub fn plant_cast_flags(id: u32) -> u32 {
    use vegetation_models as vm;
    let within = |base: u32, n: u32| id >= base && id < base + n;
    if within(vm::V_BANK, 4) {
        // [Cattail, Willow, Fern, Rush] (vegetation_models.rs `cook_with`)
        return match id - vm::V_BANK {
            0 | 3 => CAST_PLANT | CAST_EMERGENT,
            _ => CAST_PLANT,
        };
    }
    if within(VERGE_LIFE_BASE, CHAIN_LINK_BASE - VERGE_LIFE_BASE) {
        use eo_landmarks::park_verge_life::Form;
        let form = eo_landmarks::park_verge_life::FORMS[(id - VERGE_LIFE_BASE) as usize];
        let plant = form.is_plant() || matches!(form, Form::LeafLitter | Form::FallenLog | Form::MossyRoots);
        return if plant { CAST_PLANT } else { 0 };
    }
    let plant = id == Model::Tree as u32
        || id == Model::Palm as u32
        || within(TREE_BASE, MAX_TREE_SPECIES)
        || (within(vm::VEG_BASE, vm::COUNT) && !within(vm::V_ROCK, vm::V_ROCKS))
        || within(ground_plant_models::GROUND_PLANT_BASE, BEDDING_BASE + 3 - ground_plant_models::GROUND_PLANT_BASE)
        || id == CUT_TURF
        || within(MONKEYFLOWER_BASE, VERGE_LIFE_BASE - MONKEYFLOWER_BASE)
        || within(SWITCHBACK_PLANT_BASE, switchback_plants::COUNT)
        || within(arbor_models::ARBOR_BASE, arbor_models::ARBOR_MODELS)
        || grown_palm_at(id).is_some();
    if plant { CAST_PLANT } else { 0 }
}

/// The survey trees' model slots (0 with them off).
fn survey_count() -> u32 {
    if eo_props::survey_models::enabled() { eo_props::survey_models::model_count().map_or(0, |n| n as u32) } else { 0 }
}

/// (`--grown-palms`) The kind and variant of render model `id`; None off the switch or for any
/// other model.
pub fn grown_palm_at(id: u32) -> Option<(usize, u32)> {
    if !eo_props::palm_kinds::enabled() {
        return None;
    }
    let table = eo_props::palm_kinds::table();
    let i = id.checked_sub(SURVEY_BASE + survey_count()).filter(|&i| i < table.models())?;
    let kind = (0..table.kinds.len()).rfind(|&k| table.first(k) <= i)?;
    Some((kind, i - table.first(kind)))
}

/// (`--grown-palms`) The first of the grown palms' models in a library of `models` models: they
/// are its last (kind by kind, variant by variant, eo-props `palm_kinds::Table::first`).
pub fn grown_palm_base(models: usize) -> u32 {
    models as u32 - eo_props::palm_kinds::table().models()
}

/// (`--grown-palms`) Appends the grown palms' models after every other one (never under
/// `SURVEY_BASE`, so they are plants to the far pictures and trees to the ray passes).
pub(crate) fn append_grown_palms(out: &mut Out, palms: &[[u32; 3]]) {
    if palms.is_empty() {
        return;
    }
    let base = out.models.len().max(SURVEY_BASE as usize);
    out.models.resize(base + palms.len(), GpuPropModel { meshes: [NONE; 4], ..Default::default() });
    for (i, &meshes) in palms.iter().enumerate() {
        // (the sphere's pad: 0.8 as the trees', and 2 m for the weather wind's sway, which
        // props_cull.wgsl adds by model id for the older trees only)
        out.set((base + i) as u32, meshes, vegetation_models::grown_palm::LOD, 3, 2.8);
    }
}

/// (G2) The least drawn height (m) at which a plant casts into the near sun cascade, for that
/// cascade's texel `texel_m` (eo-look `Cascade::texel_world`, the look's `cascade_summary`) and the
/// sun's altitude: two texels over the height the cascade's own receiver bias hides. A point on
/// level ground reads the map from `normal_bias` up its normal, pulled `depth_bias_m` toward the
/// sun (look_light.wgsl `lk_cascade`), so an occluder lower than `nb + pull x sin(alt)` never
/// shades it, and a shadow narrower than two texels is under the map's sampling limit. Both
/// biases come from eo-look `recommend_bias`, the call that sets the cascade's own.
pub fn plant_cast_h0(texel_m: f64, sun_alt_deg: f64) -> f32 {
    let alt = sun_alt_deg.clamp(1.0, 89.0);
    let (nb, pull, _) = eo_look::shadow::recommend_bias(texel_m, 1.0, alt);
    (nb + pull * alt.to_radians().sin() + 2.0 * texel_m) as f32
}

// ---------------------------------------------------------------- colours and primitives (street-furniture.js)

fn lin(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub(crate) fn to_srgb8(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

/// `tint(geometry, hex, shade)`: the hex in linear, times shade, back to the vertex sRGB.
fn tone(hex: &str, shade: f32) -> [u8; 3] {
    let c = srgb_hex(hex);
    [to_srgb8(lin(c[0]) * shade), to_srgb8(lin(c[1]) * shade), to_srgb8(lin(c[2]) * shade)]
}

/// A linear colour (the overhead's `SIGN_COLOURS`) as vertex sRGB.
fn lin3(c: [f32; 3]) -> [u8; 3] {
    [to_srgb8(c[0]), to_srgb8(c[1]), to_srgb8(c[2])]
}

/// The JS `PALETTE` (street-furniture.js ~768) entries these kinds use.
fn pal(name: &str) -> &'static str {
    match name {
        "planterConcrete" => "#b9b3a4",
        "planterSoil" => "#4a3d30",
        "canopyB" => "#728255",
        "standpipeBrass" => "#9a7c3c",
        "standpipeBody" => "#8e3a30",
        "meterBoxGrey" => "#8d908c",
        "meterPole" => "#63676a",
        "signWhite" => "#eae6dc",
        "poleGrey" => "#7c8083",
        "signalHousing" => "#2f3336",
        "signalVisor" => "#23272a",
        "signFace" => "#efece4",
        "buttonYellow" => "#b8a33d",
        "cabinetShell" => "#9aa09c",
        "cabinetDoor" => "#8a908d",
        "cabinetTrim" => "#4d5254",
        "cabinetPlinth" => "#8f8b80",
        "plateSteel" => "#5e6266",
        "scaffoldTube" => "#9ea3a5",
        "scaffoldPlank" => "#8f7a55",
        "scaffoldTie" => "#c0392b",
        "barricadeOrange" => "#d3641f",
        "barricadeWhite" => "#e8e4dc",
        "barricadeLeg" => "#4c4f52",
        "coneOrange" => "#e0652a",
        "hoardingPly" => "#a98a5c",
        "hoardingPlyB" => "#9c7f54",
        "hoardingPost" => "#7b6446",
        _ => "#808080",
    }
}

/// `box(w, h, d, hex, x, y, z, shade)`: centred at (x, y, z).
fn bx(b: &mut Builder, m: u32, w: f32, h: f32, d: f32, hex: &str, x: f32, y: f32, z: f32, shade: f32) {
    b.cuboid([x - w / 2.0, y - h / 2.0, z - d / 2.0], [x + w / 2.0, y + h / 2.0, z + d / 2.0], tone(hex, shade), m);
}

/// A box rotated about its own centre (Z then X), then placed.
fn bx_rot(b: &mut Builder, m: u32, w: f32, h: f32, d: f32, col: [u8; 3], rz: f32, rx: f32, at: [f32; 3]) {
    let from = b.v.len();
    b.cuboid([-w / 2.0, -h / 2.0, -d / 2.0], [w / 2.0, h / 2.0, d / 2.0], col, m);
    let (sz, cz) = rz.sin_cos();
    let (sx, cx) = rx.sin_cos();
    for v in &mut b.v[from..] {
        let rot = |p: [f32; 3]| {
            let p = [p[0] * cz - p[1] * sz, p[0] * sz + p[1] * cz, p[2]];
            [p[0], p[1] * cx - p[2] * sx, p[1] * sx + p[2] * cx]
        };
        let p = rot(v.pos);
        v.pos = [p[0] + at[0], p[1] + at[1], p[2] + at[2]];
        let n = rot([v.normal[0] as f32, v.normal[1] as f32, v.normal[2] as f32]);
        v.normal = [n[0].round() as i8, n[1].round() as i8, n[2].round() as i8, 0];
    }
}

/// `cyl(rTop, rBottom, h, sides, hex, x, y, z, axis)`: centred at y; `axis` 'x' / 'z' lays it down.
#[allow(clippy::too_many_arguments)]
fn cyl(b: &mut Builder, m: u32, r_top: f32, r_bot: f32, h: f32, sides: u32, col: [u8; 3], at: [f32; 3], axis: Option<char>) {
    let from = b.v.len();
    b.cylinder([0.0; 3], -h / 2.0, h / 2.0, r_bot, r_top, sides, col, m, true);
    if b.v.len() > from {
        b.cylinder_cap([0.0, -h / 2.0, 0.0], r_bot, sides, col, m, false);
    }
    for v in &mut b.v[from..] {
        let [x, y, z] = v.pos;
        let [nx, ny, nz, w] = v.normal;
        match axis {
            // rotateX(PI/2): y -> z, z -> -y.
            Some('z') => {
                v.pos = [x, -z, y];
                v.normal = [nx, nz.saturating_neg(), ny, w];
            }
            // rotateZ(PI/2): x -> y, y -> -x.
            Some('x') => {
                v.pos = [-y, x, z];
                v.normal = [ny.saturating_neg(), nx, nz, w];
            }
            _ => {}
        }
        v.pos = [v.pos[0] + at[0], v.pos[1] + at[1], v.pos[2] + at[2]];
    }
}

/// Revolve the authored profile, measuring V along its length so even flat ledges get UV area.
fn lathe_surface(b: &mut Builder, m: u32, profile: &[[f32; 2]], sides: u32, col: [u8; 3], at: [f32; 3]) {
    use glam::Vec2;
    if profile.len() < 2 || sides < 3 {
        return;
    }
    // A sampled arc can give a tiny negative radius at its pole.
    let point = |i: usize| Vec2::new(profile[i][0].max(0.0), profile[i][1]);
    let delta = |i: usize| point(i + 1) - point(i);
    let bands = profile.len() - 1;
    let length: f32 = (0..bands).map(|i| delta(i).length()).sum();
    if length == 0.0 {
        return;
    }
    let rim = |b: &mut Builder, p: Vec2, tangent: Vec2, v: f32| {
        let base = b.v.len() as u32;
        for i in 0..=sides {
            let u = i as f32 / sides as f32;
            let angle = if i == sides { 0.0 } else { u * std::f32::consts::TAU };
            let (s, c) = angle.sin_cos();
            let pos = [at[0] + c * p.x, at[1] + p.y, at[2] + s * p.x];
            b.vert(pos, [c * tangent.y, -tangent.x, s * tangent.y], [u, v], col, m);
        }
        base
    };
    let mut shared = None;
    let mut distance = 0.0;
    for i in 0..bands {
        let (p, q) = (point(i), point(i + 1));
        let d = delta(i);
        let v0 = distance / length;
        distance += d.length();
        if p == q || (p.x == 0.0 && q.x == 0.0) {
            shared = None;
            continue;
        }
        let lo = shared.unwrap_or_else(|| rim(b, p, d, v0));
        // A duplicate point or a turn of at least 90 degrees marks a hard edge.
        let next = if i + 1 < bands { delta(i + 1) } else { Vec2::ZERO };
        let blend = q.x > 0.0 && d.dot(next) > 0.0;
        let tangent = if blend { d.normalize() + next.normalize() } else { d };
        let hi = rim(b, q, tangent, distance / length);
        shared = blend.then_some(hi);
        for j in 0..sides {
            if p.x > 0.0 {
                b.tri(false, lo + j, hi + j, lo + j + 1);
            }
            if q.x > 0.0 {
                b.tri(false, hi + j, hi + j + 1, lo + j + 1);
            }
        }
    }
}

/// `lathe(profile, sides, hex, x, y, z)`: [radius, height] pairs bottom up, about +Y.
fn lathe(b: &mut Builder, m: u32, profile: &[[f32; 2]], sides: u32, col: [u8; 3], at: [f32; 3]) {
    let sides = if crate::pbr_pipeline::edge_bevel() && sides >= 10 { (sides * 2).clamp(24, 40) } else { sides };
    if b.continuous_surfaces() {
        return lathe_surface(b, m, profile, sides, col, at);
    }
    let base = b.v.len() as u32;
    let rows = profile.len() as u32;
    for i in 0..=sides {
        let a = i as f32 / sides as f32 * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        for k in 0..rows as usize {
            let [r, y] = profile[k];
            // Profile normal from the neighbouring points (outward).
            let (p0, p1) = (profile[k.saturating_sub(1)], profile[(k + 1).min(profile.len() - 1)]);
            let (dr, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
            let (nr, ny) = (dy, -dr);
            b.vert([at[0] + c * r.max(0.0005), at[1] + y, at[2] + s * r.max(0.0005)], [c * nr, ny, s * nr], [0.0, 0.0], col, m);
        }
    }
    for i in 0..sides {
        for k in 0..rows - 1 {
            let a = base + i * rows + k;
            let bb = base + (i + 1) * rows + k;
            b.tri(false, a, bb, a + 1);
            b.tri(false, a + 1, bb, bb + 1);
        }
    }
}

/// `ring(radius, tube, sides, hex, x, y, z, axis)`: a torus, flat unless laid along 'z' (facing Z) or 'x'.
fn torus(b: &mut Builder, m: u32, radius: f32, tube: f32, sides: u32, section: u32, col: [u8; 3], at: [f32; 3], axis: Option<char>) {
    let bevel_on = crate::pbr_pipeline::edge_bevel();
    let (sides, section) = if bevel_on { ((sides * 2).clamp(24, 36), section.max(10)) } else { (sides, section) };
    let circ = std::f32::consts::TAU * radius.max(0.01);
    let tube_circ = std::f32::consts::TAU * tube.max(0.005);
    let direct_uv = bevel_on && circ <= 1.0 && tube_circ <= 1.0;
    let base = b.v.len() as u32;
    for i in 0..=sides {
        let u = i as f32 / sides as f32 * std::f32::consts::TAU;
        for j in 0..=section {
            let w = j as f32 / section as f32 * std::f32::consts::TAU;
            // Three's torus lies in XY, facing Z.
            let (cu, su, cw, sw) = (u.cos(), u.sin(), w.cos(), w.sin());
            let p = [(radius + tube * cw) * cu, (radius + tube * cw) * su, tube * sw];
            let n = [cw * cu, cw * su, sw];
            let (p, n) = match axis {
                Some('z') => (p, n),
                Some('x') => ([p[2], p[1], -p[0]], [n[2], n[1], -n[0]]),
                _ => ([p[0], -p[2], p[1]], [n[0], -n[2], n[1]]),
            };
            let uv = if direct_uv { [i as f32 / sides as f32 * circ, j as f32 / section as f32 * tube_circ] } else { [0.0, 0.0] };
            b.vert([p[0] + at[0], p[1] + at[1], p[2] + at[2]], n, uv, col, m);
        }
    }
    let row = section + 1;
    for i in 0..sides {
        for j in 0..section {
            let a = base + i * row + j;
            let c = base + (i + 1) * row + j;
            b.tri(false, a, c, a + 1);
            b.tri(false, a + 1, c, c + 1);
        }
    }
}

/// `tube(points, radius, sides, hex)`: a straight round member per pair of points.
fn tube(b: &mut Builder, m: u32, a: [f32; 3], c: [f32; 3], r: f32, sides: u32, col: [u8; 3]) {
    let d = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
    let dir = glam::Vec3::new(d[0], d[1], d[2]) / len;
    let q = glam::Quat::from_rotation_arc(glam::Vec3::Y, dir);
    let from = b.v.len();
    b.cylinder([0.0; 3], 0.0, len, r, r, sides, col, m, true);
    for v in &mut b.v[from..] {
        let p = q * glam::Vec3::from(v.pos) + glam::Vec3::from(a);
        v.pos = p.to_array();
        let n = q * glam::Vec3::new(v.normal[0] as f32, v.normal[1] as f32, v.normal[2] as f32);
        v.normal = [n.x.round() as i8, n.y.round() as i8, n.z.round() as i8, 0];
    }
}

/// `planterShrub`: three faceted lumps (an icosahedron, detail 1 approximated by a 2-ring sphere).
fn shrub(b: &mut Builder, m: u32, radius: f32, hex: &str) {
    for (i, (x, y, z, r, shade)) in [(-0.16f32, 0.84f32, 0.04f32, radius * 0.95, 1.0f32), (0.17, 0.82, -0.05, radius * 0.85, 0.9), (0.0, 0.97, 0.06, radius * 0.8, 1.12)].into_iter().enumerate() {
        let col = tone(hex, 1.05 * shade);
        let base = b.v.len() as u32;
        let (rings, segs) = (4u32, 7u32);
        let rot = 0.7 + i as f32 * 1.3;
        for k in 0..=rings {
            let phi = k as f32 / rings as f32 * std::f32::consts::PI;
            for j in 0..=segs {
                let th = j as f32 / segs as f32 * std::f32::consts::TAU + rot;
                let n = [phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin()];
                b.vert([x + n[0] * r * 1.15, y + n[1] * r * 0.85, z + n[2] * r], n, [0.0, 0.0], col, m);
            }
        }
        for k in 0..rings {
            for j in 0..segs {
                let a = base + k * (segs + 1) + j;
                let c = a + segs + 1;
                b.tri(false, a, a + 1, c);
                b.tri(false, a + 1, c + 1, c);
            }
        }
    }
}

// ---------------------------------------------------------------- GLB reductions

/// Vertex clustering on a `cell`-metre grid (also split by a coarse UV cell so
/// seams keep their charts): a cheap, deterministic reduction of a GLB mesh.
fn cluster(g: &Glb, cell: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    use std::collections::HashMap;
    let mut key_of: HashMap<(i32, i32, i32, i16, i16), u32> = HashMap::new();
    let mut acc: Vec<([f32; 3], [f32; 3], [f32; 2], f32)> = vec![];
    let mut remap = vec![0u32; g.positions.len()];
    for (k, p) in g.positions.iter().enumerate() {
        let uv = g.uvs[k];
        let key = ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32, (p[2] / cell).floor() as i32, (uv[0] * 4.0).floor() as i16, (uv[1] * 4.0).floor() as i16);
        let id = *key_of.entry(key).or_insert_with(|| {
            acc.push(([0.0; 3], [0.0; 3], [0.0; 2], 0.0));
            acc.len() as u32 - 1
        });
        let a = &mut acc[id as usize];
        for c in 0..3 {
            a.0[c] += p[c];
            a.1[c] += g.normals[k][c];
        }
        a.2[0] += uv[0];
        a.2[1] += uv[1];
        a.3 += 1.0;
        remap[k] = id;
    }
    let pos: Vec<[f32; 3]> = acc.iter().map(|a| [a.0[0] / a.3, a.0[1] / a.3, a.0[2] / a.3]).collect();
    let nrm: Vec<[f32; 3]> = acc.iter().map(|a| a.1).collect();
    let uvs: Vec<[f32; 2]> = acc.iter().map(|a| [a.2[0] / a.3, a.2[1] / a.3]).collect();
    let mut seen = std::collections::HashSet::new();
    let mut idx = vec![];
    for t in g.indices.chunks_exact(3) {
        let (a, b, c) = (remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]);
        if a == b || b == c || a == c {
            continue;
        }
        let mut s = [a, b, c];
        s.sort_unstable();
        if seen.insert(s) {
            idx.extend_from_slice(&[a, b, c]);
        }
    }
    (pos, nrm, uvs, idx)
}

/// (`--luminaires`) `add_mesh` with the glow primitives' vertices on `mg`, their
/// colour carrying the glass's shading `params` ([kind, area, height, share];
/// props_draw.wgsl `pr_lamp_glass`): r area / 0.5 m^2, g height / 10 m, b share,
/// a 64 a lantern, 128 a lens (every other vertex's alpha is 255).
fn add_mesh_glow(b: &mut Builder, m: u32, mg: u32, g: &crate::props_lib::Glb, params: [f32; 4]) {
    let base = b.v.len() as u32;
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let colour = [q(params[1] / 0.5), q(params[2] / 10.0), q(params[3]), if params[0] > 1.5 { 128 } else { 64 }];
    for k in 0..g.positions.len() {
        let lit = g.glow.iter().any(|&(f, n)| (k as u32) >= f && (k as u32) < f + n);
        let i = b.vert(g.positions[k], g.normals[k], g.uvs[k], [255, 255, 255], if lit { mg } else { m });
        if lit {
            b.v[i as usize].color = colour;
        }
    }
    for t in g.indices.chunks_exact(3) {
        b.tri(false, base + t[0], base + t[1], base + t[2]);
    }
}

/// Vertex clustering preserving per-vertex material IDs (`vmat`) so semantic surface tags
/// survive LOD1/LOD2 reduction without merging distinct surface classes (e.g. fabric vs wood).
fn cluster_with_mats(g: &Glb, cell: f32, vmat: &[u32]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>, Vec<u32>) {
    use std::collections::HashMap;
    let mut key_of: HashMap<(i32, i32, i32, i16, i16, u32), u32> = HashMap::new();
    let mut acc: Vec<([f32; 3], [f32; 3], [f32; 2], f32, u32)> = vec![];
    let mut remap = vec![0u32; g.positions.len()];
    for (k, p) in g.positions.iter().enumerate() {
        let uv = g.uvs[k];
        let mat = vmat[k];
        let key = ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32, (p[2] / cell).floor() as i32, (uv[0] * 4.0).floor() as i16, (uv[1] * 4.0).floor() as i16, mat);
        let id = *key_of.entry(key).or_insert_with(|| {
            acc.push(([0.0; 3], [0.0; 3], [0.0; 2], 0.0, mat));
            acc.len() as u32 - 1
        });
        let a = &mut acc[id as usize];
        for c in 0..3 {
            a.0[c] += p[c];
            a.1[c] += g.normals[k][c];
        }
        a.2[0] += uv[0];
        a.2[1] += uv[1];
        a.3 += 1.0;
        remap[k] = id;
    }
    let pos: Vec<[f32; 3]> = acc.iter().map(|a| [a.0[0] / a.3, a.0[1] / a.3, a.0[2] / a.3]).collect();
    let nrm: Vec<[f32; 3]> = acc.iter().map(|a| a.1).collect();
    let uvs: Vec<[f32; 2]> = acc.iter().map(|a| [a.2[0] / a.3, a.2[1] / a.3]).collect();
    let mats: Vec<u32> = acc.iter().map(|a| a.4).collect();
    let mut seen = std::collections::HashSet::new();
    let mut idx = vec![];
    for t in g.indices.chunks_exact(3) {
        let (a, b, c) = (remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]);
        if a == b || b == c || a == c {
            continue;
        }
        let mut s = [a, b, c];
        s.sort_unstable();
        if seen.insert(s) {
            idx.extend_from_slice(&[a, b, c]);
        }
    }
    (pos, nrm, uvs, mats, idx)
}

fn add_mesh_multi(b: &mut Builder, pos: &[[f32; 3]], nrm: &[[f32; 3]], uvs: &[[f32; 2]], mats: &[u32], idx: &[u32]) {
    let base = b.v.len() as u32;
    for k in 0..pos.len() {
        b.vert(pos[k], nrm[k], uvs[k], [255, 255, 255], mats[k]);
    }
    for t in idx.chunks_exact(3) {
        b.tri(false, base + t[0], base + t[1], base + t[2]);
    }
}

/// Multi-material GLB mesh builder (0 extra mesh slots, 0 extra vertex bytes): assigns each
/// vertex its per-primitive semantic material ID while preserving `--luminaires` glow encoding
/// on `g.glow` vertices when `glow_params` is `Some`.
fn add_mesh_glow_multi(b: &mut Builder, g: &crate::props_lib::Glb, vmat: &[u32], glow_params: Option<[f32; 4]>) {
    let base = b.v.len() as u32;
    let glow_col = glow_params.map(|params| {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [q(params[1] / 0.5), q(params[2] / 10.0), q(params[3]), if params[0] > 1.5 { 128 } else { 64 }]
    });
    for k in 0..g.positions.len() {
        let i = b.vert(g.positions[k], g.normals[k], g.uvs[k], [255, 255, 255], vmat[k]);
        if let Some(colour) = glow_col {
            if g.glow.iter().any(|&(f, n)| (k as u32) >= f && (k as u32) < f + n) {
                b.v[i as usize].color = colour;
            }
        }
    }
    for t in g.indices.chunks_exact(3) {
        b.tri(false, base + t[0], base + t[1], base + t[2]);
    }
}

fn add_mesh(b: &mut Builder, m: u32, pos: &[[f32; 3]], nrm: &[[f32; 3]], uvs: &[[f32; 2]], idx: &[u32]) {
    let base = b.v.len() as u32;
    for k in 0..pos.len() {
        b.vert(pos[k], nrm[k], uvs[k], [255, 255, 255], m);
    }
    for t in idx.chunks_exact(3) {
        b.tri(false, base + t[0], base + t[1], base + t[2]);
    }
}

/// The JS load-time repaints (`whitenHydrantPaint`, `charcoalPayStationPaint`) on an RGB albedo.
fn repaint(kind: &str, rgb: &mut [u8]) {
    let n = rgb.len() / 3;
    if n == 0 {
        return;
    }
    let mean = rgb.chunks_exact(3).map(|c| (c[0] as f64 + c[1] as f64 + c[2] as f64) / 3.0).sum::<f64>() / n as f64;
    let mean = if mean > 0.0 { mean } else { 1.0 };
    for c in rgb.chunks_exact_mut(3) {
        let (r, g, b) = (c[0] as f64, c[1] as f64, c[2] as f64);
        let l = (r + g + b) / 3.0;
        match kind {
            "hydrant" => {
                let v = (0.86 + (l - mean) / 255.0 * 1.6).clamp(0.35, 1.0);
                c[0] = (236.0 * v).round() as u8;
                c[1] = (235.0 * v).round() as u8;
                c[2] = (228.0 * v).round() as u8;
            }
            "payStation" => {
                if b > r + 18.0 && b > g + 6.0 {
                    continue;
                }
                let t = if l < 70.0 {
                    14.0 + (l / 70.0) * 12.0
                } else if l > mean + 45.0 {
                    88.0 + ((l - mean - 45.0) * 0.6).min(40.0)
                } else {
                    52.0 + ((l - 70.0) / (mean + 45.0 - 70.0).max(1.0)) * 14.0
                };
                c[0] = (t * 0.94).round() as u8;
                c[1] = t.round() as u8;
                c[2] = (t * 1.07).round().min(255.0) as u8;
            }
            _ => return,
        }
    }
}

/// `standPayStationUpright`: the JS stretch about the base.
const PAY_STATION_STRETCH: [f32; 3] = [0.45, 1.15, 0.7];

fn load_glb(out: &mut Out, repo: &std::path::Path, js: &JsProps, name: &str) -> Option<(Glb, i32)> {
    let prop = js.street_prop(name).ok()?;
    match read_glb(repo, prop) {
        Ok(mut g) => {
            // (a v2 file's colours are as authored: no load-time repaint)
            let v2 = eo_props::props_v2::active().is_some_and(|v| v.is_v2(prop));
            if let Some((_, _, rgb)) = g.maps[0].as_mut().filter(|_| !v2) {
                repaint(name, rgb);
            }
            if name == "payStation" {
                let base = g.positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
                for p in &mut g.positions {
                    *p = [p[0] * PAY_STATION_STRETCH[0], (p[1] - base) * PAY_STATION_STRETCH[1] + base, p[2] * PAY_STATION_STRETCH[2]];
                }
                for n in &mut g.normals {
                    let v = glam::Vec3::new(n[0] / PAY_STATION_STRETCH[0], n[1] / PAY_STATION_STRETCH[1], n[2] / PAY_STATION_STRETCH[2]).normalize_or_zero();
                    *n = v.to_array();
                }
            }
            let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
            let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
            let white = flat_layer([255; 4], ALBEDO_RES);
            let map = |k: usize, res: u32, d: &Vec<u8>| match &g.maps[k] {
                Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                None => d.clone(),
            };
            let layer = [map(0, ALBEDO_RES, &white), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)];
            out.layers.push(layer);
            out.sources.push(format!("{name}: {} (sha256 {})", prop.path, &prop.sha256[..12]));
            Some((g, out.layers.len() as i32 - 1))
        }
        Err(e) => {
            out.missing.push(format!("{name}: {} ({e:#})", prop.path));
            None
        }
    }
}

/// Grounded cast-iron bolted anchor-base flange collar + 4 hex anchor bolts added at cook
/// time to district streetlamp poles (`lampCobra-v2`, `lampBanner-v2`) around their `r = 0.185 m`
/// base cover so poles visibly fasten onto concrete sidewalk slabs (`y <= 0.05 m`, wholly below
/// `SIGNAL_LAMP_CUT_M = 0.385 m` so mast-mounted signal pole lamps exclude it cleanly).
fn add_lamp_base_flange(b: &mut Builder, m_iron: u32) {
    let flange_col = tone("#4d5256", 1.0);
    let bolt_col = tone("#676d71", 1.0);
    // 12-sided beveled cast-iron flange collar (`72` triangles), seated 8 mm into the concrete slab.
    let profile: [[f32; 2]; 4] = [
        [0.224, -0.008],
        [0.224, 0.022],
        [0.214, 0.030],
        [0.182, 0.038],
    ];
    lathe(b, m_iron, &profile, 12, flange_col, [0.0, 0.0, 0.0]);
    // 4 subtle hex anchor bolts/nuts around the flange bolt circle (`r = 0.203 m`, `64` triangles total).
    let bolt_r = 0.203f32;
    for k in 0..4 {
        let a = std::f32::consts::FRAC_PI_4 + k as f32 * std::f32::consts::FRAC_PI_2;
        let (bx, bz) = (a.cos() * bolt_r, a.sin() * bolt_r);
        b.cylinder([bx, 0.0, bz], 0.026, 0.048, 0.013, 0.012, 6, bolt_col, m_iron, true);
    }
}

/// A GLB kind: level 0 the GLB, levels 1 and 2 clustered at 1/24 and 1/9 of its diagonal.
/// `glow`: draw its lit glass, its model's origin this far over the ground its lamp lights (m).
fn glb_model(out: &mut Out, repo: &std::path::Path, js: &JsProps, name: &str, id: u32, lod: [f32; 4], cast: u32, glow: Option<f32>, m_flange: Option<u32>) -> bool {
    let Some((g, layer)) = load_glb(out, repo, js, name) else { return false };
    let glow_params = glow.and_then(|base| {
        let sockets = crate::props_lib::luminaire_sockets(&crate::props_lib::glow_parts(&g));
        sockets.first().map(|(_, [kind, area, height, share])| [*kind, *area, *height + base, *share])
    });
    let all_tags = crate::pbr_pipeline::tag_materials() || crate::surface_optics::enhanced();
    let has_part_tags = g.parts.iter().any(|(pn, _, _)| {
        let tag = surface_tag_for_material(pn);
        (all_tags && (tag != SURFACE_TAG_GENERIC || wear_tier_for_material(pn) != 0))
            || (crate::surface_optics::enabled() && matches!(tag,
                crate::props_lib::SURFACE_TAG_MIRROR | crate::props_lib::SURFACE_TAG_EMISSIVE_GLASS | crate::props_lib::SURFACE_TAG_GLASS_BLOCK))
    });
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &g.positions {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt();
    let v2 = js.street_prop(name).ok().is_some_and(|p| eo_props::props_v2::active().is_some_and(|v| v.is_v2(p)));

    if has_part_tags {
        let mut mat_cache: std::collections::HashMap<(u32, u32, bool), u32> = std::collections::HashMap::new();
        let mut mat_for = |tag: u32, wear: u32, is_glow: bool| -> u32 {
            *mat_cache.entry((tag, wear, is_glow)).or_insert_with(|| {
                let k = glb_mat(out.materials, layer, g.pom_m);
                let mat = &mut out.materials[k as usize];
                mat.flags |= surface_tag_flags(tag);
                mat.rough_flatten = wear as f32;
                if is_glow {
                    if let Some(params) = glow_params {
                        mat.flags |= crate::props_lib::P_LAMP_GLOW;
                        mat.emissive = params;
                    }
                }
                k
            })
        };
        let fallback_mat = mat_for(SURFACE_TAG_GENERIC, 0, false);
        let mut vmat = vec![fallback_mat; g.positions.len()];
        for (pn, first, count) in &g.parts {
            let tag = surface_tag_for_material(pn);
            let wear = wear_tier_for_material(pn);
            let end = (*first + *count).min(g.positions.len() as u32);
            for k in *first..end {
                let is_glow = glow_params.is_some() && g.glow.iter().any(|&(gf, gn)| k >= gf && k < gf + gn);
                vmat[k as usize] = mat_for(tag, wear, is_glow);
            }
        }
        add_mesh_glow_multi(&mut out.b, &g, &vmat, glow_params);
        if let Some(mf) = m_flange {
            add_lamp_base_flange(&mut out.b, mf);
        }
        let m0 = out.finish();
        let m1 = if v2 {
            m0
        } else {
            let (p1, n1, u1, vm1, i1) = cluster_with_mats(&g, diag / 24.0, &vmat);
            add_mesh_multi(&mut out.b, &p1, &n1, &u1, &vm1, &i1);
            out.finish()
        };
        let m2 = if v2 && g.indices.len() / 3 <= V2_FAR_FULL_TRIANGLES {
            m0
        } else {
            let (p2, n2, u2, vm2, i2) = cluster_with_mats(&g, diag / 9.0, &vmat);
            add_mesh_multi(&mut out.b, &p2, &n2, &u2, &vm2, &i2);
            out.finish()
        };
        out.set(id, [m0, m1, m2], lod, cast, 0.0);
        return true;
    }

    let m = glb_mat(out.materials, layer, g.pom_m);
    // (`--luminaires`) a district light's lit glass on a material of its own: the GLB's
    // maps, `P_LAMP_GLOW`, and its glass's shading (`luminaire_sockets`; one part's,
    // the parts of a post being alike) in `emissive`.
    let m_glow = glow_params.map(|params| {
        let k = glb_mat(out.materials, layer, g.pom_m);
        let mat = &mut out.materials[k as usize];
        mat.flags |= crate::props_lib::P_LAMP_GLOW;
        mat.emissive = params;
        k
    });
    match m_glow.zip(glow_params) {
        Some((mg, params)) => add_mesh_glow(&mut out.b, m, mg, &g, params),
        None => add_mesh(&mut out.b, m, &g.positions, &g.normals, &g.uvs, &g.indices),
    }
    if let Some(mf) = m_flange {
        add_lamp_base_flange(&mut out.b, mf);
    }
    let m0 = out.finish();
    // A v2 file (eo_props::props_v2) is built to the v1 slot's budget and keeps its thin
    // members (lamp arms, crossarms) that clustering erases: level 1 is the file itself, and
    // level 2 as well for a light file (the cobra and banner lamps' arms past 75 m).
    let m1 = if v2 {
        m0
    } else {
        let (p1, n1, u1, i1) = cluster(&g, diag / 24.0);
        add_mesh(&mut out.b, m, &p1, &n1, &u1, &i1);
        out.finish()
    };
    let m2 = if v2 && g.indices.len() / 3 <= V2_FAR_FULL_TRIANGLES {
        m0
    } else {
        let (p2, n2, u2, i2) = cluster(&g, diag / 9.0);
        add_mesh(&mut out.b, m, &p2, &n2, &u2, &i2);
        out.finish()
    };
    out.set(id, [m0, m1, m2], lod, cast, 0.0);
    true
}

/// The JS near ring (`STREET_FURNITURE_RINGS[0].radius`, m): the walk's kinds, the
/// district lights among them, are drawn to it (sky_fx.wgsl, `--luminaires`: a lamp's
/// sprite takes its core back as its fixture's lit glass stops being drawn).
pub const NEAR_RING_M: f32 = 120.0;

/// A v2 file up to this many triangles is its own far level (no clustering).
const V2_FAR_FULL_TRIANGLES: usize = 2000;

/// `streamedFurnitureCascades`: under 1.2 m the near cascade only, under 4 m the near two, else all.
fn cascades_for(height: f32) -> u32 {
    if height < 1.2 {
        1
    } else if height < 4.0 {
        2
    } else {
        3
    }
}

// ---------------------------------------------------------------- the cook

/// Add every props2 model to the library. `big`: the big texture array's
/// layers (0 the vegetation atlas, 1 the sign faces, 2 the printed faces).
pub(crate) fn cook_extras(out: &mut Out, repo: &std::path::Path, js: &JsProps, x: &LibExtras, m_bark: u32, m_leaf: u32, alpha_test: f32) -> ExtraInfo {
    let mut info = ExtraInfo::default();
    // `alpha_test`: the leaf texels a crown core takes its colour from (`--tree-crowns`).
    // Plain response materials (base colour is the vertex colour).
    let white = [255u8; 3];
    let m_paint = push_mat(out.materials, white, 0.62, 0.1, 0, 0);
    let m_metal = push_mat(out.materials, white, 0.45, 0.6, 0, 0);
    let m_matte = push_mat(out.materials, white, 0.85, 0.0, 0, 0);

    // --- furniture kinds with a GLB (STREET_FURNITURE_KINDS heights decide the cascades).
    // (kind, model, LOD edges [0->1, 1->2, unused, cut-off], kind height m)
    let near = NEAR_RING_M;
    let glbs: [(&str, Model, [f32; 4], f32); 18] = [
        ("hydrant", Model::Hydrant, [16.0, 45.0, 0.0, near], 0.8),
        ("parkingMeter", Model::ParkingMeter, [16.0, 45.0, 0.0, near], 1.3),
        ("payStation", Model::PayStation, [16.0, 45.0, 0.0, near], 1.5),
        ("signPole", Model::SignPole, [22.0, 60.0, 0.0, near], 2.6),
        ("bollard", Model::Bollard, [14.0, 40.0, 0.0, near], 0.9),
        ("wasteBin", Model::WasteBin, [16.0, 45.0, 0.0, near], 1.0),
        ("bikeRack", Model::BikeRack, [16.0, 45.0, 0.0, near], 0.9),
        ("newsBox", Model::NewsBox, [16.0, 45.0, 0.0, near], 1.2),
        ("mailbox", Model::Mailbox, [16.0, 45.0, 0.0, near], 1.2),
        ("lampHistoric", Model::LampHistoric, [30.0, 75.0, 0.0, near], 7.62),
        ("lampBanner", Model::LampBanner, [30.0, 75.0, 0.0, near], 7.62),
        ("lampCobra", Model::LampCobra, [30.0, 75.0, 0.0, near], 7.62),
        ("bench", Model::Bench, [18.0, 50.0, 0.0, near], 0.9),
        ("transitShelter", Model::TransitShelter, [30.0, 90.0, 0.0, 260.0], 2.6),
        ("busStopFlag", Model::BusStopFlag, [22.0, 70.0, 0.0, 260.0], 2.9),
        ("cafeSet", Model::CafeSet, [16.0, 45.0, 0.0, near], 0.9),
        ("sandwichBoard", Model::SandwichBoard, [14.0, 40.0, 0.0, near], 1.0),
        ("utilityBox", Model::UtilityBox, [16.0, 45.0, 0.0, near], 1.12),
    ];
    // A kind whose GLB is absent takes its procedural stand-in with `x.stand_ins` (the
    // materials and the context are made on the first one, so a checkout with every GLB
    // is unchanged); else the procedural kind of furniture_models.rs (`--no-furniture-models`:
    // none); without either, the grey proxy box as before them.
    let mut stand: Option<(PMats, StandInCtx)> = None;
    // the procedural kinds' materials and sizes (furniture_models.rs), only when they draw.
    let procedural = if furniture_models::enabled() {
        match furniture_models::Sizes::load(repo) {
            Ok(s) => Some((furniture_models::Mats::new(out.materials, m_paint, m_metal, m_matte), s)),
            Err(e) => {
                out.missing.push(format!("furniture models: sizes not read ({e:#}); boxes drawn"));
                None
            }
        }
    } else {
        None
    };
    let props_4k = x.street_props_4k.then(|| eo_assets::street_props_4k::try_load(repo)).flatten();
    let flat_n_4k = flat_layer([128, 128, 255, 255], AUX_RES);
    let flat_orm_4k = flat_layer([255, 255, 0, 255], AUX_RES);
    let white_4k = flat_layer([255; 4], ALBEDO_RES);
    for (name, model, lod, h) in glbs {
        let glow = x.luminaires && matches!(model, Model::LampCobra | Model::LampBanner | Model::LampHistoric);
        let flange = matches!(model, Model::LampCobra | Model::LampBanner).then_some(m_metal);
        if let Some(entry) = props_4k.and_then(|m| m.get(name)) {
            let prop = eo_props::data::StreetProp {
                path: entry.path.clone(),
                sha256: entry.sha256.clone(),
                bytes: entry.bytes,
                triangles: Some(entry.triangles),
                dimensions_m: Some(entry.dimensions_m.to_vec()),
            };
            if let Ok(g) = read_glb(repo, &prop) {
                let map = |k: usize, res: u32, d: &Vec<u8>| match &g.maps[k] {
                    Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                    None => d.clone(),
                };
                out.layers.push([map(0, ALBEDO_RES, &white_4k), map(1, AUX_RES, &flat_n_4k), map(2, AUX_RES, &flat_orm_4k)]);
                out.sources.push(format!("{name}-4k: {} (sha256 {})", entry.path, &entry.sha256[..12]));
                let layer = out.layers.len() as i32 - 1;
                info.hero_pbr.push(HeroPbrAsset {
                    label: format!("{name}-4k"),
                    path: entry.path.clone(),
                    sha256: entry.sha256.clone(),
                    bytes: entry.bytes,
                });
                let hero_param = info.hero_pbr.len() as f32;
                let glow_4k = glow || (x.luminaires && matches!(model, Model::TransitShelter));
                let sockets = if glow_4k { crate::props_lib::luminaire_sockets(&crate::props_lib::glow_parts(&g)) } else { vec![] };
                let glow_params = sockets.first().map(|(_, params)| *params);
                let mut mat_cache: std::collections::HashMap<(u32, bool), u32> = std::collections::HashMap::new();
                let mut mat_for = |tag: u32, is_glow: bool| -> u32 {
                    *mat_cache.entry((tag, is_glow)).or_insert_with(|| {
                        let k = glb_mat(out.materials, layer, g.pom_m);
                        let mat = &mut out.materials[k as usize];
                        mat.params[3] = hero_param;
                        mat.flags |= surface_tag_flags(tag);
                        if is_glow {
                            if let Some(params) = glow_params {
                                mat.flags |= crate::props_lib::P_LAMP_GLOW;
                                mat.emissive = params;
                            }
                        }
                        k
                    })
                };
                let fallback_mat = mat_for(SURFACE_TAG_GENERIC, false);
                let mut vmat = vec![fallback_mat; g.positions.len()];
                for (pname, first, count) in &g.parts {
                    let tag = surface_tag_for_material(pname);
                    let end = (*first + *count).min(g.positions.len() as u32);
                    for k in *first..end {
                        let is_glow = glow_params.is_some() && g.glow.iter().any(|&(gf, gn)| k >= gf && k < gf + gn);
                        vmat[k as usize] = mat_for(tag, is_glow);
                    }
                }
                let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
                for p in &g.positions {
                    for a in 0..3 {
                        mn[a] = mn[a].min(p[a]);
                        mx[a] = mx[a].max(p[a]);
                    }
                }
                let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt().max(0.1);
                add_mesh_glow_multi(&mut out.b, &g, &vmat, glow_params);
                let m0 = out.finish();
                // Keep crisp full m0 beveled geometry & baked 4K UVs through LOD1; cluster at LOD2.
                let m1 = m0;
                let (p2, n2, u2, vm2, i2) = cluster_with_mats(&g, diag / 11.0, &vmat);
                add_mesh_multi(&mut out.b, &p2, &n2, &u2, &vm2, &i2);
                let m2 = out.finish();
                out.set(model as u32, [m0, m1, m2], lod, cascades_for(h), 0.0);
                continue;
            }
        }
        if !glb_model(out, repo, js, name, model as u32, lod, cascades_for(h), glow.then_some(0.0), flange) {
            let drawn = x.stand_ins && {
                let (pm, cx) = stand_kit(&mut stand, out, js, x, [m_paint, m_metal, m_matte]);
                stand_in(out, &pm, &cx, name, model as u32, lod, cascades_for(h))
            };
            if drawn {
                continue;
            }
            if let Some((mats, sizes)) = &procedural {
                if furniture_models::build(out, name, model as u32, lod, cascades_for(h), mats, sizes) {
                    // the report names what stands in for the missing file.
                    if let Some(m) = out.missing.iter_mut().rev().find(|m| m.starts_with(&format!("{name}: "))) {
                        m.push_str("; drawn in code instead (props_lib2/furniture_models.rs)");
                    }
                    continue;
                }
            }
            // A proxy at the kind's height (the JS keeps its procedural mesh).
            bx(&mut out.b, m_paint, 0.3, h, 0.3, "#6d6f6d", 0.0, h / 2.0, 0.0, 1.0);
            let k = out.finish();
            out.set(model as u32, [k, k, k], [near, near, 0.0, near], cascades_for(h), 0.0);
        }
    }
    // Grant Avenue Chinatown streetlight: default keeps procedural `grant_lamp`; when
    // `--tag-materials` or `--photoreal` is active, upgrades below via the 4K hero GLB path.
    let grant_uses_hero = eo_props::overhead::chinatown()
        && (crate::pbr_pipeline::tag_materials() || crate::look::shader_features().photoreal)
        && eo_props::overhead::try_load_chinatown_lamp(repo).is_some();
    if eo_props::overhead::chinatown() && !grant_uses_hero {
        // Its own materials: it draws with the stand-ins off too, and their kit is pushed only with them.
        let (mut pm, cx) = (PMats::push(out.materials, m_paint, m_metal, m_matte), StandInCtx::load(js, x.overhead));
        if x.luminaires {
            pm.glass = push_mat(out.materials, hex("#efe4c8"), 0.14, 0.0, crate::props_lib::P_LAMP_GLOW, 0);
            out.materials[pm.glass as usize].emissive = [1.0, GRANT_PANE_AREA, cx.column, 1.0];
        }
        let levels = std::array::from_fn(|l| {
            grant_lamp(&mut out.b, &pm, cx.column, l, x.luminaires);
            out.finish()
        });
        out.set(GRANT_LAMP, levels, [30.0, 75.0, 0.0, near], cascades_for(cx.column), 0.0);
        out.sources.push("Grant Avenue: decorative dragon streetlight".into());
    }
    // The vehicle signal head and the palm are cooked by `props_lib`; without their GLBs
    // it draws a plain box round the lenses and a bare trunk, replaced here (`x.stand_ins`).
    if x.stand_ins && glb_absent(out, "signalHead") {
        let (pm, cx) = stand_kit(&mut stand, out, js, x, [m_paint, m_metal, m_matte]);
        signal_head_stand_in(out, &pm, &cx);
    }
    if x.stand_ins && glb_absent(out, "palm") {
        let (pm, cx) = stand_kit(&mut stand, out, js, x, [m_paint, m_metal, m_matte]);
        // The palm's own LOD edges and cascades (`props_lib`, the JS palm and palmFar GLBs).
        stand_in(out, &pm, &cx, "palm", Model::Palm as u32, [120.0, 450.0, 450.0, 450.0], 3);
    }

    // --- procedural kinds (buildCatalogueGeometry), near and coarse.
    let b = &mut out.b;
    // planter
    {
        bx(b, m_matte, 0.94, 0.14, 0.58, pal("planterConcrete"), 0.0, 0.07, 0.0, 1.0);
        bx(b, m_matte, 1.01, 0.44, 0.63, pal("planterConcrete"), 0.0, 0.36, 0.0, 1.0);
        bx(b, m_matte, 1.06, 0.10, 0.68, pal("planterConcrete"), 0.0, 0.605, 0.0, 1.0);
        bx(b, m_matte, 0.9, 0.06, 0.52, pal("planterSoil"), 0.0, 0.63, 0.0, 1.0);
        shrub(b, m_matte, 0.3, pal("canopyB"));
        let n = out.finish();
        let b = &mut out.b;
        bx(b, m_matte, 1.06, 0.62, 0.68, pal("planterConcrete"), 0.0, 0.31, 0.0, 1.0);
        bx(b, m_matte, 0.9, 0.06, 0.52, pal("planterSoil"), 0.0, 0.63, 0.0, 1.0);
        let c = out.finish();
        out.set(Model::Planter as u32, [n, c, c], [25.0, near, 0.0, near], 1, 0.0);
    }
    // standpipe
    {
        let b = &mut out.b;
        let body = tone(pal("standpipeBody"), 1.0);
        let brass = tone(pal("standpipeBrass"), 1.0);
        let prof: [[f32; 2]; 14] = [[0.1, 0.0], [0.1, 0.026], [0.078, 0.04], [0.058, 0.058], [0.055, 0.35], [0.055, 0.62], [0.066, 0.64], [0.066, 0.72], [0.055, 0.74], [0.055, 0.8], [0.066, 0.82], [0.066, 0.9], [0.055, 0.92], [0.052, 0.95]];
        lathe(b, m_paint, &prof, 10, body, [0.0; 3]);
        cyl(b, m_metal, 0.05, 0.056, 0.16, 8, brass, [0.0, 0.86, -0.09], Some('z'));
        cyl(b, m_metal, 0.05, 0.056, 0.16, 8, brass, [0.0, 0.68, -0.09], Some('z'));
        torus(b, m_metal, 0.05, 0.01, 8, 4, brass, [0.0, 0.86, -0.155], Some('z'));
        torus(b, m_metal, 0.05, 0.01, 8, 4, brass, [0.0, 0.68, -0.155], Some('z'));
        let n = out.finish();
        let b = &mut out.b;
        cyl(b, m_paint, 0.055, 0.055, 0.95, 4, body, [0.0, 0.48, 0.0], None);
        cyl(b, m_metal, 0.05, 0.05, 0.16, 4, brass, [0.0, 0.86, -0.09], Some('z'));
        bx(b, m_paint, 0.2, 0.05, 0.2, pal("standpipeBody"), 0.0, 0.025, 0.0, 1.0);
        let c = out.finish();
        out.set(Model::Standpipe as u32, [n, c, c], [20.0, near, 0.0, near], 1, 0.0);
    }
    // wall meters (`--wall-meter-model`: Blender PG&E surface + recessed GLBs; `--no-wall-meter-model`: legacy primitive)
    let wm_loaded = eo_props::wall_meter::active().is_some_and(|wm| {
        let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
        let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
        let white = flat_layer([255; 4], ALBEDO_RES);
        let mut load_wm = |label: &str, prop: &eo_props::data::StreetProp, slot: u32| -> bool {
            let Ok(g) = read_glb(repo, prop) else {
                out.missing.push(format!("{label}: {} (unreadable)", prop.path));
                return false;
            };
            let map = |k: usize, res: u32, d: &Vec<u8>| match &g.maps[k] {
                Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                None => d.clone(),
            };
            out.layers.push([map(0, ALBEDO_RES, &white), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)]);
            out.sources.push(format!("{label}: {} (sha256 {})", prop.path, &prop.sha256[..12]));
            let layer = out.layers.len() as i32 - 1;
            let m = glb_mat(out.materials, layer, g.pom_m);
            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in &g.positions {
                for a in 0..3 {
                    mn[a] = mn[a].min(p[a]);
                    mx[a] = mx[a].max(p[a]);
                }
            }
            let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt();
            add_mesh(&mut out.b, m, &g.positions, &g.normals, &g.uvs, &g.indices);
            let m0 = out.finish();
            let (p1, n1, u1, i1) = cluster(&g, diag / 28.0);
            add_mesh(&mut out.b, m, &p1, &n1, &u1, &i1);
            let m1 = out.finish();
            let (p2, n2, u2, i2) = cluster(&g, diag / 12.0);
            add_mesh(&mut out.b, m, &p2, &n2, &u2, &i2);
            let m2 = out.finish();
            out.set(slot, [m0, m1, m2], [18.0, 45.0, 0.0, near], 2, 0.0);
            true
        };
        let ok_surface = load_wm("wallMeter", &wm.prop, Model::WallMeter as u32);
        let _ = load_wm("wallMeterRecessed", &wm.recessed, WALL_METER_RECESSED);
        ok_surface
    });
    if !wm_loaded {
        let b = &mut out.b;
        bx(b, m_paint, 0.3, 0.42, 0.16, pal("meterBoxGrey"), 0.0, 1.32, 0.0, 1.0);
        cyl(b, m_metal, 0.03, 0.03, 0.42, 6, tone(pal("meterPole"), 1.0), [0.0, 0.9, 0.0], None);
        cyl(b, m_paint, 0.09, 0.09, 0.04, 8, tone(pal("signWhite"), 1.0), [0.0, 1.38, -0.09], Some('z'));
        let n = out.finish();
        let b = &mut out.b;
        bx(b, m_paint, 0.3, 0.42, 0.16, pal("meterBoxGrey"), 0.0, 1.32, 0.0, 1.0);
        cyl(b, m_metal, 0.03, 0.03, 0.42, 4, tone(pal("meterPole"), 1.0), [0.0, 0.9, 0.0], None);
        let c = out.finish();
        out.set(Model::WallMeter as u32, [n, c, c], [20.0, near, 0.0, near], 2, 0.0);
    }
    // Embarcadero & Ferry Building hero street props (`embarcadero-props-v1.provenance.json`):
    // teal double-globe streetlamp (+2 meshes), south-arcade café patio (+3 meshes), and circular
    // cast-iron tree grate (+1 mesh) — +6 meshes total, staying well under PROP_MESH_MAX (1280).
    if let Some(emb) = eo_props::embarcadero_props::try_load(repo) {
        let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
        let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
        let white = flat_layer([255; 4], ALBEDO_RES);
        let mut load_emb = |label: &str, prop: &eo_props::data::StreetProp, slot: u32, lod: [f32; 4], cast: u32, glow: bool, cluster_l1: Option<f32>, cluster_l2: Option<f32>| {
            let Ok(g) = read_glb(repo, prop) else {
                out.missing.push(format!("{label}: {} (unreadable)", prop.path));
                return;
            };
            let map = |k: usize, res: u32, d: &Vec<u8>| match &g.maps[k] {
                Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                None => d.clone(),
            };
            out.layers.push([map(0, ALBEDO_RES, &white), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)]);
            out.sources.push(format!("{label}: {} (sha256 {})", prop.path, &prop.sha256[..12]));
            let layer = out.layers.len() as i32 - 1;
            // Register this GLB in the cached 4K BC7 hero-prop PBR array (1-based index stored in
            // `PropMaterial.params[3]` so `m.layer` stays valid for `--no-photoreal` 512/256 fallback).
            info.hero_pbr.push(HeroPbrAsset {
                label: label.to_string(),
                path: prop.path.clone(),
                sha256: prop.sha256.clone(),
                bytes: prop.bytes,
            });
            let hero_param = info.hero_pbr.len() as f32;
            let sockets = if glow { crate::props_lib::luminaire_sockets(&crate::props_lib::glow_parts(&g)) } else { vec![] };
            let glow_params = sockets.first().map(|(_, params)| *params);
            // Deduplicate `PropMaterial` entries by `(semantic_surface_tag, wear_tier, is_glow)` inside the
            // SAME `PropMesh` -> 0 extra mesh slots, 0 extra vertex bytes!
            let mut mat_cache: std::collections::HashMap<(u32, u32, bool), u32> = std::collections::HashMap::new();
            let mut mat_for = |tag: u32, wear: u32, is_glow: bool| -> u32 {
                *mat_cache.entry((tag, wear, is_glow)).or_insert_with(|| {
                    let k = glb_mat(out.materials, layer, g.pom_m);
                    let mat = &mut out.materials[k as usize];
                    mat.params[3] = hero_param;
                    mat.flags |= surface_tag_flags(tag);
                    mat.rough_flatten = wear as f32;
                    if is_glow {
                        if let Some(params) = glow_params {
                            mat.flags |= crate::props_lib::P_LAMP_GLOW;
                            mat.emissive = params;
                        }
                    }
                    k
                })
            };
            let fallback_mat = mat_for(SURFACE_TAG_GENERIC, 0, false);
            let mut vmat = vec![fallback_mat; g.positions.len()];
            for (name, first, count) in &g.parts {
                let tag = surface_tag_for_material(name);
                let wear = wear_tier_for_material(name);
                let end = (*first + *count).min(g.positions.len() as u32);
                for k in *first..end {
                    let is_glow = glow_params.is_some() && g.glow.iter().any(|&(gf, gn)| k >= gf && k < gf + gn);
                    vmat[k as usize] = mat_for(tag, wear, is_glow);
                }
            }
            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in &g.positions {
                for a in 0..3 {
                    mn[a] = mn[a].min(p[a]);
                    mx[a] = mx[a].max(p[a]);
                }
            }
            let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt();
            add_mesh_glow_multi(&mut out.b, &g, &vmat, glow_params);
            let m0 = out.finish();
            let m1 = match cluster_l1 {
                Some(div) => {
                    let (p1, n1, u1, vm1, i1) = cluster_with_mats(&g, diag / div, &vmat);
                    add_mesh_multi(&mut out.b, &p1, &n1, &u1, &vm1, &i1);
                    out.finish()
                }
                None => m0,
            };
            let m2 = match cluster_l2 {
                Some(div) => {
                    let (p2, n2, u2, vm2, i2) = cluster_with_mats(&g, diag / div, &vmat);
                    add_mesh_multi(&mut out.b, &p2, &n2, &u2, &vm2, &i2);
                    out.finish()
                }
                None => m1,
            };
            out.set(slot, [m0, m1, m2], lod, cast, 0.0);
        };
        load_emb("lampEmbarcadero", &emb.lamp, LAMP_EMBARCADERO, [40.0, 90.0, 0.0, near], cascades_for(5.45), x.luminaires, None, Some(14.0));
        load_emb("ferryCafePatio", &emb.cafe_patio, FERRY_CAFE_PATIO, [28.0, 70.0, 0.0, near], cascades_for(2.58), false, Some(26.0), Some(11.0));
        load_emb("embarcaderoTreeGrate", &emb.tree_grate, EMBARCADERO_TREE_GRATE, [24.0, 55.0, 0.0, 80.0], 0, false, None, None);
        load_emb("ferryGreatSeal", &emb.great_seal, FERRY_GREAT_SEAL, [32.0, 65.0, 0.0, 95.0], 0, false, None, None);
        // Indoor Ferry Building hero props sit under roofs/overhangs: disable sun shadow cascades (`cast = 0`)
        // and tighten near/far LOD radii so Hyper/Ultra 4K cascades pay zero indoor prop shadow overhead.
        load_emb("ferryMarketStall", &emb.market_stall, FERRY_MARKET_STALL, [24.0, 52.0, 0.0, 88.0], 0, false, Some(26.0), None);
        load_emb("ferryDeparturesSign", &emb.departures_sign, FERRY_DEPARTURES_SIGN, [28.0, 60.0, 0.0, 95.0], 0, false, None, None);
        load_emb("ferryBayPatio", &emb.bay_patio, FERRY_BAY_PATIO, [34.0, 80.0, 0.0, near], cascades_for(2.75), false, Some(24.0), Some(11.0));
        load_emb("ferryBronzePlaque", &emb.bronze_plaque, FERRY_BRONZE_PLAQUE, [20.0, 45.0, 0.0, 70.0], 0, false, None, None);
        load_emb("ferryGourmetCounter", &emb.gourmet_counter, FERRY_GOURMET_COUNTER, [24.0, 52.0, 0.0, 88.0], 0, false, Some(26.0), None);
        load_emb("ferryBistroSet", &emb.bistro_set, FERRY_BISTRO_SET, [22.0, 48.0, 0.0, 82.0], 0, false, Some(22.0), None);
        if grant_uses_hero {
            if let Some(grant) = eo_props::overhead::try_load_chinatown_lamp(repo) {
                load_emb("lampGrantDragon", &grant, GRANT_LAMP, [35.0, 80.0, 0.0, near], cascades_for(6.27), x.luminaires, Some(28.0), Some(13.0));
            }
        }
    }
    // (`--vlog-street-assets`) Citywide SF street-vlog 4K hero props (`sf-vlog-props-v1.provenance.json`):
    // cooked strictly when `x.vlog_street_assets` is true so default `medium` stays at 0 extra meshes,
    // 0 extra 4K BC7 VRAM, and bit-identical `.eopl` cache key. Aggressive LOD distances keep all 5
    // `STANDARD_SEGMENTS` well inside frame budget.
    if x.vlog_street_assets {
        if let Some(vlog) = eo_assets::vlog_props::try_load(repo) {
            let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
            let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
            let white = flat_layer([255; 4], ALBEDO_RES);
            let mut load_vlog = |entry: &eo_assets::vlog_props::VlogPropEntry, slot: u32, lod: [f32; 4], cast: u32, cluster_l2: f32| {
                let prop = eo_props::data::StreetProp {
                    path: entry.path.clone(),
                    sha256: entry.sha256.clone(),
                    bytes: entry.bytes,
                    triangles: entry.triangles,
                    dimensions_m: Some(entry.dimensions_m.to_vec()),
                };
                let Ok(g) = read_glb(repo, &prop) else {
                    out.missing.push(format!("{}: {} (unreadable or sha256 mismatch)", entry.key, entry.path));
                    return;
                };
                let map = |k: usize, res: u32, d: &Vec<u8>| match &g.maps[k] {
                    Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                    None => d.clone(),
                };
                out.layers.push([map(0, ALBEDO_RES, &white), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)]);
                out.sources.push(format!("{}: {} (sha256 {})", entry.key, entry.path, &entry.sha256[..12]));
                let layer = out.layers.len() as i32 - 1;
                info.hero_pbr.push(HeroPbrAsset {
                    label: entry.key.clone(),
                    path: entry.path.clone(),
                    sha256: entry.sha256.clone(),
                    bytes: entry.bytes,
                });
                let hero_param = info.hero_pbr.len() as f32;
                let mut mat_cache: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
                let mut mat_for = |tag: u32| -> u32 {
                    *mat_cache.entry(tag).or_insert_with(|| {
                        let k = glb_mat(out.materials, layer, g.pom_m);
                        let mat = &mut out.materials[k as usize];
                        mat.params[3] = hero_param;
                        mat.flags |= surface_tag_flags(tag);
                        k
                    })
                };
                let fallback_mat = mat_for(SURFACE_TAG_GENERIC);
                let mut vmat = vec![fallback_mat; g.positions.len()];
                for (name, first, count) in &g.parts {
                    let tag = surface_tag_for_material(name);
                    let end = (*first + *count).min(g.positions.len() as u32);
                    for k in *first..end {
                        vmat[k as usize] = mat_for(tag);
                    }
                }
                let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
                for p in &g.positions {
                    for a in 0..3 {
                        mn[a] = mn[a].min(p[a]);
                        mx[a] = mx[a].max(p[a]);
                    }
                }
                let diag = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt().max(0.1);
                add_mesh_glow_multi(&mut out.b, &g, &vmat, None);
                let m0 = out.finish();
                // Keep full `m0` geometry & baked 4K UVs through LOD1 (matching `lampEmbarcadero`)
                // so mid-range views (35-100 m) never punch dome holes or smear kiosk posters.
                let m1 = m0;
                let (p2, n2, u2, vm2, i2) = cluster_with_mats(&g, diag / cluster_l2, &vmat);
                add_mesh_multi(&mut out.b, &p2, &n2, &u2, &vm2, &i2);
                let m2 = out.finish();
                out.set(slot, [m0, m1, m2], lod, cast, 0.0);
            };
            load_vlog(&vlog.recology_cart_cluster, RECOLOGY_CART_CLUSTER, [45.0, 75.0, 0.0, 95.0], cascades_for(1.06), 12.0);
            load_vlog(&vlog.sf_gamewell_box, SF_GAMEWELL_BOX, [45.0, 75.0, 0.0, 95.0], cascades_for(2.06), 12.0);
            load_vlog(&vlog.sf_kiosk_jcdecaux, SF_KIOSK_JCDECAUX, [65.0, 100.0, 0.0, 150.0], cascades_for(4.15), 16.0);
            load_vlog(&vlog.sf_cafe_parklet, SF_CAFE_PARKLET, [60.0, 95.0, 0.0, 135.0], cascades_for(2.62), 15.0);
            load_vlog(&vlog.sf_awss_hydrant, SF_AWSS_HYDRANT, [45.0, 75.0, 0.0, 95.0], cascades_for(0.88), 12.0);
            load_vlog(&vlog.sf_bigbelly_bin, SF_BIGBELLY_BIN, [45.0, 75.0, 0.0, 95.0], cascades_for(1.28), 12.0);
        } else {
            out.missing.push(format!("vlogStreetProps: {} (manifest not present)", eo_assets::vlog_props::PROVENANCE_PATH));
        }
    }
    // pedestrian signal post
    {
        let b = &mut out.b;
        let pole = tone(pal("poleGrey"), 1.0);
        let prof: [[f32; 2]; 10] = [[0.108, 0.0], [0.108, 0.03], [0.09, 0.052], [0.062, 0.078], [0.057, 0.12], [0.055, 0.35], [0.05, 2.88], [0.054, 2.935], [0.046, 2.98], [0.016, 3.0]];
        lathe(b, m_metal, &prof, 12, pole, [0.0; 3]);
        bx(b, m_paint, 0.34, 0.4, 0.2, pal("signalHousing"), 0.0, 2.52, -0.06, 1.0);
        bx(b, m_paint, 0.28, 0.32, 0.014, pal("signFace"), 0.0, 2.52, -0.168, 0.25);
        bx(b, m_paint, 0.36, 0.03, 0.15, pal("signalVisor"), 0.0, 2.73, -0.13, 1.0);
        bx(b, m_paint, 0.03, 0.42, 0.15, pal("signalVisor"), -0.185, 2.52, -0.13, 1.0);
        bx(b, m_paint, 0.03, 0.42, 0.15, pal("signalVisor"), 0.185, 2.52, -0.13, 1.0);
        bx(b, m_paint, 0.15, 0.22, 0.11, pal("signalHousing"), 0.0, 1.06, -0.09, 1.0);
        cyl(b, m_paint, 0.035, 0.035, 0.03, 8, tone(pal("buttonYellow"), 1.0), [0.0, 1.12, -0.15], Some('z'));
        bx(b, m_paint, 0.13, 0.16, 0.01, pal("signFace"), 0.0, 0.86, -0.15, 1.0);
        let n = out.finish();
        let b = &mut out.b;
        cyl(b, m_metal, 0.048, 0.058, 3.0, 4, pole, [0.0, 1.5, 0.0], None);
        bx(b, m_paint, 0.34, 0.4, 0.2, pal("signalHousing"), 0.0, 2.52, -0.06, 1.0);
        bx(b, m_paint, 0.15, 0.22, 0.11, pal("signalHousing"), 0.0, 1.06, -0.09, 1.0);
        let c = out.finish();
        out.set(Model::PedSignalPost as u32, [n, c, c], [25.0, near, 0.0, near], 2, 0.0);
    }
    // signal cabinet (near: plinth, shell, cap, crown, door, louvres; coarse: the JS's four boxes)
    let cabinet = {
        let b = &mut out.b;
        let t = pal("cabinetTrim");
        bx(b, m_matte, 0.82, 0.11, 0.58, pal("cabinetPlinth"), 0.0, 0.055, 0.0, 1.0);
        bx(b, m_paint, 0.74, 1.26, 0.5, pal("cabinetShell"), 0.0, 0.74, 0.0, 1.0);
        bx(b, m_paint, 0.8, 0.04, 0.56, t, 0.0, 1.39, 0.0, 1.0);
        bx(b, m_paint, 0.668, 0.016, 0.428, pal("cabinetShell"), 0.0, 1.418, 0.0, 0.92);
        bx(b, m_paint, 0.62, 1.1, 0.02, t, 0.0, 0.75, -0.252, 1.0);
        bx(b, m_paint, 0.56, 1.04, 0.015, pal("cabinetDoor"), 0.0, 0.75, -0.262, 1.0);
        bx(b, m_metal, 0.03, 0.16, 0.03, t, 0.235, 0.78, -0.284, 1.0);
        bx(b, m_paint, 0.18, 0.22, 0.006, t, 0.13, 1.0, -0.272, 1.0);
        bx(b, m_paint, 0.14, 0.1, 0.005, pal("signFace"), -0.14, 1.04, -0.272, 1.0);
        for k in 0..5 {
            bx(b, m_paint, 0.4, 0.012, 0.02, t, 0.0, 1.15 + k as f32 * 0.03, -0.274, 1.0);
        }
        for k in 0..4 {
            bx(b, m_paint, 0.4, 0.012, 0.02, t, 0.0, 0.3 + k as f32 * 0.03, -0.274, 1.0);
        }
        for side in [-1.0f32, 1.0] {
            bx(b, m_paint, 0.006, 0.2, 0.34, t, side * 0.372, 0.6, 0.02, 1.0);
            bx(b, m_paint, 0.006, 0.16, 0.24, t, side * 0.372, 1.12, 0.08, 1.0);
        }
        bx(b, m_paint, 0.62, 1.1, 0.006, t, 0.0, 0.75, 0.252, 1.0);
        let n = out.finish();
        let b = &mut out.b;
        bx(b, m_matte, 0.82, 0.11, 0.58, pal("cabinetPlinth"), 0.0, 0.055, 0.0, 1.0);
        bx(b, m_paint, 0.74, 1.28, 0.5, pal("cabinetShell"), 0.0, 0.75, 0.0, 1.0);
        bx(b, m_paint, 0.8, 0.06, 0.56, pal("cabinetTrim"), 0.0, 1.42, 0.0, 1.0);
        let c = out.finish();
        out.set(Model::SignalCabinet as u32, [n, c, c], [30.0, near, 0.0, near], 2, 0.0);
        [n, c]
    };
    // scaffold (nearOnly)
    {
        let b = &mut out.b;
        let tcol = tone(pal("scaffoldTube"), 1.0);
        let r = 0.024;
        let xs = [-2.4f32, 0.0, 2.4];
        let zs = [-0.55f32, 0.55];
        for &x in &xs {
            for &z in &zs {
                cyl(b, m_metal, r, r, 6.2, 6, tcol, [x, 3.1, z], None);
                bx(b, m_metal, 0.15, 0.012, 0.15, pal("plateSteel"), x, 0.006, z, 1.0);
                bx(b, m_matte, 0.22, 0.04, 0.22, pal("scaffoldPlank"), x, 0.032, z, 1.0);
            }
        }
        for y in [0.2f32, 2.25, 4.3, 6.15] {
            for &z in &zs {
                cyl(b, m_metal, r, r, 4.9, 6, tcol, [0.0, y, z], Some('x'));
            }
            for &x in &xs {
                cyl(b, m_metal, r, r, 1.2, 6, tcol, [x, y + 0.05, 0.0], Some('z'));
            }
        }
        for y in [3.3f32, 5.35] {
            cyl(b, m_metal, r, r, 4.9, 6, tcol, [0.0, y, -0.55], Some('x'));
        }
        tube(b, m_metal, [-2.4, 2.25, 0.55], [0.0, 6.15, 0.55], r, 6, tcol);
        tube(b, m_metal, [2.4, 2.25, 0.55], [0.0, 6.15, 0.55], r, 6, tcol);
        for y in [2.3f32, 4.35] {
            for i in 0..4 {
                bx(b, m_matte, 4.85, 0.038, 0.225, pal("scaffoldPlank"), 0.0, y + 0.04, -0.36 + i as f32 * 0.24, 0.9 + (i % 2) as f32 * 0.12);
            }
            bx(b, m_matte, 4.85, 0.15, 0.025, pal("scaffoldPlank"), 0.0, y + 0.13, -0.585, 0.8);
        }
        for x in [-2.4f32, 2.4] {
            bx(b, m_paint, 0.06, 0.06, 0.06, pal("scaffoldTie"), x, 2.0, -0.58, 1.0);
        }
        bx(b, m_paint, 0.5, 0.5, 0.012, "#e8b41c", -2.4, 1.45, -0.6, 1.0);
        let n = out.finish();
        out.set(Model::Scaffold as u32, [n, n, n], [near, near, 0.0, near], 3, 0.0);
    }
    // barricade (nearOnly)
    {
        let b = &mut out.b;
        for y in [0.92f32, 0.58] {
            for i in 0..6 {
                let hex = if i % 2 == 1 { pal("barricadeWhite") } else { pal("barricadeOrange") };
                bx(b, m_paint, 1.1 / 6.0, 0.15, 0.022, hex, -0.55 + (i as f32 + 0.5) * (1.1 / 6.0), y, -0.02, 1.0);
            }
        }
        let leg = tone(pal("barricadeLeg"), 1.0);
        for (x, dz) in [(-0.5f32, 1.0f32), (-0.5, -1.0), (0.5, 1.0), (0.5, -1.0)] {
            bx_rot(b, m_paint, 0.04, 1.02, 0.035, leg, 0.0, dz * 0.2, [x, 0.5, dz * 0.1]);
        }
        bx(b, m_paint, 0.06, 0.035, 0.42, pal("barricadeLeg"), -0.5, 0.018, 0.0, 1.0);
        bx(b, m_paint, 0.06, 0.035, 0.42, pal("barricadeLeg"), 0.5, 0.018, 0.0, 1.0);
        bx(b, m_paint, 0.36, 0.03, 0.36, pal("barricadeLeg"), 0.68, 0.015, 0.0, 1.0);
        lathe(b, m_paint, &[[0.15, 0.03], [0.13, 0.12], [0.085, 0.36], [0.06, 0.5], [0.03, 0.7], [0.0, 0.71]], 10, tone(pal("coneOrange"), 1.0), [0.68, 0.0, 0.0]);
        lathe(b, m_paint, &[[0.106, 0.265], [0.096, 0.335]], 10, tone(pal("barricadeWhite"), 1.0), [0.68, 0.0, 0.0]);
        lathe(b, m_paint, &[[0.069, 0.455], [0.061, 0.505]], 10, tone(pal("barricadeWhite"), 1.0), [0.68, 0.0, 0.0]);
        let n = out.finish();
        out.set(Model::Barricade as u32, [n, n, n], [near, near, 0.0, near], 1, 0.0);
    }
    // poster hoarding (nearOnly; the JS bills sample the poster sheet, here plain paper tones)
    {
        let b = &mut out.b;
        for (k, x) in [-1.83f32, -0.61, 0.61, 1.83].into_iter().enumerate() {
            bx(b, m_matte, 1.215, 2.38, 0.018, if k % 2 == 1 { pal("hoardingPly") } else { pal("hoardingPlyB") }, x, 1.25, 0.0, 1.0);
        }
        for x in [-2.44f32, -1.22, 0.0, 1.22, 2.44] {
            bx(b, m_matte, 0.09, 2.5, 0.09, pal("hoardingPost"), x, 1.25, 0.055, 1.0);
        }
        bx(b, m_matte, 4.98, 0.045, 0.09, pal("hoardingPost"), 0.0, 2.47, 0.03, 1.0);
        bx(b, m_matte, 4.98, 0.09, 0.045, pal("hoardingPost"), 0.0, 0.62, 0.035, 1.0);
        let post = tone(pal("hoardingPost"), 1.0);
        for x in [-1.83f32, -0.61, 0.61, 1.83] {
            tube(b, m_matte, [x, 1.7, 0.06], [x, 0.02, 0.28], 0.024, 4, post);
            bx(b, m_matte, 0.16, 0.04, 0.12, pal("hoardingPost"), x, 0.02, 0.28, 1.0);
        }
        // Bills: the JS layout (rows of sheets), each a flat tone of a printed sheet.
        let bills: [(f32, f32, f32, f32, &str); 10] = [
            (0.46, 0.66, -1.89, 1.86, "#d9d3c2"),
            (0.46, 0.66, -1.415, 1.86, "#c9a43c"),
            (0.46, 0.66, -0.94, 1.86, "#d9d3c2"),
            (0.61, 0.9, -0.1, 1.72, "#3f5e8c"),
            (0.46, 0.66, 0.73, 1.84, "#b8483a"),
            (0.46, 0.66, 1.205, 1.84, "#e6e1d4"),
            (0.46, 0.66, -1.77, 1.1, "#8a9a5b"),
            (0.46, 0.66, -1.295, 1.1, "#d9d3c2"),
            (0.61, 0.9, 1.2, 1.02, "#2d2d2b"),
            (0.24, 0.34, 2.06, 1.96, "#c96f2c"),
        ];
        for (k, (w, h, x, y, hex)) in bills.into_iter().enumerate() {
            bx(b, m_matte, w, h, 0.002, hex, x, y, -0.011 - (k % 3) as f32 * 0.002, 0.9);
        }
        let n = out.finish();
        out.set(Model::PosterHoarding as u32, [n, n, n], [near, near, 0.0, near], 2, 0.0);
    }

    // --- street trees (ez-tree), one model per species.
    if let Some(ez) = x.ez {
        let mode = eo_props::eztree::StreetTreeMode::default();
        let species = eo_props::eztree::street_tree_species().map(|s| s.to_vec()).unwrap_or_default();
        let mut cache: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        let crowns = x.tree_crowns.then(|| CrownCores::new(repo, js, alpha_test, out.materials));
        // (`--canopy-shade`, canopy/sprig_cover.rs) the sun's mask of the atlas, for the forms' covers
        let shut = crate::canopy::measured().then(|| {
            let atlas = &js.consts["vegetationAtlas"];
            let path = repo.join("public").join(atlas["url"].as_str().unwrap_or("assets/vegetation/ez-vegetation-atlas-v1.png"));
            let (w, _, rgba) = crate::props_lib::read_vegetation_atlas(&path, |_| {}).ok()?;
            let alpha = crate::rt_leaf::alpha_mip(&rgba, w, crate::canopy::SPRIG_MIP, true, alpha_test);
            Some(crate::canopy::shut_mask(alpha, alpha_test))
        }).flatten();
        for (si, sp) in species.iter().enumerate().take(MAX_TREE_SPECIES as usize) {
            // the near form's share of the beam, which this species' other forms take too
            let mut target = 0.0f32;
            // (`--species-lod`) the species' own window and far forms; else the export's silhouette.
            let sil = if x.species_lod { si } else { eo_props::eztree::street_tree_silhouette_for(si, mode).unwrap_or(0) };
            let forms = [ez.street_tree(si, false, false, mode), ez.street_tree(sil, true, false, mode), ez.street_tree(sil, true, true, mode)];
            let mut ids = [NONE; 3];
            let mut ok = true;
            for (k, f) in forms.into_iter().enumerate() {
                let Ok(f) = f else {
                    ok = false;
                    break;
                };
                // (a silhouette shared by species stands once a species: each matches its own near form)
                let key = if shut.is_some() && k > 0 { format!("{}:{k}:{si}", f.species) } else { format!("{}:{k}", f.species) };
                if let Some(mask) = shut.as_ref().filter(|_| k == 0) {
                    target = crate::canopy::sprig_cover::Crown::of(&f.mesh).share(mask, 0.0);
                }
                if let Some(&id) = cache.get(&key) {
                    ids[k] = id;
                    continue;
                }
                let mut leaf = m_leaf;
                if let Some(mask) = shut.as_ref().filter(|_| k > 0) {
                    let cover = crate::canopy::sprig_cover::Crown::of(&f.mesh).cover_for(mask, target);
                    if cover != 0.0 {
                        let mut material = out.materials[m_leaf as usize];
                        material.rough_flatten = crate::canopy::sprig_cover::STORE * cover;
                        leaf = out.materials.len() as u32;
                        out.materials.push(material);
                    }
                }
                tree_mesh(&mut out.b, &f.mesh, m_bark, leaf);
                // `--tree-crowns`: the window and far forms' crown core.
                if let Some(c) = crowns.as_ref().filter(|_| k > 0) {
                    c.add(&mut out.b, &f.species, &f.mesh, k);
                }
                let id = out.finish();
                cache.insert(key, id);
                ids[k] = id;
            }
            if !ok {
                out.missing.push(format!("ez-tree street species {sp}: a form is not cooked"));
                continue;
            }
            // JS streamed rings: near 120 m, window 260 m, far silhouettes beyond (tiles drop at 360 m).
            // `--tree-crowns`: to `CROWN_FAR_M`, where the distant cards take over (hlod_trees.rs).
            let far = if x.tree_crowns { crate::hlod_trees::CROWN_FAR_M } else { 360.0 };
            out.set(TREE_BASE + si as u32, ids, [TREE_NEAR_M, TREE_MID_END_M, 0.0, far], 3, 0.15);
            if x.tree_impostors {
                out.camera_end(TREE_BASE + si as u32);
            }
            let s = eo_props::eztree::ez_species(sp).ok();
            info.tree_dims.push([s.map(|s| s.height_m as f32).unwrap_or(9.0), s.map(|s| s.max_half_crown_m as f32).unwrap_or(3.0)]);
        }
        info.tree_species = species;
        out.sources.push(format!("ez-tree street trees: {} species (eztree cook {})", info.tree_species.len(), if ez.from_cache { "from cache" } else { "baked" }));
    }

    // The SFMTA sign plates' models, before the overhead: its sign stacks leave out the plates
    // the app draws as these models (sign legends).
    if let Some(signs) = x.sign_models {
        cook_sign_models(out, repo, signs);
    }
    // --- the overhead.
    if let Some(oh) = x.overhead {
        let h = |k: &str| oh.consts["streetOverhead"][k].as_f64().unwrap_or(0.1) as f32;
        let col = |k: &str, d: [f32; 3]| -> [u8; 3] {
            let a = &oh.consts["signColours"][k];
            if let Some(v) = a.as_array() {
                lin3([v[0].as_f64().unwrap_or(d[0] as f64) as f32, v[1].as_f64().unwrap_or(d[1] as f64) as f32, v[2].as_f64().unwrap_or(d[2] as f64) as f32])
            } else {
                lin3(d)
            }
        };
        let post = col("post", [0.5, 0.52, 0.53]);
        let plate = col("plate", [0.8, 0.8, 0.78]);
        let plate_back = col("plateBack", [0.33, 0.34, 0.335]);
        let rule = col("rule", [0.15, 0.16, 0.17]);
        let band_col = |name: &str| match name {
            "red" => col("red", [0.5, 0.075, 0.095]),
            "green" => col("green", [0.05, 0.33, 0.185]),
            "blue" => col("blue", [0.04, 0.16, 0.42]),
            "bannerPale" => col("bannerPale", [0.36, 0.07, 0.19]),
            "bannerInk" => col("bannerInk", [0.58, 0.46, 0.36]),
            _ => plate,
        };
        // Poles: `createOverheadPoleGeometry` (unit height, scale.y = height).
        for (id, top, base, sides, hex) in [(OH_POLE_STEEL, h("poleRadiusTopM"), h("poleRadiusBaseM"), 8u32, "#5c6167"), (OH_POLE_WOOD, h("woodPoleRadiusTopM"), h("woodPoleRadiusBaseM"), 10, "#5a4a3a")] {
            let c = srgb_hex(hex);
            out.b.cylinder([0.0; 3], 0.0, 1.0, base, top, sides, c, if id == OH_POLE_WOOD { m_matte } else { m_metal }, true);
            let n = out.finish();
            out.b.cylinder([0.0; 3], 0.0, 1.0, base, top, 4, c, if id == OH_POLE_WOOD { m_matte } else { m_metal }, false);
            let f = out.finish();
            out.set(id, [n, f, f], [50.0, 360.0, 0.0, 360.0], 3, 0.0);
        }
        // The distribution pole and its luminaire arm, and the lantern: the JS GLBs.
        // Without a GLB each takes its procedural stand-in at the GLB's edges and cascades
        // (`x.stand_ins`); without that, the plain pole as before and no arm or lantern.
        let arm_glow = x.arm_lamp_m.filter(|_| x.luminaires);
        if x.stand_ins {
            for (name, id, lod, cast) in [("utilityPole", OH_DIST_POLE, [40.0, 120.0, 0.0, 360.0], 3), ("cobraArm", OH_COBRA_ARM, [30.0, 90.0, 0.0, 200.0], 2), ("lantern", OH_LANTERN, [20.0, 50.0, 0.0, 120.0], 1)] {
                if !glb_model(out, repo, js, name, id, lod, cast, arm_glow.filter(|_| id == OH_COBRA_ARM), None) {
                    let (pm, cx) = stand_kit(&mut stand, out, js, x, [m_paint, m_metal, m_matte]);
                    stand_in(out, &pm, &cx, name, id, lod, cast);
                }
            }
        } else {
            if !glb_model(out, repo, js, "utilityPole", OH_DIST_POLE, [40.0, 120.0, 0.0, 360.0], 3, None, None) {
                out.b.cylinder([0.0; 3], 0.0, 11.7, 0.2, 0.14, 6, srgb_hex("#5a4a3a"), m_matte, true);
                let n = out.finish();
                out.set(OH_DIST_POLE, [n, n, n], [360.0, 360.0, 0.0, 360.0], 3, 0.0);
            }
            glb_model(out, repo, js, "cobraArm", OH_COBRA_ARM, [30.0, 90.0, 0.0, 200.0], 2, arm_glow, None);
            glb_model(out, repo, js, "lantern", OH_LANTERN, [20.0, 50.0, 0.0, 120.0], 1, None, None);
        }
        // The overhead's controller cabinet: the furniture's cabinet mesh, scaled by its size.
        out.models[OH_CABINET as usize] = out.models[Model::SignalCabinet as usize];
        let _ = cabinet;
        // The corner cluster (`createCornerSignGeometry`): round plate, ring, slash, lower plate, strap, bracket.
        {
            let b = &mut out.b;
            cyl(b, m_paint, 0.18, 0.18, 0.014, 16, plate, [0.0; 3], Some('z'));
            torus(b, m_paint, 0.138, 0.023, 16, 4, band_col("red"), [0.0, 0.0, 0.01], Some('z'));
            bx_rot(b, m_paint, 0.3, 0.036, 0.004, band_col("red"), std::f32::consts::FRAC_PI_4, 0.0, [0.0, 0.0, 0.014]);
            sign_plate(b, m_paint, &PlateSpec { w: 0.26, h: 0.36, y: -0.52, x: 0.0, band: Some("green".into()), fill: None, rules: 2 }, -0.006, plate, plate_back, rule, &band_col);
            bx_rot(b, m_paint, 0.032, 0.58, 0.012, rule, 0.0, 0.0, [0.0, -0.27, -0.014]);
            bx_rot(b, m_paint, 0.05, 0.05, 0.05, rule, 0.0, 0.0, [0.0, 0.0, -0.03]);
            let n = out.finish();
            out.set(OH_CORNER_SIGN, [n, n, n], [80.0, 80.0, 0.0, 150.0], 1, 0.0);
        }
        // Sign variants (`createSignAssemblyGeometry`, `createPrintedStackGeometry`).
        let section = h("signPostSectionM");
        let printed_mat = {
            let mut m = PropMaterial { base: [1.0; 4], emissive: [0.0; 4], params: [0.55, 0.0, 1.0, 0.0], layer: 2, flags: P_TEX | P_BIG, rough_flatten: 0.0, thin_absorption: 0.0 };
            if x.signs.is_none() {
                m.flags = 0;
            }
            out.materials.push(m);
            out.materials.len() as u32 - 1
        };
        // (eo-props `overhead::set_sign_legends`, `--no-sign-legends` off) a plate's inventory
        // face: its tile in the sign face atlas (big layer 1) narrowed to the face's art (in an
        // atlas of the official art; the drawn atlas's face fills its cell), as `quad_z` takes
        // it (u left, texture v at the bottom, u right, texture v at the top). None without the
        // atlas: the plate keeps its band and rules.
        let legend_uv = |face: &str| -> Option<[f32; 4]> {
            let s = x.signs?;
            let t = *s.faces.tiles.get(js.signs.faces.iter().position(|f| f == face)?)?;
            let a = if s.provenance.is_empty() { [0.0, 0.0, 1.0, 1.0] } else { eo_props::sign_atlas::face_plate(face)?.art_in_cell };
            let top = t[1] + t[3] * (1.0 - a[1] as f32); // tile v up: the cell's top is v0 + dv
            let (u0, u1, bottom) = (t[0] + a[0] as f32 * t[2], t[0] + (a[0] + a[2]) as f32 * t[2], top - a[3] as f32 * t[3]);
            Some([u0, 1.0 - bottom, u1, 1.0 - top])
        };
        let legend_mat = oh.sign_variants.iter().flat_map(|v| v.plates.iter()).any(|p| p.legend.as_deref().and_then(legend_uv).is_some()).then(|| {
            out.materials.push(PropMaterial { base: [1.0; 4], emissive: [0.0; 4], params: [0.55, 0.0, 1.0, 0.0], layer: 1, flags: P_TEX | P_BIG, rough_flatten: 0.0, thin_absorption: 0.0 });
            out.materials.len() as u32 - 1
        });
        // (sign legends) the faces whose SignPlate model cooked above: eo-app draws those plates as
        // the models (`overhead::PlacedPlate::legend`), so the stack leaves them out.
        let modelled: std::collections::HashSet<&str> = oh
            .sign_variants
            .iter()
            .flat_map(|v| v.plates.iter())
            .filter_map(|p| p.legend.as_deref())
            .filter(|f| js.signs.faces.iter().position(|g| g == f).is_some_and(|i| (i as u32) < MAX_SIGN_FACES && out.models[sign_model_id(i as u32, 0) as usize].meshes[0] != NONE))
            .collect();
        for (vi, spec) in oh.sign_variants.iter().enumerate().take(MAX_SIGN_VARIANTS as usize) {
            for lvl in 0..2 {
                let b = &mut out.b;
                if spec.post_height_m > 0.0 {
                    if spec.printed {
                        cyl(b, m_metal, 0.03, 0.03, spec.post_height_m as f32, if lvl == 0 { 10 } else { 4 }, post, [0.0, spec.post_height_m as f32 / 2.0, 0.0], None);
                    } else {
                        bx_rot(b, m_metal, section, spec.post_height_m as f32, section, post, 0.0, 0.0, [0.0, spec.post_height_m as f32 / 2.0, 0.0]);
                    }
                } else if let (Some(a), Some(z)) = (spec.plates.first(), spec.plates.last()) {
                    for p in [a, z] {
                        bx_rot(b, m_metal, 0.06, 0.03, section, post, 0.0, 0.0, [0.0, p.y as f32, 0.0]);
                    }
                }
                if spec.fence.is_some() {
                    // Frontage fences (the block overlays, not ported): a plain panel.
                    bx_rot(b, m_paint, 1.0, 1.9, 0.03, srgb_hex("#202224"), 0.0, 0.0, [0.0, 0.95, 0.0]);
                }
                for p in &spec.plates {
                    if p.legend.as_deref().is_some_and(|f| modelled.contains(f)) {
                        continue;
                    }
                    let ps = PlateSpec { w: p.w as f32, h: p.h as f32, y: p.y as f32, x: p.x.unwrap_or(0.0) as f32, band: if lvl == 0 { p.band.clone() } else { None }, fill: p.fill.clone(), rules: if lvl == 0 { p.rules.unwrap_or(0) } else { 0 } };
                    if spec.printed {
                        // Body (plate back colour), then the printed front on the atlas.
                        let t = 0.012;
                        bx_rot(b, m_paint, ps.w, ps.h, t, plate_back, 0.0, 0.0, [ps.x, ps.y, section / 2.0 + t / 2.0]);
                        let tile = p.face.as_deref().map(eo_props::sign_atlas::printed_face_tile).unwrap_or([0.0, 0.0, 1.0, 0.125]);
                        // Printed atlas (256 x 2048) sits at x 0..256 of the big layer; texture v is 1 - v_up.
                        let s = eo_props::sign_atlas::PRINTED_ATLAS_WIDTH as f32 / BIG_RES as f32;
                        let uv = [tile[0] * s, 1.0 - tile[1], (tile[0] + tile[2]) * s, 1.0 - (tile[1] + tile[3])];
                        b.quad_z([ps.x, ps.y, section / 2.0 + t + 0.001], ps.w, ps.h, uv, [255, 255, 255], printed_mat, false);
                    } else if let (Some(uv), Some(m)) = (p.legend.as_deref().and_then(legend_uv), legend_mat) {
                        // (sign legends) the bare blank, then its face from the face atlas, at both levels.
                        let t = 0.012;
                        bx_rot(b, m_paint, ps.w, ps.h, t, plate_back, 0.0, 0.0, [ps.x, ps.y, section / 2.0 + t / 2.0]);
                        b.quad_z([ps.x, ps.y, section / 2.0 + t + 0.001], ps.w, ps.h, uv, [255, 255, 255], m, false);
                    } else {
                        sign_plate(b, m_paint, &ps, section / 2.0, plate, plate_back, rule, &band_col);
                    }
                }
                let _ = out.finish();
            }
            let n = out.meshes.len() as u32;
            out.set(OH_SIGN_BASE + vi as u32, [n - 2, n - 1, n - 1], [35.0, 150.0, 0.0, 150.0], 1, 0.0);
        }
        out.sources.push(format!("street overhead: {} sign variants, poles, cabinets, corner signs (procedural, street-overhead.js)", oh.sign_variants.len().min(MAX_SIGN_VARIANTS as usize)));
    }
    // --- the Golden Gate's vegetation and hill rock (nothing draws until the app plants it).
    info.palms = vegetation_models::cook(out, x.ez, m_bark, m_leaf, &js.consts["vegetationAtlas"]["bark"], &|| atlas_cell_means(repo, js, alpha_test));
    conservatory_models::cook(out, x, m_matte, m_bark, &js.consts["vegetationAtlas"]["bark"]);
    if x.bank_flowers { monkeyflower::cook(out, m_matte); }
    if x.polo_hedge { tea_tree::cook(out, m_matte, m_bark, &js.consts["vegetationAtlas"]["bark"]); }
    if let Some(bodies) = x.boats {
        cook_boats(out, repo, bodies, x.boat_interiors.unwrap_or_default());
    }
    if let Some(sp) = x.signal_poles {
        cook_signal_poles(out, repo, sp, x.rising_arm_far);
        if x.pole_lamps {
            cook_pole_lamps(out);
        }
    }
    info
}

/// The street lights on the mast poles: the cobra and banner lights' own meshes (their
/// vertices, materials and lit glass), each level's triangles reaching above `SIGNAL_LAMP_CUT_M`
/// (the base cover left out: the post stands inside the pole), at the light's level edges and
/// shadow cascades. A light not cooked (its GLB absent) has none (eo-app then draws the light).
fn cook_pole_lamps(out: &mut Out) {
    for (k, model) in [eo_props::Model::LampCobra, eo_props::Model::LampBanner].into_iter().enumerate() {
        let src = out.models[model as usize];
        if src.meshes[0] == NONE {
            out.missing.push(format!("pole lamp {model:?}: the light is not cooked"));
            continue;
        }
        let mut ids = [NONE; 3];
        let mut done: Vec<(u32, u32)> = vec![];
        for l in 0..3 {
            let mi = src.meshes[l];
            if mi == NONE {
                continue;
            }
            if let Some(&(_, id)) = done.iter().find(|d| d.0 == mi) {
                ids[l] = id;
                continue;
            }
            let g = out.meshes[mi as usize];
            let keep = |first: u32, count: u32| -> Vec<u32> {
                out.i[first as usize..(first + count) as usize]
                    .chunks_exact(3)
                    .filter(|t| t.iter().any(|&v| out.v[(g.base_vertex + v as i32) as usize].pos[1] >= SIGNAL_LAMP_CUT_M))
                    .flatten()
                    .copied()
                    .collect()
            };
            let (opaque, cut) = (keep(g.first, g.count), keep(g.cut_first, g.cut_count));
            let first = out.i.len() as u32;
            out.i.extend_from_slice(&opaque);
            let cut_first = out.i.len() as u32;
            out.i.extend_from_slice(&cut);
            out.meshes.push(GpuPropMesh { first, count: opaque.len() as u32, cut_first, cut_count: cut.len() as u32, base_vertex: g.base_vertex, ..Default::default() });
            ids[l] = out.meshes.len() as u32 - 1;
            done.push((mi, ids[l]));
        }
        let (c, r) = out.sphere(&ids);
        out.models[(SIGNAL_LAMP_BASE + k as u32) as usize] = GpuPropModel { meshes: [ids[0], ids[1], ids[2], NONE], lod: src.lod, center: c, radius: r, cast: src.cast };
        out.sources.push(format!("pole lamp {model:?}: the light's meshes without what lies below {SIGNAL_LAMP_CUT_M} m"));
    }
}

/// The signal poles' models: per finish and part, its three GLBs (each digest-checked) as levels
/// 0..2 on the level-0 file's maps (one texture layer per atlas: the parts of a family and finish
/// share its bytes; the far levels, shared by the finishes, cooked once per atlas).
/// The poles and the arm tube at the code-built ones' level edges, casting into two cascades;
/// the rest at `SIGNAL_HARDWARE_LOD`, casting into the first. A part with a file missing or
/// refused is left out (eo-app then keeps the code-built poles and arms).
fn cook_signal_poles(out: &mut Out, repo: &std::path::Path, sp: &eo_props::signal_poles::SignalPoles, rising_arm_far: bool) {
    use eo_props::signal_poles::{FINISHES, PARTS, Part};
    let mut atlases: Vec<(Vec<u8>, u32)> = vec![]; // (albedo bytes, material)
    let mut cooked: std::collections::HashMap<(String, u32), u32> = std::collections::HashMap::new();
    for (k, lods) in sp.parts.iter().enumerate().take(SIGNAL_POLE_MODELS as usize) {
        let (part, name) = PARTS[k % PARTS.len()];
        let finish = FINISHES[k / PARTS.len()];
        let read: Result<Vec<Glb>, String> = lods.iter().map(|l| read_glb(repo, l).map_err(|e| format!("{} ({e:#})", l.path))).collect();
        let glbs = match read {
            Ok(g) => g,
            Err(e) => {
                out.missing.push(format!("signal pole part {finish} {name}: {e}"));
                continue;
            }
        };
        let albedo = glbs[0].maps[0].as_ref().map(|m| m.2.clone()).unwrap_or_default();
        let m = match atlases.iter().find(|a| a.0 == albedo) {
            Some(a) => a.1,
            None => {
                let g = &glbs[0];
                let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
                let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
                let white = flat_layer([255; 4], ALBEDO_RES);
                let map = |k: usize, res: u32, d: &Vec<u8>| match &g.maps[k] {
                    Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                    None => d.clone(),
                };
                out.layers.push([map(0, ALBEDO_RES, &white), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)]);
                let m = glb_mat(out.materials, out.layers.len() as i32 - 1, g.pom_m);
                atlases.push((albedo, m));
                m
            }
        };
        let mut ids = [0u32; 3];
        for (l, g) in glbs.iter().enumerate() {
            // a file two parts or finishes share is one mesh per atlas (its vertices name the material)
            let key = (lods[l].sha256.clone(), m);
            if let Some(&id) = cooked.get(&key) {
                ids[l] = id;
                continue;
            }
            add_mesh(&mut out.b, m, &g.positions, &g.normals, &g.uvs, &g.indices);
            ids[l] = out.finish();
            cooked.insert(key, ids[l]);
        }
        let (lod, cast) = match part {
            Part::MastPole | Part::PedestalPole | Part::PedPost | Part::ArmTube | Part::MastFoot | Part::MastMid | Part::MastTop => (SIGNAL_POLE_LOD, 2),
            // the level arms at their class's diameter as the tube they replace
            Part::ArmLevel0 | Part::ArmLevel1 | Part::ArmLevel2 | Part::ArmLevel3 | Part::ArmLevel4 | Part::ArmLevel5 | Part::ArmLevel6 => (SIGNAL_POLE_LOD, 2),
            // round 5: the cabinet as far as the poles; the pull box flush with the walk (no shadow)
            Part::Cabinet => (SIGNAL_POLE_LOD, 2),
            Part::PullBox => (PULL_BOX_LOD, 0),
            // (`--no-arm-far` off) the rising arms as far as their poles and heads
            _ if rising_arm_far && eo_props::signal_poles::ARM_RISE_PARTS.contains(&part) => (SIGNAL_POLE_LOD, 2),
            _ => (SIGNAL_HARDWARE_LOD, 1),
        };
        out.set(SIGNAL_POLE_BASE + k as u32, ids, lod, cast, 0.0);
        out.sources.push(format!("signal pole part {finish} {name}: {} (sha256 {})", lods[0].path, &lods[0].sha256[..12]));
    }
}

/// The SFMTA sign plates' models: per inventory face, its three GLBs (each digest-checked) as
/// levels 0..2 on the first file's maps, in the frame of the plate built in code: the plate
/// frame scaled to a unit square centred on the origin (an instance's scale is its plate's
/// size, as for that plate), the post axis `post_radius_m` behind it (the instance stands on
/// the post's face). Normals take the inverse of that scaling (the shader divides them by the
/// instance's). A face with a file missing or refused keeps the plate built in code.
fn cook_sign_models(out: &mut Out, repo: &std::path::Path, signs: &eo_props::sign_models::SignModels) {
    for f in &signs.faces {
        if f.face_index as u32 >= MAX_SIGN_FACES {
            out.missing.push(format!("sign model {}: face {} past MAX_SIGN_FACES", f.face, f.face_index));
            continue;
        }
        let (fw, fh) = (f.frame_m[0] as f32, f.frame_m[1] as f32);
        let post = signs.post_radius_m as f32;
        // a level two variants share (the far one) is cooked once, on the first variant's maps.
        let mut cooked: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        for (wear, v) in f.variants.iter().enumerate().take(SIGN_WEARS as usize) {
            let read: Result<Vec<Glb>, String> = v.lods.iter().map(|l| read_glb(repo, l).map_err(|e| format!("{} ({e:#})", l.path))).collect();
            let glbs = match read {
                Ok(g) => g,
                Err(e) => {
                    out.missing.push(format!("sign model {} {}: {e}", f.face, v.name));
                    continue;
                }
            };
            let g0 = &glbs[0];
            let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
            let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
            let white = flat_layer([255; 4], ALBEDO_RES);
            let map = |k: usize, res: u32, d: &Vec<u8>| match &g0.maps[k] {
                Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                None => d.clone(),
            };
            out.layers.push([map(0, ALBEDO_RES, &white), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)]);
            let m = glb_mat(out.materials, out.layers.len() as i32 - 1, g0.pom_m);
            let mut ids = [0u32; 3];
            for (k, g) in glbs.iter().enumerate() {
                if let Some(&id) = cooked.get(&v.lods[k].sha256) {
                    ids[k] = id;
                    continue;
                }
                let pos: Vec<[f32; 3]> = g.positions.iter().map(|p| [p[0] / fw, (p[1] - fh / 2.0) / fh, p[2] - post]).collect();
                let nrm: Vec<[f32; 3]> = g.normals.iter().map(|n| glam::Vec3::new(n[0] * fw, n[1] * fh, n[2]).normalize_or_zero().to_array()).collect();
                add_mesh(&mut out.b, m, &pos, &nrm, &g.uvs, &g.indices);
                ids[k] = out.finish();
                cooked.insert(v.lods[k].sha256.clone(), ids[k]);
            }
            out.set(sign_model_id(f.face_index as u32, wear as u32), ids, SIGN_MODEL_LOD, 1, 0.0);
            out.sources.push(format!("sign model {} {}: {} (sha256 {})", f.face, v.name, v.lods[0].path, &v.lods[0].sha256[..12]));
        }
    }
}

/// The moored boats: per body, its three GLBs as levels 0..2 (each file digest-checked),
/// on the boats' atlas (one texture layer while the bodies share its bytes, as built).
/// A body with a file missing or refused is left out (its berths stay empty).
fn cook_boats(out: &mut Out, repo: &std::path::Path, bodies: &[eo_props::boats::Body], interiors: &[eo_props::data::StreetProp]) {
    let mut atlases = vec![];
    let mut interior_atlases = vec![];
    for (i, body) in bodies.iter().enumerate().take(eo_props::boats::BODIES.len()) {
        let read: Result<Vec<Glb>, String> = body.lods.iter().map(|l| read_glb(repo, l).map_err(|e| format!("{} ({e:#})", l.path))).collect();
        let glbs = match read {
            Ok(g) => g,
            Err(e) => {
                out.missing.push(format!("boat {}: {e}", body.name));
                continue;
            }
        };
        let m = boat_material(out, &glbs[0].maps, glbs[0].pom_m, &mut atlases);
        let mut ids = [0u32; 3];
        for (k, g) in glbs.iter().enumerate() {
            add_mesh(&mut out.b, m, &g.positions, &g.normals, &g.uvs, &g.indices);
            ids[k] = out.finish();
        }
        let model_id = BOAT_BASE + i as u32;
        out.set(model_id, ids, BOAT_LOD, cascades_for(body.height as f32), 0.0);
        out.sources.push(format!("boat {}: {} (sha256 {})", body.name, body.lods[0].path, &body.lods[0].sha256[..12]));
        let Some(interior) = interiors.get(i) else { continue };
        let g = match read_boat_interior(repo, interior) {
            Ok(g) => g,
            Err(e) => {
                out.missing.push(format!("boat {} interior: {} ({e:#})", body.name, interior.path));
                continue;
            }
        };
        let material = if g.maps == glbs[0].maps && g.pom_m == glbs[0].pom_m { m } else { boat_material(out, &g.maps, g.pom_m, &mut interior_atlases) };
        if let Some(glass) = g.glazing {
            let glass_id = out.materials.len() as u32;
            out.materials.push(glass);
            let b = &mut out.b;
            let base = b.v.len() as u32;
            for k in 0..g.positions.len() {
                b.vert(g.positions[k], g.normals[k], g.uvs[k], [255; 3], material);
            }
            for (_, first, count) in g.parts.iter().filter(|p| p.0 == "Marine glazing") {
                for v in &mut b.v[(base + first) as usize..(base + first + count) as usize] { v.material = glass_id; }
            }
            for tri in g.indices.chunks_exact(3) {
                b.tri(b.v[(base + tri[0]) as usize].material == glass_id, base + tri[0], base + tri[1], base + tri[2]);
            }
        } else {
            add_mesh(&mut out.b, material, &g.positions, &g.normals, &g.uvs, &g.indices);
        }
        let mesh = out.finish();
        if g.glazing.is_some() {
            let geometry = &mut out.meshes[mesh as usize];
            geometry.glass_slot = i as u32 + 1;
            geometry.glass_count = std::mem::take(&mut geometry.cut_count);
        }
        let model = &mut out.models[model_id as usize];
        model.meshes[3] = mesh;
        model.lod[2] = BOAT_INTERIOR_EDGE_M;
        out.sources.push(format!("boat {} interior: {} (sha256 {})", body.name, interior.path, &interior.sha256[..12]));
    }
}

/// Check that a walkable hull can be cooked before enabling its collision layout.
pub fn verify_boat_interior(repo: &std::path::Path, model: &eo_props::data::StreetProp) -> anyhow::Result<()> {
    read_boat_interior(repo, model).map(|_| ())
}

fn read_boat_interior(repo: &std::path::Path, model: &eo_props::data::StreetProp) -> anyhow::Result<Glb> {
    let glb = read_glb(repo, model)?;
    anyhow::ensure!(glb.maps.iter().all(Option::is_some), "boat interior needs embedded albedo, normal and metallic-roughness maps");
    anyhow::ensure!(glb.indices.len() >= 3 && glb.indices.len() % 3 == 0, "boat interior needs indexed triangle geometry");
    anyhow::ensure!(model.triangles.is_none_or(|count| count == (glb.indices.len() / 3) as u64), "boat interior triangle count differs from provenance");
    Ok(glb)
}

type BoatMaps = [Option<(usize, usize, Vec<u8>)>; 3];
type BoatAtlasKey = [Option<(usize, usize, [u8; 32])>; 3];

fn boat_material(out: &mut Out, maps: &BoatMaps, pom_m: f32, atlases: &mut Vec<(BoatAtlasKey, u32)>) -> u32 {
    use sha2::Digest;
    // Hulls can share paint colours while differing in polished fittings or relief.
    let key: BoatAtlasKey = maps.each_ref().map(|map| {
        map.as_ref().map(|(w, h, rgb)| (*w, *h, sha2::Sha256::digest(rgb).into()))
    });
    if let Some((_, material)) = atlases.iter().find(|(other, id)| *other == key && out.materials[*id as usize].thin_absorption == pom_m) {
        return *material;
    }
    let map = |k: usize, res: u32, fallback: [u8; 4]| match &maps[k] {
        Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
        None => flat_layer(fallback, res),
    };
    out.layers.push([map(0, ALBEDO_RES, [255; 4]), map(1, AUX_RES, [128, 128, 255, 255]), map(2, AUX_RES, [255, 255, 0, 255])]);
    let material = glb_mat(out.materials, out.layers.len() as i32 - 1, pom_m);
    atlases.push((key, material));
    material
}

struct PlateSpec {
    w: f32,
    h: f32,
    y: f32,
    x: f32,
    band: Option<String>,
    fill: Option<String>,
    rules: u32,
}

/// `signPlateParts`: a white field (or `fill`), a coloured band across the head, dark rules.
#[allow(clippy::too_many_arguments)]
fn sign_plate(b: &mut Builder, m: u32, p: &PlateSpec, face_z: f32, plate: [u8; 3], back: [u8; 3], rule: [u8; 3], band_col: &dyn Fn(&str) -> [u8; 3]) {
    let t = 0.012;
    let field = p.fill.as_deref().map(band_col).unwrap_or(plate);
    // The front face takes the field colour, the rest the bare back.
    let from = b.v.len();
    b.cuboid([p.x - p.w / 2.0, p.y - p.h / 2.0, face_z], [p.x + p.w / 2.0, p.y + p.h / 2.0, face_z + t], back, m);
    for v in &mut b.v[from..] {
        if v.normal[2] > 100 {
            v.color = [field[0], field[1], field[2], 255];
        }
    }
    let front = face_z + t + 0.002;
    if let Some(band) = &p.band {
        let bh = p.h * 0.26;
        b.cuboid([-(p.w - 0.024) / 2.0, p.y + p.h / 2.0 - bh - 0.016, front - 0.002], [(p.w - 0.024) / 2.0, p.y + p.h / 2.0 - 0.016, front + 0.002], band_col(band), m);
    }
    let top = p.y + p.h / 2.0 - if p.band.is_some() { p.h * 0.34 } else { 0.05 };
    for k in 0..p.rules {
        let w = p.w - 0.08 - k as f32 * 0.05;
        let y = top - 0.055 - k as f32 * 0.075;
        b.cuboid([-w / 2.0, y - 0.0085, front - 0.0015], [w / 2.0, y + 0.0085, front + 0.0015], rule, m);
    }
}

/// An ez-tree street form into the builder: bark opaque, leaves alpha-tested,
/// vertex colours (linear tint x tone) to sRGB, UV v flipped (rows top first),
/// and a wind weight per vertex (height fraction; leaves more than wood).
fn tree_mesh(b: &mut Builder, m: &eo_props::eztree::EzMesh, m_bark: u32, m_leaf: u32) {
    tree_mesh_bark(b, m, m_bark, m_leaf, f32::INFINITY);
}

/// `tree_mesh` keeping only the bark under `bark_to` of the build's height (a far
/// level: its limbs are hidden in the leaves; 0 keeps none, a shrub's stems).
pub(crate) fn tree_mesh_bark(b: &mut Builder, m: &eo_props::eztree::EzMesh, m_bark: u32, m_leaf: u32, bark_to: f32) {
    let base = b.v.len() as u32;
    let height = m.positions.iter().map(|p| p[1]).fold(1.0f32, f32::max);
    for k in 0..m.positions.len() {
        let leaf = m.part.get(k).copied().unwrap_or(0) != 0;
        let c = m.colors.get(k).copied().unwrap_or([1.0; 3]);
        let uv = m.uvs.get(k).copied().unwrap_or([0.0; 2]);
        let id = b.vert(m.positions[k], m.normals[k], [uv[0], 1.0 - uv[1]], [to_srgb8(c[0]), to_srgb8(c[1]), to_srgb8(c[2])], if leaf { m_leaf } else { m_bark });
        let f = (m.positions[k][1] / height).clamp(0.0, 1.0);
        let w = if leaf { 0.15 + 0.85 * f.powf(1.5) } else { 0.6 * f * f };
        b.v[id as usize].pad = w.to_bits();
    }
    let cut = bark_to * height;
    for t in m.indices.chunks_exact(3) {
        let leaf = t.iter().any(|&v| m.part.get(v as usize).copied().unwrap_or(0) != 0);
        if !leaf && t.iter().any(|&v| m.positions[v as usize][1] > cut) {
            continue;
        }
        b.tri(leaf, base + t[0], base + t[1], base + t[2]);
    }
}

/// An arbor form into the builder (props_lib2/arbor_models.rs), as `tree_mesh_bark` takes a
/// mesh (the same vertices, triangles, wind weights and bark cut) plus the vegetation's channels
/// from the form's side channels (eo-props `arbor::SideChannels`, spec 5.5): a leaf vertex's
/// card id in its colour's alpha (255 for wood), its crown bake's sky visibility in its normal's
/// w (0: no bake), and its card's layer slot choosing its leaf material from `m_leaf` (slot 0
/// the first; a slot past the slice takes its last).
pub(crate) fn arbor_mesh(b: &mut Builder, f: &eo_props::arbor::ArborForm, m_bark: u32, m_leaf: &[u32], bark_to: f32) {
    let m = &f.mesh;
    let s = &f.side;
    let base = b.v.len() as u32;
    let height = m.positions.iter().map(|p| p[1]).fold(1.0f32, f32::max);
    for k in 0..m.positions.len() {
        let leaf = m.part.get(k).copied().unwrap_or(0) != 0;
        let c = m.colors.get(k).copied().unwrap_or([1.0; 3]);
        let uv = m.uvs.get(k).copied().unwrap_or([0.0; 2]);
        let card = if leaf { s.card_id.get(k).copied().unwrap_or(eo_props::arbor::NO_CARD) } else { eo_props::arbor::NO_CARD };
        let n_w = if leaf { s.vis_sky.get(k).copied().unwrap_or(0).min(127) as i8 } else { 0 };
        let slot = s.layer.get(k).copied().unwrap_or(0) as usize;
        let mat = if leaf { m_leaf.get(slot).or(m_leaf.last()).copied().unwrap_or(m_bark) } else { m_bark };
        let id = b.vert_rgba(m.positions[k], m.normals[k], n_w, [uv[0], 1.0 - uv[1]], [to_srgb8(c[0]), to_srgb8(c[1]), to_srgb8(c[2]), card], mat);
        let y = (m.positions[k][1] / height).clamp(0.0, 1.0);
        let w = if leaf { 0.15 + 0.85 * y.powf(1.5) } else { 0.6 * y * y };
        b.v[id as usize].pad = w.to_bits();
    }
    let cut = bark_to * height;
    for t in m.indices.chunks_exact(3) {
        let leaf = t.iter().any(|&v| m.part.get(v as usize).copied().unwrap_or(0) != 0);
        if !leaf && t.iter().any(|&v| m.positions[v as usize][1] > cut) {
            continue;
        }
        b.tri(leaf, base + t[0], base + t[1], base + t[2]);
    }
}

/// A crown core's material flag (props_draw.wgsl `PR_CROWN`: the leaves drawn on the hull).
pub const P_CROWN: u32 = 1 << 26;

/// The street trees' near ring: their near form to here, the window form past it.
pub(crate) const TREE_NEAR_M: f32 = 70.0;

/// The vegetation atlas's mean linear colour per cell (the ez-tree export's cells, by
/// name) over the texels whose alpha passes `alpha_test`, the texels a leaf card shows;
/// None if the atlas or the export does not load. Measured at cook time, so it follows
/// the atlas the library is keyed on (`CrownCores`, and coyote brush's near leaves,
/// vegetation_models/shrub_leaves.rs).
pub(crate) fn atlas_cell_means(repo: &std::path::Path, js: &JsProps, alpha_test: f32) -> Option<std::collections::HashMap<String, [f32; 3]>> {
    let atlas = &js.consts["vegetationAtlas"];
    let path = repo.join("public").join(atlas["url"].as_str().unwrap_or("assets/vegetation/ez-vegetation-atlas-v1.png"));
    let img = crate::props_lib::read_vegetation_atlas(&path, |_| {});
    let (Ok(d), Ok((w, h, rgba))) = (eo_props::eztree::EzData::get(), img) else { return None };
    let mut leaf_mean = std::collections::HashMap::new();
    for (name, c) in &d.cells {
        // UVs y-up; the PNG rows top first.
        let (x0, x1) = ((c.u0 * w as f64) as usize, ((c.u1 * w as f64) as usize).min(w));
        let (y0, y1) = (((1.0 - c.v1) * h as f64) as usize, (((1.0 - c.v0) * h as f64) as usize).min(h));
        let (mut s, mut n) = ([0f64; 3], 0f64);
        for y in y0..y1 {
            for x in x0..x1 {
                let p = &rgba[(y * w + x) * 4..][..4];
                if p[3] as f32 / 255.0 >= alpha_test {
                    for k in 0..3 {
                        s[k] += lin(p[k]) as f64;
                    }
                    n += 1.0;
                }
            }
        }
        if n > 0.0 {
            leaf_mean.insert(name.clone(), [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]);
        }
    }
    Some(leaf_mean)
}

/// `--tree-crowns` (`LibExtras::tree_crowns`): the crown core of a window or
/// far form (`eo_props::eztree::crown_core`) on the atlas's white cell in its
/// own material (`P_CROWN`: props_draw.wgsl draws its leaves and frays its
/// outline, so it is in the cutout part; props_shadow.wgsl dapples its
/// shadow), its colour the cards' tint times the mean of the species' leaf cell
/// over the texels that pass the alpha test, so the core is the colour the
/// cards are where they stand. Leafless species take none.
struct CrownCores {
    material: u32,
    /// Mean linear colour of the opaque texels, by atlas cell.
    leaf_mean: std::collections::HashMap<String, [f32; 3]>,
    /// The white cell's centre (rows top first, as `tree_mesh` writes UVs).
    white_uv: [f32; 2],
}

impl CrownCores {
    /// The core's roughness (the leaf cards' material has 0.7; a mass of leaves seen whole is duller).
    const ROUGHNESS: f32 = 0.85;

    fn new(repo: &std::path::Path, js: &JsProps, alpha_test: f32, materials: &mut Vec<PropMaterial>) -> Self {
        // the big array's layer 0, the vegetation atlas (its white cell). params.w: the
        // distance (to the trunk) inside which the core casts no sun shadow (props_shadow.wgsl):
        // a tree there draws its near form, whose cards cast their own, and its sun-cascade
        // caster, the window form, would shade them as a solid crown.
        let material = push_mat(materials, [255; 3], Self::ROUGHNESS, 0.0, P_TEX | P_BIG | P_CROWN, 0);
        materials[material as usize].params[3] = TREE_NEAR_M;
        let mut leaf_mean = std::collections::HashMap::new();
        let mut white_uv = [0.5, 0.5];
        if let (Ok(d), Some(means)) = (eo_props::eztree::EzData::get(), atlas_cell_means(repo, js, alpha_test)) {
            leaf_mean = means;
            if let Some(c) = d.cells.get("white") {
                white_uv = [((c.u0 + c.u1) / 2.0) as f32, 1.0 - ((c.v0 + c.v1) / 2.0) as f32];
            }
        }
        CrownCores { material, leaf_mean, white_uv }
    }

    /// Add the core of `form` (form `k`: 1 window, 2 far) of `species` to the builder's cutout part.
    fn add(&self, b: &mut Builder, species: &str, form: &eo_props::eztree::EzMesh, k: usize) {
        let Ok(sp) = eo_props::eztree::ez_species(species) else { return };
        if !sp.crown_cover {
            return;
        }
        let sub = if k == 1 { eo_props::eztree::crown::WINDOW_SUBDIVISIONS } else { eo_props::eztree::crown::FAR_SUBDIVISIONS };
        let core = eo_props::eztree::crown_core(form, sub, eo_props::eztree::crown::INSET);
        let mean = self.leaf_mean.get(&sp.leaf).copied().unwrap_or([1.0; 3]);
        // the form's height, for the sway weight (as `tree_mesh` takes it).
        let height = form.positions.iter().map(|p| p[1]).fold(1.0f32, f32::max);
        let base = b.v.len() as u32;
        for (i, p) in core.positions.iter().enumerate() {
            let c = core.colors[i];
            let col = [to_srgb8(c[0] * mean[0]), to_srgb8(c[1] * mean[1]), to_srgb8(c[2] * mean[2])];
            let id = b.vert(*p, core.normals[i], self.white_uv, col, self.material);
            let f = (p[1] / height).clamp(0.0, 1.0);
            b.v[id as usize].pad = (0.15 + 0.85 * f.powf(1.5)).to_bits();
        }
        // the cutout part: its outline frays into leaves (props_draw.wgsl `pr_crown_edge`).
        for t in core.indices.chunks_exact(3) {
            b.tri(true, base + t[0], base + t[1], base + t[2]);
        }
    }
}

// ================================================================ stand-ins for absent GLBs
//
// The street-prop GLBs cannot be redistributed, so a checkout may lack some of
// them. Each kind whose GLB is absent is built here instead: a procedural model of
// the San Francisco design at the GLB's dimensions (`STREET_PROP_ASSETS_V1`
// `dimensionsM`, quoted per kind), in three levels like the other procedural
// kinds (near: full detail; mid: the silhouette and the main colour breaks, which
// is also what the near sun cascade casts; far: a few prisms). Vertex colours
// carry the paint, and the parts that stand on the footway take a band of road
// dirt near the ground (`dirt`). The GLB, when present, is drawn instead and none
// of this runs (no stand-in material is pushed either).

use glam::{Quat, Vec3};

/// The stand-ins' materials: `cook_extras`' three plain responses and galvanised
/// steel, glass and a satin finish, pushed on the first stand-in built.
#[derive(Clone, Copy)]
struct PMats {
    paint: u32,
    metal: u32,
    matte: u32,
    galv: u32,
    glass: u32,
    satin: u32,
    iron: u32,
    bronze: u32,
    wood: u32,
    concrete: u32,
}

impl PMats {
    fn push(v: &mut Vec<PropMaterial>, paint: u32, metal: u32, matte: u32) -> Self {
        let white = [255u8; 3];
        if !(crate::pbr_pipeline::tag_materials() || crate::pbr_pipeline::smooth_uv()) {
            // Default `medium` keeps the exact baseline material slots with zero extra entries.
            return PMats {
                paint,
                metal,
                matte,
                galv: push_mat(v, white, 0.55, 0.2, 0, 0),
                glass: push_mat(v, white, 0.1, 0.0, 0, 0),
                satin: push_mat(v, white, 0.4, 0.0, 0, 0),
                iron: paint,
                bronze: metal,
                wood: matte,
                concrete: matte,
            };
        }
        // (`--tag-materials` / `--smooth-uv`) Semantic surface-tagged stand-in materials so every
        // procedural street-furniture substrate automatically binds its matched CC0 scan & aging profile.
        PMats {
            paint: push_mat(v, white, 0.62, 0.05, surface_tag_flags(SURFACE_TAG_PAINTED_METAL), 0),
            metal: push_mat(v, white, 0.45, 0.72, surface_tag_flags(SURFACE_TAG_BARE_METAL), 0),
            matte,
            galv: push_mat(v, white, 0.55, 0.35, surface_tag_flags(SURFACE_TAG_BARE_METAL), 0),
            glass: push_mat(v, white, 0.1, 0.0, surface_tag_flags(SURFACE_TAG_EMISSIVE_GLASS), 0),
            satin: push_mat(v, white, 0.42, 0.05, surface_tag_flags(SURFACE_TAG_PAINTED_METAL), 0),
            iron: push_mat(v, white, 0.64, 0.08, surface_tag_flags(SURFACE_TAG_CAST_IRON), 0),
            bronze: push_mat(v, white, 0.42, 0.78, surface_tag_flags(SURFACE_TAG_BRONZE_COPPER), 0),
            wood: push_mat(v, white, 0.84, 0.0, surface_tag_flags(SURFACE_TAG_WOOD), 0),
            concrete: push_mat(v, white, 0.88, 0.0, surface_tag_flags(SURFACE_TAG_STONE_CONCRETE), 0),
        }
    }
}

/// What the stand-ins read beyond the kind: the district light heads
/// (`LAMP_HEAD`, furniture-js) so a luminaire sits where its light is, the
/// vehicle signal head's half height (`signalHardware`), the distribution pole's
/// wire seats and hardware floor (overhead-js `utilityPole`).
#[derive(Clone, Debug)]
pub(crate) struct StandInCtx {
    /// District head: height over the foot and reach toward the street (local -z), m.
    pub district: [f32; 2],
    /// Historic column head height, m.
    pub column: f32,
    pub head_half: f32,
    /// Distribution pole: height, lowest hardware, crossarm length, and per crossarm (min x, max x, seat y, seat z).
    pub pole: [f32; 3],
    pub arms: Vec<[f32; 4]>,
}

impl StandInCtx {
    /// The values above from the JS exports. Each falls back to the export's own value
    /// (quoted) when an export does not load, so a stand-in is never left out.
    pub(crate) fn load(js: &JsProps, oh: Option<&eo_props::overhead::OverheadJs>) -> Self {
        let f = eo_props::furniture::data::FurnitureJs::load().ok();
        let head = |k: &str, d: [f64; 2]| f.as_ref().and_then(|f| f.consts.lamp_head.get(k).map(|h| [h.height_m, h.reach_m])).unwrap_or(d);
        let d = head("district", [7.4, 2.9]);
        let c = head("column", [5.12, 0.0]);
        let up = oh.map(|o| o.consts["utilityPole"].clone()).unwrap_or_default();
        let num = |k: &str, dflt: f64| up[k].as_f64().unwrap_or(dflt) as f32;
        let mut arms: Vec<[f32; 4]> = oh.map(|o| o.crossarms().into_iter().map(|a| a.map(|v| v as f32)).collect()).unwrap_or_default();
        if arms.is_empty() {
            arms = vec![[-0.9323, 0.9543, 11.4978, -0.2137], [-0.9178, 0.9543, 10.7867, -0.1485]];
        }
        StandInCtx {
            district: [d[0] as f32, d[1] as f32],
            column: c[0] as f32,
            head_half: js.try_num("signalHardware", "headHalfHeightM").unwrap_or(0.53) as f32,
            pole: [num("heightM", 11.73), num("hardwareFromM", 8.668), num("crossarmM", 2.438)],
            arms,
        }
    }
}

// ---------------------------------------------------------------- the stand-ins' modelling kit

fn hex(h: &str) -> [u8; 3] {
    srgb_hex(h)
}

/// A colour scaled in linear light.
fn shade(c: [u8; 3], k: f32) -> [u8; 3] {
    [to_srgb8(lin(c[0]) * k), to_srgb8(lin(c[1]) * k), to_srgb8(lin(c[2]) * k)]
}

/// Facets of a round part at a level (near count, half at mid, a third far).
fn fa(level: usize, near: u32) -> u32 {
    if crate::pbr_pipeline::edge_bevel() {
        return match level {
            0 => (near * 2).clamp(24, 40),
            1 => (near * 2 / 3).clamp(8, 22),
            _ => (near / 3).clamp(4, 12),
        };
    }
    match level {
        0 => near,
        1 => (near / 2).max(6),
        _ => (near / 3).max(4),
    }
}

fn v3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Heights (model metres) where the sides of a part standing on the footway are cut,
/// so the base dirt has vertices to fade over.
const DIRT_CUTS: [f32; 2] = [0.1, 0.32];

/// A surface of revolution's options: `facet` gives flat faces (an octagonal
/// plinth), `flutes` > 0 cuts that many round flutes `flute` deep (a fraction of the
/// radius), `square` > 2 makes the section a superellipse of that exponent (a
/// rounded square), `phase` turns the first facet, `open` leaves the ends uncapped.
#[derive(Clone, Copy)]
struct Turn {
    sides: u32,
    facet: bool,
    flutes: u32,
    flute: f32,
    square: f32,
    phase: f32,
    open: bool,
}

impl Turn {
    fn round(sides: u32) -> Self {
        Turn { sides, facet: false, flutes: 0, flute: 0.0, square: 0.0, phase: 0.0, open: false }
    }
    fn facets(sides: u32) -> Self {
        Turn { sides, facet: true, flutes: 0, flute: 0.0, square: 0.0, phase: std::f32::consts::PI / sides as f32, open: false }
    }
    fn fluted(sides: u32, flutes: u32, flute: f32) -> Self {
        Turn { sides, facet: false, flutes, flute, square: 0.0, phase: 0.0, open: false }
    }
    fn squared(sides: u32, square: f32) -> Self {
        Turn { sides, facet: false, flutes: 0, flute: 0.0, square, phase: std::f32::consts::FRAC_PI_4, open: false }
    }
    /// The radius factor at angle `a`.
    fn factor(&self, a: f32) -> f32 {
        let mut f = 1.0;
        if self.flutes > 0 {
            f *= 1.0 - self.flute * (0.5 - 0.5 * (self.flutes as f32 * a).cos());
        }
        if self.square > 2.0 {
            let (s, c) = a.sin_cos();
            // Superellipse |x|^p + |z|^p = 1: the radius is the half-width across the flats.
            f *= (c.abs().powf(self.square) + s.abs().powf(self.square)).powf(-1.0 / self.square);
        }
        f
    }
}

/// Insert smooth micro-bevel fillets at every sharp `kp(...)` profile corner (`smooth < 0.5`)
/// and refine coarse curved smooth arcs (`smooth >= 0.5` segments with tangent turn > 16 deg)
/// via circular-arc-matched cubic Hermite interpolation so turned domes, bells, collars,
/// hydrants, and bollards catch real rim highlights with genuinely smooth silhouettes (`--edge-bevel`).
fn bevel_profile(prof: &[[f32; 3]]) -> Vec<[f32; 3]> {
    bevel_profile_ex(prof, true)
}

fn bevel_profile_ex(prof: &[[f32; 3]], refine_arcs: bool) -> Vec<[f32; 3]> {
    let n = prof.len();
    if n < 3 {
        return prof.to_vec();
    }
    // Step A: micro-bevel sharp `kp(...)` corners while tracking originally smooth vertices
    // and marking inserted micro-bevel chamfer spans so Step B only refines authored curved arcs.
    let mut stage: Vec<([f32; 3], bool, bool)> = Vec::with_capacity(n * 2);
    stage.push((prof[0], prof[0][2] >= 0.5, false));
    for i in 1..n - 1 {
        let p0 = prof[i - 1];
        let p1 = prof[i];
        let p2 = prof[i + 1];
        if p1[2] < 0.5 && p1[0] > 0.012 {
            let d0 = [p1[0] - p0[0], p1[1] - p0[1]];
            let d1 = [p2[0] - p1[0], p2[1] - p1[1]];
            let l0 = d0[0].hypot(d0[1]);
            let l1 = d1[0].hypot(d1[1]);
            if l0 > 0.008 && l1 > 0.008 {
                let dot = (d0[0] * d1[0] + d0[1] * d1[1]) / (l0 * l1);
                if dot < 0.94 {
                    let b0 = (l0 * 0.22).min(0.011);
                    let b1 = (l1 * 0.22).min(0.011);
                    stage.push(([p1[0] - d0[0] / l0 * b0, p1[1] - d0[1] / l0 * b0, 1.0], false, true));
                    stage.push(([p1[0] + d1[0] / l1 * b1, p1[1] + d1[1] / l1 * b1, 1.0], false, false));
                    continue;
                }
            }
        }
        stage.push((p1, p1[2] >= 0.5, false));
    }
    stage.push((prof[n - 1], prof[n - 1][2] >= 0.5, false));

    if !refine_arcs || stage.len() < 3 {
        return stage.into_iter().map(|(p, _, _)| p).collect();
    }

    // Step B: refine coarse smooth arcs (`> 16 deg` total tangent turn) with cubic Hermite
    // curves whose tangent scale matches a circular arc's midpoint sagitta (`L / cos^2(dev / 4)`).
    let m = stage.len();
    let dir = |a: [f32; 3], b: [f32; 3]| -> Option<([f32; 2], f32)> {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l = dx.hypot(dy);
        (l > 1e-5).then_some(([dx / l, dy / l], l))
    };
    let smooth_tan = |idx: usize, fallback: [f32; 2]| -> [f32; 2] {
        if idx == 0 || idx + 1 >= m || stage[idx].0[2] < 0.5 {
            return fallback;
        }
        let (Some((d_prev, _)), Some((d_next, _))) = (dir(stage[idx - 1].0, stage[idx].0), dir(stage[idx].0, stage[idx + 1].0)) else {
            return fallback;
        };
        if d_prev[0] * d_next[0] + d_prev[1] * d_next[1] <= 0.1 {
            return fallback;
        }
        let sx = d_prev[0] + d_next[0];
        let sy = d_prev[1] + d_next[1];
        let sl = sx.hypot(sy);
        if sl > 1e-5 { [sx / sl, sy / sl] } else { fallback }
    };
    let end_tan_from_other = |pt: [f32; 3], chord: [f32; 2], other_t: [f32; 2]| -> [f32; 2] {
        if pt[0] <= 1e-4 {
            // Horizontal pole tangent for dome caps; keep chord for steep spires.
            return if chord[0].abs() > 0.25 { [chord[0].signum(), 0.0] } else { chord };
        }
        let dc = other_t[0] * chord[0] + other_t[1] * chord[1];
        let mut tx = 2.0 * dc * chord[0] - other_t[0];
        let mut ty = 2.0 * dc * chord[1] - other_t[1];
        if ty * chord[1] < 0.0 {
            ty = 0.0;
        }
        let tl = tx.hypot(ty);
        if tl <= 1e-5 {
            return chord;
        }
        tx /= tl;
        ty /= tl;
        let dot = (tx * chord[0] + ty * chord[1]).clamp(-1.0, 1.0);
        if dot < 0.57 {
            let sx = tx + chord[0];
            let sy = ty + chord[1];
            let sl = sx.hypot(sy);
            if sl > 1e-5 { [sx / sl, sy / sl] } else { chord }
        } else {
            [tx, ty]
        }
    };

    const MIN_TURN_RAD: f32 = 16.0 * std::f32::consts::PI / 180.0;
    const TARGET_STEP_RAD: f32 = 14.0 * std::f32::consts::PI / 180.0;

    let mut out = Vec::with_capacity(m * 2);
    out.push(stage[0].0);
    for k in 0..m - 1 {
        let (p0, s0, is_fillet) = stage[k];
        let (p1, s1, _) = stage[k + 1];
        if !is_fillet && (s0 || s1) {
            if let Some((chord, len)) = dir(p0, p1) {
                if len > 0.008 {
                    let mut t0 = smooth_tan(k, chord);
                    let mut t1 = smooth_tan(k + 1, chord);
                    if p0[2] < 0.5 {
                        t0 = end_tan_from_other(p0, chord, t1);
                    }
                    if p1[2] < 0.5 {
                        t1 = end_tan_from_other(p1, chord, t0);
                    }
                    let dot0 = (t0[0] * chord[0] + t0[1] * chord[1]).clamp(-1.0, 1.0);
                    let dot1 = (t1[0] * chord[0] + t1[1] * chord[1]).clamp(-1.0, 1.0);
                    let dev = dot0.acos() + dot1.acos();
                    if dot0 > 0.25 && dot1 > 0.25 && dev > MIN_TURN_RAD {
                        let steps = (dev / TARGET_STEP_RAD).ceil().clamp(2.0, 4.0) as usize;
                        let cos_q = (0.25 * dev.min(2.0)).cos().max(0.75);
                        let scale = len / (cos_q * cos_q);
                        let (y_lo, y_hi) = (p0[1].min(p1[1]), p0[1].max(p1[1]));
                        for s in 1..steps {
                            let u = s as f32 / steps as f32;
                            let u2 = u * u;
                            let u3 = u2 * u;
                            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                            let h10 = u3 - 2.0 * u2 + u;
                            let h01 = -2.0 * u3 + 3.0 * u2;
                            let h11 = u3 - u2;
                            let r = (h00 * p0[0] + h10 * scale * t0[0] + h01 * p1[0] + h11 * scale * t1[0]).max(0.0);
                            let y = (h00 * p0[1] + h10 * scale * t0[1] + h01 * p1[1] + h11 * scale * t1[1]).clamp(y_lo, y_hi);
                            out.push([r, y, 1.0]);
                        }
                    }
                }
            }
        }
        out.push(p1);
    }
    out
}

/// A surface of revolution about +Y through `at`: `prof` is (radius, y, smooth) bottom
/// up, and the normal breaks at a point whose smooth value is 0. Caps close an end
/// whose radius is above zero.
fn turn(b: &mut Builder, m: u32, prof: &[[f32; 3]], t: Turn, col: [u8; 3], at: Vec3) {
    let bevel_on = crate::pbr_pipeline::edge_bevel();
    let prof_buf: Vec<[f32; 3]>;
    let prof: &[[f32; 3]] = if bevel_on {
        prof_buf = bevel_profile_ex(prof, t.sides >= 20);
        &prof_buf
    } else {
        prof
    };
    let n = prof.len();
    if n < 2 || t.sides < 3 {
        return;
    }
    let seg: Vec<[f32; 2]> = prof
        .windows(2)
        .map(|w| {
            let (dr, dy) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
            let l = (dr * dr + dy * dy).sqrt().max(1e-6);
            [dy / l, -dr / l]
        })
        .collect();
    // Cumulative profile arc length for metric UVs when `--edge-bevel` is enabled.
    let mut arc_v = Vec::with_capacity(n);
    arc_v.push(0.0f32);
    for w in prof.windows(2) {
        let dl = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        arc_v.push(arc_v.last().copied().unwrap_or(0.0) + dl);
    }
    let mix = |a: [f32; 2], c: [f32; 2]| {
        let s = [a[0] + c[0], a[1] + c[1]];
        let l = (s[0] * s[0] + s[1] * s[1]).sqrt().max(1e-6);
        [s[0] / l, s[1] / l]
    };
    let ang = |i: u32| t.phase + i as f32 / t.sides as f32 * std::f32::consts::TAU;
    let point = |p: [f32; 3], a: f32| {
        let (s, c) = a.sin_cos();
        let f = t.factor(a);
        at + v3(c * p[0] * f, p[1], s * p[0] * f)
    };
    let normal = |nn: [f32; 2], a: f32| {
        // The section's outward normal at `a` (from the radius factor's slope), tilted by the profile.
        let e = 1e-3;
        let (s, c) = a.sin_cos();
        let f = t.factor(a);
        let df = (t.factor(a + e) - t.factor(a - e)) / (2.0 * e);
        let h = (v3(c, 0.0, s) - v3(-s, 0.0, c) * (df / f.max(1e-3))).normalize_or_zero();
        (h * nn[0] + Vec3::Y * nn[1]).normalize_or(Vec3::Y)
    };
    for k in 0..n - 1 {
        if prof[k][0] <= 1e-5 && prof[k + 1][0] <= 1e-5 {
            continue;
        }
        let na = if prof[k][2] > 0.5 && k > 0 { mix(seg[k - 1], seg[k]) } else { seg[k] };
        let nb = if prof[k + 1][2] > 0.5 && k + 1 < n - 1 { mix(seg[k], seg[k + 1]) } else { seg[k] };
        let r_mid = (prof[k][0] + prof[k + 1][0]) * 0.5;
        let circ = std::f32::consts::TAU * r_mid.max(0.05);
        for i in 0..t.sides {
            let (a0, a1) = (ang(i), ang(i + 1));
            if bevel_on && t.facet && r_mid > 0.03 {
                // Architectural faceted cast-iron plinth (e.g. octagonal lamppost base):
                // keep the main flat face crisp with face-weighted normal `am`, and insert
                // a smooth normal-interpolated chamfer strip at every vertical corner arris.
                let da = a1 - a0;
                let frac = 0.085f32;
                let p0a = point(prof[k], a0);
                let p0b = point(prof[k], a1);
                let p1a = point(prof[k + 1], a0);
                let p1b = point(prof[k + 1], a1);
                let f00 = p0a.lerp(p0b, frac);
                let f01 = p0a.lerp(p0b, 1.0 - frac);
                let f10 = p1a.lerp(p1b, frac);
                let f11 = p1a.lerp(p1b, 1.0 - frac);
                let am = (a0 + a1) * 0.5;
                let am_next = (a1 + ang(i + 2)) * 0.5;
                let p0c = point(prof[k], ang(i + 2));
                let p1c = point(prof[k + 1], ang(i + 2));
                let n00 = p0b.lerp(p0c, frac);
                let n10 = p1b.lerp(p1c, frac);
                let (u0, u1) = crate::props_lib::metric_uv_span(
                    (i as f32 + frac) / t.sides as f32 * circ,
                    (i as f32 + 1.0 - frac) / t.sides as f32 * circ,
                );
                let (u1c, u2c) = crate::props_lib::metric_uv_span(
                    (i as f32 + 1.0 - frac) / t.sides as f32 * circ,
                    (i as f32 + 1.0 + frac) / t.sides as f32 * circ,
                );
                let (v0, v1) = crate::props_lib::metric_uv_span(arc_v[k], arc_v[k + 1]);
                let _ = da;
                // Flat main facet (face-weighted normal = `am`)
                let base = b.v.len() as u32;
                b.vert(f00.to_array(), normal(na, am).to_array(), [u0, v0], col, m);
                b.vert(f01.to_array(), normal(na, am).to_array(), [u1, v0], col, m);
                b.vert(f11.to_array(), normal(nb, am).to_array(), [u1, v1], col, m);
                b.vert(f10.to_array(), normal(nb, am).to_array(), [u0, v1], col, m);
                b.tri(false, base, base + 1, base + 2);
                b.tri(false, base, base + 2, base + 3);
                // Smooth beveled corner strip from facet `i` -> facet `i+1`
                let cbase = b.v.len() as u32;
                b.vert(f01.to_array(), normal(na, am).to_array(), [u1c, v0], col, m);
                b.vert(n00.to_array(), normal(na, am_next).to_array(), [u2c, v0], col, m);
                b.vert(n10.to_array(), normal(nb, am_next).to_array(), [u2c, v1], col, m);
                b.vert(f11.to_array(), normal(nb, am).to_array(), [u1c, v1], col, m);
                b.tri(false, cbase, cbase + 1, cbase + 2);
                b.tri(false, cbase, cbase + 2, cbase + 3);
                continue;
            }
            let (n0, n1) = if t.facet { ((a0 + a1) * 0.5, (a0 + a1) * 0.5) } else { (a0, a1) };
            let (uv00, uv10, uv11, uv01) = if bevel_on {
                let (u0, u1) = crate::props_lib::metric_uv_span(i as f32 / t.sides as f32 * circ, (i + 1) as f32 / t.sides as f32 * circ);
                let (v0, v1) = crate::props_lib::metric_uv_span(arc_v[k], arc_v[k + 1]);
                ([u0, v0], [u1, v0], [u1, v1], [u0, v1])
            } else {
                ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2])
            };
            let base = b.v.len() as u32;
            b.vert(point(prof[k], a0).to_array(), normal(na, n0).to_array(), uv00, col, m);
            b.vert(point(prof[k], a1).to_array(), normal(na, n1).to_array(), uv10, col, m);
            b.vert(point(prof[k + 1], a1).to_array(), normal(nb, n1).to_array(), uv11, col, m);
            b.vert(point(prof[k + 1], a0).to_array(), normal(nb, n0).to_array(), uv01, col, m);
            b.tri(false, base, base + 1, base + 2);
            b.tri(false, base, base + 2, base + 3);
        }
    }
    let cap_uv = |pt: Vec3, r: f32| -> [f32; 2] {
        if !bevel_on {
            return [0.0; 2];
        }
        let scale = if r > 0.48 { 0.48 / r } else { 1.0 };
        [(0.5 + (pt.x - at.x) * scale).clamp(0.0, 1.0), (0.5 + (pt.z - at.z) * scale).clamp(0.0, 1.0)]
    };
    for (p, ny) in [(prof[0], -1.0f32), (prof[n - 1], 1.0)] {
        if p[0] <= 1e-5 || t.open {
            continue;
        }
        let c = b.vert((at + Vec3::Y * p[1]).to_array(), [0.0, ny, 0.0], if bevel_on { [0.5, 0.5] } else { [0.0; 2] }, col, m);
        let ring = b.v.len() as u32;
        if bevel_on && t.facet && p[0] > 0.03 {
            let frac = 0.085f32;
            let count = t.sides * 2;
            for i in 0..t.sides {
                let pa = point(p, ang(i));
                let pb = point(p, ang(i + 1));
                let q0 = pa.lerp(pb, frac);
                let q1 = pa.lerp(pb, 1.0 - frac);
                b.vert(q0.to_array(), [0.0, ny, 0.0], cap_uv(q0, p[0]), col, m);
                b.vert(q1.to_array(), [0.0, ny, 0.0], cap_uv(q1, p[0]), col, m);
            }
            for i in 0..count {
                b.tri(false, c, ring + i, ring + (i + 1) % count);
            }
        } else {
            for i in 0..=t.sides {
                let q = point(p, ang(i));
                b.vert(q.to_array(), [0.0, ny, 0.0], cap_uv(q, p[0]), col, m);
            }
            for i in 0..t.sides {
                b.tri(false, c, ring + i, ring + i + 1);
            }
        }
    }
}

/// A profile point that breaks the normal, and one the normal runs smoothly through.
fn kp(r: f32, y: f32) -> [f32; 3] {
    [r, y, 0.0]
}
fn sp(r: f32, y: f32) -> [f32; 3] {
    [r, y, 1.0]
}

fn quad(b: &mut Builder, m: u32, p: [Vec3; 4], n: Vec3, col: [u8; 3]) {
    let base = b.v.len() as u32;
    for (k, q) in p.iter().enumerate() {
        b.vert(q.to_array(), n.to_array(), [(k == 1 || k == 2) as u8 as f32, (k >= 2) as u8 as f32], col, m);
    }
    b.tri(false, base, base + 1, base + 2);
    b.tri(false, base, base + 2, base + 3);
}

/// An axis-aligned box from `mn` to `mx`, its sides cut at `DIRT_CUTS`.
/// Under `--edge-bevel`, solid boxes (>= 6 cm thick) emit face-weighted micro-chamfers along all 12 edges.
fn bxa(b: &mut Builder, m: u32, mn: Vec3, mx: Vec3, col: [u8; 3]) {
    let ext = mx - mn;
    let min_dim = ext.x.min(ext.y).min(ext.z);
    if crate::pbr_pipeline::edge_bevel() && min_dim >= 0.06 {
        let bv = (min_dim * 0.12).clamp(0.008, 0.018);
        let (x0, x1) = (mn.x + bv, mx.x - bv);
        let (y0, y1) = (mn.y + bv, mx.y - bv);
        let (z0, z1) = (mn.z + bv, mx.z - bv);
        if x1 > x0 + 1e-4 && y1 > y0 + 1e-4 && z1 > z0 + 1e-4 {
            // Inset flat faces (face-weighted crisp normals)
            quad(b, m, [v3(x0, mx.y, z0), v3(x0, mx.y, z1), v3(x1, mx.y, z1), v3(x1, mx.y, z0)], Vec3::Y, col);
            quad(b, m, [v3(x0, mn.y, z0), v3(x1, mn.y, z0), v3(x1, mn.y, z1), v3(x0, mn.y, z1)], -Vec3::Y, col);
            let mut ys = vec![y0];
            ys.extend(DIRT_CUTS.iter().copied().filter(|&c| c > y0 + 1e-3 && c < y1 - 1e-3));
            ys.push(y1);
            let sides: [(Vec3, [f32; 2], [f32; 2]); 4] = [
                (Vec3::X, [mx.x, z0], [mx.x, z1]),
                (-Vec3::X, [mn.x, z1], [mn.x, z0]),
                (Vec3::Z, [x1, mx.z], [x0, mx.z]),
                (-Vec3::Z, [x0, mn.z], [x1, mn.z]),
            ];
            for (n, a, c) in sides {
                for w in ys.windows(2) {
                    quad(b, m, [v3(a[0], w[0], a[1]), v3(c[0], w[0], c[1]), v3(c[0], w[1], c[1]), v3(a[0], w[1], a[1])], n, col);
                }
            }
            let mut quad_n = |p: [Vec3; 4], n: [Vec3; 4]| {
                let base = b.v.len() as u32;
                for (k, (q, nn)) in p.into_iter().zip(n).enumerate() {
                    b.vert(q.to_array(), nn.to_array(), [(k == 1 || k == 2) as u8 as f32, (k >= 2) as u8 as f32], col, m);
                }
                b.tri(false, base, base + 1, base + 2);
                b.tri(false, base, base + 2, base + 3);
            };
            // 4 vertical corner bevel strips (smooth face-weighted normals)
            quad_n([v3(mx.x, y0, z1), v3(x1, y0, mx.z), v3(x1, y1, mx.z), v3(mx.x, y1, z1)], [Vec3::X, Vec3::Z, Vec3::Z, Vec3::X]);
            quad_n([v3(x0, y0, mx.z), v3(mn.x, y0, z1), v3(mn.x, y1, z1), v3(x0, y1, mx.z)], [Vec3::Z, -Vec3::X, -Vec3::X, Vec3::Z]);
            quad_n([v3(mn.x, y0, z0), v3(x0, y0, mn.z), v3(x0, y1, mn.z), v3(mn.x, y1, z0)], [-Vec3::X, -Vec3::Z, -Vec3::Z, -Vec3::X]);
            quad_n([v3(x1, y0, mn.z), v3(mx.x, y0, z0), v3(mx.x, y1, z0), v3(x1, y1, mn.z)], [-Vec3::Z, Vec3::X, Vec3::X, -Vec3::Z]);
            // 4 top edge bevel strips
            quad_n([v3(mx.x, y1, z0), v3(mx.x, y1, z1), v3(x1, mx.y, z1), v3(x1, mx.y, z0)], [Vec3::X, Vec3::X, Vec3::Y, Vec3::Y]);
            quad_n([v3(mn.x, y1, z1), v3(mn.x, y1, z0), v3(x0, mx.y, z0), v3(x0, mx.y, z1)], [-Vec3::X, -Vec3::X, Vec3::Y, Vec3::Y]);
            quad_n([v3(x1, y1, mx.z), v3(x0, y1, mx.z), v3(x0, mx.y, z1), v3(x1, mx.y, z1)], [Vec3::Z, Vec3::Z, Vec3::Y, Vec3::Y]);
            quad_n([v3(x0, y1, mn.z), v3(x1, y1, mn.z), v3(x1, mx.y, z0), v3(x0, mx.y, z0)], [-Vec3::Z, -Vec3::Z, Vec3::Y, Vec3::Y]);
            // 4 bottom edge bevel strips
            quad_n([v3(x1, mn.y, z0), v3(x1, mn.y, z1), v3(mx.x, y0, z1), v3(mx.x, y0, z0)], [-Vec3::Y, -Vec3::Y, Vec3::X, Vec3::X]);
            quad_n([v3(x0, mn.y, z1), v3(x0, mn.y, z0), v3(mn.x, y0, z0), v3(mn.x, y0, z1)], [-Vec3::Y, -Vec3::Y, -Vec3::X, -Vec3::X]);
            quad_n([v3(x1, mn.y, z1), v3(x0, mn.y, z1), v3(x0, y0, mx.z), v3(x1, y0, mx.z)], [-Vec3::Y, -Vec3::Y, Vec3::Z, Vec3::Z]);
            quad_n([v3(x0, mn.y, z0), v3(x1, mn.y, z0), v3(x1, y0, mn.z), v3(x0, y0, mn.z)], [-Vec3::Y, -Vec3::Y, -Vec3::Z, -Vec3::Z]);
            // 4 top corner tris + 4 bottom corner tris
            let mut tri_n = |p: [Vec3; 3], n: [Vec3; 3]| {
                let base = b.v.len() as u32;
                for (q, nn) in p.into_iter().zip(n) {
                    b.vert(q.to_array(), nn.to_array(), [0.5, 0.5], col, m);
                }
                b.tri(false, base, base + 1, base + 2);
            };
            tri_n([v3(mx.x, y1, z1), v3(x1, y1, mx.z), v3(x1, mx.y, z1)], [Vec3::X, Vec3::Z, Vec3::Y]);
            tri_n([v3(x0, y1, mx.z), v3(mn.x, y1, z1), v3(x0, mx.y, z1)], [Vec3::Z, -Vec3::X, Vec3::Y]);
            tri_n([v3(mn.x, y1, z0), v3(x0, y1, mn.z), v3(x0, mx.y, z0)], [-Vec3::X, -Vec3::Z, Vec3::Y]);
            tri_n([v3(x1, y1, mn.z), v3(mx.x, y1, z0), v3(x1, mx.y, z0)], [-Vec3::Z, Vec3::X, Vec3::Y]);
            tri_n([v3(mx.x, y0, z1), v3(x1, mn.y, z1), v3(x1, y0, mx.z)], [Vec3::X, -Vec3::Y, Vec3::Z]);
            tri_n([v3(x0, y0, mx.z), v3(x0, mn.y, z1), v3(mn.x, y0, z1)], [Vec3::Z, -Vec3::Y, -Vec3::X]);
            tri_n([v3(mn.x, y0, z0), v3(x0, mn.y, z0), v3(x0, y0, mn.z)], [-Vec3::X, -Vec3::Y, -Vec3::Z]);
            tri_n([v3(x1, y0, mn.z), v3(x1, mn.y, z0), v3(mx.x, y0, z0)], [-Vec3::Z, -Vec3::Y, Vec3::X]);
            return;
        }
    }
    let mut ys = vec![mn.y];
    ys.extend(DIRT_CUTS.iter().copied().filter(|&c| c > mn.y + 1e-3 && c < mx.y - 1e-3));
    ys.push(mx.y);
    quad(b, m, [v3(mn.x, mx.y, mn.z), v3(mn.x, mx.y, mx.z), v3(mx.x, mx.y, mx.z), v3(mx.x, mx.y, mn.z)], Vec3::Y, col);
    quad(b, m, [v3(mn.x, mn.y, mn.z), v3(mx.x, mn.y, mn.z), v3(mx.x, mn.y, mx.z), v3(mn.x, mn.y, mx.z)], -Vec3::Y, col);
    let sides: [(Vec3, [f32; 2], [f32; 2]); 4] = [
        (Vec3::X, [mx.x, mn.z], [mx.x, mx.z]),
        (-Vec3::X, [mn.x, mx.z], [mn.x, mn.z]),
        (Vec3::Z, [mx.x, mx.z], [mn.x, mx.z]),
        (-Vec3::Z, [mn.x, mn.z], [mx.x, mn.z]),
    ];
    for (n, a, c) in sides {
        for w in ys.windows(2) {
            quad(b, m, [v3(a[0], w[0], a[1]), v3(c[0], w[0], c[1]), v3(c[0], w[1], c[1]), v3(a[0], w[1], a[1])], n, col);
        }
    }
}

/// `bxa` by centre and size.
fn bxc(b: &mut Builder, m: u32, c: Vec3, size: Vec3, col: [u8; 3]) {
    bxa(b, m, c - size * 0.5, c + size * 0.5, col);
}

/// A box of `size` turned by `q` about its centre `c`.
fn cube(b: &mut Builder, m: u32, c: Vec3, size: Vec3, q: Quat, col: [u8; 3]) {
    let h = size * 0.5;
    let p = |x: f32, y: f32, z: f32| c + q * v3(x * h.x, y * h.y, z * h.z);
    let faces: [(Vec3, [Vec3; 4]); 6] = [
        (Vec3::X, [p(1., -1., -1.), p(1., 1., -1.), p(1., 1., 1.), p(1., -1., 1.)]),
        (-Vec3::X, [p(-1., -1., 1.), p(-1., 1., 1.), p(-1., 1., -1.), p(-1., -1., -1.)]),
        (Vec3::Y, [p(-1., 1., -1.), p(-1., 1., 1.), p(1., 1., 1.), p(1., 1., -1.)]),
        (-Vec3::Y, [p(-1., -1., -1.), p(1., -1., -1.), p(1., -1., 1.), p(-1., -1., 1.)]),
        (Vec3::Z, [p(1., -1., 1.), p(1., 1., 1.), p(-1., 1., 1.), p(-1., -1., 1.)]),
        (-Vec3::Z, [p(-1., -1., -1.), p(-1., 1., -1.), p(1., 1., -1.), p(1., -1., -1.)]),
    ];
    for (n, f) in faces {
        quad(b, m, f, q * n, col);
    }
}

/// A round tube along `pts` (radius `r[i]` at point i, the last given radius beyond),
/// smooth normals on parallel-transported frames, flat caps on its ends when `caps`.
fn sweep(b: &mut Builder, m: u32, pts: &[Vec3], r: &[f32], sides: u32, col: [u8; 3], caps: bool) {
    let n = pts.len();
    if n < 2 || r.is_empty() {
        return;
    }
    let rad = |i: usize| r[i.min(r.len() - 1)];
    let tan = |i: usize| (pts[(i + 1).min(n - 1)] - pts[i.saturating_sub(1)]).normalize_or(Vec3::Y);
    let t0 = tan(0);
    let mut nrm = if t0.y.abs() < 0.9 { t0.cross(Vec3::Y).normalize() } else { t0.cross(Vec3::X).normalize() };
    let mut prev = t0;
    let base = b.v.len() as u32;
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let t = tan(i);
        nrm = (Quat::from_rotation_arc(prev, t) * nrm).normalize_or(nrm);
        prev = t;
        let bin = t.cross(nrm);
        frames.push((nrm, bin));
        for j in 0..=sides {
            let a = j as f32 / sides as f32 * std::f32::consts::TAU;
            let d = nrm * a.cos() + bin * a.sin();
            b.vert((pts[i] + d * rad(i)).to_array(), d.to_array(), [0.0; 2], col, m);
        }
    }
    let row = sides + 1;
    for i in 0..n as u32 - 1 {
        for j in 0..sides {
            let a = base + i * row + j;
            let c = a + row;
            b.tri(false, a, c, a + 1);
            b.tri(false, a + 1, c, c + 1);
        }
    }
    if caps {
        for (i, s) in [(0usize, -1.0f32), (n - 1, 1.0)] {
            let nn = (tan(i) * s).to_array();
            let c = b.vert(pts[i].to_array(), nn, [0.0; 2], col, m);
            let ring = b.v.len() as u32;
            let (fu, fv) = frames[i];
            for j in 0..=sides {
                let a = j as f32 / sides as f32 * std::f32::consts::TAU;
                b.vert((pts[i] + (fu * a.cos() + fv * a.sin()) * rad(i)).to_array(), nn, [0.0; 2], col, m);
            }
            for j in 0..sides {
                b.tri(false, c, ring + j, ring + j + 1);
            }
        }
    }
}

/// A cubic Bezier sampled at `k` + 1 points.
fn bez(p: [Vec3; 4], k: usize) -> Vec<Vec3> {
    (0..=k)
        .map(|i| {
            let t = i as f32 / k as f32;
            let u = 1.0 - t;
            p[0] * (u * u * u) + p[1] * (3.0 * u * u * t) + p[2] * (3.0 * u * t * t) + p[3] * (t * t * t)
        })
        .collect()
}

/// A lofted shell along local -z: per station (z, half width, y of the bottom, y of
/// the top), a superellipse section of exponent `p` (flat bottom when `flat`), closed
/// at both ends. Smooth normals from the grid.
fn loft(b: &mut Builder, m: u32, st: &[[f32; 4]], ring: u32, p: f32, flat: bool, col: [u8; 3], at: Vec3) {
    let n = st.len();
    if n < 2 {
        return;
    }
    let sec = |s: [f32; 4], a: f32| {
        let (sn, cs) = a.sin_cos();
        // The lower half of a flat-bottomed section is a much squarer superellipse.
        let e = if flat && sn < 0.0 { 0.2 } else { 2.0 / p };
        let x = cs.signum() * cs.abs().powf(e) * s[1];
        let mid = (s[2] + s[3]) * 0.5;
        let half = (s[3] - s[2]) * 0.5;
        let y = mid + sn.signum() * sn.abs().powf(e) * half;
        at + v3(x, y, s[0])
    };
    let grid: Vec<Vec<Vec3>> = st.iter().map(|&s| (0..ring).map(|j| sec(s, j as f32 / ring as f32 * std::f32::consts::TAU)).collect()).collect();
    let base = b.v.len() as u32;
    for i in 0..n {
        for j in 0..ring as usize {
            let jn = (j + 1) % ring as usize;
            let jp = (j + ring as usize - 1) % ring as usize;
            let around = grid[i][jn] - grid[i][jp];
            let along = grid[(i + 1).min(n - 1)][j] - grid[i.saturating_sub(1)][j];
            let mut nn = around.cross(along).normalize_or(Vec3::Y);
            let c = (grid[i].iter().copied().sum::<Vec3>()) / ring as f32;
            if nn.dot(grid[i][j] - c) < 0.0 {
                nn = -nn;
            }
            b.vert(grid[i][j].to_array(), nn.to_array(), [0.0; 2], col, m);
        }
    }
    for i in 0..n as u32 - 1 {
        for j in 0..ring {
            let jn = (j + 1) % ring;
            let (a, c, d, e) = (base + i * ring + j, base + i * ring + jn, base + (i + 1) * ring + jn, base + (i + 1) * ring + j);
            b.tri(false, a, c, d);
            b.tri(false, a, d, e);
        }
    }
    for (i, s) in [(0usize, 1.0f32), (n - 1, -1.0)] {
        let c = grid[i].iter().copied().sum::<Vec3>() / ring as f32;
        let nn = v3(0.0, 0.0, s);
        let ci = b.vert(c.to_array(), nn.to_array(), [0.0; 2], col, m);
        let r0 = b.v.len() as u32;
        for j in 0..ring as usize {
            b.vert(grid[i][j].to_array(), nn.to_array(), [0.0; 2], col, m);
        }
        for j in 0..ring {
            b.tri(false, ci, r0 + j, r0 + (j + 1) % ring);
        }
    }
}

/// Weathering: the vertex colours from `from` on varied by up to `amp` (a fraction, in
/// linear light) by a hash of the position, so no painted part is one flat tone.
fn mottle(b: &mut Builder, from: usize, amp: f32) {
    for v in &mut b.v[from..] {
        let q = v.pos.map(|c| (c * 40.0).round() as i32);
        let mut h = (q[0] as u32).wrapping_mul(0x9e37_79b1) ^ (q[1] as u32).wrapping_mul(0x85eb_ca77) ^ (q[2] as u32).wrapping_mul(0xc2b2_ae3d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        let k = 1.0 + amp * ((h & 0xffff) as f32 / 65535.0 - 0.5) * 2.0;
        for c in 0..3 {
            v.color[c] = to_srgb8(lin(v.color[c]) * k);
        }
    }
}

/// Road dirt on the vertex colours from `from` on: blended toward a dust grey-brown
/// near the ground (model y), strongest at the foot and gone by 0.9 m, so the part
/// sits in the street (`k` 0..1 its strength).
fn dirt(b: &mut Builder, from: usize, k: f32) {
    let ss = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // A dry road-dust tone (sRGB about #6b6357), in linear light.
    let dust = [0.147f32, 0.125, 0.096];
    for v in &mut b.v[from..] {
        let y = v.pos[1];
        let d = k * (0.75 * (1.0 - ss(0.0, 0.32, y)) + 0.25 * (1.0 - ss(0.0, 0.9, y)));
        if d <= 0.0 {
            continue;
        }
        for c in 0..3 {
            let l = lin(v.color[c]);
            v.color[c] = to_srgb8(l + (dust[c] - l) * d);
        }
    }
}

/// Turns and moves the vertices from `from` on (positions and normals).
fn xform(b: &mut Builder, from: usize, q: Quat, t: Vec3) {
    for v in &mut b.v[from..] {
        v.pos = (q * Vec3::from(v.pos) + t).to_array();
        let n = q * v3(v.normal[0] as f32, v.normal[1] as f32, v.normal[2] as f32);
        v.normal = [n.x.round().clamp(-127.0, 127.0) as i8, n.y.round().clamp(-127.0, 127.0) as i8, n.z.round().clamp(-127.0, 127.0) as i8, 0];
    }
}

/// A surface of revolution laid along `axis` (its +Y turned onto `axis`), base at `at`.
fn turn_on(b: &mut Builder, m: u32, prof: &[[f32; 3]], t: Turn, col: [u8; 3], at: Vec3, axis: Vec3) {
    let from = b.v.len();
    turn(b, m, prof, t, col, Vec3::ZERO);
    xform(b, from, Quat::from_rotation_arc(Vec3::Y, axis.normalize()), at);
}

// ---------------------------------------------------------------- the kinds (local -z faces the street)

/// SF low-pressure hydrant (`hydrant` 0.50 x 0.78 x 0.44 m): a flanged foot, a short
/// barrel with a raised band, the outlet section with two side outlets and the
/// pumper toward the street, a domed bonnet with a pentagon operating nut. White
/// body as the GLB is repainted (`whitenHydrantPaint`); the bonnet in the blue the
/// city paints on its newer low-pressure hydrants.
fn hydrant(b: &mut Builder, pm: &PMats, l: usize) {
    let body = hex("#ecebe4");
    let bonnet = hex("#4a7db0");
    if l == 2 {
        turn(b, pm.iron, &[kp(0.16, 0.0), kp(0.16, 0.04), kp(0.12, 0.05), kp(0.125, 0.58)], Turn::round(6), body, Vec3::ZERO);
        turn(b, pm.iron, &[kp(0.135, 0.58), sp(0.12, 0.67), kp(0.03, 0.78)], Turn::round(6), bonnet, Vec3::ZERO);
        bxc(b, pm.iron, v3(0.0, 0.5, 0.0), v3(0.48, 0.1, 0.1), body);
        bxc(b, pm.iron, v3(0.0, 0.47, -0.1), v3(0.13, 0.13, 0.22), body);
        return;
    }
    let s = fa(l, 20);
    turn(b, pm.iron, &[kp(0.17, 0.0), kp(0.17, 0.035), kp(0.135, 0.05), kp(0.118, 0.07), sp(0.112, 0.2), kp(0.115, 0.33), kp(0.135, 0.34), kp(0.135, 0.39), kp(0.122, 0.4), sp(0.128, 0.5), kp(0.124, 0.58)], Turn::round(s), body, Vec3::ZERO);
    turn(b, pm.iron, &[kp(0.142, 0.575), kp(0.142, 0.61), sp(0.127, 0.65), sp(0.088, 0.705), kp(0.045, 0.725), kp(0.032, 0.73)], Turn::round(s), bonnet, Vec3::ZERO);
    turn(b, pm.metal, &[kp(0.032, 0.725), kp(0.028, 0.78)], Turn::facets(5), shade(bonnet, 0.75), Vec3::ZERO);
    let o = fa(l, 14);
    for sx in [-1.0f32, 1.0] {
        let ax = v3(sx, 0.0, 0.0);
        turn_on(b, pm.iron, &[kp(0.05, 0.0), kp(0.05, 0.1), kp(0.058, 0.105), kp(0.058, 0.14)], Turn::round(o), body, v3(sx * 0.105, 0.5, 0.0), ax);
        turn_on(b, pm.metal, &[kp(0.024, 0.0), kp(0.02, 0.035)], Turn::facets(5), shade(bonnet, 0.75), v3(sx * 0.245, 0.5, 0.0), ax);
    }
    let ax = v3(0.0, 0.0, -1.0);
    turn_on(b, pm.iron, &[kp(0.064, 0.0), kp(0.064, 0.085), kp(0.074, 0.09), kp(0.074, 0.12)], Turn::round(o), body, v3(0.0, 0.47, -0.1), ax);
    turn_on(b, pm.metal, &[kp(0.026, 0.0), kp(0.022, 0.03)], Turn::facets(5), shade(bonnet, 0.75), v3(0.0, 0.47, -0.22), ax);
    if l == 0 {
        // Flange bolts.
        for k in 0..8 {
            let a = k as f32 / 8.0 * std::f32::consts::TAU + 0.2;
            bxc(b, pm.metal, v3(a.cos() * 0.152, 0.042, a.sin() * 0.152), v3(0.022, 0.016, 0.022), shade(body, 0.6));
        }
        // Cap chains, a link hanging from each side cap toward the barrel.
        let (chain_steps, chain_sides) = if crate::pbr_pipeline::edge_bevel() { (8, 8) } else { (5, 4) };
        for sx in [-1.0f32, 1.0] {
            sweep(b, pm.metal, &bez([v3(sx * 0.215, 0.47, 0.03), v3(sx * 0.2, 0.36, 0.05), v3(sx * 0.15, 0.36, 0.08), v3(sx * 0.12, 0.43, 0.09)], chain_steps), &[0.004], chain_sides, shade(body, 0.5), false);
        }
    }
}

/// SFMTA single-space meter (`parkingMeter` 0.33 x 1.25 x 0.22 m): a grey pipe post
/// and a charcoal smart-meter head with a round top, its display, keypad, card and
/// coin slots facing the footway (+z), a small solar panel on the dome.
fn parking_meter(b: &mut Builder, pm: &PMats, l: usize) {
    let post = hex("#6d7174");
    let body = hex("#4a5054");
    let trim = hex("#a3a8aa");
    let s = fa(l, 12);
    if l == 2 {
        bxc(b, pm.paint, v3(0.0, 0.46, 0.0), v3(0.06, 0.92, 0.06), post);
        bxc(b, pm.paint, v3(0.0, 1.08, 0.0), v3(0.22, 0.32, 0.17), body);
        return;
    }
    bxc(b, pm.metal, v3(0.0, 0.006, 0.0), v3(0.14, 0.012, 0.14), shade(post, 0.8));
    turn(b, pm.paint, &[kp(0.03, 0.0), kp(0.03, 0.86)], Turn::round(s), post, Vec3::ZERO);
    turn(b, pm.paint, &[kp(0.046, 0.86), kp(0.046, 0.935)], Turn::round(s), body, Vec3::ZERO);
    bxa(b, pm.paint, v3(-0.11, 0.93, -0.085), v3(0.11, 1.14, 0.085), body);
    cyl(b, pm.paint, 0.11, 0.11, 0.17, fa(l, 16), body, [0.0, 1.14, 0.0], Some('z'));
    // Front bezel, display, slots.
    bxc(b, pm.metal, v3(0.0, 1.07, 0.088), v3(0.19, 0.24, 0.008), trim);
    bxc(b, pm.glass, v3(0.0, 1.14, 0.093), v3(0.13, 0.07, 0.004), hex("#2b3a35"));
    bxc(b, pm.paint, v3(0.05, 1.0, 0.094), v3(0.06, 0.01, 0.006), hex("#141618"));
    bxc(b, pm.satin, v3(0.0, 0.965, 0.0875), v3(0.1, 0.045, 0.004), hex("#1f55a5"));
    if l == 0 {
        for k in 0..4 {
            bxc(b, pm.satin, v3(-0.045 + k as f32 * 0.03, 1.085, 0.095), v3(0.02, 0.016, 0.008), hex("#2c3134"));
        }
        bxc(b, pm.paint, v3(-0.05, 1.0, 0.094), v3(0.012, 0.03, 0.006), hex("#141618"));
        // Solar panel on the dome, tilted toward the footway.
        cube(b, pm.glass, v3(0.0, 1.252, 0.01), v3(0.15, 0.01, 0.1), Quat::from_rotation_x(0.35), hex("#20262e"));
    }
}

/// SFMTA pay station (`payStation`, a charcoal box about 0.42 x 1.5 x 0.3 m as the
/// JS stands it upright): plinth, cabinet, a hood carrying the solar panel, the
/// screen, keypad, card reader and ticket tray toward the footway, the blue P plate.
fn pay_station(b: &mut Builder, pm: &PMats, l: usize) {
    let body = hex("#464c51");
    let dark = hex("#24292d");
    let steel = hex("#9aa0a2");
    let tilt = Quat::from_rotation_x(0.2);
    bxc(b, pm.paint, v3(0.0, 0.04, 0.0), v3(0.38, 0.08, 0.28), dark);
    bxa(b, pm.paint, v3(-0.2, 0.08, -0.14), v3(0.2, 1.38, 0.14), body);
    cube(b, pm.paint, v3(0.0, 1.415, 0.02), v3(0.46, 0.05, 0.36), tilt, body);
    if l == 2 {
        return;
    }
    cube(b, pm.glass, v3(0.0, 1.444, 0.024), v3(0.4, 0.012, 0.3), tilt, hex("#20262e"));
    bxc(b, pm.paint, v3(0.0, 1.13, 0.142), v3(0.34, 0.42, 0.006), dark);
    bxc(b, pm.glass, v3(0.0, 1.22, 0.147), v3(0.21, 0.15, 0.004), hex("#1d3138"));
    bxc(b, pm.satin, v3(0.0, 1.335, 0.146), v3(0.15, 0.07, 0.006), hex("#1f55a5"));
    bxc(b, pm.satin, v3(-0.045, 1.335, 0.15), v3(0.03, 0.05, 0.003), hex("#eef0f0"));
    bxc(b, pm.paint, v3(0.0, 0.86, 0.15), v3(0.17, 0.05, 0.03), dark);
    if l == 0 {
        for r in 0..4 {
            for c in 0..3 {
                bxc(b, pm.metal, v3(-0.03 + c as f32 * 0.03, 1.12 - r as f32 * 0.024, 0.148), v3(0.022, 0.016, 0.008), steel);
            }
        }
        bxc(b, pm.paint, v3(0.11, 1.08, 0.149), v3(0.06, 0.012, 0.01), hex("#0e1012"));
        bxc(b, pm.metal, v3(0.11, 1.11, 0.147), v3(0.07, 0.03, 0.008), steel);
        for x in [-0.17f32, 0.17] {
            bxc(b, pm.paint, v3(x, 0.5, 0.1405), v3(0.006, 0.8, 0.002), dark);
        }
        bxc(b, pm.paint, v3(0.0, 0.92, 0.1405), v3(0.34, 0.006, 0.002), dark);
        bxc(b, pm.satin, v3(0.06, 0.64, 0.1415), v3(0.08, 0.1, 0.002), hex("#e4e2da"));
    }
}

/// Mid-block sign pole (`signPole` 0.25 x 2.6 x 0.12 m): a galvanised pipe with a
/// cap and a small regulatory parking plate facing the street.
fn sign_pole(b: &mut Builder, pm: &PMats, l: usize) {
    let galv = hex("#b4b8b6");
    let s = fa(l, 10);
    turn(b, pm.galv, &[kp(0.03, 0.0), kp(0.03, 2.59), sp(0.031, 2.6), kp(0.0, 2.625)], Turn::round(s), galv, Vec3::ZERO);
    let (w, h, y, z) = (0.25f32, 0.38f32, 2.33f32, -0.04f32);
    bxc(b, pm.paint, v3(0.0, y, z), v3(w, h, 0.006), hex("#8f9293"));
    if l == 2 {
        return;
    }
    bxc(b, pm.satin, v3(0.0, y, z - 0.004), v3(w - 0.01, h - 0.01, 0.002), hex("#ecebe5"));
    bxc(b, pm.satin, v3(0.0, y + h / 2.0 - 0.05, z - 0.0055), v3(w - 0.04, 0.06, 0.002), hex("#b0262b"));
    if l == 0 {
        for k in 0..3 {
            bxc(b, pm.satin, v3(0.0, y - 0.01 - k as f32 * 0.06, z - 0.0055), v3(w - 0.08 - k as f32 * 0.03, 0.014, 0.002), hex("#202325"));
        }
        for dy in [h / 2.0 - 0.04, -h / 2.0 + 0.04] {
            turn(b, pm.metal, &[kp(0.034, y + dy - 0.01), kp(0.034, y + dy + 0.01)], Turn::round(s), shade(galv, 0.8), Vec3::ZERO);
        }
    }
}

/// Steel sidewalk bollard (`bollard` 0.19 x 0.92 x 0.18 m): black, a white reflective
/// band, a domed cap with a lip.
fn bollard(b: &mut Builder, pm: &PMats, l: usize) {
    let black = hex("#2b2e30");
    let band = hex("#e6e4dc");
    let s = fa(l, 16);
    if l == 2 {
        turn(b, pm.iron, &[kp(0.09, 0.0), kp(0.085, 0.82), kp(0.06, 0.9), kp(0.0, 0.92)], Turn::round(6), black, Vec3::ZERO);
        return;
    }
    turn(b, pm.iron, &[kp(0.094, 0.0), kp(0.094, 0.04), kp(0.085, 0.055), sp(0.083, 0.4), kp(0.081, 0.7)], Turn::round(s), black, Vec3::ZERO);
    turn(b, pm.satin, &[kp(0.0815, 0.7), kp(0.0815, 0.78)], Turn::round(s), band, Vec3::ZERO);
    turn(b, pm.iron, &[kp(0.081, 0.78), kp(0.081, 0.82), kp(0.088, 0.83), kp(0.088, 0.85), sp(0.072, 0.89), sp(0.035, 0.915), kp(0.0, 0.92)], Turn::round(s), black, Vec3::ZERO);
}

/// SF municipal litter receptacle (`wasteBin` 0.59 x 0.94 x 0.58 m): dark green, a
/// rounded-square ribbed body on a plinth, a rim band, a domed hood with its slot
/// toward the footway and the Public Works roundel.
fn waste_bin(b: &mut Builder, pm: &PMats, l: usize) {
    let green = hex("#2f5a3f");
    let t = Turn::squared(fa(l, 28), 3.2);
    turn(b, pm.paint, &[kp(0.25, 0.0), kp(0.25, 0.04)], t, shade(green, 0.65), Vec3::ZERO);
    let body = if l == 0 { Turn { flutes: 40, flute: 0.03, ..t } } else { t };
    turn(b, pm.paint, &[kp(0.27, 0.04), kp(0.27, 0.1), kp(0.276, 0.32), kp(0.284, 0.78)], body, green, Vec3::ZERO);
    turn(b, pm.paint, &[kp(0.295, 0.78), kp(0.295, 0.82)], t, shade(green, 1.1), Vec3::ZERO);
    let hood = [kp(0.29, 0.82), sp(0.28, 0.86), sp(0.23, 0.905), sp(0.13, 0.932), kp(0.0, 0.94)];
    turn(b, pm.paint, &hood, t, green, Vec3::ZERO);
    if l == 2 {
        return;
    }
    // The slot: a dark band laid on the hood's front, following its curve.
    let hood_r = |y: f32| {
        let k = hood.windows(2).find(|w| y <= w[1][1]).unwrap_or(&hood[3..5]);
        let f = ((y - k[0][1]) / (k[1][1] - k[0][1])).clamp(0.0, 1.0);
        k[0][0] + (k[1][0] - k[0][0]) * f
    };
    let n = if crate::pbr_pipeline::edge_bevel() && l == 0 { 16 } else { 8 };
    let base = b.v.len() as u32;
    for i in 0..=n {
        let a = std::f32::consts::FRAC_PI_2 + (i as f32 / n as f32 - 0.5) * 0.95;
        let (sn, cs) = a.sin_cos();
        for y in [0.83f32, 0.872] {
            let r = hood_r(y) * t.factor(a) + 0.003;
            b.vert([cs * r, y, sn * r], [cs, 0.3, sn], [0.0; 2], hex("#0c0f0d"), pm.matte);
        }
    }
    for i in 0..n {
        let a = base + i * 2;
        b.tri(false, a, a + 2, a + 3);
        b.tri(false, a, a + 3, a + 1);
    }
    if l == 0 {
        let rs = fa(l, 16);
        cyl(b, pm.satin, 0.055, 0.055, 0.004, rs, hex("#e5e3da"), [0.0, 0.55, 0.283], Some('z'));
        cyl(b, pm.satin, 0.04, 0.04, 0.006, rs, hex("#2b5f8a"), [0.0, 0.55, 0.284], Some('z'));
    }
}

/// Inverted-U bike racks (`bikeRack` 1.9 x 0.92 x 0.74 m): three galvanised staples
/// across the kerb, 0.9 m apart, each on two foot flanges.
fn bike_rack(b: &mut Builder, pm: &PMats, l: usize) {
    let galv = hex("#b4b8b6");
    let (h, half, rc, r) = (0.9f32, 0.34f32, 0.17f32, 0.03f32);
    let arc = if l == 0 { if crate::pbr_pipeline::edge_bevel() { 10 } else { 5 } } else if l == 1 { 2 } else { 1 };
    for x in [-0.9f32, 0.0, 0.9] {
        let mut pts = vec![v3(x, 0.0, -half), v3(x, h - rc, -half)];
        for k in 1..=arc {
            let a = k as f32 / arc as f32 * std::f32::consts::FRAC_PI_2;
            pts.push(v3(x, h - rc + a.sin() * rc, -half + rc - a.cos() * rc));
        }
        for k in 0..=arc {
            let a = k as f32 / arc as f32 * std::f32::consts::FRAC_PI_2;
            pts.push(v3(x, h - rc + a.cos() * rc, half - rc + a.sin() * rc));
        }
        pts.push(v3(x, 0.0, half));
        sweep(b, pm.galv, &pts, &[r], fa(l, 10), galv, false);
        if l == 0 {
            for z in [-half, half] {
                turn(b, pm.galv, &[kp(0.055, 0.0), kp(0.055, 0.008), kp(0.035, 0.014)], Turn::round(fa(l, 10)), shade(galv, 0.85), v3(x, 0.0, z));
            }
        }
    }
}

/// A coin-box cluster (`newsBox`, 0.58 x 1.18 x 0.44 m): a blue paid-paper box on its
/// leg frames with a sloped lid and coin mechanism, beside a taller, narrow red free
/// paper box; windows show the paper behind the glass, toward the footway.
fn news_box(b: &mut Builder, pm: &PMats, l: usize) {
    let grey = hex("#4a4e50");
    let paper = hex("#d8d4c6");
    let ink = hex("#2a2b2b");
    let boxes: [(f32, f32, f32, f32, &str, bool); 2] = [(-0.16, 0.4, 0.36, 0.88, "#2c5d9f", true), (0.19, 0.29, 0.3, 1.1, "#a33228", false)];
    for (x, w, legs, top, colour, lid) in boxes {
        let c = hex(colour);
        let d = if lid { 0.4 } else { 0.34 };
        for sx in [-1.0f32, 1.0] {
            bxa(b, pm.paint, v3(x + sx * (w / 2.0 - 0.02) - 0.015, 0.0, -d / 2.0 + 0.02), v3(x + sx * (w / 2.0 - 0.02) + 0.015, legs, d / 2.0 - 0.02), grey);
        }
        bxa(b, pm.paint, v3(x - w / 2.0, legs, -d / 2.0), v3(x + w / 2.0, top, d / 2.0), c);
        if lid {
            cube(b, pm.paint, v3(x, top + 0.02, 0.0), v3(w + 0.02, 0.05, d + 0.03), Quat::from_rotation_x(0.16), c);
        } else {
            bxc(b, pm.paint, v3(x, top + 0.015, 0.0), v3(w + 0.02, 0.03, d + 0.02), shade(c, 0.85));
        }
        if l == 2 {
            continue;
        }
        let (wy0, wy1) = (legs + 0.12, top - 0.06);
        bxa(b, pm.glass, v3(x - w / 2.0 + 0.04, wy0, d / 2.0), v3(x + w / 2.0 - 0.04, wy1, d / 2.0 + 0.004), paper);
        if lid {
            bxc(b, pm.metal, v3(x, top + 0.07, d / 2.0 - 0.09), v3(0.18, 0.06, 0.12), hex("#8d9294"));
        } else {
            bxa(b, pm.satin, v3(x - w / 2.0 + 0.03, top - 0.05, d / 2.0), v3(x + w / 2.0 - 0.03, top - 0.01, d / 2.0 + 0.005), hex("#eeeae0"));
        }
        if l == 0 {
            // The masthead and headline rules seen through the glass, the handle below.
            bxa(b, pm.glass, v3(x - w / 2.0 + 0.06, wy1 - 0.06, d / 2.0 + 0.0045), v3(x + w / 2.0 - 0.06, wy1 - 0.03, d / 2.0 + 0.0055), ink);
            for k in 0..3 {
                let y = wy1 - 0.1 - k as f32 * 0.035;
                bxa(b, pm.glass, v3(x - w / 2.0 + 0.06, y, d / 2.0 + 0.0045), v3(x + w / 2.0 - 0.08 - k as f32 * 0.02, y + 0.012, d / 2.0 + 0.0055), shade(ink, 1.6));
            }
            bxc(b, pm.metal, v3(x, wy0 - 0.05, d / 2.0 + 0.015), v3(0.1, 0.025, 0.03), hex("#8d9294"));
        }
    }
}

/// USPS collection box (`mailbox`, kind height 1.2 m, 0.56 x 0.48 m): blue, on four
/// short legs, an arched top, the pull-down chute and labels toward the footway.
fn mailbox(b: &mut Builder, pm: &PMats, l: usize) {
    let blue = hex("#24508c");
    let dark = shade(blue, 0.6);
    let white = hex("#e9e8e2");
    for (x, z) in [(-0.21f32, -0.19f32), (0.21, -0.19), (-0.21, 0.19), (0.21, 0.19)] {
        bxc(b, pm.paint, v3(x, 0.065, z), v3(0.05, 0.13, 0.05), dark);
    }
    bxa(b, pm.paint, v3(-0.26, 0.12, -0.235), v3(0.26, 0.95, 0.235), blue);
    cyl(b, pm.paint, 0.26, 0.26, 0.47, fa(l, 20), blue, [0.0, 0.95, 0.0], Some('z'));
    if l == 2 {
        return;
    }
    cube(b, pm.paint, v3(0.0, 1.0, 0.246), v3(0.38, 0.14, 0.025), Quat::from_rotation_x(-0.22), shade(blue, 0.85));
    bxc(b, pm.metal, v3(0.0, 0.94, 0.258), v3(0.2, 0.022, 0.022), hex("#9aa0a2"));
    bxc(b, pm.satin, v3(0.0, 0.72, 0.237), v3(0.22, 0.12, 0.004), white);
    if l == 0 {
        bxc(b, pm.satin, v3(0.0, 0.84, 0.237), v3(0.16, 0.05, 0.004), white);
        for sx in [-1.0f32, 1.0] {
            bxc(b, pm.satin, v3(sx * 0.262, 0.62, 0.0), v3(0.004, 0.16, 0.2), white);
            bxc(b, pm.satin, v3(sx * 0.263, 0.62, 0.0), v3(0.004, 0.1, 0.12), shade(blue, 0.7));
        }
        bxa(b, pm.paint, v3(-0.262, 0.12, -0.237), v3(0.262, 0.15, 0.237), dark);
    }
}

/// Park bench (`bench` 1.09 x 0.86 x 0.6 m): two cast end frames with arms, four seat
/// slats and three back slats in wood, the seat facing the street.
fn bench(b: &mut Builder, pm: &PMats, l: usize) {
    let iron = hex("#2d3133");
    let wood = hex("#7f5b3a");
    let lean = Quat::from_rotation_x(-0.2);
    if l == 2 {
        bxa(b, pm.iron, v3(-0.54, 0.0, -0.26), v3(-0.48, 0.65, 0.24), iron);
        bxa(b, pm.iron, v3(0.48, 0.0, -0.26), v3(0.54, 0.65, 0.24), iron);
        bxa(b, pm.wood, v3(-0.54, 0.42, -0.26), v3(0.54, 0.47, 0.22), wood);
        cube(b, pm.wood, v3(0.0, 0.68, 0.24), v3(1.08, 0.3, 0.03), lean, wood);
        return;
    }
    for x in [-0.5f32, 0.5] {
        bxa(b, pm.iron, v3(x - 0.03, 0.0, -0.27), v3(x + 0.03, 0.44, -0.21), iron);
        bxa(b, pm.iron, v3(x - 0.03, 0.0, 0.16), v3(x + 0.03, 0.44, 0.22), iron);
        bxa(b, pm.iron, v3(x - 0.025, 0.4, -0.27), v3(x + 0.025, 0.44, 0.24), iron);
        cube(b, pm.iron, v3(x, 0.66, 0.235), v3(0.05, 0.46, 0.04), lean, iron);
        bxa(b, pm.iron, v3(x - 0.032, 0.62, -0.29), v3(x + 0.032, 0.655, 0.18), iron);
        bxa(b, pm.iron, v3(x - 0.02, 0.44, -0.26), v3(x + 0.02, 0.62, -0.22), iron);
        if l == 0 {
            bxa(b, pm.iron, v3(x - 0.045, 0.0, -0.285), v3(x + 0.045, 0.02, -0.195), iron);
            bxa(b, pm.iron, v3(x - 0.045, 0.0, 0.145), v3(x + 0.045, 0.02, 0.235), iron);
        }
    }
    for i in 0..4 {
        let z = -0.25 + i as f32 * 0.12;
        let tone = if i % 2 == 0 { wood } else { shade(wood, 0.9) };
        bxa(b, pm.wood, v3(-0.545, 0.44, z), v3(0.545, 0.475, z + 0.1), tone);
    }
    for i in 0..3 {
        let y = 0.56 + i as f32 * 0.105;
        let tone = if i % 2 == 0 { shade(wood, 0.95) } else { wood };
        cube(b, pm.wood, v3(0.0, y + 0.04, 0.245 + (y - 0.56) * 0.2), v3(1.09, 0.08, 0.025), lean, tone);
    }
}

/// SF transit shelter (`transitShelter` 3.6 x 2.6 x 1.29 m), open toward the street:
/// three stainless back posts with cantilever beams, a thin roof with a fascia,
/// glazed back and end panels (the glass shown by its rails, edges and the dot-frit
/// band at eye height, since the props pass has no transparency), the double-sided
/// advertising panel across the far end, a bench, the arrival-time sign.
fn transit_shelter(b: &mut Builder, pm: &PMats, l: usize) {
    let steel = hex("#b4b8b9");
    let roof = hex("#d4d8d8");
    let frame = hex("#3a3e41");
    let frit = hex("#e8ebea");
    let edge = hex("#9fb3ad");
    let (zb, yr) = (0.52f32, 2.46f32);
    for x in [-1.72f32, 0.0, 1.72] {
        bxa(b, pm.metal, v3(x - 0.04, 0.0, zb - 0.04), v3(x + 0.04, yr, zb + 0.04), steel);
        bxa(b, pm.metal, v3(x - 0.03, yr - 0.12, -0.6), v3(x + 0.03, yr, zb + 0.04), steel);
    }
    bxa(b, pm.satin, v3(-1.8, yr, -0.66), v3(1.8, yr + 0.06, 0.62), roof);
    bxa(b, pm.metal, v3(-1.8, yr - 0.02, -0.68), v3(1.8, yr + 0.1, -0.64), steel);
    // Advertising panel across the +x end.
    bxa(b, pm.paint, v3(1.72, 0.12, -0.6), v3(1.86, 2.08, 0.58), frame);
    if l == 2 {
        bxa(b, pm.metal, v3(-1.72, 0.44, zb - 0.22), v3(1.0, 0.48, zb), steel);
        return;
    }
    // The poster behind the panel's glass on both faces: a photograph (a pale sky over a
    // darker ground, a warm subject) above a white strip of type.
    for sx in [1.719f32, 1.861] {
        let n = if sx < 1.8 { -0.001 } else { 0.001 };
        let layer = |b: &mut Builder, k: f32, y0: f32, y1: f32, z0: f32, z1: f32, c: &str| {
            bxa(b, pm.glass, v3(sx + k * n - 0.0005, y0, z0), v3(sx + k * n + 0.0005, y1, z1), hex(c));
        };
        layer(b, 1.0, 0.22, 1.98, -0.52, 0.5, "#a9b8bf");
        layer(b, 2.0, 0.22, 1.05, -0.52, 0.5, "#4d5a52");
        layer(b, 3.0, 0.62, 1.55, -0.2, 0.22, "#b8743f");
        layer(b, 3.0, 0.22, 0.52, -0.52, 0.5, "#eeece6");
        if l == 0 {
            for (k, z1) in [(0usize, 0.3f32), (1, 0.1), (2, 0.2)] {
                let y = 0.44 - k as f32 * 0.07;
                layer(b, 4.0, y, y + 0.035, -0.42, z1, "#2a2d30");
            }
        }
    }
    // Back glazing between the posts and the -x end screen: rails, edges, frit band.
    let panes: [(Vec3, Vec3); 3] = [(v3(-1.68, 0.0, zb), v3(-0.04, 0.0, zb)), (v3(0.04, 0.0, zb), v3(1.68, 0.0, zb)), (v3(-1.76, 0.0, zb - 0.04), v3(-1.76, 0.0, -0.45))];
    for (a, c) in panes {
        let along = c - a;
        let mid = (a + c) * 0.5;
        let len = along.length();
        let q = Quat::from_rotation_arc(Vec3::X, along / len);
        for (y, hgt) in [(0.12f32, 0.05f32), (2.28, 0.05)] {
            cube(b, pm.metal, mid + v3(0.0, y, 0.0), v3(len, hgt, 0.04), q, steel);
        }
        if l == 0 {
            for k in 0..6 {
                cube(b, pm.satin, mid + v3(0.0, 1.3 + k as f32 * 0.03, 0.0), v3(len - 0.04, 0.011, 0.012), q, frit);
            }
            for e in [a, c] {
                bxc(b, pm.glass, e + v3(0.0, 1.2, 0.0), v3(0.012, 2.1, 0.012), edge);
            }
        }
    }
    // Bench on two brackets, the arrival-time sign hung under the roof.
    bxa(b, pm.metal, v3(-1.3, 0.44, zb - 0.32), v3(0.9, 0.47, zb - 0.02), steel);
    for x in [-1.1f32, 0.7] {
        bxa(b, pm.metal, v3(x - 0.02, 0.0, zb - 0.3), v3(x + 0.02, 0.44, zb - 0.26), steel);
    }
    bxa(b, pm.paint, v3(-1.15, yr - 0.32, -0.32), v3(-0.45, yr - 0.14, -0.24), frame);
    if l == 0 {
        bxa(b, pm.satin, v3(-1.1, yr - 0.29, -0.325), v3(-0.5, yr - 0.24, -0.32), hex("#d89a3a"));
        bxa(b, pm.metal, v3(-0.82, yr - 0.14, -0.29), v3(-0.78, yr, -0.27), steel);
        // Route map in a frame on the back glass.
        bxa(b, pm.paint, v3(-0.65, 1.0, zb - 0.03), v3(-0.15, 1.75, zb - 0.02), frame);
        bxa(b, pm.satin, v3(-0.62, 1.03, zb - 0.034), v3(-0.18, 1.72, zb - 0.03), hex("#e9e6dc"));
    }
}

/// Muni stop flag (`busStopFlag` 0.35 x 2.9 x 0.12 m): a galvanised pole with the
/// yellow stop band and the flag sign (white, a maroon head, route number tiles).
fn bus_stop_flag(b: &mut Builder, pm: &PMats, l: usize) {
    let galv = hex("#b4b8b6");
    let s = fa(l, 10);
    turn(b, pm.galv, &[kp(0.032, 0.0), kp(0.032, 2.88), kp(0.0, 2.9)], Turn::round(s), galv, Vec3::ZERO);
    let (y, h, z) = (2.52f32, 0.56f32, -0.045f32);
    bxc(b, pm.paint, v3(0.0, y, z), v3(0.34, h, 0.008), hex("#8f9293"));
    if l == 2 {
        return;
    }
    turn(b, pm.satin, &[kp(0.033, 1.62), kp(0.033, 1.92)], Turn::round(s), hex("#e2b52c"), Vec3::ZERO);
    for dz in [-0.0045f32, 0.0045] {
        bxc(b, pm.satin, v3(0.0, y, z + dz), v3(0.33, h - 0.01, 0.002), hex("#eeede6"));
        bxc(b, pm.satin, v3(0.0, y + h / 2.0 - 0.08, z + dz * 1.3), v3(0.33, 0.14, 0.002), hex("#8c1d2a"));
        if l == 0 {
            for k in 0..3 {
                bxc(b, pm.satin, v3(-0.1 + k as f32 * 0.1, y - 0.06, z + dz * 1.3), v3(0.08, 0.1, 0.002), hex("#1d1f21"));
            }
            bxc(b, pm.satin, v3(0.0, y - 0.2, z + dz * 1.3), v3(0.26, 0.04, 0.002), hex("#1d1f21"));
        }
    }
}

/// Café table and two chairs (`cafeSet` 1.72 x 0.86 x 0.74 m), black bistro metal.
fn cafe_set(b: &mut Builder, pm: &PMats, l: usize) {
    let black = hex("#272a2b");
    let s = fa(l, 16);
    turn(b, pm.paint, &[kp(0.22, 0.0), kp(0.2, 0.02), kp(0.03, 0.04), kp(0.025, 0.7), kp(0.31, 0.71), kp(0.31, 0.74), kp(0.0, 0.745)], Turn::round(s), black, Vec3::ZERO);
    for sx in [-1.0f32, 1.0] {
        let cx = sx * 0.62;
        bxa(b, pm.paint, v3(cx - 0.2, 0.44, -0.2), v3(cx + 0.2, 0.465, 0.2), black);
        let back = cx + sx * 0.19;
        if l == 2 {
            bxa(b, pm.paint, v3(cx - 0.18, 0.0, -0.18), v3(cx + 0.18, 0.44, 0.18), black);
            bxa(b, pm.paint, v3(back - 0.02, 0.44, -0.19), v3(back + 0.02, 0.86, 0.19), black);
            continue;
        }
        for (x, z) in [(-0.17f32, -0.17f32), (0.17, -0.17), (-0.17, 0.17), (0.17, 0.17)] {
            sweep(b, pm.paint, &[v3(cx + x * 1.1, 0.0, z * 1.1), v3(cx + x, 0.44, z)], &[0.011], fa(l, 6), black, false);
        }
        for z in [-0.17f32, 0.17] {
            sweep(b, pm.paint, &[v3(back, 0.46, z), v3(back + sx * 0.04, 0.86, z * 0.95)], &[0.011], fa(l, 6), black, false);
        }
        if l == 0 {
            for k in 0..3 {
                let y = 0.6 + k as f32 * 0.09;
                let t = (y - 0.46) / 0.4;
                bxc(b, pm.paint, v3(back + sx * 0.04 * t, y, 0.0), v3(0.015, 0.035, 0.34), black);
            }
        } else {
            bxc(b, pm.paint, v3(back + sx * 0.03, 0.72, 0.0), v3(0.015, 0.24, 0.34), black);
        }
    }
}

/// Sandwich board (`sandwichBoard` 0.5 x 1.0 x 0.61 m): an A-frame of two chalkboards
/// in wooden frames, chalk lines on both faces.
fn sandwich_board(b: &mut Builder, pm: &PMats, l: usize) {
    let wood = hex("#6e5233");
    let board = hex("#232725");
    let chalk = hex("#d9d6cc");
    let a = 0.3f32;
    // Each board hangs from the hinge, turned out by `a`, its feet on the ground.
    let hinge = v3(0.0, 1.02 * a.cos() + 0.004, 0.0);
    for s in [-1.0f32, 1.0] {
        let q = Quat::from_rotation_x(s * a);
        let c = hinge + q * v3(0.0, -0.51, 0.0);
        let out = q * v3(0.0, 0.0, -s * 0.012);
        cube(b, pm.wood, c, v3(0.5, 1.02, 0.022), q, wood);
        if l == 2 {
            continue;
        }
        cube(b, pm.matte, c + out, v3(0.42, 0.86, 0.004), q, board);
        if l == 0 {
            for (k, (w, y)) in [(0.3f32, 0.3f32), (0.24, 0.17), (0.28, 0.06), (0.2, -0.06), (0.26, -0.17)].into_iter().enumerate() {
                let col = if k == 0 { hex("#d9a441") } else { chalk };
                cube(b, pm.matte, c + out * 1.25 + q * v3(0.0, y, 0.0), v3(w, if k == 0 { 0.05 } else { 0.022 }, 0.002), q, col);
            }
        }
    }
    if l < 2 {
        // The hinge bar across the top.
        cyl(b, pm.metal, 0.012, 0.012, 0.5, 6, hex("#55595b"), [0.0, 1.02 * a.cos(), 0.0], Some('x'));
    }
}

/// Utility cabinet (`utilityBox` 0.92 x 1.12 x 0.43 m): grey, on a concrete pad, a
/// lid overhang, two doors with handles toward the street, louvres on both ends.
fn utility_box(b: &mut Builder, pm: &PMats, l: usize) {
    let shell = hex(pal("cabinetShell"));
    let trim = hex(pal("cabinetTrim"));
    bxa(b, pm.concrete, v3(-0.49, 0.0, -0.25), v3(0.49, 0.06, 0.25), hex(pal("cabinetPlinth")));
    bxa(b, pm.paint, v3(-0.45, 0.06, -0.21), v3(0.45, 1.08, 0.21), shell);
    bxa(b, pm.paint, v3(-0.47, 1.08, -0.23), v3(0.47, 1.12, 0.23), shade(shell, 0.95));
    if l == 2 {
        return;
    }
    bxa(b, pm.paint, v3(-0.43, 0.1, -0.214), v3(-0.006, 1.04, -0.21), hex(pal("cabinetDoor")));
    bxa(b, pm.paint, v3(0.006, 0.1, -0.214), v3(0.43, 1.04, -0.21), hex(pal("cabinetDoor")));
    for x in [-0.06f32, 0.06] {
        bxc(b, pm.metal, v3(x, 0.62, -0.222), v3(0.025, 0.14, 0.02), trim);
    }
    if l == 0 {
        for sx in [-1.0f32, 1.0] {
            for k in 0..6 {
                bxc(b, pm.paint, v3(sx * 0.452, 0.72 + k as f32 * 0.035, 0.0), v3(0.008, 0.012, 0.26), trim);
            }
        }
        bxc(b, pm.satin, v3(0.22, 0.86, -0.2155), v3(0.12, 0.08, 0.002), hex("#e8e6dd"));
        bxc(b, pm.satin, v3(-0.25, 0.4, -0.2155), v3(0.09, 0.05, 0.002), hex("#d8b23a"));
    }
}

/// A galvanised tapered street-light pole to `top`: a flared anchor-base cover, the
/// shaft, a cap; the handhole and the pole tag near.
fn light_pole(b: &mut Builder, pm: &PMats, l: usize, top: f32) {
    let galv = hex("#b4b8b6");
    let s = fa(l, 16);
    turn(b, pm.galv, &[kp(0.18, 0.0), kp(0.18, 0.03), sp(0.14, 0.08), sp(0.122, 0.2), kp(0.118, 0.42), kp(0.106, 0.45), kp(0.068, top), sp(0.06, top + 0.03), kp(0.0, top + 0.05)], Turn::round(s), galv, Vec3::ZERO);
    if l == 0 {
        bxc(b, pm.galv, v3(0.0, 0.72, 0.112), v3(0.07, 0.16, 0.012), shade(galv, 0.85));
        bxc(b, pm.satin, v3(0.0, 2.6, -0.094), v3(0.05, 0.12, 0.004), hex("#d8d6cf"));
    }
}

/// A flat-bottomed LED cobra head along -z with its lens centre at `at` (the light's
/// position): a teardrop shell, the neck round the arm's slip fitter, the lens.
fn cobra_head(b: &mut Builder, pm: &PMats, l: usize, at: Vec3) {
    let shell = hex("#8e9396");
    let st: Vec<[f32; 4]> = if l == 2 {
        vec![[0.42, 0.14, 0.0, 0.16], [-0.38, 0.12, 0.0, 0.12]]
    } else {
        vec![[0.42, 0.06, 0.05, 0.13], [0.32, 0.13, 0.015, 0.17], [0.12, 0.18, -0.005, 0.18], [-0.12, 0.19, -0.005, 0.17], [-0.3, 0.15, 0.0, 0.125], [-0.38, 0.08, 0.012, 0.07]]
    };
    loft(b, pm.paint, &st, if l == 2 { 6 } else { fa(l, 16) }, 3.0, true, shell, at);
    if l < 2 {
        bxc(b, pm.glass, at + v3(0.0, -0.007, -0.04), v3(0.26, 0.006, 0.46), hex("#d9d7cc"));
    }
}

/// The street-light arm from the pole at `y0` to the head's neck at (`y1`, `-reach`): an
/// upswept tube rising off the pole and levelling out, with a brace near.
fn light_arm(b: &mut Builder, pm: &PMats, l: usize, y0: f32, y1: f32, reach: f32) {
    let galv = hex("#b4b8b6");
    let k = if l == 0 { 10 } else if l == 1 { 5 } else { 2 };
    let pts = bez([v3(0.0, y0, -0.02), v3(0.0, y0 + 0.4, -0.55 * reach / 2.9), v3(0.0, y1, -1.6 * reach / 2.9), v3(0.0, y1, -reach)], k);
    sweep(b, pm.galv, &pts, &[0.045, 0.042, 0.039, 0.036, 0.034, 0.032, 0.031, 0.03, 0.03, 0.03, 0.03], fa(l, 10), galv, true);
    turn(b, pm.galv, &[kp(0.085, y0 - 0.16), kp(0.085, y0 + 0.12)], Turn::round(fa(l, 14)), shade(galv, 0.9), Vec3::ZERO);
    if l == 0 {
        sweep(b, pm.galv, &bez([v3(0.0, y0 - 0.55, -0.07), v3(0.0, y0 - 0.25, -0.3), v3(0.0, y0 + 0.05, -0.55), v3(0.0, y0 + 0.3, -0.8)], 6), &[0.016], 6, galv, false);
    }
}

/// District cobra-head light (`lampCobra` 0.88 x 7.62 x 3.51 m): galvanised pole,
/// upswept arm, LED cobra head whose lens is at the light (`LAMP_HEAD.district`).
fn lamp_cobra(b: &mut Builder, pm: &PMats, cx: &StandInCtx, l: usize) {
    let [h, reach] = cx.district;
    light_pole(b, pm, l, h - 0.3);
    light_arm(b, pm, l, h - 0.55, h + 0.1, reach - 0.38);
    cobra_head(b, pm, l, v3(0.0, h, -reach));
}

/// Banner light (`lampBanner` 1.34 x 7.62 x 3.51 m): the cobra light with two banner
/// arms and a pair of fabric banners either side of the pole (the overhead's banner colours).
fn lamp_banner(b: &mut Builder, pm: &PMats, cx: &StandInCtx, l: usize) {
    lamp_cobra(b, pm, cx, l);
    let field = lin3([0.36, 0.07, 0.19]);
    let ink = lin3([0.58, 0.46, 0.36]);
    let galv = hex("#b4b8b6");
    let (y0, y1) = (4.15f32, 5.75f32);
    for sx in [-1.0f32, 1.0] {
        for y in [y0, y1] {
            sweep(b, pm.galv, &[v3(sx * 0.05, y, 0.0), v3(sx * 0.68, y, 0.0)], &[0.014], fa(l, 6), galv, true);
        }
        // The banner, held flat between its arms.
        let (xa, xb, ya, yb) = (sx * 0.1, sx * 0.65, y0 + 0.04, y1 - 0.04);
        quad(b, pm.matte, [v3(xa, ya, 0.0), v3(xb, ya, 0.0), v3(xb, yb, 0.0), v3(xa, yb, 0.0)], Vec3::Z, field);
        // The pale band across the middle, and (near) a smaller block of ink under it.
        let ym = (y0 + y1) * 0.5;
        bxa(b, pm.matte, v3(xa.min(xb), ym + 0.05, -0.004), v3(xa.max(xb), ym + 0.24, 0.004), ink);
        if l == 0 {
            bxa(b, pm.matte, v3(xa.min(xb) + 0.1, ym - 0.2, -0.005), v3(xa.max(xb) - 0.1, ym - 0.12, 0.005), ink);
        }
    }
}

// SFPUC, 2019-11-14. The casting proportions are visual estimates relative to
// the existing column fixture. Leave the light centre fixed on that socket.
// https://waterpowersewer.wordpress.com/2019/11/14/a-look-back-in-history-chinatown-decorative-streetlights/
const GRANT_PANE_RADIUS: f32 = 0.29;
const GRANT_PANE_HALF: f32 = 0.40;
const GRANT_PANE_AREA: f32 = 4.0 * GRANT_PANE_RADIUS * GRANT_PANE_HALF;

fn grant_lamp(b: &mut Builder, m: &PMats, h: f32, level: usize, glow: bool) {
    let bevel = crate::pbr_pipeline::edge_bevel();
    let (teal, gold, red) = (hex("#22877d"), hex("#d8a74d"), hex("#b62e22"));
    let oct = Turn::facets(8);
    let round = Turn::round(fa(level, 14));
    let shaft = if level == 0 { Turn::fluted(if bevel { 48 } else { 32 }, 8, 0.13) } else { round };
    let base = Vec3::ZERO;
    turn(b, m.iron, &[kp(0.23, 0.0), kp(0.23, 0.11), kp(0.19, 0.17), kp(0.18, 0.66)], oct, teal, base);
    turn(b, m.bronze, &[kp(0.2, 0.66), kp(0.2, 0.74), kp(0.14, 0.82)], oct, gold, base);
    turn(b, m.satin, &[kp(0.14, 0.82), kp(0.1, 1.12), kp(0.145, 1.2)], round, red, base);
    turn(b, m.paint, &[kp(0.11, 1.2), kp(0.078, h - 0.70), kp(0.163, h - 0.48)], shaft, teal, base);
    if level < 2 {
        for y in [1.2, 1.98, 2.76, 3.54, h - 0.70] {
            turn(b, m.bronze, &[kp(0.115, y), sp(0.13, y + 0.035), kp(0.106, y + 0.065)], round, gold, base);
        }
    }
    let socket = v3(0.0, h, 0.0);
    for side in [-1.0, 1.0] {
        // Paired cast dragons curling away from the shaft to the lantern seat.
        let p = |x: f32, y: f32| socket + v3(x * side, y, 0.0);
        sweep(b, m.metal, &[p(0.06,-1.56), p(0.3,-1.31), p(0.25,-1.1), p(0.37,-0.88),
            p(0.46,-0.69), p(0.34,-0.56), p(0.22,-0.5)], &[0.03,0.055,0.067,0.083,0.105,0.093,0.052], fa(level, 9), gold, true);
        if level == 0 {
            sweep(b, m.metal, &[p(0.49,-0.71), p(0.59,-0.68), p(0.63,-0.55)], &[0.038, 0.025, 0.005], if bevel { 10 } else { 5 }, gold, true);
            for z in [-0.095, 0.095] {
                turn(b, m.paint, &[kp(0.023,-0.025), kp(0.023,0.025)], round, red, p(0.438,-0.666) + Vec3::Z * z);
            }
        }
    }
    let a = GRANT_PANE_HALF;
    turn(b, m.satin, &[kp(0.16,-0.51), kp(0.34,-0.45), kp(0.34,-a)], oct, red, socket);
    turn(b, m.satin, &[kp(0.34,a), kp(0.51,a+0.06), kp(0.27,a+0.12), kp(0.075,a+0.29)], oct, red, socket);
    turn(b, m.bronze, &[kp(0.08,a+0.29), sp(0.06,a+0.39), kp(0.0,a+0.49)], round, gold, socket);
    if level < 2 {
        let strut_sides = if bevel && level == 0 { 8 } else { 4 };
        for i in 0..8 {
            let (s, c) = ((i as f32 + 0.5) * std::f32::consts::FRAC_PI_4).sin_cos();
            let p = |r: f32, y: f32| socket + v3(r * c, y, r * s);
            sweep(b, m.bronze, &[p(0.255,-a), p(GRANT_PANE_RADIUS,a)], &[0.019], strut_sides, gold, false);
            if level == 0 {
                // Upturned eaves and the suspended bronze bells.
                sweep(b, m.satin, &[p(0.41,a+0.06), p(0.55,a+0.105), p(0.61,a+0.19)], &[0.055,0.039,0.008], if bevel { 10 } else { 5 }, red, true);
                turn(b, m.bronze, &[kp(0.047,-0.13), kp(0.022,-0.07), kp(0.009,0.0)], Turn::facets(6), gold, p(0.49,a+0.06));
            }
        }
    }
    dirt(b, 0, dirt_of("lampHistoric"));
    mottle(b, 0, 0.11);
    let first = b.v.len();
    turn(b, m.glass, &[kp(0.255,-a), kp(GRANT_PANE_RADIUS,a)], oct, hex("#efe4c8"), socket);
    if glow {
        // Same pane encoding as add_mesh_glow, written after patina so the
        // colour channels retain their photometric values.
        let q = |x: f32| (x * 255.0).round() as u8;
        for v in &mut b.v[first..] {
            v.color = [q(GRANT_PANE_AREA / 0.5), q(h / 10.0), 255, 64];
        }
    }
}

/// Historic ornamental light (`lampHistoric`, the Market Street family): an
/// octagonal plinth, a fluted bell base with rings, a fluted cast-iron shaft, a
/// collar and a six-sided lantern with its glass round the light (`LAMP_HEAD.column`),
/// a roof and a finial. Painted dark green-black.
fn lamp_historic(b: &mut Builder, pm: &PMats, cx: &StandInCtx, l: usize) {
    let iron = hex("#26332d");
    let glass = hex("#efe4c8");
    let hc = cx.column;
    let s = fa(l, 24);
    turn(b, pm.paint, &[kp(0.25, 0.0), kp(0.25, 0.1), kp(0.21, 0.14)], Turn::facets(8), iron, Vec3::ZERO);
    let bell = if l == 0 { Turn::fluted(s, 16, 0.07) } else { Turn::round(s) };
    turn(b, pm.paint, &[kp(0.195, 0.14), sp(0.188, 0.3), kp(0.16, 0.6), kp(0.178, 0.62), kp(0.178, 0.69), kp(0.152, 0.71), sp(0.122, 0.98), kp(0.096, 1.24)], bell, iron, Vec3::ZERO);
    turn(b, pm.paint, &[kp(0.108, 1.24), sp(0.112, 1.275), kp(0.108, 1.31)], Turn::round(s), iron, Vec3::ZERO);
    let shaft = if l == 0 { Turn::fluted(s, 12, 0.1) } else { Turn::round(fa(l, 12)) };
    turn(b, pm.paint, &[kp(0.082, 1.31), kp(0.066, hc - 0.72)], shaft, iron, Vec3::ZERO);
    turn(b, pm.paint, &[kp(0.082, hc - 0.72), kp(0.082, hc - 0.66), sp(0.105, hc - 0.6), kp(0.13, hc - 0.52), kp(0.13, hc - 0.46), kp(0.09, hc - 0.44)], Turn::round(s), iron, Vec3::ZERO);
    let six = Turn::facets(6);
    turn(b, pm.paint, &[kp(0.09, hc - 0.44), kp(0.17, hc - 0.32), kp(0.17, hc - 0.28)], six, iron, Vec3::ZERO);
    turn(b, pm.glass, &[kp(0.155, hc - 0.28), kp(0.212, hc + 0.26)], six, glass, Vec3::ZERO);
    turn(b, pm.paint, &[kp(0.25, hc + 0.26), kp(0.25, hc + 0.3), kp(0.08, hc + 0.47), kp(0.05, hc + 0.5)], six, iron, Vec3::ZERO);
    turn(b, pm.paint, &[kp(0.05, hc + 0.5), sp(0.048, hc + 0.56), sp(0.032, hc + 0.6), kp(0.012, hc + 0.66), kp(0.0, hc + 0.8)], Turn::round(fa(l, 10)), iron, Vec3::ZERO);
    if l < 2 {
        for k in 0..6 {
            let a = (k as f32 + 0.5) / 6.0 * std::f32::consts::TAU + std::f32::consts::PI / 6.0;
            let (sn, cs) = a.sin_cos();
            sweep(b, pm.paint, &[v3(cs * 0.16, hc - 0.28, sn * 0.16), v3(cs * 0.218, hc + 0.26, sn * 0.218)], &[0.012], 4, iron, false);
        }
    }
}

/// Wood distribution pole (overhead `utilityPole` 2.44 x 11.73 x 1.25 m): the shaft,
/// two crossarms on the -z face with pin insulators at the wire seats and braces,
/// a pole-top transformer can on the +z face above the hardware floor, step bolts.
fn dist_pole(b: &mut Builder, pm: &PMats, cx: &StandInCtx, l: usize) {
    let wood = hex("#5e4c3a");
    let arm = hex("#6a5640");
    let porcelain = hex("#c9c7be");
    let steel = hex("#868b8c");
    let [h, hw, arm_len] = cx.pole;
    let r_at = |y: f32| 0.19 + (0.13 - 0.19) * ((y - 0.3) / (h - 0.3)).clamp(0.0, 1.0);
    turn(b, pm.wood, &[kp(0.2, 0.0), kp(0.19, 0.3), kp(0.13, h - 0.02), kp(0.1, h + 0.02)], Turn::round(fa(l, 14)), wood, Vec3::ZERO);
    for a in &cx.arms {
        let top = a[2] - 0.16;
        let r = r_at(top);
        let (z0, z1) = (-(r + 0.095), -r + 0.005);
        bxa(b, pm.wood, v3(-arm_len / 2.0, top - 0.11, z0), v3(arm_len / 2.0, top, z1), arm);
        let zc = (z0 + z1) * 0.5;
        if l < 2 {
            for x in [-0.6f32, 0.6] {
                let p0 = v3(x, top - 0.11, zc);
                let p1 = v3(0.0, top - 0.72, -r_at(top - 0.72) - 0.01);
                let d = p1 - p0;
                cube(b, pm.metal, (p0 + p1) * 0.5, v3(0.04, d.length(), 0.008), Quat::from_rotation_arc(Vec3::Y, d.normalize()), steel);
            }
        }
        for x in [a[0], a[1]] {
            if l == 0 {
                turn(b, pm.glass, &[kp(0.014, top), kp(0.014, top + 0.03), kp(0.055, top + 0.05), kp(0.048, top + 0.075), kp(0.058, top + 0.1), kp(0.045, top + 0.125), kp(0.04, top + 0.15), kp(0.0, a[2])], Turn::round(fa(l, 10)), porcelain, v3(x, 0.0, zc));
            } else if l == 1 {
                turn(b, pm.glass, &[kp(0.05, top), kp(0.045, a[2])], Turn::round(6), porcelain, v3(x, 0.0, zc));
            }
        }
    }
    // Transformer can: body, lid, two bushings, the hanger bands.
    let (y0, y1) = (hw + 0.1, hw + 0.95);
    let rz = r_at(y1) + 0.27;
    let tank = hex("#8f9593");
    turn(b, pm.paint, &[kp(0.24, y0), kp(0.24, y1), sp(0.2, y1 + 0.06), kp(0.0, y1 + 0.08)], Turn::round(fa(l, 16)), tank, v3(0.0, 0.0, rz));
    if l < 2 {
        bxa(b, pm.metal, v3(-0.07, y0 + 0.15, r_at(y0) - 0.02), v3(0.07, y1 - 0.15, rz - 0.22), steel);
        for x in [-0.09f32, 0.09] {
            turn(b, pm.glass, &[kp(0.025, y1 + 0.04), kp(0.025, y1 + 0.2), kp(0.0, y1 + 0.22)], Turn::round(6), shade(porcelain, 0.55), v3(x, 0.0, rz));
        }
    }
    if l == 0 {
        for k in 0..10 {
            let y = 2.4 + k as f32 * 0.6;
            if y > hw - 0.2 {
                break;
            }
            let a = if k % 2 == 0 { 0.5f32 } else { 0.5 + std::f32::consts::PI };
            let d = v3(a.cos(), 0.0, a.sin());
            sweep(b, pm.metal, &[d * (r_at(y) - 0.02) + Vec3::Y * y, d * (r_at(y) + 0.17) + Vec3::Y * y, d * (r_at(y) + 0.17) + Vec3::Y * (y + 0.04)], &[0.009], 5, steel, false);
        }
        bxc(b, pm.satin, v3(0.0, 2.0, -r_at(2.0) - 0.003), v3(0.08, 0.06, 0.006), hex("#c9cccd"));
    }
}

/// The cobra-head luminaire a distribution pole carries (overhead `cobraArm` 1.83 x
/// 0.66 x 0.44 m, along +x from the pole face): a mounting plate, the curved arm, a
/// brace, the head at the arm's end.
fn cobra_arm(b: &mut Builder, pm: &PMats, l: usize) {
    let galv = hex("#b4b8b6");
    bxa(b, pm.galv, v3(-0.1, -0.16, -0.07), v3(0.02, 0.16, 0.07), shade(galv, 0.9));
    let k = if l == 0 { 8 } else if l == 1 { 4 } else { 2 };
    sweep(b, pm.galv, &bez([v3(0.0, 0.02, 0.0), v3(0.5, 0.06, 0.0), v3(0.95, 0.3, 0.0), v3(1.22, 0.33, 0.0)], k), &[0.032], fa(l, 10), galv, true);
    if l < 2 {
        sweep(b, pm.galv, &[v3(0.0, -0.13, 0.0), v3(0.62, 0.08, 0.0)], &[0.014], 6, galv, false);
    }
    let from = b.v.len();
    cobra_head(b, pm, l, Vec3::ZERO);
    // The head along -z with its neck at z 0.42: turned onto +x, the neck at the arm's end.
    xform(b, from, Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2), v3(1.22 + 0.42, 0.25, 0.0));
}

/// Chinatown lantern (overhead `lantern` 0.45 x 0.55 x 0.46 m, foot at its tassel): a
/// ribbed red silk body between gold caps, the tassel below, the hook above.
fn lantern(b: &mut Builder, pm: &PMats, l: usize) {
    let red = hex("#b3221c");
    let gold = hex("#c49a3c");
    let s = fa(l, 16);
    turn(b, pm.matte, &[kp(0.0, 0.0), kp(0.032, 0.02), kp(0.024, 0.12), kp(0.012, 0.14)], Turn::round(fa(l, 8)), hex("#8f1a16"), Vec3::ZERO);
    turn(b, pm.metal, &[kp(0.012, 0.14), kp(0.095, 0.15), kp(0.095, 0.172)], Turn::round(s), gold, Vec3::ZERO);
    let rows = if l == 0 { 8 } else { 4 };
    let prof: Vec<[f32; 3]> = (0..=rows)
        .map(|i| {
            let t = i as f32 / rows as f32;
            let a = (t - 0.5) * std::f32::consts::PI * 0.86;
            sp(0.095 + (0.225 - 0.095) * a.cos().powf(1.4) / 1.0, 0.172 + t * 0.3)
        })
        .collect();
    let body = if l == 0 { Turn::fluted(s, 16, 0.06) } else { Turn::round(s) };
    turn(b, pm.matte, &prof, body, red, Vec3::ZERO);
    turn(b, pm.metal, &[kp(0.095, 0.472), kp(0.095, 0.494), kp(0.025, 0.505)], Turn::round(s), gold, Vec3::ZERO);
    if l < 2 {
        turn(b, pm.metal, &[kp(0.008, 0.5), kp(0.008, 0.55)], Turn::round(4), shade(gold, 0.6), Vec3::ZERO);
    }
}

/// Canary Island date palm (`palm` 8.73 x 10 x 8.31 m, the Dolores Street and
/// Embarcadero palm): a thick ringed trunk of leaf bases, the "pineapple" boss under
/// the crown, a dense crown of long arching pinnate fronds (geometry, no alpha:
/// each a folded ribbon whose edge is cut into leaflet teeth near), the oldest
/// fronds yellowing and the dead ones hanging. Fronds sway with the wind.
fn palm(b: &mut Builder, pm: &PMats, l: usize) {
    let trunk = hex("#7a6a55");
    let boss = hex("#8b7650");
    let greens = [hex("#4b6a31"), hex("#57763a"), hex("#43602c")];
    let old = hex("#7f7a3c");
    let dead = hex("#776045");
    let top = 7.7f32;
    // Trunk: bands of leaf-base ridges (near), a plain taper further out.
    if l == 0 {
        let bands = 14;
        for k in 0..bands {
            let y0 = 0.25 + k as f32 * (top - 0.6) / bands as f32;
            let y1 = y0 + (top - 0.6) / bands as f32;
            let r = 0.47 - 0.05 * (k as f32 / bands as f32) + if k > bands - 4 { 0.035 * (k - (bands - 4)) as f32 } else { 0.0 };
            let c = shade(trunk, if k % 2 == 0 { 1.0 } else { 0.86 });
            turn(b, pm.matte, &[kp(r * 0.97, y0), kp(r * 1.05, y0 + (y1 - y0) * 0.75), kp(r * 0.97, y1)], Turn { open: true, ..Turn::round(10) }, c, Vec3::ZERO);
        }
        turn(b, pm.matte, &[kp(0.62, 0.0), sp(0.52, 0.12), kp(0.46, 0.25)], Turn::round(12), shade(trunk, 0.8), Vec3::ZERO);
    } else {
        turn(b, pm.matte, &[kp(0.58, 0.0), kp(0.47, 0.3), kp(0.43, 4.0), kp(0.5, top - 0.35)], Turn::round(fa(l, 12)), trunk, Vec3::ZERO);
    }
    let bt = if l == 0 { Turn::fluted(14, 9, 0.16) } else { Turn::round(fa(l, 12)) };
    turn(b, pm.matte, &[kp(0.5, top - 0.4), sp(0.68, top - 0.05), sp(0.62, top + 0.35), kp(0.34, top + 0.6)], bt, boss, Vec3::ZERO);
    // Fronds: (count, segments, teeth).
    let (n, segs, teeth) = match l {
        0 => (36u32, 9u32, true),
        1 => (20, 5, false),
        _ => (12, 3, false),
    };
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n {
        let f = i as f32 / n as f32;
        let phi = i as f32 * golden;
        // Elevation from steep (young, top) to drooping (old) to hanging (dead).
        let (elev, len, droop, col) = if f < 0.22 {
            (1.15 - f * 1.6, 3.7, 0.26, greens[(i % 3) as usize])
        } else if f < 0.84 {
            (0.75 - (f - 0.22) * 1.15, 4.6, 0.55, greens[(i % 3) as usize])
        } else if f < 0.94 {
            (-0.2, 4.2, 0.45, old)
        } else {
            (-1.2, 2.8, 0.12, dead)
        };
        let len = len * (0.92 + 0.16 * ((i * 7 % 5) as f32 / 4.0));
        let d0 = v3(elev.cos() * phi.cos(), elev.sin(), elev.cos() * phi.sin());
        let root = v3(phi.cos() * 0.32, top + 0.4 - f * 0.8, phi.sin() * 0.32);
        let fold = 0.38f32;
        // The far levels' fewer fronds are wider, so the crown keeps its mass.
        let wide = if l == 0 { 1.0 } else { 1.0 + 0.35 * l as f32 };
        let base = b.v.len() as u32;
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            let p = root + d0 * (len * t) - Vec3::Y * (droop * len * t * t);
            let tan = (d0 * len - Vec3::Y * (2.0 * droop * len * t)).normalize();
            let side = tan.cross(Vec3::Y).normalize_or(Vec3::X);
            let up = side.cross(tan);
            let mut w = 0.52 * wide * (std::f32::consts::PI * (t * 1.08).min(1.0)).sin().max(0.0).powf(0.6) * (1.0 - 0.3 * t);
            if t < 0.1 {
                w *= t / 0.1;
            }
            if teeth && k % 2 == 1 {
                w *= 0.68;
            }
            let shade_k = 0.85 + 0.25 * t;
            let c = shade(col, shade_k);
            let sway = (0.35 * t).to_bits();
            let nl = (up * fold.cos() - side * fold.sin()).normalize();
            let nr = (up * fold.cos() + side * fold.sin()).normalize();
            for (pos, nrm) in [(p, up), (p + side * (w * fold.cos()) + up * (w * fold.sin()), nl), (p - side * (w * fold.cos()) + up * (w * fold.sin()), nr)] {
                let id = b.vert(pos.to_array(), nrm.to_array(), [t, 0.0], c, pm.matte);
                b.v[id as usize].pad = sway;
            }
        }
        for k in 0..segs {
            let (a, c) = (base + k * 3, base + (k + 1) * 3);
            b.tri(false, a, a + 1, c + 1);
            b.tri(false, a, c + 1, c);
            b.tri(false, a, c + 2, a + 2);
            b.tri(false, a, c, c + 2);
        }
    }
}

/// Builds level `l` of the stand-in for `name` into `b`; false for a name with none.
fn stand_in_level(name: &str, b: &mut Builder, pm: &PMats, cx: &StandInCtx, l: usize) -> bool {
    match name {
        "hydrant" => hydrant(b, pm, l),
        "parkingMeter" => parking_meter(b, pm, l),
        "payStation" => pay_station(b, pm, l),
        "signPole" => sign_pole(b, pm, l),
        "bollard" => bollard(b, pm, l),
        "wasteBin" => waste_bin(b, pm, l),
        "bikeRack" => bike_rack(b, pm, l),
        "newsBox" => news_box(b, pm, l),
        "mailbox" => mailbox(b, pm, l),
        "lampHistoric" => lamp_historic(b, pm, cx, l),
        "lampBanner" => lamp_banner(b, pm, cx, l),
        "lampCobra" => lamp_cobra(b, pm, cx, l),
        "bench" => bench(b, pm, l),
        "transitShelter" => transit_shelter(b, pm, l),
        "busStopFlag" => bus_stop_flag(b, pm, l),
        "cafeSet" => cafe_set(b, pm, l),
        "sandwichBoard" => sandwich_board(b, pm, l),
        "utilityBox" => utility_box(b, pm, l),
        "utilityPole" => dist_pole(b, pm, cx, l),
        "cobraArm" => cobra_arm(b, pm, l),
        "lantern" => lantern(b, pm, l),
        "palm" => palm(b, pm, l),
        _ => return false,
    }
    true
}

/// How strongly a kind takes the road dirt (0: it hangs overhead).
fn dirt_of(name: &str) -> f32 {
    match name {
        "cobraArm" | "lantern" => 0.0,
        "palm" | "utilityPole" => 0.35,
        _ => 0.55,
    }
}

/// The stand-in for `name` as model `id` (three levels, `lod` edges, `cast` cascades),
/// as the GLB would have been set. False (nothing added) for a kind with no stand-in.
fn stand_in(out: &mut Out, pm: &PMats, cx: &StandInCtx, name: &str, id: u32, lod: [f32; 4], cast: u32) -> bool {
    let mut ids = [NONE; 3];
    for (l, slot) in ids.iter_mut().enumerate() {
        if !stand_in_level(name, &mut out.b, pm, cx, l) {
            out.b = Builder::default();
            return false;
        }
        let k = dirt_of(name);
        if k > 0.0 {
            dirt(&mut out.b, 0, k);
        }
        mottle(&mut out.b, 0, 0.08);
        *slot = out.finish();
    }
    out.set(id, ids, lod, cast, 0.0);
    out.sources.push(format!("{name}: procedural stand-in (its GLB is not in this checkout)"));
    true
}

/// The stand-ins' materials and context, made on the first stand-in a cook needs.
fn stand_kit(stand: &mut Option<(PMats, StandInCtx)>, out: &mut Out, js: &JsProps, x: &LibExtras, plain: [u32; 3]) -> (PMats, StandInCtx) {
    stand.get_or_insert_with(|| (PMats::push(out.materials, plain[0], plain[1], plain[2]), StandInCtx::load(js, x.overhead))).clone()
}

/// Whether `name`'s GLB failed to load (`props_lib` records it in `missing`).
fn glb_absent(out: &Out, name: &str) -> bool {
    let tag = format!("{name}: ");
    out.missing.iter().any(|m| m.starts_with(&tag))
}

/// The vehicle signal head without its GLB: the props library's own lens discs (lit by the
/// lamp channel, sized from `signal-lens-size`) kept as they are, the box round them
/// replaced by a black three-section housing with doors, lens rims, tunnel visors open
/// underneath and the top hanger (`headHalfHeightM` the housing's half height).
fn signal_head_stand_in(out: &mut Out, pm: &PMats, cx: &StandInCtx) {
    let old = out.models[Model::SignalHead as usize];
    let black = hex("#1d2022");
    let mut ids = [NONE; 3];
    for (l, slot) in ids.iter_mut().enumerate().take(2) {
        let src = old.meshes[l.min(1)];
        if src == NONE {
            return;
        }
        let g = out.meshes[src as usize];
        // Copy the lens triangles and find each lens's centre and radius.
        let mut lens: Vec<(u32, Vec3, f32)> = vec![];
        let tris: Vec<u32> = out.i[g.first as usize..(g.first + g.count) as usize].to_vec();
        for t in tris.chunks_exact(3) {
            let vs: Vec<PropVertex> = t.iter().map(|&k| out.v[(g.base_vertex + k as i32) as usize]).collect();
            let mat = vs[0].material;
            if out.materials.get(mat as usize).is_none_or(|m| m.flags & P_LENS == 0) {
                continue;
            }
            let base = out.b.v.len() as u32;
            for v in &vs {
                out.b.v.push(*v);
            }
            out.b.tri(false, base, base + 1, base + 2);
            if !lens.iter().any(|e| e.0 == mat) {
                lens.push((mat, Vec3::from(vs[0].pos), 0.0));
            }
        }
        // The fan centre is each disc's first vertex; its radius the farthest vertex.
        for e in &mut lens {
            for v in &out.b.v {
                if v.material == e.0 {
                    e.2 = e.2.max(Vec3::from(v.pos).distance(e.1));
                }
            }
        }
        if lens.is_empty() {
            return;
        }
        let face = lens[0].1.z;
        let hh = cx.head_half;
        let b = &mut out.b;
        let (w, back) = (0.21f32, -0.14f32);
        if l == 0 {
            for e in &lens {
                let y = e.1.y;
                let sec = (2.0 * hh) / 3.0;
                bxa(b, pm.paint, v3(-w, y - sec / 2.0 + 0.004, back), v3(w, y + sec / 2.0 - 0.004, face - 0.022), black);
                bxa(b, pm.paint, v3(-w + 0.012, y - sec / 2.0 + 0.016, face - 0.022), v3(w - 0.012, y + sec / 2.0 - 0.016, face - 0.004), shade(black, 1.15));
                torus(b, pm.paint, e.2 + 0.008, 0.01, 20, 4, black, [0.0, y, face + 0.002], Some('z'));
                // Tunnel visor: a three-quarter tube open underneath.
                let r = e.2 + 0.03;
                let (n, deep) = (if crate::pbr_pipeline::edge_bevel() { 28u32 } else { 14u32 }, 0.24f32);
                let vb = b.v.len() as u32;
                for k in 0..=n {
                    let a = -0.35 + (std::f32::consts::PI + 0.7) * k as f32 / n as f32;
                    let (sn, cs) = a.sin_cos();
                    for z in [face - 0.004, face + deep] {
                        b.vert([cs * r, y + sn * r, z], [cs, sn, 0.0], [0.0; 2], black, pm.paint);
                    }
                }
                for k in 0..n {
                    let a = vb + k * 2;
                    b.tri(false, a, a + 2, a + 3);
                    b.tri(false, a, a + 3, a + 1);
                }
            }
            turn(b, pm.paint, &[kp(0.032, hh - 0.01), kp(0.032, hh + 0.13)], Turn::round(fa(0, 10)), black, Vec3::ZERO);
            bxa(b, pm.paint, v3(-0.08, hh - 0.01, -0.06), v3(0.08, hh + 0.02, 0.06), black);
            bxa(b, pm.paint, v3(-0.05, -hh - 0.02, -0.05), v3(0.05, -hh, 0.05), black);
        } else {
            bxa(b, pm.paint, v3(-w, -hh, back), v3(w, hh, face - 0.004), black);
            for e in &lens {
                bxa(b, pm.paint, v3(-e.2 - 0.03, e.1.y + e.2 + 0.01, face), v3(e.2 + 0.03, e.1.y + e.2 + 0.03, face + 0.22), black);
            }
            bxa(b, pm.paint, v3(-0.03, hh, -0.03), v3(0.03, hh + 0.13, 0.03), black);
        }
        *slot = out.finish();
    }
    ids[2] = ids[1];
    out.set(Model::SignalHead as u32, ids, old.lod, old.cast[0], 0.0);
    out.sources.push("signalHead: procedural housing round the lens discs (its GLB is not in this checkout)".into());
}

#[cfg(test)]
mod stand_in_tests {
    use super::*;

    #[test]
    fn physical_materials_boat_atlas_preserves_the_complete_finish() {
        let mut out = Out {
            b: Builder::with_surfaces(true),
            meshes: &mut vec![], v: &mut vec![], i: &mut vec![], models: &mut vec![],
            materials: &mut vec![], layers: &mut vec![], sources: &mut vec![], missing: &mut vec![],
        };
        let mut atlases = vec![];
        let mut maps = [Some((1, 1, vec![140; 3])), None, None];
        let paint = boat_material(&mut out, &maps, 0., &mut atlases);
        maps[2] = Some((1, 1, vec![255, 64, 255]));
        let polished = boat_material(&mut out, &maps, 0., &mut atlases);
        assert_ne!(paint, polished);
        assert_eq!(polished, boat_material(&mut out, &maps, 0., &mut atlases));
        maps[1] = Some((1, 1, vec![155, 128, 252]));
        assert_ne!(polished, boat_material(&mut out, &maps, 0., &mut atlases));
        assert_eq!(out.layers.len(), 3);
        assert_eq!(&out.layers[1][2][..3], &[255, 64, 255]);
        assert_eq!(&out.layers[2][1][..3], &[155, 128, 252]);
    }

    #[test]
    fn prop_cylinder_lathe_preserves_profile_corners_and_closes_poles_and_seams() {
        let profile = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.8], [0.4, 1.0], [0.0, 1.1]];
        let mut b = Builder::with_surfaces(true);
        lathe(&mut b, 7, &profile, 8, [255; 3], [0.0; 3]);
        // One triangle per sector at each pole, two for each intervening band.
        assert_eq!(b.opaque.len(), 8 * 6 * 3);
        for tri in b.opaque.chunks_exact(3) {
            let verts = [tri[0], tri[1], tri[2]].map(|i| &b.v[i as usize]);
            let [a, b, c] = verts.map(|v| Vec3::from(v.pos));
            let face = (b - a).cross(c - a);
            let [p, q, r] = verts.map(|v| glam::Vec2::new(v.uv[0] as f32, v.uv[1] as f32));
            assert!((q - p).perp_dot(r - p).abs() > 0.0);
            for v in verts {
                let [x, y, z, _] = v.normal;
                assert!(face.dot(Vec3::new(x as f32, y as f32, z as f32)) > 0.0);
            }
        }
        for [radius, y] in profile {
            let start = [radius, y, 0.0];
            assert!(b.v.iter().any(|v| v.pos == start && v.uv[0] == 0));
        }
        for v in b.v.iter().filter(|v| v.uv[0] == 0) {
            assert!(b.v.iter().any(|w| w.uv == [u16::MAX, v.uv[1]] && w.pos == v.pos && w.normal == v.normal));
        }
        for normal in [[0, -127, 0, 0], [127, 0, 0, 0]] {
            assert!(b.v.iter().any(|v| v.pos == [0.5, 0.0, 0.0] && v.normal == normal));
        }
        let mut off = Builder::with_surfaces(false);
        lathe(&mut off, 7, &profile, 8, [255; 3], [0.0; 3]);
        assert_eq!(off.opaque.len(), 8 * 8 * 3);
        assert!(off.v.iter().all(|v| v.uv == [0, 0]));
    }

    #[test]
    fn prop_cylinder_rotated_caps_and_cone_tips_have_outward_faces_and_usable_uvs() {
        for axis in [None, Some('x'), Some('z')] {
            for (bottom, top) in [(0.6, 0.4), (0.6, 0.0), (0.0, 0.4)] {
                let mut b = Builder::with_surfaces(true);
                cyl(&mut b, 7, top, bottom, 1.0, 8, [255; 3], [1.0, -3.0, 2.0], axis);
                let axial = match axis {
                    Some('x') => -Vec3::X,
                    Some('z') => Vec3::Z,
                    _ => Vec3::Y,
                };
                let mut caps = [0, 0];
                for tri in b.opaque.chunks_exact(3) {
                    let verts = [tri[0], tri[1], tri[2]].map(|i| &b.v[i as usize]);
                    let [a, b, c] = verts.map(|v| Vec3::from(v.pos));
                    let face = (b - a).cross(c - a);
                    let [p, q, r] = verts.map(|v| glam::Vec2::new(v.uv[0] as f32, v.uv[1] as f32));
                    assert!((q - p).perp_dot(r - p).abs() > 0.0);
                    for v in verts {
                        let [x, y, z, _] = v.normal;
                        let n = Vec3::new(x as f32, y as f32, z as f32);
                        assert!(face.dot(n) > 0.0);
                    }
                    if face.cross(axial).length_squared() == 0.0 {
                        let positive = face.dot(axial) > 0.0;
                        caps[usize::from(positive)] += 1;
                        for v in verts {
                            let [x, y, z, _] = v.normal;
                            let n = Vec3::new(x as f32, y as f32, z as f32);
                            assert_eq!(n.dot(axial), if positive { 127.0 } else { -127.0 });
                        }
                    }
                }
                let rims = [bottom, top].map(|r| if r > 0.0 { 8 } else { 0 });
                assert_eq!(caps, rims);
                assert_eq!(b.opaque.len(), 6 * (rims[0] + rims[1]));
            }
        }
    }

    /// (the vegetation programme's channel contract) `arbor_mesh` uploads an arbor form as
    /// `tree_mesh_bark` does, byte for byte, but for each leaf vertex's colour alpha, its card id
    /// (wood keeps 255), and the normal's w, the crown bake's sky visibility (0 on the base); a
    /// card's layer slot 0 takes the first leaf material.
    #[test]
    fn an_arbor_form_uploads_as_before_but_for_its_card_ids() {
        let lib = eo_props::arbor::cook_all_with(None, 8).unwrap();
        let (m_bark, m_leaf) = (7u32, 11u32);
        let mut leaf_vertices = 0usize;
        for f in lib.forms.iter().flatten() {
            let (mut a, mut b) = (Builder::default(), Builder::default());
            tree_mesh_bark(&mut a, &f.mesh, m_bark, m_leaf, f32::INFINITY);
            arbor_mesh(&mut b, f, m_bark, &[m_leaf], f32::INFINITY);
            assert_eq!((a.v.len(), &a.opaque, &a.cut), (b.v.len(), &b.opaque, &b.cut));
            for (k, (x, y)) in a.v.iter().zip(&b.v).enumerate() {
                let leaf = f.mesh.part[k] != 0;
                let mut y2 = *y;
                if leaf {
                    assert_eq!(y.color[3], f.side.card_id[k]);
                    assert!(y.color[3] < 255);
                    leaf_vertices += 1;
                    y2.color[3] = 255;
                }
                assert_eq!(y.normal[3], 0, "no crown bake on the base");
                assert_eq!(bytemuck::bytes_of(x), bytemuck::bytes_of(&y2), "{:?} v{} {:?} vertex {k}", f.taxon, f.variant, f.level);
            }
        }
        assert!(leaf_vertices > 100_000, "{leaf_vertices} leaf vertices");
        // a vertex with alpha 255 and w 0 is `vert`'s
        let (mut a, mut b) = (Builder::default(), Builder::default());
        a.vert([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.25, 0.5], [10, 20, 30], 4);
        b.vert_rgba([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], 0, [0.25, 0.5], [10, 20, 30, 255], 4);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&a.v), bytemuck::cast_slice::<_, u8>(&b.v));
    }

    #[test]
    fn the_shaders_model_ids_are_the_enums() {
        let src = crate::wgsl!("props_types.wgsl");
        for (name, m) in [("PR_TREE", Model::Tree), ("PR_PALM", Model::Palm), ("PR_TACTILE_PAD", Model::TactilePad), ("PR_TREE_BASIN", Model::TreeBasin)] {
            assert!(src.contains(&format!("const {name}: u32 = {}u;", m as u32)), "{name} is not Model::{m:?}");
        }
        assert!(src.contains(&format!("const PR_TREE_BASE: u32 = {}u;", TREE_BASE)), "PR_TREE_BASE is not TREE_BASE");
        assert!(src.contains(&format!("const PR_OH_BASE: u32 = {}u;", OH_BASE)), "PR_OH_BASE is not OH_BASE");
        assert!(crate::wgsl!("props_draw.wgsl").contains(&format!("const PR_CROWN: u32 = {}u;", P_CROWN)), "PR_CROWN is not P_CROWN");
        assert!(crate::wgsl!("props_shadow.wgsl").contains(&format!("const PR_S_CROWN: u32 = {}u;", P_CROWN)), "PR_S_CROWN is not P_CROWN");
        // the basin's trunk offset the shader decodes is the one eo-props encodes.
        let draw = crate::wgsl!("props_draw.wgsl");
        assert!(draw.contains(&format!("const PR_BASIN_TRUNK_STEP_M: f32 = {};", eo_props::basins::TRUNK_STEP_M)), "PR_BASIN_TRUNK_STEP_M is not basins::TRUNK_STEP_M");
        for (slope, x) in [(0.0, 0.0), (-0.12, 0.35), (0.3, -0.6)] {
            let v = eo_props::basins::encode(slope, x);
            assert!((eo_props::basins::slope_of(v) - slope).abs() < 1e-3 && (eo_props::basins::trunk_of(v) - x).abs() <= eo_props::basins::TRUNK_STEP_M / 2.0);
        }
    }

    const KINDS: [&str; 22] = [
        "hydrant", "parkingMeter", "payStation", "signPole", "bollard", "wasteBin", "bikeRack", "newsBox", "mailbox", "lampHistoric", "lampBanner", "lampCobra", "bench", "transitShelter", "busStopFlag", "cafeSet", "sandwichBoard", "utilityBox", "utilityPole", "cobraArm", "lantern", "palm",
    ];

    fn ctx() -> (JsProps, StandInCtx) {
        let js = JsProps::load().unwrap();
        let oh = eo_props::overhead::OverheadJs::load().unwrap();
        let cx = StandInCtx::load(&js, Some(&oh));
        (js, cx)
    }

    fn pm() -> PMats {
        PMats { paint: 0, metal: 1, matte: 2, galv: 3, glass: 4, satin: 5, iron: 6, bronze: 7, wood: 8, concrete: 9 }
    }

    fn level(name: &str, cx: &StandInCtx, l: usize) -> Builder {
        let mut b = Builder::default();
        assert!(stand_in_level(name, &mut b, &pm(), cx, l), "{name} has a stand-in");
        dirt(&mut b, 0, dirt_of(name));
        b
    }

    fn bounds(b: &Builder) -> (Vec3, Vec3) {
        b.v.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(mn, mx), v| (mn.min(Vec3::from(v.pos)), mx.max(Vec3::from(v.pos))))
    }

    #[test]
    fn chinatown_lamp_keeps_one_centered_socket_at_every_level() {
        let (_, cx) = ctx();
        let mut previous = usize::MAX;
        for l in 0..3 {
            let mut b = Builder::default();
            grant_lamp(&mut b, &pm(), cx.column, l, true);
            assert_eq!(bounds(&b).0.y, 0.0);
            assert!(b.opaque.len() < previous);
            previous = b.opaque.len();
            let mut low = Vec3::splat(f32::MAX);
            let mut high = Vec3::splat(f32::MIN);
            for v in &b.v {
                assert!(v.pos.iter().all(|x| x.is_finite()));
                if v.material == pm().glass {
                    assert_eq!(v.color[3], 64);
                    low = low.min(Vec3::from(v.pos));
                    high = high.max(Vec3::from(v.pos));
                } else {
                    assert_eq!(v.color[3], 255);
                }
            }
            assert!(((high + low) * 0.5 - Vec3::Y * cx.column).length() < 1e-4);
        }
    }

    #[test]
    fn edge_bevel_upgrades_chinatown_lamp_with_bevels_smooth_curves_and_metric_uvs() {
        let (_, cx) = ctx();
        let mut base = Builder::default();
        crate::pbr_pipeline::with_mask(0, || grant_lamp(&mut base, &pm(), cx.column, 0, true));
        let mut bev = Builder::default();
        crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_EDGE_BEVEL, || grant_lamp(&mut bev, &pm(), cx.column, 0, true));
        assert!(bev.opaque.len() > base.opaque.len() + 300, "beveled lamppost must add chamfer strips & smooth segments");
        assert_eq!(bounds(&bev).0.y, 0.0);
        let nonzero_uvs = bev.v.iter().filter(|v| v.uv[0] != 0 || v.uv[1] != 0).count();
        assert!(nonzero_uvs > bev.v.len() / 2, "beveled turned prop must carry metric UVs");
        for v in &bev.v {
            assert!(v.pos.iter().all(|c| c.is_finite()));
            let n = (v.normal[0] as f32).hypot(v.normal[1] as f32).hypot(v.normal[2] as f32);
            assert!(n > 100.0, "unit normal expected, got len {n}");
        }
    }

    fn stand_in_test_mats() -> Vec<PropMaterial> {
        let mut mats = Vec::new();
        let mut add = |rough: f32, metal: f32, flags: u32| {
            mats.push(PropMaterial {
                base: [0.8, 0.8, 0.8, 1.0],
                emissive: [0.0; 4],
                params: [rough, metal, 1.0, 0.0],
                layer: 0,
                flags,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            });
        };
        // Matches `pm()`: paint=0, metal=1, matte=2, galv=3, glass=4, satin=5.
        add(0.45, 0.05, 0);
        add(0.32, 0.85, 0);
        add(0.82, 0.0, 0);
        add(0.38, 0.72, 0);
        add(0.08, 0.0, 0);
        add(0.55, 0.05, 0);
        mats
    }

    fn cook_via_out(mats: &mut Vec<PropMaterial>, build: impl FnOnce(&mut Builder)) -> (Vec<PropVertex>, Vec<u32>, Vec<u32>) {
        let (mut meshes, mut v, mut i, mut models, mut layers, mut sources, mut missing) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut out = Out {
            b: Builder::default(),
            meshes: &mut meshes,
            v: &mut v,
            i: &mut i,
            models: &mut models,
            materials: mats,
            layers: &mut layers,
            sources: &mut sources,
            missing: &mut missing,
        };
        build(&mut out.b);
        let id = out.finish();
        let g = meshes[id as usize];
        let opaque = i[g.first as usize..(g.first + g.count) as usize].to_vec();
        let cut = i[g.cut_first as usize..(g.cut_first + g.cut_count) as usize].to_vec();
        (v, opaque, cut)
    }

    #[test]
    fn hydrant_and_chinatown_lamp_smooth_curves_curvature_ao_and_metric_uvs() {
        let (js, cx) = ctx();
        let mask_both = crate::pbr_pipeline::BIT_EDGE_BEVEL | crate::pbr_pipeline::BIT_SMOOTH_UV;

        // 1. Round LOD0 tessellation in `fa` is >= 24 (capped <= 40) and strictly LOD0 > LOD1 > LOD2.
        crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_EDGE_BEVEL, || {
            for near in [6u32, 9, 10, 12, 14, 16, 20, 24, 28] {
                let l0 = fa(0, near);
                let l1 = fa(1, near);
                let l2 = fa(2, near);
                assert!((24..=40).contains(&l0), "near={near}: LOD0={l0} must be in 24..=40");
                assert!(l0 > l1 && l1 > l2, "near={near}: expected LOD0({l0}) > LOD1({l1}) > LOD2({l2})");
            }
        });

        // 2. `bevel_profile` refines coarse curved smooth arcs beyond sharp-kink filleting alone.
        let hydrant_bonnet = [kp(0.142, 0.575), kp(0.142, 0.61), sp(0.127, 0.65), sp(0.088, 0.705), kp(0.045, 0.725), kp(0.032, 0.73)];
        let bonnet_kinks_only = bevel_profile_ex(&hydrant_bonnet, false);
        let bonnet_refined = bevel_profile(&hydrant_bonnet);
        assert!(
            bonnet_refined.len() > bonnet_kinks_only.len(),
            "hydrant dome must insert smooth arc points ({} vs {})",
            bonnet_refined.len(),
            bonnet_kinks_only.len()
        );
        for w in bonnet_refined.windows(2) {
            assert!(w[0][0] >= 0.0 && w[1][0] >= 0.0, "non-negative radii");
            assert!(w[1][1] >= w[0][1] - 1e-5, "monotonic bonnet height: {:?} -> {:?}", w[0], w[1]);
        }
        let bollard_dome = [kp(0.088, 0.85), sp(0.072, 0.89), sp(0.035, 0.915), kp(0.0, 0.92)];
        let bollard_refined = bevel_profile(&bollard_dome);
        assert!(
            bollard_refined.len() > bevel_profile_ex(&bollard_dome, false).len() + 2,
            "bollard dome must subdivide coarse smooth arc ({})",
            bollard_refined.len()
        );

        // 3. Full bake via `Out::finish()` on both SF fire hydrant and Chinatown lamppost under `--edge-bevel --smooth-uv`.
        let p = pm();
        let cases: [(&str, Box<dyn Fn(&mut Builder, usize)>); 2] = [
            ("hydrant", Box::new(move |b, l| hydrant(b, &p, l))),
            ("chinatown_lamp", Box::new(move |b, l| grant_lamp(b, &p, cx.column, l, true))),
        ];
        crate::pbr_pipeline::with_mask(mask_both, || {
            for (name, build_fn) in &cases {
                let mut tri_counts = [0usize; 3];
                for l in 0..3 {
                    let mut mats = stand_in_test_mats();
                    let (verts, opaque, _cut) = cook_via_out(&mut mats, |b| build_fn(b, l));
                    tri_counts[l] = opaque.len() / 3;
                    if l > 0 {
                        continue;
                    }
                    let mut min_y = f32::MAX;
                    let mut max_curv = i8::MIN;
                    let mut min_curv = i8::MAX;
                    let mut pos_curv = 0usize;
                    let mut neg_curv = 0usize;
                    let mut flat_band = 0usize;
                    for v in &verts {
                        assert!(v.pos.iter().all(|c| c.is_finite()), "{name}: finite pos");
                        let nlen = (v.normal[0] as f32).hypot(v.normal[1] as f32).hypot(v.normal[2] as f32);
                        assert!(nlen > 100.0, "{name}: unit normal len {nlen}");
                        min_y = min_y.min(v.pos[1]);
                        if v.material == p.glass || v.color[3] < 255 {
                            assert_eq!(v.normal[3], 0, "{name}: glass/glow vertex must keep normal[3] == 0");
                        } else {
                            let c = v.normal[3];
                            max_curv = max_curv.max(c);
                            min_curv = min_curv.min(c);
                            if c > 15 {
                                pos_curv += 1;
                            } else if c < -15 {
                                neg_curv += 1;
                            } else {
                                flat_band += 1;
                            }
                        }
                    }
                    assert!(min_y.abs() < 1e-4, "{name}: grounded at y=0, got {min_y}");
                    assert!(max_curv > 15 && pos_curv >= 8, "{name}: expected convex ridge curvature > 15 (max={max_curv}, count={pos_curv})");
                    assert!(min_curv < -15 && neg_curv >= 8, "{name}: expected concave crevice AO < -15 (min={min_curv}, count={neg_curv})");
                    assert!(flat_band > 0, "{name}: smooth/planar interiors should stay near 0 (flat_band={flat_band})");
                    let mut zero_uv_solid_tris = 0usize;
                    for tri in opaque.chunks_exact(3) {
                        let vs = [tri[0], tri[1], tri[2]].map(|k| &verts[k as usize]);
                        if vs.iter().any(|v| v.material == p.glass || v.color[3] < 255) {
                            continue;
                        }
                        if vs.iter().all(|v| v.uv == [0, 0]) {
                            zero_uv_solid_tris += 1;
                        }
                    }
                    assert_eq!(zero_uv_solid_tris, 0, "{name}: all opaque solid triangles must have non-zero metric UVs");
                    eprintln!("{name} LOD0: verts={} tris={tri_counts:?} curv=[{min_curv}..{max_curv}] (+>15:{pos_curv}, flat:{flat_band}, <-15:{neg_curv})", verts.len());
                }
                assert!(tri_counts[0] > tri_counts[1] && tri_counts[1] > tri_counts[2], "{name}: expected LOD0 > LOD1 > LOD2, got {tri_counts:?}");
            }
        });

        // 4. Baseline parity: with flags OFF, `normal[3]` stays `0` on every vertex.
        crate::pbr_pipeline::with_mask(0, || {
            for (name, build_fn) in &cases {
                let mut mats = stand_in_test_mats();
                let (verts, _, _) = cook_via_out(&mut mats, |b| build_fn(b, 0));
                assert!(verts.iter().all(|v| v.normal[3] == 0), "{name}: flags OFF must keep normal[3] == 0");
            }
        });

        // 5. Protected channels (cutout leaves with crown bake, sway, glow) stay untouched when flags are ON.
        crate::pbr_pipeline::with_mask(mask_both, || {
            let mut mats = stand_in_test_mats();
            let leaf_m = mats.len() as u32;
            mats.push(PropMaterial { base: [0.3, 0.5, 0.2, 1.0], emissive: [0.0; 4], params: [0.7, 0.0, 1.0, 0.0], layer: 0, flags: P_LEAF | P_CUT, rough_flatten: 0.0, thin_absorption: 0.0 });
            let glow_m = mats.len() as u32;
            mats.push(PropMaterial { base: [1.0; 4], emissive: [1.0; 4], params: [0.1, 0.0, 1.0, 0.0], layer: 0, flags: P_LAMP_GLOW, rough_flatten: 0.0, thin_absorption: 0.0 });
            let (verts, _, _) = cook_via_out(&mut mats, |b| {
                let la = b.vert_rgba([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 77, [0.0, 0.0], [100, 140, 80, 12], leaf_m);
                let lb = b.vert_rgba([0.2, 1.0, 0.0], [0.0, 1.0, 0.0], 77, [1.0, 0.0], [100, 140, 80, 12], leaf_m);
                let lc = b.vert_rgba([0.1, 1.2, 0.0], [0.0, 1.0, 0.0], 77, [0.5, 1.0], [100, 140, 80, 12], leaf_m);
                b.tri(true, la, lb, lc);
                let sa = b.vert([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [120, 140, 90], p.paint);
                let sb = b.vert([1.2, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [120, 140, 90], p.paint);
                let sc = b.vert([1.1, 0.2, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0], [120, 140, 90], p.paint);
                for k in [sa, sb, sc] {
                    b.v[k as usize].pad = 0.5f32.to_bits();
                }
                b.tri(false, sa, sb, sc);
                let ga = b.vert_rgba([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0, [0.0, 0.0], [255, 240, 200, 64], glow_m);
                let gb = b.vert_rgba([2.2, 0.0, 0.0], [0.0, 0.0, 1.0], 0, [0.0, 0.0], [255, 240, 200, 64], glow_m);
                let gc = b.vert_rgba([2.1, 0.2, 0.0], [0.0, 0.0, 1.0], 0, [0.0, 0.0], [255, 240, 200, 64], glow_m);
                b.tri(false, ga, gb, gc);
                bxa(b, p.paint, v3(3.0, 0.0, 0.0), v3(3.3, 0.3, 0.3), [200, 200, 200]);
            });
            assert!(verts[0..3].iter().all(|v| v.normal[3] == 77), "cutout leaf crown visibility must be preserved");
            assert!(verts[3..6].iter().all(|v| v.normal[3] == 0), "swaying vertices must keep normal[3] == 0");
            assert!(verts[6..9].iter().all(|v| v.normal[3] == 0), "glow vertices must keep normal[3] == 0");
            assert!(verts[9..].iter().any(|v| v.normal[3] > 15), "solid box edges must bake positive convex curvature");
        });

        // 6. Prop cache keys separate all 4 combinations of `--edge-bevel` and `--smooth-uv`.
        let k00 = crate::pbr_pipeline::with_mask(0, || PropLibrary::key(&js));
        let k10 = crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_EDGE_BEVEL, || PropLibrary::key(&js));
        let k01 = crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_SMOOTH_UV, || PropLibrary::key(&js));
        let k11 = crate::pbr_pipeline::with_mask(mask_both, || PropLibrary::key(&js));
        assert_eq!(std::collections::HashSet::from([k00, k10, k01, k11]).len(), 4, "all 4 edge-bevel/smooth-uv flag combinations must produce distinct cache keys");
    }

    /// Every stand-in has three levels, each lighter than the one before, a near level in
    /// the brief's budget, finite geometry, unit normals and only indices it owns.
    #[test]
    fn stand_ins_have_three_lighter_levels() {
        let (_, cx) = ctx();
        let mut table = String::new();
        for name in KINDS {
            let tris: Vec<usize> = (0..3)
                .map(|l| {
                    let b = level(name, &cx, l);
                    assert!(!b.opaque.is_empty(), "{name} level {l} is not empty");
                    assert!(b.opaque.iter().chain(b.cut.iter()).all(|&k| (k as usize) < b.v.len()), "{name} level {l}: indices in range");
                    for v in &b.v {
                        assert!(v.pos.iter().all(|c| c.is_finite()), "{name} level {l}: finite positions");
                        let n = (v.normal[0] as f32).hypot(v.normal[1] as f32).hypot(v.normal[2] as f32);
                        assert!(n > 100.0, "{name} level {l}: a normal of length {n}");
                    }
                    (b.opaque.len() + b.cut.len()) / 3
                })
                .collect();
            assert!(tris[0] <= 2600, "{name}: near level {} triangles", tris[0]);
            assert!(tris[1] < tris[0] && tris[2] < tris[1], "{name}: levels get lighter ({tris:?})");
            table.push_str(&format!("{name:15} {:5} {:5} {:5}\n", tris[0], tris[1], tris[2]));
        }
        eprintln!("stand-in triangles (near, mid, far):\n{table}");
    }

    /// Each stand-in stands on its foot (nothing below the footway) and is about the size of
    /// the GLB it replaces (`dimensionsM`): the height within 12 % (the historic light, a
    /// pedestrian-scale lantern under the 7.62 m district height, excepted), and no wider
    /// or deeper than the GLB's larger footprint side by more than 30 %.
    #[test]
    fn stand_ins_match_the_glb_dimensions() {
        let (js, cx) = ctx();
        let oh = eo_props::overhead::OverheadJs::load().unwrap();
        for name in KINDS {
            let dims: Vec<f64> = js.street_prop(name).ok().and_then(|p| p.dimensions_m.clone()).or_else(|| oh.consts[name]["dimensionsM"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).collect())).unwrap_or_default();
            assert_eq!(dims.len(), 3, "{name}: the manifest gives its dimensions");
            let (mn, mx) = bounds(&level(name, &cx, 0));
            let size = mx - mn;
            if !matches!(name, "cobraArm" | "lantern" | "utilityPole") {
                assert!(mn.y > -0.002, "{name}: nothing below the foot ({})", mn.y);
            }
            let h = dims[1] as f32;
            if name == "lampHistoric" {
                assert!(mx.y > cx.column + 0.3 && mx.y < h, "{name}: the lantern's top {} over its light at {}", mx.y, cx.column);
            } else if name == "mailbox" || name == "payStation" {
                // The GLB's heights are below the kind's (1.2 and 1.5 m, which these follow).
                assert!(size.y < 1.6, "{name}: height {}", size.y);
            } else {
                assert!((size.y - h).abs() < 0.12 * h, "{name}: height {} against the GLB's {h}", size.y);
            }
            let foot = dims[0].max(dims[2]) as f32 * 1.3;
            assert!(size.x <= foot && size.z <= foot.max(1.3 * dims[2] as f32), "{name}: footprint {size:?} against the GLB's {dims:?}");
        }
    }

    /// The district lights' heads hold their light: the lens under the cobra and banner
    /// heads at `LAMP_HEAD.district` (height, reach toward local -z), the historic
    /// lantern's glass round `LAMP_HEAD.column`.
    #[test]
    fn luminaires_sit_at_their_lights() {
        let (_, cx) = ctx();
        let [h, reach] = cx.district;
        for name in ["lampCobra", "lampBanner"] {
            let b = level(name, &cx, 0);
            let lens = b.v.iter().filter(|v| v.material == pm().glass).map(|v| Vec3::from(v.pos)).collect::<Vec<_>>();
            assert!(!lens.is_empty(), "{name}: a lens");
            let c = lens.iter().copied().sum::<Vec3>() / lens.len() as f32;
            assert!((c - v3(0.0, h, -reach)).length() < 0.12, "{name}: lens centre {c} against the light at (0, {h}, {})", -reach);
        }
        let b = level("lampHistoric", &cx, 0);
        let glass: Vec<f32> = b.v.iter().filter(|v| v.material == pm().glass).map(|v| v.pos[1]).collect();
        let (lo, hi) = glass.iter().fold((f32::MAX, f32::MIN), |(a, c), &y| (a.min(y), c.max(y)));
        assert!(lo < cx.column && hi > cx.column, "lampHistoric: glass {lo}..{hi} round the light at {}", cx.column);
    }

    /// The distribution pole's insulators top out at the overhead's wire seats.
    #[test]
    fn distribution_pole_insulators_meet_the_wire_seats() {
        let (_, cx) = ctx();
        let b = level("utilityPole", &cx, 0);
        for a in &cx.arms {
            for x in [a[0], a[1]] {
                let near = b.v.iter().filter(|v| v.material == pm().glass).map(|v| Vec3::from(v.pos)).filter(|p| (p.x - x).abs() < 0.08 && (p.y - a[2]).abs() < 0.3).fold(f32::MIN, |m, p| m.max(p.y));
                assert!((near - a[2]).abs() < 0.01, "insulator at x {x}: top {near} against the seat at {}", a[2]);
            }
        }
    }

    /// The base dirt darkens a white part at its foot and leaves it clean higher up.
    #[test]
    fn base_dirt_fades_with_height() {
        let mut b = Builder::default();
        bxa(&mut b, 0, v3(-0.1, 0.0, -0.1), v3(0.1, 1.2, 0.1), [236, 235, 228]);
        dirt(&mut b, 0, 0.42);
        let at = |y: f32| b.v.iter().find(|v| (v.pos[1] - y).abs() < 1e-4).map(|v| v.color[0]).unwrap();
        assert!(at(0.0) < at(0.32) && at(0.32) < at(1.2) && at(1.2) == 236, "dirt {} / {} / {}", at(0.0), at(0.32), at(1.2));
    }

    #[test]
    fn foliage_photoreal_switch_defaults_and_overrides() {
        assert!(!foliage_photoreal_in_args(&["eo-app"]));
        assert!(!foliage_photoreal_in_args(&["eo-app", "--quality", "medium"]));
        assert!(foliage_photoreal_in_args(&["eo-app", "--play"]));
        assert!(foliage_photoreal_in_args(&["eo-app", "--play-look"]));
        assert!(foliage_photoreal_in_args(&["eo-app", "--foliage-photoreal"]));
        assert!(!foliage_photoreal_in_args(&["eo-app", "--play-look", "--no-foliage-photoreal"]));
        assert!(foliage_photoreal_in_args(&["eo-app", "--no-foliage-photoreal", "--foliage-photoreal"]));
        with_foliage_photoreal(true, || assert!(foliage_photoreal_enabled()));
        with_foliage_photoreal(false, || assert!(!foliage_photoreal_enabled()));
        // Verify both WGSL files carry well-balanced FOLIAGE_PHOTOREAL blocks and validate with naga when enabled.
        let draw_src = crate::wgsl!("props_draw.wgsl");
        let leaf_src = crate::wgsl!("props_leaf_pbr.wgsl");
        assert!(draw_src.contains("// sf:FOLIAGE&FOLIAGE_PHOTOREAL+"));
        assert!(leaf_src.contains("// sf:FOLIAGE_PHOTOREAL+"));
        let features = crate::look::ShaderFeatures {
            nature: crate::look::NATURE_CROWN | crate::look::NATURE_LEAF_SHADE | crate::look::NATURE_FOLIAGE | crate::look::NATURE_PROP_FAR,
            aaa_buildings: crate::look::AAA_DETAIL,
            ..crate::look::ShaderFeatures::NONE
        };
        let enable_fp = |s: &str| {
            s.replace("// sf:FOLIAGE&FOLIAGE_PHOTOREAL+", "// sf:FOLIAGE+")
                .replace("// sf:FOLIAGE_PHOTOREAL+", "// sf:FOLIAGE+")
        };
        let (draw_on, leaf_on) = crate::look::with_shader_features(features, || {
            let base = crate::look::props_city_base_source();
            let sl_strip = |src: &str| {
                let mut out = String::with_capacity(src.len());
                let mut keep = true;
                for l in src.split_inclusive('\n') {
                    match l.trim() {
                        "// sl:on+" | "// yd:on+" | "// cr:on+" | "// cl:on+" | "// ld:on+" | "// llh:on+" | "// lv:on+" | "// lsh:on+" => keep = false,
                        "// sl:off+" | "// yd:off+" | "// cr:off+" | "// cl:off+" | "// ld:off+" | "// llh:off+" | "// lv:off+" | "// lsh:off+" | "// sl:end" | "// yd:end" | "// cr:end" | "// cl:end" | "// ld:end" | "// llh:end" | "// lv:end" | "// lsh:end" => keep = true,
                        _ if keep => out.push_str(l),
                        _ => {}
                    }
                }
                out
            };
            // `--leaf-relief` and `--leaf-light` stand inside other switches' blocks: each goes first, alone.
            let inner_strip = |src: &str, tag: &str| {
                let marks = ["on+", "off+", "end"].map(|m| format!("// {tag}:{m}"));
                let mut keep = true;
                src.split_inclusive('\n')
                    .filter(|l| match marks.iter().position(|m| m == l.trim()) {
                        Some(m) => {
                            keep = m > 0;
                            false
                        }
                        None => keep,
                    })
                    .collect::<String>()
            };
            let sl_strip = |src: &str| sl_strip(&inner_strip(&inner_strip(src, "lr"), "ll"));
            let types = crate::props::pr_types_src();
            let d_body = crate::look::sf_select(&sl_strip(&enable_fp(draw_src)));
            let l_body = crate::look::sf_select(&sl_strip(&enable_fp(leaf_src)));
            let d = format!("{base}\n{types}\n{d_body}");
            let l = format!("{d}\n{l_body}");
            (d, l)
        });
        assert!(draw_on.contains("fp_sheen") && leaf_on.contains("fp_sheen"));
        for (label, src) in [("props_draw+FOLIAGE_PHOTOREAL", &draw_on), ("props_leaf_pbr+FOLIAGE_PHOTOREAL", &leaf_on)] {
            let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        }
    }
}

/// (G2) The plant cast rule's cook side: which models are plants, their drawn heights, and the
/// height the near cascade resolves.
#[cfg(test)]
mod plant_cast_tests {
    use super::*;
    use eo_look::shadow::{fit_cascades, CascadeCamera, MAP_SIZE};

    /// The play camera's near cascade (eo-look `fit_cascades`, as the look fits it: 0.5 m near,
    /// 20 km far, 16:9) under the capture set's 13:00 sun on day 265 (52.73 degrees up, the shot
    /// manifests' `daylight.sun_altitude_deg`), for a vertical field of view.
    fn near_texel(fov_y_deg: f64) -> f64 {
        let cam = CascadeCamera { eye: [0.0, 1.7, 0.0], forward: [0.0, 0.0, -1.0], right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], fov_y_deg, aspect: 16.0 / 9.0, near: 0.5, far: 20_000.0 };
        let alt = 52.73f64.to_radians();
        fit_cascades(&cam, [0.0, alt.sin(), alt.cos()], MAP_SIZE)[0].texel_world
    }

    #[test]
    fn the_rule_height_is_two_near_texels_over_the_bias() {
        for fov in [60.0, 70.0] {
            let t = near_texel(fov);
            let h0 = plant_cast_h0(t, 52.73) as f64;
            let low = plant_cast_h0(t, 20.0) as f64;
            println!("fov {fov}: near cascade texel {:.2} cm; h0 {:.2} cm at a 52.73 deg sun, {:.2} cm at 20 deg", t * 100.0, h0 * 100.0, low * 100.0);
            // the bias's own height is under a texel and a half; two texels over it
            assert!(h0 > 2.0 * t && h0 < 4.0 * t && low > 2.0 * t && low < h0, "{fov}: {h0} for a {t} texel");
        }
        // a finer map lowers it in step
        assert!((plant_cast_h0(0.01, 52.73) * 2.0 - plant_cast_h0(0.02, 52.73)).abs() < 1e-3);
        // the sun under the horizon or overhead: clamped, finite
        assert!(plant_cast_h0(0.022, -10.0).is_finite() && plant_cast_h0(0.022, 95.0).is_finite());
    }

    #[test]
    fn plant_flags_mark_the_plants_only() {
        use eo_landmarks::park_verge_life::Form;
        use vegetation_models as vm;
        let plant = |id: u32| plant_cast_flags(id) == CAST_PLANT;
        for id in [Model::Tree as u32, Model::Palm as u32, TREE_BASE, vm::V_GRASS, vm::V_TUFT, vm::V_FLOWER, vm::V_MEADOW, vm::V_LAWN, vm::V_BANK + 1, vm::V_BANK + 2, vm::V_FORK] {
            assert!(plant(id), "{id} is a plant");
        }
        for id in [ground_plant_models::GROUND_PLANT_BASE, BEDDING_BASE, CUT_TURF, MONKEYFLOWER_BASE, TEA_TREE_BASE, TEA_TREE_BASE + 4, WORN_TURF_BASE + 4, SWITCHBACK_PLANT_BASE, arbor_models::ARBOR_BASE] {
            assert!(plant(id), "{id} is a plant");
        }
        for f in [Form::BentGrass, Form::WoodlandIvy, Form::LeafLitter, Form::FallenLog, Form::MossyRoots] {
            assert!(plant(VERGE_LIFE_BASE + f as u32), "{f:?}");
        }
        // the bank's cattail and rush stand in water
        for k in [0, 3] {
            assert_eq!(plant_cast_flags(vm::V_BANK + k), CAST_PLANT | CAST_EMERGENT);
        }
        // not plants: rocks, birds, the verge's trash and furniture, kit, boats, fences
        for f in [Form::Paper, Form::Cup, Form::Cock, Form::Hen, Form::ParkBench, Form::ParkLamp, Form::ParkBollard] {
            assert_eq!(plant_cast_flags(VERGE_LIFE_BASE + f as u32), 0, "{f:?}");
        }
        for id in [Model::Hydrant as u32, Model::Planter as u32, OH_BASE, vm::V_ROCK, vm::V_ROCK + vm::V_ROCKS - 1, BOAT_BASE, SIGNAL_POLE_BASE, YARD_ITEM_BASE, HUMMINGBIRD, MALLARD_BASE + 1, CHAIN_LINK_BASE] {
            assert_eq!(plant_cast_flags(id), 0, "{id} is no plant");
        }
    }

    /// `plant_casters` writes a plant's flags and its top (every level, both parts) and leaves
    /// every other word of every model, and every model that is no plant, as it was.
    #[test]
    fn plant_casters_mark_heights_and_change_nothing_else() {
        let (mut meshes, mut v, mut i, mut materials, mut layers, mut sources, mut missing) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; RENDER_MODEL_COUNT];
        let mut out = Out { b: Builder::default(), meshes: &mut meshes, v: &mut v, i: &mut i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
        let level = |out: &mut Out, top: f32, cut: bool| {
            let a = out.b.vert([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0], [90, 120, 60], 0);
            let b = out.b.vert([0.2, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0], [90, 120, 60], 0);
            let c = out.b.vert([0.1, top, 0.0], [0.0, 1.0, 0.0], [0.5, 1.0], [90, 120, 60], 0);
            out.b.tri(cut, a, b, c);
            out.finish()
        };
        // the grass bunch: its top on the near level's cut-out part; the rock: no plant
        let ids = [level(&mut out, 0.65, true), level(&mut out, 0.45, false), level(&mut out, 0.34, false)];
        out.set(vegetation_models::V_GRASS, ids, [9.0, 22.0, 0.0, 60.0], 0, 0.1);
        let rock = [level(&mut out, 1.2, false); 3];
        out.set(vegetation_models::V_ROCK, rock, [30.0, 110.0, 0.0, 300.0], 3, 0.0);
        let cattail = [level(&mut out, 1.5, false); 3];
        out.set(vegetation_models::V_BANK, cattail, [14.0, 42.0, 0.0, 80.0], 0, 0.1);
        let before: Vec<GpuPropModel> = out.models.clone();
        let n = out.plant_casters();
        assert_eq!(n, PlantCasterCount { plants: 2, ruled: 1, emergent: 1 });
        let grass = out.models[vegetation_models::V_GRASS as usize];
        assert_eq!((grass.cast[0], grass.cast[1], f32::from_bits(grass.cast[3])), (0, CAST_PLANT, 0.65));
        assert_eq!(out.models[vegetation_models::V_BANK as usize].cast[1], CAST_PLANT | CAST_EMERGENT);
        for (k, (a, b)) in before.iter().zip(out.models.iter()).enumerate() {
            let same = |m: &GpuPropModel| (m.meshes, m.lod, m.center, m.radius, m.cast[0], m.cast[2]);
            assert_eq!(same(a), same(b), "model {k}");
            if plant_cast_flags(k as u32) == 0 || a.meshes[0] == NONE {
                assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b), "model {k}: no plant, as before");
            }
        }
        // the shader's names are the library's
        let src = crate::wgsl!("props_cull.wgsl");
        for (name, v) in [("PR_CAST_PLANT", CAST_PLANT), ("PR_CAST_EMERGENT", CAST_EMERGENT), ("PR_F_PLANT_CAST", crate::props::F_PLANT_CAST)] {
            assert!(src.contains(&format!("const {name}: u32 = {v}u;")), "{name} is not {v}");
        }
    }
}
