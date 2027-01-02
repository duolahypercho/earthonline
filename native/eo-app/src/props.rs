//! the street props at run time. At start, on a thread: the props
//! world (eo-props: the roadway index, the tree and sign inventories over the
//! street world) and the props library (eo-render `props_lib`: the JS GLBs,
//! hash-verified, cooked into `cache/props/`). Then tiles stream around the
//! camera: worker threads (below the render thread) plan a 128 m street tile
//! (`PropsWorld::plan_tile`) and turn it into GPU instances, resolving every
//! signal and pedestrian head to eo-sim's signal controller of its junction;
//! the render thread allocates an arena range and queues the instance bytes
//! on the shared budgeted upload queue (`Target::PropInstances`). Each frame
//! the lamp channels of the resident heads are evaluated with the
//! simulation's own controller functions on the simulation clock
//! (`SignalJunction::aspect_at`, `ped_indication`) and written (a few hundred
//! words); the parked cars of the resident tiles nearest the camera (the JS
//! `VEHICLE_RINGS` radii and caps) go to the agent renderer as static
//! instances. `--no-props` turns all of it off.

mod loose;
mod hill_rock; // the hill rock's mid ring past the props tiles
pub(crate) mod vegetation; // the Golden Gate's coastal trees, ground cover and hill rock on the props tiles
pub(crate) mod ground_plants; // (`--basin-plants` .. `--wall-ivy`) the street's ground plants in the fine cells
pub(crate) mod lidar_trees; // (`--no-lidar-trees`) the hill parks' trees from the USGS 3DEP lidar (eo-hills trees)
pub(crate) mod grove_trees; // (`--grove-trees`) the Mount Sutro and Pioneer Park groves as the coastal tree models
mod surveyed;
pub(crate) use surveyed::tree_stature_accepts;
mod grown_palms; // (`--grown-palms`) which grown palm stands for each palm the city draws
pub(crate) mod placed; // plants and planters placed by hand (the live editor), in the same instance arena
mod fig;
mod inventory;
pub(crate) mod canopy_feed; // (`--canopy-light`) the trees' crowns for the occlusion pass's map (eo-render canopy.rs)

use eo_props::{Live, Model, ParkedCar, PropsWorld, TilePlacement};
use eo_render::props::{EMPTY, GpuLampLight, GpuPropInstance, GpuWireSeg, INSTANCE_CAPACITY, LAMP_CAPACITY, LIGHT_CAPACITY, WIRE_CAPACITY};
use eo_render::props_lib::PropLibrary;
use eo_render::props_lib2 as lib2;
use eo_render::rt_scene::RtPropOrientation;
use eo_render::upload::{Data, Job, Target, UploadQueue, Write};
use eo_render::{GpuContext, Renderer};
use eo_sim::signals::SignalJunction;
use glam::Vec3;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const TAG_PROPS: u64 = 1 << 58;
/// with TAG_PROPS: an upload of a vegetation ring's cell (not a props tile): the
/// fine ring (grass) and the mid ring (hill rock past the props tiles).
pub const TAG_FINE: u64 = 1 << 40;
pub const TAG_MID: u64 = 1 << 41;
/// the vegetation rings (`VegRing`): 1 fine, 2 mid; 0 is a props tile.
const RING_FINE: u8 = 1;
const RING_MID: u8 = 2;

/// One vegetation ring's requests and residents (its cells are planted by the props workers).
#[derive(Default)]
struct VegRing {
    pending: Arc<Mutex<Vec<Key>>>,
    outbox: eo_render::hitch::Outbox<Key>,
    slots: HashMap<Key, Slot>,
    wanted_scratch: HashSet<Key>,
}
/// The moored boats' one upload (with `TAG_PROPS`): never a tile's, so never cancelled with one.
pub const TAG_BOATS: u64 = 1 << 56;
// Both city-wide blocks survive tile eviction, but only the fleet has moving poses.
const YARD_FENCE_UPLOAD: u64 = TAG_PROPS | TAG_BOATS | 1;
/// Tiles load within this of the camera (3D distance to the tile's ground
/// rectangle) and drop past the second: the street trees' far ring (the
/// JS window ring is 260 m; past it only silhouettes) with margin.
pub const LOAD_M: f32 = 300.0;
pub const DROP_M: f32 = 360.0;
pub const WORKERS: usize = 3;

type Key = (i32, i32);

/// what of the props2 work is on (A/B flags; default everything).
#[derive(Clone, Copy, Debug)]
pub struct Props2Args {
    /// The street-furniture walk's kinds (hydrants ... signal cabinets) and the lamp lights.
    pub furniture: bool,
    /// ez-tree street trees (off: the card tree at the species' size).
    pub eztree: bool,
    /// The street overhead's poles, cabinets, sign pickets, corner signs and lanterns.
    pub overhead: bool,
    /// The overhead's wires.
    pub wires: bool,
    /// Shader features (`eo_render::props::F_*`: fade, wind, leaf light, domes, sign legends).
    pub features: u32,
    /// `--capture-props2`: the props2 capture cameras (bench `--capture`).
    pub capture: bool,
    /// `--stand-ins` (quality.rs; the high and hyper tiers): a street-prop kind whose
    /// GLB is absent from the checkout draws its procedural stand-in
    /// (`eo_render::props_lib2::LibExtras::stand_ins`). Off: the grey proxies.
    pub stand_ins: bool,
    /// `--surveyed-furniture` (quality.rs; every tier): the furniture walk invents nothing
    /// the city surveys and none of the rare kinds (eo-props `furniture::surveyed_first`).
    pub surveyed_furniture: bool,
    /// `--tree-basins` (quality.rs; every tier): a basin under each street tree (eo-props `basins`).
    pub tree_basins: bool,
    /// The street's ground plants' parts (eo-props `ground_plants` bits): `--basin-plants`,
    /// `--kerb-plantings`, `--crack-weeds`, `--wall-ivy` (`--ground-plants` all four; `--no-<part>`,
    /// `--no-ground-plants`; the last word wins). Off by default; on in the play look
    /// (play.rs `play_look_defaults_with`), each `--no-` form still winning. Set into eo-props
    /// (`ground_plants::apply`) before the world, the props library or a shader is made.
    pub ground_plants: u32,
    pub native_street_grass: bool,
    /// The moored boats at the floating docks' berths (eo-props `boats`); `--no-boats`
    /// (or `--no-props2`) leaves them out of the library and draws none.
    pub boats: bool,
    /// Street props v2 (eo-props `props_v2`) in place of the v1 files; `--no-street-props-v2`
    /// (or `--no-props2`) keeps the v1 manifest (its absent files drawn as before).
    pub street_v2: bool,
    /// (`--luminaires`, main.rs) the district lights' lamps at their GLBs' glass (a twin
    /// post's two lanterns), the glass drawn lit. Off (the default): the JS heads as before.
    pub luminaires: bool,
    /// A street light beside a trolley support pole stands on the pole's spot and holds its
    /// wires, one standard in place of two poles (eo-props `overhead::Overhead::lamp_moves`;
    /// only while both the furniture and the overhead are drawn). `--no-shared-poles` stands
    /// both, as before.
    pub shared_poles: bool,
    /// Where two pieces of a street meet with no junction, one trolley support station and
    /// distribution poles at the measured spacing, not one of each piece's (eo-props
    /// `overhead::set_joint_dedupe`). `--no-joint-dedupe` stands both pieces' poles, as before.
    pub joint_dedupe: bool,
    /// `--poster-hoardings`: draw the furniture walk's poster hoardings again (eo-props
    /// `furniture::set_poster_hoardings`). Off (the default): they are planned but not drawn.
    pub poster_hoardings: bool,
    /// Blender PG&E surface & flush recessed wall-mounted electric utility meter GLBs placed in
    /// enclosed urban service alleys, tucked residential side walls (Medium), and 1-2 storey
    /// attached rowhouse corner piers (never protruding onto public street sidewalks; eo-props
    /// `wall_meter`). `--no-wall-meter-model` (or `--no-props2`) restores the legacy primitive box.
    pub wall_meter_model: bool,
    /// The SFMTA sign plates draw their Blender models (eo-props `sign_models`, eo-render
    /// `props_lib2::SIGN_MODEL_BASE`): the official face on a weathered aluminium blank with its
    /// bolts, saddle brackets and post bands. `--no-sign-models` (or `--no-props2`) keeps the
    /// plates built in code, as before.
    pub sign_models: bool,
    /// One pole per spot: an SFMTA post seated within the merge radius of one already placed
    /// hangs its plates on that pole instead of standing its own a few centimetres away
    /// (eo-props `signs::set_merge_posts`). `--no-sign-post-merge` stands every listed post, as before.
    pub sign_post_merge: bool,
    /// Each sign plate draws one of its face's wear variants (aged, rusty, battered; eo-props
    /// `sign_models::wear_of`, by where it stands). `--no-sign-variants` draws every plate aged.
    pub sign_variants: bool,
    /// The vehicle and pedestrian signal heads draw the modelled McCain heads (eo-props
    /// `signal_models`): the LED lenses and the countdown head's face lit through the LED images
    /// the build draws. `--no-signal-models` (or `--no-props2`) keeps the v2 vehicle
    /// head and the pedestrian head built in code, as before.
    pub signal_models: bool,
    /// The signal poles, mast arms and head mounts draw their Blender models (eo-props
    /// `signal_poles`, eo-render `props_lib2::SIGNAL_POLE_BASE`): the mast pole on its base plate
    /// and anchor bolts with its handhole and cap, the pedestal posts on their cast bases, the
    /// arm's bolted root and end cap, a hanger for each head on an arm, pipe brackets for each
    /// head on a pole, a clamshell for each pedestrian head; painted or galvanised, weathered. `--no-signal-poles`
    /// (or `--no-props2`) keeps the poles and arms built in code and no mounts, as before.
    pub signal_poles: bool,
    /// Each signal pole and its hardware in the finish of the spot it stands on, painted or
    /// galvanised (eo-props `signal_poles::finish_at`). `--no-signal-pole-variants` paints every one.
    pub signal_pole_variants: bool,
    /// (with the signal poles' models) Each mast arm the Caltrans RSP ES-7E table covers rises
    /// from the pole to its end as that sheet draws it, its heads hung from it (eo-props
    /// `signals::set_arm_rise`). `--no-arm-rise` keeps the arms level, as before.
    pub arm_rise: bool,
    /// (with the signal poles' models) A CA MUTCD D3-1 Street Name sign under each mast arm,
    /// naming the street its traffic crosses (eo-props `signals::Fitting::NameSign`,
    /// `sign_atlas::arm_name_signs`). `--no-arm-name-signs` draws none, as before.
    pub arm_name_signs: bool,
    /// (with the signal poles' models) A pedestrian push button with its R10-3e(CA) sign on the
    /// pole at each end of each signalised crosswalk (eo-props `signals::Fitting::PushButton`).
    /// `--no-push-buttons` draws none, as before.
    pub push_buttons: bool,
    /// (with the arm rise) Only the arms of a junction on a State route rise (Caltrans RSP
    /// ES-7E); a city street's stay level (eo-props `signals::set_arm_rise_routes`,
    /// `signal-mast-arm-sf-city-street`). `--no-arm-rise-routes` raises every arm, as before.
    pub arm_rise_routes: bool,
    /// (with the signal poles' models) Every level arm as low as CA MUTCD lets its heads and
    /// Street Name sign hang (eo-props `signals::set_arm_lower`). `--no-arm-lower` keeps the
    /// game's arm height, as before.
    pub arm_lower: bool,
    /// (with the route rule) A junction that meets a State route only through a freeway ramp is
    /// a city junction, its arms level (eo-props `signals::set_ramp_level`). `--no-ramp-level`
    /// counts the ramp, as before.
    pub ramp_level: bool,
    /// (with the rise) A rising arm keeps its heads and Street Name sign clear of CA MUTCD's
    /// binding minimums over the roadway under them, the sign where it hangs highest (eo-props
    /// `signals::set_rise_clearance`). `--no-rise-clearance` rises as before.
    pub rise_clearance: bool,
    /// (with the signal poles' models) A level arm drawn at Caltrans RSP ES-7E's diameter and
    /// taper for its length (eo-props `signal_poles::ARM_LEVEL_PARTS`). `--no-arm-diameter`
    /// draws the round 1 tube, as before.
    pub arm_diameter: bool,
    /// (with the signal poles' models) The rising arms drawn as far as their poles and heads
    /// (eo-render `LibExtras::rising_arm_far`). `--no-arm-far` stops them at the hardware's
    /// distance, as before (their heads then hang in the air past it).
    pub arm_far: bool,
    /// (with the signal poles' models) A mast pole of another height than its model is cut at
    /// its shaft, its foot (base plate, bolts, handhole) and cap at their true size (eo-props
    /// `signal_poles::Part::MastMid`). `--no-pole-cut` scales the whole model, as before.
    pub pole_cut: bool,
    /// (with the signal poles' models and the furniture) A district street light within the
    /// SFPUC like-for-like distance of a mast pole stands on it, a combination pole (eo-props
    /// `signal_lamps`). `--no-signal-luminaires` leaves every light where the walk stood it, as before.
    pub signal_luminaires: bool,
    /// (with the overhead) The cobra heads on the utility poles light the street: they are the
    /// only lamps on a distribution way (eo-props `overhead::OverheadPole::lamp`).
    /// `--no-pole-lamps` draws the heads dark, as before.
    pub pole_lamps: bool,
    /// (with the arm name signs) Their sheeting at its own roughness, matte and aged (eo-props
    /// `signal_poles::NAME_SIGN_ROUGHNESS`, through the face colour's alpha). `--no-name-sign-matte`
    /// shades them as the other plates, as before.
    pub name_sign_matte: bool,
    /// The signal lenses and pedestrian symbols lit as lights (eo-render `props::set_signal_light`):
    /// their luminance toward the eye by the module's lobe in the frame's units, under weathered
    /// glass that reflects the sky through the visor's mouth. `--no-signal-light` (or
    /// `--no-props2`) keeps each lens the display value it was solved to, as before.
    pub signal_light: bool,
    /// (with the overhead) One controller cabinet a signalised junction, the overhead's, shared
    /// by a divided street's nodes (eo-props `overhead::set_one_cabinet`). `--no-one-cabinet`
    /// draws each node's and the walk's, as before.
    pub one_cabinet: bool,
    /// (with the signal poles' models and the overhead) The cabinet drawn as the city's MSF60
    /// on its pad, along the kerb (eo-props `signal_poles::Part::Cabinet`,
    /// `overhead::set_cabinet_model`). `--no-cabinet-model` draws the code-built box, as before.
    pub cabinet_model: bool,
    /// (with the signal poles' models) A No. 5 traffic pull box in the sidewalk beside each
    /// signal pole (eo-props `signals::plan_pull_boxes`). `--no-pull-boxes` draws none, as before.
    pub pull_boxes: bool,
    /// (with the arm name signs) Two stiffener channels across each Street Name sign's back
    /// (eo-props `signal_poles::Part::SignChannel`). `--no-sign-channels` draws none, as before.
    pub sign_channels: bool,
    /// `--tree-keep` (off by default): the DataSF list trees the furniture walk dropped for a
    /// reason of the port's own making are kept (eo-props `furniture::set_tree_keep`).
    pub tree_keep: bool,
    /// `--tree-sizes` (off by default): a list tree's crown and height from its recorded trunk
    /// diameter by the Urban Tree Database allometry (eo-props `furniture::set_tree_sizes`).
    pub tree_sizes: bool,
    /// `--tree-species` (off by default): a list tree draws as its species' or genus's street
    /// form, not its survey form's (eo-props `furniture::set_tree_species`).
    pub tree_species: bool,
    /// `--species-table` (off by default): a list tree draws as its species' row's street form in
    /// the SF species table (eo-props `arbor::species`, `furniture::set_species_table`).
    pub species_table: bool,
    /// `--allometry-fix` (off by default; with `--tree-sizes`): the cited allometry overrides and
    /// the archetype crown/height range (eo-props `furniture::set_allometry_fix`).
    pub allometry_fix: bool,
    /// `--young-trees` (off by default; with `--tree-sizes`): a placeholder DBH sized from its
    /// planting date, block or a young prior (eo-props `furniture::set_young_trees`).
    pub young_trees: bool,
    /// `--inventory-trees` (opt-in in every mode, the play look's included, until its play-look
    /// captures and bench are taken; `--no-inventory-trees` and `--no-street-trees` draw the list
    /// as exported): the current DataSF inventory's trees the exported list lacks, appended to it
    /// (eo-props `inventory_trees`). The export skipped about 5,000 young trees (that they are
    /// its 'sapling' rows is INFERRED from their planting dates and trunks), among them the
    /// Valencia Street hornbeam (DataSF 235591).
    pub inventory_trees: bool,
    /// Optional close assembly at the confirmed DataSF fig site only.
    pub fig_assembly: bool,
    /// Specialize visible normal sampling for selected camera bricks.
    pub fig_visible_normals: bool,
    /// Replace the paired fig's ordinary ray proxy after a complete pose.
    pub fig_trace: bool,
    /// High and Hyper play enable `--tree-walk-room`. Both `--no-tree-walk-room` and
    /// `--no-street-trees` keep the through route inside the band. With room enabled,
    /// a list tree on a walk narrower than SF's minimum
    /// sidewalk for a street tree (2.286 m) takes its through route on the footway the street
    /// draws behind the band, to the first building footprint (eo-props
    /// `furniture::set_tree_walk_room`); the Valencia Street row the survey parking narrows is placed.
    pub tree_walk_room: bool,
    /// `--steady-far-trees` (off by default; eo-props `furniture::set_steady_far_trees`): a far list
    /// tree is drawn as the tree its tile plans.
    pub steady_far_trees: bool,
    /// `--arbor` (on in the play look, off elsewhere; `--no-arbor`): a list tree of a hero species (London plane,
    /// water gum, NZ Christmas tree, Indian laurel fig, Brisbane box, southern magnolia, by its
    /// genus class) draws as that species' arbor tree (eo-props `arbor`; eo-render
    /// `props_lib2::arbor_models`) at the size its street form would draw. Off: the street forms as before.
    pub arbor: bool,
    /// `--arbor2` (off by default, on in the play look since the blind review of 2026-12-05; `--no-arbor2`; with `--arbor`): the arbor trees
    /// grown (eo-props `arbor::grow2`): each pool variant a tree of a size class and a maintenance
    /// history (natural, pollarded, cut back for clearance, sheared), its branches by space
    /// colonization, its wood's girth by the pipe model to its trunk's diameter, its joins collared
    /// and its tips closed (`mesh.rs` `wood2`); a surveyed tree takes a variant of its own recorded
    /// diameter's size class (`arbor::assign_variants_sized`). Off: the arbor trees as before.
    pub arbor2: bool,
    /// High and Hyper play enable `--arbor-fit` with `--arbor --arbor2`. The
    /// fitted variants for each arbor taxon are planned from the
    /// inventory's trees of their size class (eo-props `data/arbor-fit-plan.json`,
    /// `arbor::grow2::plan_fit`), each placed arbor tree drawn by a variant of its own size class
    /// grown to about the height it draws at, stretched at most `eo_props::arbor::fit::FIT_RANGE`
    /// (0.82-1.22) on any axis, its falling leaves and canopy-light crown sized from that, and its
    /// near cards no larger than its species' true leaf (eo-props `arbor::fit`). Off: the variant
    /// the walk tags by size class, stretched to the street form's height, as before.
    pub arbor_fit: bool,
    /// `--grown-trees` (off by default and in the play look until captures and a blind review; with
    /// `--arbor --arbor2`; `--no-grown-trees`): within `HERO_RANGE_M` (20 m) a pollarded London
    /// plane is drawn as its hero level (eo-props `arbor::hero3`, V3's first tree): its welded wood,
    /// this year's shoots and every leaf its own mesh, the leaf map's painted stalk drawn from the
    /// leaf's foot on its shoot's bark (attached by construction), past it the grown tree's near
    /// form as before (eo-render `props_lib2/arbor_models.rs`). Off: no hero level, the library and
    /// the frame as before.
    pub grown_trees: bool,
    /// (`--plane-look`, with `--grown-trees`; off by default) the hero plane's leaves, knuckles and bark
    /// from measured photos (eo-props `arbor::grow3::PlaneLook`).
    pub plane_look: bool,
    /// `--palm-leaf-albedo` (off by default and in the play look until captures and a blind
    /// review; `--no-palm-leaf-albedo`): the corridor's date palm leaflets (eo-landmarks palms.rs)
    /// at a measured leaf's reflectance (LOPEX93's fresh-leaf luminance, the chroma measured on
    /// the corridor's palms in four SF photographs) and the crown's shade no longer baked into
    /// their colour (eo-landmarks `features::set_palm_leaf_albedo`). Off: as before.
    pub palm_leaf_albedo: bool,
    /// `--leaf-fall` (off by default, on in the play look since the blind review of 2026-12-05; `--no-leaf-fall`): now and then a leaf
    /// falls from a street tree near the camera, flutters, tumbles or spins down, drifts with the
    /// wind and lies a few seconds on the ground (eo-render props_leaf_fall.wgsl), its tree's
    /// species' shape, size and shed colours, at its species' rate for the season and its size
    /// (`fall_tree`, `fall_rate`). Off: no pipeline, list or draw, the frame as before.
    pub leaf_fall: bool,
    /// `--leaf-pbr` (on in the play look, off elsewhere; `--no-leaf-pbr`; with `--arbor`): the arbor trees' leaves draw
    /// in their own pipeline (eo-render props_leaf_pbr.wgsl): two-faced leaves, their cuticle's
    /// gloss, light through them by their thickness. Off: the props' regular leaf shading.
    pub leaf_pbr: bool,
    /// The AAA vegetation programme's wave-1 switches (`VegSwitches`).
    pub veg: VegSwitches,
    /// `--tree-impostors` (on in the play look, off elsewhere; `--no-tree-impostors`): the
    /// distant trees as octahedral impostors of the near tier's own forms (eo-render
    /// `impostor_bake`, `tree_impostors`), the street trees' props leaving the camera where
    /// their mid level ends; each far tree at the near tier's place, size, yaw and tint once a
    /// tile holding it is planned (`TilePack::far`), estimated before. Off: the far cards as before.
    pub tree_impostors: bool,
    /// (with `--tree-impostors`; `--no-tree-impostor-shadow` turns it off) the impostors cast into
    /// the far sun map (eo-render `tree_impostors::set_shadows`).
    pub tree_impostor_shadow: bool,
    /// (`--full-far-crowns`, with `--tree-impostors`; off by default) the impostors' outline keeps
    /// the mean coverage of the three views it blends.
    pub full_far_crowns: bool,
    /// (`--plant-pictures`, with `--tree-impostors`; off by default) a far picture for every
    /// library plant that has none and still covers more than a few pixels where its mesh ends
    /// (eo-render `tree_impostors::plant_pictures`); plants placed by hand hand over to it.
    pub plant_pictures: bool,
    /// (`--park-tree-pictures`, with `--tree-impostors`; off by default) a far hill, park or
    /// woodland tree draws as a picture of its own coastal model, at its own size and turn, in
    /// place of a drawn card (eo-render `tree_impostors::park_pictures`).
    pub park_tree_pictures: bool,
    /// (`--grown-palms`, opt-in; `--no-grown-palms`) every palm drawn as the one grower's, by the
    /// record of its kind (eo-props `palm_kinds`, eo-render `grown_palm`): the street list's and
    /// the park survey's, Dolores Park's specimens and the corridor's, where they stand today.
    pub grown_palms: bool,
    /// (`--leaf-light`, with `--natural-leaves`; off by default) a street, park, hill or yard tree's leaves are lit by
    /// their place in the crown and by what a leaf reflects and passes, the same near and far, in
    /// place of the leaf tints and gains (eo-props `crown_light`).
    pub leaf_light: bool,
    /// (`--leaf-glint`) the printed leaf card's highlight as its leaves give it.
    pub leaf_glint: bool,
    /// (`--prop-room-light`, with `--interior-volumes`; off by default) the props' shaders hold the
    /// registered rooms' light: a plant or a chair in a room is lit as its walls are.
    pub prop_room_light: bool,
    /// (`--tree-screen-size`, with `--tree-impostors`; off by default) a street tree changes level, and
    /// hands over to its picture, by its size on the screen (eo-render tree_size.wgsl).
    pub tree_screen_size: bool,
    /// (`--tree-shadow-detail`, with `--tree-impostors`; off by default) a street tree casts into the
    /// two nearer sun cascades from its middle level (eo-render props_cull.wgsl).
    pub tree_shadow_detail: bool,
    /// Generated forms for positively identified, placed street trees only.
    pub photoreal_trees: bool,
    pub photoreal_trees_cache: bool,
    /// (`--natural-leaves`) Curved sprays and individual near leaves.
    pub natural_leaves: bool,
    /// Near camera geometry for compatible survey trees.
    pub leaf_geometry: bool,
    /// Species-specific Brisbane box leaves and lighting.
    pub botanical_box: bool,
    pub box_growth: bool,
    /// Temporary, non-survey inspection of the four owner-supplied tree forms.
    pub tree_nursery: bool,
    pub tree_collection: bool,
    pub street_tree_pack: bool,
    pub tree_tone: bool,
    /// (`--leaf-shapes`) The close blade polygons draw their kind's leaves (needs `--leaf-geometry`).
    pub leaf_shapes: bool,
    /// (`--leaf-relief`, with `--leaf-shapes`; off by default) A near drawn leaf's relief, its
    /// kind's gloss and its own colour (eo-render props_leaf_relief.wgsl).
    pub leaf_relief: bool,
    /// (`--tree-forms`) A surveyed street tree has its species' own height, width and trunk, and
    /// one of several shapes (needs `--photoreal-trees --natural-leaves`).
    pub tree_forms: bool,
    /// (`--measured-leaves`) It holds its species' measured leaf area and blade length at every
    /// level (needs `--natural-leaves`).
    pub measured_leaves: bool,
    /// (`--full-crowns`) Its twigs hang on each other, its limbs are as thick as what they carry
    /// and its crown is as full as measured city trees' (needs `--measured-leaves`).
    pub full_crowns: bool,
    /// Pack tapered sprays and shade each crown as a volume, including its distant fallback.
    pub tree_volume: bool,
    /// (`--species-bark`) Its near stem is one welded surface in its species' scanned bark (needs
    /// `--leaf-geometry`).
    pub species_bark: bool,
    pub plane_crowns: bool,
    /// Use only the stored impostors whose species is known at the placement.
    pub photoreal_impostors: bool,
    /// Bake the optional dense survey rows after the stored impostor layers.
    pub geometry_impostors: bool,
}

/// The AAA vegetation programme's wave-1 switches (on in the play look, each with its `--no-`
/// form; off elsewhere), carried to eo-props (the arbor cook's flags, `arbor::CookFlags`; the
/// placement's, `arbor::variety`) and eo-render (`props::set_veg_bits`) by `apply`. In the base
/// (V0) each is inert: its package's code reads it when it lands, so on and off draw the same
/// frame. `--veg-baseline` turns every one of them off (the programme's cost is the difference
/// against it); `--leaf-diag <mode>` is the leaf pipeline's debug path (1-5; in no look).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VegSwitches {
    /// `--crown-v2` (W1-CROWN): crown structure v2 (clumps, interior fill, leaf angles, fixed budgets).
    pub crown_v2: bool,
    /// `--crown-bake` (W1-CROWN): the crown light baked per card (V_sky, V_ground, the bent normal).
    pub crown_bake: bool,
    /// `--leaf-cards2` (W1-CARDS): the leaf cards v2 on their own layers.
    pub leaf_cards2: bool,
    /// `--leaf-decorrelate` (W1-LEAF): each card's coverage threshold its own.
    pub leaf_decorrelate: bool,
    /// `--leaf-near-casters` (W1-LEAF): the arbor near forms cast in cascade 0.
    pub leaf_near_casters: bool,
    /// `--leaf-shadow-hash` (W1-LEAF): hashed alpha in the leaves' shadow pass.
    pub leaf_shadow_hash: bool,
    /// `--leaf-crown-terms` (W1-LEAF): crown-scale terms on the crown's normal.
    pub leaf_crown_terms: bool,
    /// `--trunk-base` (W1-TRUNK): collars, roots and crotch occlusion at the trunk.
    pub trunk_base: bool,
    /// `--basin-contact` (W1-TRUNK): the basin's surface by site and its contact ring.
    pub basin_contact: bool,
    /// `--tree-variety` (W1-VARIETY): free yaw, the legacy forms' mirror, the neighbour rule.
    pub tree_variety: bool,
    /// `--tree-taxa` (W1-VARIETY): routing by full taxon.
    pub tree_taxa: bool,
    /// `--legacy-leaf-hue` (W1-HUE): the legacy leaves' chroma toward the measured albedo.
    pub legacy_leaf_hue: bool,
    /// `--leaf-diag <mode>` (0 off; eo-render `props::LEAF_DIAG_MODES`).
    pub leaf_diag: u8,
    /// `--veg-baseline`: every programme switch off.
    pub baseline: bool,
}

impl VegSwitches {
    /// Every programme switch: its `--` form, its `--no-` form and its field.
    pub const SWITCHES: [(&'static str, &'static str, fn(&mut VegSwitches) -> &mut bool); 12] = [
        ("--crown-v2", "--no-crown-v2", |v| &mut v.crown_v2),
        ("--crown-bake", "--no-crown-bake", |v| &mut v.crown_bake),
        ("--leaf-cards2", "--no-leaf-cards2", |v| &mut v.leaf_cards2),
        ("--leaf-decorrelate", "--no-leaf-decorrelate", |v| &mut v.leaf_decorrelate),
        ("--leaf-near-casters", "--no-leaf-near-casters", |v| &mut v.leaf_near_casters),
        ("--leaf-shadow-hash", "--no-leaf-shadow-hash", |v| &mut v.leaf_shadow_hash),
        ("--leaf-crown-terms", "--no-leaf-crown-terms", |v| &mut v.leaf_crown_terms),
        ("--trunk-base", "--no-trunk-base", |v| &mut v.trunk_base),
        ("--basin-contact", "--no-basin-contact", |v| &mut v.basin_contact),
        ("--tree-variety", "--no-tree-variety", |v| &mut v.tree_variety),
        ("--tree-taxa", "--no-tree-taxa", |v| &mut v.tree_taxa),
        ("--legacy-leaf-hue", "--no-legacy-leaf-hue", |v| &mut v.legacy_leaf_hue),
    ];

    /// One programme switch (either form) or `--veg-baseline`; false when it is none.
    pub fn parse_flag(&mut self, s: &str) -> bool {
        if s == "--veg-baseline" || s == "--no-veg-baseline" {
            self.baseline = s == "--veg-baseline";
            return true;
        }
        for (on, off, f) in Self::SWITCHES {
            if s == on || s == off {
                *f(self) = s == on;
                return true;
            }
        }
        false
    }

    /// `--leaf-diag`'s value: a mode 0-5.
    pub fn parse_leaf_diag(v: &str) -> anyhow::Result<u8> {
        let m: u8 = v.parse().map_err(|_| anyhow::anyhow!("--leaf-diag takes a mode 0-{}, not {v}", eo_render::props::LEAF_DIAG_MODES))?;
        anyhow::ensure!(u32::from(m) <= eo_render::props::LEAF_DIAG_MODES, "--leaf-diag takes a mode 0-{}, not {m}", eo_render::props::LEAF_DIAG_MODES);
        Ok(m)
    }

    /// The switches in force: with `--veg-baseline` every programme switch off (the debug path kept).
    pub fn resolved(self) -> VegSwitches {
        if self.baseline { VegSwitches { leaf_diag: self.leaf_diag, baseline: true, ..VegSwitches::default() } } else { self }
    }

    /// The arbor cook's flags (as asked; the cook keeps only those whose code is in).
    pub fn cook_flags(self) -> eo_props::arbor::CookFlags {
        let v = self.resolved();
        // (`--arbor2` and `--arbor-fit` are set on their own after these: `Props2Args::arbor2`,
        // `Props2Args::arbor_fit`, main.rs)
        eo_props::arbor::CookFlags { crown_v2: v.crown_v2, crown_bake: v.crown_bake, trunk_base: v.trunk_base, cards_v2: v.leaf_cards2, arbor2: false, arbor_fit: false }
    }

    /// The placement's flags.
    pub fn variety_flags(self) -> eo_props::arbor::variety::VarietyFlags {
        let v = self.resolved();
        eo_props::arbor::variety::VarietyFlags { tree_variety: v.tree_variety, tree_taxa: v.tree_taxa }
    }

    /// The renderer's bits (eo-render `props::VEG_*`).
    pub fn render_bits(self) -> u32 {
        use eo_render::props as p;
        let v = self.resolved();
        [
            (v.leaf_decorrelate, p::VEG_LEAF_DECORRELATE),
            (v.leaf_near_casters, p::VEG_LEAF_NEAR_CASTERS),
            (v.leaf_shadow_hash, p::VEG_LEAF_SHADOW_HASH),
            (v.leaf_crown_terms, p::VEG_LEAF_CROWN_TERMS),
            (v.legacy_leaf_hue, p::VEG_LEGACY_LEAF_HUE),
            (v.basin_contact, p::VEG_BASIN_CONTACT),
            (v.leaf_cards2, p::VEG_LEAF_CARDS2),
            (v.tree_variety, p::VEG_TREE_VARIETY),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .fold(0, |b, (_, bit)| b | bit)
    }

    /// Carry the switches to eo-props and eo-render (before the world, the arbor cook and the
    /// props modules are built).
    pub fn apply(self) {
        eo_props::arbor::set_cook_flags(self.cook_flags());
        eo_props::arbor::variety::set_flags(self.variety_flags());
        eo_render::props::set_veg_bits(self.render_bits());
        eo_render::props::set_leaf_diag(u32::from(self.leaf_diag));
    }
}

impl Default for Props2Args {
    fn default() -> Self {
        Self { furniture: true, eztree: true, overhead: true, wires: true, features: eo_render::props::F_ALL, capture: false, stand_ins: false, surveyed_furniture: false, tree_basins: false, ground_plants: 0, native_street_grass: false, boats: true, street_v2: true, luminaires: false, shared_poles: true, joint_dedupe: true, poster_hoardings: false, wall_meter_model: true, sign_models: true, sign_post_merge: true, sign_variants: true, signal_models: true, signal_poles: true, signal_pole_variants: true, arm_rise: true, arm_name_signs: true, push_buttons: true, arm_rise_routes: true, arm_lower: true, ramp_level: true, rise_clearance: true, arm_diameter: true, arm_far: true, pole_cut: true, signal_luminaires: true, pole_lamps: true, name_sign_matte: true, signal_light: true, one_cabinet: true, cabinet_model: true, pull_boxes: true, sign_channels: true, tree_keep: false, tree_sizes: false, tree_species: false, species_table: false, allometry_fix: false, young_trees: false, inventory_trees: false, fig_assembly: false, fig_visible_normals: false, fig_trace: false, tree_walk_room: false, steady_far_trees: false, arbor: false, arbor2: false, arbor_fit: false, grown_trees: false, plane_look: false, palm_leaf_albedo: false, leaf_fall: false, leaf_pbr: false, veg: VegSwitches::default(), tree_impostors: false, tree_impostor_shadow: true, full_far_crowns: false, leaf_light: false, leaf_glint: false, tree_screen_size: false, tree_shadow_detail: false, photoreal_trees: false, photoreal_trees_cache: true, natural_leaves: false, leaf_geometry: false, botanical_box: false, box_growth: false, tree_nursery: false, tree_collection: false, street_tree_pack: false, tree_tone: false, leaf_shapes: false, leaf_relief: false, tree_forms: false, measured_leaves: false, full_crowns: false, tree_volume: false, species_bark: false, plane_crowns: false, photoreal_impostors: false, geometry_impostors: false, prop_room_light: false, plant_pictures: false, park_tree_pictures: false, grown_palms: false }
    }
}

impl Props2Args {
    /// Toggle the traffic-signals & street-furniture detail group (`--signals` / `--no-signals`).
    pub fn set_signals(&mut self, on: bool) {
        self.signal_models = on;
        self.signal_poles = on;
        self.signal_pole_variants = on;
        self.signal_light = on;
        self.signal_luminaires = on;
        self.arm_rise = on;
        self.arm_name_signs = on;
        self.push_buttons = on;
        self.arm_rise_routes = on;
        self.arm_lower = on;
        self.ramp_level = on;
        self.rise_clearance = on;
        self.arm_diameter = on;
        self.arm_far = on;
        self.pole_cut = on;
        self.name_sign_matte = on;
        self.one_cabinet = on;
        self.cabinet_model = on;
        self.pull_boxes = on;
        self.sign_channels = on;
        self.sign_models = on;
        self.sign_post_merge = on;
        self.sign_variants = on;
        self.shared_poles = on;
        self.joint_dedupe = on;
        self.street_v2 = on;
        self.wall_meter_model = on;
        if on {
            self.furniture = true;
            self.overhead = true;
            self.wires = true;
            self.features |= eo_render::props::F_RETRO_VIEWER | eo_render::props::F_SIGN_BACK_AGED;
        } else {
            self.features &= !(eo_render::props::F_RETRO_VIEWER | eo_render::props::F_SIGN_BACK_AGED);
        }
    }

    pub fn leaf_geometry_enabled(&self) -> bool {
        self.eztree && self.photoreal_trees && self.natural_leaves && self.leaf_geometry
    }

    pub fn boat_motion(&self) -> bool {
        self.boats && self.features & eo_render::props::F_AFLOAT != 0
    }

    /// One command-line flag; false when it is not a props2 flag.
    pub fn parse_flag(&mut self, s: &str) -> bool {
        match s {
            "--no-props2" => {
                *self = Self { furniture: false, eztree: false, overhead: false, wires: false, features: 0, capture: self.capture, stand_ins: self.stand_ins, surveyed_furniture: self.surveyed_furniture, tree_basins: self.tree_basins, ground_plants: self.ground_plants, native_street_grass: self.native_street_grass, boats: false, street_v2: false, luminaires: self.luminaires, shared_poles: self.shared_poles, joint_dedupe: self.joint_dedupe, poster_hoardings: self.poster_hoardings, wall_meter_model: false, sign_models: false, sign_post_merge: self.sign_post_merge, sign_variants: self.sign_variants, signal_models: false, signal_poles: false, signal_pole_variants: self.signal_pole_variants, arm_rise: self.arm_rise, arm_name_signs: self.arm_name_signs, push_buttons: self.push_buttons, arm_rise_routes: self.arm_rise_routes, arm_lower: self.arm_lower, ramp_level: self.ramp_level, rise_clearance: self.rise_clearance, arm_diameter: self.arm_diameter, arm_far: self.arm_far, pole_cut: self.pole_cut, signal_luminaires: self.signal_luminaires, pole_lamps: self.pole_lamps, name_sign_matte: self.name_sign_matte, signal_light: false, one_cabinet: self.one_cabinet, cabinet_model: self.cabinet_model, pull_boxes: self.pull_boxes, sign_channels: self.sign_channels, tree_keep: self.tree_keep, tree_sizes: self.tree_sizes, tree_species: self.tree_species, species_table: self.species_table, allometry_fix: self.allometry_fix, young_trees: self.young_trees, inventory_trees: self.inventory_trees, fig_assembly: self.fig_assembly, fig_visible_normals: self.fig_visible_normals, fig_trace: self.fig_trace, tree_walk_room: self.tree_walk_room, steady_far_trees: self.steady_far_trees, arbor: self.arbor, arbor2: self.arbor2, arbor_fit: self.arbor_fit, grown_trees: self.grown_trees, plane_look: self.plane_look, palm_leaf_albedo: self.palm_leaf_albedo, leaf_fall: self.leaf_fall, leaf_pbr: self.leaf_pbr, veg: self.veg, tree_impostors: self.tree_impostors, tree_impostor_shadow: self.tree_impostor_shadow, full_far_crowns: self.full_far_crowns, leaf_light: self.leaf_light, leaf_glint: self.leaf_glint, tree_screen_size: self.tree_screen_size, tree_shadow_detail: self.tree_shadow_detail, photoreal_trees: self.photoreal_trees, photoreal_trees_cache: self.photoreal_trees_cache, natural_leaves: self.natural_leaves, leaf_geometry: self.leaf_geometry, botanical_box: self.botanical_box, box_growth: self.box_growth, tree_nursery: false, tree_collection: false, street_tree_pack: false, tree_tone: false, leaf_shapes: self.leaf_shapes, leaf_relief: self.leaf_relief, tree_forms: self.tree_forms, measured_leaves: self.measured_leaves, full_crowns: self.full_crowns, tree_volume: self.tree_volume, species_bark: self.species_bark, plane_crowns: self.plane_crowns, photoreal_impostors: self.photoreal_impostors, geometry_impostors: self.geometry_impostors, prop_room_light: self.prop_room_light, plant_pictures: self.plant_pictures, park_tree_pictures: self.park_tree_pictures, grown_palms: self.grown_palms };
            }
            "--signals" => self.set_signals(true),
            "--no-signals" => self.set_signals(false),
            "--boats" => self.boats = true,
            "--no-boats" => self.boats = false,
            "--boat-motion" => self.features |= eo_render::props::F_AFLOAT,
            "--no-boat-motion" => self.features &= !eo_render::props::F_AFLOAT,
            "--signal-light" => self.signal_light = true,
            "--no-signal-light" => self.signal_light = false,
            "--pole-lamps" => self.pole_lamps = true,
            "--no-pole-lamps" => self.pole_lamps = false,
            // (PR1) the walk's boxed pedestrian signal posts held back; the signal plan's heads stay.
            "--ped-posts-from-signals" => eo_props::furniture::set_ped_posts_from_signals(true),
            "--no-ped-posts-from-signals" => eo_props::furniture::set_ped_posts_from_signals(false),
            // (PR1/PR2) the walk's free-standing fire department connections held back; the facade
            // kit's wall connections on 4+ storey street fronts stay.
            "--standpipes-from-facades" => eo_props::furniture::set_standpipes_from_facades(true),
            "--no-standpipes-from-facades" => eo_props::furniture::set_standpipes_from_facades(false),
            // (PR6) trolley contact wires carried across webbed junctions, hung from the spans.
            "--wire-junctions" => eo_props::overhead::set_wire_junctions(true),
            "--no-wire-junctions" => eo_props::overhead::set_wire_junctions(false),
            // (PR6) the trolley overhead at its published sizes, spans carried down to the fittings.
            "--wire-gauge" => eo_props::overhead::set_wire_gauge(true),
            "--no-wire-gauge" => eo_props::overhead::set_wire_gauge(false),
            "--poster-hoardings" => self.poster_hoardings = true,
            "--no-poster-hoardings" => self.poster_hoardings = false,
            // (PR1) the props inventory in each shot record (reporting only).
            "--prop-inventory" => eo_props::inventory::set_capture_inventory(true),
            "--no-prop-inventory" => eo_props::inventory::set_capture_inventory(false),
            "--wall-meter-model" => self.wall_meter_model = true,
            "--no-wall-meter-model" => self.wall_meter_model = false,
            "--street-trees" => {
                self.tree_keep = true;
                self.tree_sizes = true;
                self.tree_species = true;
            }
            "--no-street-trees" => {
                self.photoreal_trees = false;
                self.photoreal_impostors = false;
                self.tree_keep = false;
                self.tree_sizes = false;
                self.tree_species = false;
                self.inventory_trees = false;
                self.tree_walk_room = false;
            }
            "--tree-keep" => self.tree_keep = true,
            "--no-tree-keep" => self.tree_keep = false,
            "--tree-sizes" => self.tree_sizes = true,
            "--no-tree-sizes" => self.tree_sizes = false,
            "--tree-species" => self.tree_species = true,
            "--no-tree-species" => self.tree_species = false,
            "--species-table" => self.species_table = true,
            "--no-species-table" => self.species_table = false,
            "--allometry-fix" => self.allometry_fix = true,
            "--no-allometry-fix" => self.allometry_fix = false,
            "--young-trees" => self.young_trees = true,
            "--no-young-trees" => self.young_trees = false,
            "--fig-assembly" | "--no-fig-assembly" => self.fig_assembly = s == "--fig-assembly",
            "--fig-visible-normals" | "--no-fig-visible-normals" => self.fig_visible_normals = s == "--fig-visible-normals",
            "--fig-trace" | "--no-fig-trace" => self.fig_trace = s == "--fig-trace",
            "--inventory-trees" => self.inventory_trees = true,
            "--no-inventory-trees" => self.inventory_trees = false,
            "--tree-walk-room" => self.tree_walk_room = true,
            "--no-tree-walk-room" => self.tree_walk_room = false,
            "--steady-far-trees" | "--no-steady-far-trees" => self.steady_far_trees = s == "--steady-far-trees",
            "--arbor" => self.arbor = true,
            "--no-arbor" => self.arbor = false,
            "--arbor2" => self.arbor2 = true,
            "--no-arbor2" => self.arbor2 = false,
            "--arbor-fit" => self.arbor_fit = true,
            "--no-arbor-fit" => self.arbor_fit = false,
            "--grown-trees" => self.grown_trees = true,
            "--no-grown-trees" => self.grown_trees = false,
            "--plane-look" | "--no-plane-look" => self.plane_look = s == "--plane-look",
            "--palm-leaf-albedo" => self.palm_leaf_albedo = true,
            "--no-palm-leaf-albedo" => self.palm_leaf_albedo = false,
            "--leaf-fall" => self.leaf_fall = true,
            "--no-leaf-fall" => self.leaf_fall = false,
            "--leaf-pbr" => self.leaf_pbr = true,
            "--no-leaf-pbr" => self.leaf_pbr = false,
            "--native-street-grass" | "--no-native-street-grass" => self.native_street_grass = s == "--native-street-grass",
            s if eo_props::ground_plants::FLAGS.contains(&s) => self.ground_plants = eo_props::ground_plants::apply_flag(self.ground_plants, s),
            s if self.veg.parse_flag(s) => {}
            "--tree-impostors" => self.tree_impostors = true,
            "--no-tree-impostors" => self.tree_impostors = false,
            "--no-tree-impostor-shadow" => self.tree_impostor_shadow = false,
            "--full-far-crowns" | "--no-full-far-crowns" => self.full_far_crowns = s == "--full-far-crowns",
            "--plant-pictures" | "--no-plant-pictures" => self.plant_pictures = s == "--plant-pictures",
            "--park-tree-pictures" | "--no-park-tree-pictures" => self.park_tree_pictures = s == "--park-tree-pictures",
            "--grown-palms" | "--no-grown-palms" => self.grown_palms = s == "--grown-palms",
            "--leaf-light" | "--no-leaf-light" => self.leaf_light = s == "--leaf-light",
            "--leaf-glint" | "--no-leaf-glint" => self.leaf_glint = s == "--leaf-glint",
            "--prop-room-light" | "--no-prop-room-light" => self.prop_room_light = s == "--prop-room-light",
            "--tree-screen-size" | "--no-tree-screen-size" => self.tree_screen_size = s == "--tree-screen-size",
            "--tree-shadow-detail" | "--no-tree-shadow-detail" => self.tree_shadow_detail = s == "--tree-shadow-detail",
            "--photoreal-trees" | "--no-photoreal-trees" => {
                self.photoreal_trees = s == "--photoreal-trees";
                self.photoreal_impostors = self.photoreal_trees;
            }
            "--natural-leaves" | "--no-natural-leaves" => self.natural_leaves = s == "--natural-leaves",
            "--geometry-impostors" | "--no-geometry-impostors" => self.geometry_impostors = s == "--geometry-impostors",
            "--plane-crowns" | "--no-plane-crowns" => self.plane_crowns = s == "--plane-crowns",
            "--tree-tone" | "--no-tree-tone" => self.tree_tone = s == "--tree-tone",
            "--street-tree-pack" | "--no-street-tree-pack" => self.street_tree_pack = s == "--street-tree-pack",
            "--tree-collection" | "--no-tree-collection" => self.tree_collection = s == "--tree-collection",
            "--tree-nursery" | "--no-tree-nursery" => self.tree_nursery = s == "--tree-nursery",
            "--box-growth" | "--no-box-growth" => self.box_growth = s == "--box-growth",
            "--leaf-shapes" | "--no-leaf-shapes" => self.leaf_shapes = s == "--leaf-shapes",
            "--leaf-relief" | "--no-leaf-relief" => self.leaf_relief = s == "--leaf-relief",
            "--tree-forms" | "--no-tree-forms" => self.tree_forms = s == "--tree-forms",
            "--full-crowns" | "--no-full-crowns" => self.full_crowns = s == "--full-crowns",
            "--tree-volume" | "--no-tree-volume" => self.tree_volume = s == "--tree-volume",
            "--measured-leaves" | "--no-measured-leaves" => self.measured_leaves = s == "--measured-leaves",
            "--species-bark" | "--no-species-bark" => self.species_bark = s == "--species-bark",
            "--botanical-box" | "--no-botanical-box" => self.botanical_box = s == "--botanical-box",
            "--leaf-geometry" | "--no-leaf-geometry" => self.leaf_geometry = s == "--leaf-geometry",
            "--no-photoreal-trees-cache" => self.photoreal_trees_cache = false,
            "--photoreal-impostors" => self.photoreal_impostors = true,
            "--no-photoreal-impostors" => self.photoreal_impostors = false,
            _ => return false,
        }
        true
    }
}

/// (`--signal-spill`) the vehicle signal heads whose lit lens is a light, within this
/// distance of the eye (m; the clusters shade to `sky::CLUSTER_FAR_M`).
const SIGNAL_SPILL_NEAR_M: f32 = 250.0;
/// (`--signal-spill`) the signal head GLB's lens centres (props_lib `signalHead`,
/// public/assets/street-props/signalHead-v2.glb: lens_red y 0.199..0.501, lens_amber
/// -0.151..0.151, lens_green -0.501..-0.199, their faces at z 0.008..0.028), red,
/// yellow, green, and the light in front of them past the visor's mouth (~0.25 m), so
/// the head's own visor and housing take none of the beam.
const SIGNAL_LENS_Y_M: [f32; 3] = [0.35, 0.0, -0.35];
const SIGNAL_LENS_Z_M: f32 = 0.3;

/// A district light's unit seed (`eo_sky::lamp_units::seed_of` of its post's foot), as its
/// prop instance word and its light both carry it: without the afloat bit, which in an
/// instance word means a moored boat (eo-render props_types.wgsl `pr_afloat_on`), so the
/// props shader never rolls and pitches a lamp post by its seed's bits.
/// `EO_SIGNAL_CLOCK_S` (captures): the signal controllers' clock moved on by this many seconds
/// (the lamps only; the wind keeps the simulation's), so a shot can show a head's other aspects:
/// `--shots` steps every run's agents from the same clock, so every capture lands on one phase.
fn signal_clock_offset() -> f64 {
    static OFFSET: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *OFFSET.get_or_init(|| std::env::var("EO_SIGNAL_CLOCK_S").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

fn lamp_seed(foot: [f64; 3]) -> u32 {
    eo_sky::lamp_units::seed_of(foot) & !eo_props::boats::AFLOAT_BIT
}

/// the library facts the tile workers need.
#[derive(Clone, Default)]
struct LibFacts {
    /// (`--full-crowns`) The street whose walls a crown goes up to; None: one depth a street form.
    walls: Option<Arc<eo_street::StreetWorld>>,
    fig: Option<fig::Active>,
    park_trees: bool,
    park: Option<Arc<crate::park::Preview>>,
    species: usize,
    tree_dims: Vec<[f32; 2]>,
    sign_variants: usize,
    /// the ground the vegetation and hill rock stand on (None: none planted).
    veg: Option<Arc<vegetation::VegGround>>,
    /// (`--luminaires`) the district lights' sockets by model (eo-render
    /// `props_lib::district_light_sockets`; empty without the switch).
    sockets: Vec<(Model, Vec<([f32; 3], [f32; 4])>)>,
    /// Per inventory face, how many of its wear variants its sign plates draw from
    /// (`lib2::sign_model_id`; 0: the plate built in code, as with `--no-sign-models`).
    sign_faces: Vec<u8>,
    /// The signal poles' parts' dimensions when every part cooked (`lib2::SIGNAL_POLE_BASE`;
    /// None: the poles and arms built in code, as with `--no-signal-poles`).
    signal_poles: Option<eo_props::signal_poles::Dims>,
    /// (`--no-signal-pole-variants` off) each pole in the finish of its spot.
    signal_pole_variants: bool,
    /// (`--no-arm-name-signs` off) the arms' Street Name signs the library drew, by legend.
    name_signs: Option<eo_props::signal_poles::NameSigns>,
    /// (`--no-push-buttons` off) the push buttons drawn.
    push_buttons: bool,
    /// (`--no-pole-cut` off) a mast pole of another height cut at its shaft.
    pole_cut: bool,
    /// (`--no-arm-diameter` off) a level arm at its length class's diameter.
    level_arm_diameter: bool,
    /// (`--no-cabinet-model` off) the overhead's cabinets drawn as the MSF60 part.
    cabinet_model: bool,
    /// (`--no-pull-boxes`, `--no-sign-channels` off) the pull boxes and the sign channels drawn.
    pull_boxes: bool,
    sign_channels: bool,
    /// (`--arbor`) per arbor slot its near form's leaf width and height, and per street species
    /// its near form's (what a placed tree's scale multiplies); None without the switch.
    arbor: Option<ArborFacts>,
    /// (`--tree-impostors`) the impostor set's layout and each form's top and reach; None without.
    ti: Option<TiFacts>,
    /// (`--supermarket`) the walkable market's ground plan: no street prop on its floor or in its
    /// doorway (`prop_blocked_by_supermarket`); None without it.
    supermarket: Option<crate::supermarket::VenueLayout>,
    /// (`--gas-station`) the fuel station's surveyed lot and driveway apron exclusion rings:
    /// no street prop, hydrant, cabinet, mailbox, tree or parked car inside the lot or blocking
    /// its commercial driveway throats (`prop_blocked_by_gas_station`); empty without it.
    gas_station_exclusions: Vec<[[f64; 2]; 4]>,
    /// (`--wall-meter-model`) whether the flush recessed stucco meter door cooked (`WALL_METER_RECESSED`).
    wall_meter_recessed: bool,
    /// Whether the 10 Embarcadero & Ferry Building hero GLBs cooked:
    /// `[LAMP_EMBARCADERO, FERRY_CAFE_PATIO, EMBARCADERO_TREE_GRATE, FERRY_GREAT_SEAL, FERRY_MARKET_STALL, FERRY_DEPARTURES_SIGN, FERRY_BAY_PATIO, FERRY_BRONZE_PLAQUE, FERRY_GOURMET_COUNTER, FERRY_BISTRO_SET]`.
    embarcadero_models: [bool; 10],
    /// (`--vlog-street-assets`) whether the 6 SF street-vlog hero GLBs cooked:
    /// `[RECOLOGY_CART_CLUSTER, SF_GAMEWELL_BOX, SF_KIOSK_JCDECAUX, SF_CAFE_PARKLET, SF_AWSS_HYDRANT, SF_BIGBELLY_BIN]`.
    vlog_models: [bool; 6],
    /// GPU-instanced Russian Hill botanicals (`eo-landmarks::russian_hill_detail`) partitioned by 128 m tile key.
    russian_hill_plants: HashMap<Key, Vec<eo_landmarks::russian_hill_detail::CorridorPlant>>,
    /// GPU-instanced Fillmore–Geary retaining-wall planter & Webster courtyard shrubs
    /// (`eo-landmarks::fillmore_geary_detail`) partitioned by 128 m tile key.
    fillmore_geary_plants: HashMap<Key, Vec<eo_landmarks::russian_hill_detail::CorridorPlant>>,
    /// Fillmore St Bridge & Geary Blvd median cobra streetlamps + canopy / L5 practicals
    /// (`eo-landmarks::fillmore_geary_detail`), partitioned by 128 m tile key so they illuminate
    /// resident props tiles when `source_lighting` is off (`--play-look`), without duplicating
    /// `lt_lamps` `LT_REGISTERED` when `source_lighting` is on.
    fillmore_geary_lights: HashMap<Key, Vec<GpuLampLight>>,
    /// (`--grown-palms`) which grown palm stands for each palm; None without the switch.
    grown_palms: Option<Arc<grown_palms::GrownPalms>>,
    /// Every plant and planter the cooked library holds (placed by hand: `placed.rs`).
    plants: Arc<Vec<eo_render::veg_family::catalog::PlantModel>>,
}

/// (`--grown-palms`) The list's palms with their species' kinds; none read, every palm is the
/// records' default.
fn palm_places() -> eo_props::palm_kinds::Places {
    let read = || -> anyhow::Result<_> {
        let js = eo_props::JsProps::load()?;
        let sizes = eo_data::DataPaths::discover().and_then(|p| eo_data::tree_sizes::TreeSizes::load(&p))?;
        Ok(eo_props::palm_kinds::Places::of_list(&js, &sizes))
    };
    read().unwrap_or_else(|e| {
        eprintln!("grown palms: the list's species not read ({e:#}); every palm is drawn as one kind");
        Default::default()
    })
}

/// (`--tree-impostors`) what the tile workers make a far tree's impostor record from.
#[derive(Clone)]
struct TiFacts {
    layout: eo_render::impostor_bake::Layout,
    dims: Vec<[f32; 2]>,
}

impl TiFacts {
    /// A generated layer must meet the exact same sphere as the near prop
    /// in pr_fade, including its wind padding. Stored views have no prop slot.
    fn fade_sphere(&self, k: u32, models: &[eo_render::props_lib::GpuPropModel]) -> [f32; 4] {
        let dense = self.layout.count() - self.layout.geometry;
        let slot = if k >= dense {
            lib2::SURVEY_BASE + (k - dense)
        } else if k >= self.layout.street + self.layout.coastal + self.layout.arbor {
            let [top, reach] = self.dims[k as usize];
            return [0., top * 0.5, 0., (top * 0.5).hypot(reach)];
        } else if k < self.layout.street {
            lib2::TREE_BASE + k
        } else if k < self.layout.street + self.layout.coastal {
            lib2::vegetation_models::V_TREE + (k - self.layout.street)
        } else {
            lib2::arbor_models::ARBOR_BASE + (k - self.layout.street - self.layout.coastal)
        };
        models.get(slot as usize).map_or([0.; 4], |m| [m.center[0], m.center[1], m.center[2], m.radius])
    }
}

/// A landmark's bed plant as the switchback beds keep theirs (the same meshes, `kind` their slot).
fn corridor_bed(p: &eo_landmarks::russian_hill_detail::CorridorPlant) -> eo_props::switchback_plants::SwitchbackPlant {
    use eo_props::switchback_plants::SwitchbackPlantKind as K;
    const KINDS: [K; 8] = [K::HedgeBoxwoodSeg, K::HedgeBoxwoodCorner, K::HydrangeaRose, K::HydrangeaLavender, K::HydrangeaCream, K::HydrangeaMauve, K::HillsideEvergreenShrub, K::HillsidePerennialBush];
    eo_props::switchback_plants::SwitchbackPlant { kind: KINDS[(p.kind as usize).min(7)], pos: p.pos, yaw: p.yaw, scale: p.scale, tint: p.tint, grad: p.grad, seed: p.seed, terrace_id: 0, crown_radius_m: 0.0, is_hedge: p.is_hedge }
}

/// (`--bed-variety`) A bed's plant as it is drawn and the spent bit for its `variant`; None: a gap.
fn bed_plant(p: eo_props::switchback_plants::SwitchbackPlant) -> Option<(eo_props::switchback_plants::SwitchbackPlant, u32)> {
    if !eo_props::bed_variety::on() {
        return Some((p, 0));
    }
    eo_props::bed_variety::vary(&p).map(|(p, spent)| (p, if spent { eo_props::bed_variety::SPENT_BIT } else { 0 }))
}

/// A tree prop's render model, scale and (`--arbor`) tint jitter, as the instances take them
/// (`cook`'s `Model::Tree` arm with the ez trees).
fn tree_model(facts: &LibFacts, p: &eo_props::Prop) -> Option<(u32, [f32; 3], f32)> {
    if facts.species == 0 {
        return None;
    }
    Some(match facts.arbor.as_ref().and_then(|a| a.place(p.variant, p.scale, p.pos)) {
        Some(m) => m,
        None => (lib2::TREE_BASE + (eo_props::arbor::untag_variant(p.variant).0 as u32 % facts.species as u32), p.scale, 0.0),
    })
}

/// (`--tree-impostors`) A tree prop's far record: its form's impostor at its place, size, yaw and
/// tint jitter (eo-render `hlod_trees::FarTree::impostor`), `tint` the card's.
fn far_impostor(facts: &LibFacts, p: &eo_props::Prop, tint: u32, row: Option<usize>) -> Option<eo_render::hlod_trees::FarTree> {
    let ti = facts.ti.as_ref()?;
    if let Some(row) = row
        && let Some((shape, [width, height, depth])) = surveyed::sized(facts, p, row)
    {
        // (`--tree-forms`) the shape's own layer; where the impostors have none, its species'
        let layer = eo_render::impostor_bake::photoreal_layer(&ti.layout, shape)
            .or_else(|| eo_render::impostor_bake::photoreal_layer(&ti.layout, row));
        if let Some(layer) = layer {
            let [top, reach] = *ti.dims.get(layer as usize)?;
            let scale = [width / (2. * reach), height / top, depth / (2. * reach)];
            return Some(eo_render::hlod_trees::FarTree::impostor(p.pos.map(|x| x as f32), p.yaw as f32, scale, layer, [top, reach], 0., tint));
        }
    }
    let (model, scale, jitter) = tree_model(facts, p)?;
    let arbor = lib2::arbor_models::ARBOR_BASE;
    let layer = if model >= arbor { ti.layout.arbor(model - arbor) } else { ti.layout.street(model.checked_sub(lib2::TREE_BASE)?) }?;
    let dims = *ti.dims.get(layer as usize)?;
    Some(eo_render::hlod_trees::FarTree::impostor([p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32], p.yaw as f32, scale, layer, dims, jitter, tint))
}

/// (`--leaf-fall`) The leaves a tree sheds a second at midsummer, by kind (props_leaf_fall.wgsl
/// `LF_KIND_*`), for a crown of `FALL_CROWN_M` radius: the plane deciduous (and its leaves torn by
/// anthracnose and the wind through the summer), the others evergreen, dropping their oldest
/// leaves through the year. Set by eye: at first a leaf every 20-40 s a tree, which the owner
/// found too few to see (2026-12-02: "more leaves"); then one every 5-10 s, which still showed one
/// or two at a time under a tree (fix3 clips, the slots held the near trees to 0.8 a second); now
/// one every 2-4 s, so under a crown a few are always in the air.
const FALL_RATE: [f32; 7] = [0.5, 0.35, 0.25, 0.3, 0.35, 0.25, 0.3];
const FALL_CROWN_M: f32 = 3.0;
/// (`--leaf-fall`) How far from the camera a tree's leaves are drawn (m).
const FALL_REACH_M: f32 = 55.0;

/// (`--leaf-fall`) A tree prop as the falling leaves take it: its foot, its height and crown (the
/// card tree's dimensions for its street species, at its scale: the size every tree draws at; with
/// `--arbor-fit` an arbor tree's own, `ArborFacts::drawn_dims`), the ground's slope under it (the
/// terrain over 2 m either way), its kind from its arbor species (else `LF_KIND_OTHER`) and its
/// midsummer rate (`FALL_RATE`, by its crown's area).
fn fall_tree(world: &PropsWorld, facts: &LibFacts, p: &eo_props::Prop) -> Option<eo_render::props::FallTree> {
    let (street, slot) = eo_props::arbor::untag_variant(p.variant);
    let d = facts.tree_dims.get(street as usize % facts.tree_dims.len().max(1)).copied().unwrap_or([9.0, 3.0]);
    let (height, crown_r) = match facts.arbor.as_ref().and_then(|a| a.drawn_dims(p)) {
        Some([h, r]) => (h, r),
        None => (d[0] * p.scale[1] as f32, d[1] * p.scale[0] as f32),
    };
    if !(height > 2.5 && crown_r > 0.5) {
        return None;
    }
    let kind = slot.map_or(6, |s| (s / eo_props::arbor::VARIANTS).min(5));
    let g = |dx: f64, dz: f64| world.street.terrain.ground(p.pos[0] + dx, p.pos[2] + dz) as f32;
    let grad = [((g(2.0, 0.0) - g(-2.0, 0.0)) / 4.0).clamp(-0.4, 0.4), ((g(0.0, 2.0) - g(0.0, -2.0)) / 4.0).clamp(-0.4, 0.4)];
    let area = (crown_r / FALL_CROWN_M).powi(2).clamp(0.3, 2.5);
    let h = eo_props::arbor::instance_hash(p.pos[0], p.pos[2]);
    Some(eo_render::props::FallTree {
        pos: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
        height,
        crown_r,
        grad,
        rate: FALL_RATE[kind] * area,
        kind: kind as f32,
        tint: (h & 0xffff) as f32 / 65535.0 * 2.0 - 1.0,
        pad: [0.0; 2],
    })
}

/// (`--leaf-fall`) A kind's shedding against midsummer's on the day of the year: the plane's
/// autumn fall (late October to December, about six times summer's at its height: three leaves a
/// second from a 3 m crown), the gum's and the box's summer shed of old leaves (half as many again
/// in July and August).
fn fall_season(kind: usize, day: f64) -> f32 {
    let bump = |centre: f64, width: f64| {
        let d = ((day - centre + 182.5).rem_euclid(365.0) - 182.5) / width;
        (-0.5 * d * d).exp() as f32
    };
    match kind {
        0 => 1.0 + 5.0 * bump(318.0, 22.0),
        1 | 4 => 1.0 + 0.5 * bump(210.0, 30.0),
        _ => 1.0,
    }
}

/// (`--leaf-fall`) The resident tiles' trees nearest the eye (within `FALL_REACH_M`, at most
/// eo-render `FALL_TREES`), nearest first, at the day's rates.
fn fall_trees(slots: &HashMap<Key, Slot>, eye: Vec3, day: f64) -> Vec<eo_render::props::FallTree> {
    let (cx, cz) = eo_street::tile_key(eye.x as f64, eye.z as f64);
    let mut near: Vec<(f32, eo_render::props::FallTree)> = vec![];
    for tz in cz - 1..=cz + 1 {
        for tx in cx - 1..=cx + 1 {
            if let Some(Slot::Resident { fall, .. }) = slots.get(&(tx, tz)) {
                for t in fall.iter() {
                    let d2 = (t.pos[0] - eye.x).powi(2) + (t.pos[2] - eye.z).powi(2) + (t.pos[1] + 0.6 * t.height - eye.y).powi(2);
                    if d2 < FALL_REACH_M * FALL_REACH_M {
                        near.push((d2, *t));
                    }
                }
            }
        }
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(eo_render::props::FALL_TREES);
    near.into_iter().map(|(_, mut t)| {
        t.rate *= fall_season(t.kind as usize, day);
        t
    }).collect()
}

/// (`--tree-impostors`) A tile's far records (`TilePack::far`): each tree prop the tile draws (a
/// list tree by its index, `trees`; a park or measured tree by its place), each list tree whose
/// fate it settles that it does not draw (refused, or cleared away) hidden; the palms left to
/// their cards.
fn far_patches(facts: &LibFacts, props: &[eo_props::Prop], trees: &[(u32, Option<[f64; 2]>)], rows: &surveyed::Rows) -> Vec<(eo_render::hlod_trees::PatchKey, eo_render::hlod_trees::FarTree)> {
    use eo_render::hlod_trees::{FarTree, PatchKey};
    if facts.ti.is_none() {
        return vec![];
    }
    let bits = |x: f64, z: f64| (x.to_bits(), z.to_bits());
    let placed: HashMap<(u64, u64), u32> = trees.iter().filter_map(|&(id, at)| at.map(|a| (bits(a[0], a[1]), id))).collect();
    let palms: HashSet<(u64, u64)> = props.iter().filter(|p| p.model == Model::Palm).map(|p| bits(p.pos[0], p.pos[2])).collect();
    let mut drawn = HashSet::new();
    let mut out = vec![];
    for p in props.iter().filter(|p| p.model == Model::Tree) {
        let k = bits(p.pos[0], p.pos[2]);
        let (key, tint) = match placed.get(&k) {
            Some(&id) => (PatchKey::Street(id), eo_render::hlod_trees::street_tree_tint(id as usize, false).0),
            None => (PatchKey::at(p.pos[0] as f32, p.pos[2] as f32), eo_render::hlod_trees::street_tree_tint(eo_props::arbor::instance_hash(p.pos[0], p.pos[2]) as usize, false).0),
        };
        if let Some(t) = far_impostor(facts, p, tint, surveyed::row(rows, p)) {
            drawn.insert(k);
            out.push((key, t));
        }
    }
    for &(id, at) in trees {
        // (`--grown-palms`) a corridor palm is resident and drawn at any distance: no card
        let gone = facts.grown_palms.as_ref().is_some_and(|g| g.stands(id))
            || match at {
                None => true,
                Some(a) => !drawn.contains(&bits(a[0], a[1])) && !palms.contains(&bits(a[0], a[1])),
            };
        if gone {
            out.push((PatchKey::Street(id), FarTree::hidden([0.0; 3])));
        }
    }
    out
}

#[derive(Clone)]
/// (`--arbor`) the sizes a placed street tree's arbor model is scaled by: the street form's
/// (the size the walk placed it at) over the arbor form's.
struct ArborFacts {
    /// By slot: near form's leaf width, height (m).
    arbor: Vec<[f32; 2]>,
    /// By street variant: near form's leaf width, height (m).
    street: Vec<[f32; 2]>,
    /// (`--arbor-fit`) The tagged variant (which the walk picked by the drawn height) stretched
    /// from the height it stands for, every axis inside `FIT_RANGE`, and the drawn size taken
    /// from it (`drawn_dims`).
    fit: bool,
}

impl ArborFacts {
    fn new(ez: &eo_props::eztree::EzLibrary, arbor: &eo_props::arbor::ArborLibrary, species: usize) -> Self {
        let mode = eo_props::eztree::StreetTreeMode::default();
        let leaf_width = |m: &eo_props::eztree::EzMesh| {
            let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
            for (q, &p) in m.positions.iter().zip(&m.part) {
                if p != 0 {
                    lo = [lo[0].min(q[0]), lo[1].min(q[2])];
                    hi = [hi[0].max(q[0]), hi[1].max(q[2])];
                }
            }
            if lo[0] > hi[0] { 0.0 } else { 0.5 * ((hi[0] - lo[0]) + (hi[1] - lo[1])) }
        };
        let height = |m: &eo_props::eztree::EzMesh| m.positions.iter().map(|q| q[1]).fold(0.0f32, f32::max);
        let street = (0..species)
            .map(|v| ez.street_tree(v, false, false, mode).map(|f| [leaf_width(&f.mesh), height(&f.mesh)]).unwrap_or([0.0; 2]))
            .collect();
        let arbor = arbor.forms.iter().map(|f| [f[0].crown_width_m as f32, f[0].height_m as f32]).collect();
        ArborFacts { arbor, street, fit: eo_props::arbor::flags().arbor_fit }
    }

    /// A placed street tree's arbor model, scale and tint jitter (`variant` its tagged variant,
    /// `scale` the street form's instance scale, `pos` its foot), or None (untagged, or a size
    /// missing): `eo_props::arbor::fit::place` (the tagged slot; the street form's drawn size, then
    /// the tree's own from its position; with `--arbor-fit` stretched from the height the variant
    /// stands for, every axis held inside `FIT_RANGE`).
    fn place(&self, variant: u16, scale: [f32; 3], pos: [f64; 3]) -> Option<(u32, [f32; 3], f32)> {
        let (slot, sc, tint) = eo_props::arbor::fit::place(&self.arbor, &self.street, variant, scale, pos, self.fit)?;
        Some((lib2::arbor_models::ARBOR_BASE + slot as u32, sc, tint))
    }

    /// (`--arbor-fit`) The height and half crown (m) a placed arbor tree draws at: its slot's grown
    /// form's times `place`'s scale (across, the mean of its two axes). None without the fit (the
    /// tree then draws at the street form's size, `LibFacts::tree_dims` times its scale, as the
    /// falling leaves and the canopy map take it) or untagged.
    fn drawn_dims(&self, p: &eo_props::Prop) -> Option<[f32; 2]> {
        if !self.fit {
            return None;
        }
        let (slot, sc, _) = eo_props::arbor::fit::place(&self.arbor, &self.street, p.variant, p.scale, p.pos, true)?;
        let [width, height] = *self.arbor.get(slot)?;
        Some([height * sc[1], 0.25 * width * (sc[0] + sc[2])])
    }
}

#[derive(Clone)]
enum LiveRef {
    Dark,
    Vehicle { j: Arc<SignalJunction>, axis: usize },
    Pedestrian { j: Arc<SignalJunction>, crossed: Option<usize>, length: f64 },
}

struct GroundedParkedCar {
    car: ParkedCar,
    y: f32,
    rot: [f32; 4],
}

struct TilePack {
    key: Key,
    /// 0 a props tile, else the vegetation ring (`RING_FINE`, `RING_MID`) the cell is of.
    ring: u8,
    instances: Vec<GpuPropInstance>,
    /// Index into `instances` and its live source.
    lives: Vec<(u32, LiveRef)>,
    parked: Vec<GroundedParkedCar>,
    counts: HashMap<Model, usize>,
    ms: f64,
    /// the overhead's wire segments and the district lights' luminaires.
    wires: Vec<GpuWireSeg>,
    lights: Vec<GpuLampLight>,
    overhead_ms: f64,
    extra_counts: HashMap<&'static str, usize>,
    /// (`--tree-impostors`) the far trees this tile settles (`far_patches`).
    far: Vec<(eo_render::hlod_trees::PatchKey, eo_render::hlod_trees::FarTree)>,
    /// (`--leaf-fall`) the tile's trees the leaves fall from (`fall_tree`); none without.
    fall: Vec<eo_render::props::FallTree>,
}

impl TilePack {
    fn demand(&self) -> [usize; 3] {
        [self.instances.len(), self.wires.len(), self.lights.len()]
    }
}

/// Planned packs an arena had no room for. They keep their place (`Slot::Requested`) and their
/// plan, and are tried again when an arena's use has changed: asked for anew, each would be
/// planned again every frame and fail every frame.
#[derive(Default)]
struct Held {
    packs: Vec<(TilePack, (u32, u32))>,
    /// What the arenas (instances, wires, lights) had in use when the last pack found no room.
    used: [u32; 3],
    /// Freeing ranges can change first-fit even if the total use is unchanged.
    freed: bool,
    /// Said once a run.
    said: bool,
}

impl Held {
    /// Keep a pack that found no room; the line for the log, the first time.
    fn hold(&mut self, pack: TilePack, stamp: (u32, u32), used: [u32; 3], arena: &str) -> Option<String> {
        // (a cell given up and asked for again: its newer plan)
        self.packs.retain(|(p, _)| (p.ring, p.key) != (pack.ring, pack.key));
        self.packs.push((pack, stamp));
        self.used = used;
        (!std::mem::replace(&mut self.said, true)).then(|| format!("props: {arena} arena full, tiles wait for room"))
    }

    fn cancel(&mut self, ring: u8, gone: &HashSet<Key>) {
        self.packs.retain(|(p, _)| p.ring != ring || !gone.contains(&p.key));
    }

    /// Admit retries only on change and when every arena has enough aggregate
    /// space. An oversized pack stays visible as a blocker until it is retired.
    fn again(&mut self, used: [u32; 3]) -> Vec<(TilePack, (u32, u32))> {
        if !std::mem::take(&mut self.freed) && used == self.used {
            return vec![];
        }
        self.used = used;
        let capacity = [INSTANCE_CAPACITY, WIRE_CAPACITY, LIGHT_CAPACITY];
        let mut retry = vec![];
        for entry in std::mem::take(&mut self.packs) {
            let need = entry.0.demand();
            if (0..3).all(|i| need[i] <= capacity[i].saturating_sub(used[i]) as usize) {
                retry.push(entry);
            } else {
                self.packs.push(entry);
            }
        }
        retry
    }

    fn blockers(&self, arenas: [&eo_render::kit::RangeAlloc; 3]) -> String {
        let mut rows = vec![];
        for (pack, _) in self.packs.iter().take(4) {
            for ((name, need), arena) in ["instances", "wires", "lights"].into_iter().zip(pack.demand()).zip(arenas) {
                let cause = if need > arena.capacity as usize {
                    "oversized"
                } else if need > (arena.capacity - arena.used) as usize {
                    "full"
                } else if arena.first_fit(need as u32).is_none() {
                    "fragmented"
                } else {
                    continue;
                };
                rows.push(format!("ring {} {:?} {name} {cause}: need {need}, used {}/{}", pack.ring, pack.key, arena.used, arena.capacity));
            }
        }
        rows.join(", ")
    }
}

type RtFigOwner = (u32, eo_render::rt_scene::RtPropInstance);

/// The site's close tile owns this address. Removing the tile (including cancellation)
/// drops the candidate before its range can be recycled. Other props keep their usual
/// early admission to the RT scene.
struct RtFigUpload {
    tag: u64,
    owner: Option<RtFigOwner>,
    ready: bool,
}

impl RtFigUpload {
    fn live(&mut self, uploads: &UploadQueue, eye: Vec3) -> Option<RtFigOwner> {
        let owner = self.owner?;
        self.ready = self.ready || !uploads.pending_tag(self.tag);
        let r = eo_render::rt_scene::RT_PROP_RADIUS_M;
        (self.ready && Vec3::from(owner.1.pos).distance_squared(eye) <= r * r).then_some(owner)
    }
}

/// Only a submitted tile exposes ordinary PropInstances to the wind pass.
/// Dropping a resident slot drops both the pending tag and its arena addresses.
struct WindUpload {
    pending: Option<u64>,
    slots: Vec<u32>,
}

impl WindUpload {
    fn snapshot(uploads: &UploadQueue, tags: &mut HashSet<u64>) {
        tags.clear();
        tags.extend(uploads.pending_tags().filter(|tag| tag & TAG_PROPS != 0));
    }

    fn settle(&mut self, tags: &HashSet<u64>) -> bool {
        if self.pending.is_some_and(|tag| !tags.contains(&tag)) {
            self.pending = None;
            return true;
        }
        false
    }

    fn slot(&self, i: usize) -> u32 {
        if self.pending.is_some() { u32::MAX } else { self.slots[i] }
    }
}

fn tile_rt_instances(
    instances: &[GpuPropInstance],
    key: Key,
    ring: u8,
    at: u32,
    posed_fig: Option<u32>,
) -> (Vec<eo_render::rt_scene::RtPropInstance>, Option<Box<RtFigUpload>>) {
    tile_rt_sources(instances, key, ring, at, posed_fig, None)
}

fn tile_rt_sources(
    instances: &[GpuPropInstance],
    key: Key,
    ring: u8,
    at: u32,
    posed_fig: Option<u32>,
    mut slots: Option<&mut Vec<u32>>,
) -> (Vec<eo_render::rt_scene::RtPropInstance>, Option<Box<RtFigUpload>>) {
    let mut fig: Option<Box<RtFigUpload>> = None;
    let props = instances
        .iter()
        .enumerate() // actual PropInstances address before the RT filter
        .filter_map(|(i, p)| {
            let selected = Some(p.model) == posed_fig;
            // (with --rt-shadows also the park crowns the traced shadow takes whole, rt_leaf.rs)
            if !selected && !eo_render::rt_leaf::is_traced_instance(p.model) {
                return None;
            }
            let tree = eo_render::props_lib::is_rt_tree_model(p.model);
            let color = if tree {
                // Subtle per-tree foliage value/hue variance so rows of street trees
                // read organically in glass reflections.
                let h = ((p.pos[0] * 12.9898 + p.pos[2] * 78.233).sin() * 43758.5453).fract().abs();
                let v = 0.88 + 0.24 * h;
                [v * (0.96 + 0.08 * h), v * (1.02 - 0.04 * h), v * (0.92 + 0.08 * (1.0 - h))]
            } else {
                [1.0, 1.0, 1.0]
            };
            // Tree and surveyed proxies can have independent local deformation.
            let orientation = if selected || tree { RtPropOrientation::YawOnly } else { RtPropOrientation::Rigid };
            let instance = eo_render::rt_scene::RtPropInstance { pos: p.pos, yaw: p.yaw, scale: p.scale, model: p.model, variant: p.variant, color, orientation };
            if !selected {
                if let Some(out) = slots.as_mut() {
                    // Only a card twin can use an arena address. Other props retain
                    // the normal RT motion tolerances even when wind is enabled.
                    out.push(if tree { at + i as u32 } else { u32::MAX });
                }
                return Some(instance);
            }
            // The posed model is exclusive to one surveyed close instance. Never
            // trace a fine/mid ring copy, ambiguous placement, or a queued upload.
            if ring == 0 {
                if let Some(other) = &mut fig {
                    other.owner = None;
                } else {
                    fig = Some(Box::new(RtFigUpload {
                        tag: TAG_PROPS | tag_of(key),
                        owner: Some((at + i as u32, instance)),
                        ready: false,
                    }));
                }
            }
            None
        })
        .collect();
    (props, fig)
}

/// A tile's bulk upload can stop on any word, even inside the tree's record.
/// Publish the complete instance with the tag that releases its ray owner.
/// Both upload paths apply finish writes after all bulk copies, and drop them
/// on cancellation. Other props keep their original offsets and upload order.
fn queue_prop_instances(
    instances: &[GpuPropInstance],
    at: u32,
    selected: Option<&RtFigUpload>,
    writes: &mut Vec<Write>,
    finish: &mut Vec<Write>,
) {
    if instances.is_empty() {
        return;
    }
    const STRIDE: usize = size_of::<GpuPropInstance>();
    let mut bytes: Vec<u8> = bytemuck::cast_slice(instances).to_vec();
    if let Some((slot, _)) = selected.and_then(|fig| fig.owner) {
        let offset = (slot - at) as usize * STRIDE;
        let record = &mut bytes[offset..offset + STRIDE];
        finish.push(Write {
            target: Target::PropInstances,
            offset: u64::from(slot) * STRIDE as u64,
            data: Data::Bytes(record.to_vec()),
        });
        record.copy_from_slice(bytemuck::bytes_of(&EMPTY));
    }
    writes.push(Write { target: Target::PropInstances, offset: u64::from(at) * STRIDE as u64, data: Data::Bytes(bytes) });
}

/// The face identifiers come from the sign atlas used by the renderer.
/// Keep these short enough to read at the sign without opening a menu.
fn sign_text(face: &str) -> Option<&'static str> {
    Some(match face {
        "towAway" => "Tow-away · No stopping Mon–Fri 4–6 pm",
        "noParking" => "No parking at any time",
        "streetCleaning" => "No parking · 1st & 3rd Tue 8–10 am · Street cleaning",
        "timeParking" => "1 hour parking · Mon–Sat 7 am–6 pm",
        "permitParking" => "2 hours · Mon–Fri 8 am–6 pm · Area permits exempt",
        "doNotEnter" => "Do not enter",
        "oneWayLeft" => "One way · Left",
        "oneWayRight" => "One way · Right",
        "stop" => "Stop",
        "allWay" => "All-way stop",
        "noLeftTurn" => "No left turn",
        "noRightTurn" => "No right turn",
        _ => return None,
    })
}

struct ReadableSign {
    part: u32,
    id: crate::interaction::Sign,
    yaw: f32,
}

impl ReadableSign {
    fn from_instance(part: u32, p: &GpuPropInstance, faces: &[String]) -> Option<Self> {
        if p.model != Model::SignPlate as u32
            && !(lib2::SIGN_MODEL_BASE..lib2::SIGNAL_POLE_BASE).contains(&p.model)
        { return None; }
        let text = sign_text(faces.get(p.variant as usize)?)?;
        Some(Self { part, id: crate::interaction::Sign { at: p.pos.map(f32::to_bits), text }, yaw: p.yaw })
    }

    fn reachable(&self, feet: glam::DVec3) -> Option<glam::DVec3> {
        let at = Vec3::from_array(self.id.at.map(f32::from_bits)).as_dvec3();
        let d = feet + glam::DVec3::Y * 1.5 - at;
        let (sin, cos) = f64::from(self.yaw).sin_cos();
        (d.x * sin + d.z * cos > 0.0 && d.x.hypot(d.z) <= 1.95 && d.y.abs() <= 2.0).then_some(at)
    }
}

#[test]
fn interaction_read_sign_requires_a_known_face_in_reach() {
    let sign = ReadableSign {
        part: 0,
        id: crate::interaction::Sign {
            at: [0., 2.5, 0.].map(f32::to_bits),
            text: sign_text("towAway").unwrap(),
        },
        yaw: 0.,
    };
    assert!(sign_text("unprinted").is_none());
    assert!(sign.reachable(glam::DVec3::Z).is_some());
    assert!(sign.reachable(-glam::DVec3::Z).is_none());
    assert!(sign.reachable(glam::DVec3::Z * 2.).is_none());
    assert!(sign.reachable(glam::DVec3::Z + glam::DVec3::Y * 4.).is_none());
}

impl PropsRuntime {
    pub fn offer_signs(&self, feet: glam::DVec3, focus: &mut crate::interaction::Focus) {
        use crate::interaction::{Hint, Target};
        let (x, z) = eo_street::tile_key(feet.x, feet.z);
        for i in x - 1..=x + 1 {
            for j in z - 1..=z + 1 {
                let Some(Slot::Resident { signs, .. }) = self.slots.get(&(i, j)) else { continue };
                for sign in signs {
                    if let Some(at) = sign.reachable(feet) && !self.loose.detached((i, j), sign.part) {
                        focus.offer(Target::Sign(sign.id), at, Hint::Discover, || "Read sign".into());
                    }
                }
            }
        }
    }
}

enum Slot {
    Requested,
    Resident {
        at: u32,
        n: u32,
        lamps: Vec<u32>,
        parked: Arc<Vec<GroundedParkedCar>>,
        signs: Vec<ReadableSign>,
        counts: HashMap<Model, usize>,
        // wire and light ranges, extra counts.
        wire_at: u32,
        wire_n: u32,
        light_at: u32,
        light_n: u32,
        extra: HashMap<&'static str, usize>,
        bounds: Option<eo_render::props::PropRegion>,
        wire_bounds: Option<eo_render::props::PropRegion>,
        /// (`--rt-reflect`, `--glass-rt`, `--rt-gi`, `--rt-shadows`) nearby trees & major street props cached for `RtScene::sync_props`.
        rt_props: Vec<eo_render::rt_scene::RtPropInstance>,
        rt_fig: Option<Box<RtFigUpload>>,
        wind: Option<Box<WindUpload>>,
        /// (`--leaf-fall`) the tile's trees the leaves fall from.
        fall: Arc<Vec<eo_render::props::FallTree>>,
    },
}

#[derive(Clone, Debug, Default)]
pub struct PropsStats {
    fleet: crate::boats::FleetModels,
    pub(crate) plant_models: vegetation::observed::Models,
    pub tiles_planned: usize,
    pub plan_ms_total: f64,
    pub plan_ms_max: f64,
    pub peak_slots: u32,
    pub lamp_channels: usize,
    pub parked_submitted: usize,
    pub bytes_queued: u64,
    pub ready_ms: Option<f64>,
    pub pump_ms_max: f64,
    pub overhead_ms_total: f64,
    pub overhead_ms_max: f64,
    pub peak_wire_slots: u32,
    pub peak_light_slots: u32,
}

struct Loaded {
    world: Arc<PropsWorld>,
    lib: PropLibrary,
    source: Arc<eo_sim::native::NativeSource>,
    facts: LibFacts,
    wire_look: eo_render::props::WireLook,
    boats: Vec<GpuPropInstance>,
    /// The measured rear-yard fences (`--yard-detail`, yards.rs; none without it).
    fences: Vec<GpuPropInstance>,
    /// (`--tree-impostors`) the impostor set's bake and the far trees' estimates, on their threads.
    ti: Option<TiLoad>,
}

/// (`--tree-impostors`) The impostors on their way to the far trees (`PropsRuntime::pump_impostors`).
struct TiLoad {
    set_rx: Receiver<Result<eo_render::impostor_bake::ImpostorSet, String>>,
    /// Each form's props bounding sphere (`ImpostorInfo::fade`).
    fades: Vec<[f32; 4]>,
    estimate_rx: Receiver<Vec<(eo_render::hlod_trees::PatchKey, eo_render::hlod_trees::FarTree)>>,
    supplied: bool,
    estimated: bool,
    /// The set is drawn (its layers all written), or will never be.
    drawn: bool,
    /// The far trees a tile settled before the estimates came (they keep the tile's).
    exact: HashSet<eo_render::hlod_trees::PatchKey>,
    /// The project's cache (None: off).
    cache: Option<std::path::PathBuf>,
}

/// A thing a worker builds only once it is first needed.
struct OnDemand<T> {
    /// Some until asked; dropped unasked, the worker ends.
    ask: Option<std::sync::mpsc::Sender<()>>,
    built: Receiver<T>,
}

impl<T> OnDemand<T> {
    /// With the worker's ends: it waits for the ask, then sends what it built.
    fn new() -> (Self, Receiver<()>, std::sync::mpsc::Sender<T>) {
        let (ask, asked) = std::sync::mpsc::channel();
        let (send, built) = std::sync::mpsc::channel();
        (Self { ask: Some(ask), built }, asked, send)
    }

    /// Once a frame. The outer Some is the end: what was built, or None if the worker could not.
    fn poll(&mut self, needed: bool) -> Option<Option<T>> {
        if needed && let Some(ask) = self.ask.take() {
            let _ = ask.send(());
        }
        if self.ask.is_some() {
            return None;
        }
        match self.built.try_recv() {
            Ok(built) => Some(Some(built)),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(None),
        }
    }

    fn building(&self) -> bool {
        self.ask.is_none()
    }
}

#[test]
fn planet_trees_instances_are_built_only_once_a_cut_has_trees() {
    let (mut plants, asked, send) = OnDemand::<u32>::new();
    assert_eq!(plants.poll(false), None);
    assert!(asked.try_recv().is_err() && !plants.building(), "nothing is asked of the worker");
    assert_eq!(plants.poll(true), None);
    assert!(asked.try_recv().is_ok() && plants.building());
    send.send(7).unwrap();
    assert_eq!(plants.poll(false), Some(Some(7)));
    drop(send);
    assert_eq!(plants.poll(false), Some(None));
}

pub struct PropsRuntime {
    pub on: bool,
    /// (`--planet-trees`) the regional view's instances, after the city's.
    planet_plants: Option<OnDemand<eo_render::planet::PlantLibrary>>,
    rx: Option<Receiver<Result<Loaded, String>>>,
    #[allow(clippy::type_complexity)]
    gpu_rx: Option<Receiver<Result<(eo_render::props::PropsGpu, Arc<PropsWorld>, Arc<eo_sim::native::NativeSource>, LibFacts, vegetation::observed::Models), String>>>,
    p2: Props2Args,
    fig_bricks: bool,
    wire_alloc: eo_render::kit::RangeAlloc,
    light_alloc: eo_render::kit::RangeAlloc,
    light_count_written: Option<u32>,
    /// (`--lamp-kinds`) the light ranges, by their first slot, that hold a tunnel bore's lamp.
    bore_lights: std::collections::BTreeSet<u32>,
    /// (`--leaf-fall`) the trees last listed to the falling leaves (`fall_trees`).
    fall_written: Vec<eo_render::props::FallTree>,
    world: Option<Arc<PropsWorld>>,
    source: Option<Arc<eo_sim::native::NativeSource>>,
    pending: Arc<Mutex<Vec<Key>>>,
    outbox: eo_render::hitch::Outbox<Key>,
    /// the vegetation's rings: [fine (grass cells near the eye), mid (hill rock past the props tiles)].
    rings: [VegRing; 2],
    veg: Option<Arc<vegetation::VegGround>>,
    camera: Arc<Mutex<Vec3>>,
    /// the widened view the tile workers order by (tiles stay radial).
    view: Arc<Mutex<Option<eo_render::view_detail::ViewCone>>>,
    /// the cooked tiles, each with the vegetation epoch it was cooked on (`veg_epoch`).
    tiles_rx: Option<Receiver<(TilePack, (u32, u32))>>,
    held: Held,
    /// the vegetation epoch the resident fine cells were cooked on.
    veg_epoch: u32,
    /// The planted areas' revision the resident fine cells are up to date with.
    areas_seen: u32,
    stop: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    threads: Vec<std::thread::JoinHandle<()>>,
    slots: HashMap<Key, Slot>,
    alloc: eo_render::kit::RangeAlloc,
    plants: Option<Arc<Vec<eo_render::veg_family::catalog::PlantModel>>>,
    placed: placed::Placed,
    lamp_free: Vec<u32>,
    lamp_next: u32,
    lamp_src: HashMap<u32, LiveRef>,
    /// (`--signal-spill`) a vehicle signal head's channel: its instance's position, yaw and scale.
    lamp_heads: HashMap<u32, ([f32; 3], f32, [f32; 3])>,
    lamp_words: Vec<u32>,
    last_lamp_words: Vec<u32>,
    tiles_dirty: bool,
    evicting: bool,
    empty_instances: Vec<GpuPropInstance>,
    empty_wires: Vec<GpuWireSeg>,
    empty_lights: Vec<GpuLampLight>,
    wanted_scratch: HashSet<Key>,
    vehicle_rings: Vec<(f64, usize)>,
    parked_cam: Option<Vec3>,
    parked_dirty: bool,
    /// (`--npc-life`) The legal kerb stalls residents' cars hold: the parked cars
    /// planned in them are left out, so live and static cars never overlap. Empty without it.
    occupied_stalls: HashSet<u64>,
    /// Where the player's cars were put (corners in plan): no parked car stands there.
    stand_down: Vec<[[f64; 2]; 4]>,
    /// Slots emptied by the player, retained across tile eviction and camera cuts.
    taken_parked: HashSet<u64>,
    /// (`--gas-station`) Grounded fueling/charging station vehicles (empty unless `--gas-station`).
    gas_station_cars: Vec<GroundedParkedCar>,
    pub parked: Vec<eo_agents::GpuAgent>,
    pub stats: PropsStats,
    pub errors: Vec<String>,
    started: Instant,
    clock: f64,
    /// (`--tree-impostors`) the impostors on their way, and the tiles' far trees waiting for
    /// the estimates (which they replace) to be written.
    ti: Option<TiLoad>,
    ti_waiting: Vec<(eo_render::hlod_trees::PatchKey, eo_render::hlod_trees::FarTree)>,
    /// The moored boats waiting for the props renderer, then their block of the arena (at, n).
    boats_pending: Vec<GpuPropInstance>,
    boat_block: (u32, u32),
    boat_block_ready: bool,
    boat_bounds: Option<eo_render::props::PropRegion>,
    /// The boats' poses each frame (boats.rs; None with `--no-boat-motion` or no fleet: at rest).
    boat_motion: Option<crate::boats::BoatMotion>,
    /// Mounted lights in tiles without an ordinary street. A tunnel uses its
    /// plan distance. A sea crossing uses the height of its deck and lamps.
    structure_light_heights: HashMap<Key, [f32; 2]>,
    /// The measured rear-yard fences' block of the arena (`--yard-detail`, yards.rs).
    yards: crate::yards::FenceBlock,
    yards_bounds: Option<eo_render::props::PropRegion>,
    /// (`--rt-reflect`, `--glass-rt`, `--rt-gi`, `--rt-shadows`) dynamic prop RT sync state.
    rt_props_dirty: bool,
    rt_last_eye: Option<Vec3>,
    rt_last_fig: Option<RtFigOwner>,
    rt_scratch: Vec<eo_render::rt_scene::RtPropInstance>,
    rt_wind_slots: Vec<u32>,
    rt_wind_tags: HashSet<u64>,
    /// Moored boats (`boat_block`) and rear-yard fences/items (`yards.block`) cached for `RtScene::sync_props`.
    rt_boats: Vec<eo_render::rt_scene::RtPropInstance>,
    rt_yards: Vec<eo_render::rt_scene::RtPropInstance>,
    /// (`--breakaway-props`) the props that have come loose, as they are drawn.
    loose: LooseProps,
    moving: loose::MovingSources,
}

/// (`--breakaway-props`) Set before the world and the renderer are made: the physics' switch and
/// the shaders' together.
pub(crate) fn set_breakaway(on: bool) {
    eo_player::breakaway::set_breakaway_props(on);
    eo_render::props::set_loose_props(on);
}

/// (`--breakaway-props`) A prop that has come loose: what `follow_breakaway` reads of it.
struct LoosePose {
    id: u32,
    key: Key,
    index: u32,
    home: glam::DVec3,
    home_yaw: f64,
    at: glam::DVec3,
    turn: glam::DQuat,
}

/// One of its instances: its place in the tile's block, and as it was cooked there and in the
/// traced scene's list (`Slot::Resident::rt_props`).
struct LoosePart {
    slot: u32,
    cooked: GpuPropInstance,
    traced: Option<(usize, eo_render::rt_scene::RtPropInstance)>,
}

/// One as it is drawn, in its tile's block of the arena.
struct LooseDrawn {
    id: u32,
    key: Key,
    index: u32,
    at: u32,
    parts: Vec<LoosePart>,
    pose: Option<(glam::DVec3, glam::DQuat)>,
}

/// (`--breakaway-props`) The drawn props that have come loose. Each keeps its own instances in
/// its tile's block, and only their poses change.
#[derive(Default)]
struct LooseProps(Vec<LooseDrawn>);

/// `GpuPropInstance::lamp` of a loose prop: its `pad` is then its roll and pitch, packed as a
/// boat's (props_types.wgsl `pr_loose`). "LOOS"; no lamp channel or tint is this.
const LOOSE_LAMP: u32 = 0x4c4f_4f53;
/// Yaw-only proxies still leave the traced scene beyond 10 degrees of tilt.
/// Keep the excluded row out of reach at any playable elevation.
const RT_UPRIGHT: f64 = 0.985;
const RT_GONE_Y: f32 = f32::MIN;

/// `g`, cooked on a prop that stood at `home`, now that the prop is at `l`'s pose.
fn loose_instance(g: &GpuPropInstance, l: &LoosePose) -> GpuPropInstance {
    let stood = glam::DQuat::from_rotation_y(l.home_yaw);
    let moved = l.turn * stood.inverse();
    let pos = l.at + moved * (glam::DVec3::from(g.pos.map(f64::from)) - l.home);
    let turn = (moved * glam::DQuat::from_rotation_y(f64::from(g.yaw))).normalize();
    let (yaw, pitch, roll) = turn.to_euler(glam::EulerRot::YXZ);
    let pos = pos.to_array().map(|v| v as f32);
    GpuPropInstance { pos, yaw: yaw as f32, lamp: LOOSE_LAMP, pad: eo_props::boats::afloat_word(roll, pitch), ..*g }
}

impl LooseDrawn {
    /// A turn in place can change the reflection without moving the pivot.
    /// Publish every part of a moved rigid body together. The yaw-only
    /// fallback keeps its ordinary motion thresholds.
    fn update_trace(
        &self,
        rows: &mut [eo_render::rt_scene::RtPropInstance],
        writes: &[(u32, GpuPropInstance)],
        upright: bool,
    ) -> bool {
        let poses = || {
            self.parts.iter().zip(writes).filter_map(move |(part, (_, now))| {
                let (index, mut next) = part.traced?;
                if next.orientation == RtPropOrientation::YawOnly && !upright {
                    next.pos[1] = RT_GONE_Y;
                } else {
                    next.pos = now.pos;
                    next.yaw = now.yaw;
                    if next.orientation == RtPropOrientation::Rigid {
                        next.orientation = RtPropOrientation::Loose(now.pad);
                    }
                }
                Some((index, next))
            })
        };
        let changed = poses().any(|(index, next)| {
            eo_render::rt_scene::props_changed(std::slice::from_ref(&rows[index]), std::slice::from_ref(&next))
        });
        if changed {
            for (index, next) in poses() {
                rows[index] = next;
            }
        }
        changed
    }
}

impl LooseProps {
    /// The instances to write (arena slot, instance) for `loose` to be drawn where it is, and
    /// what stands again to be drawn as cooked. `parts` gives a prop's instances in its tile,
    /// `pending` whether the tile's own upload is still on its way. Returns whether the traced
    /// scene's copies changed.
    fn follow(
        &mut self,
        slots: &mut HashMap<Key, Slot>,
        loose: &[LoosePose],
        parts: impl Fn(Key, u32) -> Option<Vec<(u32, GpuPropInstance)>>,
        pending: impl Fn(Key) -> bool,
        writes: &mut Vec<(u32, GpuPropInstance)>,
    ) -> bool {
        let mut retraced = false;
        self.0.retain(|d| {
            // a tile that went took the pose with it; it comes back as cooked
            let Some(Slot::Resident { at, rt_props, .. }) = slots.get_mut(&d.key) else { return false };
            if *at != d.at {
                return false;
            }
            let still = loose.iter().any(|l| d.matches(l));
            for p in d.parts.iter().filter(|_| !still) {
                writes.push((*at + p.slot, p.cooked));
                if let Some((k, cooked)) = p.traced {
                    rt_props[k] = cooked;
                    retraced = true;
                }
            }
            still
        });
        for l in loose {
            let Some(Slot::Resident { at, n, bounds, rt_props, .. }) = slots.get_mut(&l.key) else { continue };
            let known = self.0.iter().position(|d| d.matches(l)).or_else(|| {
                let parts = if pending(l.key) { None } else { parts(l.key, l.index) }?;
                // (a source other than the props has its own numbers: the place says whose this is)
                if !l.owns(&parts) || parts.iter().any(|(i, _)| i >= n || at.checked_add(*i).is_none())
                    || self.0.iter().any(|d| d.key == l.key && d.parts.iter().any(|p| parts.iter().any(|(i, _)| *i == p.slot))) {
                    return None;
                }
                let traced = |g: &GpuPropInstance| loose::trace_source(rt_props, g);
                let parts = parts.into_iter().map(|(slot, cooked)| LoosePart { slot, cooked, traced: traced(&cooked) }).collect();
                self.0.push(LooseDrawn { id: l.id, key: l.key, index: l.index, at: *at, parts, pose: None });
                Some(self.0.len() - 1)
            });
            let Some(d) = known.map(|k| &mut self.0[k]) else { continue };
            if d.pose == Some((l.at, l.turn)) {
                continue;
            }
            d.pose = Some((l.at, l.turn));
            let start = writes.len();
            for p in &d.parts {
                let now = loose_instance(&p.cooked, l);
                writes.push((*at + p.slot, now));
                // the tile is culled by the box of its instances
                if let (Some(b), Some(here)) = (bounds.as_mut(), eo_render::props::PropRegion::from_instances(&[now])) {
                    *b = b.union(here);
                }
            }
            // The parts' original rotations are yaw only, so they share the body's up vector.
            let upright = (l.turn.normalize() * glam::DVec3::Y).y > RT_UPRIGHT;
            retraced |= d.update_trace(rt_props, &writes[start..], upright);
        }
        retraced
    }
}

/// A parked car's paint as the agent record holds it (red lowest); with
/// `--car-street-mix`, by the counted colours and weathered (eo-agents car_mix.rs).
fn parked_color(c: &ParkedCar) -> u32 {
    let rgb = if eo_agents::car_mix::street_mix() { eo_agents::car_mix::parked(&c.spec, c.stall_id, c.paint) } else { c.paint };
    (rgb >> 16 & 255) | ((rgb >> 8 & 255) << 8) | ((rgb & 255) << 16) | (255 << 24)
}

/// Resolve the actual body shown at a parking spot even in a partial asset checkout.
pub(crate) fn parked_model(lib: &eo_agents::library::Library, spec: &str) -> Option<u32> {
    // (`--newest-cars`) a place that names a car kept off the streets shows the everyday one
    let shown = eo_data::vehicle_profile::street_fleet().is_none_or(|f| f.has(spec));
    shown.then(|| lib.model(spec)).flatten().or_else(|| lib.model("sedan"))
}

impl PropsRuntime {
    pub fn start(world: &crate::World, args: &crate::Args) -> Self {
        let park = world.park.clone();
        let park_trees = args.park_trees;
        let site_vegetation = park_trees || args.park_canopy || args.park_trails;
        let mut rt = PropsRuntime {
            on: args.props,
            rx: None,
            gpu_rx: None,
            planet_plants: None,
            p2: args.props2,
            fig_bricks: fig::requested(args, crate::last_switch),
            wire_alloc: eo_render::kit::RangeAlloc::new(WIRE_CAPACITY),
            light_alloc: eo_render::kit::RangeAlloc::new(LIGHT_CAPACITY),
            light_count_written: None,
            bore_lights: Default::default(),
            fall_written: vec![],
            world: None,
            source: None,
            pending: Arc::new(Mutex::new(vec![])),
            outbox: Default::default(),
            rings: Default::default(),
            veg: None,
            camera: Arc::new(Mutex::new(Vec3::ZERO)),
            view: Arc::new(Mutex::new(None)),
            tiles_rx: None,
            held: Held::default(),
            veg_epoch: veg_epoch(),
            areas_seen: eo_props::ground_plants::areas::revision(),
            stop: Arc::new(AtomicBool::new(false)),
            in_flight: Arc::new(AtomicUsize::new(0)),
            threads: vec![],
            slots: HashMap::new(),
            alloc: eo_render::kit::RangeAlloc::new(INSTANCE_CAPACITY),
            plants: None,
            placed: Default::default(),
            lamp_free: vec![],
            lamp_next: 0,
            lamp_src: HashMap::new(),
            lamp_heads: HashMap::new(),
            lamp_words: vec![],
            last_lamp_words: vec![],
            tiles_dirty: false,
            evicting: false,
            empty_instances: vec![],
            empty_wires: vec![],
            empty_lights: vec![],
            wanted_scratch: HashSet::new(),
            vehicle_rings: vec![],
            parked_cam: None,
            parked_dirty: true,
            occupied_stalls: HashSet::new(),
            stand_down: Vec::new(),
            taken_parked: HashSet::new(),
            gas_station_cars: vec![],
            parked: vec![],
            stats: PropsStats::default(),
            errors: vec![],
            started: Instant::now(),
            clock: 0.0,
            structure_light_heights: HashMap::new(),
            ti: None,
            ti_waiting: vec![],
            boats_pending: vec![],
            boat_block: (0, 0),
            boat_block_ready: false,
            boat_bounds: None,
            boat_motion: None,
            yards: Default::default(),
            yards_bounds: None,
            rt_props_dirty: true,
            rt_last_eye: None,
            rt_last_fig: None,
            rt_scratch: Vec::new(),
            rt_wind_slots: Vec::new(),
            rt_wind_tags: HashSet::new(),
            rt_boats: Vec::new(),
            rt_yards: Vec::new(),
            loose: LooseProps::default(),
            moving: Default::default(),
        };
        if args.props2.fig_assembly && (!args.props || world.street.is_none()) {
            eprintln!("fig assembly skipped, requires street props (check --no-props and --no-streets)");
        }
        if let (Some(f), Some(w)) = (&world.fleet, &world.water) {
            if args.props2.boat_motion() {
                let models = world.fleet_bodies.iter().map(|&b| lib2::BOAT_BASE + b as u32).collect();
                let dry_hulls = args.look.water_features & eo_render::water::FEAT_HULLS != 0;
                rt.boat_motion = Some(crate::boats::BoatMotion::new(f.clone(), models, w.clone(), world.paths.repo_root.clone(), dry_hulls));
            }
        }
        let Some(street) = world.street.as_ref().map(|s| s.world.clone()) else {
            rt.on = false;
            return rt;
        };
        if !rt.on {
            return rt;
        }
        let paths = world.paths.clone();
        let cache = crate::cache_dir(args);
        // the vegetation's ground: the scene's terrain vertices, copied at the load (main.rs `load_world`; the loader builds the rest).
        let veg_switches = eo_landmarks::vegetation::switches();
        let palace_garden = args.landmarks && args.landmarks2 && eo_landmarks::palace::enabled();
        // (the ground plants are planted in the vegetation's fine cells: the grid with them too.)
        let veg_grid = if veg_switches.any() || eo_props::ground_plants::any() { world.terrain_grid.clone() } else { None };
        let veg_water = world.water.clone();
        let veg_farshore = eo_player::world_ground::mountain_collision_enabled().then(|| world.farshore.clone()).flatten();
        let city = world.city.clone(); // the furniture frontage and the service drops read the loaded buildings
        let structures = world.structures.clone(); // the grade-separated roads (`--structures`)
        let supermarket = world.supermarket.as_ref().map(|sm| sm.venue_layout()); // (`--supermarket`)
        let corridor_palms = world.corridor_palms.clone(); // (`--grown-palms`)
        let mut russian_hill_plants: HashMap<Key, Vec<eo_landmarks::russian_hill_detail::CorridorPlant>> = HashMap::new();
        for &p in world.russian_hill_plants.iter() {
            russian_hill_plants.entry(eo_street::tile_key(p.pos[0], p.pos[2])).or_default().push(p);
        }
        let mut fillmore_geary_plants: HashMap<Key, Vec<eo_landmarks::russian_hill_detail::CorridorPlant>> = HashMap::new();
        for &p in world.fillmore_geary_plants.iter() {
            fillmore_geary_plants.entry(eo_street::tile_key(p.pos[0], p.pos[2])).or_default().push(p);
        }
        let mut fillmore_geary_lights: HashMap<Key, Vec<GpuLampLight>> = HashMap::new();
        if eo_landmarks::fillmore_geary_detail::enabled()
            && let Some(lm) = &world.landmarks
        {
            let s_end = eo_data::groundscale::plan(
                eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_S_SURVEYED,
            );
            let n_end = eo_data::groundscale::plan(
                eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_N_SURVEYED,
            );
            let fg_center = [0.5 * (s_end[0] + n_end[0]), 0.5 * (s_end[1] + n_end[1])];
            let sx = s_end[0] - n_end[0];
            let sz = s_end[1] - n_end[1];
            let span = sx.hypot(sz).max(1.0);
            let (vx, vz) = (sx / span, sz / span);
            let inv_gs = 1.0 / eo_data::groundscale::scale().max(1e-6);
            for l in &lm.lights {
                if l.covered_road || crate::fillmore_geary::is_recessed_bridge_downlight(l) {
                    continue; // underpass bore & recessed L3 canopy LEDs ride `GpuShopLight` (zero floating glare orbs!)
                }
                let dx = l.pos[0] - fg_center[0];
                let dz = l.pos[2] - fg_center[1];
                if dx * dx + dz * dz > 175.0 * 175.0 {
                    continue;
                }
                let local_z = (dx * vx + dz * vz) * inv_gs;
                let head_h = (l.pos[1] - l.base[1]).max(1.5);
                let is_median_cobra = head_h >= 5.0 && local_z.abs() <= 4.0;
                let gpu_light = if is_median_cobra {
                    // Geary Blvd median double-arm cobra-head banner streetlamp (L1, H = 9.5 m):
                    // run through the props banner/cobra luminaire path (`source_lift = 0.57 * h`).
                    let mut seed = lamp_seed(l.base);
                    while eo_sky::lamp_units::factor(seed, 1.0) <= 0.0 {
                        seed = (seed.wrapping_add(2) | 1) & !eo_props::boats::AFLOAT_BIT;
                    }
                    GpuLampLight {
                        pos: [l.pos[0] as f32, l.pos[1] as f32, l.pos[2] as f32],
                        range: l.range_m,
                        colour: l.colour_linear,
                        intensity: l.intensity,
                        angle: l.angle,
                        penumbra: l.penumbra,
                        decay: l.decay,
                        source_lift: (head_h * 0.57) as f32,
                        kind: Model::LampBanner as u32,
                        pad: [0, seed, 0],
                    }
                } else {
                    // Recessed Fillmore Bridge canopy LED practicals (L3) & warm 2700K architectural
                    // landmark lights (L5: The Fillmore marquee, red AMC sign, Japantown lanterns,
                    // backlit NextMuni totems, Bay Wheels kiosk).
                    GpuLampLight {
                        pos: [l.pos[0] as f32, l.pos[1] as f32, l.pos[2] as f32],
                        range: l.range_m,
                        colour: l.colour_linear,
                        intensity: l.intensity,
                        angle: l.angle,
                        penumbra: l.penumbra,
                        decay: l.decay,
                        source_lift: 0.0,
                        kind: eo_render::landmarks::LIGHT_KIND_LANDMARK,
                        pad: [0; 3],
                    }
                };
                fillmore_geary_lights
                    .entry(eo_street::tile_key(l.pos[0], l.pos[2]))
                    .or_default()
                    .push(gpu_light);
            }
        }
        let gas_station_exclusions = world
            .gas_station
            .as_ref()
            .map(|gs| {
                if args.site_driveways {
                    gs.prop_exclusion_rings_xz()
                } else {
                    vec![gs.lot_ring_xz()]
                }
            })
            .unwrap_or_default(); // (`--gas-station`)
        if let Some(gs) = world.gas_station.as_ref() {
            let veh_scale = eo_data::groundscale::vehicles();
            rt.gas_station_cars = gs
                .parked_vehicles()
                .into_iter()
                .map(|car| {
                    let (zf, zr, ht) = parked_wheel_footprint(None, veh_scale);
                    let (y, rot) = parked_car_pose(
                        car.pos[0],
                        car.pos[1],
                        car.pos[2],
                        car.yaw,
                        zf,
                        zr,
                        ht,
                        |px, pz, _| Some(gs.slab_y_world(px, pz)),
                    );
                    GroundedParkedCar { car, y: y as f32, rot: rot.to_array() }
                })
                .collect();
        }
        let p2 = args.props2;
        let garden = world.park.is_some() && args.park_conservatory;
        let bank_flowers = world.park.is_some() && args.look.water && args.park_bank_flowers;
        let bedding = garden && args.park_flower_detail;
        let bed_edges = garden && args.park_materials && args.park_bed_edges;
        let cycle_verge = world.park.is_some() && args.park_materials && args.park_margins && args.park_polo_track && args.park_cycle_verge
            || world.park.as_ref().is_some_and(|p| p.upper_wear.is_some());
        let park_birds = world.park.is_some() && args.park_birds;
        let verge_life = args.park_verge_life && world.park.is_some();
        let turf_fibres = (args.park_turf_fibres && cycle_verge) || eo_landmarks::palace::garden();
        let polo_hedge = world.park.is_some() && args.park_polo_hedge;
        let (fleet, fleet_bodies) = (world.fleet.clone(), world.fleet_bodies.clone()); // the moored boats (main.rs)
        let boat_interiors = world.boat_interiors.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-props-load".into())
            .spawn(move || {
                eo_render::hitch::worker_started();
                let r = (|| -> anyhow::Result<Loaded> {
                    let js = Arc::new(eo_props::JsProps::load()?);
                    let ca = eo_data::CaStandards::load(&paths)?;
                    let std = eo_props::Standards::load(&ca)?;
                    let lens = ca.metric_key("signal-lens-size", "circularNewFaces")?;
                    // the ez-tree bake, the sign atlases, the overhead export, the domes (all cached, off this thread's caller).
                    let t_lib = Instant::now();
                    let cache_root = cache.clone().unwrap_or_else(eo_assets::default_cache_dir);
                    let ez = eo_props::eztree::cook_all(Some(&cache_root)).map_err(|e| eprintln!("props2: ez-tree bake failed ({e:#}); card trees drawn")).ok();
                    let signs = eo_props::sign_atlas::Fonts::system()
                        .and_then(|f| eo_props::sign_atlas::load_or_cook(&cache_root, &js, &f, &[], eo_props::sign_atlas::SIGN_FALLBACK_STREETS))
                        .map(|(a, _)| a)
                        .map_err(|e| eprintln!("props2: sign atlases not cooked ({e:#}); plates draw their face colour"))
                        .ok();
                    let overhead_js = eo_props::overhead::OverheadJs::load().map_err(|e| eprintln!("props2: overhead export not read ({e:#})")).ok();
                    let dome = lib2::dome_standards(&ca)?;
                    // the utility poles' lamp arms stand at the residential standard's shaft height (eo-props overhead `dist_wires`)
                    let arm_lamp_m = Some(ca.metric_key("streetlight-sf-residential-pole", "shaftHeight")? as f32);
                    // the moored boats' bodies (`--no-boats`, or no berths: none, and the library as before them).
                    let bodies = (p2.boats && fleet.is_some())
                        .then(|| eo_props::boats::load_bodies(&paths.repo_root).map_err(|e| eprintln!("props: boats not drawn ({e:#})")).ok())
                        .flatten();
                    let boat_models: Vec<_> = boat_interiors.iter().map(|interior| interior.model.clone()).collect();
                    // the SFMTA sign plates' Blender models (`--no-sign-models`: none, the library as before them).
                    let sign_models = p2
                        .sign_models
                        .then(|| eo_props::sign_models::load(&paths.repo_root, &js.signs.faces).map_err(|e| eprintln!("props: sign models not drawn ({e:#}); plates built in code")).ok())
                        .flatten();
                    // (with the signal poles) the arms rise (`--no-arm-rise`): set before any junction is planned.
                    eo_props::signals::set_arm_rise(p2.signal_poles && p2.arm_rise);
                    // (with the rise) only a State route's junctions rise (`--no-arm-rise-routes`).
                    eo_props::signals::set_arm_rise_routes(p2.arm_rise_routes);
                    // (with the poles) level arms as low as they may hang (`--no-arm-lower`); a ramp
                    // makes no State-route junction (`--no-ramp-level`).
                    eo_props::signals::set_arm_lower(p2.signal_poles && p2.arm_lower);
                    eo_props::signals::set_ramp_level(p2.ramp_level);
                    eo_props::signals::set_rise_clearance(p2.signal_poles && p2.rise_clearance);
                    // (with the signal poles) the arms' Street Name signs (`--no-arm-name-signs`):
                    // every legend a junction's arm may carry, drawn into the sign face atlas.
                    let name_atlas = (p2.signal_poles && p2.arm_name_signs && signs.is_some())
                        .then(|| {
                            let legends = eo_props::signals::name_sign_legends(&street);
                            let art = eo_props::sign_atlas::art::SignArt::load_default()?;
                            eo_props::sign_atlas::arm_name_signs(&legends, &art, js.signs.faces.len(), std.overhead_name_cap).map_err(|e| eprintln!("props: arm name signs not drawn ({e:#})")).ok()
                        })
                        .flatten()
                        // (`--no-name-sign-matte` off) their sheeting's own roughness in their colours' alpha
                        .map(|mut n| {
                            if p2.name_sign_matte {
                                for c in &mut n.colours {
                                    c[3] = eo_props::signal_poles::NAME_SIGN_ROUGHNESS;
                                }
                            }
                            n
                        });
                    // the signal poles' Blender models (`--no-signal-poles`: none, the library as before them).
                    let signal_poles = p2
                        .signal_poles
                        .then(|| eo_props::signal_poles::load(&paths.repo_root).map_err(|e| eprintln!("props: signal pole models not drawn ({e:#}); poles and arms built in code")).ok())
                        .flatten();
                    // `--tree-crowns` (main's `roofs_flags`): the trees' window and far forms take a crown core.
                    let tree_crowns = eo_props::eztree::tree_crowns_enabled();
                    // (`--tree-impostors`) the street trees hand over to the far trees' impostors, where those draw
                    let hlod = eo_render::hlod::HlodOptions::from_env();
                    let ti_on = p2.tree_impostors && p2.eztree && ez.is_some() && eo_render::tree_impostors::enabled() && hlod.on && hlod.trees;
                    // (`--arbor`) the arbor trees (with the ez trees: they are sized by their street forms)
                    let arbor = (p2.arbor && p2.eztree && ez.is_some())
                        .then(|| eo_props::arbor::cook_all(Some(&cache_root)).map_err(|e| eprintln!("props2: arbor cook failed ({e:#}); street forms drawn")).ok())
                        .flatten();
                    if let Some(a) = &arbor {
                        eprintln!("props2: arbor trees {} in {:.0} ms", if a.from_cache { "from cache" } else { "baked" }, a.millis);
                    }
                    // (`--grown-trees`) the pollarded planes' hero level, grown to the leaf (cached by its
                    // sources; the season of the game's default date, late May)
                    let heroes = (p2.grown_trees && p2.arbor2 && arbor.is_some())
                        .then(|| {
                            let t = std::time::Instant::now();
                            let h = eo_props::arbor::hero3::cook_heroes_with(Some(&cache_root), eo_props::arbor::grow3::Season::May, eo_props::arbor::grow3::PlaneLook { on: p2.plane_look });
                            match &h {
                                Ok(f) => eprintln!("props2: grown trees: {} pollarded plane hero levels ({} leaves) in {:.0} ms", f.len(), f.iter().map(|x| x.leaves.len()).sum::<usize>(), t.elapsed().as_secs_f64() * 1e3),
                                Err(e) => eprintln!("props2: grown trees not drawn ({e:#})"),
                            }
                            h.ok()
                        })
                        .flatten();
                    let extras = lib2::LibExtras {
                        ez: ez.as_deref(),
                        signs: signs.as_ref(),
                        overhead: overhead_js.as_ref(),
                        stand_ins: p2.stand_ins,
                        bedding,
                        bed_edges,
                        cycle_verge,
                        bank_flowers,
                        polo_hedge,
                        verge_life,
                        turf_fibres,
                        park_birds,
                        tree_crowns,
                        // `--species-lod` (main's `roofs_flags`): each species' own window and far forms.
                        species_lod: eo_props::eztree::species_lod_enabled(),
                        boats: bodies.as_deref(),
                        boat_interiors: (!boat_models.is_empty()).then_some(boat_models.as_slice()),
                        luminaires: p2.luminaires,
                        arm_lamp_m: arm_lamp_m.filter(|_| p2.overhead && p2.pole_lamps),
                        sign_models: sign_models.as_ref(),
                        signal_poles: signal_poles.as_ref(),
                        name_signs: name_atlas.as_ref(),
                        pole_lamps: p2.signal_poles && p2.signal_luminaires && p2.furniture,
                        rising_arm_far: p2.signal_poles && p2.arm_far,
                        arbor: arbor.as_deref(),
                        heroes: heroes.as_deref().map(|h| h.as_slice()),
                        leaf_pbr: p2.leaf_pbr && arbor.is_some(),
                        tree_impostors: ti_on,
                        switchback_plants: street.switchbacks_active() || !russian_hill_plants.is_empty() || !fillmore_geary_plants.is_empty() || eo_landmarks::fillmore_geary_detail::enabled(),
                        vlog_street_assets: eo_props::vlog_street_props::enabled(),
                        street_props_4k: eo_assets::street_props_4k::enabled(),
                    };
                    eo_props::wall_meter::set_enabled(p2.wall_meter_model && p2.furniture);
                    let tree_cache = if p2.photoreal_trees && !p2.photoreal_trees_cache { None } else { cache.as_deref() };
                    let load = || PropLibrary::load_full(&paths.repo_root, &js, lens, &extras, dome, tree_cache);
                    let mut lib = load()?;
                    if eo_props::survey_models::enabled() {
                        if let Some(limits) = eo_render::props::survey_limits() {
                            if let Err(e) = eo_render::props::check_survey_buffers(&lib, limits) {
                                eprintln!("survey trees: {e}; keeping the original prop models");
                                eo_props::survey_models::configure(false, p2.photoreal_impostors);
                                lib = load()?;
                            }
                        }
                    }
                    // per face, how many of its wear variants cooked, in order (0: the code-built plate;
                    // `--no-sign-variants`: at most the first).
                    let wears = if p2.sign_variants { lib2::SIGN_WEARS } else { 1 };
                    let cooked = |f: u32, w: u32| lib.models.get(lib2::sign_model_id(f, w) as usize).is_some_and(|m| m.meshes[0] != eo_render::props_lib::NONE);
                    let sign_faces: Vec<u8> = (0..lib2::MAX_SIGN_FACES).map(|f| (0..wears).take_while(|&w| cooked(f, w)).count() as u8).collect();
                    // the signal poles drawn only when every part cooked (else all built in code).
                    let part_cooked = |k: u32| lib.models.get((lib2::SIGNAL_POLE_BASE + k) as usize).is_some_and(|m| m.meshes[0] != eo_render::props_lib::NONE);
                    let signal_poles = signal_poles.filter(|_| (0..lib2::SIGNAL_POLE_MODELS).all(part_cooked)).map(|s| s.dims);
                    // (`--no-signal-luminaires` off) the street lights stand on the mast poles only
                    // where the poles and both pole lamps drew (set before any junction is planned).
                    let pole_lamps = signal_poles.is_some() && (0..lib2::SIGNAL_LAMP_MODELS).all(|k| part_cooked(lib2::SIGNAL_LAMP_BASE - lib2::SIGNAL_POLE_BASE + k));
                    eo_props::signal_lamps::set_signal_luminaires(p2.signal_luminaires && p2.furniture && pole_lamps);
                    // the name signs' faces follow the inventory's in the library's face list
                    let inventory = js.signs.faces.len();
                    let name_signs = name_atlas.as_ref().filter(|n| lib.face_count as usize == inventory + n.legends.len()).map(|n| eo_props::signal_poles::NameSigns {
                        faces: n.legends.iter().enumerate().map(|(i, l)| (l.clone(), ((inventory + i) as u32, n.sizes[i]))).collect(),
                    });
                    // (`--no-arm-lower`, `--no-rise-clearance` off) how far a drawn name sign's bottom hangs
                    // under its arm's axis: the thickest arm's radius at the pole, the sign's hang, the
                    // tallest blade (0: none drawn); and each legend's width, for a rising arm's sign
                    let blade = name_signs.as_ref().and_then(|n| n.faces.values().map(|f| f.1[1]).reduce(f64::max));
                    eo_props::signals::set_name_sign_drop(match (blade, signal_poles.as_ref()) {
                        (Some(h), Some(d)) => d.arms.iter().map(|a| a.root_radius_m).fold(d.arm_root_radius_m, f64::max) + eo_props::signal_poles::SIGN_HANG_M + h,
                        _ => 0.0,
                    });
                    eo_props::signals::set_name_sign_widths(name_signs.as_ref().map(|n| n.faces.iter().map(|(l, f)| (l.clone(), f.1[0])).collect()));
                    // (`--no-one-cabinet`, `--no-cabinet-model`, `--no-pull-boxes` off) the corner hardware:
                    // the junction's one cabinet (the overhead's), drawn as the MSF60 along the kerb, and
                    // a pull box beside each signal pole (set before any junction is planned)
                    configure_parking_placement(p2);
                    let cabinet_model = p2.cabinet_model && p2.overhead && signal_poles.is_some();
                    eo_props::overhead::set_cabinet_model(signal_poles.as_ref().filter(|_| cabinet_model).map(|d| [d.cabinet_m[0], d.cabinet_m[1], d.cabinet_m[2], d.cabinet_pad_m[0], d.cabinet_pad_m[1]]));
                    eo_props::signals::set_pull_boxes(signal_poles.as_ref().filter(|_| p2.pull_boxes).map(|d| d.pull_box_m));
                    // (`--luminaires`) the district lights' sockets from their GLBs' glass.
                    let sockets = if p2.luminaires { eo_render::props_lib::district_light_sockets(&paths.repo_root, &js) } else { vec![] };
                    // what stands in for an absent GLB: the procedural model (`--stand-ins`) or the grey proxy.
                    let drawn = if p2.stand_ins { "procedural stand-in drawn (--stand-ins)" } else { "grey proxy drawn (--stand-ins draws a procedural model)" };
                    for m in &lib.missing {
                        eprintln!("props: missing asset, {drawn}: {m}");
                    }
                    let library_ms = t_lib.elapsed().as_secs_f64() * 1e3;
                    // The same structure levels as the sim, so the signal junctions match it (`--structures`).
                    let levels = structures.as_ref().map(|s| s.way_levels().clone()).unwrap_or_default();
                    let mut source = eo_sim::native::load(&paths)?.with_levels(levels);
                    if crate::agents::traffic_street_plan_on() {
                        source = source.with_traffic_plan(street.traffic_plan());
                        if let Some(decks) = &structures {
                            source = source.with_deck_surfaces(decks.traffic_surfaces());
                        }
                    }
                    let source = Arc::new(source);
                    // the tree basins (`--tree-basins`), read when the world is made, and the furniture
                    // walk's mode (`--surveyed-furniture`), read when its furniture is installed.
                    eo_props::basins::set_tree_basins(p2.tree_basins);
                    let world = Arc::new(PropsWorld::new(street, js, std).with_structures(structures));
                    // (`--arbor`) the hero species' trees tagged for their arbor models, only where the library drew them
                    let arbor_drawn = arbor.as_ref().filter(|_| lib.arbor.is_some());
                    eo_props::arbor::set_enabled(arbor_drawn.is_some());
                    if p2.furniture || p2.eztree {
                        world.install_furniture(&city.buildings)?;
                    }
                    if p2.overhead || p2.wires {
                        eo_props::overhead::install(&world, eo_props::overhead::DropBuilding::from_city(&city.buildings))?;
                    }
                    let wire_look = overhead_js
                        .as_ref()
                        .map(|o| {
                            let h = |k: &str, d: f32| o.consts["streetOverhead"][k].as_f64().map(|v| v as f32).unwrap_or(d);
                            let w = eo_render::props::WireLook::default();
                            eo_render::props::WireLook {
                                pixel_half_width_rad: h("pixelHalfWidthRad", w.pixel_half_width_rad),
                                fade_near_m: h("fadeNearM", w.fade_near_m),
                                fade_far_m: h("fadeFarM", w.fade_far_m),
                                min_coverage: h("minCoverage", w.min_coverage),
                            }
                        })
                        .unwrap_or_default();
                    let veg = veg_grid.map(|g| {
                        let land = eo_data::LandCover::load(&paths).map_err(|e| eprintln!("vegetation: land cover not read ({e:#}); classes from the greens only")).ok();
                        let cuts = vegetation::portal_ground(world.structures.as_ref()).cloned();
                        let mut ground = vegetation::VegGround::new(g, world.street.clone(), cuts.clone(), land, veg_water, veg_farshore, veg_switches, &paths.repo_root, park.clone().filter(|_| site_vegetation), palace_garden);
                        if ground.switches.ground_cover && let Some(park) = park.as_ref() {
                            // A dry centre passes the fine pump's land test. Keep
                            // uncertain cells and water margins on the original route.
                            let mut ring = vegetation::GroundRing::default();
                            let terrain = |k| ground.fine_center(k).filter(|&h| h > eo_water::SEA_LEVEL_Y + 0.3).map(|h| h as f32);
                            for (tile, rows) in park.flower_tiles() {
                                ring.index(tile, rows, &lib.models, terrain, |p| {
                                    cuts.as_ref().is_none_or(|roads| roads.terrain_cut_at(p.pos[0], p.pos[2]).is_none())
                                });
                            }
                            ground.ground_ring = ring;
                        }
                        Arc::new(ground)
                    });
                    // (`--tree-impostors`) the set's layout and the forms' sizes, where the library's street trees carry their camera end
                    let ti_facts = (ti_on && lib.models.iter().any(|m| m.cast[2] != 0))
                        .then(|| ez.as_deref().map(|e| eo_render::impostor_bake::layout_dims(e, arbor_drawn.map(|a| a.as_ref()), &paths.repo_root)))
                        .flatten()
                        .and_then(|r| r.map_err(|e| eprintln!("tree impostors: forms not read ({e:#}); the far trees stay cards")).ok())
                        .map(|(layout, dims)| TiFacts { layout, dims });
                    let wall_meter_recessed = lib.models.get(lib2::WALL_METER_RECESSED as usize).is_some_and(|m| m.meshes[0] != eo_render::props_lib::NONE);
                    let embarcadero_models = [
                        lib2::LAMP_EMBARCADERO,
                        lib2::FERRY_CAFE_PATIO,
                        lib2::EMBARCADERO_TREE_GRATE,
                        lib2::FERRY_GREAT_SEAL,
                        lib2::FERRY_MARKET_STALL,
                        lib2::FERRY_DEPARTURES_SIGN,
                        lib2::FERRY_BAY_PATIO,
                        lib2::FERRY_BRONZE_PLAQUE,
                        lib2::FERRY_GOURMET_COUNTER,
                        lib2::FERRY_BISTRO_SET,
                    ]
                    .map(|slot| lib.models.get(slot as usize).is_some_and(|m| m.meshes[0] != eo_render::props_lib::NONE));
                    let vlog_models = [
                        lib2::RECOLOGY_CART_CLUSTER,
                        lib2::SF_GAMEWELL_BOX,
                        lib2::SF_KIOSK_JCDECAUX,
                        lib2::SF_CAFE_PARKLET,
                        lib2::SF_AWSS_HYDRANT,
                        lib2::SF_BIGBELLY_BIN,
                    ]
                    .map(|slot| lib.models.get(slot as usize).is_some_and(|m| m.meshes[0] != eo_render::props_lib::NONE));
                    let facts = LibFacts { walls: eo_props::survey_models::leaf_shapes::full().then(|| world.street.clone()), fig: None, park_trees, park, species: lib.tree_species.len(), tree_dims: lib.tree_dims.clone(), sign_variants: overhead_js.as_ref().map(|o| o.sign_variants.len()).unwrap_or(0), veg, sockets, sign_faces, signal_poles, signal_pole_variants: p2.signal_pole_variants, name_signs, push_buttons: p2.push_buttons, pole_cut: p2.pole_cut, level_arm_diameter: p2.arm_diameter, cabinet_model, pull_boxes: p2.pull_boxes, sign_channels: p2.sign_channels, arbor: arbor_drawn.zip(ez.as_deref()).map(|(a, e)| ArborFacts::new(e, a, lib.tree_species.len())), ti: ti_facts, supermarket, gas_station_exclusions, wall_meter_recessed, embarcadero_models, vlog_models, russian_hill_plants, fillmore_geary_plants, fillmore_geary_lights, grown_palms: eo_props::palm_kinds::enabled().then(|| Arc::new(grown_palms::GrownPalms::new(&lib, palm_places(), &corridor_palms))), plants: Default::default() };
                    // (`--tree-impostors`) the set baked (or read from the cache) and every list tree's far
                    // record estimated, each on a thread of its own
                    let ti = match (&facts.ti, &ez) {
                        (Some(tf), Some(ez)) => {
                            let (tx, set_rx) = std::sync::mpsc::channel();
                            let dir = if tf.layout.geometry > 0 && !p2.photoreal_trees_cache { None } else { cache.clone() };
                            let (repo, w, ez, ab, alpha) = (paths.repo_root.clone(), world.clone(), ez.clone(), arbor_drawn.cloned(), lib.alpha_test);
                            std::thread::Builder::new()
                                .name("eo-impostor-bake".into())
                                .spawn(move || {
                                    let inputs = eo_render::impostor_bake::Inputs { repo: &repo, js: &w.js, ez: &ez, arbor: ab.as_deref(), alpha_test: alpha };
                                    let _ = tx.send(eo_render::impostor_bake::load_or_bake(&inputs, dir.as_deref()).map_err(|e| format!("{e:#}")));
                                })
                                .expect("spawn impostor bake");
                            let fades = (0..tf.layout.count()).map(|k| tf.fade_sphere(k, &lib.models)).collect();
                            let (etx, estimate_rx) = std::sync::mpsc::channel();
                            let (w, f) = (world.clone(), facts.clone());
                            std::thread::Builder::new()
                                .name("eo-impostor-estimate".into())
                                .spawn(move || {
                                    let t0 = Instant::now();
                                    let fu = w.furniture();
                                    let n = (w.js.trees.data.len() / w.js.trees.stride.max(1)) as u32;
                                    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(1, 6) as u32;
                                    let chunk = n.div_ceil(threads).max(1);
                                    let out: Vec<_> = std::thread::scope(|s| {
                                        let hs: Vec<_> = (0..threads)
                                            .map(|k| {
                                                let (w, f, fu) = (&w, &f, &fu);
                                                s.spawn(move || {
                                                    (k * chunk..((k + 1) * chunk).min(n))
                                                        .filter_map(|id| {
                                                            let p = fu.tree_estimate(w, id)?;
                                                            // (`--steady-far-trees`) the survey model's impostor where the tile will draw one
                                                            let row = fu.steady_far_trees.then(|| surveyed::listed_row(w, id)).flatten();
                                                            far_impostor(f, &p, eo_render::hlod_trees::street_tree_tint(id as usize, false).0, row).map(|t| (eo_render::hlod_trees::PatchKey::Street(id), t))
                                                        })
                                                        .collect::<Vec<_>>()
                                                })
                                            })
                                            .collect();
                                        hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
                                    });
                                    eprintln!("tree impostors: {} of {n} list trees estimated in {:.0} ms", out.len(), t0.elapsed().as_secs_f64() * 1e3);
                                    let _ = etx.send(out);
                                })
                                .expect("spawn impostor estimate");
                            Some(TiLoad { set_rx, fades, estimate_rx, supplied: false, estimated: false, drawn: false, exact: HashSet::new(), cache: cache.clone() })
                        }
                        _ => None,
                    };
                    // one boat per occupied berth, its waterline on the still sea (where the docks float),
                    // bow along the berth's heading (the model's +Z turned by yaw lies along (sin yaw, cos yaw)).
                    // the fleet at rest, in its order (eo-app boats.rs poses it each frame unless `--no-boat-motion`);
                    // a body whose files are missing draws nothing (its model has no mesh).
                    let boats: Vec<GpuPropInstance> = match (&bodies, &fleet) {
                        (Some(_), Some(f)) => {
                            let models: Vec<u32> = fleet_bodies.iter().map(|&b| lib2::BOAT_BASE + b as u32).collect();
                            crate::boats::rest_instances(f, &models)
                        }
                        _ => vec![],
                    };
                    if !boats.is_empty() {
                        eprintln!("props2: {} boats moored", boats.len());
                    }
                    eprintln!("props2: library ready in {library_ms:.0} ms ({} meshes, {} tree species, {} sign variants)", lib.meshes.len(), facts.species, facts.sign_variants);
                    let mut fences = crate::yards::fence_instances(&world); // `--yard-detail`
                    if p2.tree_nursery {
                        // Attach only after the cached library has been read. Share the existing
                        // static instance upload. These are never part of inventory or tile saves.
                        let base = eo_render::photoreal_trees::nursery::append(&mut lib, &paths.repo_root)?;
                        let scale = eo_data::groundscale::scale();
                        // Midpoint of the surveyed cycling oval in golden-gate-park-cycle-alignment.json.
                        let z = 1086.174 * scale;
                        for (i, name) in eo_render::photoreal_trees::nursery::SPECIMENS.iter().enumerate() {
                            let x = -6455.476 * scale + (i as f64 - 1.5) * 30.;
                            let pos = [x as f32, world.ground(x, z) as f32, z as f32];
                            eprintln!("tree nursery preview {name} at {pos:?}");
                            fences.push(GpuPropInstance {
                                pos, yaw: 0., scale: [1.; 3], model: base + i as u32,
                                variant: 0, lamp: 0, slope: 0., pad: 0,
                            });
                        }
                    }
                    if p2.tree_collection {
                        let slots = eo_render::photoreal_trees::nursery::append_collection(&mut lib)?;
                        let scale = eo_data::groundscale::scale();
                        let count = slots.len();
                        for (i, (_, model)) in slots.into_iter().enumerate() {
                            // Eight rows on each side of the four originals, in catalogue order.
                            let x = -6455.476 * scale + (i % 27) as f64 * 10. - 130.;
                            let bank = if i < 216 { -1. } else { 1. };
                            let z = 1086.174 * scale + bank * (20. + (i / 27 % 8) as f64 * 9.);
                            fences.push(GpuPropInstance {
                                pos: [x as f32, world.ground(x,z) as f32, z as f32],
                                yaw: 0., scale: [1.; 3], model,
                                variant: 0, lamp: 0, slope: 0., pad: 0,
                            });
                        }
                        eprintln!("collection display: {count} profiles");
                    }
                    if (p2.tree_collection || p2.tree_nursery) && let Some(limits) = eo_render::props::survey_limits() {
                        eo_render::props::check_survey_buffers(&lib, limits)?;
                    }
                    // the 7th & Harrison underpass's chain-link fences (`--underpass-dressing`), in the same block.
                    fences.extend(crate::underpass::instances(&world, &eo_data::geo::GeoFrame::of_city(&city.meta)));
                    if crate::solids::props_wanted() && crate::solids::prop_solids().get().is_none() {
                        // (play, `--no-prop-colliders` off) each model's solid profile, for the collision tiles
                        let t = Instant::now();
                        let mut ps = crate::solids::PropSolids::new(&lib);
                        if let Some(g) = &facts.grown_palms {
                            ps.stand(g.corridor()); // (`--grown-palms`) the corridor's, in no tile's pack
                        }
                        let ps = Arc::new(ps);
                        eprintln!("collision: prop profiles for {} of {} models in {:.0} ms", ps.solid_models(), lib.models.len(), t.elapsed().as_secs_f64() * 1e3);
                        if crate::solids::prop_solids().set(ps.clone()).is_ok() {
                            crate::solids::prop_slot().set(ps);
                        }
                    }
                    // (`--grown-palms`) the corridor's palms, resident in the same block
                    if let Some(g) = &facts.grown_palms {
                        fences.extend(g.corridor());
                    }
                    Ok(Loaded { world, lib, source, facts, wire_look, boats, fences, ti })
                })();
                let _ = tx.send(r.map_err(|e| format!("{e:#}")));
            })
            .expect("spawn props loader");
        rt.rx = Some(rx);
        rt
    }

    fn start_workers(&mut self, world: Arc<PropsWorld>, source: Arc<eo_sim::native::NativeSource>, facts: LibFacts,
        mut grove: Option<eo_render::rigid_vegetation::grove::Worker>) {
        let (tx, rx): (Sender<(TilePack, (u32, u32))>, Receiver<(TilePack, (u32, u32))>) = std::sync::mpsc::channel();
        let junctions: Arc<Mutex<HashMap<eo_sim::TileKey, Arc<Vec<Arc<SignalJunction>>>>>> = Arc::new(Mutex::new(HashMap::new()));
        let p2 = self.p2;
        for _ in 0..WORKERS {
            let (tx, pending, cam, stop, in_flight, world, source, junctions, facts) =
                (tx.clone(), self.pending.clone(), self.camera.clone(), self.stop.clone(), self.in_flight.clone(), world.clone(), source.clone(), junctions.clone(), facts.clone());
            let view = self.view.clone();
            let ring_pending = [self.rings[0].pending.clone(), self.rings[1].pending.clone()];
            let mut grove = grove.take();
            self.threads.push(std::thread::spawn(move || {
                eo_render::hitch::worker_started(); // below the render thread
                while !stop.load(Ordering::Relaxed) {
                    if let Some(worker) = &mut grove {
                        worker.try_cook();
                    }
                    let next = {
                        let c = *cam.lock().unwrap();
                        let v = *view.lock().unwrap();
                        let mut p = pending.lock().unwrap();
                        // tiles in view first by screen importance, then nearest (no view: nearest, as before).
                        let best = p
                            .iter()
                            .enumerate()
                            .map(|(k, t)| {
                                let d = tile_distance(*t, c);
                                let r = match v.as_ref() {
                                    None => d,
                                    Some(cone) => {
                                        let (mn, mx) = tile_box(*t, |x, z| world.street.terrain.ground(x as f64, z as f64) as f32);
                                        eo_render::view_detail::rank(Some(cone), mn, mx, d)
                                    }
                                };
                                (k, r)
                            })
                            .min_by(|a, b| a.1.total_cmp(&b.1));
                        // the vegetation's fine cells compete by their own distance (grass near the eye first).
                        // (the render thread only ever try-locks these lists, so a worker may wait on them.)
                        // the mid ring's rock after both (its cells are far by construction).
                        let mut f = ring_pending[0].lock().unwrap();
                        let mut m = ring_pending[1].lock().unwrap();
                        let fine_best = f.iter().enumerate().map(|(k, t)| (k, fine_distance(*t, c) * 2.0)).min_by(|a, b| a.1.total_cmp(&b.1));
                        let mid_best = m.iter().enumerate().map(|(k, t)| (k, tile_distance(*t, c) * 3.0)).min_by(|a, b| a.1.total_cmp(&b.1));
                        let mut pick: Option<(u8, usize, f32)> = best.map(|(k, r)| (0, k, r));
                        for (ring, cand) in [(RING_FINE, fine_best), (RING_MID, mid_best)] {
                            if let Some((k, r)) = cand {
                                if pick.is_none_or(|p| r < p.2) {
                                    pick = Some((ring, k, r));
                                }
                            }
                        }
                        pick.map(|(ring, k, _)| {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            let key = match ring {
                                RING_FINE => f.swap_remove(k),
                                RING_MID => m.swap_remove(k),
                                _ => p.swap_remove(k),
                            };
                            (key, ring)
                        })
                    };
                    let Some((key, ring)) = next else {
                        std::thread::sleep(std::time::Duration::from_millis(4));
                        continue;
                    };
                    let epoch = (veg_epoch(), eo_props::ground_plants::areas::revision());
                    let mut pack = match ring {
                        RING_FINE => cook_fine(&world, &facts, key),
                        RING_MID => hill_rock::cook_mid(facts.veg.as_deref(), key),
                        _ => cook(&world, &source, &junctions, key, &p2, &facts),
                    };
                    if let (0, Some(ps)) = (ring, crate::solids::prop_solids().get()) {
                        // (play) the tile's props and parked cars as collision solids (solids.rs)
                        let veh_scale = eo_data::groundscale::vehicles();
                        let cars = pack.parked.iter().filter_map(|c| {
                            let s = world.js.spec(&c.car.spec)?;
                            Some((c.car.pos, c.y as f64, c.car.yaw, [s.length * veh_scale, s.width * veh_scale, s.height * veh_scale]))
                        });
                        // Static ground plants retain their collision tile. Append after
                        // all breakable slots, then submit only the street draw owners.
                        let street_n = pack.instances.len();
                        if let (Some(veg), Some(park)) = (&facts.veg, &facts.park) {
                            let rows = park.flower_tile(key);
                            pack.instances.extend(veg.ground_ring.owned(key).iter().enumerate()
                                .filter(|(_, owned)| **owned).map(|(i, _)| vegetation::instance(&rows[i])));
                        }
                        ps.publish(key, &pack.instances, cars, |x, z| world.ground(x, z));
                        pack.instances.truncate(street_n);
                    }
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    if tx.send((pack, epoch)).is_err() {
                        break;
                    }
                }
            }));
        }
        self.tiles_rx = Some(rx);
    }

    fn load_result<T>(rx: &Receiver<Result<T, String>>, worker: &str) -> Option<Result<T, String>> {
        match rx.try_recv() {
            Ok(result) => Some(result),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err(format!("{worker} exited without a result"))),
        }
    }

    /// Every wanted tile resident (bench settle).
    pub fn settled(&self) -> bool {
        !self.on
            || (self.world.is_some()
                && self.outbox.is_empty()
                && self.pending.lock().unwrap().is_empty()
                && self.in_flight.load(Ordering::SeqCst) == 0
                && !self.evicting
                && self.veg_epoch == veg_epoch()
                && self.slots.values().all(|s| matches!(s, Slot::Resident { .. }))
                && self.rings.iter().all(|r| r.outbox.is_empty() && r.pending.lock().unwrap().is_empty() && r.slots.values().all(|s| matches!(s, Slot::Resident { .. })))
                // (`--planet-trees`) a regional library that was asked for has arrived
                && self.planet_plants.as_ref().is_none_or(|p| !p.building())
                // (`--tree-impostors`) the far trees' impostors up and their estimates and patches written
                && self.ti.as_ref().is_none_or(|t| t.supplied && t.estimated && t.drawn)
                && self.ti_waiting.is_empty()
                // (`--canopy-light`) the crowns' map rastered from the cooked tiles and written
                && canopy_feed::settled())
    }

    /// Which part of [`settled`](Self::settled) is not true, for a settle that waits or times out
    /// (empty when settled): each open condition with its count.
    pub fn unsettled(&self) -> String {
        if self.settled() {
            return String::new();
        }
        let mut open: Vec<String> = vec![];
        if self.world.is_none() {
            open.push("world not loaded".into());
        }
        if !self.outbox.is_empty() {
            open.push("outbox not flushed".into());
        }
        let pending = self.pending.lock().unwrap().len();
        if pending > 0 {
            open.push(format!("pending {pending}"));
        }
        let in_flight = self.in_flight.load(Ordering::SeqCst);
        if in_flight > 0 {
            open.push(format!("in flight {in_flight}"));
        }
        if self.evicting {
            open.push("evicting".into());
        }
        if !self.held.packs.is_empty() {
            let why = self.held.blockers([&self.alloc, &self.wire_alloc, &self.light_alloc]);
            open.push(format!("{} packs wait for room in an arena ({why})", self.held.packs.len()));
        }
        if self.veg_epoch != veg_epoch() {
            open.push(format!("veg epoch {} of {}", self.veg_epoch, veg_epoch()));
        }
        let waiting: Vec<Key> = self.slots.iter().filter(|(_, s)| !matches!(s, Slot::Resident { .. })).map(|(k, _)| *k).collect();
        if !waiting.is_empty() {
            open.push(format!("tiles not resident {} of {} (first {:?})", waiting.len(), self.slots.len(), &waiting[..waiting.len().min(4)]));
        }
        for (i, r) in self.rings.iter().enumerate() {
            let rp = r.pending.lock().unwrap().len();
            let rw: Vec<Key> = r.slots.iter().filter(|(_, s)| !matches!(s, Slot::Resident { .. })).map(|(k, _)| *k).collect();
            if !r.outbox.is_empty() || rp > 0 || !rw.is_empty() {
                open.push(format!("veg ring {}: outbox flushed {}, pending {rp}, cells not resident {} of {} (first {:?})", i + 1, r.outbox.is_empty(), rw.len(), r.slots.len(), &rw[..rw.len().min(4)]));
            }
        }
        if let Some(t) = self.ti.as_ref().filter(|t| !(t.supplied && t.estimated && t.drawn)) {
            open.push(format!("tree impostors supplied {} estimated {} drawn {}", t.supplied, t.estimated, t.drawn));
        }
        if !self.ti_waiting.is_empty() {
            open.push(format!("impostor patches waiting {}", self.ti_waiting.len()));
        }
        if !canopy_feed::settled() {
            open.push("canopy map not settled".into());
        }
        format!(" ({})", open.join(", "))
    }

    /// Resident tiles no longer wanted are still being evicted, a few a pump
    /// (`ModelRuntime::pump_bound`'s counterpart).
    pub fn pump_bound(&self) -> bool {
        self.on && self.evicting
    }

    /// Once a frame on the render thread, before `Renderer::update`.
    /// `sim_time`: the simulation clock the signal controllers run on (None: own clock).
    /// (`--tree-impostors`) The baked set to the far trees once they are attached, then the
    /// estimates, then the tiles' own far trees that waited for them.
    fn pump_impostors(&mut self, ctx: &GpuContext, renderer: &Renderer) {
        let (Some(ti), Some(ft)) = (self.ti.as_mut(), renderer.hlod_trees.get()) else { return };
        if !ti.supplied {
            match ti.set_rx.try_recv() {
                Ok(Ok(set)) => {
                    eprintln!("tree impostors: {} forms {} in {:.0} ms ({:.1} MB of BC7)", set.forms.len(), if set.from_cache { "from cache" } else { "baked" }, set.millis, set.bytes() as f64 / 1048576.0);
                    ft.supply_impostors(&ctx.device, set, &ti.fades);
                    ti.supplied = true;
                }
                Ok(Err(e)) => {
                    eprintln!("tree impostors: bake failed ({e}); the far trees stay cards");
                    ti.supplied = true;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => ti.supplied = true,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        if !self.ti_waiting.is_empty() {
            ft.patch(&ctx.queue, &std::mem::take(&mut self.ti_waiting));
        }
        if !ti.estimated {
            match ti.estimate_rx.try_recv() {
                Ok(mut p) => {
                    p.retain(|e| !ti.exact.contains(&e.0));
                    ft.patch(&ctx.queue, &p);
                    ti.estimated = true;
                    ti.exact = HashSet::new();
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => ti.estimated = true,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        renderer.note_streamed_texture_bytes(ft.pump_impostors(&ctx.queue)); // atlas layers only
        if ti.supplied && !ti.drawn {
            ti.drawn = ft.impostors().is_none_or(|i| i.ready() || i.atlas_bytes() == 0);
        }
    }

    pub fn pump(&mut self, ctx: &GpuContext, renderer: &Renderer, uploads: &mut UploadQueue, eye: Vec3, sim_time: Option<f64>, dt: f64) {
        self.moving.enabled = false;
        self.pump_sources(ctx, renderer, uploads, eye, sim_time, dt, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pump_with_breakaway(&mut self, ctx: &GpuContext, renderer: &Renderer, uploads: &mut UploadQueue,
        eye: Vec3, sim_time: Option<f64>, dt: f64, props: &eo_player::breakaway::Breakaway, alpha: Option<f64>) {
        // Take a single interpolated pose for source retention and the original draw.
        self.moving.enabled = props.is_on();
        let loose = loose::poses(props, alpha);
        self.pump_sources(ctx, renderer, uploads, eye, sim_time, dt, &loose);
    }

    #[allow(clippy::too_many_arguments)]
    fn pump_sources(&mut self, ctx: &GpuContext, renderer: &Renderer, uploads: &mut UploadQueue, eye: Vec3,
        sim_time: Option<f64>, dt: f64, loose: &[LoosePose]) {
        self.moving.begin(eye, loose.len());
        let t0 = Instant::now();
        if let Some(p) = renderer.props.get() {
            p.set_enabled(self.on);
        }
        if !self.on {
            return;
        }
        if let Some(wait) = &mut self.planet_plants
            && let Some(built) = wait.poll(renderer.planet_scene().is_some_and(|s| !s.plants().is_empty()))
        {
            self.planet_plants = None;
            if let Some(plants) = built {
                renderer.attach_planet_plants(plants);
            }
        }
        if let Some(rx) = &self.rx {
            if let Some(r) = Self::load_result(rx, "props loader") {
                self.rx = None;
                match r {
                    Ok(l) => {
                        // The props renderer (pipelines, buffers, texture mips) is
                        // built on a thread of its own, never on this one.
                        let init = renderer.props_init(ctx);
                        // (`--planet-trees`) the regional view's instances over this same library.
                        let plant_build = eo_render::planet::trees_wanted().then(|| {
                            let (wait, asked, send) = OnDemand::new();
                            self.planet_plants = Some(wait);
                            (renderer.props_init(ctx), asked, send)
                        });
                        let (tx, rx) = std::sync::mpsc::channel();
                        let Loaded { world, mut lib, source, mut facts, wire_look, boats, fences, ti } = l;
                        self.stats.fleet = crate::boats::FleetModels::read(&lib.models);
                        let prop_options = self.p2;
                        let fig_bricks = self.fig_bricks;
                        self.ti = ti;
                        // (`--grown-palms`) no far card for a corridor palm, whether or not its
                        // tile is ever planned (the estimates keep off these)
                        if let (Some(ti), Some(g)) = (self.ti.as_mut(), &facts.grown_palms) {
                            for id in g.records() {
                                let key = eo_render::hlod_trees::PatchKey::Street(id);
                                ti.exact.insert(key);
                                self.ti_waiting.push((key, eo_render::hlod_trees::FarTree::hidden([0.0; 3])));
                            }
                        }
                        // (`--plant-pictures`) baked on the library's build thread, after the props
                        let picture_bake = facts.ti.as_ref().filter(|_| eo_render::tree_impostors::plant_pictures::enabled()).map(|t| {
                            let (send, set) = std::sync::mpsc::channel();
                            self.placed.pictures = Some(placed::Pictures::new(set, t.layout, t.dims.clone()));
                            (send, t.layout)
                        });
                        let cache = self.ti.as_ref().and_then(|t| t.cache.clone());
                        self.boats_pending = boats;
                        self.yards.pending = fences;
                        let features = self.p2.features;
                        // (`--no-pull-boxes` off) the pull box's lid takes the sidewalk's grade
                        let grade = if facts.pull_boxes && facts.signal_poles.is_some() {
                            lib2::SIGNAL_POLE_BASE + eo_props::signal_poles::Piece { part: eo_props::signal_poles::Part::PullBox, finish: 0, pos: [0.0; 3], yaw: 0.0, scale: [1.0; 3] }.model()
                        } else {
                            u32::MAX
                        };
                        std::thread::Builder::new()
                            .name("eo-props-gpu".into())
                            .spawn(move || {
                                eo_render::hitch::worker_started();
                                // its pipelines built side by side (`--no-pipeline-threads`: one at a time)
                                if prop_options.fig_assembly {
                                    facts.fig = fig::admit(&world, &mut lib, prop_options, &init.device.limits(), fig_bricks);
                                }
                                facts.plants = Arc::new(eo_render::veg_family::catalog::list(&lib));
                                let r = eo_render::pipeline_threads::defer(|| eo_render::props::PropsGpu::new(&init, &lib)).map_err(|e| format!("{e:#}"));
                                let _ = tx.send(r.map(|mut g| {
                                    g.set_wire_look(wire_look);
                                    g.set_features(features);
                                    g.set_grade_model(grade);
                                    (g, world, source, facts, vegetation::observed::models(&lib))
                                }));
                                if let Some((send, layout)) = picture_bake {
                                    use eo_render::tree_impostors::plant_pictures as pp;
                                    let cooked = pp::Cooked::from(&lib);
                                    let take = pp::select(&cooked, |id| pp::tree_form(&layout, id).is_some());
                                    let _ = send.send(pp::load_or_bake(pp::plants(&cooked, &take), lib.alpha_test, cache.as_deref()));
                                }
                                // the city's props are on their way; wait for a cut with trees.
                                if let Some((init, asked, send)) = plant_build
                                    && asked.recv().is_ok()
                                {
                                    match eo_render::pipeline_threads::defer(|| eo_render::planet::PlantLibrary::new(&init, &lib)) {
                                        Ok(plants) => {
                                            plants.set_features(features);
                                            let _ = send.send(plants);
                                        }
                                        Err(e) => eprintln!("planet trees: no regional instances ({e:#})"),
                                    }
                                }
                            })
                            .expect("spawn props gpu builder");
                        self.gpu_rx = Some(rx);
                    }
                    Err(e) => {
                        eprintln!("props: load failed: {e}");
                        self.errors.push(e);
                        self.on = false;
                        return;
                    }
                }
            }
        }
        if let Some(rx) = &self.gpu_rx {
            if let Some(r) = Self::load_result(rx, "eo-props-gpu") {
                self.gpu_rx = None;
                match r {
                    Ok((g, world, source, facts, plant_models)) => {
                        renderer.attach_props_gpu(g);
                        self.stats.plant_models = plant_models;
                        if let Some(s) = world.clear_structures() {
                            // A tunnel can be visible down the bore beneath the terrain.
                            for lamp in s.all_tunnel_lights() {
                                self.structure_light_heights.insert(eo_street::tile_key(lamp.pos[0], lamp.pos[2]),
                                    [f32::NEG_INFINITY, f32::INFINITY]);
                            }
                            // A light mounted on a sea crossing can be the only content
                            // of its tile. Its vertical range follows the elevated road.
                            for (key, heights) in s.skyway_light_tiles() {
                                self.structure_light_heights.entry(key).or_insert(heights);
                            }
                        }
                        self.veg = facts.veg.clone();
                        self.plants = Some(facts.plants.clone());
                        self.vehicle_rings = world
                            .js
                            .value("vehicleRings")
                            .as_array()
                            .map(|arr| arr.iter().map(|r| (r["radius"].as_f64().unwrap_or(0.0), r["maxVehicles"].as_u64().unwrap_or(0) as usize)).collect())
                            .unwrap_or_default();
                        let grove = renderer.props.get().and_then(|gpu| gpu.take_grove_worker());
                        self.start_workers(world.clone(), source.clone(), facts, grove);
                        self.world = Some(world);
                        self.source = Some(source);
                        self.stats.ready_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
                    }
                    Err(e) => {
                        eprintln!("props: renderer failed: {e}");
                        self.errors.push(e);
                        self.on = false;
                        return;
                    }
                }
            }
        }
        self.pump_impostors(ctx, renderer);
        let Some(world) = self.world.clone() else { return };
        let Some(gpu) = renderer.props.get() else { return };
        // The moored boats: one block of the arena for the whole run (no tile holds them;
        // the berths are drawn out to the boats' last level edge, past the tiles' reach).
        if !self.boats_pending.is_empty() {
            let boats = std::mem::take(&mut self.boats_pending);
            let n = boats.len() as u32;
            match self.alloc.alloc(n) {
                Some(at) => {
                    self.boat_bounds = eo_render::props::PropRegion::from_instances(&boats);
                    let rt_boats: Vec<eo_render::rt_scene::RtPropInstance> = boats
                        .iter()
                        // Preserve the fleet index used by released boats.
                        .map(|p| eo_render::rt_scene::RtPropInstance {
                            orientation: Default::default(),
                            pos: p.pos,
                            yaw: p.yaw,
                            scale: p.scale,
                            model: p.model,
                            variant: p.variant,
                            color: [1.0, 1.0, 1.0],
                        })
                        .collect();
                    let job = Job::new(TAG_PROPS | TAG_BOATS, vec![Write { target: Target::PropInstances, offset: at as u64 * 48, data: Data::Bytes(bytemuck::cast_slice(&boats).to_vec()) }], vec![]);
                    self.stats.bytes_queued += job.bytes();
                    uploads.push(job);
                    self.boat_block = (at, n);
                    self.rt_boats = rt_boats;
                    self.rt_props_dirty = true;
                }
                None => self.errors.push("props: instance arena full (boats)".into()),
            }
        }
        // (`--house-plans`) a plan's fences (yards.rs `set_plan_fences`) join the measured ones' block, written again.
        if self.world.is_some() && self.yards.pending.is_empty()
            && let Some(all) = crate::yards::plan_update(&mut self.yards.seen)
        {
            uploads.cancel(|tag| tag != YARD_FENCE_UPLOAD);
            let (at, n) = std::mem::take(&mut self.yards.block);
            if n > 0 {
                renderer.write(&ctx.queue, Target::PropInstances, at as u64 * 48, bytemuck::cast_slice(&vec![EMPTY; n as usize]));
                self.alloc.free(at, n);
                self.held.freed = true;
            }
            self.yards_bounds = None;
            self.rt_yards.clear();
            self.rt_props_dirty = true;
            self.yards.pending = all;
        }
        // The measured rear-yard fences (`--yard-detail`): one block too, drawn past the tiles' reach.
        if !self.yards.pending.is_empty() {
            let fences = std::mem::take(&mut self.yards.pending);
            let n = fences.len() as u32;
            match self.alloc.alloc(n) {
                Some(at) => {
                    self.yards_bounds = eo_render::props::PropRegion::from_instances(&fences);
                    let rt_yards: Vec<eo_render::rt_scene::RtPropInstance> = fences
                        .iter()
                        .filter(|p| eo_render::props_lib::is_rt_prop_model(p.model))
                        .map(|p| eo_render::rt_scene::RtPropInstance {
                            orientation: Default::default(),
                            pos: p.pos,
                            yaw: p.yaw,
                            scale: p.scale,
                            model: p.model,
                            variant: p.variant,
                            color: [1.0, 1.0, 1.0],
                        })
                        .collect();
                    let job = Job::new(YARD_FENCE_UPLOAD, vec![Write { target: Target::PropInstances, offset: at as u64 * 48, data: Data::Bytes(bytemuck::cast_slice(&fences).to_vec()) }], vec![]);
                    self.stats.bytes_queued += job.bytes();
                    uploads.push(job);
                    self.yards.block = (at, n);
                    self.rt_yards = rt_yards;
                    self.rt_props_dirty = true;
                }
                None => self.errors.push("props: instance arena full (yard fences)".into()),
            }
        }
        if self.boat_block.1 > 0 {
            // The initial copy precedes both inventory reports and pose updates.
            self.boat_block_ready = self.boat_block_ready || !uploads.pending_tag(TAG_PROPS | TAG_BOATS);
            if self.boat_block_ready && let Some(bm) = self.boat_motion.as_mut() {
                bm.update(ctx, renderer, self.boat_block, eye);
            }
        }
        self.pump_placed(ctx, renderer);
        eo_render::hitch::try_set(&self.camera, eye); // never wait for a worker's lock
        eo_render::hitch::try_set(&self.view, renderer.view_cone()); // request order only
        // Wanted tiles.
        let tm = eo_street::STREET_TILE_M as f32;
        let reach = (DROP_M / tm).ceil() as i32 + 1;
        let (cx, cz) = eo_street::tile_key(eye.x as f64, eye.z as f64);
        self.wanted_scratch.clear();
        let drop2 = DROP_M * DROP_M;
        for tz in cz - reach..=cz + reach {
            let z0 = tz as f32 * tm;
            let dz = (z0 - eye.z).max(eye.z - (z0 + tm)).max(0.0);
            let dz2 = dz * dz;
            if dz2 > drop2 {
                continue;
            }
            for tx in cx - reach..=cx + reach {
                let x0 = tx as f32 * tm;
                let dx = (x0 - eye.x).max(eye.x - (x0 + tm)).max(0.0);
                if dx * dx + dz2 > drop2 {
                    continue;
                }
                let k = (tx, tz);
                let structure_lights = self.structure_light_heights.get(&k);
                // A street, lights on a structure, vegetation away from a street, or a Ferry Building hero tile (e.g. bayfront pier).
                if !world.street.tiles.contains_key(&k)
                    && structure_lights.is_none()
                    && !self.veg.as_ref().is_some_and(|v| v.tiles.contains(&k))
                    && !eo_props::embarcadero_props::has_ferry_hero_tile(k)
                {
                    continue;
                }
                // the true 3D distance to the tile's ground (nothing in a tile farther
                // than the longest draw distance, 360 m in 3D, can be drawn; from the elevated
                // path most of a 300 m horizontal disc is past it and was planned for nothing).
                let mut d = tile_distance_3d(k, eye, |x, z| world.street.terrain.ground(x as f64, z as f64) as f32);
                if let Some(&[low, high]) = structure_lights {
                    d = d.min(tile_distance_3d(k, eye, |_, _| eye.y.clamp(low, high)));
                }
                if d <= LOAD_M || (d <= DROP_M && self.slots.contains_key(&k)) {
                    self.wanted_scratch.insert(k);
                }
            }
        }
        if !loose.is_empty() && let Some(solids) = crate::solids::prop_solids().get() {
            self.moving.retain_sources(eye, loose, &self.slots, &mut self.wanted_scratch, |k, i| solids.drawn(k, i));
        }
        self.evicting = false;
        const EVICTIONS_PER_FRAME: usize = 8;
        let gone_all: Vec<Key> = self.slots.keys().filter(|k| !self.wanted_scratch.contains(k)).copied().collect();
        if !gone_all.is_empty() {
            // Cancel pending worker/upload work for all unwanted tiles immediately,
            // and spread the synchronous zero-writes of resident evictions across frames.
            let mut resident_budget = EVICTIONS_PER_FRAME;
            let mut gone = Vec::with_capacity(gone_all.len().min(EVICTIONS_PER_FRAME + 8));
            for k in gone_all {
                let is_res = matches!(self.slots.get(&k), Some(Slot::Resident { .. }));
                if is_res {
                    if resident_budget == 0 {
                        self.evicting = true;
                        continue;
                    }
                    resident_budget -= 1;
                }
                gone.push(k);
            }
            let gone_set: HashSet<Key> = gone.iter().copied().collect();
            self.held.cancel(0, &gone_set);
            for k in &gone_set {
                self.outbox.cancel(*k);
            }
            uploads.cancel(|tag| tag & TAG_PROPS == 0 || tag & (eo_render::kit::TAG_KIT | eo_render::street::TAG_STREET | (1 << 60) | (1 << 61) | TAG_FINE | TAG_MID | TAG_BOATS) != 0 || !gone_set.contains(&untag(tag)));
            for k in gone {
                if let Some(Slot::Resident { at, n, lamps, wire_at, wire_n, light_at, light_n, .. }) = self.slots.remove(&k) {
                    self.held.freed |= n > 0 || wire_n > 0 || light_n > 0;
                    self.loose.forget(k);
                    if self.empty_instances.len() < n as usize {
                        self.empty_instances.resize(n as usize, EMPTY);
                    }
                    renderer.write(&ctx.queue, Target::PropInstances, at as u64 * 48, bytemuck::cast_slice(&self.empty_instances[..n as usize]));
                    self.alloc.free(at, n);
                    // the tile's wire segments and lamp lights.
                    if wire_n > 0 {
                        if self.empty_wires.len() < wire_n as usize {
                            self.empty_wires.resize(wire_n as usize, GpuWireSeg::default());
                        }
                        renderer.write(&ctx.queue, Target::PropWires, wire_at as u64 * 32, bytemuck::cast_slice(&self.empty_wires[..wire_n as usize]));
                        self.wire_alloc.free(wire_at, wire_n);
                    }
                    if light_n > 0 {
                        if self.empty_lights.len() < light_n as usize {
                            self.empty_lights.resize(light_n as usize, GpuLampLight::default());
                        }
                        renderer.write(&ctx.queue, Target::PropLights, light_at as u64 * 64, bytemuck::cast_slice(&self.empty_lights[..light_n as usize]));
                        self.light_alloc.free(light_at, light_n);
                        self.bore_lights.remove(&light_at);
                    }
                    if renderer.look.sky.source_lighting() {
                        renderer.look.sky.set_district_lights(&ctx.queue, k, None);
                    }
                    for l in lamps {
                        self.lamp_src.remove(&l);
                        self.lamp_heads.remove(&l);
                        self.lamp_free.push(l);
                    }
                    self.parked_dirty = true;
                    self.tiles_dirty = true;
                    self.rt_props_dirty = true;
                }
            }
        }
        for k in &self.wanted_scratch {
            if !self.slots.contains_key(k) {
                self.slots.insert(*k, Slot::Requested);
                self.outbox.request(*k);
            }
        }
        self.outbox.flush(&self.pending); // try_lock only
        // a new date (a shot's day): the fine cells' grass colour and flowers were cooked
        // on the old one; drop and re-plant them all (the coarse tiles' trees, shrubs and
        // rock do not depend on the date).
        let epoch = veg_epoch();
        let evict_fine = epoch != self.veg_epoch;
        self.veg_epoch = epoch;
        // planted areas given or taken: only the fine cells they touch are planted again
        let areas = eo_props::ground_plants::areas::revision();
        let since = std::mem::replace(&mut self.areas_seen, areas);
        self.pump_ring(RING_FINE, ctx, renderer, uploads, eye, evict_fine, (since != areas).then_some(since));
        self.pump_ring(RING_MID, ctx, renderer, uploads, eye, false, None);
        let posed_fig = renderer.rt_scene().and_then(|scene| scene.posed_fig_model());
        if let Some(rx) = &self.tiles_rx {
            let mut again = self.held.again([self.alloc.used, self.wire_alloc.used, self.light_alloc.used]).into_iter();
            while let Some(((mut pack, (epoch, drawn_from)), new)) = again.next().map(|p| (p, false)).or_else(|| rx.try_recv().ok().map(|p| (p, true))) {
                if new {
                    eo_render::hitch::count(eo_render::hitch::Event::Arrival, 1);
                    // (`--tree-impostors`) the far trees the tile settles (the estimates leave them as they are)
                    if !pack.far.is_empty() {
                        if let Some(t) = self.ti.as_mut().filter(|t| !t.estimated) {
                            t.exact.extend(pack.far.iter().map(|p| p.0));
                        }
                        match renderer.hlod_trees.get() {
                            Some(ft) => ft.patch(&ctx.queue, &pack.far),
                            None => self.ti_waiting.append(&mut pack.far),
                        }
                    }
                    self.stats.tiles_planned += 1;
                    self.stats.plan_ms_total += pack.ms;
                    self.stats.plan_ms_max = self.stats.plan_ms_max.max(pack.ms);
                }
                let slots = if pack.ring > 0 { &mut self.rings[pack.ring as usize - 1].slots } else { &mut self.slots };
                if !matches!(slots.get(&pack.key), Some(Slot::Requested)) {
                    continue;
                }
                // a fine cell cooked on another date, or before an area on it changed: its
                // re-request is queued.
                if pack.ring == RING_FINE && (epoch != self.veg_epoch || (drawn_from != areas && areas_changed(drawn_from, pack.key))) {
                    continue;
                }
                if new {
                    self.stats.overhead_ms_total += pack.overhead_ms;
                    self.stats.overhead_ms_max = self.stats.overhead_ms_max.max(pack.overhead_ms);
                }
                let used = [self.alloc.used, self.wire_alloc.used, self.light_alloc.used];
                let n = pack.instances.len() as u32;
                let at = if n == 0 { Some(0) } else { self.alloc.alloc(n) };
                let Some(at) = at else {
                    self.errors.extend(self.held.hold(pack, (epoch, drawn_from), used, "instance"));
                    continue;
                };
                // wire segments and lamp lights, ranges of their own arenas.
                let wn = pack.wires.len() as u32;
                let ln = pack.lights.len() as u32;
                let (wat, lat) = (self.wire_alloc.alloc(wn), self.light_alloc.alloc(ln));
                let (Some(wat), Some(lat)) = (wat, lat) else {
                    self.alloc.free(at, n);
                    // (the one that did fit too)
                    self.wire_alloc.free(wat.unwrap_or(0), if wat.is_some() { wn } else { 0 });
                    self.light_alloc.free(lat.unwrap_or(0), if lat.is_some() { ln } else { 0 });
                    let name = match (wat, lat) {
                        (None, None) => "wire and light",
                        (None, _) => "wire",
                        _ => "light",
                    };
                    self.errors.extend(self.held.hold(pack, (epoch, drawn_from), used, name));
                    continue;
                };
                let mut lamps = vec![];
                for (i, live) in pack.lives.drain(..) {
                    let ch = match self.lamp_free.pop() {
                        Some(c) => c,
                        None if self.lamp_next < LAMP_CAPACITY => {
                            self.lamp_next += 1;
                            self.lamp_next - 1
                        }
                        None => continue,
                    };
                    pack.instances[i as usize].lamp = ch;
                    if matches!(live, LiveRef::Vehicle { .. }) {
                        let g = &pack.instances[i as usize];
                        self.lamp_heads.insert(ch, (g.pos, g.yaw, g.scale));
                    }
                    self.lamp_src.insert(ch, live);
                    lamps.push(ch);
                }
                let mut wind_slots = Vec::new();
                let (rt_props, rt_fig) = if renderer.rt_scene_live() && gpu.traced_wind_ready() {
                    tile_rt_sources(&pack.instances, pack.key, pack.ring, at, posed_fig, Some(&mut wind_slots))
                } else if renderer.rt_scene_live() {
                    tile_rt_instances(&pack.instances, pack.key, pack.ring, at, posed_fig)
                } else {
                    (Vec::new(), None)
                };
                let mut writes = vec![];
                let mut finish = vec![];
                queue_prop_instances(&pack.instances, at, rt_fig.as_deref(), &mut writes, &mut finish);
                if wn > 0 {
                    writes.push(Write { target: Target::PropWires, offset: wat as u64 * 32, data: Data::Bytes(bytemuck::cast_slice(&pack.wires).to_vec()) });
                }
                // (marked as the writes are queued, so never later than the GPU has them)
                if pack.lights.iter().any(|l| l.pad[0] == eo_render::structures::TUNNEL_LAMP_FLAG && l.intensity > 0.0) {
                    self.bore_lights.insert(lat);
                }
                if pack.ring == 0 && renderer.look.sky.source_lighting() {
                    // Even a tile with no fixtures replaces the road fallback.
                    // Canceled jobs never publish their finish writes.
                    finish.push(Write {
                        target: Target::DistrictLights { key: pack.key },
                        offset: lat as u64 * 64,
                        data: Data::Bytes(bytemuck::cast_slice(&pack.lights).to_vec()),
                    });
                } else if ln > 0 {
                    writes.push(Write { target: Target::PropLights, offset: lat as u64 * 64, data: Data::Bytes(bytemuck::cast_slice(&pack.lights).to_vec()) });
                }
                eo_render::hitch::mark(eo_render::hitch::Mark::PropsTileQueued, 1);
                let mut wind = None;
                if !writes.is_empty() || !finish.is_empty() {
                    let ring_tag = match pack.ring {
                        RING_FINE => TAG_FINE,
                        RING_MID => TAG_MID,
                        _ => 0,
                    };
                    let tag = TAG_PROPS | ring_tag | tag_of(pack.key);
                    if wind_slots.iter().any(|&slot| slot != u32::MAX) {
                        wind = Some(Box::new(WindUpload { pending: Some(tag), slots: wind_slots }));
                    }
                    let job = Job::new(tag, writes, finish);
                    self.stats.bytes_queued += job.bytes();
                    uploads.push(job);
                }
                let bounds = eo_render::props::PropRegion::from_instances(&pack.instances);
                let wire_bounds = eo_render::props::PropRegion::from_wires(&pack.wires);
                if !rt_props.is_empty() {
                    self.rt_props_dirty = true;
                }
                let signs = if pack.ring == 0 && pack.counts.contains_key(&Model::SignPlate) {
                    pack.instances.iter().enumerate().filter_map(|(i, p)| ReadableSign::from_instance(i as u32, p, &world.js.signs.faces)).collect()
                } else { Vec::new() };
                if pack.ring > 0 { &mut self.rings[pack.ring as usize - 1].slots } else { &mut self.slots }.insert(
                    pack.key,
                    Slot::Resident { at, n, lamps, signs, parked: Arc::new(pack.parked), counts: pack.counts, wire_at: wat, wire_n: wn, light_at: lat, light_n: ln, extra: pack.extra_counts, bounds, wire_bounds, rt_props, rt_fig, wind, fall: Arc::new(pack.fall) },
                );
                if pack.ring == 0 {
                    self.tiles_dirty = true;
                }
                self.parked_dirty = true;
            }
        }
        // Publish current rigid poses before taking either the camera/shadow
        // bounds or the ray roster. Each part keeps its original instance slot.
        self.follow_breakaway(ctx, renderer, uploads, loose);
        gpu.set_loose_parts(self.loose.0.iter().flat_map(|d| d.parts.iter().map(move |p| (d.id, d.at + p.slot))));
        // No resident tile (e.g. high over the city): no props pass runs at all.
        // the high-water marks are the end of the highest resident range
        // (the allocator's `peak` is a count, which a fragmented arena can exceed).
        let (mut end, mut wend, mut lend) = (0u32, 0u32, 0u32);
        let mut street_bounds: Option<eo_render::props::PropRegion> = None;
        let mut wires_bounds: Option<eo_render::props::PropRegion> = None;
        if self.boat_block.1 > 0 {
            end = end.max(self.boat_block.0 + self.boat_block.1);
        }
        if self.yards.block.1 > 0 {
            end = end.max(self.yards.block.0 + self.yards.block.1);
        }
        if self.placed.block.1 > 0 {
            end = end.max(self.placed.block.0 + self.placed.block.1);
        }
        // Snapshot the queue once, only while at least one tile is waiting.
        let mut wind_scanned = false;
        let mut fig_tiles = 0;
        let mut fig_owner = None;
        for s in self.slots.values_mut().chain(self.rings.iter_mut().flat_map(|r| r.slots.values_mut())) {
            if let Slot::Resident { at, n, wire_at, wire_n, light_at, light_n, bounds, wire_bounds, rt_fig, wind, .. } = s {
                if let Some(w) = wind && w.pending.is_some() {
                    if !wind_scanned {
                        WindUpload::snapshot(uploads, &mut self.rt_wind_tags);
                        wind_scanned = true;
                    }
                    self.rt_props_dirty |= w.settle(&self.rt_wind_tags);
                }
                if let Some(fig) = rt_fig {
                    fig_tiles += 1;
                    fig_owner = fig.live(uploads, eye);
                }
                if *n > 0 {
                    end = end.max(*at + *n);
                }
                if *wire_n > 0 {
                    wend = wend.max(*wire_at + *wire_n);
                }
                if *light_n > 0 {
                    lend = lend.max(*light_at + *light_n);
                }
                if let Some(b) = *bounds {
                    street_bounds = Some(match street_bounds {
                        Some(a) => a.union(b),
                        None => b,
                    });
                }
                if let Some(wb) = *wire_bounds {
                    wires_bounds = Some(match wires_bounds {
                        Some(a) => a.union(wb),
                        None => wb,
                    });
                }
            }
        }
        gpu.set_high_water(end);
        gpu.set_wire_high_water(wend);
        // (placed plants count in both classes: a yard model reaches farther than a street one)
        let with_placed = |region: Option<eo_render::props::PropRegion>| match (region, self.placed.bounds) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (a, b) => a.or(b),
        };
        gpu.set_resident_bounds(eo_render::props::ResidentPropBounds {
            street: with_placed(street_bounds),
            yards: with_placed(self.yards_bounds),
            boats: self.boat_bounds.map(|bounds| self.boat_motion.as_ref().map_or(bounds, |boats| boats.bounds(bounds))),
            wires: wires_bounds,
        });
        // the city lights take these tiles' lamps; the fallback placement stands down in them.
        if self.tiles_dirty {
            if !renderer.look.sky.source_lighting() {
                renderer.look.sky.set_props_tiles(&ctx.queue, self.slots.iter().filter(|(_, s)| matches!(s, Slot::Resident { .. })).map(|(k, _)| *k));
            }
            self.tiles_dirty = false;
        }
        canopy_feed::pump(ctx, &renderer.look, eye); // (`--canopy-light`) the crowns' map round the eye
        renderer.look.sky.set_tunnel_prop_lamps(!self.bore_lights.is_empty());
        if self.light_count_written != Some(lend) {
            gpu.set_light_count(&ctx.queue, lend);
            self.light_count_written = Some(lend);
        }
        self.stats.peak_slots = self.stats.peak_slots.max(end);
        self.stats.peak_wire_slots = self.stats.peak_wire_slots.max(wend);
        self.stats.peak_light_slots = self.stats.peak_light_slots.max(lend);
        // Lamp channels on the simulation clock.
        self.clock += dt;
        let t = sim_time.unwrap_or(self.clock);
        gpu.set_time(t); // the wind runs on the simulation clock
        // (`--leaf-fall`) the trees nearest the camera the leaves fall from, at the season's rates
        if gpu.leaf_fall_on() {
            let list = fall_trees(&self.slots, eye, eo_look::sun::day_of_year());
            if list != self.fall_written {
                gpu.set_fall_trees(&ctx.queue, &list);
                self.fall_written = list;
            }
        }
        let t = t + signal_clock_offset();
        let timing = self.source.as_ref().map(|s| s.timing.clone());
        let len = self.lamp_next as usize;
        self.lamp_words.resize(len, 3);
        for (&ch, src) in &self.lamp_src {
            self.lamp_words[ch as usize] = match src {
                LiveRef::Dark => 3,
                LiveRef::Vehicle { j, axis } => j.aspect_at(*axis, t) as u32 ^ 0, // 0 red, 1 amber, 2 green
                LiveRef::Pedestrian { j, crossed, length } => match (crossed, &timing) {
                    (Some(c), Some(tm)) => match eo_sim::signals::ped_indication(j, *c, t, *length, tm) {
                        3 => 2,
                        2 => (t.fract() < 0.5) as u32,
                        _ => 1,
                    },
                    _ => 0,
                },
            };
        }
        if len > 0 && self.lamp_words != self.last_lamp_words {
            gpu.write_lamps(&ctx.queue, &self.lamp_words);
            self.last_lamp_words.clone_from(&self.lamp_words);
        }
        if renderer.look.sky.options().signal_spill {
            // (`--signal-spill`) the lit lens of each vehicle signal head near the eye as a light
            // (eo-render sky.rs `set_signal_lights`): the signal head GLB's lenses stand 0.35 m
            // apart down its face (red, yellow, green), on its +z face.
            let mut lenses: Vec<(f32, ([f32; 3], [f32; 3], u32))> = self
                .lamp_heads
                .iter()
                .filter_map(|(ch, (pos, yaw, scale))| {
                    let aspect = *self.lamp_words.get(*ch as usize)?;
                    if aspect > 2 {
                        return None;
                    }
                    let d = (Vec3::from(*pos) - eye).length();
                    if d > SIGNAL_SPILL_NEAR_M {
                        return None;
                    }
                    let (sn, cs) = yaw.sin_cos();
                    let rot = |v: [f32; 3]| [v[0] * cs + v[2] * sn, v[1], -v[0] * sn + v[2] * cs];
                    let off = rot([0.0, SIGNAL_LENS_Y_M[aspect as usize] * scale[1], SIGNAL_LENS_Z_M * scale[2]]);
                    let axis = Vec3::from(rot([0.0, -0.05, 1.0])).normalize().to_array();
                    Some((d, ([pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]], axis, aspect)))
                })
                .collect();
            lenses.sort_by(|a, b| a.0.total_cmp(&b.0));
            let lenses: Vec<_> = lenses.into_iter().map(|(_, l)| l).collect();
            renderer.look.sky.set_signal_lights(&ctx.queue, &lenses);
        }
        self.stats.lamp_channels = self.lamp_src.len();
        if let Some(scene) = renderer.rt_scene() {
            let owner = fig_owner.filter(|(_, p)| fig_tiles == 1 && Some(p.model) == posed_fig);
            let refresh = self.rt_props_dirty || owner != self.rt_last_fig || self.rt_last_eye.is_none_or(|e| e.distance_squared(eye) > 4.0);
            let moved = self.boat_motion.as_ref().is_some_and(|boats| boats.update_ray_poses(&mut self.rt_boats, refresh));
            if refresh || moved {
                self.rt_scratch.clear();
                self.rt_wind_slots.clear();
                let pose_wind = gpu.traced_wind_ready();
                let r2 = eo_render::rt_scene::RT_PROP_RADIUS_M * eo_render::rt_scene::RT_PROP_RADIUS_M;
                for s in self.slots.values().chain(self.rings.iter().flat_map(|r| r.slots.values())) {
                    if let Slot::Resident { rt_props, wind, .. } = s {
                        for (i, p) in rt_props.iter().enumerate() {
                            if (Vec3::from(p.pos) - eye).length_squared() <= r2 {
                                self.rt_scratch.push(*p);
                                if pose_wind {
                                    self.rt_wind_slots.push(wind.as_ref().map_or(u32::MAX, |w| w.slot(i)));
                                }
                            }
                        }
                    }
                }
                for p in self.rt_boats.iter().chain(self.rt_yards.iter()) {
                    if (Vec3::from(p.pos) - eye).length_squared() <= r2 {
                        self.rt_scratch.push(*p);
                    }
                }
                if let Some((_, instance)) = owner {
                    self.rt_scratch.push(instance);
                }
                for (i, p) in self.placed.rt.iter().enumerate() {
                    if (Vec3::from(p.pos) - eye).length_squared() <= r2 {
                        // (the wind slots stay in step with the instances)
                        if pose_wind {
                            self.rt_wind_slots.resize(self.rt_scratch.len(), u32::MAX);
                            self.rt_wind_slots.push(self.placed.rt_slots.get(i).copied().unwrap_or(u32::MAX));
                        }
                        self.rt_scratch.push(*p);
                    }
                }
                if pose_wind {
                    // Boats, fences and the dedicated fig never borrow a wind slot.
                    self.rt_wind_slots.resize(self.rt_scratch.len(), u32::MAX);
                    scene.sync_props_with_leaf_slots(eye, &self.rt_scratch, owner, &self.rt_wind_slots);
                } else if posed_fig.is_some() || self.rt_last_fig.is_some() {
                    scene.sync_props_with_fig(eye, &self.rt_scratch, owner);
                } else {
                    scene.sync_props(eye, &self.rt_scratch);
                }
                self.rt_last_fig = owner;
                self.rt_props_dirty = false;
                self.rt_last_eye = Some(eye);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.pump_ms_max = self.stats.pump_ms_max.max(ms);
    }

    fn follow_breakaway(&mut self, ctx: &GpuContext, renderer: &Renderer, uploads: &UploadQueue, loose: &[LoosePose]) {
        if loose.is_empty() && self.loose.0.is_empty() {
            return;
        }
        let Some(solids) = crate::solids::prop_solids().get() else { return };
        let mut writes = vec![];
        self.rt_props_dirty |= self.loose.follow(&mut self.slots, loose, |key, i| solids.drawn(key, i), |key| uploads.pending_tag(TAG_PROPS | tag_of(key)), &mut writes);
        for (slot, g) in &writes {
            renderer.write_prop_poses(&ctx.queue, u64::from(*slot) * 48, bytemuck::bytes_of(g));
        }
    }

    /// A vegetation ring's requests, and its cells gone freed: the fine ring
    /// (32 m grass cells within `FINE_LOAD_M` of the eye, dropped past
    /// `FINE_DROP_M`), the mid ring (128 m tiles of hill rock from the props
    /// tiles' reach out to `MID_LOAD_M`, dropped past `MID_DROP_M` or once well
    /// inside the props tiles, which plant the same rocks).
    fn pump_ring(&mut self, ring: u8, ctx: &GpuContext, renderer: &Renderer, uploads: &mut UploadQueue, eye: Vec3, evict_all: bool, touched_since: Option<u32>) {
        let Some(veg) = self.veg.clone() else { return };
        let fine = ring == RING_FINE;
        if (fine && !veg.switches.ground_cover && !eo_props::ground_plants::any()) || (!fine && !hill_rock::props_rock_enabled(&veg)) {
            return;
        }
        let r = &mut self.rings[ring as usize - 1];
        let c = if fine { vegetation::FINE_CELL_M as f32 } else { eo_street::STREET_TILE_M as f32 };
        let (load, drop) = if fine { (vegetation::FINE_LOAD_M, vegetation::FINE_DROP_M) } else { { let [l, d] = hill_rock::mid_reach_m(); (l, d) } };
        let reach = (drop / c).ceil() as i32 + 1;
        let (cx, cz) = ((eye.x / c).floor() as i32, (eye.z / c).floor() as i32);
        r.wanted_scratch.clear();
        let drop2 = drop * drop;
        for tz in cz - reach..=cz + reach {
            let z0 = tz as f32 * c;
            let dz = (z0 - eye.z).max(eye.z - (z0 + c)).max(0.0);
            let dz2 = dz * dz;
            if dz2 > drop2 {
                continue;
            }
            for tx in cx - reach..=cx + reach {
                let x0 = tx as f32 * c;
                let dx = (x0 - eye.x).max(eye.x - (x0 + c)).max(0.0);
                let h2 = dx * dx + dz2;
                if h2 > drop2 {
                    continue;
                }
                let k = (tx, tz);
                let want = if fine {
                    let gy = veg.fine_center(k).unwrap_or(eye.y as f64) as f32;
                    let d = h2.sqrt().hypot((eye.y - gy).abs());
                    if d > drop {
                        false
                    } else if d <= load || r.slots.contains_key(&k) {
                        let (x0d, z0d) = (tx as f64 * c as f64, tz as f64 * c as f64);
                        [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].iter().any(|(u, v)| veg.fast_height(x0d + u * c as f64, z0d + v * c as f64).is_some_and(|y| y > eo_water::SEA_LEVEL_Y + 0.3))
                    } else {
                        false
                    }
                } else {
                    if !veg.tiles.contains(&k) {
                        continue;
                    }
                    let d = tile_distance_3d(k, eye, |x, z| veg.grid.height(x as f64, z as f64).unwrap_or(0.0) as f32);
                    // from just inside the props tiles' reach (an overlap of identical rocks while they hand over).
                    (d > LOAD_M - 20.0 && d <= load) || (d > LOAD_M - 60.0 && d <= drop && r.slots.contains_key(&k))
                };
                if want {
                    r.wanted_scratch.insert(k);
                }
            }
        }
        let tag_bit = if fine { TAG_FINE } else { TAG_MID };
        const RING_EVICTIONS_PER_FRAME: usize = 16;
        let touched = |k: &Key| touched_since.is_some_and(|since| areas_changed(since, *k));
        let gone_all: Vec<Key> = r.slots.keys().filter(|k| evict_all || !r.wanted_scratch.contains(k) || touched(k)).copied().collect();
        if !gone_all.is_empty() {
            let mut resident_budget = if evict_all { usize::MAX } else { RING_EVICTIONS_PER_FRAME };
            let mut gone = Vec::with_capacity(gone_all.len().min(RING_EVICTIONS_PER_FRAME + 8));
            for k in gone_all {
                // (a cell an area touches goes at once: it would stay as it was)
                let is_res = matches!(r.slots.get(&k), Some(Slot::Resident { .. }));
                if is_res && !touched(&k) {
                    if resident_budget == 0 {
                        self.evicting = true;
                        continue;
                    }
                    resident_budget -= 1;
                }
                gone.push(k);
            }
            let gone_set: HashSet<Key> = gone.iter().copied().collect();
            self.held.cancel(ring, &gone_set);
            for k in &gone_set {
                r.outbox.cancel(*k);
            }
            uploads.cancel(|tag| tag & TAG_PROPS == 0 || tag & tag_bit == 0 || tag & (eo_render::kit::TAG_KIT | eo_render::street::TAG_STREET | (1 << 60) | (1 << 61)) != 0 || !gone_set.contains(&untag(tag)));
            for k in gone {
                if let Some(Slot::Resident { at, n, .. }) = r.slots.remove(&k) {
                    if n > 0 {
                        self.held.freed = true;
                        if self.empty_instances.len() < n as usize {
                            self.empty_instances.resize(n as usize, EMPTY);
                        }
                        renderer.write(&ctx.queue, Target::PropInstances, at as u64 * 48, bytemuck::cast_slice(&self.empty_instances[..n as usize]));
                        self.alloc.free(at, n);
                        self.rt_props_dirty = true;
                    }
                }
            }
        }
        for k in &r.wanted_scratch {
            if !r.slots.contains_key(k) {
                r.slots.insert(*k, Slot::Requested);
                r.outbox.request(*k);
            }
        }
        r.outbox.flush(&r.pending); // try_lock only
    }

    /// The sea the boats float on (the physics floats its bodies on the same), once built.
    pub fn boat_sea(&self) -> Option<std::sync::Arc<eo_player::harbour::Sea>> {
        self.boat_motion.as_ref().and_then(|b| b.sea())
    }

    /// The poses the physics' boat bodies have this frame (eo-player `Harbour::poses`).
    pub fn set_boat_physics(&mut self, poses: Vec<(usize, glam::DVec3, glam::DQuat)>, is_unmoored: impl Fn(usize) -> bool) {
        if let Some(b) = self.boat_motion.as_mut() {
            b.set_physics(poses, is_unmoored);
        }
    }

    /// Set the props clock (the boats' motion, the trees' sway) for the frames that
    /// follow without a simulation time (the bench's `EO_CAPTURE_PROPS_CLOCK_STEP`).
    pub fn set_clock(&mut self, t: f64) {
        self.clock = t;
    }

    pub(crate) fn clock(&self) -> f64 {
        self.clock
    }

    pub fn parked_spec(&self, name: &str) -> Option<&eo_props::data::VehicleSpec> {
        self.world.as_ref()?.js.spec(name)
    }

    /// The parked cars to draw this frame, nearest first within the JS rings'
    /// radii and caps, as agent instances (rebuilt when the camera moved 4 m
    /// or tiles changed).
    /// (`--npc-life`) The loaded props world (when ready), for its legal kerb stalls.
    pub fn props_world(&self) -> Option<Arc<PropsWorld>> {
        self.world.clone()
    }

    /// (`--npc-life`) The legal kerb stalls residents' cars hold now; the parked
    /// cars are rebuilt only when the set changes (never without the switch).
    /// The player's car is put at (x, z) heading `yaw`, `length` by `width` m: the parked cars in
    /// that place stand down, drawn and solid, for the run.
    pub fn stand_down(&mut self, x: f64, z: f64, yaw: f64, length: f64, width: f64) {
        self.stand_down.push(eo_props::parking_rules::vehicle_footprint(length, width, x, z, yaw, 0.4));
        self.parked_dirty = true;
    }

    pub fn set_occupied_stalls(&mut self, stalls: &HashSet<u64>) {
        if self.occupied_stalls != *stalls {
            self.occupied_stalls.clone_from(stalls);
            self.parked_dirty = true;
        }
    }

    /// Force fresh ring picks at a live/shot handoff even when the eyes
    /// differ by less than four metres and the tenant set did not change.
    /// Taken stalls still belong to the player across this boundary.
    pub(crate) fn reset_shot_parking(&mut self, stalls: &HashSet<u64>) {
        self.set_occupied_stalls(stalls);
        self.parked_cam = None;
        self.parked_dirty = true;
        self.parked.clear();
    }

    pub(crate) fn take_parked(&mut self, id: u64) {
        self.taken_parked.insert(id);
        self.parked.retain(|car| crate::agents::parked_id(car) != id);
        self.parked_dirty = true;
    }

    pub fn parked_agents(&mut self, lib: Option<&eo_agents::library::Library>, eye: Vec3) -> &[eo_agents::GpuAgent] {
        let Some(lib) = lib else {
            self.parked.clear();
            return &self.parked;
        };
        if !self.on {
            self.parked.clear();
            return &self.parked;
        }
        let moved = self.parked_cam.is_none_or(|c| (c - eye).length() > 4.0);
        if !(moved || self.parked_dirty) {
            return &self.parked;
        }
        self.parked_cam = Some(eye);
        self.parked_dirty = false;
        if self.world.is_none() {
            return &self.parked;
        }
        if self.slots.is_empty() || self.vehicle_rings.is_empty() {
            self.parked.clear();
            return &self.parked;
        }
        let ring = &self.vehicle_rings;
        let far = ring.last().map(|r| r.0).unwrap_or(0.0);
        let mut cars: Vec<(f64, &GroundedParkedCar)> = vec![];
        for s in self.slots.values() {
            if let Slot::Resident { parked, .. } = s {
                for g in parked.iter() {
                    let c = &g.car;
                    if !self.occupied_stalls.is_empty() && self.occupied_stalls.contains(&c.stall_id) {
                        continue; // (`--npc-life`) a resident's car holds this stall
                    }
                    if !self.stand_down.is_empty() {
                        // (a parked car's size, taken generously)
                        let there = eo_props::parking_rules::vehicle_footprint(4.9, 2.0, c.pos[0], c.pos[2], c.yaw, 0.0);
                        if self.stand_down.iter().any(|put| eo_props::parking_rules::quads_overlap(put, &there)) {
                            continue;
                        }
                    }
                    let d = ((c.pos[0] - eye.x as f64).powi(2) + (c.pos[2] - eye.z as f64).powi(2)).sqrt();
                    if d <= far {
                        cars.push((d, g));
                    }
                }
            }
        }
        cars.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Ring caps, nearest first: at most the ring's cap inside each radius (cumulative).
        // (`--lot-cars`) the car parks' cars have a budget of their own, `LOT_RING_SHARE`
        // times the kerbs' in each ring, so a lot full of cars does not empty the kerbs.
        let mut out = vec![];
        let mut taken = 0usize;
        let mut lot_taken = 0usize;
        let mut cap = 0usize;
        let mut ri = 0;
        let veh_scale = eo_data::groundscale::vehicles() as f32;
        for (d, g) in cars {
            let c = &g.car;
            while ri < ring.len() && d > ring[ri].0 {
                ri += 1;
            }
            if ri >= ring.len() {
                break;
            }
            cap = cap.max(ring[..=ri].iter().map(|r| r.1).sum());
            let in_lot = c.entry == eo_props::lots::LOT_ENTRY;
            if in_lot && lot_taken >= cap * LOT_RING_SHARE || !in_lot && taken >= cap {
                continue;
            }
            let Some(model) = parked_model(lib, &c.spec) else { continue };
            out.push(eo_agents::GpuAgent {
                pos: [c.pos[0] as f32, g.y, c.pos[2] as f32],
                model,
                rot: g.rot,
                color: parked_color(c),
                flags: eo_agents::CAR_EMPTY,
                anim: 0.0,
                steer: 0.0,
                speed: 0.0,
                scale: veh_scale, // the trial's visual vehicle scale, 1.0 unless set
                clip_phase: 0.0,
                clip: 0,
            });
            if in_lot {
                lot_taken += 1;
            } else {
                taken += 1;
            }
        }
        // (`--gas-station`) Append grounded station fueling/charging vehicles when within draw range.
        for g in &self.gas_station_cars {
            let c = &g.car;
            let d = ((c.pos[0] - eye.x as f64).powi(2) + (c.pos[2] - eye.z as f64).powi(2)).sqrt();
            if d > far {
                continue;
            }
            let Some(model) = parked_model(lib, &c.spec) else { continue };
            out.push(eo_agents::GpuAgent {
                pos: [c.pos[0] as f32, g.y, c.pos[2] as f32],
                model,
                rot: g.rot,
                color: parked_color(c),
                flags: eo_agents::CAR_EMPTY,
                anim: 0.0,
                steer: 0.0,
                speed: 0.0,
                scale: veh_scale,
                clip_phase: 0.0,
                clip: 0,
            });
        }
        if !self.taken_parked.is_empty() {
            out.retain(|car| !self.taken_parked.contains(&crate::agents::parked_id(car)));
        }
        self.parked = out;
        self.stats.parked_submitted = self.parked.len();
        &self.parked
    }

    pub(crate) fn boat_inventory(&self) -> crate::boats::Inventory {
        let poses = self.boat_motion.as_ref().map_or(&[][..], |boats| boats.poses());
        self.stats.fleet.inventory(self.boat_block_ready, self.rt_boats.iter().map(|b| b.model), poses)
    }

    /// Use the same slots as the live survey. A requested tile has no evidence yet.
    pub(crate) fn has_resident_tile(&self) -> bool {
        self.slots.values().chain(self.rings.iter().flat_map(|r| r.slots.values()))
            .any(|slot| matches!(slot, Slot::Resident { .. }))
    }

    pub fn resident_counts(&self) -> HashMap<String, usize> {
        let mut by = HashMap::new();
        for s in self.slots.values().chain(self.rings.iter().flat_map(|r| r.slots.values())) {
            if let Slot::Resident { counts, extra, .. } = s {
                for (m, n) in counts {
                    *by.entry(format!("{m:?}")).or_insert(0) += n;
                }
                for (m, n) in extra {
                    *by.entry(m.to_string()).or_insert(0) += n;
                }
            }
        }
        by
    }
}

impl Drop for PropsRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

pub(crate) fn configure_parking_placement(p2: Props2Args) {
    // Cabinet ownership also controls the furniture mix at signals.
    // The drawn hydrants from that same walk constrain legal parking.
    eo_props::overhead::set_one_cabinet(p2.one_cabinet && p2.overhead);
    eo_props::furniture::set_surveyed_first(p2.surveyed_furniture);
    eo_props::furniture::set_poster_hoardings(p2.poster_hoardings);
    eo_props::wall_meter::set_enabled(p2.wall_meter_model && p2.furniture);
    eo_props::overhead::set_lamp_standards(p2.shared_poles && p2.furniture && p2.overhead);
    eo_props::overhead::set_joint_dedupe(p2.joint_dedupe);
    eo_props::signs::set_merge_posts(p2.sign_post_merge);
    // the street trees' switches (`--tree-keep`, `--tree-sizes`, `--tree-species`), read
    // when the furniture is installed.
    eo_props::furniture::set_tree_keep(p2.tree_keep);
    eo_props::furniture::set_tree_sizes(p2.tree_sizes);
    eo_props::furniture::set_tree_species(p2.tree_species);
    // the species table and the size corrections (`--species-table`, `--allometry-fix`,
    // `--young-trees`), read with them.
    eo_props::furniture::set_species_table(p2.species_table);
    eo_props::furniture::set_allometry_fix(p2.allometry_fix);
    eo_props::furniture::set_young_trees(p2.young_trees);
    // (`--tree-walk-room`) a list tree's through route over the drawn footway behind the band.
    eo_props::furniture::set_tree_walk_room(p2.tree_walk_room);
    eo_props::furniture::set_steady_far_trees(p2.steady_far_trees);
}

/// Front axle z (`> 0`), rear axle z (`< 0`), and half track width (`> 0`) in world
/// metres for a parked vehicle's `VehicleSpec` (falling back to typical sedan spacing).
pub(crate) fn parked_wheel_footprint(spec: Option<&eo_props::data::VehicleSpec>, scale: f64) -> (f64, f64, f64) {
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    if let Some(s) = spec {
        let half_base = if s.length.is_finite() && s.length > 1.0 { 0.30 * s.length } else { 1.4 };
        let half_track = if s.width.is_finite() && s.width > 0.8 { 0.42 * s.width } else { 0.78 };
        (half_base * scale, -half_base * scale, half_track * scale)
    } else {
        (1.4 * scale, -1.4 * scale, 0.78 * scale)
    }
}

/// Ground a parked vehicle onto the sloped carriageway beneath its four wheels, returning
/// `(datum_y, rot)` where `rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch) * Quat::from_rotation_z(roll)`
/// matches `eo_agents`' body frame (`+Y` up, `+Z` nose, `+X` left, tyres touching `y = 0`).
///
/// Only carriageway samples (`carriageway_near`) within a continuous grade bound are used
/// so a wheel close to a curb never steps up onto the raised sidewalk and tips the car.
/// (`--lot-cars`) The car parks' parked cars may fill this many times the kerbs'
/// ring caps (`vehicleRings`), on a budget of their own: a perf budget, set so
/// a large lot reads full within the near rings (its stalls hold about 280 cars
/// within 80 m of a corner at 64 % occupancy), to be trimmed if the bench's
/// lot path says so.
const LOT_RING_SHARE: usize = 4;

pub(crate) fn parked_car_pose(
    x: f64,
    ref_y: f64,
    z: f64,
    yaw: f64,
    z_front: f64,
    z_rear: f64,
    half_track: f64,
    carriageway_at: impl Fn(f64, f64, f64) -> Option<f64>,
) -> (f64, glam::Quat) {
    const MAX_PITCH_RAD: f64 = 0.45; // ~26 deg (covers SF's steepest hills)
    const MAX_ROLL_RAD: f64 = 0.22; // ~12.6 deg (covers steep cross-streets & crown)
    let wheelbase = (z_front - z_rear).max(0.5);
    let track = (2.0 * half_track).max(0.4);
    let (sy, cy) = yaw.sin_cos();
    // Body +Z (nose) -> (sin yaw, cos yaw); body +X (left) -> (cos yaw, -sin yaw).
    let fwd = [sy, cy];
    let left = [cy, -sy];

    let max_dh = (wheelbase * 0.55 + 0.20).max(0.5);
    let sample = |px: f64, pz: f64, near_y: f64| -> Option<f64> {
        carriageway_at(px, pz, near_y).filter(|&h| h.is_finite() && (h - near_y).abs() <= max_dh)
    };

    let y_mid = sample(x, z, ref_y).unwrap_or(ref_y);

    // Front and rear axle centerline heights on the carriageway.
    let (fx, fz) = (x + fwd[0] * z_front, z + fwd[1] * z_front);
    let (rx, rz) = (x + fwd[0] * z_rear, z + fwd[1] * z_rear);
    let y_fc = sample(fx, fz, y_mid);
    let y_rc = sample(rx, rz, y_mid);

    // Four wheel contact patch samples (left = +X, right = -X).
    let y_fl = sample(fx + left[0] * half_track, fz + left[1] * half_track, y_fc.unwrap_or(y_mid));
    let y_fr = sample(fx - left[0] * half_track, fz - left[1] * half_track, y_fc.unwrap_or(y_mid));
    let y_rl = sample(rx + left[0] * half_track, rz + left[1] * half_track, y_rc.unwrap_or(y_mid));
    let y_rr = sample(rx - left[0] * half_track, rz - left[1] * half_track, y_rc.unwrap_or(y_mid));

    // Axle heights: prefer mean of both wheels when both lie on the carriageway, else centerline
    // (never average an asymmetric single wheel onto an axle without cross-slope cancellation).
    let axle_y = |yl: Option<f64>, yr: Option<f64>, yc: Option<f64>| -> Option<f64> {
        match (yl, yr, yc) {
            (Some(a), Some(b), _) => Some(0.5 * (a + b)),
            (_, _, Some(c)) => Some(c),
            (Some(a), None, None) => Some(a),
            (None, Some(b), None) => Some(b),
            (None, None, None) => None,
        }
    };
    let y_front = axle_y(y_fl, y_fr, y_fc);
    let y_rear = axle_y(y_rl, y_rr, y_rc);

    let (y_datum, pitch) = match (y_front, y_rear) {
        (Some(yf), Some(yr)) => {
            let p = ((yf - yr) / wheelbase).atan().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            // Exact height of the front-rear axle line at local z = 0.
            let y0 = (yr * z_front - yf * z_rear) / wheelbase;
            (y0, p)
        }
        (Some(yf), None) => {
            let p = ((yf - y_mid) / z_front.abs().max(0.25)).atan().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            (y_mid, p)
        }
        (None, Some(yr)) => {
            let p = ((y_mid - yr) / z_rear.abs().max(0.25)).atan().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
            (y_mid, p)
        }
        (None, None) => (y_mid, 0.0),
    };

    // Lateral cross-slope (positive roll lifts local +X / left side).
    // When both left & right wheels on an axle are on the carriageway, use their full-track delta;
    // if the curb-side wheels step off the carriageway onto the kerb, derive cross-slope cleanly
    // from the street-side wheel relative to the carriageway centerline.
    let mut lat_slope_sum = 0.0;
    let mut lat_count = 0.0;
    for (yl, yr, yc) in [(y_fl, y_fr, y_fc), (y_rl, y_rr, y_rc)] {
        match (yl, yr, yc) {
            (Some(a), Some(b), _) => {
                lat_slope_sum += (a - b) / track;
                lat_count += 1.0;
            }
            (Some(a), None, Some(c)) => {
                lat_slope_sum += (a - c) / half_track;
                lat_count += 1.0;
            }
            (None, Some(b), Some(c)) => {
                lat_slope_sum += (c - b) / half_track;
                lat_count += 1.0;
            }
            _ => {}
        }
    }
    let roll = if lat_count > 0.0 {
        let slope = lat_slope_sum / lat_count;
        (slope / pitch.cos().max(0.5)).atan().clamp(-MAX_ROLL_RAD, MAX_ROLL_RAD)
    } else {
        0.0
    };

    let rot = glam::Quat::from_rotation_y(yaw as f32)
        * glam::Quat::from_rotation_x(-pitch as f32)
        * glam::Quat::from_rotation_z(roll as f32);
    (y_datum, rot)
}

fn tag_of(k: Key) -> u64 {
    ((k.0 as u32 as u64 & 0xffff) << 16) | (k.1 as u32 as u64 & 0xffff)
}

fn untag(tag: u64) -> Key {
    (((tag >> 16) & 0xffff) as u16 as i16 as i32, (tag & 0xffff) as u16 as i16 as i32)
}

/// 3D distance from the eye to the tile's ground rectangle (y = 0 plane is
/// near enough: the city's ground is within a few hundred metres of it).
/// 3D distance from the eye to the tile's ground at the rectangle's point nearest
/// the eye, less the tallest prop's reach (15 m) vertically.
fn tile_distance_3d(k: Key, eye: Vec3, ground: impl Fn(f32, f32) -> f32) -> f32 {
    let t = eo_street::STREET_TILE_M as f32;
    let (x0, z0) = (k.0 as f32 * t, k.1 as f32 * t);
    let (nx, nz) = (eye.x.clamp(x0, x0 + t), eye.z.clamp(z0, z0 + t));
    let (dx, dz) = (nx - eye.x, nz - eye.z);
    let g = ground(nx, nz);
    let dy = ((eye.y - g).abs() - 15.0).max(0.0);
    (dx * dx + dz * dz + dy * dy).sqrt()
}

/// a tile's box for the view test: its square, from the lowest
/// ground at its corners and centre to 25 m over the highest (poles, trees).
fn tile_box(k: Key, ground: impl Fn(f32, f32) -> f32) -> (Vec3, Vec3) {
    let t = eo_street::STREET_TILE_M as f32;
    let (x0, z0) = (k.0 as f32 * t, k.1 as f32 * t);
    let gs = [ground(x0, z0), ground(x0 + t, z0), ground(x0, z0 + t), ground(x0 + t, z0 + t), ground(x0 + t / 2.0, z0 + t / 2.0)];
    let (lo, hi) = (gs.iter().copied().fold(f32::MAX, f32::min), gs.iter().copied().fold(f32::MIN, f32::max));
    (Vec3::new(x0, lo - 2.0, z0), Vec3::new(x0 + t, hi + 25.0, z0 + t))
}

fn tile_distance(k: Key, eye: Vec3) -> f32 {
    let t = eo_street::STREET_TILE_M as f32;
    let (x0, z0) = (k.0 as f32 * t, k.1 as f32 * t);
    let dx = (x0 - eye.x).max(eye.x - (x0 + t)).max(0.0);
    let dz = (z0 - eye.z).max(eye.z - (z0 + t)).max(0.0);
    let dy = (eye.y - 60.0).abs().max(0.0) * if eye.y > 400.0 { 1.0 } else { 0.0 };
    (dx * dx + dz * dz + dy * dy).sqrt()
}

/// 3D distance from the eye to a fine cell's ground square (the eye's height over the sea level as the vertical).
fn fine_distance(k: Key, eye: Vec3) -> f32 {
    let c = vegetation::FINE_CELL_M as f32;
    let (x0, z0) = (k.0 as f32 * c, k.1 as f32 * c);
    let dx = (x0 - eye.x).max(eye.x - (x0 + c)).max(0.0);
    let dz = (z0 - eye.z).max(eye.z - (z0 + c)).max(0.0);
    (dx * dx + dz * dz).sqrt()
}

/// What a fine cell's planting depends on besides the place: the season
/// model's grass colour (`eo_look::season::current`, in 64 steps) and the
/// bloom (`vegetation::bloom` on the sun's day, in 16 steps). A fine cell is
/// cooked again when it changes (`PropsRuntime::pump`).
fn veg_epoch() -> u32 {
    // (the ground plants' bloom follows the day; nothing with their switches off.)
    // (the last term is 0 while no setting the cells are planted by is set)
    veg_epoch_on(eo_look::sun::day_of_year(), eo_landmarks::vegetation::gg3()) ^ ground_plants::epoch() ^ eo_render::veg_family::catalog::plant_settings::planting_epoch()
}

/// Whether a planted area on fine cell `key` changed after the areas' revision `since`.
fn areas_changed(since: u32, key: Key) -> bool {
    let c = vegetation::FINE_CELL_M;
    let (x, z) = (f64::from(key.0) * c, f64::from(key.1) * c);
    eo_props::ground_plants::areas::changed_since(since, [x, z, x + c, z + c])
}

fn veg_epoch_on(day: f64, g3: eo_landmarks::vegetation::Gg3) -> u32 {
    let season = (eo_look::season::dryness(day).clamp(0.0, 1.0) * 64.0).round() as u32;
    let bloom = (eo_landmarks::vegetation::bloom(day, g3).clamp(0.0, 1.0) * 16.0).round() as u32;
    season * 17 + bloom
}

/// Plant one fine cell (grass, tufts, wildflowers) as instances (worker thread).
fn cook_fine(world: &PropsWorld, facts: &LibFacts, key: Key) -> TilePack {
    let veg = facts.veg.as_deref();
    let t0 = Instant::now();
    let mut instances = vec![];
    let mut extra_counts: HashMap<&'static str, usize> = HashMap::new();
    // (with the ground plants on the ring runs without the ground cover too: its grass only with it.)
    if let Some(v) = veg.filter(|v| v.switches.ground_cover) {
        let c = vegetation::FINE_CELL_M;
        let (x0, z0) = (key.0 as f64 * c, key.1 as f64 * c);
        let day = eo_look::sun::day_of_year();
        let mut plants = vec![];
        eo_landmarks::vegetation::plant_fine_with(x0, z0, x0 + c, z0 + c, &|x, z| v.site(x, z), day, v.switches, &v.extra(), &mut plants);
        if eo_landmarks::ground_cover::corridor_grass() {
            let cover = eo_landmarks::ground_cover::installed();
            let sw = &world.street;
            let vacant_site = |x: f64, z: f64| -> Option<(f64, [f32; 2], bool)> {
                if sw.buildings.contains(x, z)
                    || sw.paved_at(x, z).is_some()
                    || eo_props::embarcadero_props::in_ferry_plaza_exclusion(x, z)
                {
                    return None;
                }
                if cover.is_some_and(|gc| gc.tone_name_at(x, z).is_some_and(|t| matches!(t, "grass" | "water" | "court" | "playSurface"))) {
                    return None;
                }
                // Keep 0.36 m clearance from paved sidewalks/curbs/roadways and buildings.
                for (dx, dz) in [(0.36, 0.0), (-0.36, 0.0), (0.0, 0.36), (0.0, -0.36)] {
                    if sw.paved_at(x + dx, z + dz).is_some() || sw.buildings.contains(x + dx, z + dz) {
                        return None;
                    }
                }
                let y = world.ground(x, z);
                if !y.is_finite() || y <= eo_water::SEA_LEVEL_Y + 0.5 {
                    return None;
                }
                let d = 0.4;
                let gx = ((world.ground(x + d, z) - world.ground(x - d, z)) / (2.0 * d)).clamp(-0.5, 0.5) as f32;
                let gz = ((world.ground(x, z + d) - world.ground(x, z - d)) / (2.0 * d)).clamp(-0.5, 0.5) as f32;
                let near_edge = [0.65, 1.45, 2.20].into_iter().any(|r| {
                    [(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r), (r * 0.71, r * 0.71), (-r * 0.71, r * 0.71), (r * 0.71, -r * 0.71), (-r * 0.71, -r * 0.71)]
                        .into_iter()
                        .any(|(dx, dz)| sw.paved_at(x + dx, z + dz).is_some() || sw.buildings.contains(x + dx, z + dz))
                });
                Some((y, [gx, gz], near_edge))
            };
            eo_landmarks::vegetation::plant_corridor_vacant_ground(x0, z0, x0 + c, z0 + c, &vacant_site, day, &mut plants);
        }
        if eo_landmarks::palace::garden() {
            v.palace_verge(x0, z0, c, &mut plants);
        }
        v.fine_root_clearance(&mut plants);
        vegetation::instances(&plants, &mut instances, &mut extra_counts);
    }
    // (`--basin-plants` .. `--wall-ivy`) the street's ground plants of the cell.
    if eo_props::ground_plants::any() {
        let c = vegetation::FINE_CELL_M;
        let (x0, z0) = (key.0 as f64 * c, key.1 as f64 * c);
        let day = eo_look::sun::day_of_year();
        ground_plants::cell_instances(world, veg.and_then(|v| v.palace_width), x0, z0, x0 + c, z0 + c, day, &mut instances, &mut extra_counts);
        crate::filbert_foliage::cook_fine_cell(world, x0, z0, x0 + c, z0 + c, day, &mut instances, &mut extra_counts);
    }
    // (`grass/stand.height_scale`; nothing with none set)
    eo_render::veg_family::catalog::plant_settings::plant_cell(&mut instances);
    // These rows kept their authored transforms in the street cook. Their roots
    // were checked against the same portal cuts when the cells were indexed.
    if let (Some((tile, rows)), Some(park)) = (veg.and_then(|v| v.ground_ring.rows(key)), &facts.park) {
        let source = park.flower_tile(tile);
        for &i in rows {
            vegetation::instances(std::slice::from_ref(&source[i as usize]), &mut instances, &mut extra_counts);
        }
    }
    TilePack { key, ring: RING_FINE, instances, lives: vec![], parked: vec![], counts: HashMap::new(), ms: t0.elapsed().as_secs_f64() * 1e3, wires: vec![], lights: vec![], overhead_ms: 0.0, extra_counts, far: vec![], fall: vec![] }
}

/// (`--supermarket`) Whether a street prop at `pos` stands on the walkable market's floor (local
/// x, z in [-0.2, 24.2]) or in its open doorway on Howard Street (x in [9.8, 14.2], z from -1.0).
fn prop_blocked_by_supermarket(layout: &crate::supermarket::VenueLayout, pos: [f64; 3]) -> bool {
    let loc = layout.world_to_local(glam::DVec3::from_array(pos));
    let on_floor = (-0.2..=24.2).contains(&loc.x) && (-0.2..=24.2).contains(&loc.z);
    let in_doorway = (9.8..=14.2).contains(&loc.x) && (-1.0..=24.2).contains(&loc.z);
    on_floor || in_doorway
}

/// (`--gas-station`) Whether a street prop, plant, cabinet, pole or parked car at `pos` lands
/// inside the surveyed 19th Ave fuel-station lot or its commercial driveway apron throats.
fn prop_blocked_by_gas_station(rings: &[[[f64; 2]; 4]], pos: [f64; 3]) -> bool {
    rings.iter().any(|r| eo_street::point_in_ring(pos[0], pos[2], r))
}

/// Map a `Model::FerryCafePatio` prop variant to its cooked GPU library slot:
/// `0` -> south-arcade `FERRY_CAFE_PATIO`; `1..=7` -> the 7 true-4K Ferry Building hero GLBs.
fn ferry_hero_model(embarcadero_models: &[bool; 10], variant: u16) -> Option<u32> {
    let (idx, slot) = match variant {
        0 => (1, lib2::FERRY_CAFE_PATIO),
        eo_props::FERRY_GREAT_SEAL_VARIANT => (3, lib2::FERRY_GREAT_SEAL),
        eo_props::FERRY_MARKET_STALL_VARIANT => (4, lib2::FERRY_MARKET_STALL),
        eo_props::FERRY_DEPARTURES_SIGN_VARIANT => (5, lib2::FERRY_DEPARTURES_SIGN),
        eo_props::FERRY_BAY_PATIO_VARIANT => (6, lib2::FERRY_BAY_PATIO),
        eo_props::FERRY_BRONZE_PLAQUE_VARIANT => (7, lib2::FERRY_BRONZE_PLAQUE),
        eo_props::FERRY_GOURMET_COUNTER_VARIANT => (8, lib2::FERRY_GOURMET_COUNTER),
        eo_props::FERRY_BISTRO_SET_VARIANT => (9, lib2::FERRY_BISTRO_SET),
        _ => return None,
    };
    embarcadero_models[idx].then_some(slot)
}

/// Plan one tile and build its instances (worker thread).
fn cook(world: &PropsWorld, source: &eo_sim::native::NativeSource, junctions: &Mutex<HashMap<eo_sim::TileKey, Arc<Vec<Arc<SignalJunction>>>>>, key: Key, p2: &Props2Args, facts: &LibFacts) -> TilePack {
    let t0 = Instant::now();
    // a tile with no street tile is the vegetation's alone (land beyond the street world),
    // unless a tunnel's bore runs under it (`--tunnels`) or a switch-gated Ferry Building hero
    // prop sits on a bayfront pier tile (`has_ferry_hero_tile`): those come through `plan_tile`.
    let planned = world.street.tiles.contains_key(&key)
        || !world.tunnel_lights(key).is_empty()
        || eo_props::embarcadero_props::has_ferry_hero_tile(key);
    let TilePlacement { mut props, mut parked, lights, fittings, trees: settled, walk_room_feet } =
        if planned { world.plan_tile(key) } else { TilePlacement::default() };
    if planned {
        // (`--garage-structures` with `--lot-cars`) the cars on the garages' decks
        parked.extend(crate::garage_cars::cars_in_tile(&world, key));
    }
    let veg = facts.veg.as_deref();
    let mut plants: Vec<eo_landmarks::vegetation::Plant> = vec![];
    // the park trees (tile-trees.js `plantTileTrees` over the
    // greens' tree classes) of this street tile, drawn with the street
    // species' ez-tree models (the park species are not in the cooked
    // library): park-oak as street-oak, park-ash as street-ash, park-pine as
    // street-high. Kept a 2 m cell off footprints and the drawn street surface.
    if let Some(cover) = eo_landmarks::ground_cover::installed() {
        let t = eo_street::STREET_TILE_M;
        let (x0, z0) = (key.0 as f64 * t, key.1 as f64 * t);
        let sw = &world.street;
        let sea = eo_water::SEA_LEVEL_Y;
        let species = eo_props::eztree::street_tree_species().ok();
        let variant_of = |name: &str| species.and_then(|s| s.iter().position(|v| v == name)).unwrap_or(0) as u16;
        let (oak, ash, high) = (variant_of("street-oak"), variant_of("street-ash"), variant_of("street-high"));
        let blocked = |x: f64, z: f64| sw.buildings.contains(x, z) || sw.paved_at(x, z).is_some() || world.ground(x, z) < sea + 0.3;
        let mapped = cover.park_trees(x0, z0, x0 + t, z0 + t, &|x, z| world.ground(x, z), &blocked);
        let woodland = facts.park.as_ref().map_or(&[][..], |p| p.woodland(key));
        for (tr, planted) in mapped.into_iter().map(|t| (t, false)).chain(woodland.iter().map(|&t| (t, true))) {
            if facts.park.as_ref().is_some_and(|p| p.blocks_planting(tr.x, tr.z) || (p.has_survey() && p.contains(tr.x, tr.z))) {
                continue;
            }
            // (`--no-city-canopy-trees`) a park tree only under the aerial image's canopy
            if !planted && !vegetation::park_tree_canopy_ok(tr.x, tr.z) {
                continue;
            }
            // (`--no-lidar-trees`) where the lidar measured the park's trees, they stand instead (below).
            if !planted && lidar_trees::covers(tr.x, tr.z) {
                continue;
            }
            // Keep ornamental gardens and street-survey trees in their own libraries.
            if facts.park_trees && veg.is_some_and(|v| v.switches.coastal_trees)
                && (planted || facts.park.as_ref().is_some_and(|p| p.is_grove(cover, tr.x, tr.z))) {
                plants.push(eo_landmarks::park::GroveForm::at(tr.x, tr.z).plant(tr));
                continue;
            }
            // a mapped wood's tree as a mature coastal tree (the Presidio forest's species), on the drawn ground.
            if let Some(v) = veg.filter(|v| v.switches.coastal_trees && (cover.tree_class_at(tr.x, tr.z) == 1 || v.in_presidio(tr.x, tr.z))) {
                let site = v.site(tr.x, tr.z);
                // no tree on beach sand or at the water's edge (nothing grows there, `VegGround::site`),
                // and the coastal stand's own lattice plants its ground.
                if site.is_none_or(|s| s.cover == Some(eo_landmarks::vegetation::Cover::Wood)) {
                    continue;
                }
                // round 3: not on rock cover (a cliff over a beach, bare rock), and only under the NAIP image's canopy.
                if !v.tree_ground_ok(tr.x, tr.z) {
                    continue;
                }
                let (sp, sc, hf) = eo_landmarks::vegetation::coastal_tree(tr.x, tr.z, v.shore_m(tr.x, tr.z), eo_landmarks::vegetation::hash((tr.x * 8.0) as i64, (tr.z * 8.0) as i64, 91));
                let k = 0.85 + 0.3 * eo_landmarks::vegetation::hash((tr.x * 8.0) as i64, (tr.z * 8.0) as i64, 92) as f32;
                let tint = eo_landmarks::vegetation::TREE_LEAF_TINT[sp as usize].map(|c| c * k);
                // on the park tree's own ground (the lattice's `y`, its root sink included).
                plants.push(eo_landmarks::vegetation::Plant { kind: eo_landmarks::vegetation::Kind::Tree(sp), pos: [tr.x, tr.y, tr.z], yaw: tr.yaw, scale: [sc, sc * hf, sc], rank: 0.0, tint, grad: [0.0; 2], tip: eo_landmarks::vegetation::TIP_NONE });
                continue;
            }
            let variant = match tr.species {
                "park-oak" => oak,
                "park-ash" => ash,
                _ => high,
            };
            let s = tr.scale as f32;
            let tree = eo_props::Prop { model: Model::Tree, pos: [tr.x, tr.y, tr.z], yaw: tr.yaw, scale: [s, s, s], variant, live: Live::None };
            // Park trees keep clear of the grade-separated roads' decks, girders and columns (`--structures`; unchanged without).
            if let Some(tree) = world.clear_prop(tree) {
                props.push(tree);
            }
        }
        // (`--no-lidar-trees`, Docs/HILLS-PLAN.md H6c) the hill parks' trees as the USGS 3DEP lidar
        // measured them (position, height, crown), in the lattice's place; the distant cards
        // (main.rs `hlod_trees`) read the same trees.
        // (`--grove-trees`) and the Mount Sutro and Pioneer Park groves' trees, as the same coastal models.
        let groves = grove_trees::placed_in(x0, z0, x0 + t, z0 + t, &|x, z| world.ground(x, z), &blocked, true);
        for p in lidar_trees::placed_in(x0, z0, x0 + t, z0 + t, &|x, z| world.ground(x, z), &blocked, true).into_iter().chain(groves) {
            match p.form {
                lidar_trees::Form::Coastal(sp) => {
                    let k = 0.85 + 0.3 * p.draw as f32;
                    let hue = if lidar_trees::variety_on() { eo_landmarks::vegetation::tree_hue(p.x, p.z) } else { [1.0; 3] };
                    let base = eo_landmarks::vegetation::TREE_LEAF_TINT[sp as usize];
                    let tint = [base[0] * k * hue[0], base[1] * k * hue[1], base[2] * k * hue[2]];
                    // its lean rides in the slope's slot (a tree's: props_types.wgsl `pr_tree_lean`)
                    plants.push(eo_landmarks::vegetation::Plant { kind: eo_landmarks::vegetation::Kind::Tree(sp), pos: [p.x, p.y, p.z], yaw: p.yaw, scale: p.scale(), rank: 0.0, tint, grad: p.lean, tip: eo_landmarks::vegetation::TIP_NONE });
                }
                lidar_trees::Form::Broadleaf => {
                    let tree = eo_props::Prop { model: Model::Tree, pos: [p.x, p.y, p.z], yaw: p.yaw, scale: p.scale(), variant: variant_of(lidar_trees::legacy::BROADLEAF_SPECIES), live: Live::None };
                    if let Some(tree) = world.clear_prop(tree) {
                        props.push(tree);
                    }
                }
            }
        }
    }
    // `--yard-lidar-trees`: residential trees measured from the USGS lidar (eo-props
    // lidar_trees.rs) where nothing else stands: off the footprints and the
    // drawn street, clear of the trees planted above, outside the hill parks'
    // lidar areas and the parks' tree classes; nothing without the switch.
    if eo_props::lidar_trees::enabled() {
        let t = eo_street::STREET_TILE_M;
        let (x0, z0) = (key.0 as f64 * t, key.1 as f64 * t);
        let sw = &world.street;
        let sea = eo_water::SEA_LEVEL_Y;
        let species = eo_props::eztree::street_tree_species().ok();
        let cover = eo_landmarks::ground_cover::installed();
        let planted: Vec<[f64; 2]> = props.iter().filter(|p| p.model == Model::Tree).map(|p| [p.pos[0], p.pos[2]]).collect();
        let clear2 = eo_props::lidar_trees::CLEAR_OF_PLANTED_M * eo_props::lidar_trees::CLEAR_OF_PLANTED_M;
        for lt in eo_props::lidar_trees::in_box(x0, z0, x0 + t, z0 + t) {
            let (x, z) = (lt.x, lt.z);
            if eo_props::yards::in_yard(x, z) || lidar_trees::covers(x, z) {
                continue; // `--yard-detail` with the canopy map: the yards draw it (eo-app yards.rs); hill parks use props/lidar_trees.rs
            }
            if sw.buildings.contains(x, z)
                || sw.paved_at(x, z).is_some()
                || world.ground(x, z) < sea + 0.3
                || cover.as_ref().is_some_and(|c| c.tree_class_at(x, z) != 0)
                || planted.iter().any(|p| (p[0] - x).powi(2) + (p[1] - z).powi(2) < clear2)
            {
                continue;
            }
            let Some((id, sx, sy)) = eo_props::lidar_trees::model_for(lt) else { continue };
            let variant = species.and_then(|s| s.iter().position(|v| v == id)).unwrap_or(0) as u16;
            let yaw = ((x * 12.9898 + z * 78.233).sin() * 43758.5453).fract().abs() * std::f64::consts::TAU;
            let tree = eo_props::Prop { model: Model::Tree, pos: [x, world.ground(x, z) - 0.08, z], yaw, scale: [sx as f32, sy as f32, sx as f32], variant, live: Live::None };
            if let Some(tree) = world.clear_prop(tree) {
                props.push(tree);
            }
        }
    }
    // the coarse vegetation layer: coastal stands, scrub, hill rock.
    if let Some(v) = veg {
        let t = eo_street::STREET_TILE_M;
        let (x0, z0) = (key.0 as f64 * t, key.1 as f64 * t);
        let before = plants.len();
        eo_landmarks::vegetation::plant_coarse_with(x0, z0, x0 + t, z0 + t, &|x, z| v.site(x, z), v.switches, &v.extra(), &mut plants);
        // (`--headland-scrub`) the coast's far-seen shrubs and its outcrops
        if eo_landmarks::headland::on() {
            eo_landmarks::headland::dress(x0, z0, x0 + t, z0 + t, &|x, z| v.site(x, z), v.switches, &mut plants);
        }
        // (`--measured-canopy`) no stand's tree where a green's own trees were measured
        lidar_trees::drop_where_measured(&mut plants, before, lidar_trees::canopy());
        v.plant_palace(x0, z0, t, &props, &mut plants);
        if let Some(park) = facts.park.as_ref().filter(|p| p.has_survey()) {
            plants.retain(|p| !matches!(p.kind, eo_landmarks::vegetation::Kind::Tree(_)) || !park.contains(p.pos[0], p.pos[2]));
        }
    }
    if let Some(park) = &facts.park {
        let cover = veg.is_some_and(|v| v.switches.ground_cover);
        let fine = veg.map_or(&[][..], |v| v.ground_ring.owned(key));
        plants.extend(park.flower_tile(key).iter().enumerate()
            .filter(|(i, _)| !fine.get(*i).copied().unwrap_or(false))
            .map(|(_, p)| *p)
            .filter(|p| cover || matches!(p.kind, eo_landmarks::vegetation::Kind::Verge(f) if !f.is_plant()) || matches!(p.kind, eo_landmarks::vegetation::Kind::Hummingbird | eo_landmarks::vegetation::Kind::Mallard(_) | eo_landmarks::vegetation::Kind::WornTurf(_) | eo_landmarks::vegetation::Kind::TeaTree(_))));
        for crown in park.survey_tile(key) {
            if let Some(scale) = crown.palm_scale {
                let t = crown.stem;
                props.push(eo_props::Prop { model: Model::Palm, pos: [t.x, t.y, t.z], yaw: t.yaw, scale, variant: 0, live: Live::None });
            } else {
                plants.push(crown.plant());
            }
        }
    }
    if let Some(roads) = vegetation::portal_ground(world.structures.as_ref()) {
        vegetation::retain_rooted(roads, &mut plants);
        props.retain(|p| !matches!(p.model, Model::Tree | Model::Palm) || roads.terrain_cut_at(p.pos[0], p.pos[2]).is_none());
    }
    if eo_landmarks::fillmore_geary_detail::enabled() {
        // Keep depressed Geary Blvd expressway lanes & retaining-wall gutters clear of stray
        // sidewalk furniture (hydrants, tow-away parking signs, waste bins, meters) while
        // preserving center-median guide/regulatory signs (`|lz| <= 2.2 m`) and upper frontage
        // sidewalks (`|lz| >= 12.6 m`).
        let s_end = eo_data::groundscale::plan(eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_S_SURVEYED);
        let n_end = eo_data::groundscale::plan(eo_landmarks::fillmore_geary_detail::FILLMORE_BRIDGE_N_SURVEYED);
        let ox = 0.5 * (s_end[0] + n_end[0]);
        let oz = 0.5 * (s_end[1] + n_end[1]);
        let sx = s_end[0] - n_end[0];
        let sz = s_end[1] - n_end[1];
        let span = sx.hypot(sz).max(1.0);
        let (vx, vz) = (sx / span, sz / span);
        let (ux, uz) = (vz, -vx);
        let bridge_min_y = 35.0 * eo_data::groundscale::height_scale();
        props.retain(|p| {
            let gutter_prop = matches!(
                p.model,
                Model::Hydrant
                    | Model::WasteBin
                    | Model::Bench
                    | Model::Mailbox
                    | Model::ParkingMeter
                    | Model::PayStation
                    | Model::NewsBox
                    | Model::BikeRack
                    | Model::Planter
                    | Model::TreeBasin
                    | Model::Bollard
                    | Model::BusStopFlag
                    | Model::Standpipe
                    | Model::SignPost
                    | Model::SignPlate
            );
            if !gutter_prop {
                return true;
            }
            // Preserve elevated Fillmore Street Bridge deck furniture (benches, bus stop flags,
            // Bigbelly bins, signs at y ~ 38.5 m) while keeping the sunken Geary trench floor
            // (y ~ 32 m) clear of stray gutter props.
            if p.pos[1] >= bridge_min_y {
                return true;
            }
            let dx = p.pos[0] - ox;
            let dz = p.pos[2] - oz;
            let lx = dx * ux + dz * uz;
            let lz = dx * vx + dz * vz;
            // Exclude stray hydrants, poles, bins, and planters across the full Steiner-to-Webster
            // depressed Geary trench (`±130 m`) up to and flush against both retaining wall faces.
            !(lx.abs() <= 130.0 && lz.abs() > 2.2 && lz > -9.85 && lz < 10.85)
        });
        // Keep sunken Geary trench, Fillmore Bridge, North Geary Rapid terracotta-red bus lane
        // (`NO PARKING — TOW AWAY`), SE `38/38R` bus stop, Steiner St green Class II bike lane,
        // and SW Fillmore×Geary crosswalk + 6 m daylighting buffer clear of static parked cars
        // while preserving legal SW (The Fillmore) and SE (Webster Tower, `lx >= +62 m`) stalls.
        // Shares exact geometry contract with `eo_sim::stalls::is_fillmore_geary_no_parking`.
        parked.retain(|c| !eo_sim::stalls::is_fillmore_geary_no_parking([c.pos[0] as f64, c.pos[2] as f64]));
        // Note: All Fillmore–Geary DataSF street trees (`Platanus`, `Eucalyptus nicholii`, `Podocarpus`,
        // `Prunus`, `Fraxinus`, `Pyrus`) + flush cast-iron tree grates are placed natively by `eo-props`
        // strictly on outer storefront sidewalks (`|lz| >= 21.5 m`, zero trees on the slim retaining walls).
    }
    if let Some(sm) = &facts.supermarket {
        // (`--supermarket`) nothing of the street's on the market's floor or in its doorway
        props.retain(|p| !prop_blocked_by_supermarket(sm, p.pos));
        plants.retain(|p| !prop_blocked_by_supermarket(sm, p.pos));
    }
    if !facts.gas_station_exclusions.is_empty() {
        // (`--gas-station`) no city hydrant, waste bin, mailbox, pole, tree or parked car inside
        // the station lot or blocking its surveyed driveway apron throats
        props.retain(|p| !prop_blocked_by_gas_station(&facts.gas_station_exclusions, p.pos));
        plants.retain(|p| !prop_blocked_by_gas_station(&facts.gas_station_exclusions, p.pos));
        parked.retain(|c| !prop_blocked_by_gas_station(&facts.gas_station_exclusions, c.pos));
    }
    let mut instances = Vec::with_capacity(props.len() + plants.len());
    let mut lives = vec![];
    let mut counts: HashMap<Model, usize> = HashMap::new();
    let mut extra_counts: HashMap<&'static str, usize> = HashMap::new();
    let mut filbert_garden = Vec::new();
    crate::filbert_foliage::cook_tile(
        world,
        key,
        p2.eztree,
        facts.arbor.is_some(),
        &facts.tree_dims,
        &mut props,
        &mut plants,
        &mut filbert_garden,
        &mut extra_counts,
    );
    vegetation::instances(&plants, &mut instances, &mut extra_counts);
    instances.extend(filbert_garden);
    // (`--switchback-streets` / `--real-switchbacks`) Universal trimmed evergreen border hedges,
    // lush flowering terrace bushes, and uphill hillside flank evergreens + Arbor 2 canopy trees
    // (O(1) no-op on non-switchback tiles and when switchbacks are off).
    if world.street.switchbacks_active() {
        let mut bedded = false;
        for sp in eo_props::switchback_plants::plan_tile(world, key)
            .into_iter()
            .chain(eo_props::switchback_plants::plan_flank_bank_tile(world, key))
        {
            bedded = true;
            let Some((sp, spent)) = bed_plant(sp) else { continue };
            let name = if sp.is_hedge {
                "switchback border hedge"
            } else {
                "switchback garden bush"
            };
            *extra_counts.entry(name).or_insert(0) += 1;
            instances.push(GpuPropInstance {
                pos: [sp.pos[0] as f32, sp.pos[1] as f32, sp.pos[2] as f32],
                yaw: sp.yaw,
                scale: sp.scale,
                model: lib2::SWITCHBACK_PLANT_BASE + sp.kind as u32,
                variant: sp.seed & 255 | spent,
                lamp: vegetation::pack_tint(sp.tint),
                slope: 0.0,
                pad: vegetation::pack_grad(sp.grad),
            });
        }
        // (`--ground-banks`) the banks beside a switchback's beds planted low, as the slope is
        // (only on a tile with beds: elsewhere a bank is a street's own, left as ground)
        for at in if bedded { world.street.ground_bank_places(key) } else { vec![] } {
            let (ix, iz) = ((at[0] * 100.0).round() as i64, (at[2] * 100.0).round() as i64);
            let h = |salt: u32| eo_landmarks::vegetation::hash(ix, iz, salt) as f32;
            let wide = 0.6 + 0.8 * h(951);
            let v = 0.75 + 0.3 * h(952);
            *extra_counts.entry("bank ground cover").or_insert(0) += 1;
            instances.push(GpuPropInstance {
                pos: [at[0] as f32, at[1] as f32 - 0.08, at[2] as f32],
                yaw: h(953) * std::f32::consts::TAU,
                scale: [wide, 0.22 + 0.3 * h(954), wide],
                model: lib2::SWITCHBACK_PLANT_BASE + eo_props::switchback_plants::SwitchbackPlantKind::HillsideEvergreenShrub as u32,
                variant: (h(955) * 255.0) as u32,
                lamp: vegetation::pack_tint([v, v, 0.9 * v]),
                slope: 0.0,
                pad: vegetation::pack_grad([0.0, 0.0]),
            });
        }
        let existing_trees: Vec<[f64; 2]> = props
            .iter()
            .filter(|p| p.model == Model::Tree)
            .map(|p| [p.pos[0], p.pos[2]])
            .collect();
        let flank_trees = eo_props::switchback_plants::plan_flank_trees(world, key, &existing_trees);
        if !flank_trees.is_empty() {
            let species = eo_props::eztree::street_tree_species().ok();
            let sp_idx = |name: &str| {
                species
                    .and_then(|s| s.iter().position(|v| v == name))
                    .unwrap_or(0)
            };
            let idx_oak = sp_idx("street-oak");
            let idx_round = sp_idx("street-round");
            let idx_ash = sp_idx("street-ash");
            let has_arbor = facts.arbor.is_some();
            for ft in flank_trees {
                use eo_props::arbor::Taxon;
                let base_idx = match ft.taxon {
                    Taxon::SouthernMagnolia => idx_round,
                    Taxon::WaterGum => idx_ash,
                    _ => idx_oak,
                };
                let [sh, sr] = facts
                    .tree_dims
                    .get(base_idx)
                    .copied()
                    .filter(|d| d[0] > 0.5 && d[1] > 0.2)
                    .unwrap_or([8.5, 3.0]);
                let sy = (ft.height_m / sh).clamp(0.55, 1.40);
                let sx = (ft.crown_r_m / sr).clamp(0.70 * sy, 1.35 * sy);
                let variant = if has_arbor {
                    eo_props::arbor::tag_variant(
                        base_idx as u16,
                        ft.taxon,
                        (ft.seed as usize) % eo_props::arbor::VARIANTS,
                    )
                } else {
                    base_idx as u16
                };
                let tree = eo_props::Prop {
                    model: Model::Tree,
                    pos: ft.pos,
                    yaw: ft.yaw,
                    scale: [sx, sy, sx],
                    variant,
                    live: Live::None,
                };
                if let Some(tree) = world.clear_prop(tree) {
                    props.push(tree);
                    *extra_counts.entry("switchback flank tree").or_insert(0) += 1;
                }
            }
        }
    }
    // Russian Hill botanicals (Lombard 1000-block boxwood hedges & 4-color hydrangeas + hillside
    // planters) routed through Earth Online's existing `switchback_plants` instanced GPU pipeline
    // (empty when `--no-russian-hill-detail`; Lombard skips when `--switchback-streets` is on).
    if let Some(rh_plants) = facts.russian_hill_plants.get(&key) {
        for sp in rh_plants {
            let Some((sp, spent)) = bed_plant(corridor_bed(sp)) else { continue };
            let name = if sp.is_hedge { "russian-hill border hedge" } else { "russian-hill garden bush" };
            *extra_counts.entry(name).or_insert(0) += 1;
            instances.push(GpuPropInstance {
                pos: [sp.pos[0] as f32, sp.pos[1] as f32, sp.pos[2] as f32],
                yaw: sp.yaw,
                scale: sp.scale,
                model: lib2::SWITCHBACK_PLANT_BASE + sp.kind as u32,
                variant: sp.seed & 255 | spent,
                lamp: vegetation::pack_tint(sp.tint),
                slope: 0.0,
                pad: vegetation::pack_grad(sp.grad),
            });
        }
    }
    // Fillmore–Geary slim retaining-wall 0.5 m planter trough shrubs (*Agapanthus*, pittosporum,
    // cascading rosemary/ivy) & Webster Tower courtyard shrubs routed directly from
    // `eo-landmarks::fillmore_geary_detail` through `switchback_plants` GPU instancing
    // (same `CorridorPlant` pattern as `russian_hill_plants`, empty when `--no-fillmore-geary-detail`).
    if let Some(fg_plants) = facts.fillmore_geary_plants.get(&key) {
        for sp in fg_plants {
            let Some((sp, spent)) = bed_plant(corridor_bed(sp)) else { continue };
            let name = if sp.is_hedge { "fillmore-geary planter hedge" } else { "fillmore-geary parapet shrub" };
            *extra_counts.entry(name).or_insert(0) += 1;
            instances.push(GpuPropInstance {
                pos: [sp.pos[0] as f32, sp.pos[1] as f32, sp.pos[2] as f32],
                yaw: sp.yaw,
                scale: sp.scale,
                model: lib2::SWITCHBACK_PLANT_BASE + sp.kind as u32,
                variant: sp.seed & 255 | spent,
                lamp: vegetation::pack_tint(sp.tint),
                slope: 0.0,
                pad: vegetation::pack_grad(sp.grad),
            });
        }
    }
    // the street overhead of this tile (planned first: a pull box keeps off its cabinets)
    let t1 = Instant::now();
    let oh = (p2.overhead || p2.wires).then(|| eo_props::overhead::plan_tile(world, key));
    let overhead_plan_ms = t1.elapsed().as_secs_f64() * 1e3;
    // (`--no-signal-poles` off) the signal poles' and arms' models, and the pieces they add.
    let hw_options = eo_props::signal_poles::Options {
        variants: facts.signal_pole_variants,
        name_signs: facts.name_signs.as_ref(),
        push_buttons: facts.push_buttons,
        pole_cut: facts.pole_cut,
        level_arm_diameter: facts.level_arm_diameter,
        pull_boxes: facts.pull_boxes,
        sign_channels: facts.sign_channels,
        cabinets: oh.as_ref().map_or(&[], |o| o.cabinets.as_slice()),
    };
    // (`--tree-impostors`) the far trees this tile settles, from its tree props as they stand
    let rows = surveyed::rows(world, &props, &settled);
    let fig_owner = fig::selected(facts, &props, &settled, &rows);
    let far = if p2.eztree { far_patches(facts, &props, &settled, &rows) } else { vec![] };
    // (`--canopy-light`) its crowns, as they stand (with `--arbor-fit`, an arbor tree's own size)
    canopy_feed::record(key, &facts.tree_dims, &|p| facts.arbor.as_ref().and_then(|a| a.drawn_dims(p)), &props);
    let signal_hw = facts.signal_poles.as_ref().map(|d| eo_props::signal_poles::hardware(&props, &fittings, d, &hw_options));
    // (`--grown-palms`) the list record of each placed tree, for the corridor's copies
    let placed_ids: HashMap<(u64, u64), u32> = if facts.grown_palms.is_some() {
        settled.iter().filter_map(|&(id, at)| at.map(|a| ((a[0].to_bits(), a[1].to_bits()), id))).collect()
    } else {
        HashMap::new()
    };
    for (pi, p) in props.iter().enumerate() {
        // The furniture pass owns the sidewalk props from hydrants through signal cabinets.
        if (p.model as u32) >= Model::Hydrant as u32 && p.model != Model::TreeBasin && !p2.furniture {
            continue;
        }
        // (`--grown-palms`) a corridor palm the walk also places stands once
        if p.model == Model::Palm && facts.grown_palms.as_ref().is_some_and(|g| g.is_copy(placed_ids.get(&(p.pos[0].to_bits(), p.pos[2].to_bits())).copied(), p.pos[0], p.pos[2])) {
            continue;
        }
        *counts.entry(p.model).or_insert(0) += 1;
        if matches!(p.model, Model::Tree | Model::Palm) && walk_room_feet.contains(&[p.pos[0], p.pos[2]]) {
            *extra_counts.entry("walk room trees").or_insert(0) += 1;
        }
        let slope = match p.model {
            Model::TactilePad => (p.variant as f32 - 1000.0) / 1000.0,
            Model::TreeBasin => eo_props::basins::slope_of(p.variant) as f32,
            _ => 0.0,
        };
        // (`--arbor`) an arbor tree's tint jitter, in its instance's `slope` (unused by a tree)
        let mut arbor_tint = 0.0f32;
        let (model, scale) = match p.model {
            // a species' ez-tree (scale = the JS item's scale, heightScale, scale on the metre mesh), or
            // with `--no-eztree` the card tree at that species' size (crown diameter, height, crown diameter).
            // (`--arbor`) a hero species' tree as its arbor model, at its street form's drawn size.
            Model::Tree if p2.eztree && facts.species > 0 => {
                let replacement = fig::model(facts, &rows, p, fig_owner == Some(pi));
                replacement.unwrap_or_else(|| {
                    let (model, scale, tint) = tree_model(facts, p).expect("non-empty street model library");
                    if model >= lib2::arbor_models::ARBOR_BASE && facts.arbor.as_ref().is_some_and(|a| a.fit) {
                        *extra_counts.entry("fitted arbor trees").or_insert(0) += 1;
                    }
                    arbor_tint = tint;
                    (model, scale)
                })
            }
            // a sign plate whose face has a Blender model draws it (same scale: the plate's size).
            Model::SignPlate if facts.sign_faces.get(p.variant as usize).copied().unwrap_or(0) > 0 => {
                let wears = facts.sign_faces[p.variant as usize] as usize;
                (lib2::sign_model_id(p.variant as u32, eo_props::sign_models::wear_of(p.pos, wears) as u32), p.scale)
            }
            Model::Tree => {
                let d = facts.tree_dims.get(eo_props::arbor::untag_variant(p.variant).0 as usize % facts.tree_dims.len().max(1)).copied().unwrap_or([9.0, 3.0]);
                let crown = 2.0 * d[1] * p.scale[0];
                (Model::Tree as u32, [crown, d[0] * p.scale[1], crown])
            }
            Model::WallMeter if p.variant == eo_props::wall_meter::VARIANT_RECESSED && facts.wall_meter_recessed => {
                (lib2::WALL_METER_RECESSED, p.scale)
            }
            Model::LampHistoric if p.variant == eo_props::GRANT_LAMP_VARIANT => (lib2::GRANT_LAMP, p.scale),
            Model::LampEmbarcadero => (
                if facts.embarcadero_models[0] { lib2::LAMP_EMBARCADERO } else { Model::LampHistoric as u32 },
                p.scale,
            ),
            Model::FerryCafePatio => {
                let Some(slot) = ferry_hero_model(&facts.embarcadero_models, p.variant) else {
                    continue;
                };
                (slot, p.scale)
            }
            Model::EmbarcaderoTreeGrate => {
                if !facts.embarcadero_models[2] {
                    continue;
                }
                (lib2::EMBARCADERO_TREE_GRATE, p.scale)
            }
            Model::RecologyCartCluster => {
                if !facts.vlog_models[0] {
                    continue;
                }
                (lib2::RECOLOGY_CART_CLUSTER, p.scale)
            }
            Model::SfGamewellBox => {
                if !facts.vlog_models[1] {
                    continue;
                }
                (lib2::SF_GAMEWELL_BOX, p.scale)
            }
            Model::SfKioskJCDecaux => {
                if !facts.vlog_models[2] {
                    continue;
                }
                (lib2::SF_KIOSK_JCDECAUX, p.scale)
            }
            Model::SfCafeParklet => {
                if !facts.vlog_models[3] {
                    continue;
                }
                (lib2::SF_CAFE_PARKLET, p.scale)
            }
            Model::SfAwssHydrant => (
                if facts.vlog_models[4] { lib2::SF_AWSS_HYDRANT } else { Model::Hydrant as u32 },
                p.scale,
            ),
            Model::SfBigbellyBin => (
                if facts.vlog_models[5] { lib2::SF_BIGBELLY_BIN } else { Model::WasteBin as u32 },
                p.scale,
            ),
            _ => (p.model as u32, p.scale),
        };
        // a signal pole or mast arm drawn as its part (its own yaw: the pole turned to its arm)
        let piece = signal_hw.as_ref().and_then(|h| h.replace[pi]);
        let (model, scale) = piece.map_or((model, scale), |pc| (lib2::SIGNAL_POLE_BASE + pc.model(), pc.scale));
        // (`--no-signal-luminaires` off) a street light on a mast pole: its post inside the pole, no base
        let model = if signal_hw.as_ref().is_some_and(|h| h.pole_lamps.contains(&pi)) { lib2::SIGNAL_LAMP_BASE + u32::from(p.model == Model::LampBanner) } else { model };
        let yaw = piece.map_or(p.yaw, |pc| pc.yaw);
        let i = instances.len() as u32;
        // (`--lamp-units`, `--luminaires`) a district light's unit seed (its lights carry the same):
        // its glass is lit as its lamp is (props_draw.wgsl `pr_lamp_glass`); 0 for every other kind.
        let district = matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric | Model::LampEmbarcadero);
        let pad = if district {
            lamp_seed(p.pos)
        } else if p.model == Model::SignPost && p.variant != 0 {
            vegetation::pack_grad(eo_props::signs::unpack_post_lean_variant(p.variant))
        } else {
            0
        };
        instances.push(GpuPropInstance {
            pos: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
            yaw: yaw as f32,
            scale,
            model,
            // (`--arbor`) a tree's street form's index, its arbor tag read off
            variant: if p.model == Model::Tree {
                eo_props::arbor::untag_variant(p.variant).0 as u32
            } else if p.model == Model::SignPost {
                0
            } else {
                p.variant as u32
            },
            lamp: 0,
            slope: if arbor_tint != 0.0 { arbor_tint } else { slope },
            pad,
        });
        match p.live {
            Live::None => {}
            Live::Vehicle { node, bearing } => {
                let r = junction_at(source, junctions, node).map(|j| {
                    let axis = axis_for_bearing(&j, bearing);
                    LiveRef::Vehicle { j, axis }
                });
                lives.push((i, r.unwrap_or(LiveRef::Dark)));
            }
            Live::Pedestrian { node, bearing, length_m } => {
                let r = junction_at(source, junctions, node).map(|j| {
                    let crossed = j.crossing_axis(bearing);
                    LiveRef::Pedestrian { length: j.ped_crossing_length(crossed.unwrap_or(0), length_m), j, crossed }
                });
                lives.push((i, r.unwrap_or(LiveRef::Dark)));
            }
        }
    }
    // (`--grown-palms`) every palm of the tile as its grown one (the corridor's are resident)
    if let Some(g) = &facts.grown_palms {
        g.take(&mut instances);
    }
    // the signal poles' added pieces: the arms' roots and end caps, the heads' mounts.
    for pc in signal_hw.iter().flat_map(|h| h.added.iter()) {
        if facts.supermarket.as_ref().is_some_and(|sm| prop_blocked_by_supermarket(sm, pc.pos))
            || prop_blocked_by_gas_station(&facts.gas_station_exclusions, pc.pos)
        {
            continue; // (`--supermarket` / `--gas-station`)
        }
        *extra_counts.entry("signal pole hardware").or_insert(0) += 1;
        // a pull box's lid lies on the sidewalk's plane: the ground's gradient under it (props_types.wgsl
        // `pr_veg_grad` shears it so, its model `props::set_grade_model`)
        let pad = if pc.part == eo_props::signal_poles::Part::PullBox {
            let g = |x: f64, z: f64| world.ground(x, z);
            let e = 0.3;
            let (x, z) = (pc.pos[0], pc.pos[2]);
            vegetation::pack_grad([((g(x + e, z) - g(x - e, z)) / (2.0 * e)) as f32, ((g(x, z + e) - g(x, z - e)) / (2.0 * e)) as f32])
        } else {
            0
        };
        instances.push(GpuPropInstance {
            pos: [pc.pos[0] as f32, pc.pos[1] as f32, pc.pos[2] as f32],
            yaw: pc.yaw as f32,
            scale: pc.scale,
            model: lib2::SIGNAL_POLE_BASE + pc.model(),
            variant: 0,
            lamp: 0,
            slope: 0.0,
            pad,
        });
    }
    // the arms' Street Name signs: the plates' own model, their faces past the inventory's.
    for pl in signal_hw.iter().flat_map(|h| h.plates.iter()) {
        if facts.supermarket.as_ref().is_some_and(|sm| prop_blocked_by_supermarket(sm, pl.pos))
            || prop_blocked_by_gas_station(&facts.gas_station_exclusions, pl.pos)
        {
            continue; // (`--supermarket` / `--gas-station`)
        }
        *extra_counts.entry("arm name sign").or_insert(0) += 1;
        instances.push(GpuPropInstance {
            pos: [pl.pos[0] as f32, pl.pos[1] as f32, pl.pos[2] as f32],
            yaw: pl.yaw as f32,
            scale: pl.scale,
            model: Model::SignPlate as u32,
            variant: pl.face,
            lamp: 0,
            slope: 0.0,
            pad: 0,
        });
    }
    // the district lights' luminaires (kept for the night lighting), and a
    // tunnel bore's lamps (`--tunnels`, eo-props `PropsWorld::tunnel_lights`;
    // none otherwise): lit round the clock in the tunnel lamps' colour
    // (eo-render structures.rs `TUNNEL_LAMP_FLAG`), kept when the furniture pass is off.
    let bore = world.clear_structures().map(|s| s.tunnel_lights(key)).unwrap_or_default();
    // (`--luminaires`) a district light's post (its yaw and scale) by its foot, for its sockets.
    let posts: Vec<&eo_props::Prop> = if facts.sockets.is_empty() { vec![] } else { props.iter().filter(|p| matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric | Model::LampEmbarcadero)).collect() };
    // A raised deck and the road beneath it can share XZ. Carry the
    // planner's identity through any expansion into lamp sockets.
    let decks = if planned && world.clear_structures().is_some() && eo_render::look::shader_features().source_lighting {
        world.deck_lamps().get(&key)
    } else {
        None
    };
    let gpu = |l: &eo_props::furniture::LampLight, in_bore: bool, on_deck: bool, share: f32| GpuLampLight {
        pos: [l.pos[0] as f32, l.pos[1] as f32, l.pos[2] as f32],
        range: l.range_m,
        colour: if in_bore { eo_render::structures::TUNNEL_LAMP_LINEAR } else { l.colour_linear },
        intensity: l.intensity,
        angle: l.angle,
        penumbra: l.penumbra,
        decay: l.decay,
        source_lift: l.source_lift_m,
        kind: l.kind as u32,
        // the tunnel flag; (`--lamp-units`) the unit's seed from its post's foot; (`--luminaires`)
        // the lantern's share of the post's light (f32 bits, 0: the whole), read only with their switches.
        pad: [if in_bore { eo_render::structures::TUNNEL_LAMP_FLAG } else if on_deck { 3 } else { 0 }, if in_bore { 0 } else { lamp_seed(l.base) }, if share < 1.0 { share.to_bits() } else { 0 }],
    };
    let mut lights: Vec<GpuLampLight> = lights
        .iter()
        .map(|l| (l, bore.iter().find(|h| h.pos == l.pos).map(|h| h.flux_share)))
        .filter(|(_, share)| p2.furniture || share.is_some())
        // (`--supermarket` / `--gas-station`) no street lamp on the market's floor/doorway or inside the station's lot/driveway throats (a bore's lamps stay)
        .filter(|(l, share)| {
            share.is_some()
                || (facts.supermarket.as_ref().is_none_or(|sm| !prop_blocked_by_supermarket(sm, l.base))
                    && !prop_blocked_by_gas_station(&facts.gas_station_exclusions, l.base))
        })
        .flat_map(|(l, bore_share)| {
            let in_bore = bore_share.is_some();
            let on_deck = decks.is_some_and(|list| list.iter().any(|d| d.light.base == l.base && d.light.pos == l.pos));
            // (`--luminaires`) the lamp at each socket of its post's GLB glass (a twin post's two
            // lanterns, each with its share), the light's optics from the socket's height.
            let post = (!in_bore).then(|| posts.iter().find(|p| (p.pos[0] - l.base[0]).abs() < 0.05 && (p.pos[2] - l.base[2]).abs() < 0.05)).flatten();
            // Grant's lantern is already centred on its column by the planner.
            let sockets = post.filter(|p| !(p.model == Model::LampHistoric && p.variant == eo_props::GRANT_LAMP_VARIANT))
                .and_then(|p| facts.sockets.iter().find(|(m, _)| *m == p.model).map(|(_, s)| (*p, s)));
            match sockets {
                Some((p, s)) => s
                    .iter()
                    .map(|(c, params)| {
                        let (sn, cs) = p.yaw.sin_cos();
                        let (x, y, z) = (c[0] as f64 * p.scale[0] as f64, c[1] as f64 * p.scale[1] as f64, c[2] as f64 * p.scale[2] as f64);
                        // three.js rotation.y: (x cos + z sin, y, -x sin + z cos)
                        let head = [p.pos[0] + x * cs + z * sn, p.pos[1] + y, p.pos[2] - x * sn + z * cs];
                        gpu(&world.furniture().luminaire(head, l.base, y, l.kind), false, on_deck, params[3])
                    })
                    .collect::<Vec<_>>(),
                None => vec![gpu(l, in_bore, on_deck, bore_share.unwrap_or(1.0))],
            }
        })
        .collect();
    if let Some(structures) = world.clear_structures() {
        for pole in structures.skyway_standards(key) {
            let optics = pole.optics();
            let count = optics.len() as f32;
            for optic in optics {
                let h = (optic.face[1] - pole.road_y) as f32;
                // One post's roadway illuminance is divided among its lenses.
                // Its source and forward axis coincide with the visible glass.
                lights.push(GpuLampLight {
                    pos: optic.face.map(|v| v as f32), range: h * 3.,
                    colour: [1.; 3], intensity: h * h / count,
                    angle: 0.58, penumbra: 0.4, decay: 2., source_lift: 0.,
                    kind: Model::LampCobra as u32,
                    pad: [2, (optic.axis[0].atan2(optic.axis[2]) as f32).to_bits(), (optic.axis[1] as f32).to_bits()],
                });
            }
        }
    }
    if !eo_render::look::shader_features().source_lighting
        && let Some(fg_lights) = facts.fillmore_geary_lights.get(&key)
    {
        lights.extend_from_slice(fg_lights);
    }
    // the street overhead of this tile.
    let t1 = Instant::now();
    let mut wires = vec![];
    if let Some(oh) = &oh {
        // (sign legends) the stacks' plates drawn as their faces' SignPlate models.
        let mut sign_plates: Vec<GpuPropInstance> = vec![];
        // (`--supermarket` / `--gas-station`)
        let blocked = |pos: [f64; 3]| {
            facts.supermarket.as_ref().is_some_and(|sm| prop_blocked_by_supermarket(sm, pos)) || prop_blocked_by_gas_station(&facts.gas_station_exclusions, pos)
        };
        if p2.overhead && p2.pole_lamps {
            // the cobra heads on the utility poles: the street's lamps where the walk stands none
            lights.extend(oh.poles.iter().filter(|p| p.arm.is_some_and(|a| !blocked(a.pos))).filter_map(|p| p.lamp(world.furniture())).map(|l| gpu(&l, false, false, 1.0)));
        }
        let mut put_seeded = |model: u32, pos: [f64; 3], yaw: f64, scale: [f32; 3], name: &'static str, pad: u32| {
            if blocked(pos) {
                return;
            }
            *extra_counts.entry(name).or_insert(0) += 1;
            instances.push(GpuPropInstance { pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32], yaw: yaw as f32, scale, model, variant: 0, lamp: 0, slope: 0.0, pad });
        };
        if p2.overhead {
            for pole in &oh.poles {
                match pole.kind {
                    eo_props::overhead::PoleKind::Distribution => put_seeded(lib2::OH_DIST_POLE, pole.pos, pole.yaw, [1.0; 3], "overhead distribution pole", 0),
                    // a street lamp stands here and holds the wires (`--no-shared-poles`).
                    _ if pole.lamp_standard => {}
                    _ => {
                        let wood = pole.material == eo_props::overhead::PoleMaterial::Wood;
                        put_seeded(if wood { lib2::OH_POLE_WOOD } else { lib2::OH_POLE_STEEL }, pole.pos, pole.yaw, [1.0, pole.height as f32, 1.0], "overhead span/support pole", 0);
                    }
                }
                if let Some(a) = pole.arm {
                    // (`--lamp-units`, `--luminaires`) its glass is lit as its lamp is: the same unit's seed
                    put_seeded(lib2::OH_COBRA_ARM, a.pos, a.yaw, [1.0; 3], "overhead cobra arm", if p2.pole_lamps { lamp_seed(pole.pos) } else { 0 });
                }
            }
            let mut put = |model: u32, pos: [f64; 3], yaw: f64, scale: [f32; 3], name: &'static str| put_seeded(model, pos, yaw, scale, name, 0);
            for c in &oh.cabinets {
                // (`--no-cabinet-model` off) the MSF60 on its pad, as modelled
                if facts.cabinet_model {
                    let pc = eo_props::signal_poles::Piece { part: eo_props::signal_poles::Part::Cabinet, finish: 0, pos: c.pos, yaw: c.yaw, scale: [1.0; 3] };
                    put(lib2::SIGNAL_POLE_BASE + pc.model(), c.pos, c.yaw, [1.0; 3], "overhead signal cabinet");
                    continue;
                }
                let n = lib2::CABINET_NOMINAL;
                put(lib2::OH_CABINET, c.pos, c.yaw, [c.size[0] as f32 / n[0], c.size[2] as f32 / n[1], c.size[1] as f32 / n[2]], "overhead signal cabinet");
            }
            for s in &oh.signs {
                if (s.variant as usize) < facts.sign_variants.min(lib2::MAX_SIGN_VARIANTS as usize) {
                    put(lib2::OH_SIGN_BASE + s.variant as u32, s.pos, s.yaw, [s.scale as f32; 3], "overhead sign assembly");
                    // (sign legends) a plate whose face has a model draws it, worn by its spot as the
                    // surveyed posts' plates are (the stack's mesh leaves those plates out).
                    for pl in &s.plates {
                        let Some((face, frame)) = pl.legend else { continue };
                        let wears = facts.sign_faces.get(face as usize).copied().unwrap_or(0) as usize;
                        if wears == 0
                            || facts.supermarket.as_ref().is_some_and(|sm| prop_blocked_by_supermarket(sm, pl.centre))
                            || prop_blocked_by_gas_station(&facts.gas_station_exclusions, pl.centre)
                        {
                            continue;
                        }
                        let model = lib2::sign_model_id(face as u32, eo_props::sign_models::wear_of(pl.centre, wears) as u32);
                        sign_plates.push(GpuPropInstance { pos: pl.centre.map(|v| v as f32), yaw: s.yaw as f32, scale: [frame[0], frame[1], 1.0], model, variant: face as u32, lamp: 0, slope: 0.0, pad: 0 });
                    }
                }
            }
            for c in &oh.corner_signs {
                put(lib2::OH_CORNER_SIGN, c.pos, c.yaw, [1.0; 3], "overhead corner sign");
            }
            for l in &oh.lanterns {
                put(lib2::OH_LANTERN, l.pos, l.yaw, [1.0; 3], "overhead lantern");
            }
        }
        *extra_counts.entry("overhead sign plate (model)").or_insert(0) += sign_plates.len();
        instances.extend(sign_plates);
        if p2.wires {
            use eo_props::overhead::{TrolleyGauge, WireKind};
            *extra_counts.entry("junction contacts").or_insert(0) += oh.junction_contacts;
            let gauge = eo_props::overhead::wire_gauge().then(TrolleyGauge::get);
            for w in &oh.wires {
                if w.kind == WireKind::Contact && w.points.len() >= 2
                    && gauge.is_some_and(|g| w.radius_m == g.contact_r as f32)
                {
                    *extra_counts.entry("gauge contact wires").or_insert(0) += 1;
                }
                for pair in w.points.windows(2) {
                    wires.push(GpuWireSeg { a: pair[0], radius: w.radius_m, b: pair[1], kind: w.kind as u32 });
                }
            }
            *extra_counts.entry("wire segments").or_insert(0) += wires.len();
            *extra_counts.entry("wires").or_insert(0) += oh.wires.len();
        }
    }
    let overhead_ms = overhead_plan_ms + t1.elapsed().as_secs_f64() * 1e3;
    let veh_scale = eo_data::groundscale::vehicles();
    let parked: Vec<GroundedParkedCar> = parked
        .into_iter()
        .map(|car| {
            let (z_front, z_rear, half_track) = parked_wheel_footprint(world.js.spec(&car.spec), veh_scale);
            let (y, rot) = parked_car_pose(
                car.pos[0],
                car.pos[1],
                car.pos[2],
                car.yaw,
                z_front,
                z_rear,
                half_track,
                |px, pz, ref_y| world.street.carriageway_near(px, pz, ref_y),
            );
            GroundedParkedCar { car, y: y as f32, rot: rot.to_array() }
        })
        .collect();
    // (`--leaf-fall`) the trees its leaves fall from
    let fall = if eo_render::props::leaf_fall() { props.iter().filter(|p| p.model == Model::Tree).filter_map(|p| fall_tree(world, facts, p)).collect() } else { vec![] };
    inventory::observe(world, key, &props, &settled, &instances, &far, p2.eztree && facts.ti.is_some());
    TilePack { key, ring: 0, instances, lives, parked, counts, ms: t0.elapsed().as_secs_f64() * 1e3, wires, lights, overhead_ms, extra_counts, far, fall }
}


/// `axisForBearing` (ambient-control.js): the axis whose folded bearing is nearest.
fn axis_for_bearing(j: &SignalJunction, bearing: f64) -> usize {
    let fold = |b: f64| b.rem_euclid(std::f64::consts::PI);
    let target = fold(bearing);
    let mut best = 0;
    let mut gap = f64::INFINITY;
    for (i, a) in j.axes.iter().enumerate() {
        let raw = (fold(a.bearing) - target).abs();
        let g = raw.min(std::f64::consts::PI - raw);
        if g < gap {
            gap = g;
            best = i;
        }
    }
    best
}

/// The simulation's controller of the junction at `node` (its tile built by
/// the same `NativeSource` the live simulation streams from).
fn junction_at(source: &eo_sim::native::NativeSource, cache: &Mutex<HashMap<eo_sim::TileKey, Arc<Vec<Arc<SignalJunction>>>>>, node: [f64; 2]) -> Option<Arc<SignalJunction>> {
    let tk = eo_sim::TileKey::of(node[0], node[1]);
    let list = {
        let hit = cache.lock().unwrap().get(&tk).cloned();
        match hit {
            Some(l) => l,
            None => {
                let build = source.build(&[tk]);
                let l: Arc<Vec<Arc<SignalJunction>>> = Arc::new(build.junctions.iter().map(|ji| Arc::new(SignalJunction::build(ji, &source.timing))).collect());
                cache.lock().unwrap().insert(tk, l.clone());
                l
            }
        }
    };
    list.iter()
        .filter(|j| !j.orphan)
        .map(|j| (((j.centre[0] - node[0]).powi(2) + (j.centre[1] - node[1]).powi(2)).sqrt(), j))
        .filter(|(d, _)| *d <= 30.0)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, j)| j.clone())
}

impl PropsRuntime {
    /// The bench JSON's `props` section.
    pub fn report(&self, gpu_bytes: Option<u64>) -> serde_json::Value {
        let s = &self.stats;
        serde_json::json!({
            "on": self.on,
            "ready_ms_after_start": s.ready_ms,
            "tiles_planned": s.tiles_planned,
            "plan_ms_mean": if s.tiles_planned > 0 { s.plan_ms_total / s.tiles_planned as f64 } else { 0.0 },
            "plan_ms_max": s.plan_ms_max,
            "resident_tiles": self.slots.values().filter(|x| matches!(x, Slot::Resident { .. })).count(),
            "resident_by_model": self.resident_counts(),
            "plant_models": s.plant_models,
            "instance_slots_peak": s.peak_slots,
            "lamp_channels": s.lamp_channels,
            "parked_cars_submitted": s.parked_submitted,
            "instance_bytes_queued": s.bytes_queued,
            "render_thread_pump_ms_max": s.pump_ms_max,
            "gpu_bytes": gpu_bytes,
            "errors": self.errors,
            "props2": format!("{:?}", self.p2),
            "overhead_plan_ms_mean": if s.tiles_planned > 0 { s.overhead_ms_total / s.tiles_planned as f64 } else { 0.0 },
            "overhead_plan_ms_max": s.overhead_ms_max,
            "wire_slots_peak": s.peak_wire_slots,
            "packs_waiting_for_room": self.held.packs.len(),
            "lamp_light_slots_peak": s.peak_light_slots,
        })
    }
}

/// Settle-time helper: the parked cars for this camera into the agents, one frozen agent pump.
pub fn sync_parked(ctx: &GpuContext, renderer: &Renderer, props: &mut PropsRuntime, agents: &mut crate::agents::AgentRuntime, cam: &eo_render::camera::Camera) {
    let focus = crate::agents::AgentRuntime::focus_of(cam.eye, cam.forward());
    if props.on {
        props.set_occupied_stalls(agents.occupied_stalls()); // (`--npc-life`; empty without it)
        let hide = &agents.hide_parked; // (`--scale-card`; empty: every car)
        agents.parked = props.parked_agents(agents.lib.as_deref(), cam.eye).iter().filter(|a| !hide.iter().any(|p| (Vec3::from(a.pos) - Vec3::from(*p)).length() < 0.05)).copied().collect();
        agents.pump_for_view(ctx, renderer, focus, 0.0, Some(cam));
    }
    agents.settle(ctx, renderer, focus, cam, 120.0); // `--crowd`: a cut's street, settled (nothing without it)
}

// ---- one runtime for the modes that hold their GPU state behind shared references (window, agents captures)

static GLOBAL: Mutex<Option<PropsRuntime>> = Mutex::new(None);

pub fn global_start(world: &crate::World, args: &crate::Args) {
    *GLOBAL.lock().unwrap() = Some(PropsRuntime::start(world, args));
}

pub fn global_pump(ctx: &GpuContext, renderer: &Renderer, uploads: &mut UploadQueue, eye: Vec3) {
    if let Some(p) = GLOBAL.lock().unwrap().as_mut() {
        p.pump(ctx, renderer, uploads, eye, None, 0.0);
    }
}

pub fn global_pump_live(ctx: &GpuContext, renderer: &Renderer, uploads: &mut UploadQueue, eye: Vec3, sim_time: f64, dt: f64) {
    if let Some(p) = GLOBAL.lock().unwrap().as_mut() {
        p.pump(ctx, renderer, uploads, eye, Some(sim_time), dt);
    }
}

pub fn global_settled() -> bool {
    GLOBAL.lock().unwrap().as_ref().is_none_or(|p| p.settled())
}

pub fn global_parked(lib: Option<&eo_agents::library::Library>, eye: Vec3) -> Vec<eo_agents::GpuAgent> {
    GLOBAL.lock().unwrap().as_mut().map(|p| p.parked_agents(lib, eye).to_vec()).unwrap_or_default()
}

/// (`--npc-life`) `PropsRuntime::set_occupied_stalls` on the shared runtime.
pub fn global_set_occupied_stalls(stalls: &HashSet<u64>) {
    if let Some(p) = GLOBAL.lock().unwrap().as_mut() {
        p.set_occupied_stalls(stalls);
    }
}

/// (`--npc-life`) The shared runtime's props world (its legal kerb stalls), once loaded.
pub fn global_props_world() -> Option<Arc<PropsWorld>> {
    GLOBAL.lock().unwrap().as_ref().and_then(|p| p.props_world())
}

// ---- props2: matched captures from a pose file (`EO_CAPTURE_POSES`), poses chosen from the data

/// A capture pose as written to / read from the pose file (JSON list).
pub fn pose_json(name: &str, c: &eo_render::camera::Camera, what: &str) -> serde_json::Value {
    serde_json::json!({ "name": name, "eye": [c.eye.x, c.eye.y, c.eye.z], "yaw": c.yaw, "pitch": c.pitch, "fov_y_deg": c.fov_y_deg, "near": c.near, "far": c.far, "aspect": c.aspect, "what": what })
}

#[derive(serde::Deserialize)]
pub struct ScaleReference {
    pub feet: [f64; 3],
    pub yaw: f64,
    #[serde(default)]
    pub time: f32,
}

pub struct CapturePose {
    pub name: String,
    pub camera: eo_render::camera::Camera,
    pub player: Option<ScaleReference>,
    pub vehicles: Option<Vec<CaptureVehicle>>,
}

/// A held vehicle from a Traffic Lab frame, in world metres.
#[derive(serde::Deserialize)]
pub struct CaptureVehicle {
    pub id: u32,
    pub model: String,
    pub datum: [f64; 3],
    pub yaw: f32,
    #[serde(default)]
    pub pitch: f32,
    #[serde(default)]
    pub speed: f64,
    #[serde(default)]
    pub braking: bool,
}

pub fn read_poses(path: &std::path::Path) -> anyhow::Result<Vec<CapturePose>> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let f = |x: &serde_json::Value| x.as_f64().unwrap_or(0.0) as f32;
    v.as_array().ok_or_else(|| anyhow::anyhow!("expected an array of capture poses"))?.iter().map(|p| {
        let e = &p["eye"];
        let player = p.get("player").map(|value| serde_json::from_value(value.clone())).transpose()?;
        let vehicles = p.get("vehicles").map(|value| serde_json::from_value(value.clone())).transpose()?;
        let projection_shift = p.get("projection_shift_ndc")
            .map(|v| serde_json::from_value::<[f32; 2]>(v.clone())).transpose()?.unwrap_or([0.; 2]);
        Ok(CapturePose {
            name: p["name"].as_str().unwrap_or("pose").to_string(),
            camera: eo_render::camera::Camera { eye: Vec3::new(f(&e[0]), f(&e[1]), f(&e[2])), yaw: f(&p["yaw"]), pitch: f(&p["pitch"]), fov_y_deg: f(&p["fov_y_deg"]), near: f(&p["near"]), far: f(&p["far"]), aspect: f(&p["aspect"]), jitter: projection_shift, roll: 0.0 },
            player,
            vehicles,
        })
    }).collect()
}

#[cfg(test)]
mod capture_pose_tests {
    use super::read_poses;
    use glam::Vec3;
    use serde_json::json;

    #[test]
    fn captured_principal_point_survives_import() {
        let path = std::env::temp_dir().join(format!("eo-optical-centre-{}.json", std::process::id()));
        let plain = json!({"eye":[0,0,0], "yaw":0, "pitch":0, "fov_y_deg":52,
                           "near":0.05, "far":120, "aspect":1.5});
        let mut shifted = plain.clone();
        shifted["projection_shift_ndc"] = json!([0.12, -0.08]);
        std::fs::write(&path, serde_json::to_vec(&[plain,shifted]).unwrap()).unwrap();
        let poses = read_poses(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        for (p, shift) in poses.iter().zip([[0.,0.],[0.12,-0.08]]) {
            let projected = p.camera.view_proj().project_point3(Vec3::NEG_Z);
            assert!((projected.x - shift[0]).abs() < 1e-6);
            assert!((projected.y - shift[1]).abs() < 1e-6);
        }
    }
}

/// The citywide street audit (`EO_CAPTURE_STREETS=N` with `--capture-props2`):
/// up to `n` street-level views spread over the whole map, so a change to the
/// street is judged across the city and not at one corner. The street plan's
/// extent is cut into a grid of about `n` cells; in each, the longest drawn
/// run (no structure leg, at least 60 m) of a class taken in turn (arterial,
/// collector, residential; any if the cell has none of it) is seen from its
/// wider footway, a third of the way along, at eye height, looking 35 m on
/// along it and a little down. Deterministic: the same plan gives the same
/// views, so two runs (with and without a change) are matched.
pub fn street_audit_poses(world: &crate::World, aspect: f32, far: f32, n: usize) -> Vec<(String, eo_render::camera::Camera, String)> {
    let mut out = vec![];
    let Some(street) = world.street.as_ref().map(|s| s.world.clone()) else { return out };
    let plan = &street.plan;
    let ground = |x: f64, z: f64| street.surface_at(x, z, None) as f32;
    let class_of = |h: &str| match h {
        "motorway" | "trunk" | "primary" | "secondary" | "motorway_link" | "trunk_link" | "primary_link" | "secondary_link" => 0,
        "tertiary" | "tertiary_link" | "unclassified" => 1,
        "residential" | "living_street" => 2,
        _ => 3,
    };
    let drawn: Vec<usize> = (0..plan.entries.len()).filter(|&i| plan.entries[i].structure_leg.is_none() && plan.entries[i].length >= 60.0 && class_of(&plan.entries[i].highway) < 3).collect();
    if drawn.is_empty() || n == 0 {
        return out;
    }
    let mid = |e: &eo_street::plan::Entry| e.points[e.points.len() / 2];
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for &i in &drawn {
        let p = mid(&plan.entries[i]);
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let g = (n as f64).sqrt().ceil().max(1.0) as usize;
    let cell = |p: [f64; 2]| -> usize {
        let cx = (((p[0] - lo[0]) / (hi[0] - lo[0]).max(1.0)) * g as f64).floor().clamp(0.0, g as f64 - 1.0) as usize;
        let cz = (((p[1] - lo[1]) / (hi[1] - lo[1]).max(1.0)) * g as f64).floor().clamp(0.0, g as f64 - 1.0) as usize;
        cz * g + cx
    };
    let mut cells: Vec<Vec<usize>> = vec![vec![]; g * g];
    for &i in &drawn {
        cells[cell(mid(&plan.entries[i]))].push(i);
    }
    let names = ["arterial", "collector", "residential"];
    let mut k = 0usize;
    for (c, list) in cells.iter().enumerate() {
        if out.len() >= n || list.is_empty() {
            continue;
        }
        let want = c % 3;
        let longest = |f: &dyn Fn(&eo_street::plan::Entry) -> bool| list.iter().copied().filter(|&i| f(&plan.entries[i])).max_by(|&a, &b| plan.entries[a].length.total_cmp(&plan.entries[b].length));
        let Some(ei) = longest(&|e| class_of(&e.highway) == want).or_else(|| longest(&|_| true)) else { continue };
        let e = &plan.entries[ei];
        let s = (e.trim_start + (e.length - e.trim_start - e.trim_end).max(0.0) * 0.35).clamp(0.0, e.length);
        let f = eo_props::station_at(e, s, false);
        // the wider footway's middle (+n is walks[0]); on the carriageway by the kerb where there is none.
        let (side, walk) = if e.walks[0] >= e.walks[1] { (1.0, e.walks[0]) } else { (-1.0, e.walks[1]) };
        let u = if walk >= 1.0 { side * (e.half + walk * 0.5) } else { side * e.half * 0.6 };
        let (ex, ez) = (f.x + f.nx * u, f.z + f.nz * u);
        let eye = Vec3::new(ex as f32, ground(ex, ez) + 1.7, ez as f32);
        let ahead = eo_props::station_at(e, (s + 35.0).min(e.length), false);
        let (ax, az) = (ahead.x + ahead.nx * u * 0.3, ahead.z + ahead.nz * u * 0.3);
        let at = Vec3::new(ax as f32, ground(ax, az) + 0.9, az as f32);
        let cls = names[class_of(&e.highway).min(2)];
        out.push((format!("street-{k:02}-{cls}"), look_at(eye, at, far, aspect), format!("ribbon {} ({}, {} lanes, {:.0} m half-width) at ({:.0}, {:.0}), audit cell {c} of {}", e.id, e.highway, e.lanes, e.half, ex, ez, g * g)));
        k += 1;
    }
    out
}

/// the `--capture-props2` poses, chosen from the placement (the same with and
/// without the props2 flags): a signalised junction from 18 m back on its approach, a
/// tree-lined street, a kerb with a hydrant and parked cars, a street with lights and
/// overhead wires, a sign plate close up (each near the SoMa or Inner Sunset oracle
/// window centres), plus the existing props cameras.
pub fn props2_poses(world: &crate::World, aspect: f32, far: f32) -> Vec<(String, eo_render::camera::Camera, String)> {
    let mut out = vec![];
    let Some(street) = world.street.as_ref().map(|s| s.world.clone()) else { return out };
    let Ok(js) = eo_props::JsProps::load() else { return out };
    let Ok(ca) = eo_data::CaStandards::load(&world.paths) else { return out };
    let Ok(std) = eo_props::Standards::load(&ca) else { return out };
    let pw = PropsWorld::new(street.clone(), Arc::new(js), std); // no structures: the same poses with and without `--structures`
    // the walk as ported, so the poses are the same with and without `--surveyed-furniture`.
    let mode = eo_props::furniture::surveyed_first();
    eo_props::furniture::set_surveyed_first(false);
    let _ = pw.install_furniture(&world.city.buildings);
    eo_props::furniture::set_surveyed_first(mode);
    let plan = &street.plan;
    let ground = |x: f32, z: f32| street.surface_at(x as f64, z as f64, None) as f32;
    let soma = eo_data::groundscale::plan([1600.0f64, -400.0]); // on the scaled plan
    // 1. A signalised junction (3+ approaches, 2+ heads) seen from 18 m back on the middle of an approach.
    let mut nodes: Vec<(f64, usize)> = plan.nodes.iter().enumerate().filter(|(_, n)| n.signalised() && n.approaches.len() >= 3).map(|(i, n)| ((n.position[0] - soma[0]).hypot(n.position[1] - soma[1]), i)).collect();
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(_, ni) in nodes.iter().take(8) {
        let np = eo_props::signals::plan_node_parts(&pw, ni);
        if np.heads.len() < 2 {
            continue;
        }
        let n = &plan.nodes[ni];
        let a = &n.approaches[0];
        let back = a.trim + 18.0;
        let side = [-a.u[1], a.u[0]];
        let off = a.half * 0.35;
        let ex = (n.position[0] + a.u[0] * back + side[0] * off) as f32;
        let ez = (n.position[1] + a.u[1] * back + side[1] * off) as f32;
        let eye = Vec3::new(ex, ground(ex, ez) + 1.7, ez);
        let at = Vec3::new(n.position[0] as f32, ground(n.position[0] as f32, n.position[1] as f32) + 3.5, n.position[1] as f32);
        out.push(("junction".into(), look_at(eye, at, far, aspect), format!("signalised node {} from {back:.0} m back on its approach", n.id)));
        break;
    }
    // Every prop of the tiles round a point (the walk's kinds included).
    let tiles_near = |c: [f64; 2], r: i32| -> Vec<((i32, i32), eo_props::TilePlacement)> {
        let k = eo_street::tile_key(c[0], c[1]);
        let mut v = vec![];
        for dz in -r..=r {
            for dx in -r..=r {
                let key = (k.0 + dx, k.1 + dz);
                if street.tiles.contains_key(&key) {
                    v.push((key, pw.plan_tile(key)));
                }
            }
        }
        v
    };
    let near = tiles_near(soma, 2);
    // 2. A hydrant with parked cars on its kerb within 15 m: from 8 m back along the kerb on the footway.
    let mut best: Option<(f64, eo_props::Prop, eo_props::ParkedCar)> = None;
    for (_, t) in &near {
        for h in t.props.iter().filter(|p| p.model == Model::Hydrant) {
            let d0 = (h.pos[0] - soma[0]).hypot(h.pos[2] - soma[1]);
            for (_, t2) in &near {
                for c in t2.parked.iter().filter(|c| c.entry != eo_props::lots::LOT_ENTRY) {
                    let d = (c.pos[0] - h.pos[0]).hypot(c.pos[2] - h.pos[2]);
                    if d > 5.0 && d < 15.0 && best.as_ref().is_none_or(|b| d0 < b.0) {
                        best = Some((d0, *h, c.clone()));
                    }
                }
            }
        }
    }
    if let Some((_, h, c)) = best {
        let e = &plan.entries[c.entry as usize];
        let (s, _, _) = eo_props::project(e, h.pos[0], h.pos[2]).unwrap_or((c.station, 0.0, 0.0));
        let dir = if c.station > s { -1.0 } else { 1.0 };
        let f = eo_props::station_at(e, (s + dir * 9.0).clamp(0.0, e.length), false);
        let side = c.side as f64;
        let walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
        let u = side * (e.half + walk.max(1.0) * 0.55);
        let (ex, ez) = ((f.x + f.nx * u) as f32, (f.z + f.nz * u) as f32);
        let eye = Vec3::new(ex, ground(ex, ez) + 1.6, ez);
        let at = Vec3::new(((h.pos[0] + c.pos[0]) * 0.5) as f32, h.pos[1] as f32 + 0.6, ((h.pos[2] + c.pos[2]) * 0.5) as f32);
        out.push(("kerb-hydrant-parked".into(), look_at(eye, at, far, aspect), format!("hydrant at ({:.1}, {:.1}) and parked {} on ribbon {}", h.pos[0], h.pos[2], c.spec, e.id)));
    }
    // 3. Street lights and overhead wires: the tile near SoMa with the most wire spans and a district light;
    //    on the footway at eye height looking along the ribbon under them.
    let mut best_w: Option<(usize, (i32, i32))> = None;
    for (key, t) in &near {
        let lamps = t.props.iter().filter(|p| matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric)).count();
        if lamps == 0 {
            continue;
        }
        let oh = eo_props::overhead::plan_tile(&pw, *key);
        let n = oh.wires.len();
        if best_w.is_none_or(|b| n > b.0) {
            best_w = Some((n, *key));
        }
    }
    if let Some((nw, key)) = best_w {
        let t = pw.plan_tile(key);
        if let Some(l) = t.props.iter().find(|p| matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric)) {
            // The lamp's ribbon: nearest entry of the tile.
            let mut be: Option<(f64, usize)> = None;
            if let Some(st) = street.tiles.get(&key) {
                for sp in &st.spans {
                    let e = &plan.entries[sp.0 as usize];
                    if let Some((_, d, _)) = eo_props::project(e, l.pos[0], l.pos[2]) {
                        if be.is_none_or(|b| d < b.0) {
                            be = Some((d, sp.0 as usize));
                        }
                    }
                }
            }
            if let Some((_, ei)) = be {
                let e = &plan.entries[ei];
                let (s, _, lat) = eo_props::project(e, l.pos[0], l.pos[2]).unwrap();
                let dir = if s > e.length / 2.0 { -1.0 } else { 1.0 };
                let f = eo_props::station_at(e, (s - dir * 25.0).clamp(0.0, e.length), false);
                let side = if lat >= 0.0 { 1.0 } else { -1.0 };
                // On the carriageway, a third of the half-width from the lamp's kerb, looking along under the spans.
                let u = side * e.half * 0.35;
                let (ex, ez) = ((f.x + f.nx * u) as f32, (f.z + f.nz * u) as f32);
                let eye = Vec3::new(ex, ground(ex, ez) + 1.7, ez);
                let g = eo_props::station_at(e, (s + dir * 30.0).clamp(0.0, e.length), false);
                let at = Vec3::new((g.x + g.nx * u) as f32, eye.y + 5.0, (g.z + g.nz * u) as f32);
                out.push(("lights-wires".into(), look_at(eye, at, far, aspect), format!("ribbon {} with a {:?} and {nw} overhead wires in tile {key:?}", e.id, l.model)));
            }
        }
    }
    // 4. A sign plate close up: the nearest SFMTA plate to SoMa whose face is in the face atlas
    //    (not a plain colour face), 2.4 m in front of it at its height.
    let mut best_p: Option<(f64, eo_props::Prop)> = None;
    for (_, t) in &near {
        for p in t.props.iter().filter(|p| p.model == Model::SignPlate) {
            let face = pw.js.signs.faces.get(p.variant as usize).map(|s| s.as_str()).unwrap_or("");
            if !eo_props::sign_atlas::SIGN_FACE_NAMES.contains(&face) || p.pos[1] - pw.ground(p.pos[0], p.pos[2]) > 3.5 {
                continue;
            }
            let d = (p.pos[0] - soma[0]).hypot(p.pos[2] - soma[1]);
            if best_p.as_ref().is_none_or(|b| d < b.0) {
                best_p = Some((d, *p));
            }
        }
    }
    if let Some((_, p)) = best_p {
        let n = Vec3::new(p.yaw.sin() as f32, 0.0, p.yaw.cos() as f32);
        let c = Vec3::new(p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32);
        let eye = c + n * 2.4 - Vec3::Y * 0.3;
        let face = pw.js.signs.faces.get(p.variant as usize).cloned().unwrap_or_default();
        out.push(("sign-close".into(), look_at(eye, c, far, aspect), format!("plate '{face}' ({:.2} x {:.2} m) at ({:.1}, {:.1}, {:.1})", p.scale[0], p.scale[1], p.pos[0], p.pos[1], p.pos[2])));
    }
    // 5. The props slice's own cameras (trees near Irving and 8th, the junction, its head, the parked kerb).
    for (name, cam, what) in capture_cameras(world, aspect, far) {
        out.push((format!("props-{name}"), cam, what));
    }
    out
}

// ---- capture cameras (the same with and without --no-props: chosen from the placement, not from what is drawn)

fn look_at(eye: Vec3, at: Vec3, far: f32, aspect: f32) -> eo_render::camera::Camera {
    let d = at - eye;
    let pitch = (d.y / Vec3::new(d.x, 0.0, d.z).length().max(1e-3)).atan();
    eo_render::camera::Camera { far, ..eo_render::camera::Camera::new(eye, d.x.atan2(-d.z), pitch, aspect) }
}

/// A signalised junction near Folsom & 5th, a tree-lined block near Irving
/// Street and 8th Avenue (the oracle windows' centres), a parked kerb near the first.
pub fn capture_cameras(world: &crate::World, aspect: f32, far: f32) -> Vec<(String, eo_render::camera::Camera, String)> {
    let mut out = vec![];
    let Some(street) = world.street.as_ref().map(|s| s.world.clone()) else { return out };
    let Ok(js) = eo_props::JsProps::load() else { return out };
    let Ok(ca) = eo_data::CaStandards::load(&world.paths) else { return out };
    let Ok(std) = eo_props::Standards::load(&ca) else { return out };
    let pw = PropsWorld::new(street.clone(), Arc::new(js), std); // no structures: the same cameras with and without `--structures`
    let plan = &street.plan;
    let ground = |x: f32, z: f32| street.surface_at(x as f64, z as f64, None) as f32;
    // 1. The signalised junction nearest (1600, -400) with heads.
    let soma = eo_data::groundscale::plan([1600.0f64, -400.0]); // on the scaled plan
    let mut nodes: Vec<(f64, usize)> = plan.nodes.iter().enumerate().filter(|(_, n)| n.signalised() && n.approaches.len() >= 3).map(|(i, n)| ((n.position[0] - soma[0]).hypot(n.position[1] - soma[1]), i)).collect();
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(_, ni) in nodes.iter().take(6) {
        let np = eo_props::signals::plan_node_parts(&pw, ni);
        if np.heads.len() < 2 {
            continue;
        }
        let n = &plan.nodes[ni];
        let a = &n.approaches[0];
        let e = &plan.entries[a.entry];
        let back = a.trim + 16.0;
        let side = [-a.u[1], a.u[0]];
        let off = a.half + 0.5 * if a.at_start { e.walks[0] } else { e.walks[1] };
        let ex = (n.position[0] + a.u[0] * back + side[0] * off) as f32;
        let ez = (n.position[1] + a.u[1] * back + side[1] * off) as f32;
        let eye = Vec3::new(ex, ground(ex, ez) + 1.7, ez);
        let at = Vec3::new(n.position[0] as f32, ground(n.position[0] as f32, n.position[1] as f32) + 4.0, n.position[1] as f32);
        out.push(("junction".into(), look_at(eye, at, far, aspect), format!("signalised node {} ({} heads, {} poles, {} pedestrian heads planned)", n.id, np.heads.len(), np.poles.len(), np.ped_heads.len())));
        // The first vehicle head from 7 m in front of it, a little below.
        let h = &np.heads[0];
        let f = Vec3::new(h.yaw.sin() as f32, 0.0, h.yaw.cos() as f32);
        let hp = Vec3::new(h.x as f32, h.y as f32, h.z as f32);
        let eye = hp + f * 7.0 - Vec3::Y * 1.5;
        out.push(("signal-head".into(), look_at(eye, hp, far, aspect), format!("vehicle head at ({:.1}, {:.1}, {:.1}) of node {}", h.x, h.y, h.z, n.id)));
        break;
    }
    // 2. Trees: the ribbon near (-4085, 1540) carrying the most list trees.
    let irving = eo_data::groundscale::plan([-4085.0f64, 1540.0]);
    let mut best: Option<(usize, usize)> = None;
    for (ei, e) in plan.entries.iter().enumerate() {
        let Some(p) = e.points.first() else { continue };
        if (p[0] - irving[0]).hypot(p[1] - irving[1]) > 250.0 * eo_data::groundscale::scale() {
            continue;
        }
        let n = eo_props::trees::plan_entry(&pw, ei).len();
        if best.is_none_or(|b| n > b.1) {
            best = Some((ei, n));
        }
    }
    if let Some((ei, n)) = best {
        let e = &plan.entries[ei];
        let trees = eo_props::trees::plan_entry(&pw, ei);
        if let Some(t) = trees.first() {
            let (s, _, lat) = eo_props::project(e, t.pos[0], t.pos[2]).unwrap_or((e.length / 2.0, 0.0, e.half));
            let f = eo_props::station_at(e, (s - 10.0).max(0.0), false);
            let side = if lat >= 0.0 { 1.0 } else { -1.0 };
            let u = side * (e.half - 1.5);
            let (ex, ez) = ((f.x + f.nx * u) as f32, (f.z + f.nz * u) as f32);
            let eye = Vec3::new(ex, ground(ex, ez) + 1.7, ez);
            let g = eo_props::station_at(e, (s + 30.0).min(e.length), false);
            let (ax, az) = ((g.x + g.nx * side * (e.half + 1.0)) as f32, (g.z + g.nz * side * (e.half + 1.0)) as f32);
            let at = Vec3::new(ax, ground(ax, az) + 3.0, az);
            out.push(("trees".into(), look_at(eye, at, far, aspect), format!("ribbon {} with {n} list trees planned", e.id)));
        }
    }
    // 3. A parked kerb near (1600, -400).
    let mut best: Option<(f64, usize)> = None;
    for (ei, e) in plan.entries.iter().enumerate() {
        let Some(p) = e.points.first() else { continue };
        let d = (p[0] - soma[0]).hypot(p[1] - soma[1]);
        if d > 300.0 || best.is_some_and(|b| d >= b.0) {
            continue;
        }
        if eo_props::parking::plan_entry(&pw, ei).len() >= 4 {
            best = Some((d, ei));
        }
    }
    if let Some((_, ei)) = best {
        let e = &plan.entries[ei];
        let cars = eo_props::parking::plan_entry(&pw, ei);
        let c = &cars[0];
        let side = c.side as f64;
        let f = eo_props::station_at(e, (c.station - 9.0).max(0.0), false);
        let walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
        let u = side * (e.half + walk.max(1.0) * 0.5);
        let (ex, ez) = ((f.x + f.nx * u) as f32, (f.z + f.nz * u) as f32);
        let eye = Vec3::new(ex, ground(ex, ez) + 1.7, ez);
        let g = eo_props::station_at(e, (c.station + 12.0).min(e.length), false);
        let (ax, az) = ((g.x + g.nx * side * (e.half - 1.0)) as f32, (g.z + g.nz * side * (e.half - 1.0)) as f32);
        let at = Vec3::new(ax, ground(ax, az) + 0.8, az);
        out.push(("parked".into(), look_at(eye, at, far, aspect), format!("ribbon {} kerb {} with {} cars planned", e.id, c.side, cars.len())));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_wind_leaf_shadows_keep_original_tiles_and_wait_for_their_own_ring() {
        let model = lib2::arbor_models::ARBOR_BASE;
        let tree = GpuPropInstance { model, scale: [1.; 3], ..Default::default() };
        let src = [GpuPropInstance { model: lib2::vegetation_models::V_GRASS, ..tree }, tree,
            GpuPropInstance { model: Model::Palm as u32, ..tree }];
        let mut slots = vec![];
        let key = (7, 6);
        let (props, _) = tile_rt_sources(&src, key, RING_MID, 17, Some(model), Some(&mut slots));
        assert_eq!(props.len(), 1);
        assert_eq!(slots, [19]);
        let tag = TAG_PROPS | TAG_MID | tag_of(key);
        let mut wind = WindUpload { pending: Some(tag), slots };
        let mut q = UploadQueue::new(4096);
        q.push(Job::new(tag, vec![], vec![]));
        let mut tags = HashSet::new();
        WindUpload::snapshot(&q, &mut tags);
        assert!(!wind.settle(&tags));
        assert_eq!(wind.slot(0), u32::MAX);
        let mut other = UploadQueue::new(4096);
        other.push(Job::new(TAG_PROPS | TAG_FINE | tag_of(key), vec![], vec![]));
        WindUpload::snapshot(&other, &mut tags);
        assert!(wind.settle(&tags));
        assert_eq!(wind.slot(0), 19);
        assert!(!wind.settle(&tags));
        let mut fine = WindUpload { pending: Some(TAG_PROPS | TAG_FINE | tag_of(key)), slots: vec![93] };
        assert!(!fine.settle(&tags));
        assert_eq!(fine.slot(0), u32::MAX);
    }

    #[test]
    fn held_prop_blockers_retire_without_losing_other_rings() {
        use eo_render::kit::RangeAlloc;
        let key = (-3, 1);
        let pack = |ring, n| TilePack {
            key, ring, instances: vec![EMPTY; n], lives: vec![], parked: vec![], counts: HashMap::new(), ms: 0.0,
            wires: vec![], lights: vec![], overhead_ms: 0.0, extra_counts: HashMap::new(), far: vec![], fall: vec![],
        };
        let mut held = Held::default();
        let mut arena = RangeAlloc::new(INSTANCE_CAPACITY);
        let other = RangeAlloc::new(3);
        let a = arena.alloc(6).unwrap();
        let b = arena.alloc(6).unwrap();
        let c = arena.alloc(6).unwrap();
        arena.alloc(INSTANCE_CAPACITY - 18).unwrap();
        let used = [arena.used, 0, 0];
        let _ = held.hold(pack(0, 11), (1, 0), used, "instance");
        let _ = held.hold(pack(RING_FINE, INSTANCE_CAPACITY as usize + 1), (1, 0), used, "instance");
        let why = held.blockers([&arena, &other, &other]);
        assert!(why.contains("instances full: need 11"));
        assert!(why.contains("instances oversized"));
        assert!(held.again([arena.used, 1, 1]).is_empty());
        arena.free(a, 6);
        arena.free(c, 6);
        assert!(held.blockers([&arena, &other, &other]).contains("fragmented"));
        let used = [arena.used, 0, 0];
        let retry = held.again(used);
        assert_eq!(retry.len(), 1);
        let _ = held.hold(pack(0, 11), (1, 0), used, "instance");
        assert!(held.again(used).is_empty());
        // Same use, now contiguous. The oversized fine cell still cannot fit.
        assert_eq!(arena.alloc(6), Some(a));
        arena.free(b, 6);
        assert_eq!(arena.first_fit(11), Some(b));
        held.freed = true;
        assert_eq!(held.again([arena.used, 0, 0]).len(), 1);
        assert!(held.again([0, 0, 0]).is_empty());
        held.cancel(0, &HashSet::from([key]));
        assert_eq!(held.packs.len(), 1);
        held.cancel(RING_FINE, &HashSet::from([key]));
        assert!(held.packs.is_empty());
    }

    /// A full arena keeps a planned tile and tries it again only once its use has changed.
    #[test]
    fn props_wait_for_room_in_a_full_arena() {
        let pack = |ring, key, n| TilePack {
            key, ring, instances: vec![EMPTY; n], lives: vec![], parked: vec![], counts: HashMap::new(), ms: 0.0, wires: vec![], lights: vec![],
            overhead_ms: 0.0, extra_counts: HashMap::new(), far: vec![], fall: vec![],
        };
        let mut arena = eo_render::kit::RangeAlloc::new(100);
        let taken = arena.alloc(80).unwrap();
        let mut held = Held::default();
        // no room: the first is said, the second is not; a cell's newer plan takes its older one's place
        assert_eq!(arena.alloc(40), None);
        assert!(held.hold(pack(0, (1, 1), 40), (7, 0), [arena.used, 0, 0], "instance").unwrap().contains("instance arena full"));
        assert!(held.hold(pack(RING_FINE, (1, 1), 30), (7, 0), [arena.used, 0, 0], "instance").is_none());
        assert!(held.hold(pack(RING_FINE, (1, 1), 35), (8, 0), [arena.used, 0, 0], "instance").is_none());
        // nothing given back: not tried, however many frames pass
        for _ in 0..3 {
            assert!(held.again([arena.used, 0, 0]).is_empty());
        }
        assert_eq!(held.packs.len(), 2);
        // room given back: both once, whole, in the order they came
        arena.free(taken, 80);
        let again = held.again([arena.used, 0, 0]);
        assert_eq!(again.iter().map(|(p, stamp)| (p.ring, p.instances.len(), *stamp)).collect::<Vec<_>>(), [(0, 40, (7, 0)), (RING_FINE, 35, (8, 0))]);
        assert!(again.iter().all(|(p, _)| arena.alloc(p.instances.len() as u32).is_some()));
        assert!(held.again([arena.used, 0, 0]).is_empty());
    }

    #[test]
    fn rt_fig_uses_original_arena_index_and_exact_uploaded_tree() {
        let key = (-13, 27);
        let model = lib2::arbor_models::ARBOR_BASE;
        let tree = GpuPropInstance { pos: [3.0, 7.0, -4.0], yaw: 1.25, scale: [1.3, 0.9, 1.1], model, variant: 17, ..Default::default() };
        let pack = [
            GpuPropInstance { model: lib2::vegetation_models::V_GRASS, ..tree },
            GpuPropInstance { model: Model::Palm as u32, ..tree },
            tree,
        ];
        let (ordinary, unsupported) = tile_rt_instances(&pack, key, 0, 700, None);
        assert!(unsupported.is_none());
        assert_eq!(ordinary.len(), 2);
        let (other, selected) = tile_rt_instances(&pack, key, 0, 700, Some(model));
        assert_eq!(other, [ordinary[0]]);
        let mut selected = selected.unwrap();
        let eye = Vec3::from(tree.pos);
        let tag = TAG_PROPS | tag_of(key);
        let mut queued = UploadQueue::new(4096);
        queued.push(Job::new(tag, vec![], vec![]));
        assert_eq!(selected.live(&queued, eye), None);
        // The next pump sees this job submitted. The same key in a different ring is still pending.
        let mut submitted = UploadQueue::new(4096);
        submitted.push(Job::new(tag | TAG_FINE, vec![], vec![]));
        let expected = Some((702, ordinary[1]));
        assert_eq!(selected.live(&submitted, eye), expected);
        let edge = eye + Vec3::X * eo_render::rt_scene::RT_PROP_RADIUS_M;
        assert_eq!(selected.live(&submitted, edge), expected);
        assert_eq!(selected.live(&submitted, edge + Vec3::X * 0.25), None);
        assert_eq!(selected.live(&submitted, edge), expected);
    }

    #[test]
    fn rt_fig_full_record_publishes_only_with_the_completion_tag() {
        const STRIDE: usize = size_of::<GpuPropInstance>();
        let key = (69, -56);
        let at = 143;
        let model = lib2::arbor_models::ARBOR_BASE;
        let tree = GpuPropInstance {
            pos: [3., 7., -4.], yaw: 0.75, scale: [1.2, 0.89, 0.62], model, variant: 23, lamp: 37, ..Default::default()
        };
        // The first 4 KiB ends well after index 3 but inside index 85.
        for (i, ring) in [(3, false), (85, true)] {
            let mut pack = vec![GpuPropInstance { model: Model::Palm as u32, ..tree }; 97];
            pack[i] = tree;
            let (_, mut selected) = tile_rt_instances(&pack, key, 0, at, Some(model));
            let mut writes = vec![];
            let mut finish = vec![];
            queue_prop_instances(&pack, at, selected.as_deref(), &mut writes, &mut finish);
            assert_eq!((writes.len(), finish.len()), (1, 1));
            let (bulk, publish) = (&writes[0], &finish[0]);
            assert!(matches!(bulk.target, Target::PropInstances) && matches!(publish.target, Target::PropInstances));
            assert_eq!(bulk.offset, u64::from(at) * STRIDE as u64);
            assert_eq!(publish.offset, bulk.offset + (i * STRIDE) as u64);
            let mut arena = bulk.data.bytes().to_vec();
            let slot = i * STRIDE..(i + 1) * STRIDE;
            assert_eq!(&arena[slot.clone()], bytemuck::bytes_of(&EMPTY));
            assert_eq!(publish.data.bytes(), bytemuck::bytes_of(&tree));
            arena[slot].copy_from_slice(publish.data.bytes());
            assert_eq!(arena.as_slice(), bytemuck::cast_slice::<GpuPropInstance, u8>(&pack));

            let tag = TAG_PROPS | tag_of(key);
            let mut queue = UploadQueue::new(4096).with_ring(ring);
            queue.push(Job::new(tag, writes, finish));
            assert_eq!(queue.pending_bytes(), (arena.len() + STRIDE) as u64);
            assert!(selected.as_mut().unwrap().live(&queue, Vec3::ZERO).is_none());
            assert_eq!(queue.cancel(|t| t != tag), [tag]);
            drop(selected); // the canceled resident can never publish its old instance
            assert_eq!(queue.pending_bytes(), 0);
        }
    }

    #[test]
    fn rt_fig_no_handoff_keeps_the_original_bulk_upload() {
        let pack = [GpuPropInstance { model: Model::Palm as u32, ..Default::default() }; 3];
        let mut writes = vec![];
        let mut finish = vec![];
        queue_prop_instances(&[], 10, None, &mut writes, &mut finish);
        assert!(writes.is_empty() && finish.is_empty());
        queue_prop_instances(&pack, 10, None, &mut writes, &mut finish);
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].offset, 10 * size_of::<GpuPropInstance>() as u64);
        assert_eq!(writes[0].data.bytes(), bytemuck::cast_slice::<GpuPropInstance, u8>(&pack));
        assert!(finish.is_empty());
    }

    #[test]
    fn rt_fig_reuse_requires_a_new_upload_and_unique_close_instance() {
        let key = (7, -2);
        let model = lib2::arbor_models::ARBOR_BASE;
        let tree = GpuPropInstance { model, scale: [1.0; 3], ..Default::default() };
        let make = |pack: &[GpuPropInstance], ring, at| {
            let (ordinary, selected) = tile_rt_instances(pack, key, ring, at, Some(model));
            assert!(ordinary.is_empty());
            selected
        };
        let mut uploads = UploadQueue::new(4096);
        let mut original = make(&[tree], 0, 31).unwrap();
        let owner = original.live(&uploads, Vec3::ZERO).unwrap();
        assert_eq!(owner.0, 31);
        drop(original); // evict the slot before reusing its address
        let tag = TAG_PROPS | tag_of(key);
        uploads.push(Job::new(tag, vec![], vec![]));
        let mut reuse = make(&[tree], 0, 31).unwrap();
        assert!(reuse.live(&uploads, Vec3::ZERO).is_none());
        assert_eq!(uploads.cancel(|t| t != tag), [tag]);
        drop(reuse); // cancelling a tile also drops its resident slot
        let moved = GpuPropInstance { yaw: 0.5, ..tree };
        let next = make(&[moved], 0, 79).unwrap().live(&uploads, Vec3::ZERO).unwrap();
        assert_eq!(next, (79, eo_render::rt_scene::RtPropInstance { yaw: moved.yaw, ..owner.1 }));
        assert!(make(&[tree, moved], 0, 31).unwrap().live(&uploads, Vec3::ZERO).is_none());
        assert!(make(&[tree], RING_FINE, 31).is_none());
        assert!(make(&[tree], RING_MID, 31).is_none());
    }

    #[test]
    fn props_load_distinguishes_pending_completed_and_disconnected_workers() {
        let (tx, rx) = std::sync::mpsc::channel();
        assert_eq!(PropsRuntime::load_result(&rx, "worker"), None);
        tx.send(Ok(42)).unwrap();
        drop(tx);
        assert_eq!(PropsRuntime::load_result(&rx, "worker"), Some(Ok(42)));
        assert!(PropsRuntime::load_result(&rx, "worker").unwrap().unwrap_err().contains("worker"));
    }

    /// (`--leaf-fall`) the season: the plane's autumn fall about eight times its summer's, the gum's
    /// and box's summer shed half as many again, the others the same all year; the nearest trees
    /// first, the far ones and other tiles' left out, at most `FALL_TREES`.
    #[test]
    fn the_leaves_fall_by_season_from_the_nearest_trees() {
        assert!((fall_season(0, 318.0) - 6.0).abs() < 0.01 && (fall_season(0, 150.0) - 1.0).abs() < 0.01);
        assert!((fall_season(1, 210.0) - 1.5).abs() < 0.01 && (fall_season(5, 318.0) - 1.0).abs() < 1e-6);
        // across the year's end the bump wraps
        assert!(fall_season(0, 360.0) > 1.5 && fall_season(0, 5.0) < fall_season(0, 360.0));
        let tree = |x: f32, z: f32| eo_render::props::FallTree { pos: [x, 0.0, z], height: 10.0, crown_r: 3.0, rate: 0.05, kind: 0.0, ..Default::default() };
        let mut slots: HashMap<Key, Slot> = HashMap::new();
        let resident = |fall: Vec<eo_render::props::FallTree>| Slot::Resident { at: 0, n: 0, lamps: vec![], signs: vec![], parked: Arc::new(vec![]), counts: HashMap::new(), wire_at: 0, wire_n: 0, light_at: 0, light_n: 0, extra: HashMap::new(), bounds: None, wire_bounds: None, rt_props: vec![], rt_fig: None, wind: None, fall: Arc::new(fall) };
        let mut many: Vec<_> = (0..100).map(|i| tree(1.0 + (i % 10) as f32 * 4.0, 1.0 + (i / 10) as f32 * 4.0)).collect();
        many.push(tree(120.0, 1.0)); // past the reach
        slots.insert((0, 0), resident(many));
        let list = fall_trees(&slots, Vec3::new(0.0, 1.7, 0.0), 318.0);
        assert_eq!(list.len(), eo_render::props::FALL_TREES);
        assert_eq!(list[0].pos, [1.0, 0.0, 1.0]);
        let d = |t: &eo_render::props::FallTree| t.pos[0].hypot(t.pos[2]);
        assert!(list.windows(2).all(|w| d(&w[0]) <= d(&w[1]) + 1e-4), "nearest first");
        assert!(list.iter().all(|t| (t.rate - 0.05 * 6.0).abs() < 0.01), "autumn: six times the tree's 0.05");
    }

    /// (`--breakaway-props`) a loose post and its plate are drawn on the body, the rest of the tile
    /// is not written, and it all goes back.
    #[test]
    fn a_loose_prop_is_drawn_on_its_body_with_what_it_carries() {
        use glam::{DQuat, DVec3};
        let at = |model: Model, pos: [f32; 3], yaw: f32| GpuPropInstance { pos, yaw, scale: [1.0; 3], model: model as u32, pad: 7, ..Default::default() };
        let cooked = [at(Model::Bench, [0.0; 3], 0.0), at(Model::SignPost, [10.0, 2.0, 20.0], 0.5), at(Model::SignPlate, [10.0, 4.0, 20.05], 0.5)];
        let rt: Vec<_> = cooked[1..].iter().map(|g| eo_render::rt_scene::RtPropInstance { orientation: Default::default(), pos: g.pos, yaw: g.yaw, scale: g.scale, model: g.model, variant: 0, color: [1.0; 3] }).collect();
        let resident = |at: u32| Slot::Resident { at, n: 3, lamps: vec![], signs: vec![], parked: Arc::new(vec![]), counts: HashMap::new(), wire_at: 0, wire_n: 0, light_at: 0, light_n: 0, extra: HashMap::new(), bounds: eo_render::props::PropRegion::from_instances(&cooked), wire_bounds: None, rt_props: rt.clone(), rt_fig: None, wind: None, fall: Arc::new(vec![]) };
        let mut slots: HashMap<Key, Slot> = HashMap::from([((0, 0), resident(100))]);
        let parts = |key: Key, i: u32| (key == (0, 0) && i == 0).then(|| vec![(1, cooked[1]), (2, cooked[2])]);
        let body = |at: DVec3, turn: DQuat| [LoosePose { id: 9, key: (0, 0), index: 0, home: DVec3::new(10.0, 2.0, 20.0), home_yaw: 0.5, at, turn }];
        // as the shader places a point of it (props_types.wgsl `pr_afloat_turn`, then `pr_rot`)
        let placed = |g: &GpuPropInstance, p: DVec3| {
            assert_eq!((g.lamp, g.pad >> 31), (LOOSE_LAMP, 1));
            let roll = f64::from((g.pad & 0xffff) as u16 as i16) * 1e-4;
            let pitch = f64::from((((g.pad >> 16) & 0x7fff) << 1) as u16 as i16 / 2) * 1e-4;
            let (r, c) = (roll.sin(), roll.cos());
            let a = DVec3::new(p.x * c - p.y * r, p.x * r + p.y * c, p.z);
            let (r, c) = (pitch.sin(), pitch.cos());
            let a = DVec3::new(a.x, a.y * c - a.z * r, a.y * r + a.z * c);
            let (r, c) = f64::from(g.yaw).sin_cos();
            DVec3::from(g.pos.map(f64::from)) + DVec3::new(a.x * c + a.z * r, a.y, -a.x * r + a.z * c)
        };
        let mut drawn = LooseProps::default();
        let mut run = |slots: &mut HashMap<Key, Slot>, loose: &[LoosePose], pending: bool| {
            let mut writes = vec![];
            let traced = drawn.follow(slots, loose, parts, |_| pending, &mut writes);
            (writes, traced)
        };
        let traced = |slots: &HashMap<Key, Slot>| match &slots[&(0, 0)] {
            Slot::Resident { rt_props, .. } => rt_props.clone(),
            _ => unreachable!(),
        };
        // turned every way, and gone 30 m
        let stood = DQuat::from_rotation_y(0.5);
        for (yaw, pitch, roll) in [(0.5, 0.0, 0.0), (2.0, 1.5, 0.3), (-3.0, -1.2, 3.0), (0.1, 0.4, -2.9)] {
            let turn = DQuat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll);
            let to = DVec3::new(40.0, 2.5, 25.0 + yaw);
            assert!(run(&mut slots, &body(to, turn), true).0.is_empty() || yaw != 0.5, "not before its tile is up");
            let (writes, _) = run(&mut slots, &body(to, turn), false);
            assert_eq!(writes.iter().map(|w| w.0).collect::<Vec<_>>(), if yaw == 0.5 { vec![101, 102] } else { vec![] }, "written once a pose");
            for g in [&cooked[1], &cooked[2]] {
                let now = loose_instance(g, &body(to, turn)[0]);
                for p in [DVec3::new(0.3, 1.0, -0.2), DVec3::new(-0.1, 0.0, 0.4)] {
                    let world = DVec3::from(g.pos.map(f64::from)) + DQuat::from_rotation_y(0.5) * p;
                    let want = to + turn * (stood.inverse() * (world - DVec3::new(10.0, 2.0, 20.0)));
                    assert!(placed(&now, p).distance(want) < 1e-3, "{:?} against {want:?}", placed(&now, p));
                }
            }
        }
        // This yaw-only proxy leaves the traced scene on its side. The tile box still reaches it.
        assert!(traced(&slots).iter().all(|r| r.pos[1] == RT_GONE_Y));
        let Slot::Resident { bounds: Some(b), .. } = &slots[&(0, 0)] else { unreachable!() };
        assert!(b.max[0] >= 40.0 && b.min[0] <= 0.0);
        // back where it stood, bit for bit
        let (writes, retraced) = run(&mut slots, &[], false);
        assert_eq!(writes, [(101, cooked[1]), (102, cooked[2])]);
        assert!(retraced && traced(&slots) == rt);
        assert!(run(&mut slots, &[], false).0.is_empty());
        // Spinning around the post changes both yaw values even when the
        // post is stationary and the plate moves only a few millimetres.
        let home = DVec3::from(cooked[1].pos.map(f64::from));
        let yaw = 0.5 + 2.0 * f64::from(eo_render::rt_scene::DYN_PROP_YAW_RAD);
        let spin = DQuat::from_rotation_y(yaw);
        let check_trace = |slots: &HashMap<Key, Slot>, writes: &[(u32, GpuPropInstance)]| {
            assert_eq!(writes.len(), 2);
            let rows = traced(slots);
            assert_eq!(rows.len(), writes.len());
            for (r, (_, now)) in rows.iter().zip(writes) {
                assert_eq!((r.model, r.pos, r.yaw), (now.model, now.pos, now.yaw));
            }
        };
        let (writes, changed) = run(&mut slots, &body(home, spin), false);
        assert!(changed);
        check_trace(&slots, &writes);
        let (same, changed) = run(&mut slots, &body(home, spin), false);
        assert!(same.is_empty() && !changed);

        // Tiny motions accumulate from the last traced pose. The plate
        // alone then exceeds the threshold when the upright body leans.
        let step = DVec3::X * f64::from(eo_render::rt_scene::DYN_PROP_MOVE_M);
        let still = traced(&slots);
        assert!(!run(&mut slots, &body(home + step * 0.5, spin), false).1);
        assert_eq!(traced(&slots), still);
        let slide = home + step * 1.25;
        let (writes, changed) = run(&mut slots, &body(slide, spin), false);
        assert!(changed);
        check_trace(&slots, &writes);
        let lean = spin * DQuat::from_rotation_x(0.13);
        let pivot = slide + step * 0.25;
        let (writes, changed) = run(&mut slots, &body(pivot, lean), false);
        assert!(changed);
        check_trace(&slots, &writes);
        // A tilted body exits once and can rejoin without translating.
        assert!(run(&mut slots, &body(pivot, DQuat::from_rotation_x(0.3)), false).1);
        assert!(traced(&slots).iter().all(|r| r.pos[1] == RT_GONE_Y));
        assert!(!run(&mut slots, &body(pivot, DQuat::from_rotation_x(0.4)), false).1);
        let (writes, changed) = run(&mut slots, &body(pivot, spin), false);
        assert!(changed);
        check_trace(&slots, &writes);
        assert!(run(&mut slots, &[], false).1);
        assert_eq!(traced(&slots), rt);
        // a tile that was dropped and is drawn again elsewhere is written again
        let lies = body(DVec3::new(12.0, 2.1, 20.0), DQuat::from_rotation_x(1.5));
        assert_eq!(run(&mut slots, &lies, false).0.len(), 2);
        slots.insert((0, 0), Slot::Requested);
        assert!(run(&mut slots, &lies, false).0.is_empty());
        slots.insert((0, 0), resident(500));
        assert_eq!(run(&mut slots, &lies, false).0.iter().map(|w| w.0).collect::<Vec<_>>(), [501, 502]);
    }

    /// (`--arbor`) a tagged street tree takes its arbor model at its street form's drawn size; an
    /// untagged one (every tree with the switch off) keeps its street form.
    #[test]
    fn a_tagged_tree_takes_its_arbor_model_at_its_street_size() {
        use eo_props::arbor::{Taxon, slot, tag_variant};
        let facts = ArborFacts { arbor: vec![[4.0, 8.0]; slot(Taxon::SouthernMagnolia, 2) + 1], street: vec![[6.0, 10.0]; 12], fit: false };
        let v = tag_variant(3, Taxon::WaterGum, 2);
        let (model, scale, tint) = facts.place(v, [0.9, 1.1, 0.9], [10.0, 0.0, 20.0]).unwrap();
        assert_eq!(model, lib2::arbor_models::ARBOR_BASE + slot(Taxon::WaterGum, 2) as u32);
        // the street form's drawn size, within the tree's own jitter
        // the street form's drawn height; the width toward the street form's within ARBOR_SPREAD of
        // the height's scale (here 1.35 / 1.375 wide over tall: inside it), each with the tree's jitter
        let near = |a: f32, b: f32, k: f32| (a / b - 1.0).abs() <= k + 1e-6;
        assert!(near(scale[0], 0.9 * 6.0 / 4.0, 0.06) && near(scale[2], 0.9 * 6.0 / 4.0, 0.06) && near(scale[1], 1.1 * 10.0 / 8.0, 0.05), "{scale:?}");
        // a street form far wider than the grown crown: the width held to ARBOR_SPREAD x the height's scale
        let wide = ArborFacts { arbor: vec![[2.0, 8.0]; 1], street: vec![[8.0, 8.0]; 1], fit: false };
        let (_, ws, _) = wide.place(tag_variant(0, Taxon::LondonPlane, 0), [1.0; 3], [3.0, 0.0, 4.0]).unwrap();
        assert!(ws[0] / ws[1] <= eo_props::arbor::fit::ARBOR_SPREAD * 1.06 / 0.95 + 1e-4, "{ws:?}");
        assert!((-1.0..=1.0).contains(&tint));
        // the same tree the same; its neighbour its own
        assert_eq!(facts.place(v, [0.9, 1.1, 0.9], [10.0, 0.0, 20.0]), Some((model, scale, tint)));
        assert_ne!(facts.place(v, [0.9, 1.1, 0.9], [16.0, 0.0, 20.0]).unwrap().1, scale);
        for street in 0..12u16 {
            assert!(facts.place(street, [1.0; 3], [0.0; 3]).is_none(), "untagged variant {street}");
        }
    }

    /// With `--arbor-fit` (enabled by measured High and Hyper play) a
    /// tagged tree keeps its tagged variant (the walk picked it by the drawn height, the same at
    /// every level and far), stretched from the height the variant stands for
    /// (`fit::planned_heights`) and held inside `FIT_RANGE` on every axis, and the falling leaves
    /// and the canopy map take its drawn size from it; without it the placement is as before
    /// (stretched from the grown height) and they take the street form's.
    #[test]
    fn arbor_fit_parses_and_holds_the_tagged_variant() {
        use eo_props::arbor::fit::{FIT_RANGE, planned_heights};
        use eo_props::arbor::{Taxon, VARIANTS, slot, tag_variant};
        let d = Props2Args::default();
        assert!(!d.arbor_fit);
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--no-arbor-fit") && !a.arbor_fit && a.parse_flag("--no-props2") && !a.arbor_fit && a.parse_flag("--arbor-fit") && a.arbor_fit);
        // the water gum's variants grown 5, 6, .., 20 m
        let mut arbor = vec![[4.0, 8.0]; slot(Taxon::SouthernMagnolia, VARIANTS - 1) + 1];
        for v in 0..VARIANTS {
            arbor[slot(Taxon::WaterGum, v)] = [4.0, 5.0 + v as f32];
        }
        for variant in [0, 5, 15] {
            let (grown, planned) = (5.0 + variant as f32, planned_heights()[slot(Taxon::WaterGum, variant)]);
            // a street form drawing 1.1 x its height = the height the variant stands for
            let old = ArborFacts { arbor: arbor.clone(), street: vec![[6.0, planned / 1.1]; 12], fit: false };
            let fit = ArborFacts { fit: true, ..old.clone() };
            let v = tag_variant(3, Taxon::WaterGum, variant);
            for k in 0..64 {
                let pos = [k as f64 * 7.0, 0.0, 20.0];
                let prop = eo_props::Prop { model: eo_props::Model::Tree, pos, yaw: 0.0, scale: [0.9, 1.1, 0.9], variant: v, live: eo_props::Live::None };
                let (m0, s0, t0) = old.place(v, prop.scale, pos).unwrap();
                let (m1, s1, t1) = fit.place(v, prop.scale, pos).unwrap();
                let tagged = lib2::arbor_models::ARBOR_BASE + slot(Taxon::WaterGum, variant) as u32;
                assert_eq!((m0, m1, t0), (tagged, tagged, t1), "the tagged variant, with the fit or without");
                assert!((grown * s0[1] / planned - 1.0).abs() <= 0.05 + 1e-4, "without: drawn at the street form's height: {grown} x {s0:?}");
                assert!(s1.iter().all(|s| (FIT_RANGE[0]..=FIT_RANGE[1]).contains(s)), "{s1:?} (grown {grown} m)");
                assert!((s1[1] - 1.0).abs() <= 0.05 + 1e-4, "with: stretched from the planned {planned} m ({s1:?})");
                assert_eq!(old.drawn_dims(&prop), None, "without: the street form's size");
                let [h, r] = fit.drawn_dims(&prop).unwrap();
                assert!((h - grown * s1[1]).abs() < 1e-4 && (r - 0.25 * 4.0 * (s1[0] + s1[2])).abs() < 1e-4, "with: its own ({h}, {r})");
            }
        }
    }

    /// The vegetation programme's switches: off by default, both forms of each parse and set
    /// only it, `--no-props2` keeps them, `--veg-baseline` turns every one off, and each reaches
    /// its crate's flag (the cook's, the placement's, the renderer's bit).
    #[test]
    fn the_vegetation_programme_switches_parse_and_carry() {
        let d = Props2Args::default();
        assert_eq!(d.veg, VegSwitches::default());
        let mut all = VegSwitches::default();
        for (on, off, f) in VegSwitches::SWITCHES {
            let mut a = Props2Args::default();
            assert!(a.parse_flag(on), "{on}");
            let mut want = VegSwitches::default();
            *f(&mut want) = true;
            assert_eq!(a.veg, want, "{on} sets only its own");
            assert!(a.parse_flag("--no-props2") && a.veg == want, "--no-props2 keeps {on}");
            assert!(a.parse_flag(off) && a.veg == VegSwitches::default(), "{off}");
            *f(&mut all) = true;
        }
        assert_eq!(all.cook_flags(), eo_props::arbor::CookFlags { crown_v2: true, crown_bake: true, trunk_base: true, cards_v2: true, arbor2: false, arbor_fit: false });
        assert_eq!(all.variety_flags(), eo_props::arbor::variety::VarietyFlags { tree_variety: true, tree_taxa: true });
        assert_eq!(all.render_bits(), eo_render::props::VEG_ALL, "every renderer bit has its switch");
        let base = VegSwitches { baseline: true, leaf_diag: 3, ..all };
        assert_eq!(base.resolved(), VegSwitches { baseline: true, leaf_diag: 3, ..VegSwitches::default() });
        assert_eq!((base.cook_flags(), base.render_bits()), (eo_props::arbor::CookFlags::OFF, 0), "--veg-baseline turns every programme switch off");
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--veg-baseline") && a.veg.baseline && a.parse_flag("--no-veg-baseline") && !a.veg.baseline);
        for (v, ok) in [("0", Some(0)), ("5", Some(5)), ("6", None), ("x", None)] {
            assert_eq!(VegSwitches::parse_leaf_diag(v).ok(), ok, "--leaf-diag {v}");
        }
    }

    /// The street trees' instance words that eo-props `veg_instance` lays out for the
    /// programme (`lamp`, `pad`) are free on the base: the one writer of a street tree's
    /// instance (the props tile's loop) writes `lamp` 0 for every prop and `pad` only for a
    /// district light; the words' other writers (the ground plants, the vegetation layer) write
    /// their own models' instances.
    #[test]
    fn no_street_tree_writes_its_lamp_or_pad_word() {
        let src = include_str!("props.rs");
        let at = src.find("variant: if p.model == Model::Tree { eo_props::arbor::untag_variant(p.variant).0 as u32 } else { p.variant as u32 },").expect("the props tile's instance");
        let block = &src[at..at + 400];
        assert!(block.contains("lamp: 0,"), "a street tree's lamp word is 0");
        assert!(block.contains("pad: if district { lamp_seed(p.pos) } else { 0 },"), "only a district light's pad word is set");
        assert!(src.contains("let district = matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric | Model::LampEmbarcadero);"));
        for (file, text) in [("props/ground_plants.rs", include_str!("props/ground_plants.rs")), ("props/vegetation.rs", include_str!("props/vegetation.rs"))] {
            assert!(!text.contains("Model::Tree as u32") && !text.contains("ARBOR_BASE"), "{file} writes no street tree's instance");
        }
    }

    #[test]
    fn the_arbor_switches_are_off_by_default_and_survive_no_props2() {
        let mut a = Props2Args::default();
        assert!(!a.arbor && !a.leaf_pbr);
        assert!(a.parse_flag("--arbor") && a.parse_flag("--leaf-pbr") && a.arbor && a.leaf_pbr);
        assert!(a.parse_flag("--no-props2") && a.arbor && a.leaf_pbr, "--no-props2 keeps the opt-in tree switches as it keeps --tree-species");
        assert!(a.parse_flag("--no-arbor") && a.parse_flag("--no-leaf-pbr") && !a.arbor && !a.leaf_pbr);
    }

    #[test]
    fn a_new_date_is_a_new_vegetation_epoch() {
        let g3 = eo_landmarks::vegetation::Gg3::ALL;
        // the headland photograph's 13 April (green, in bloom) and 22 September (cured, none).
        assert_ne!(veg_epoch_on(103.0, g3), veg_epoch_on(265.0, g3));
        assert_eq!(veg_epoch_on(103.0, g3), veg_epoch_on(103.0, g3));
        // the bloom alone (same season step) changes it too: 1 June, the window just shut.
        assert_ne!(veg_epoch_on(140.0, g3), veg_epoch_on(160.0, g3));
    }

    #[test]
    fn the_species_table_and_size_corrections_are_off_by_default_and_parse() {
        let d = Props2Args::default();
        assert!(!d.species_table && !d.allometry_fix && !d.young_trees);
        let mut a = Props2Args::default();
        for flag in ["--species-table", "--allometry-fix", "--young-trees"] {
            assert!(a.parse_flag(flag), "{flag}");
        }
        assert!(a.species_table && a.allometry_fix && a.young_trees);
        // --no-props2 leaves them as they were, as it does the other tree switches.
        assert!(a.parse_flag("--no-props2") && a.species_table && a.allometry_fix && a.young_trees);
        for flag in ["--no-species-table", "--no-allometry-fix", "--no-young-trees"] {
            assert!(a.parse_flag(flag), "{flag}");
        }
        assert!(!a.species_table && !a.allometry_fix && !a.young_trees);
    }

    #[test]
    fn inventory_trees_are_off_by_default_and_their_switches_toggle_them() {
        assert!(!Props2Args::default().inventory_trees);
        for (flag, on) in [("--no-inventory-trees", false), ("--inventory-trees", true), ("--no-street-trees", false)] {
            let mut a = Props2Args::default();
            a.inventory_trees = !on;
            assert!(a.parse_flag(flag) && a.inventory_trees == on, "{flag}");
        }
        // opt-in: the street-tree group turns its members on, not this one.
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--street-trees") && a.tree_keep && !a.inventory_trees);
        // --no-props2 leaves it as it was, as it does the other tree switches.
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--no-inventory-trees") && a.parse_flag("--no-props2") && !a.inventory_trees);
    }

    #[test]
    fn tree_walk_room_is_off_by_default_and_its_switches_toggle_it() {
        assert!(!Props2Args::default().tree_walk_room);
        for (flag, on) in [("--no-tree-walk-room", false), ("--tree-walk-room", true), ("--no-street-trees", false)] {
            let mut a = Props2Args::default();
            a.tree_walk_room = !on;
            assert!(a.parse_flag(flag) && a.tree_walk_room == on, "{flag}");
        }
        // opt-in: the street-tree group turns its members on, not this one.
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--street-trees") && a.tree_keep && !a.tree_walk_room);
        // --no-props2 leaves it as it was, as it does the other tree switches.
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--tree-walk-room") && a.parse_flag("--no-props2") && a.tree_walk_room);
    }

    #[test]
    fn palm_leaf_albedo_is_off_by_default_and_its_switches_toggle_it() {
        assert!(!Props2Args::default().palm_leaf_albedo);
        for (flag, on) in [("--no-palm-leaf-albedo", false), ("--palm-leaf-albedo", true)] {
            let mut a = Props2Args::default();
            a.palm_leaf_albedo = !on;
            assert!(a.parse_flag(flag) && a.palm_leaf_albedo == on, "{flag}");
        }
        // --no-props2 leaves it as it was (the corridor palms are landmarks, not props).
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--palm-leaf-albedo") && a.parse_flag("--no-props2") && a.palm_leaf_albedo);
    }

    #[test]
    fn wall_meter_model_is_on_by_default_and_its_switches_toggle_it() {
        assert!(Props2Args::default().wall_meter_model);
        for flag in ["--no-wall-meter-model", "--no-props2", "--no-signals"] {
            let mut a = Props2Args::default();
            assert!(a.parse_flag(flag));
            assert!(!a.wall_meter_model, "{flag}");
        }
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--no-wall-meter-model") && a.parse_flag("--wall-meter-model") && a.wall_meter_model);
    }

    #[test]
    fn signal_light_is_on_by_default_and_its_switches_turn_it_off() {
        assert!(Props2Args::default().signal_light);
        for flag in ["--no-signal-light", "--no-props2"] {
            let mut a = Props2Args::default();
            assert!(a.parse_flag(flag));
            assert!(!a.signal_light, "{flag}");
        }
        let mut a = Props2Args::default();
        assert!(a.parse_flag("--no-signal-light") && a.parse_flag("--signal-light") && a.signal_light);
    }

    #[test]
    fn pole_lamps_are_on_and_their_switch_turns_them_off() {
        let mut a = Props2Args::default();
        assert!(a.pole_lamps, "a utility-pole street is lit unless asked");
        assert!(a.parse_flag("--no-pole-lamps") && !a.pole_lamps);
        assert!(a.parse_flag("--pole-lamps") && a.pole_lamps);
    }

    #[test]
    fn parked_car_pose_sits_flush_on_steep_hill_and_cross_slope() {
        // Plane y(x, z) = 57.2 - 0.14 * x + 0.05 * z (steep uphill toward -X, like Liberty St,
        // plus a 5% cross-slope toward +Z).
        let plane = |x: f64, z: f64| 57.2 - 0.14 * x + 0.05 * z;
        let (x0, z0) = (-725.0, 2848.0);
        let ref_y = plane(x0, z0);
        let yaw = -1.64_f64; // facing uphill west-southwest
        let (zf, zr, ht) = (1.45, -1.35, 0.82); // asymmetric wheelbase
        let (y, rot) = parked_car_pose(x0, ref_y, z0, yaw, zf, zr, ht, |px, pz, _| Some(plane(px, pz)));
        assert!((y - ref_y).abs() < 1e-3, "datum y {y} != plane {ref_y}");
        // Every one of the four tyre contact patches must sit flush on the inclined plane (< 2 mm).
        for &(lx, lz) in &[(ht, zf), (-ht, zf), (ht, zr), (-ht, zr)] {
            let p = Vec3::new(x0 as f32, y as f32, z0 as f32) + rot * Vec3::new(lx as f32, 0.0, lz as f32);
            let want_y = plane(p.x as f64, p.z as f64);
            assert!(
                (p.y as f64 - want_y).abs() < 2e-3,
                "wheel ({lx}, {lz}) at ({:.2}, {:.4}, {:.2}) misses road {:.4} by {:.4} m",
                p.x, p.y, p.z, want_y, (p.y as f64 - want_y).abs()
            );
        }
    }

    #[test]
    fn parked_car_pose_ignores_curb_step_when_curbside_wheel_leaves_carriageway() {
        // Road runs along +Z with +10% uphill grade and -2% cross-fall toward the right kerb (x < 0).
        // For x < -0.5 the sample leaves Layer::Carriageway (returns None because of the raised sidewalk).
        let road = |x: f64, z: f64| 10.0 + 0.10 * z + 0.02 * x;
        let (y, rot) = parked_car_pose(0.0, 10.0, 0.0, 0.0, 1.4, -1.4, 0.8, |px, pz, _| {
            (px >= -0.5).then(|| road(px, pz))
        });
        assert!((y - 10.0).abs() < 1e-3, "curbside None must not lift datum y ({y})");
        // Verify all four wheel contact points still match the carriageway plane (not the raised sidewalk!).
        for &(lx, lz) in &[(0.8, 1.4), (-0.8, 1.4), (0.8, -1.4), (-0.8, -1.4)] {
            let p = Vec3::new(0.0, y as f32, 0.0) + rot * Vec3::new(lx as f32, 0.0, lz as f32);
            let want_y = road(p.x as f64, p.z as f64);
            assert!(
                (p.y as f64 - want_y).abs() < 2e-3,
                "curb-adjacent wheel ({lx}, {lz}) landed at {:.4} vs carriageway {:.4}",
                p.y, want_y
            );
        }
    }

    #[test]
    fn parked_car_pose_level_street_is_identity_pitch_and_roll() {
        let (y, rot) = parked_car_pose(12.0, 5.5, -8.0, 1.2, 1.4, -1.4, 0.8, |_, _, _| Some(5.5));
        assert!((y - 5.5).abs() < 1e-6);
        let want = glam::Quat::from_rotation_y(1.2);
        assert!(rot.dot(want).abs() > 0.999999, "rot {rot:?} != yaw-only {want:?}");
    }

    #[test]
    fn parked_wheel_footprint_uses_vehicle_spec_and_scale() {
        assert_eq!(parked_wheel_footprint(None, 1.0), (1.4, -1.4, 0.78));
        let spec = eo_props::data::VehicleSpec {
            id: "sedan".into(),
            length: 4.8,
            width: 1.9,
            height: 1.45,
            paint_set: "sedan".into(),
        };
        let (zf, zr, ht) = parked_wheel_footprint(Some(&spec), 1.0);
        assert!((zf - 1.44).abs() < 1e-9 && (zr + 1.44).abs() < 1e-9 && (ht - 0.798).abs() < 1e-9);
    }

    #[test]
    fn embarcadero_ferry_hero_model_dispatches_all_variants_and_checks_loaded() {
        let all_on = [true; 10];
        let cases = [
            (0u16, 1usize, lib2::FERRY_CAFE_PATIO),
            (eo_props::FERRY_GREAT_SEAL_VARIANT, 3, lib2::FERRY_GREAT_SEAL),
            (eo_props::FERRY_MARKET_STALL_VARIANT, 4, lib2::FERRY_MARKET_STALL),
            (eo_props::FERRY_DEPARTURES_SIGN_VARIANT, 5, lib2::FERRY_DEPARTURES_SIGN),
            (eo_props::FERRY_BAY_PATIO_VARIANT, 6, lib2::FERRY_BAY_PATIO),
            (eo_props::FERRY_BRONZE_PLAQUE_VARIANT, 7, lib2::FERRY_BRONZE_PLAQUE),
            (eo_props::FERRY_GOURMET_COUNTER_VARIANT, 8, lib2::FERRY_GOURMET_COUNTER),
            (eo_props::FERRY_BISTRO_SET_VARIANT, 9, lib2::FERRY_BISTRO_SET),
        ];
        for (variant, idx, want_slot) in cases {
            assert_eq!(ferry_hero_model(&all_on, variant), Some(want_slot));
            let mut one_off = [true; 10];
            one_off[idx] = false;
            assert_eq!(ferry_hero_model(&one_off, variant), None);
        }
        assert_eq!(ferry_hero_model(&all_on, 99), None);
    }
}
