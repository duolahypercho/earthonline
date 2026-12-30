//! The switch registry (V0 slice A1; Docs/VEGETATION-PLAN.md section 8.3, V0
//! "one switch registry"; Docs/EARTH-ENGINE-PLAN.md EN12): one row per feature a
//! command-line switch turns on or off, with the code that reads it, how it gets
//! there, what the play look does with it, what it gates and whether anything
//! reads it yet. Vegetation rows first; the other families join later (EN12).
//!
//! Nothing here changes how a switch parses or what the look digest hashes
//! (slice A2): the census tests below hold the table to what the three parsers do
//! today (main.rs's `parse_args_from`, play.rs's `parse_full` and the `--ui`
//! window's ui.rs `Flags::parse_with`), and fail when a vegetation switch is
//! added, renamed or moved in the play look without its row. They read the
//! workspace's tracked sources (`git ls-files`) without this file, whose own names
//! would otherwise pass its census.
//!
//! A row's `plain` and `play_look` are the feature's state with neither of its
//! forms on the command line: in a plain run (no tier switch, no play look) and
//! in the play look (`--play`, `--play-look`). A `probe` reads that state back
//! from a parse; rows without one are read by their crate from the command line
//! through a once-only reader that a test cannot call.
//!
//! A row's `status` is tested where the row lists its chain's `calls` (the setter
//! the parse reaches, the reader the feature asks): a live row's are each called
//! outside the tests, an inert row's chain misses one. For a row without `calls`
//! the status rests on reading the code (its `gates`), not on a test.

// (the registry is read by its census tests until slice A2 hashes its rows into the
// look digest and A6 prints them; nothing in the app reads it yet)
#![allow(dead_code)]

use crate::Args;
use eo_render::look as lk;

/// The family a switch belongs to (EN12 adds the others).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Vegetation,
}

/// A row's own feature, or a roll-up of other rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Feature,
    /// One switch for several rows (`--no-grass2`, `--street-trees`): each of them
    /// names it as its `group`. A row's `group` can also be another feature's own off
    /// form, when that feature's reader turns the row off too (`--no-turf` stops the
    /// lawn blades: eo-render lawn_blades.rs `enabled`), or a roll-up of other families'
    /// features as well (`CROSS_FAMILY_GROUPS`).
    Group,
}

/// Whether the switch changes anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// A reader acts on it.
    Live,
    /// Parsed and carried, but no code acts on it: on and off draw the same frame.
    /// The row's `gates` says where the chain stops.
    Inert,
    /// A name kept for a feature that has not landed; nothing reads it.
    Reserved,
}

/// How the switch reaches its reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carrier {
    /// A field of `Args` (set by both parsers), read when the world is built.
    Args,
    /// The play look's `PlayGlobals` (play.rs), applied before any worker starts; in a
    /// plain run the reading crate (or main.rs `roofs_flags`) reads the command line.
    PlayGlobals,
    /// `quality::Switches` (the tier's switches; `--play` takes the high tier).
    Tier,
    /// Read by its crate straight from the command line (`std::env::args`), outside
    /// `Args`: the parsers only accept the name.
    CommandLine,
    /// Set by the parser into a process global of the reading crate.
    Global,
}

/// What the play look does with the switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// `play_look_defaults` reads it (play.rs; `play::play_look_switches` lists it).
    Query,
    /// The play tier sets it (`play::play_tier`: `--quality high`).
    Tier,
    /// The reading crate turns it on under `--play` / `--play-look` itself.
    Crate,
    /// The play look leaves it: its state is the plain run's.
    Leaves,
}

/// Reads a row's feature state from a parse (the parsed `Args` and the command line):
/// None when the parse does not hold it (a plain run's play-look global).
pub type Probe = fn(&Args, &[String]) -> Option<bool>;

/// One registered switch.
#[derive(Clone, Copy)]
pub struct Switch {
    /// The `--<feature>` form ("" when there is only a `--no-` form).
    pub on: &'static str,
    /// The `--no-<feature>` form ("" when there is only the `--<feature>` form).
    pub off: &'static str,
    /// A value the `on` form takes (`--leaf-diag <mode>`).
    pub value: Option<&'static str>,
    pub family: Family,
    pub kind: Kind,
    pub status: Status,
    /// The crate and code that read it.
    pub reader: &'static str,
    pub carrier: Carrier,
    pub look: Look,
    /// The feature with neither form given: in a plain run, and in the play look.
    pub plain: bool,
    pub play_look: bool,
    /// The roll-up switch that turns this row off with others.
    pub group: Option<&'static str>,
    /// What it gates; for an inert or reserved row, where its chain stops (file:line).
    pub gates: &'static str,
    pub probe: Option<Probe>,
    /// Call sites on the chain from the parse to the feature, as the code writes them
    /// (`set_lawn_mix(`, `lawn_mix_enabled(`, `.naip_planting`): a live row's are each
    /// called in the workspace's code outside its tests; an inert row's chain misses at
    /// least one. Empty: the status rests on reading the code.
    pub calls: &'static [&'static str],
}

impl std::fmt::Debug for Switch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{} ({:?}, {:?})", self.on, self.off, self.status, self.look)
    }
}

impl Switch {
    /// Its forms on a command line (one or two).
    pub fn names(&self) -> impl Iterator<Item = &'static str> {
        [self.on, self.off].into_iter().filter(|n| !n.is_empty())
    }

    const fn probe(self, p: Probe) -> Self {
        Switch { probe: Some(p), ..self }
    }
    const fn group(self, g: &'static str) -> Self {
        Switch { group: Some(g), ..self }
    }
    const fn roll_up(self) -> Self {
        Switch { kind: Kind::Group, ..self }
    }
    const fn inert(self) -> Self {
        Switch { status: Status::Inert, ..self }
    }
    const fn reserved(self) -> Self {
        Switch { status: Status::Reserved, ..self }
    }
    const fn value(self, v: &'static str) -> Self {
        Switch { value: Some(v), ..self }
    }
    const fn calls(self, c: &'static [&'static str]) -> Self {
        Switch { calls: c, ..self }
    }
}

/// A live vegetation feature: its forms, carrier and play-look rule, its state with
/// neither form given (plain run, play look), its reader and what it gates.
#[allow(clippy::too_many_arguments)]
const fn row(on: &'static str, off: &'static str, carrier: Carrier, look: Look, plain: bool, play_look: bool, reader: &'static str, gates: &'static str) -> Switch {
    Switch { on, off, value: None, family: Family::Vegetation, kind: Kind::Feature, status: Status::Live, reader, carrier, look, plain, play_look, group: None, gates, probe: None, calls: &[] }
}

/// A play-look global's value under the play look (None in a plain run, which has no
/// `PlayGlobals`, or where the look left it unset), by play.rs's own accessor.
fn pg(a: &Args, field: fn(&crate::play::PlayGlobals) -> Option<bool>) -> Option<bool> {
    a.play_globals.as_ref().and_then(field)
}

fn nature(a: &Args, bit: u32) -> Option<bool> {
    Some(a.look.nature & bit != 0)
}

fn aaa(a: &Args, bit: u32) -> Option<bool> {
    Some(a.look.aaa_buildings & bit != 0)
}

use Carrier as C;
use Look as L;

/// Golden Gate Park's group (`Args::park_layers_mut`, the play look's step 13).
const PARK_ALL: &str = "--no-golden-gate-park-all";

/// Every registered switch.
pub const SWITCHES: &[Switch] = &[
    // ---- street trees (eo-app `Props2Args`, eo-props furniture) ----
    row("--street-trees", "--no-street-trees", C::Args, L::Query, false, true, "eo-app props.rs Props2Args::parse_flag; quality.rs (`--tree-basins`)", "roll-up of --tree-keep, --tree-sizes, --tree-species and the tier's --tree-basins")
        .roll_up()
        .probe(|a, _| Some(a.props2.tree_keep && a.props2.tree_sizes && a.props2.tree_species)),
    row("--tree-keep", "--no-tree-keep", C::Args, L::Query, false, true, "eo-props furniture::set_tree_keep (eo-app props.rs, as the furniture is installed)", "the DataSF list trees the furniture walk dropped for a reason of the port's own making are kept")
        .group("--no-street-trees")
        .probe(|a, _| Some(a.props2.tree_keep)),
    row("--tree-sizes", "--no-tree-sizes", C::Args, L::Query, false, true, "eo-props furniture::set_tree_sizes", "a list tree's crown and height from its recorded trunk diameter (Urban Tree Database allometry)")
        .group("--no-street-trees")
        .probe(|a, _| Some(a.props2.tree_sizes)),
    row("--tree-species", "--no-tree-species", C::Args, L::Query, false, true, "eo-props furniture::set_tree_species", "a list tree drawn as its species' or genus's street form, not its survey form's")
        .group("--no-street-trees")
        .probe(|a, _| Some(a.props2.tree_species)),
    row("--tree-basins", "--no-tree-basins", C::Tier, L::Tier, true, true, "eo-props basins::set_tree_basins (eo-app props.rs)", "the street trees' basins (on in every tier)")
        .group("--no-street-trees")
        .probe(|a, _| Some(a.props2.tree_basins)),
    row("--nanite-groves", "--no-nanite-groves", C::Args, L::Leaves, false, false, "eo-render rigid_vegetation::grove", "page paired low grove plants with --nanite-foliage and --grove-trees")
        .probe(|a, raw| Some(crate::groves_requested(a, raw))),
    row("--grove-ovate", "--no-grove-ovate", C::Args, L::Leaves, false, false, "eo-props GroveCook::with_ovate_blades", "folded understory leaves on resident low plants with --nanite-groves")
        .probe(|a, raw| Some(crate::grove_ovate_requested(a, raw))),
    row("--grove-transmission", "--no-grove-transmission", C::Args, L::Leaves, false, false, "eo-render props_draw.wgsl pr_grove_sun", "two-sided light through modeled blades with --nanite-groves and --foliage-light")
        .probe(|a, raw| Some(crate::grove_transmission_requested(a, raw))),
    row("--nanite-foliage", "--no-nanite-foliage", C::Args, L::Leaves, false, false, "eo-render rigid_vegetation", "native vegetation pages and projected detail with --nanite-pages --nanite-lod")
        .probe(|a, raw| Some(crate::cluster_scene::foliage_requested(a, raw))),
    row("--fig-assembly", "--no-fig-assembly", C::Args, L::Leaves, false, false, "eo-app props/fig.rs", "optional posed fig at DataSF TreeID 190157, with distant bricks when Nanite pages and LOD are enabled")
        .probe(|a, _| Some(a.props2.fig_assembly)),
    row("--fig-visible-normals", "--no-fig-visible-normals", C::Args, L::Leaves, false, false, "eo-render cluster_draw/brick/raster.wgsl", "sample the paired fig's visible normal distribution for camera bricks")
        .probe(|a, _| Some(a.props2.fig_visible_normals)),
    row("--fig-trace", "--no-fig-trace", C::Args, L::Leaves, false, false, "eo-render rt_scene/posed.rs", "trace the full posed fig with paired Nanite and hardware rt-scene-match")
        .probe(|a, _| Some(a.props2.fig_trace)),
    row("--inventory-trees", "--no-inventory-trees", C::Args, L::Query, false, true, "eo-props inventory_trees::set_enabled (main.rs)", "the DataSF inventory's trees the 2026-10-20 list export lacks, appended to the list")
        .group("--no-street-trees")
        .probe(|a, _| Some(a.props2.inventory_trees))
        .calls(&["inventory_trees::set_enabled("]),
    row("--tree-walk-room", "--no-tree-walk-room", C::Args, L::Leaves, false, false, "eo-props furniture::set_tree_walk_room (eo-app props.rs, as the furniture is installed)", "(opt-in until its play-look captures and bench) a list tree on a walk under SF's minimum for a street tree takes its through route on the drawn walk paving behind the band")
        .group("--no-street-trees")
        .probe(|a, _| Some(a.props2.tree_walk_room))
        .calls(&["set_tree_walk_room("]),
    row("--steady-far-trees", "--no-steady-far-trees", C::Args, L::Leaves, false, false, "eo-props furniture::set_steady_far_trees (eo-app props.rs, as the furniture is installed)", "(opt-in until its captures) a list tree's far impostor is the tree its tile plans: species form, scale, height, yaw and survey row")
        .probe(|a, _| Some(a.props2.steady_far_trees))
        .calls(&["set_steady_far_trees("]),
    row("--leaves-for-every-tree", "--no-leaves-for-every-tree", C::Args, L::Leaves, false, false, "eo-render rt_leaf::every_tree (read at launch, as the traced leaf store is filled)", "(opt-in until its captures) every tree has leaves in the traced scene: near meshes first, no tree answered by its stand-in")
        .probe(|_, raw| Some(eo_render::rt_leaf::every_tree::requested(raw.iter()))),
    row("--pane-leaves", "--no-pane-leaves", C::Args, L::Leaves, false, false, "eo-render pane_mirror (the see-through panes' trace)", "(opt-in until its captures) a see-through pane mirrors the trees' own leaves, with --glass-detail and the traced leaf shadows")
        .probe(|_, raw| Some(eo_render::pane_mirror::leaves_requested(raw))),
    row("--pane-leaf-depth", "--no-pane-leaf-depth", C::CommandLine, L::Leaves, false, false, "eo-render pane_mirror::leaf_depth_packed (rt_leaf's packed cards)", "(on where --pane-leaves and --pane-hit-light are) a leaf in a pane is as shaded as its place in the crown leaves it"),
    row("--species-table", "--no-species-table", C::Args, L::Query, false, true, "eo-props furniture::set_species_table (arbor::species)", "a list tree drawn as its row's street form in the SF species table")
        .probe(|a, _| Some(a.props2.species_table)),
    row("--allometry-fix", "--no-allometry-fix", C::Args, L::Query, false, true, "eo-props furniture::set_allometry_fix", "(with --tree-sizes) the cited allometry overrides and the archetype crown/height range")
        .probe(|a, _| Some(a.props2.allometry_fix)),
    row("--young-trees", "--no-young-trees", C::Args, L::Query, false, true, "eo-props furniture::set_young_trees", "(with --tree-sizes) a placeholder trunk diameter sized from its planting date, block or a young prior")
        .probe(|a, _| Some(a.props2.young_trees)),
    row("--species-lod", "--no-species-lod", C::PlayGlobals, L::Query, false, true, "eo-props eztree::species_lod_enabled (set by main.rs roofs_flags from the literal line; PlayGlobals sets EO_SPECIES_LOD)", "each street species' own window and distant forms. LOST IN THE PLAY LOOK: PlayGlobals::apply sets EO_SPECIES_LOD (play.rs:212-215), which nothing reads since the reader became an atomic (eb3e05253; eo-props eztree/crown.rs:37-50); only main.rs roofs_flags sets it (main.rs:3642), from the literal line. So the play look's default stops at the env var: species LOD is off in --play / --play-look unless --species-lod is given (test the_play_look_species_lod_stops_at_an_unread_variable)")
        .probe(|a, _| pg(a, crate::play::PlayGlobals::species_lod))
        .calls(&["set_species_lod_enabled(", "species_lod_enabled("]),
    row("--tree-crowns", "--no-tree-crowns", C::PlayGlobals, L::Query, false, true, "eo-props eztree::crown::set_tree_crowns_enabled (PlayGlobals; main.rs roofs_flags in a plain run)", "the distant trees' crown hulls past 70 m")
        .probe(|a, _| pg(a, crate::play::PlayGlobals::tree_crowns))
        .calls(&["set_tree_crowns_enabled(", "tree_crowns_enabled("]),
    row("--tree-impostors", "--no-tree-impostors", C::Args, L::Query, false, true, "eo-render tree_impostors::set_enabled (main.rs); eo-app props.rs `ti_on`", "the distant trees as octahedral impostors of the near tier's own forms")
        .probe(|a, _| Some(a.props2.tree_impostors))
        .calls(&["tree_impostors::set_enabled(", "tree_impostors::enabled("]),
    row("", "--no-tree-impostor-shadow", C::Args, L::Leaves, true, true, "eo-render tree_impostors::set_shadows (main.rs)", "(with --tree-impostors) the impostors cast into the far sun map")
        .probe(|a, _| Some(a.props2.tree_impostor_shadow))
        .calls(&["tree_impostors::set_shadows("]),
    row("--full-far-crowns", "--no-full-far-crowns", C::Args, L::Leaves, false, false, "eo-render tree_impostors::set_full_far (main.rs)", "(opt-in, with --tree-impostors) the impostor outline keeps the three views' mean coverage, camera and far shadow")
        .probe(|a, _| Some(a.props2.full_far_crowns))
        .calls(&["tree_impostors::set_full_far("]),
    row("--leaf-light", "--no-leaf-light", C::Args, L::Leaves, false, false, "eo-props crown_light::set_enabled (main.rs)", "(opt-in, with --natural-leaves) street, park, hill and yard trees' leaves lit by their place in the crown and a leaf's measured reflectance and transmittance, near and far")
        .probe(|a, _| Some(a.props2.leaf_light))
        .calls(&["crown_light::set_enabled("]),
    row("--leaf-glint", "--no-leaf-glint", C::Args, L::Leaves, false, false, "eo-render props_leaf_glint::set_leaf_glint (main.rs)", "(opt-in, with --leaf-light) the sun's highlight on a printed leaf card as its many leaves give it (a planophile leaf angle distribution), not one mirror lying in the card")
        .probe(|a, _| Some(a.props2.leaf_glint))
        .calls(&["set_leaf_glint("]),
    row("--prop-room-light", "--no-prop-room-light", C::Args, L::Leaves, false, false, "eo-render props_yards::set_room_light (main.rs)", "(opt-in, with --interior-volumes) plants and other props take the registered rooms' light as walls do: sky and sun sealed by the room, open toward its portals, its bounce")
        .probe(|a, _| Some(a.props2.prop_room_light))
        .calls(&["set_room_light("]),
    row("--tree-screen-size", "--no-tree-screen-size", C::Args, L::Leaves, false, false, "eo-render tree_impostors::set_by_size (main.rs)", "(opt-in, with --tree-impostors) a street tree changes level, and hands over to its picture, by its size on the screen")
        .probe(|a, _| Some(a.props2.tree_screen_size))
        .calls(&["tree_impostors::set_by_size("]),
    row("--grown-palms", "--no-grown-palms", C::Args, L::Leaves, false, false, "eo-props palm_kinds::set_enabled (main.rs); eo-render vegetation_models::grown_palm, eo-app props/grown_palms.rs", "(opt-in) every palm grown by the record of its kind (fronds, leaflets, trunk, skirt, fruit), four or more variants a kind, three levels, at today's places and heights")
        .probe(|a, _| Some(a.props2.grown_palms))
        .calls(&["palm_kinds::set_enabled(", "palm_kinds::enabled("]),
    row("--plant-pictures", "--no-plant-pictures", C::Args, L::Leaves, false, false, "eo-render tree_impostors::plant_pictures::set_enabled (main.rs); eo-app props.rs `picture_bake`", "(opt-in, with --tree-impostors) a far picture for every library plant with none, by its size; plants placed by hand hand over to it")
        .probe(|a, _| Some(a.props2.plant_pictures))
        .calls(&["plant_pictures::set_enabled(", "plant_pictures::enabled("]),
    row("--park-tree-pictures", "--no-park-tree-pictures", C::Args, L::Leaves, false, false, "eo-render tree_impostors::park_pictures::set_enabled (main.rs)", "(opt-in, with --tree-impostors) a far hill, park or woodland tree draws as a picture of its own model, not a drawn card")
        .probe(|a, _| Some(a.props2.park_tree_pictures))
        .calls(&["park_pictures::set_enabled("]),
    row("--tree-shadow-detail", "--no-tree-shadow-detail", C::Args, L::Leaves, false, false, "eo-render props::set_tree_shadow_detail (main.rs)", "(opt-in, with --tree-impostors) a street tree casts into the two nearer sun cascades from its middle level")
        .probe(|a, _| Some(a.props2.tree_shadow_detail))
        .calls(&["props::set_tree_shadow_detail("]),
    row("--tree-tone", "--no-tree-tone", C::Args, L::Leaves, false, false, "eo-render tree_tone.wgsl", "daylight tone curve for tree models and distant crowns")
        .probe(|a, _| Some(a.props2.tree_tone)),
    row("--street-tree-pack", "--no-street-tree-pack", C::Args, L::Leaves, false, false, "eo-props survey_models::collection", "source pack on accepted survey sites")
        .probe(|a, _| Some(a.props2.street_tree_pack)),
    row("--tree-collection", "--no-tree-collection", C::Args, L::Leaves, false, false, "eo-app props.rs", "temporary display of the complete tree catalogue")
        .probe(|a, _| Some(a.props2.tree_collection)),
    row("--tree-nursery", "--no-tree-nursery", C::Args, L::Leaves, false, false, "eo-app props.rs", "temporary display of the four local tree specimens")
        .probe(|a, _| Some(a.props2.tree_nursery)),
    row("--photoreal-trees", "--no-photoreal-trees", C::Args, L::Query, false, true, "eo-props survey_models::configure (main.rs configure_survey_foliage)", "generated forms for positively identified, placed street trees (its --no- form also turns off --photoreal-impostors)")
        .probe(|a, _| Some(a.props2.photoreal_trees))
        .calls(&["survey_models::configure(", "survey_models::enabled("]),
    row("--photoreal-impostors", "--no-photoreal-impostors", C::Args, L::Query, false, true, "eo-render impostor_bake::set_photoreal (main.rs configure_survey_foliage)", "(with --tree-impostors) octahedral impostors for identified survey species")
        .group("--no-photoreal-trees")
        .probe(|a, _| Some(a.props2.photoreal_impostors))
        .calls(&["set_photoreal(", "photoreal("]),
    row("", "--no-photoreal-trees-cache", C::Args, L::Leaves, true, true, "eo-app props.rs (`photoreal_trees_cache`)", "the photoreal survey trees and geometry impostors read from and written to the cache (same pixels)")
        .probe(|a, _| Some(a.props2.photoreal_trees_cache)),
    row("--natural-leaves", "--no-natural-leaves", C::Args, L::Query, false, true, "eo-props survey_models::set_natural_leaves (main.rs configure_survey_foliage; eztree::build_ez_tree)", "curved leaf sprays and individual blades on near trees")
        .probe(|a, _| Some(a.props2.natural_leaves))
        .calls(&["set_natural_leaves(", "natural_leaves("]),
    row("--leaf-geometry", "--no-leaf-geometry", C::Args, L::Query, false, true, "eo-props survey_models::set_leaf_geometry (main.rs configure_survey_foliage)", "(with --photoreal-trees --natural-leaves) close camera leaf meshes on surveyed trees")
        .probe(|a, _| Some(a.props2.leaf_geometry))
        .calls(&["set_leaf_geometry(", "leaf_geometry("]),
    row("--leaf-shapes", "--no-leaf-shapes", C::Args, L::Query, false, true, "eo-props survey_models::leaf_shapes::set (main.rs configure_survey_foliage; eo-render props_leaf_shapes.wgsl)", "(with --leaf-geometry) cut each species kind's own leaves out of the close blade polygons")
        .probe(|a, _| Some(a.props2.leaf_shapes))
        .calls(&["leaf_shapes::set(", "leaf_shapes::enabled("]),
    row("--leaf-relief", "--no-leaf-relief", C::Args, L::Leaves, false, false, "eo-props survey_models::leaf_relief::set (main.rs configure_survey_foliage; eo-render props_leaf_relief.wgsl)", "(opt-in, with --leaf-shapes) near drawn leaves: veins, cup and wave as relief, gloss by kind from measured leaf optics, each leaf its own age, yellowing and insect marks")
        .probe(|a, _| Some(a.props2.leaf_relief))
        .calls(&["leaf_relief::set(", "leaf_relief::enabled("]),
    row("--tree-forms", "--no-tree-forms", C::Args, L::Leaves, false, false, "eo-props survey_models::forms::set (main.rs configure_survey_foliage)", "(with --photoreal-trees --natural-leaves) each surveyed species' own height, width and trunk, in one of several shapes")
        .probe(|a, _| Some(a.props2.tree_forms))
        .calls(&["forms::set(", "forms::active("]),
    row("--measured-leaves", "--no-measured-leaves", C::Args, L::Leaves, false, false, "eo-props survey_models::leaf_shapes::set_measured (main.rs configure_survey_foliage)", "(with --natural-leaves) each surveyed species' measured leaf area and blade length at every distance")
        .probe(|a, _| Some(a.props2.measured_leaves))
        .calls(&["leaf_shapes::set_measured(", "leaf_shapes::measured("]),
    row("--full-crowns", "--no-full-crowns", C::Args, L::Leaves, false, false, "eo-props survey_models::leaf_shapes::set_full (main.rs configure_survey_foliage)", "(with --measured-leaves) twigs that hang on each other, limbs as thick as what they carry, and crowns as full as measured city trees'")
        .probe(|a, _| Some(a.props2.full_crowns))
        .calls(&["leaf_shapes::set_full(", "leaf_shapes::full("]),
    row("--tree-volume", "--no-tree-volume", C::Args, L::Leaves, false, false, "eo-render props_lib2::tree_volume and hlod_trees", "fit leaf geometry to the mask, round the sprays and render distant crowns with depth")
        .probe(|a, _| Some(a.props2.tree_volume))
        .calls(&["tree_volume::set_enabled(", "tree_volume::enabled("]),
    row("--species-bark", "--no-species-bark", C::Args, L::Leaves, false, false, "eo-props survey_models::stem::set_species_bark (main.rs configure_survey_foliage)", "(with --leaf-geometry) a welded near stem in the species' scanned bark")
        .probe(|a, _| Some(a.props2.species_bark))
        .calls(&["set_species_bark(", "species_bark("]),
    row("--geometry-impostors", "--no-geometry-impostors", C::Args, L::Query, false, true, "eo-render impostor_bake::set_geometry_impostors (main.rs configure_survey_foliage)", "(with --leaf-geometry --photoreal-impostors --tree-impostors) bake distant impostors from close leaf-geometry models")
        .probe(|a, _| Some(a.props2.geometry_impostors))
        .calls(&["set_geometry_impostors("]),
    row("--plane-crowns", "--no-plane-crowns", C::Args, L::Query, false, true, "eo-render impostor_bake::set_plane_crowns (main.rs configure_survey_foliage)", "(with --photoreal-impostors) finer distant impostor views for the surveyed plane species")
        .probe(|a, _| Some(a.props2.plane_crowns))
        .calls(&["set_plane_crowns(", "plane_crowns("]),
    row("", "--no-hlod-trees", C::CommandLine, L::Leaves, true, true, "eo-render hlod::HlodOptions::from_env (`trees`); eo-app props.rs `ti_on`", "the distant trees' far layer (hlod_trees)")
        .calls(&["HlodOptions::from_env("]),
    row("", "--no-far-tree-density", C::CommandLine, L::Leaves, true, true, "eo-render far_city::FarCity::from_args (`tree_density`, hlod_trees.rs)", "the far layer's park trees sampled finer than the old 512 m blocks")
        .group("--no-gg2-far")
        .probe(|_, r| Some(eo_render::far_city::FarCity::from_args(r).tree_density))
        .calls(&["FarCity::current().tree_density"]),
    // ---- the arbor trees and their leaves ----
    row("--arbor", "--no-arbor", C::Args, L::Query, false, true, "eo-app props.rs (the arbor library; eo-props arbor::set_enabled)", "a hero species' list tree drawn as its arbor tree")
        .probe(|a, _| Some(a.props2.arbor)),
    row("--arbor2", "--no-arbor2", C::Args, L::Query, false, true, "eo-props arbor::set_arbor2 (main.rs, with --arbor)", "the arbor trees grown (arbor::grow2): size classes, maintenance histories, space colonization")
        .probe(|a, _| Some(a.props2.arbor2))
        .calls(&["set_arbor2("]),
    row("--arbor-fit", "--no-arbor-fit", C::Args, L::Leaves, false, false, "eo-props arbor::set_arbor_fit (main.rs, with --arbor --arbor2)", "(opt-in until captures and a blind review) the arbor variants fitted to the drawn height per taxon, near cards no larger than the species' true leaf (arbor::fit)")
        .probe(|a, _| Some(a.props2.arbor_fit))
        .calls(&["set_arbor_fit("]),
    row("--grown-trees", "--no-grown-trees", C::Args, L::Leaves, false, false, "eo-app props.rs (the library's `heroes`, with --arbor --arbor2; eo-props arbor::hero3::cook_heroes_with)", "the pollarded London planes' hero level to 20 m: welded wood, this year's shoots, every leaf on its shoot (eo-render props_lib2/arbor_hero.rs)")
        .probe(|a, _| Some(a.props2.grown_trees))
        .calls(&["hero3::cook_heroes_with("]),
    row("--plane-look", "--no-plane-look", C::Args, L::Leaves, false, false, "eo-app props.rs (with --grown-trees; eo-props arbor::hero3::cook_heroes_with)", "(opt-in) the hero plane: blades 15-18 cm long, hue by shoot and leaf, up-turned shoots, burled knuckles, plated bark")
        .probe(|a, _| Some(a.props2.plane_look))
        .calls(&["hero3::cook_heroes_with("]),
    row("--foliage-velocity", "--no-foliage-velocity", C::Args, L::Leaves, false, false, "eo-render props_velocity.wgsl, sky_resolve.wgsl and motion_blur.wgsl", "wind motion for temporal reprojection and camera-only blur on swaying leaves")
        .probe(|a, _| Some(a.look.foliage_velocity))
        .calls(&["vel_format("]),
    row("--rt-leaf-shadows", "--no-rt-leaf-shadows", C::Args, L::Leaves, false, false, "eo-render rt_leaf.rs and rt_scene.wgsl", "alpha-tested crown shadows with --rt-shadows")
        .probe(|a, _| Some(a.look.rt_leaf_shadows))
        .calls(&["set_leaf_library("]),
    row("--rt-wind-leaf-shadows", "--no-rt-wind-leaf-shadows", C::Args, L::Leaves, false, false, "eo-render rt_scene/wind.rs", "pose nearby traced cards with --rt-shadows --rt-leaf-shadows and prop wind")
        .probe(|a, _| Some(a.look.rt_wind_leaf_shadows))
        .calls(&["sync_props_with_leaf_slots("]),
    row("--leaf-fall", "--no-leaf-fall", C::Args, L::Query, false, true, "eo-render props::set_leaf_fall (main.rs)", "a leaf now and then falls from a street tree near the camera (props_leaf_fall.wgsl)")
        .probe(|a, _| Some(a.props2.leaf_fall))
        .calls(&["set_leaf_fall(", "leaf_fall("]),
    row("--leaf-pbr", "--no-leaf-pbr", C::Args, L::Query, false, true, "eo-app props.rs (the library's `leaf_pbr`, with --arbor)", "the arbor trees' leaves in their own pipeline (props_leaf_pbr.wgsl)")
        .probe(|a, _| Some(a.props2.leaf_pbr)),
    row("--leaf-diag", "", C::Args, L::Leaves, false, false, "eo-render props::set_leaf_diag (props.rs `leaf_pbr_source_for`)", "the leaf pipeline's debug path, a mode 0-5 (in no look)")
        .value("1")
        .probe(|a, _| Some(a.props2.veg.leaf_diag != 0))
        .calls(&["set_leaf_diag(", "leaf_diag("]),
    row("--palm-leaflets", "--no-palm-leaflets", C::Args, L::Query, false, true, "eo-app main.rs (the palm models' leaflets)", "the palms' fronds as leaflets")
        .probe(|a, _| Some(a.palm_leaflets)),
    row("--palm-leaf-albedo", "--no-palm-leaf-albedo", C::Args, L::Leaves, false, false, "eo-landmarks features::set_palm_leaf_albedo (main.rs load_world_with_footways; palms.rs leaf_linear)", "the corridor palms' leaflets at a measured leaf's reflectance, the crown's shade not baked into their colour")
        .probe(|a, _| Some(a.props2.palm_leaf_albedo))
        .calls(&["set_palm_leaf_albedo(", "features::palm_leaf_albedo("]),
    // ---- the vegetation programme's wave-1 switches (eo-app props.rs VegSwitches): inert in the base ----
    row("--crown-v2", "--no-crown-v2", C::Args, L::Query, false, true, "eo-props arbor::cook::flags", "INERT: CookFlags::effective ANDs it with CROWN_V2_LIVE = false (eo-props arbor/card_geo.rs:45, cook.rs:79-85)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().crown_v2)),
    row("--crown-bake", "--no-crown-bake", C::Args, L::Query, false, true, "eo-props arbor::cook::flags", "INERT: CookFlags::effective ANDs it with crown_bake::LIVE = false (eo-props arbor/crown_bake.rs:21, cook.rs:79-85)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().crown_bake)),
    row("--leaf-cards2", "--no-leaf-cards2", C::Args, L::Query, false, true, "eo-props arbor::cook::flags; eo-render props::veg_bits (VEG_LEAF_CARDS2)", "INERT: CARDS_V2_LIVE = false (eo-props arbor/cards.rs:25); VEG_LEAF_CARDS2 has no reader (eo-render props.rs:526 reads VEG_LEGACY_LEAF_HUE only)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().leaf_cards2)),
    row("--leaf-decorrelate", "--no-leaf-decorrelate", C::Args, L::Query, false, true, "eo-render props::veg_bits (VEG_LEAF_DECORRELATE)", "INERT: no reader of VEG_LEAF_DECORRELATE (eo-render props.rs:526 reads VEG_LEGACY_LEAF_HUE only)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().leaf_decorrelate)),
    row("--leaf-near-casters", "--no-leaf-near-casters", C::Args, L::Query, false, true, "eo-render props::veg_bits (VEG_LEAF_NEAR_CASTERS)", "INERT: no reader of VEG_LEAF_NEAR_CASTERS (eo-render props.rs:526)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().leaf_near_casters)),
    row("--leaf-shadow-hash", "--no-leaf-shadow-hash", C::Args, L::Query, false, true, "eo-render props::veg_bits (VEG_LEAF_SHADOW_HASH)", "INERT: no reader of VEG_LEAF_SHADOW_HASH (eo-render props.rs:526)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().leaf_shadow_hash)),
    row("--leaf-crown-terms", "--no-leaf-crown-terms", C::Args, L::Query, false, true, "eo-render props::veg_bits (VEG_LEAF_CROWN_TERMS)", "INERT: no reader of VEG_LEAF_CROWN_TERMS (eo-render props.rs:526)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().leaf_crown_terms)),
    row("--trunk-base", "--no-trunk-base", C::Args, L::Query, false, true, "eo-props arbor::cook::flags", "INERT: CookFlags::effective ANDs it with TRUNK_BASE_LIVE = false (eo-props arbor/mesh.rs:824, cook.rs:79-85)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().trunk_base)),
    row("--basin-contact", "--no-basin-contact", C::Args, L::Query, false, true, "eo-render props::veg_bits (VEG_BASIN_CONTACT)", "INERT: no reader of VEG_BASIN_CONTACT (eo-render props.rs:526)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().basin_contact)),
    row("--tree-variety", "--no-tree-variety", C::Args, L::Query, false, true, "eo-props arbor::variety::flags; eo-render props::veg_bits (VEG_TREE_VARIETY)", "INERT: variety::flags() has no caller (eo-props arbor/variety.rs:28-31); no reader of VEG_TREE_VARIETY. Its --no- form is also the lidar parks' switch (next rows)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().tree_variety))
        .calls(&["variety::set_flags(", "variety::flags("]),
    row("--tree-taxa", "--no-tree-taxa", C::Args, L::Query, false, true, "eo-props arbor::variety::flags", "INERT: variety::flags() has no caller (eo-props arbor/variety.rs:28-31)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().tree_taxa))
        .calls(&["variety::set_flags(", "variety::flags("]),
    row("--legacy-leaf-hue", "--no-legacy-leaf-hue", C::Args, L::Query, false, true, "eo-render props::veg_bits (VEG_LEGACY_LEAF_HUE, props.rs:526)", "INERT: picks llh:on+ over llh:off+, which hold the same PR_LEAF_CHROMA (eo-render props_leaf_legacy.wgsl:9-14)")
        .inert()
        .group("--veg-baseline")
        .probe(|a, _| Some(a.props2.veg.resolved().legacy_leaf_hue)),
    row("--veg-baseline", "--no-veg-baseline", C::Args, L::Leaves, false, false, "eo-app props.rs VegSwitches::resolved", "INERT: turns off only the twelve wave-1 switches above, so the frame is the same (props.rs:347-350)")
        .inert()
        .roll_up()
        .probe(|a, _| Some(a.props2.veg.baseline)),
    // ---- the street's ground plants (eo-props ground_plants) ----
    row("--native-street-grass", "--no-native-street-grass", C::Args, L::Query, false, true, "eo-props ground_plants::set_native_grass", "native grass on street planting sites")
        .probe(|a, _| Some(a.props2.native_street_grass)),
    row("--ground-plants", "--no-ground-plants", C::Args, L::Query, false, true, "eo-props ground_plants::set_switches (eo-app props/ground_plants.rs `apply`)", "roll-up of the four parts below")
        .roll_up()
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::ALL == eo_props::ground_plants::ALL)),
    row("--basin-plants", "--no-basin-plants", C::Args, L::Query, false, true, "eo-props ground_plants (BASIN)", "plants in the street trees' basins")
        .group("--no-ground-plants")
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::BASIN != 0)),
    row("--kerb-plantings", "--no-kerb-plantings", C::Args, L::Query, false, true, "eo-props ground_plants (KERB)", "the kerb strips' plantings")
        .group("--no-ground-plants")
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::KERB != 0)),
    row("--crack-weeds", "--no-crack-weeds", C::Args, L::Query, false, true, "eo-props ground_plants (CRACK)", "weeds in the paving's joints and cracks")
        .group("--no-ground-plants")
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::CRACK != 0)),
    row("--wall-ivy", "--no-wall-ivy", C::Args, L::Query, false, true, "eo-props ground_plants (IVY)", "ivy on the walls")
        .group("--no-ground-plants")
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::IVY != 0)),
    // ---- the nature track (eo-render LookOptions::nature) ----
    row("--caused-weeds", "--no-caused-weeds", C::Args, L::Leaves, false, false, "eo-props ground_plants (CAUSED)", "(opt-in) weeds only where the map gives a cause (kerb, wall, fence, tree well, slab joints, vacant land), in place of the random joint weeds")
        .group("--no-ground-plants")
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::CAUSED != 0)),
    row("--planted-areas", "--no-planted-areas", C::Args, L::Leaves, false, false, "eo-props ground_plants (AREAS)", "(opt-in) ground plants inside the outlines and along the lines given as data (ground_plants::areas::set): a yard, a verge, a roof bed, a joint, or ground kept bare")
        .group("--no-ground-plants")
        .probe(|a, _| Some(a.props2.ground_plants & eo_props::ground_plants::AREAS != 0)),
    row("--foliage-light", "--no-foliage-light", C::Args, L::Query, false, true, "eo-render look NATURE_FOLIAGE (props_draw.wgsl pr_foliage, hlod_trees.wgsl ft_foliage)", "leaves and palm fronds pass light through. Outside the play look main.rs takes either form for every nature bit at once (main.rs:1104-1111), and --lawn-pattern, --lawn-tone and --lawn-keep one bit each (main.rs:1113-1118): `--no-lawn-pattern --foliage-light` turns the pattern back on, so those kill switches depend on the order of the line (A2/A3). ui.rs takes it for NATURE_FOLIAGE alone (ui.rs:819-820)")
        .probe(|a, _| nature(a, lk::NATURE_FOLIAGE)),
    row("--temporal-lod-fade", "--no-temporal-lod-fade", C::Args, L::Query, false, true, "eo-render look NATURE_LOD_FADE (props_draw.wgsl, hlod_trees.wgsl, tree_impostors.wgsl)", "the level cross-fades' dither moves every frame, so TAA resolves it to a blend")
        .probe(|a, _| nature(a, lk::NATURE_LOD_FADE)),
    row("--turf", "--no-turf", C::Args, L::Query, false, true, "eo-render look NATURE_TURF (landmarks_surface.wgsl nt_turf); eo-render lawn_blades::enabled", "lawns shaded as a grass canopy, and the lawn blades drawn")
        .probe(|a, _| nature(a, lk::NATURE_TURF)),
    row("--palm-detail", "--no-palm-detail", C::Args, L::Query, false, true, "eo-render look NATURE_PALM (props_draw.wgsl pr_palm); eo-landmarks features::set_palm_detail (PlayGlobals)", "the palms' trunk relief and crown shading")
        .probe(|a, _| nature(a, lk::NATURE_PALM))
        .calls(&["set_palm_detail(", "features::palm_detail("]),
    row("--hill-cover", "--no-hill-cover", C::Args, L::Query, false, true, "eo-render look NATURE_HILLS (farshore.wgsl fs_cover)", "the far hills' vegetation cover")
        .probe(|a, _| nature(a, lk::NATURE_HILLS)),
    row("--ground-cover", "--no-ground-cover", C::Args, L::Query, false, true, "eo-render look NATURE_COVER (landmarks_surface.wgsl nt_cover; ground2.rs hill_tone)", "the city's hills and wild parks shaded as a mosaic of grass, brush, groves and chert. Its --no- form also clears the GG2 plants (next rows)")
        .probe(|a, _| nature(a, lk::NATURE_COVER)),
    row("--bare-ground", "--no-bare-ground", C::Args, L::Query, false, true, "eo-render look NATURE_BARE (landmarks_surface.wgsl nt_bare; ground2.rs bare_ground)", "WorldCover's bare ground as gravel, fines and weeds, revetments as riprap. Its --no- form also clears Grass3.bare (next rows)")
        .probe(|a, _| nature(a, lk::NATURE_BARE)),
    row("--palm-variety", "--no-palm-variety", C::Args, L::Query, false, true, "eo-render look NATURE_PALM_VARIETY (props_draw.wgsl pr_palm_variety)", "each palm its own crown, skirt, fruit and trunk")
        .probe(|a, _| nature(a, lk::NATURE_PALM_VARIETY)),
    row("--crown-light", "--no-crown-light", C::Args, L::Query, false, true, "eo-render look NATURE_CROWN (hlod_trees.wgsl ft_crown)", "the far trees' crowns lit as a volume of leaves")
        .probe(|a, _| nature(a, lk::NATURE_CROWN)),
    row("--far-palms", "--no-far-palms", C::Args, L::Query, false, true, "eo-render look NATURE_FAR_PALMS (hlod_trees.wgsl ft_palm)", "the survey's palms drawn as palms past the street props' palms")
        .probe(|a, _| nature(a, lk::NATURE_FAR_PALMS)),
    row("--leaf-shade", "--no-leaf-shade", C::Args, L::Query, false, true, "eo-render look NATURE_LEAF_SHADE (sky_light.wgsl sky_leaf_t, props_draw.wgsl)", "the light through a crown's leaf area (Beer-Lambert) and the leaves' per-band transmittance")
        .probe(|a, _| nature(a, lk::NATURE_LEAF_SHADE)),
    row("--wet-foliage", "--no-wet-foliage", C::Args, L::Query, false, true, "eo-render look NATURE_WET_FOLIAGE (props_draw.wgsl pr_wet_leaf, pr_wet_bark)", "in the rain the leaves carry drops and a film, and the bark soaks")
        .probe(|a, _| nature(a, lk::NATURE_WET_FOLIAGE)),
    row("--lawn-albedo", "--no-lawn-albedo", C::Args, L::Query, false, true, "eo-render look NATURE_LAWN_ALBEDO (landmarks_surface.wgsl NT_TURF_LUM)", "(with --turf) a mown lawn's tone held to a measured turf's luminance")
        .probe(|a, _| nature(a, lk::NATURE_LAWN_ALBEDO)),
    row("--lawn-pattern", "--no-lawn-pattern", C::Args, L::Query, false, true, "eo-render look NATURE_LAWN_PATTERN (landmarks_surface.wgsl)", "(with --turf) the mowing stripes, irrigation and dry patches as a warped field")
        .probe(|a, _| nature(a, lk::NATURE_LAWN_PATTERN)),
    row("--lawn-tone", "--no-lawn-tone", C::Args, L::Query, false, true, "eo-render look NATURE_LAWN_TONE (landmarks_surface.wgsl nt_lawn_tone)", "(with --turf) a mown lawn's colour held to a turf canopy's chromaticity")
        .probe(|a, _| nature(a, lk::NATURE_LAWN_TONE)),
    row("--lawn-keep", "--no-lawn-keep", C::Args, L::Query, false, true, "eo-render look NATURE_LAWN_KEEP (draw.wgsl, landmarks_surface.wgsl nt_lawn_keep)", "(with --turf) a mapped lawn keeps its tone where the summer aerial is not green turf")
        .probe(|a, _| nature(a, lk::NATURE_LAWN_KEEP)),
    // ---- lawns and foliage (eo-landmarks ground_cover, eo-render lawn blades and props_lib2) ----
    row("--mown-grass", "--no-mown-grass", C::PlayGlobals, L::Query, false, true, "eo-landmarks ground_cover::mown_grass (PlayGlobals; the command line in a plain run)", "OSM's mown grass planted and toned as lawn, not as wild grassland")
        .probe(|a, _| pg(a, crate::play::PlayGlobals::mown_grass))
        .calls(&["set_mown_grass(", "mown_grass("]),
    row("--lawn-mix", "--no-lawn-mix", C::PlayGlobals, L::Query, false, true, "eo-render lawn_blades::sward::lawn_mix_enabled", "the photographic warm SF lawn material")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::lawn_mix).or(Some(eo_render::lawn_blades::sward::lawn_mix_last_given(r).unwrap_or(false))))
        .calls(&["set_lawn_mix(", "lawn_mix_enabled("]),
    row("--lawn-kinds", "--no-lawn-kinds", C::PlayGlobals, L::Query, false, true, "eo-render lawn_blades::sward::lawn_kinds_enabled", "the near blades' botanical variety")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::lawn_kinds).or(Some(eo_render::lawn_blades::sward::lawn_kinds_last_given(r).unwrap_or(false))))
        .calls(&["set_lawn_kinds(", "lawn_kinds_enabled("]),
    row("--lawn-photoreal", "--no-lawn-photoreal", C::PlayGlobals, L::Query, false, true, "eo-render lawn_blades::sward (photoreal turf)", "clumped tufts, folded midribs, sky occlusion and sheen on the turf")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::lawn_photoreal).or(Some(eo_render::lawn_blades::sward::lawn_photoreal_last_given(r).unwrap_or(false))))
        .calls(&["set_lawn_photoreal(", "lawn_photoreal_enabled("]),
    row("--foliage-photoreal", "--no-foliage-photoreal", C::PlayGlobals, L::Query, false, true, "eo-render props_lib2::foliage_photoreal (props_leaf_pbr.wgsl, props_draw.wgsl)", "multi-bounce foliage light, backlit leaf translucency and cuticle sheen")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::foliage_photoreal).or(Some(eo_render::props_lib2::foliage_photoreal_in_args(r))))
        .calls(&["set_foliage_photoreal(", "foliage_photoreal_enabled("]),
    row("--corridor-grass", "--no-corridor-grass", C::PlayGlobals, L::Query, false, true, "eo-landmarks ground_cover::corridor_grass (lawn_blades, ground_plants, vegetation, filbert_foliage)", "corridor hillside 3D grass blades, Market Street open-parcel coastal ground cover and Filbert/Embarcadero garden understory")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::corridor_grass).or(Some(eo_landmarks::ground_cover::corridor_grass_last_given(r).unwrap_or(false))))
        .calls(&["set_corridor_grass(", "corridor_grass("]),
    row("--vlog-street-assets", "--no-vlog-street-assets", C::PlayGlobals, L::Query, false, true, "eo-props vlog_street_props::enabled (eo-props vlog_street_props, eo-render props_lib/props_lib2, eo-app props)", "citywide San Francisco street-vlog 4K hero props (Recology carts, Gamewell boxes, JCDecaux kiosks, cafe parklets, AWSS hydrants, Bigbelly bins) and shipped prop reuse")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::vlog_street_assets).or(Some(eo_props::vlog_street_props::last_given(r).unwrap_or(false))))
        .calls(&["vlog_street_props::set_enabled(", "vlog_street_props::enabled("]),
    row("--street-props-4k", "--no-street-props-4k", C::PlayGlobals, L::Query, false, true, "eo-assets street_props_4k::enabled (eo-render props_lib/props_lib2, eo-app props)", "Cycles-baked 4K PBR hero upgrades for 10 recurring San Francisco sidewalk street props (transit shelter, bench, historic lamp, parking meter, pay station, mailbox, newsbox, bike rack, cafe set, sandwich board)")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::street_props_4k).or(Some(eo_assets::street_props_4k::last_given(r).unwrap_or(false))))
        .calls(&["street_props_4k::set_enabled(", "street_props_4k::enabled("]),
    row("--frontage-paths", "--no-frontage-paths", C::PlayGlobals, L::Query, false, true, "eo-render front_yard::frontage_paths (eo-render front_yard, eo-render kit)", "4K CC0 masonry/stone residential entry paths, beveled path curbing, recessed storefront entry vestibules, and narrow between-building side passages")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::frontage_paths).or(Some(eo_render::front_yard::frontage_paths_last_given(r).unwrap_or(false))))
        .calls(&["front_yard::set_frontage_paths(", "front_yard::frontage_paths("]),
    row("--real-switchbacks", "--no-real-switchbacks", C::PlayGlobals, L::Query, false, true, "eo-street options::real_switchbacks (eo-street streetscape_adapter, eo-render street_pbr, eo-props switchback_plants)", "localized 1:1 curve-aligned 4K brick switchbacks, light-grey curved retaining walls, flanking brick stairs, and terraced gardens activated strictly on switchback tiles")
        .probe(|a, r| pg(a, crate::play::PlayGlobals::real_switchbacks).or(Some(eo_street::options::real_switchbacks_last_given(r).unwrap_or(false))))
        .calls(&["options::set_real_switchbacks(", "options::real_switchbacks("]),
    // (`--no-turf` is this row's group because eo-render lawn_blades.rs `enabled` reads it too)
    row("", "--no-lawn-blades", C::CommandLine, L::Leaves, true, true, "eo-render lawn_blades::enabled", "the near 3D lawn blades (drawn only with --turf)")
        .group("--no-turf"),
    row("", "--no-lawn-blades-cache", C::Args, L::Leaves, true, true, "eo-app main.rs (the lawn blades' chunk cache)", "the lawn blades' chunks read from and written to the cache (same pixels)")
        .probe(|a, _| Some(!a.no_lawn_blades_cache)),
    row("--lawn-mask-threads", "--no-lawn-mask-threads", C::Global, L::Leaves, true, true, "eo-render lawn_blades::set_lawn_mask_threads", "the lawn mask built on every core (start-up time; the mask is the same)")
        .calls(&["set_lawn_mask_threads(", "lawn_mask_threads("]),
    row("--turf-sward", "--no-turf-sward", C::Args, L::Leaves, false, false, "eo-render look turf_sward (turf_sward.wgsl, lawn_blades_sward.rs)", "the mapped lawns as a mown sward (opt-in in every mode)")
        .probe(|a, _| Some(a.look.turf_sward)),
    row("--clump-sward", "--no-clump-sward", C::Args, L::Query, false, true, "eo-render look clump_sward (clump_sward.wgsl, lawn_blades_clump_draw.wgsl, draw.wgsl cs_apply_ground, cc0.wgsl cc0_clump_sward_apply, yards.wgsl)", "global 4K patchy park/yard turf PBR, 1:1 3D multi-species blades, traveling 2D wind, live trampling, and olive-cypress foliage harmony (on in --play and --play-look; off on default medium)")
        .probe(|a, _| Some(a.look.clump_sward)),
    row("", "--no-sward-park-map", C::CommandLine, L::Leaves, true, true, "eo-landmarks park_verge_life::sward_park_map (with --turf-sward; ground_cover.rs sward_lawn_at, eo-render lawn_blades.rs tufts_beside_sward, groundcover.rs init_lawn)", "with --turf-sward, Golden Gate Park's surveyed open lawn on the sward (in place of the park's lawn mats) and today's tufts on the grass the sward leaves")
        .calls(&["set_turf_sward(", "sward_park_map(", "sward_lawn_at(", "tufts_beside_sward("]),
    row("--canopy-bounce", "--no-canopy-bounce", C::CommandLine, L::Leaves, false, false, "eo-render natural_sky::canopy_bounce", "indirect light on near and distant foliage"),
    row("--far-canopy", "--no-far-canopy", C::CommandLine, L::Leaves, false, false, "eo-render farshore.rs far_canopy (farshore.wgsl, the fc: blocks)", "(with --hill-cover) the far trees' canopy on the far terrain past the far plane"),
    row("--canopy-light", "--no-canopy-light", C::Args, L::Leaves, false, false, "eo-render canopy.rs (ShaderFeatures::canopy_light)", "the trees' crowns over the ground in the occlusion pass (opt-in in every mode)")
        .probe(|a, _| Some(a.look.canopy_light)),
    row("--ground-banks", "--no-ground-banks", C::CommandLine, L::Crate, false, false, "eo-street options::StreetOptions::ground_banks (ground.rs ground_banks)", "the street ground's open edges closed with a bank down to what lies below (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_street::options::accepts(a)).is_some_and(|a| a == "--ground-banks")))
        .calls(&["options::accepts("]),
    row("--headland-scrub", "--no-headland-scrub", C::CommandLine, L::Crate, false, false, "eo-landmarks headland (eo-app props.rs, props/hill_rock.rs; eo-render props_types.wgsl pr_reach)", "coastal headlands' scrub and outcrops seen to about 800 m (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_landmarks::headland::accepts(a)).is_some_and(|a| a == "--headland-scrub")))
        .calls(&["headland::accepts("]),
    row("--bed-variety", "--no-bed-variety", C::CommandLine, L::Crate, false, false, "eo-props bed_variety (eo-app props.rs; props_draw.wgsl spent heads)", "planted beds uneven: gaps, sizes, green among bloom, colour patches, spent heads (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_props::bed_variety::accepts(a)).is_some_and(|a| a == "--bed-variety")))
        .calls(&["bed_variety::accepts("]),
    row("--scattered-undersides", "--no-scattered-undersides", C::CommandLine, L::Crate, false, false, "eo-render scattered_undersides (props_leaf_pbr.wgsl; with --leaf-pbr)", "a rusty leaf underside shows here and there, not over whole cards (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::scattered_undersides::accepts(a)).is_some_and(|a| a == "--scattered-undersides")))
        .calls(&["scattered_undersides::accepts("]),
    row("--crown-rim", "--no-crown-rim", C::CommandLine, L::Crate, false, false, "eo-render crown_rim (props_lib2 vegetation_models.rs)", "park and hill trees' crowns open at the rim and between masses (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::crown_rim::accepts(a)).is_some_and(|a| a == "--crown-rim")))
        .calls(&["crown_rim::accepts("]),
    row("--leaf-size", "--no-leaf-size", C::CommandLine, L::Crate, false, false, "eo-render leaf_size (props_lib2 vegetation_models.rs)", "park and hill trees' near leaf cards over half a metre drawn as four of half the size (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::leaf_size::accepts(a)).is_some_and(|a| a == "--leaf-size")))
        .calls(&["leaf_size::accepts("]),
    row("--leaf-glow", "--no-leaf-glow", C::CommandLine, L::Crate, false, false, "eo-render leaf_glow (leaf_light.wgsl; with --leaf-light)", "a leaf against the sun passes real leaf light, near and in the distant pictures (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::leaf_glow::accepts(a)).is_some_and(|a| a == "--leaf-glow")))
        .calls(&["leaf_glow::accepts("]),
    row("--lawn-patches", "--no-lawn-patches", C::CommandLine, L::Crate, false, false, "eo-render lawn_patches (one_lawn.wgsl; with --one-lawn)", "mown stripes, clover, dry patches and worn paths in the lawn's own colour, near and far (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::lawn_patches::accepts(a)).is_some_and(|a| a == "--lawn-patches")))
        .calls(&["lawn_patches::accepts("]),
    row("--lamp-leaves", "--no-lamp-leaves", C::CommandLine, L::Crate, false, false, "eo-render lamp_leaves (props_leaf_lit.wgsl; with --leaf-light)", "a lamp's light on a crown thinned by its own leaves, at a real leaf's spectrum (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::lamp_leaves::accepts(a)).is_some_and(|a| a == "--lamp-leaves")))
        .calls(&["lamp_leaves::accepts("]),
    row("--twig-groups", "--no-twig-groups", C::CommandLine, L::Crate, false, false, "eo-render twig_groups (props_lib2 vegetation_models.rs, survey_models.rs)", "near leaf cards as twigs carrying four half-size leaf groups, park and street trees (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::twig_groups::accepts(a)).is_some_and(|a| a == "--twig-groups")))
        .calls(&["twig_groups::accepts("]),
    row("--wild-slopes", "--no-wild-slopes", C::CommandLine, L::Crate, false, false, "eo-render wild_slopes (draw.wgsl, wild_slopes.wgsl.inc)", "wild hills from 60 m out: scrub, grass, soil and rock by slope and aspect, with the scrub's height and shade (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::wild_slopes::accepts(a)).is_some_and(|a| a == "--wild-slopes")))
        .calls(&["wild_slopes::accepts("]),
    row("--tree-individual", "--no-tree-individual", C::CommandLine, L::Crate, false, false, "eo-app props/surveyed.rs, props/vegetation/palace.rs; eo-render tree_individual (props_leaf_lit.wgsl)", "each street tree its own crown size, form and leaf tone; the Palace screen as Monterey cypresses (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::tree_individual::accepts(a)).is_some_and(|a| a == "--tree-individual")))
        .calls(&["tree_individual::accepts("]),
    row("--crown-shade", "--no-crown-shade", C::CommandLine, L::Crate, false, false, "eo-render crown_shade (props_leaf_lit.wgsl, props_draw.wgsl; with --leaf-light)", "a backlit crown dark inside and lit at the rim, its limbs in its shade (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::crown_shade::accepts(a)).is_some_and(|a| a == "--crown-shade")))
        .calls(&["crown_shade::accepts("]),
    row("--bluff-relief", "--no-bluff-relief", C::CommandLine, L::Crate, false, false, "eo-render bluff_relief (draw.wgsl, bluff_relief.wgsl.inc)", "wild slopes with erosion gullies and bushes that shade and cast (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::bluff_relief::accepts(a)).is_some_and(|a| a == "--bluff-relief")))
        .calls(&["bluff_relief::accepts("]),
    row("--bluff-plants", "--no-bluff-plants", C::CommandLine, L::Crate, false, false, "eo-landmarks headland; eo-app props/hill_rock.rs", "the headland bushes to 1.5 km and on unmapped steep coast, with --headland-scrub (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_landmarks::headland::bluffs_accepts(a)).is_some_and(|a| a == "--bluff-plants")))
        .calls(&["headland::bluffs_accepts("]),
    row("--park-soil-tone", "--no-park-soil-tone", C::CommandLine, L::Crate, false, false, "eo-render park_soil_tone (draw.wgsl)", "a park's earth grey-brown with green patches, never brick red (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::park_soil_tone::accepts(a)).is_some_and(|a| a == "--park-soil-tone")))
        .calls(&["park_soil_tone::accepts("]),
    row("--tree-stature", "--no-tree-stature", C::CommandLine, L::Crate, false, false, "eo-app props/surveyed.rs stature", "street trees of one trunk diameter stand at different heights and widths (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| crate::props::tree_stature_accepts(a)).is_some_and(|a| a == "--tree-stature")))
        .calls(&["tree_stature_accepts("]),
    row("--crown-form", "--no-crown-form", C::CommandLine, L::Crate, false, false, "eo-render crown_form (props_leaf_lit.wgsl; with --leaf-light)", "a crown's lit and shaded leaf masses: shading normals out from the trunk, clumps of their own tilt and age (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::crown_form::accepts(a)).is_some_and(|a| a == "--crown-form")))
        .calls(&["crown_form::accepts("]),
    row("--crown-gaps", "--no-crown-gaps", C::CommandLine, L::Crate, false, false, "eo-render crown_gaps (leaf_light.wgsl ll_passed; with --leaf-light)", "more sky reaches the leaves inside a crown of clumped leaves (opt-in in every mode)")
        .probe(|_, r| Some(r.iter().rev().find(|a| eo_render::crown_gaps::accepts(a)).is_some_and(|a| a == "--crown-gaps")))
        .calls(&["crown_gaps::accepts("]),
    row("--leaf-litter", "--no-leaf-litter", C::CommandLine, L::Crate, false, true, "eo-render cc0::set_a_from_args (SET_A_LEAF_LITTER)", "the ground under trees and scrub as the CC0 fallen-leaves scan")
        .probe(|_, r| Some(eo_render::cc0::set_a_from_args(r) & eo_render::cc0::SET_A_LEAF_LITTER != 0))
        .calls(&["set_a_from_args(", "SET_A_LEAF_LITTER"]),
    row("--natural-ground", "--no-natural-ground", C::Args, L::Leaves, false, false, "eo-render look natural_ground (terrain_cover.rs, terrain_cover.wgsl; ShaderFeatures::natural_ground)", "unbuilt, unirrigated ground (hills, coastal scrub, wild grassland) as a statistical canopy of grass, scrub and wood over its floor (opt-in, not in the play look)")
        .probe(|a, _| Some(a.look.natural_ground)),
    row("--natural-grass", "--no-natural-grass", C::Args, L::Leaves, false, false, "eo-render look natural_grass (lawn_blades.rs, draw.wgsl; ShaderFeatures::natural_grass)", "opt-in natural lawn turf variation and sward floor field (with --turf, not in the play look)")
        .probe(|a, _| Some(a.look.natural_grass)),
    // ---- the street trees' leaf light by tier (eo-render look AAA bits) ----
    row("--leaf-tint", "--no-leaf-tint", C::Tier, L::Tier, false, true, "eo-render look AAA_LEAF_TINT (props_draw.wgsl t_col)", "the street trees' light through their leaves tinted a fixed yellow-green")
        .group("--no-aaa-buildings")
        .probe(|a, _| aaa(a, lk::AAA_LEAF_TINT)),
    row("--leaf-sky-wrap", "--no-leaf-sky-wrap", C::Tier, L::Tier, false, true, "eo-render look AAA_LEAF_SKY_WRAP (props_draw.wgsl sky_wrap)", "a sky-dome term on every street tree leaf by day")
        .group("--no-aaa-buildings")
        .probe(|a, _| aaa(a, lk::AAA_LEAF_SKY_WRAP)),
    row("--leaf-palette", "--no-leaf-palette", C::Tier, L::Leaves, false, false, "eo-render look AAA_LEAF_PALETTE (props_draw.wgsl)", "every near street-tree leaf recoloured to one of six hashed colours (off in every tier since 2026-11-29)")
        .group("--no-aaa-buildings")
        .probe(|a, _| aaa(a, lk::AAA_LEAF_PALETTE)),
    // ---- the coastal vegetation, GG2 (eo-landmarks vegetation::Switches) ----
    row("", "--no-gg2-vegetation", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::switches", "roll-up of the coastal trees, the GG2 ground cover and the hill rock (--no-hill-rock)")
        .roll_up()
        .probe(|_, r| Some(eo_landmarks::vegetation::Switches::from_args(r) != eo_landmarks::vegetation::Switches::NONE))
        .calls(&["vegetation::switches("]),
    row("", "--no-coastal-trees", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::switches (coastal_trees)", "the mapped woods' coastal stands (off: the park species)")
        .group("--no-gg2-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Switches::from_args(r).coastal_trees))
        .calls(&[".coastal_trees"]),
    row("", "--no-ground-cover", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::switches (ground_cover)", "the GG2 grass, tufts, flowers and scrub. The same name clears NATURE_COVER (--ground-cover above)")
        .group("--no-gg2-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Switches::from_args(r).ground_cover)),
    // ---- the coastal vegetation, GG3 (eo-landmarks vegetation::Gg3) ----
    row("", "--no-gg3-vegetation", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::gg3", "roll-up of the round-3 vegetation (--no-gg3 also turns it off)")
        .roll_up()
        .group("--no-gg3")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r) != eo_landmarks::vegetation::Gg3::NONE))
        .calls(&["vegetation::gg3("]),
    row("", "--no-naip-planting", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::gg3 (naip_planting); eo-app props/vegetation.rs city_planting", "where scrub, trees and grass stand from the 0.6 m NAIP image")
        .group("--no-gg3-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r).naip_planting))
        .calls(&[".naip_planting"]),
    row("", "--no-veg-scans", C::CommandLine, L::Leaves, false, false, "none", "RESERVED: nothing reads it (eo-landmarks vegetation.rs:245-248; Gg3::from_args never asks for it)")
        .reserved()
        .group("--no-gg3-vegetation"),
    row("", "--no-cliff-rock-cover", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::plantable (cliff_rock_cover; ground_cover.rs)", "no plant on a cliff over a beach, mapped bare rock or a sand cliff")
        .group("--no-gg3-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r).cliff_rock_cover))
        .calls(&[".cliff_rock_cover"]),
    row("", "--no-far-species", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::gg3 (far_species; eo-app main.rs hlod trees)", "the far trees take the near tier's coastal species and forms")
        .group("--no-gg3-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r).far_species))
        .calls(&[".far_species"]),
    row("", "--no-far-tree-light", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::gg3 (far_tree_light; eo-render hlod_trees.rs)", "the far tree cards lit as a leaf volume")
        .group("--no-gg3-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r).far_tree_light))
        .calls(&[".far_tree_light"]),
    row("", "--no-bloom-date", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::gg3 (bloom_date)", "the cited bloom window and the flower heads in their own colour")
        .group("--no-gg3-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r).bloom_date))
        .calls(&[".bloom_date"]),
    row("", "--no-grass-color-variety", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::gg3 (grass_color_variety, meadow_tint)", "the meadow's colour mosaic")
        .group("--no-gg3-vegetation")
        .probe(|_, r| Some(eo_landmarks::vegetation::Gg3::from_args(r).grass_color_variety))
        .calls(&[".grass_color_variety"]),
    // ---- the second grass pass (eo-landmarks vegetation::Grass2) ----
    row("", "--no-grass2", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass2", "roll-up of the second grass pass")
        .roll_up()
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass2::from_args(r) != eo_landmarks::vegetation::Grass2::NONE))
        .calls(&["vegetation::grass2("]),
    row("", "--no-meadow-cover", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass2 (cover)", "a meadow patch in every 1 m cell of grass and scrub cover")
        .group("--no-grass2")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass2::from_args(r).cover)),
    row("", "--no-meadow-types", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass2 (types)", "the local meadow types by slope, aspect, bluff edge and scrub")
        .group("--no-grass2")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass2::from_args(r).types)),
    row("", "--no-blade-shading", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass2 (blade_shading; eo-render props_lib.rs, props_draw.wgsl)", "the blades' leaf optics")
        .group("--no-grass2")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass2::from_args(r).blade_shading))
        .calls(&[".blade_shading"]),
    // ---- the leaves' venation programs (eo-render props_leaf_vein) ----
    row("--leaf-venation", "--no-leaf-venation", C::CommandLine, L::Leaves, false, false, "eo-render props_leaf_vein (leaf_venation; props_draw.wgsl `lv:` blocks)", "the leaves' venation programs by their rows' leaf types")
        .probe(|_, r| Some(eo_render::props_leaf_vein::from_args(r)))
        .calls(&["props_leaf_vein::select("]),
    // ---- the third grass pass (eo-landmarks vegetation::Grass3) ----
    row("", "--no-grass3", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass3", "roll-up of the third grass pass")
        .roll_up()
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass3::from_args(r) != eo_landmarks::vegetation::Grass3::NONE))
        .calls(&["vegetation::grass3("]),
    row("", "--no-scrub-mounds", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass3 (scrub)", "the coastal scrub mounds")
        .group("--no-grass3")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass3::from_args(r).scrub)),
    row("", "--no-scrub-bloom", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass3 (bloom)", "the bush lupines' flower spikes in the bloom window")
        .group("--no-grass3")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass3::from_args(r).bloom)),
    row("", "--no-bare-ground", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass3 (bare; eo-render terrain_detail.rs)", "eroded ground stays bare soil with sparse grass. The same name clears NATURE_BARE (--bare-ground above)")
        .group("--no-grass3")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass3::from_args(r).bare)),
    row("", "--no-meadow-breakup", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass3 (breakup)", "the meadow's type and cure fields domain-warped, its levels jittered")
        .group("--no-grass3")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass3::from_args(r).breakup))
        .calls(&[".breakup"]),
    row("", "--no-mat-free-meadow", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::grass3 (mats_free; eo-render vegetation_models.rs)", "the meadow patches draw no ground disc under their blades")
        .group("--no-grass3")
        .probe(|_, r| Some(eo_landmarks::vegetation::Grass3::from_args(r).mats_free))
        .calls(&[".mats_free"]),
    row("", "--no-dolores-foliage", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::dolores_foliage", "Mission Dolores Park's curated palms, groves and borders (off: the legacy lattice). Listed in GRASS3_SWITCHES, but Grass3::from_args does not read it")
        .calls(&["dolores_foliage("]),
    row("", "--no-dolores-palm-records", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::dolores_palm_records; eo-render vegetation_models.rs, PropLibrary::key_with", "with the curated foliage: the Dolores palm rows a DataSF record or OSM node within 1 m contradicts follow it, and the stout fan palms lose the thatch skirt")
        .calls(&["dolores_palm_records("]),
    row("", "--no-city-grass", C::CommandLine, L::Leaves, true, true, "eo-landmarks vegetation::city_grass", "the city's hill parks as annual grassland, not the third pass's short meadow")
        .calls(&["city_grass("]),
    // ---- the near-plant detail pass (eo-landmarks vegetation::PlantDetail) ----
    row("", "--no-plant-detail", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail; eo-render PropLibrary::key_with", "roll-up of the near-plant detail pass")
        .roll_up()
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r) != eo_landmarks::vegetation::PlantDetail::NONE))
        .calls(&["plant_detail("]),
    row("--fern-pinnae", "--no-fern-pinnae", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (fern_pinnae)", "the sword fern's own pinnae and real frond length")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).fern_pinnae))
        .calls(&[".fern_pinnae"]),
    row("--ivy-albedo", "--no-ivy-albedo", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (ivy_albedo; park_verge_life.rs)", "the woodland ivy mats' leaf colour from the ground-plants table")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).ivy_albedo))
        .calls(&[".ivy_albedo"]),
    row("--verge-bark", "--no-verge-bark", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (verge_bark)", "the verge roots and fallen logs in the atlas's scanned bark")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).verge_bark))
        .calls(&[".verge_bark"]),
    row("--bank-casters", "--no-bank-casters", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (bank_casters)", "bank ferns and root flares cast into the near sun cascade")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).bank_casters))
        .calls(&[".bank_casters"]),
    row("--shrub-leaves", "", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (shrub_leaves)", "opt-in: the coastal shrubs' near level as leaves on twigs, not photo cards (held back 2026-12-09: drew as a dark solid mass in play)")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).shrub_leaves))
        .calls(&[".shrub_leaves"]),
    row("--lawn-depth-first", "--no-lawn-depth-first", C::CommandLine, L::Leaves, false, false, "eo-render lawn_blades/depth_first.rs", "(opt-in) the lawn blades' depth before their colour"),
    row("--sward-light", "--no-sward-light", C::CommandLine, L::Leaves, false, false, "eo-render lawn_blades::sward::light", "(opt-in, with --turf-sward) the mown sward's sun and sky down each blade by canopy extinction, the ground between blades and past them at the stand's mean")
        .calls(&["light::on("]),
    row("--one-lawn", "--no-one-lawn", C::CommandLine, L::Leaves, false, false, "eo-render one_lawn", "(opt-in, with --clump-sward) the clump lawn and its ground as one canopy: one measured turf colour and one canopy light model from the feet to the horizon, mown height, no ring")
        .calls(&["one_lawn::on("]),
    row("--open-scrub", "", C::CommandLine, L::Leaves, false, false, "eo-render vegetation_models::open_scrub; PropLibrary::key_with", "(opt-in) the scrub's mid and far dark cores as loose leaves of the same cover")
        .calls(&["open_scrub("]),
    row("--plant-cast-rule", "--no-plant-cast-rule", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (plant_cast_rule); eo-render props.rs F_PLANT_CAST, props_lib2.rs plant_casters, props_cull.wgsl pr_plant_casts", "G2: every plant that casts into no cascade of its own casts into the near one once its drawn height reaches two of its texels over the receiver bias; plants in water never")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).plant_cast_rule))
        .calls(&[".plant_cast_rule", "plant_casters(", "plant_cast_h0("]),
    row("--plant-bark", "", C::CommandLine, L::Leaves, false, false, "eo-landmarks vegetation::plant_detail (plant_bark)", "opt-in: one procedural-wood path for the bank willow's limbs and wands, the verge's roots and logs and the tea-tree hedge's stems (welded limbs, bark in metres, measured bark classes)")
        .group("--no-plant-detail")
        .probe(|_, r| Some(eo_landmarks::vegetation::PlantDetail::from_args(r).plant_bark))
        .calls(&[".plant_bark"]),
    // ---- the flora pass (eo-landmarks flora::Flora; its chert and serpentinite are ground, not plants) ----
    row("", "--no-flora", C::CommandLine, L::Leaves, true, true, "eo-landmarks flora::flora", "roll-up of the flora pass (with --no-chert-ground and --no-serpentinite, which are ground)")
        .roll_up()
        .probe(|_, r| Some(eo_landmarks::flora::Flora::from_args(r) != eo_landmarks::flora::Flora::NONE))
        .calls(&["flora::flora("]),
    row("", "--no-scrub-species", C::CommandLine, L::Leaves, true, true, "eo-landmarks flora::flora (species)", "the scrub as its species, each its own form, leaf and colour")
        .group("--no-flora")
        .probe(|_, r| Some(eo_landmarks::flora::Flora::from_args(r).species)),
    row("", "--no-grass-ramp", C::CommandLine, L::Leaves, true, true, "eo-landmarks flora::flora (ramp)", "the annual grassland's month table and seed stalks")
        .group("--no-flora")
        .probe(|_, r| Some(eo_landmarks::flora::Flora::from_args(r).ramp)),
    row("", "--no-bluff-scrub", C::CommandLine, L::Leaves, true, true, "eo-landmarks flora::flora (bluff)", "the serpentine bluffs' low coast bluff scrub")
        .group("--no-flora")
        .probe(|_, r| Some(eo_landmarks::flora::Flora::from_args(r).bluff))
        .calls(&[".bluff"]),
    row("", "--no-flora-flowers", C::CommandLine, L::Leaves, true, true, "eo-landmarks flora::flora (flowers)", "the season's flowers by species")
        .group("--no-flora")
        .probe(|_, r| Some(eo_landmarks::flora::Flora::from_args(r).flowers)),
    // ---- the city's hill parks (eo-app props/vegetation.rs, props/lidar_trees.rs) ----
    row("", "--no-lidar-trees", C::CommandLine, L::Leaves, true, true, "eo-app props/lidar_trees.rs", "the hill parks' trees as the USGS 3DEP lidar measured them, not the greens' 14 m lattice")
        .calls(&["lidar_trees::placed_in("]),
    row("--measured-canopy", "--no-measured-canopy", C::CommandLine, L::Leaves, false, false, "eo-app props/lidar_trees.rs canopy", "(opt-in) every other green's trees measured from the height map (public/data/sf/sf-park-trees.bin.gz), in the lattice's place in both tiers")
        .calls(&["canopy_asked(", "canopy_covers("]),
    row("", "--no-tree-variety", C::CommandLine, L::Leaves, true, true, "eo-app props/lidar_trees.rs variety_on", "the lidar parks' own species mixes, lean, hue and card shade. The same name is the inert wave-1 switch (--tree-variety above)")
        .calls(&["variety_on("]),
    row("--grove-trees", "--no-grove-trees", C::CommandLine, L::Query, false, true, "eo-app props/grove_trees.rs; eo-landmarks grove.rs grove_trees_on", "the Mount Sutro and Pioneer Park groves' cypress, pine and blue gum as the hill parks' coastal tree models in both tiers (near models, far cards), not the grove landmark's plain icosphere lumps")
        .calls(&["grove_trees::placed_in(", "set_grove_trees(", "grove_trees_on("]),
    row("", "--no-city-canopy-trees", C::CommandLine, L::Leaves, true, true, "eo-app props/vegetation.rs park_tree_canopy_ok", "the greens' park trees only under the aerial image's canopy")
        .calls(&["park_tree_canopy_ok("]),
    row("", "--no-city-planting", C::CommandLine, L::Leaves, true, true, "eo-app props/vegetation.rs city_planting", "the hill builder's planting map for the vegetation's ground and the park trees")
        .calls(&["city_planting("]),
    row("", "--no-tunnel-plant-clearance", C::CommandLine, L::Leaves, true, true, "eo-app props/vegetation.rs portal_ground", "no plant where a tunnel portal or open approach replaces soil")
        .calls(&["portal_ground("]),
    // ---- Golden Gate Park (eo-app park.rs, props.rs, models.rs; `Args::park_layers_mut`) ----
    row("--park-trees", "--no-park-trees", C::Args, L::Query, false, true, "eo-app props.rs (the park's woodland trees)", "Monterey cypress, pine and blue gum in stands within the wooded park")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_trees)),
    row("--park-canopy", "--no-park-canopy", C::Args, L::Query, false, true, "eo-app props.rs (golden-gate-park-canopy)", "the woodland's crowns from the mapped canopy and the 2 m lidar height raster")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_canopy)),
    row("--park-crown-views", "--no-park-crown-views", C::Args, L::Query, false, true, "eo-app models.rs", "the distant surveyed woodland from views of the near meshes, aligned with each crown")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_crown_views)),
    row("--park-ground-cover", "--no-park-ground-cover", C::Args, L::Query, false, true, "eo-app main.rs, park.rs (eo-landmarks park_ground_cover)", "turf, litter and understory from the mapped cover and the vegetation index")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_ground_cover)),
    row("--park-habitat", "--no-park-habitat", C::Args, L::Query, false, true, "eo-app main.rs, park.rs (eo-landmarks park_habitat)", "emergent plants, bank thickets and woodland undergrowth")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_habitat)),
    row("--park-cycle-verge", "--no-park-cycle-verge", C::Args, L::Query, false, true, "eo-app models.rs, props.rs", "the cycling oval's shoulder seated into the turf with short clipped blades")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_cycle_verge)),
    row("--park-verge-life", "--no-park-verge-life", C::Args, L::Query, false, true, "eo-app props.rs (eo-landmarks park_verge_life)", "the path shoulders' short grass, daisies, clover and plantain")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_verge_life)),
    row("--park-turf-fibres", "--no-park-turf-fibres", C::Args, L::Query, false, true, "eo-app models.rs, props.rs", "thatch and folded blades between crushed turf and grit on the worn tracks")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_turf_fibres)),
    row("--park-polo-hedge", "--no-park-polo-hedge", C::Args, L::Query, false, true, "eo-app props.rs", "the Polo Fields' tea-tree hedge from the lidar returns")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_polo_hedge)),
    row("--park-flower-detail", "--no-park-flower-detail", C::Args, L::Query, false, true, "eo-app props.rs", "the Conservatory's beds as meter-scale flower models")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_flower_detail)),
    row("--park-bank-flowers", "--no-park-bank-flowers", C::Args, L::Query, false, true, "eo-app props.rs", "seep monkeyflower and rush along North Lake's shore")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_bank_flowers)),
    // (the park's layers that are vegetation in part: the census holds every layer to a row or a reason)
    row("--park-materials", "--no-park-materials", C::Args, L::Query, false, true, "eo-app main.rs, models.rs, props.rs (park_materials)", "the park's turf and forest-floor shaders (with its asphalt footways', lakes' and bridge stone's): vegetation in part")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_materials)),
    row("--park-margins", "--no-park-margins", C::Args, L::Query, false, true, "eo-app main.rs, props.rs (eo-landmarks park_margins)", "crown growth varied along the measured canopy axes (with the trail edge sampled on tread and ground and the banks graded to the lakes)")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_margins)),
    row("--park-aerial-ground", "--no-park-aerial-ground", C::Args, L::Query, false, true, "eo-app main.rs, models.rs (park_aerial_ground)", "the lawns and trail interiors shaded at aerial pixel sizes from the one-metre ground observations")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_aerial_ground)),
    row("--park-conservatory", "--no-park-conservatory", C::Args, L::Query, false, true, "eo-app main.rs, props.rs (the Conservatory of Flowers)", "the Conservatory's planting behind its panes and its 25 mapped flowerbeds (with the building, kiosks and Valley stair): vegetation in part")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_conservatory)),
    row("--park-bed-edges", "--no-park-bed-edges", C::Args, L::Query, false, true, "eo-app main.rs, props.rs (park_bed_edges)", "each Conservatory bed fitted to the lawn grade: cut sod, loam and low leaves along its border")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_bed_edges)),
    row("--park-aaa-assets", "--no-park-aaa-assets", C::Args, L::Query, false, true, "eo-app main.rs, models.rs (park_aaa_assets; eo-landmarks park_aaa, eo-render ShaderFeatures::park_aaa)", "the Conservatory's and windmills' hero models in place of their stand-ins: lily pads, ferns, orchids and potted tropicals as alpha-cut foliage (and benches and windmill gears). On in the play look (play.rs step 13); native/README.md's row says it is off in --play and --play-look")
        .group(PARK_ALL)
        .probe(|a, _| Some(a.park_aaa_assets)),
    // ---- rear yards and the Beaver Street house ----
    row("--yard-detail", "--no-yard-detail", C::PlayGlobals, L::Query, false, true, "eo-props yards::set_enabled (PlayGlobals; main.rs roofs_flags in a plain run)", "the measured rear yards: their plantings and trees, fences and back stairs")
        .probe(|a, _| pg(a, crate::play::PlayGlobals::yard_detail))
        .calls(&["yards::set_enabled(", "yards::enabled("]),
    row("--house-street-garden", "--no-house-street-garden", C::Args, L::Leaves, false, false, "eo-app house.rs (house/street_garden.rs)", "the Beaver Street house's surveyed front planter, its rosettes and grass clumps")
        .probe(|a, _| Some(a.house_street_garden)),
    // ---- Palace of Fine Arts garden and turf (eo-landmarks palace, eo-render landmarks) ----
    row("--palace-garden", "--no-palace-garden", C::CommandLine, L::Leaves, false, false, "eo-landmarks palace::garden (eo-app props.rs, props/vegetation.rs; eo-render look PALACE_GARDEN)", "the Palace of Fine Arts lagoon garden beds, trees, shrubs and ground cover (opt-in)")
        .calls(&["palace::garden("]),
    row("--palace-verge", "--no-palace-verge", C::CommandLine, L::Leaves, false, false, "eo-landmarks palace::verge (eo-app props/vegetation/palace.rs; eo-render landmarks PALACE_VERGE)", "the Palace of Fine Arts east walk verge plantings and lagoon edge layers (opt-in, with --palace-garden)")
        .calls(&["palace::verge("]),
    row("--palace-lawn-layers", "--no-palace-lawn-layers", C::CommandLine, L::Leaves, false, false, "eo-render landmarks::palace_lawn_layers (palace_turf.wgsl, lawn_blades_draw.wgsl)", "layered turf shading and paving-edge distance field on the Palace of Fine Arts lawns (opt-in, with --palace-garden)")
        .calls(&["palace_lawn_layers("]),
    row("--palace-turf-cover", "--no-palace-turf-cover", C::CommandLine, L::Leaves, false, false, "eo-render landmarks::palace_turf_cover (palace_turf.wgsl, lawn_blades_draw.wgsl)", "living-leaf turf cover on the Palace of Fine Arts lawns and east verge (opt-in, with --palace-lawn-layers)")
        .calls(&["palace_turf_cover("]),
    // ---- taken by the `--ui` window's parser only (ui.rs:880, "main's roofs_flags"), read by nothing since e79a3fb02 ----
    row("--yard-lidar-trees", "--no-yard-lidar-trees", C::CommandLine, L::Leaves, false, false, "none since e79a3fb02 (ui.rs:880 takes it for main.rs roofs_flags, which no longer reads it: main.rs:3634-3645)", "INERT: eo-props lidar_trees::set_enabled (lidar_trees.rs:40) has no caller since e79a3fb02, so ENABLED stays false (lidar_trees.rs:38) and the residential lidar trees (eo-app props.rs:2690) are never drawn. main.rs and play.rs refuse it")
        .inert()
        .calls(&["lidar_trees::set_enabled(", "lidar_trees::enabled("]),
    row("", "--no-yard-plants", C::CommandLine, L::Leaves, true, true, "none since e79a3fb02 (ui.rs:880 takes it for main.rs roofs_flags, which no longer reads it)", "INERT: eo-props yards::set_plants_enabled (yards.rs:42) has no caller since e79a3fb02, so the yards' plants stay on with --yard-detail (yards.rs:28, 48-50). main.rs and play.rs refuse it")
        .inert()
        .calls(&["set_plants_enabled(", "plants_enabled("]),
    row("", "--no-ground-green", C::CommandLine, L::Leaves, true, true, "none since e79a3fb02 (ui.rs:880 takes it for main.rs roofs_flags, which no longer reads it)", "INERT: eo-render ground2::set_on (ground2.rs:177) has no caller since e79a3fb02, so the built city's yard-vegetation green (ground2.rs:12-18, 347) stays on. main.rs and play.rs refuse it")
        .inert()
        .calls(&["ground2::set_on(", "on(\"green\")"]),
    row("", "--no-ground-hills", C::CommandLine, L::Leaves, true, true, "none since e79a3fb02 (ui.rs:880 takes it for main.rs roofs_flags, which no longer reads it)", "INERT: eo-render ground2::set_on (ground2.rs:177) has no caller since e79a3fb02, so the unbuilt ground's and parks' summer-grass, scrub and grove tones (ground2.rs:19-23, 347) stay on. main.rs and play.rs refuse it")
        .inert()
        .calls(&["ground2::set_on(", "on(\"hills\")"]),
];

/// The names two rows share: one name for two features, as the census found them (slice
/// A3 splits them; the play look reads each name for its own row).
pub const SHARED: &[(&str, &str)] = &[
    ("--no-tree-variety", "the inert wave-1 --tree-variety and the lidar parks' species mix (eo-app props.rs:320, props/lidar_trees.rs:45)"),
    ("--no-ground-cover", "NATURE_COVER (the hills' terrain mosaic) and the GG2 plants (eo-landmarks vegetation.rs:212-213, 227)"),
    ("--no-bare-ground", "NATURE_BARE (the bare ground's terrain shading) and Grass3.bare (eo-landmarks vegetation.rs:452-455, 480)"),
];

/// The vegetation-like names the parsers accept that are not vegetation, each with why.
pub const NOT_VEGETATION: &[(&str, &str)] = &[
    ("--planet-turf", "the regional view's surveyed grass: a planet option only play.rs parses (flags.rs `planet` lists it)"),
    ("--no-planet-turf", "as --planet-turf"),
    ("--planet-trees", "the regional view's trees from the city's own library: a planet option only play.rs parses, as --planet-turf"),
    ("--no-planet-trees", "as --planet-trees"),
    ("--planet-cover", "the regional view's ground cover classes, as --planet-turf"),
    ("--no-planet-cover", "as --planet-cover"),
    ("--no-chert-ground", "the flora pass's Marin chert soil and rubble (eo-landmarks flora.rs:36-41): ground"),
    ("--no-serpentinite", "the flora pass's Presidio serpentinite rock and boulders (flora.rs:42-46): ground"),
    ("--ray-turf-tone", "a ray that lands on a lawn takes the drawn lawn's colour (eo-render ray_turf.rs): traced light"),
    ("--no-ray-turf-tone", "as --ray-turf-tone"),
    ("--hill-relief", "the far hills' gullies and spurs (NATURE_HILL_RELIEF, farshore.wgsl fs_relief): terrain"),
    ("--no-hill-relief", "as --hill-relief"),
    ("--prop-far-shadow", "every street prop past the sun cascades takes the far sun map (NATURE_PROP_FAR): props' light"),
    ("--no-prop-far-shadow", "as --prop-far-shadow"),
    ("--no-flora2", "the second flora pass: the knolls' chert ground and cut face, the bluffs' serpentinite and the beach boulders (eo-landmarks flora2.rs:1-4); --no-knoll-ground also leaves the knolls' scrub, a placement rule of the ground pass"),
    ("--bloom", "the camera's bloom (quality.rs, LookOptions sky.bloom)"),
    ("--no-bloom", "as --bloom"),
    ("--bloom-karis", "the camera bloom's Karis average (play.rs step 10b)"),
    ("--no-bloom-karis", "as --bloom-karis"),
    ("--far-roofs", "the far layer's flat roofs in their own colour with plant that stands up (eo-render far_wear.rs): buildings"),
    ("--no-far-roofs", "as --far-roofs"),
    ("--far-walls", "the far layer's windows one by one, darker stone windows and rain streaks (eo-render far_wear.rs): buildings"),
    ("--no-far-walls", "as --far-walls"),
    ("--window-rule", "one rule for lit windows at every distance (eo-render far_wear.rs, rooms.wgsl wl_window): buildings by night"),
    ("--no-window-rule", "as --window-rule"),
    ("--night-tenants", "each tenant's own lamp colour (2700 to 5000 K), dim and bright floors, blinds (eo-render rooms.wgsl nt_tenant): towers at night, with --window-rule"),
    ("--no-night-tenants", "as --night-tenants"),
    ("--night-occupancy", "lit windows by use and hour: offices mostly dark after 18:00, no holiday floor (eo-render rooms.wgsl wl_floor_share), with --window-rule"),
    ("--no-night-occupancy", "as --night-occupancy"),
    ("--night-steady", "lit bands, lines and the video crown filtered so they do not flash far off (eo-render rooms.wgsl, landmarks_surface.wgsl)"),
    ("--no-night-steady", "as --night-steady"),
    ("--true-crowns", "the Salesforce crown as a darker open rounded lantern, without sub-pixel metal on the shaft (eo-landmarks towers3.rs)"),
    ("--no-true-crowns", "as --true-crowns"),
    ("--true-layers", "tower surfaces lying on one another are moved apart, so none flickers (eo-landmarks skyline.rs close_faces)"),
    ("--no-true-layers", "as --true-layers"),
    ("--thin-fade", "tower members under 0.3 m are drawn only while that covers a pixel (eo-landmarks skyline.rs thin_parts, eo-render cull.wgsl)"),
    ("--no-thin-fade", "as --thin-fade"),
    ("--ground-floors", "tower ground floors after dark: dim stone lobbies, shops shut by the hour (eo-render landmarks_surface.wgsl lm_shopfront), with --shop-depth"),
    ("--no-ground-floors", "as --ground-floors"),
    ("--office-panes", "a lit tower window shows its ceiling lamps, back wall, monitors and blind; no window white, the stair column dim (eo-render landmarks_surface.wgsl lm_office_pane)"),
    ("--no-office-panes", "as --office-panes"),
    ("--home-evenings", "home windows by the household's evening: living rooms and kitchens lit, bedrooms mostly dark, curtains, a television (eo-render rooms.wgsl), with --window-rule"),
    ("--no-home-evenings", "as --home-evenings"),
    ("--one-window-rule", "one rule for which window is lit, near, far and on the CPU (eo-render window_lit.rs, rooms.wgsl ow_lit)"),
    ("--no-one-window-rule", "as --one-window-rule"),
    ("--porch-lamps", "a third of the porch sconces lit, each a lamp on its steps (eo-render shop_lights.rs porch_lamps), the lamp with --shop-light"),
    ("--no-porch-lamps", "as --porch-lamps"),
    ("--filtered-joints", "tower stone joints filtered over the pixel, no stone relief on the glass (eo-render landmarks_surface.wgsl)"),
    ("--no-filtered-joints", "as --filtered-joints"),
    ("--eave-lamps", "lamps under landmark eaves after dusk (eo-landmarks lights.rs eave_lamps): landmark lights"),
    ("--no-eave-lamps", "as --eave-lamps"),
    ("--wall-weather", "one wear rule for walls near and far (eo-render rooms.wgsl ww_wall): buildings"),
    ("--no-wall-weather", "as --wall-weather"),
    ("--shop-interiors", "lit shop rooms with pools and shade, at a shop's own luminance (eo-render rooms.wgsl si_shade): buildings by night"),
    ("--no-shop-interiors", "as --shop-interiors"),
    ("--wavy-glass", "old glass bends its reflection pane by pane (eo-render rooms.wgsl GW_ON): buildings"),
    ("--no-wavy-glass", "as --wavy-glass"),
    ("--shed-walls", "industrial sheds in painted ribbed cladding with bays, doors and sash windows (eo-kit sheds_roofs.rs): buildings"),
    ("--no-shed-walls", "as --shed-walls"),
    ("--tower-roofs", "tower roofs with cradle rails, plant screen, cooling towers and vents (eo-kit sheds_roofs.rs): buildings"),
    ("--no-tower-roofs", "as --tower-roofs"),
    ("--open-crown", "the Salesforce crown a darker perforated screen with storey joints (eo-landmarks towers3.rs): landmarks"),
    ("--no-open-crown", "as --open-crown"),
    ("--tower-records", "downtown towers in their sourced colours, the rest from a wider mix (eo-kit typology.rs): buildings"),
    ("--no-tower-records", "as --tower-records"),
    ("--tower-heights", "towers the table matches surely stand at their published height (eo-data): buildings, collision"),
    ("--no-tower-heights", "as --tower-heights"),
    ("--wall-variance", "no wall one fill: floors, bays, panels, joints, plant floors, lintel shadows (eo-render rooms.wgsl wv_wall): buildings"),
    ("--no-wall-variance", "as --wall-variance"),
    ("--true-glass", "far and landmark panes mirror 5-15 % not 16-36 %, so windows read dark (eo-render rooms.wgsl TG_ON): buildings, landmarks"),
    ("--no-true-glass", "as --true-glass"),
    ("--city-lights", "outside-lit towers and landmarks, street neon and red aviation lights by night (eo-render rooms.wgsl cl_light): buildings, landmarks"),
    ("--no-city-lights", "as --city-lights"),
    ("--deep-fins", "towers with fins 0.6 m or deeper keep every fin far off (eo-landmarks skyline.rs): landmarks"),
    ("--no-deep-fins", "as --deep-fins"),
    ("--ferry-dark-doors", "the Ferry Building ground-floor glass dark by day (eo-landmarks ferry_building.rs): landmarks"),
    ("--no-ferry-dark-doors", "as --ferry-dark-doors"),
    ("--real-crowns", "the far layer lights only the tower tops a source names (assets/sf-lit-crowns.json): buildings by night"),
    ("--no-real-crowns", "as --real-crowns"),
    ("--no-tower-crowns", "a tall tower's crown floodlit at night (eo-render hlod.rs tower_crowns): buildings"),
    ("--front-yards", "the front yard paved to the facade at the walk's level (eo-street grounding, main.rs kit_look_switch): street and kit ground"),
    ("--no-front-yards", "as --front-yards"),
    ("--plan-yard-ground", "a house plan yard surfaces (lawn, soil, paving, deck) drawn as a surveyed yard ground is (eo-render yards.wgsl): ground, as --front-yards"),
    ("--no-plan-yard-ground", "as --plan-yard-ground"),
    ("--leaf-query-cards-only", "which ray structures the window glass second ray may meet (eo-render rt_scene.rs masks): rays, no plant is drawn otherwise"),
    ("--no-leaf-query-cards-only", "as --leaf-query-cards-only"),
    ("--rays-leave-stand-ins", "a light ray that begins inside a tree's simpler traced trunk goes on out of it (eo-render rays_leave_stand_ins.rs): rays, no plant is drawn otherwise"),
    ("--no-rays-leave-stand-ins", "as --rays-leave-stand-ins"),
    ("--canopy-shade", "the trees' and the corridor palms' crowns shading the ground with measured crown optics (eo-look light_truth canopy_shade, LI5.4): light"),
    ("--no-canopy-shade", "as --canopy-shade"),
    ("--rt-canopy", "lightweight tree-crown canopy proxy hulls in RtScene for DDGI radiance-cache occlusion and bounce (eo-render rt_scene.rs): light"),
    ("--no-rt-canopy", "as --rt-canopy"),
    ("--palm-leaf-light", "the sun and sky through a palm leaflet as a measured leaf passes them (eo-look light_truth palm_leaf_light, draw.wgsl PL_LEAF_LUM): light"),
    ("--no-palm-leaf-light", "as --palm-leaf-light"),
    ("--fit-name-blades", "a mast arm's Street Name sign scaled down to fit between its heads (eo-props signal_poles.rs, CA MUTCD 2D.43): signs"),
    ("--no-fit-name-blades", "as --fit-name-blades"),
    ("--streetscape-verge-banks", "(--streetscape) an earth bank at the verge grade behind a walk instead of the coping wall (eo-street options streetscape_verge_banks): street ground"),
    ("--no-streetscape-verge-banks", "as --streetscape-verge-banks"),
    ("--cove-canopy", "the Aquatic Park cove's kelp canopy (underwater habitats; LookOptions cove_canopy): marine algae, the underwater family"),
    ("--no-cove-canopy", "as --cove-canopy"),
    ("--reef-canopy-light", "the light under the reef's kelp canopy (underwater habitats; LookOptions reef_canopy_light): the underwater family"),
    ("--no-reef-canopy-light", "as --reef-canopy-light"),
    ("--black-point-rockweed", "the Black Point intertidal's rockweed (ui.rs:780, Args black_point_rockweed): marine algae, the underwater family"),
    ("--no-black-point-rockweed", "as --black-point-rockweed"),
    ("--bike-lane-green", "the bike lanes' green paint (eo-street options bike_lane_green): street markings"),
    ("--no-bike-lane-green", "as --bike-lane-green"),
    // (the `--ui` window's names for main.rs roofs_flags, ui.rs:879-880)
    ("--no-roof-plant", "the roofs' mechanical plant (rooftop units; eo-kit roof_plant_allowance): buildings; ui.rs takes it, nothing reads it since e79a3fb02"),
    ("--no-yard-objects", "the rear yards' objects (eo-props yards items, props_lib2 yard_items): props; ui.rs takes it, nothing reads it since e79a3fb02"),
    ("--no-yard-stairs", "the yards' houses' back stairs, doors and downspouts (props_lib2 yard_backs): buildings; ui.rs takes it, nothing reads it since e79a3fb02"),
    ("--no-yard-wood", "the yards' timber framing and fences (eo-props yards wood_enabled): props; ui.rs takes it, nothing reads it since e79a3fb02"),
    // Golden Gate Park's layers that are not vegetation (`Args::park_layers_mut`; the play look's step 13)
    ("--no-golden-gate-park", "the park as a place (lakes, paths, buildings); its vegetation is in its --park-* rows"),
    ("--no-park-polo-track", "the Polo Fields cycling track's measured asphalt finish: paving"),
    ("--no-park-cycle-alignment", "the cycling oval's full mapped outline: paving and ground"),
    ("--no-park-cycle-grade", "the oval and its shoulders on the 1 m bare-earth survey: terrain"),
    ("--no-park-upper-track", "the Polo Fields' upper dirt track on the walkable ground (it clears planting inside the track): ground"),
    ("--no-park-upper-wear", "the exposed soil carried into the grass by the 2022 aerial (it keeps tall plants off bare patches): ground"),
    ("--no-park-bank-relief", "the terrain beside the mapped water bodies at the fine terrain step: terrain"),
    ("--no-park-birds", "the mallards and blackbirds: animals"),
    ("--no-park-trails", "the mapped at-grade trails and their finishes: paths"),
    ("--no-park-lake-optics", "the lakes' ripple packets and shallow-water transition: water"),
    ("--no-park-widths", "the mapped carriageway and path widths: streets and paths"),
];

/// Roll-ups that turn vegetation rows off among other families' features (rows name them
/// as their `group`; EN12 gives them their own rows).
pub const CROSS_FAMILY_GROUPS: &[(&str, &str)] = &[
    ("--no-gg2-far", "the far layer's round-2 work: its fallback, landmark far models, park tree density, Presidio rule and far paint (eo-render far_city.rs:14, 34)"),
    ("--no-gg3", "the third round: colour, sky, bridges, ground, rock, water and vegetation (eo-landmarks vegetation.rs:276, eo-look features.rs:104, season.rs:73)"),
    ("--no-golden-gate-park-all", "Golden Gate Park and all its layers, lakes, trails and birds too (main.rs Args::set_golden_gate_park_all)"),
    ("--no-aaa-buildings", "the tier's AAA building and skyline bits, the street trees' leaf tint and sky wrap among them (quality.rs:1171)"),
];

/// Registered names only the `--ui` window's parser takes (ui.rs:880): main.rs and play.rs
/// refuse them, and nothing reads them (their rows are inert).
pub const UI_ONLY: &[&str] = &["--yard-lidar-trees", "--no-yard-lidar-trees", "--no-yard-plants", "--no-ground-green", "--no-ground-hills"];

/// Registered names (and rows' groups) the `--ui` window's parser (ui.rs `Flags::parse_with`)
/// refuses today (`unknown argument ... with --ui`): most of the nature bits, the GG2, GG3,
/// Grass2, Grass3, plant detail and flora tables, the park's layers, the far layer's. The
/// census keeps this list exact; the window's parsing is A2's (`--ui` is not the play look).
pub const UI_REFUSES: &[&str] = &[
    "--bank-casters", "--bare-ground", "--canopy-light", "--crown-light", "--far-canopy", "--far-palms", "--fern-pinnae", "--ground-cover", "--hill-cover", "--house-street-garden", "--ivy-albedo", "--lawn-albedo",
    "--lawn-keep", "--lawn-mask-threads", "--lawn-pattern", "--lawn-tone", "--leaf-diag", "--leaf-shade", "--leaf-venation", "--measured-canopy", "--mown-grass", "--natural-grass", "--natural-ground",
    "--no-bank-casters", "--no-bare-ground", "--no-blade-shading", "--no-bloom-date", "--no-bluff-scrub", "--no-canopy-light", "--no-city-canopy-trees",
    "--no-city-grass", "--no-city-planting", "--no-cliff-rock-cover", "--no-coastal-trees", "--no-crown-light", "--no-far-canopy", "--no-far-palms", "--no-far-species",
    "--no-far-tree-density", "--no-far-tree-light", "--no-fern-pinnae", "--no-flora", "--no-flora-flowers", "--no-gg2-far", "--no-gg2-vegetation", "--no-gg3",
    "--no-gg3-vegetation", "--no-golden-gate-park-all", "--no-grass-color-variety", "--no-grass-ramp", "--no-grass2", "--no-grass3", "--no-ground-cover",
    "--no-hill-cover", "--no-hlod-trees", "--no-house-street-garden", "--no-ivy-albedo", "--no-lawn-albedo", "--no-lawn-keep", "--no-lawn-mask-threads",
    "--no-lawn-pattern", "--no-lawn-tone", "--no-leaf-shade", "--no-leaf-venation", "--no-lidar-trees", "--no-mat-free-meadow", "--no-measured-canopy", "--no-meadow-breakup", "--no-meadow-cover",
    "--no-meadow-types", "--no-mown-grass", "--no-naip-planting", "--no-natural-grass", "--no-natural-ground", "--no-palm-detail", "--no-palm-leaflets", "--no-palm-variety",
    "--no-park-aaa-assets", "--no-park-aerial-ground", "--no-park-bank-flowers", "--no-park-bed-edges", "--no-park-canopy", "--no-park-conservatory",
    "--no-park-crown-views", "--no-park-cycle-verge", "--no-park-flower-detail", "--no-park-ground-cover", "--no-park-habitat", "--no-park-margins",
    "--no-park-materials", "--no-park-polo-hedge", "--no-park-trees", "--no-park-turf-fibres", "--no-park-verge-life", "--no-plant-cast-rule", "--no-plant-detail", "--no-scrub-bloom",
    "--no-scrub-mounds", "--no-scrub-species", "--no-sward-park-map", "--no-temporal-lod-fade", "--no-tunnel-plant-clearance", "--no-turf", "--no-turf-sward", "--no-sward-light", "--no-one-lawn",
    "--no-veg-scans", "--no-verge-bark", "--no-wet-foliage", "--palm-detail", "--palm-leaflets", "--palm-variety", "--park-aaa-assets", "--park-aerial-ground",
    "--park-bank-flowers", "--park-bed-edges", "--park-canopy", "--park-conservatory", "--park-crown-views", "--park-cycle-verge", "--park-flower-detail",
    "--park-ground-cover", "--park-habitat", "--park-margins", "--park-materials", "--park-polo-hedge", "--park-trees", "--park-turf-fibres",
    "--park-verge-life", "--plant-bark", "--plant-cast-rule", "--shrub-leaves", "--one-lawn", "--open-scrub", "--sward-light", "--temporal-lod-fade", "--turf", "--turf-sward", "--verge-bark", "--wet-foliage",
];

/// Registered names the `--ui` window's parser takes and drops: the parse does not set the
/// feature as the form says (the census keeps this list exact). `--street-trees` and
/// `--no-street-trees` have a no-op arm there (ui.rs:863) ahead of `Props2Args::parse_flag`,
/// so the window's street trees keep their plain-run state whichever is given.
pub const UI_DROPS: &[&str] = &["--street-trees"];

/// Registered names (and rows' groups) play.rs's `parse_full` refuses today (`--play:
/// unknown argument`), besides `UI_ONLY`'s: a kill switch a player cannot pass. The census
/// keeps this list exact; a later slice adds the arms (parsing is out of A1's scope).
pub const PLAY_REFUSES: &[&str] = &[
    // the coastal vegetation's GG2 and GG3 tables (main.rs takes them by table, play.rs has no such arm)
    "--no-gg2-vegetation",
    "--no-coastal-trees",
    "--no-gg3-vegetation",
    "--no-naip-planting",
    "--no-veg-scans",
    "--no-cliff-rock-cover",
    "--no-far-species",
    "--no-far-tree-light",
    "--no-bloom-date",
    "--no-grass-color-variety",
    // the flora pass's table
    "--no-flora",
    "--no-scrub-species",
    "--no-grass-ramp",
    "--no-bluff-scrub",
    "--no-flora-flowers",
    // the cross-family roll-ups (CROSS_FAMILY_GROUPS)
    "--no-gg3",
    // the far layer's (eo-render far_city::SWITCHES, hlod::HlodOptions::FLAGS)
    "--no-gg2-far",
    "--no-far-tree-density",
    "--no-hlod-trees",
    // main.rs's own arm
    "--lawn-mask-threads",
    "--no-lawn-mask-threads",
];

/// Every registered row whose `on` or `off` form is `name`.
pub fn rows_named(name: &str) -> impl Iterator<Item = &'static Switch> + '_ {
    SWITCHES.iter().filter(move |s| s.on == name || s.off == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    fn raw(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// main.rs's parser (plain, tier, `--shots`, `--bench`, `--play-look`).
    fn main_parse(v: &[String]) -> anyhow::Result<Args> {
        crate::parse_args_from(v)
    }

    /// play.rs's parser (`--play`).
    fn play_parse(v: &[String]) -> anyhow::Result<Args> {
        crate::play::parse_args(v)
    }

    /// The `--ui` window's parser (ui.rs `Flags::parse_with`, without stored settings).
    fn ui_parse(v: &[String]) -> anyhow::Result<Args> {
        crate::ui::parse_args(v)
    }

    fn unknown(r: &anyhow::Result<Args>) -> bool {
        matches!(r, Err(e) if e.to_string().contains("unknown argument"))
    }

    /// A form on a command line, with the row's value when the form takes one.
    fn form(row: &Switch, name: &str) -> Vec<String> {
        let mut v = vec![name.to_string()];
        // Exercise both forms against an eligible scene so the off probe tests rollback.
        if row.on == "--grove-ovate" {
            v.push("--nanite-groves".to_string());
        }
        if row.on == "--grove-transmission" {
            v.extend(["--nanite-groves".to_string(), "--foliage-light".to_string()]);
        }
        if matches!(row.on, "--nanite-groves" | "--grove-transmission" | "--grove-ovate") {
            v.extend(["--grove-trees".to_string(), "--nanite-foliage".to_string()]);
        }
        if matches!(row.on, "--nanite-foliage" | "--nanite-groves" | "--grove-transmission" | "--grove-ovate") {
            v.extend(["--nanite-pages".to_string(), "--nanite-lod".to_string()]);
        }
        if name == row.on && let Some(x) = row.value {
            v.push(x.to_string());
        }
        v
    }

    fn with(base: &[&str], extra: &[String]) -> Vec<String> {
        base.iter().map(|s| s.to_string()).chain(extra.iter().cloned()).collect()
    }

    fn registered(name: &str) -> bool {
        rows_named(name).next().is_some()
    }

    fn listed(list: &[(&str, &str)], name: &str) -> bool {
        list.iter().any(|(n, _)| *n == name)
    }

    /// Whether any of the three parsers takes `name` on its own.
    fn accepted(name: &str) -> bool {
        let line = vec![name.to_string()];
        !unknown(&main_parse(&line))
            || !unknown(&main_parse(&with(&["--play-look"], &line)))
            || !unknown(&play_parse(&with(&["--play"], &line)))
            || !unknown(&ui_parse(&with(&["--ui"], &line)))
    }

    /// The process globals the parsers set, put back as they were when the test ends, so the
    /// tests after it in this binary (one thread in CI) see them unchanged: those main.rs's
    /// `parse_args_from` sets from every line (main.rs:1652-1682: the RT scene, the shade fix,
    /// the hybrid rooms, the light balance, the lawn and foliage switches, the tree impostors,
    /// the NPC fade and the people's contact shadows) and from registered forms (palm detail
    /// with `--foliage-light`, main.rs:1104-1111; `--lawn-mask-threads`, main.rs:750). The
    /// parsers set no other global from a line these tests give them.
    struct Globals {
        palm_detail: bool,
        lawn_mask_threads: bool,
        lawn: [bool; 3],
        foliage_photoreal: bool,
        corridor_grass: bool,
        vlog_street_assets: bool,
        street_props_4k: bool,
        frontage_paths: bool,
        real_switchbacks: bool,
        tree_impostors: [bool; 6],
        survey_models: [bool; 12],
        impostor_bake: [bool; 3],
        render: [bool; 8],
        pbr_pipeline: (u32, u32),
        agents: [bool; 3],
    }

    impl Globals {
        fn keep() -> Self {
            use eo_props::survey_models as sm;
            use eo_render::lawn_blades::sward as sw;
            use eo_render::{agents as ag, impostor_bake as ib, tree_impostors as ti};
            Globals {
                palm_detail: eo_landmarks::features::palm_detail(),
                lawn_mask_threads: eo_render::lawn_blades::lawn_mask_threads(),
                lawn: [sw::lawn_mix_enabled(), sw::lawn_kinds_enabled(), sw::lawn_photoreal_enabled()],
                foliage_photoreal: eo_render::props_lib2::foliage_photoreal_enabled(),
                corridor_grass: eo_landmarks::ground_cover::corridor_grass(),
                vlog_street_assets: eo_props::vlog_street_props::enabled(),
                street_props_4k: eo_assets::street_props_4k::enabled(),
                frontage_paths: eo_render::front_yard::frontage_paths(),
                real_switchbacks: eo_street::options::real_switchbacks(),
                tree_impostors: [ti::requested(), ti::shadows(), ti::full_far(), eo_props::crown_light::enabled(), ti::by_size(), eo_render::props::tree_shadow_detail()],
                survey_models: [sm::natural_leaves(), sm::enabled(), sm::survey_required(), sm::leaf_geometry(), sm::botanical_box(), sm::box_growth(), sm::leaf_shapes::enabled(), sm::forms::active(), sm::leaf_shapes::measured(), sm::stem::species_bark(), sm::leaf_relief::enabled(), sm::leaf_shapes::full()],
                impostor_bake: [ib::photoreal(), ib::geometry_impostors(), ib::plane_crowns()],
                render: [
                    eo_render::rt_scene::wanted(),
                    eo_render::shade_fix::enabled(),
                    eo_render::hybrid_rooms::enabled(),
                    eo_render::light_balance::enabled(),
                    eo_render::optics_pbr::enabled(),
                    eo_render::rt_scene::rt_canopy(),
                    eo_render::rt_scene::rt_underground(),
                    eo_render::rt_scene::rt_emissive_bounce(),
                ],
                pbr_pipeline: eo_render::pbr_pipeline::snapshot(),
                agents: [ag::npc_fade(), ag::people_contact(), ag::people_capsules()],
            }
        }
    }

    impl Drop for Globals {
        fn drop(&mut self) {
            use eo_props::survey_models as sm;
            use eo_render::lawn_blades::sward as sw;
            use eo_render::{agents as ag, impostor_bake as ib, tree_impostors as ti};
            eo_landmarks::features::set_palm_detail(self.palm_detail);
            eo_render::lawn_blades::set_lawn_mask_threads(self.lawn_mask_threads);
            sw::set_lawn_mix(self.lawn[0]);
            sw::set_lawn_kinds(self.lawn[1]);
            sw::set_lawn_photoreal(self.lawn[2]);
            eo_render::props_lib2::set_foliage_photoreal(self.foliage_photoreal);
            eo_landmarks::ground_cover::set_corridor_grass(self.corridor_grass);
            eo_props::vlog_street_props::set_enabled(self.vlog_street_assets);
            eo_assets::street_props_4k::set_enabled(self.street_props_4k);
            eo_render::front_yard::set_frontage_paths(self.frontage_paths);
            eo_street::options::set_real_switchbacks(self.real_switchbacks);
            ti::set_enabled(self.tree_impostors[0]);
            ti::set_shadows(self.tree_impostors[1]);
            ti::set_full_far(self.tree_impostors[2]);
            eo_props::crown_light::set_enabled(self.tree_impostors[3]);
            ti::set_by_size(self.tree_impostors[4]);
            eo_render::props::set_tree_shadow_detail(self.tree_impostors[5]);
            sm::set_natural_leaves(self.survey_models[0]);
            sm::configure(self.survey_models[1], self.survey_models[2]);
            sm::set_leaf_geometry(self.survey_models[3]);
            sm::set_botanical_box(self.survey_models[4]);
            sm::set_box_growth(self.survey_models[5]);
            sm::leaf_shapes::set(self.survey_models[6]);
            sm::forms::set(self.survey_models[7]);
            sm::leaf_shapes::set_measured(self.survey_models[8]);
            sm::leaf_relief::set(self.survey_models[10]);
            sm::stem::set_species_bark(self.survey_models[9]);
            sm::leaf_shapes::set_full(self.survey_models[11]);
            ib::set_photoreal(self.impostor_bake[0]);
            ib::set_geometry_impostors(self.impostor_bake[1]);
            ib::set_plane_crowns(self.impostor_bake[2]);
            eo_render::rt_scene::set_wanted(self.render[0]);
            eo_render::shade_fix::set_enabled(self.render[1]);
            eo_render::hybrid_rooms::set_enabled(self.render[2]);
            eo_render::light_balance::set_enabled(self.render[3]);
            eo_render::optics_pbr::set_enabled(self.render[4]);
            eo_render::rt_scene::set_rt_canopy(self.render[5]);
            eo_render::rt_scene::set_rt_underground(self.render[6]);
            eo_render::rt_scene::set_rt_emissive_bounce(self.render[7]);
            eo_render::pbr_pipeline::restore(self.pbr_pipeline);
            ag::set_npc_fade(self.agents[0]);
            ag::set_people_contact(self.agents[1]);
            ag::set_people_capsules(self.agents[2]);
        }
    }

    /// A word of a switch's name (split at '-') that marks it as vegetation.
    const VEG_WORDS: &[&str] = &[
        "tree", "trees", "leaf", "leaves", "leaflets", "grass", "grass2", "grass3", "lawn", "turf", "meadow", "veg", "vegetation", "plant", "plants", "planting",
        "plantings", "foliage", "palm", "palms", "arbor", "arbor2", "crown", "crowns", "shrub", "shrubs", "scrub", "fern", "ivy", "flora", "flora2", "flower", "flowers",
        "bloom", "canopy", "forest", "woodland", "bark", "trunk", "impostor", "impostors", "species", "sward", "blade", "blades", "moss", "weed", "weeds", "hedge",
        "garden", "allometry", "eztree", "taxa", "verge", "yard", "yards", "cover", "bare", "naip", "pinnae", "litter",
    ];

    /// Stems a word of a name can hold anywhere (`--no-shrubbery`, `--wildflowers`,
    /// `--no-understory`, `--no-ground-green`), once "street" (which holds "tree") is taken
    /// out of it.
    const VEG_STEMS: &[&str] = &[
        "tree", "leaf", "leav", "grass", "plant", "veg", "flor", "flower", "shrub", "foliage", "lawn", "turf", "meadow", "canopy", "crown", "bark", "palm", "fern",
        "ivy", "moss", "weed", "hedge", "scrub", "bloom", "understor", "sward", "garden", "wood", "forest", "grove", "thicket", "bush", "vine", "sapling", "seedling",
        "petal", "blossom", "frond", "green",
    ];

    fn vegetation_like(name: &str) -> bool {
        name.trim_start_matches("--").split('-').any(|w| {
            let w2 = w.replace("street", "");
            VEG_WORDS.contains(&w) || VEG_STEMS.iter().any(|s| w2.contains(s))
        })
    }

    /// This file, which the census does not read (its own names would pass its checks).
    const SELF: &str = "eo-app/src/switches.rs";

    fn native_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the workspace").to_path_buf()
    }

    /// The `.rs` files under `dir`, as paths from `root`, without dot folders, build output,
    /// caches (`native/cache`, `native/bench-out`) and links.
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            // (`DirEntry::file_type` does not follow a link: a linked folder is neither)
            let Ok(ft) = e.file_type() else { continue };
            let name = e.file_name();
            let name = name.to_string_lossy();
            if ft.is_dir() {
                if !(name.starts_with('.') || ["target", "vendor", "node_modules", "cache", "bench-out"].contains(&&*name)) {
                    walk(root, &e.path(), out);
                }
            } else if ft.is_file() && name.ends_with(".rs") && let Ok(rel) = e.path().strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }

    /// The workspace's tracked Rust sources (paths from `native/`, and their text) without
    /// this file: `git ls-files`, or without git the walk.
    fn sources() -> &'static [(String, String)] {
        static S: OnceLock<Vec<(String, String)>> = OnceLock::new();
        S.get_or_init(|| {
            let root = native_root();
            let tracked = std::process::Command::new("git")
                .arg("-C")
                .arg(&root)
                .args(["ls-files", "-z", "--", "*.rs"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).split('\0').filter(|p| !p.is_empty()).map(str::to_string).collect::<Vec<_>>())
                .filter(|v| !v.is_empty());
            let paths = tracked.unwrap_or_else(|| {
                let mut v = Vec::new();
                walk(&root, &root, &mut v);
                v
            });
            paths.into_iter().filter(|p| p != SELF).filter_map(|p| std::fs::read_to_string(root.join(&p)).ok().map(|s| (p, s))).collect()
        })
    }

    /// Every `"--name"` string literal in the sources (this file's aside), with the files
    /// that hold it: the names any parser arm or switch table can hold.
    fn workspace_names() -> &'static BTreeMap<String, BTreeSet<&'static str>> {
        static N: OnceLock<BTreeMap<String, BTreeSet<&'static str>>> = OnceLock::new();
        N.get_or_init(|| {
            let mut out: BTreeMap<String, BTreeSet<&'static str>> = BTreeMap::new();
            for (path, src) in sources() {
                for (i, _) in src.match_indices("\"--") {
                    let rest = &src[i + 1..];
                    let len = rest[2..].find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')).map_or(rest.len(), |n| n + 2);
                    if rest[len..].starts_with('"') && len > 2 {
                        out.entry(rest[..len].to_string()).or_default().insert(path.as_str());
                    }
                }
            }
            out
        })
    }

    /// The files a `mod name;` in `path` can be.
    fn child_files(path: &str, name: &str) -> [String; 2] {
        let (dir, file) = path.rsplit_once('/').unwrap_or(("", path));
        let join = |a: &str, b: &str| if a.is_empty() { b.to_string() } else { format!("{a}/{b}") };
        let base = if ["mod.rs", "lib.rs", "main.rs"].contains(&file) { dir.to_string() } else { join(dir, file.trim_end_matches(".rs")) };
        [join(&base, &format!("{name}.rs")), join(&base, &format!("{name}/mod.rs"))]
    }

    /// The sources' code outside their tests, line by line: without each `#[cfg(test)]` item
    /// (by its braces; a `#[cfg(test)] mod x;` drops the file it names too), the `tests/`,
    /// `benches/` and `examples/` folders, and comment lines.
    fn live_code() -> &'static [(&'static str, Vec<&'static str>)] {
        static L: OnceLock<Vec<(&'static str, Vec<&'static str>)>> = OnceLock::new();
        L.get_or_init(|| {
            let mut test_files = BTreeSet::new();
            let mut kept = Vec::new();
            for (path, src) in sources() {
                if ["tests/", "benches/", "examples/"].iter().any(|d| path.starts_with(d) || path.contains(&format!("/{d}"))) {
                    continue;
                }
                let lines: Vec<&'static str> = src.lines().collect();
                let mut out = Vec::new();
                let mut i = 0;
                while i < lines.len() {
                    if lines[i].trim() != "#[cfg(test)]" {
                        if !lines[i].trim_start().starts_with("//") {
                            out.push(lines[i]);
                        }
                        i += 1;
                        continue;
                    }
                    let mut j = i + 1;
                    while j < lines.len() && lines[j].trim_start().starts_with("#[") {
                        j += 1;
                    }
                    let Some(item) = lines.get(j).map(|l| l.trim()) else { break };
                    if item.ends_with(';') {
                        let m = item.trim_start_matches("pub(crate) ").trim_start_matches("pub ");
                        if let Some(name) = m.strip_prefix("mod ") {
                            test_files.extend(child_files(path, name.trim_end_matches(';').trim()));
                        }
                        i = j + 1;
                        continue;
                    }
                    let (mut depth, mut opened, mut k) = (0i32, false, j);
                    while k < lines.len() {
                        for c in lines[k].chars() {
                            match c {
                                '{' => (depth, opened) = (depth + 1, true),
                                '}' => depth -= 1,
                                _ => {}
                            }
                        }
                        k += 1;
                        if opened && depth <= 0 {
                            break;
                        }
                    }
                    i = k;
                }
                kept.push((path.as_str(), out));
            }
            kept.retain(|(p, _)| !test_files.contains(*p));
            kept
        })
    }

    fn ident(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    /// The name a call token is about: `set_lawn_mix(` set_lawn_mix, `.naip_planting`
    /// naip_planting, `on("green")` on.
    fn token_name(t: &str) -> &str {
        let t = t.trim_start_matches('.');
        let t = &t[..t.find('(').unwrap_or(t.len())];
        t.rsplit("::").next().unwrap_or(t)
    }

    /// Whether `line` defines `name` (a fn, const or static).
    fn defines(line: &str, name: &str) -> bool {
        ["fn ", "const ", "static "].iter().any(|k| [format!("{k}{name}("), format!("{k}{name}<"), format!("{k}{name}:")].iter().any(|d| line.contains(d.as_str())))
    }

    /// The files whose code outside the tests holds `token` (a call or a read, not the
    /// definition), at identifier boundaries.
    fn callers(token: &str) -> Vec<&'static str> {
        let name = token_name(token);
        let (head, tail) = (token.chars().next().is_some_and(ident), token.chars().last().is_some_and(ident));
        let hit = |l: &str| {
            l.contains(token)
                && l.match_indices(token).any(|(i, _)| {
                    (!head || !l[..i].chars().next_back().is_some_and(ident)) && (!tail || !l[i + token.len()..].chars().next().is_some_and(ident))
                })
                && !defines(l, name)
        };
        live_code().iter().filter(|(_, lines)| lines.iter().any(|l| hit(l))).map(|(p, _)| *p).collect()
    }

    /// Whether the sources define `token`'s name (a fn, const, static or field).
    fn defined(token: &str) -> bool {
        let name = token_name(token);
        let field = format!("{name}:");
        sources().iter().any(|(_, s)| s.lines().any(|l| defines(l, name) || l.trim_start().trim_start_matches("pub(crate) ").trim_start_matches("pub ").starts_with(&field)))
    }

    /// The vegetation crates' own switch tables, every name of which is registered (or
    /// listed as not vegetation).
    fn vegetation_tables() -> Vec<&'static str> {
        use eo_landmarks::vegetation as v;
        let mut n: Vec<&'static str> = Vec::new();
        n.extend(v::SWITCHES);
        n.extend(v::GG3_SWITCHES);
        n.extend(v::GRASS2_SWITCHES);
        n.extend(v::GRASS3_SWITCHES);
        n.extend(v::PLANT_DETAIL_SWITCHES);
        n.extend(eo_render::props_leaf_vein::SWITCHES);
        n.extend([v::CITY_GRASS_SWITCH, v::DOLORES_FOLIAGE_SWITCH]);
        n.extend(eo_landmarks::flora::FLORA_SWITCHES);
        for (on, off, _) in crate::props::VegSwitches::SWITCHES {
            n.extend([on, off]);
        }
        n.extend(eo_props::ground_plants::FLAGS);
        n.extend(eo_render::lawn_blades::sward::LAWN_MIX_SWITCHES);
        n.extend(eo_render::lawn_blades::sward::LAWN_KINDS_SWITCHES);
        n.extend(eo_render::lawn_blades::sward::LAWN_PHOTOREAL_SWITCHES);
        n.extend(eo_render::props_lib2::FOLIAGE_PHOTOREAL_SWITCHES);
        n.extend([crate::props::lidar_trees::SWITCH, crate::props::lidar_trees::VARIETY_SWITCH, crate::props::vegetation::CITY_CANOPY_TREES_SWITCH]);
        n
    }

    #[test]
    fn the_census_reads_the_other_files() {
        let names = workspace_names();
        assert!(!sources().iter().any(|(p, _)| p == SELF), "the census reads switches.rs itself");
        // (a name in another crate's file, so the scan reached past this crate and this file)
        for (name, file) in [
            ("--no-plant-detail", "eo-landmarks/src/vegetation.rs"),
            ("--no-hlod-trees", "eo-render/src/hlod.rs"),
            ("--leaf-litter", "eo-render/src/cc0.rs"),
            ("--basin-plants", "eo-props/src/ground_plants/mod.rs"),
            ("--tree-impostors", "eo-app/src/props.rs"),
        ] {
            assert!(names.get(name).is_some_and(|f| f.contains(file)), "the source scan missed {name} in {file}");
        }
        assert!(names.len() > 1000, "the source scan found {} names; the workspace holds over 1000", names.len());
        // (the strip keeps the code and drops the tests: `park_layers_mut` is called outside the
        // tests, the test-only `park_layer_flags` only in play.rs's tests)
        assert!(!callers("park_layers_mut(").is_empty(), "live_code() lost main.rs's code");
        assert!(callers("park_layer_flags(").is_empty(), "live_code() kept play.rs's tests");
    }

    #[test]
    fn every_registered_switch_parses() {
        let _kept = Globals::keep();
        let (mut play_refused, mut ui_refused) = (BTreeSet::new(), BTreeSet::new());
        for row in SWITCHES {
            for name in row.names() {
                let line = form(row, name);
                let ui_only = UI_ONLY.contains(&name);
                assert_eq!(!unknown(&main_parse(&with(&["--play-look"], &line))), !ui_only, "main.rs with --play-look and {name} (UI_ONLY names are refused)");
                if row.look != Look::Query && !ui_only {
                    // (a play-look name with no arm of its own is taken only with --play-look: main.rs:1620-1622)
                    assert!(!unknown(&main_parse(&line)), "main.rs refuses {name}");
                }
                for base in [&["--play"][..], &["--play", "--bench"][..]] {
                    if unknown(&play_parse(&with(base, &line))) {
                        play_refused.insert(name);
                    }
                }
                if unknown(&ui_parse(&with(&["--ui"], &line))) {
                    ui_refused.insert(name);
                }
            }
            if let Some(g) = row.group {
                assert!(!unknown(&main_parse(&raw(&["--play-look", g]))), "main.rs refuses {row:?}'s group {g}");
                if unknown(&play_parse(&raw(&["--play", g]))) {
                    play_refused.insert(g);
                }
                if unknown(&ui_parse(&raw(&["--ui", g]))) {
                    ui_refused.insert(g);
                }
            }
        }
        let play_expected: BTreeSet<&str> = PLAY_REFUSES.iter().chain(UI_ONLY).copied().collect();
        assert_eq!(play_refused, play_expected, "the registered names and groups play.rs refuses (PLAY_REFUSES and UI_ONLY)");
        assert_eq!(ui_refused, UI_REFUSES.iter().copied().collect(), "the registered names and groups ui.rs refuses (UI_REFUSES)");
    }

    #[test]
    fn every_vegetation_switch_the_parsers_accept_is_registered() {
        let _kept = Globals::keep();
        let mut candidates: BTreeSet<String> = workspace_names().keys().cloned().collect();
        candidates.extend(crate::play::play_look_switches().iter().cloned());
        let mut missing = Vec::new();
        for name in candidates.iter().filter(|n| vegetation_like(n)) {
            if registered(name) || listed(NOT_VEGETATION, name) || listed(CROSS_FAMILY_GROUPS, name) {
                continue;
            }
            if accepted(name) {
                missing.push(name.clone());
            }
        }
        assert!(missing.is_empty(), "vegetation switches the parsers accept with no row in switches.rs: {missing:?}");
    }

    #[test]
    fn every_golden_gate_park_layer_has_a_row_or_a_reason() {
        let mut a = main_parse(&[]).unwrap();
        for (off, _) in a.park_layers_mut() {
            assert!(registered(off) || listed(NOT_VEGETATION, off), "{off}: a Golden Gate Park layer with no row and no reason in NOT_VEGETATION");
        }
    }

    #[test]
    fn every_vegetation_table_name_is_registered() {
        for name in vegetation_tables() {
            assert!(registered(name) || listed(NOT_VEGETATION, name), "{name} (a vegetation switch table's) has no row");
        }
    }

    #[test]
    fn every_listed_exception_is_a_name_in_the_code() {
        // (not parsed here: `--front-yards`' arm sets a process global, main.rs kit_look_switch)
        let names = workspace_names();
        for (name, why) in NOT_VEGETATION.iter().chain(SHARED).chain(CROSS_FAMILY_GROUPS) {
            assert!(!why.is_empty() && names.contains_key(*name), "{name} is listed, but no source outside switches.rs names it");
        }
        for (name, _) in SHARED {
            assert!(rows_named(name).count() >= 2, "{name} is listed as shared but is in one row");
        }
        for name in PLAY_REFUSES.iter().chain(UI_REFUSES).chain(UI_DROPS) {
            assert!(registered(name) || SWITCHES.iter().any(|r| r.group == Some(name)), "{name} is neither a row's form nor its group");
        }
        for name in UI_ONLY {
            assert!(registered(name) && !PLAY_REFUSES.contains(name) && !UI_REFUSES.contains(name), "{name}: a UI_ONLY name is a row's form, in no other list");
        }
        for row in SWITCHES {
            if let Some(g) = row.group {
                assert!(registered(g) || listed(CROSS_FAMILY_GROUPS, g), "{row:?}'s group {g} is neither a row's form nor in CROSS_FAMILY_GROUPS");
            }
        }
    }

    /// `--caused-weeds` stays off in the play look until it is asked for, and goes with the roll-up.
    #[test]
    fn caused_weeds_are_kept_by_the_play_look_only_when_asked() {
        let _kept = Globals::keep();
        let caused = |a: Args| a.props2.ground_plants & eo_props::ground_plants::CAUSED != 0;
        for (more, on) in [(&[][..], false), (&["--caused-weeds"], true), (&["--caused-weeds", "--no-caused-weeds"], false), (&["--caused-weeds", "--no-ground-plants"], false)] {
            for (look, parse) in [("--play-look", main_parse as fn(&[String]) -> _), ("--play", play_parse)] {
                assert_eq!(caused(parse(&raw(&[&[look], more].concat())).unwrap()), on, "{look} {more:?}");
            }
        }
    }

    #[test]
    fn planted_areas_are_kept_by_the_play_look_only_when_asked() {
        let _kept = Globals::keep();
        let areas = |a: Args| a.props2.ground_plants & eo_props::ground_plants::AREAS != 0;
        for (more, on) in [(&[][..], false), (&["--planted-areas"], true), (&["--planted-areas", "--no-planted-areas"], false), (&["--planted-areas", "--no-ground-plants"], false)] {
            for (look, parse) in [("--play-look", main_parse as fn(&[String]) -> _), ("--play", play_parse)] {
                assert_eq!(areas(parse(&raw(&[&[look], more].concat())).unwrap()), on, "{look} {more:?}");
            }
        }
    }

    #[test]
    fn a_name_is_in_one_row_unless_it_is_listed_as_shared() {
        let mut seen = BTreeSet::new();
        for name in SWITCHES.iter().flat_map(Switch::names) {
            assert!(seen.insert(name) || listed(SHARED, name), "{name} is in two rows (SHARED lists the known ones)");
        }
    }

    #[test]
    fn the_registry_agrees_with_the_play_look() {
        let _kept = Globals::keep();
        let look: BTreeSet<&str> = crate::play::play_look_switches().iter().map(String::as_str).collect();
        let main_look = raw(&["--play-look"]);
        let play_look = raw(&["--play"]);
        let ui_plain = raw(&["--ui"]);
        let (a_main, a_play) = (main_parse(&main_look).unwrap(), play_parse(&play_look).unwrap());
        let (plain, a_ui) = (main_parse(&[]).unwrap(), ui_parse(&ui_plain).unwrap());
        for row in SWITCHES {
            let own: Vec<_> = row.names().filter(|n| !listed(SHARED, n)).collect();
            if !own.is_empty() {
                assert_eq!(own.iter().any(|n| look.contains(n)), row.look == Look::Query, "{row:?}: play_look_defaults reads it iff the row says Query");
            }
            if row.look == Look::Leaves {
                assert_eq!(row.plain, row.play_look, "{row:?}: the play look leaves it, so its state is the plain run's");
            }
            assert_eq!(row.status == Status::Live, !row.gates.starts_with("INERT") && !row.gates.starts_with("RESERVED"), "{row:?}: an inert or reserved row says why in `gates`");
            let Some(p) = row.probe else { continue };
            assert_eq!(p(&a_main, &main_look), Some(row.play_look), "{row:?} under main.rs --play-look");
            assert_eq!(p(&a_play, &play_look), Some(row.play_look), "{row:?} under play.rs --play");
            if let Some(v) = p(&plain, &[]) {
                assert_eq!(v, row.plain, "{row:?} in a plain run");
            }
            if let Some(v) = p(&a_ui, &ui_plain) {
                assert_eq!(v, row.plain, "{row:?} in the --ui window (its defaults are a plain run's)");
            }
        }
    }

    #[test]
    fn each_rows_calls_agree_with_its_status() {
        for row in SWITCHES {
            let missing: Vec<_> = row.calls.iter().filter(|t| callers(t).is_empty()).collect();
            if row.status == Status::Live {
                assert!(missing.is_empty(), "{row:?} is live, but nothing outside the tests calls {missing:?}");
            } else if !row.calls.is_empty() {
                assert!(!missing.is_empty(), "{row:?} is {:?}, but every call on its chain has a caller: {:?}", row.status, row.calls);
                for t in row.calls {
                    assert!(defined(t), "{row:?}: {t} names nothing the code defines");
                }
            }
        }
    }

    /// The play look's species LOD (PlayGlobals `species_lod`) is set as an environment
    /// variable no code reads, so it never reaches eo-props (the `--species-lod` row's gates).
    /// When the chain is mended, this fails: correct the row and drop this test.
    #[test]
    fn the_play_look_species_lod_stops_at_an_unread_variable() {
        assert_eq!(callers("\"EO_SPECIES_LOD\""), ["eo-app/src/play.rs"], "the files outside the tests that name EO_SPECIES_LOD (play.rs sets it, PlayGlobals::apply)");
        assert_eq!(callers("set_species_lod_enabled("), ["eo-app/src/main.rs"], "set_species_lod_enabled is called outside main.rs roofs_flags");
    }

    #[test]
    fn each_form_sets_its_feature() {
        let _kept = Globals::keep();
        let mut ui_drops = BTreeSet::new();
        for row in SWITCHES {
            let Some(p) = row.probe else { continue };
            for (name, want) in [(row.on, true), (row.off, false)] {
                if name.is_empty() {
                    continue;
                }
                let f = form(row, name);
                let m = with(&["--play-look"], &f);
                assert_eq!(p(&main_parse(&m).unwrap(), &m), Some(want), "{name} under main.rs --play-look");
                if !PLAY_REFUSES.contains(&name) {
                    let pl = with(&["--play"], &f);
                    assert_eq!(p(&play_parse(&pl).unwrap(), &pl), Some(want), "{name} under play.rs --play");
                }
                match main_parse(&f) {
                    Ok(a) => {
                        if let Some(v) = p(&a, &f) {
                            assert_eq!(v, want, "{name} in a plain run");
                        }
                    }
                    Err(e) => assert!(row.look == Look::Query && e.to_string().contains("unknown argument"), "{name}: {e}"),
                }
                if !UI_REFUSES.contains(&name) {
                    let u = with(&["--ui"], &f);
                    if p(&ui_parse(&u).unwrap(), &u).is_some_and(|v| v != want) {
                        ui_drops.insert(name);
                    }
                }
            }
        }
        assert_eq!(ui_drops, UI_DROPS.iter().copied().collect(), "the registered names the --ui window takes and drops (UI_DROPS)");
    }

    #[test]
    fn each_roll_up_turns_its_rows_off() {
        let _kept = Globals::keep();
        for row in SWITCHES {
            let (Some(g), Some(p)) = (row.group, row.probe) else { continue };
            let m = raw(&["--play-look", g]);
            assert_eq!(p(&main_parse(&m).unwrap(), &m), Some(false), "{row:?} under main.rs --play-look {g}");
            if !PLAY_REFUSES.contains(&g) {
                let pl = raw(&["--play", g]);
                assert_eq!(p(&play_parse(&pl).unwrap(), &pl), Some(false), "{row:?} under play.rs --play {g}");
            }
        }
    }

    #[test]
    fn the_wave1_rows_are_vegswitches_own() {
        for (on, off, _) in crate::props::VegSwitches::SWITCHES {
            let r: Vec<_> = rows_named(on).collect();
            assert!(r.len() == 1 && r[0].off == off && r[0].status == Status::Inert, "{on}");
        }
    }

    /// The census's counts and rows, for the lane's evidence (`--ignored --nocapture`).
    #[test]
    #[ignore]
    fn print_the_census() {
        let _kept = Globals::keep();
        let count = |f: &dyn Fn(&Switch) -> bool| SWITCHES.iter().filter(|r| f(r)).count();
        let names: BTreeSet<&str> = SWITCHES.iter().flat_map(Switch::names).collect();
        let forms = SWITCHES.iter().flat_map(Switch::names).count();
        println!("rows {} forms {forms} names {}", SWITCHES.len(), names.len());
        for s in [Status::Live, Status::Inert, Status::Reserved] {
            println!("status {s:?}: {} rows ({} features, {} groups)", count(&|r| r.status == s), count(&|r| r.status == s && r.kind == Kind::Feature), count(&|r| r.status == s && r.kind == Kind::Group));
        }
        for c in [Carrier::Args, Carrier::PlayGlobals, Carrier::Tier, Carrier::CommandLine, Carrier::Global] {
            println!("carrier {c:?}: {}", count(&|r| r.carrier == c));
        }
        for l in [Look::Query, Look::Tier, Look::Crate, Look::Leaves] {
            println!("look {l:?}: {}", count(&|r| r.look == l));
        }
        println!("play look on: {}; plain on: {}; on only in the play look: {}", count(&|r| r.play_look), count(&|r| r.plain), count(&|r| r.play_look && !r.plain));
        println!("off in both: {:?}", SWITCHES.iter().filter(|r| !r.plain && !r.play_look).map(|r| if r.on.is_empty() { r.off } else { r.on }).collect::<Vec<_>>());
        println!("probes: {}; no probe: {:?}", count(&|r| r.probe.is_some()), SWITCHES.iter().filter(|r| r.probe.is_none()).map(|r| if r.on.is_empty() { r.off } else { r.on }).collect::<Vec<_>>());
        println!("calls: {} rows (live {}, inert {}); status by code reading only: {}", count(&|r| !r.calls.is_empty()), count(&|r| !r.calls.is_empty() && r.status == Status::Live), count(&|r| !r.calls.is_empty() && r.status != Status::Live), count(&|r| r.calls.is_empty()));
        println!("inert: {:?}", SWITCHES.iter().filter(|r| r.status == Status::Inert).map(|r| if r.on.is_empty() { r.off } else { r.on }).collect::<Vec<_>>());
        println!("reserved: {:?}", SWITCHES.iter().filter(|r| r.status == Status::Reserved).map(|r| r.off).collect::<Vec<_>>());
        println!("lists: NOT_VEGETATION {} SHARED {} CROSS_FAMILY_GROUPS {} PLAY_REFUSES {} UI_ONLY {} UI_REFUSES {}", NOT_VEGETATION.len(), SHARED.len(), CROSS_FAMILY_GROUPS.len(), PLAY_REFUSES.len(), UI_ONLY.len(), UI_REFUSES.len());
        let ws = workspace_names();
        let veg: Vec<&String> = ws.keys().filter(|n| vegetation_like(n)).collect();
        println!("scan: {} files, {} names outside switches.rs, {} vegetation-like, {} of them accepted by a parser", sources().len(), ws.len(), veg.len(), veg.iter().filter(|n| accepted(n)).count());
        let plain_refused: Vec<&str> = names.iter().copied().filter(|n| unknown(&main_parse(&raw(&[*n])))).collect();
        println!("main.rs plain run refuses {}: {plain_refused:?}", plain_refused.len());
        println!("on\toff\tcarrier\tlook\tplain\tplay_look\tstatus\tkind\tprobe\tcalls");
        for r in SWITCHES {
            println!("{}\t{}\t{:?}\t{:?}\t{}\t{}\t{:?}\t{:?}\t{}\t{}", r.on, r.off, r.carrier, r.look, r.plain, r.play_look, r.status, r.kind, r.probe.is_some(), r.calls.join(" "));
        }
    }
}
