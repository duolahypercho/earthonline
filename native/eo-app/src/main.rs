//! Earth Online native slice.
//!
//!   eo-app                 windowed fly-through (WASD + mouse)
//!   eo-app --bench         offscreen 1920x1080 timing run, prints and writes JSON
//!
//! See native/README.md for every flag and for what is and is not drawn.

/// the render thread allocates from a heap of its own; the workers
/// from another (`eo_render::alloc`).
#[global_allocator]
static ALLOC: eo_render::alloc::EoAlloc = eo_render::alloc::EoAlloc;

mod agents; // agents
mod corridor_life;
mod dolores_visitors;
mod market_street; // Market Street 1:1 corridor detail (`--no-market-street-detail`)
mod stockton_tunnel; // Stockton Tunnel South Portal & Sutter-Stockton Garage 1:1 corridor (`--no-stockton-tunnel`)
mod fillmore_geary; // Fillmore St Bridge & Geary Blvd Underpass 1:1 detail (`--no-fillmore-geary-detail`)
mod water_life;
mod beach_life;
mod car_access;
mod live_surfaces; // the shared material table on the world's own surfaces, by name
mod scoped_settings; // `--settings-layer`: settings for one thing, material, place or the world
#[cfg(test)]
mod reuse_proof; // a copied profile is a new car to every shared system
mod drive_switches; // `--drive-next` and the DRIVE switches
mod car_strike; // hits loosen doors and lids, fallen parts are solid
mod car_full; // `--car-full`: the car look switches together
mod tyre_fx; // `--car-tyre-fx`: tyre marks, smoke and dust to the renderer
mod bicycle;
mod boarding;
mod house;
mod house_furnishings; // (`--enterable-houses` + `--house-interior-detail`) realistic stucco-row furnishings & lighting
mod house_interact; // (`--enterable-houses` + `--house-interior-detail`) interactive closed doors, garage wall button, switches, hearth & seats
mod house_items; // (`--house-plans`) the items a walk-in house's plan places, streamed a house at a time
mod lamp_faces; // (`--house-plans`) a lamp's glowing face goes out with its light
mod house_settings; // (`--house-plans`) live settings for a walk-in house's items and doors
mod house_sound; // (`--house-plans`) what a walk-in house sounds like
mod house_light; // (`--house-plans`) daylight in a walk-in house: interior volumes with portals on its windows
mod shops; // (`--walk-in-shops`) shops with staff and guests, from a plan and a record
mod kit_doors; // (`--enterable-houses`, `--play`) walking into the kit's houses
mod supermarket; // the walkable Bay Market (`--supermarket`)
mod gas_station; // the hand-built fuel station on 19th Avenue (`--gas-station`)
mod park;
mod station; // Embarcadero station's baked art (`--subway-art`, with `--subway`)
mod station_modular; // Embarcadero & reusable modular station F_UV0_MAPS hero GLBs & world decals (`--uv0-maps`, `--world-decals`)
mod station_heroes; // Hyper-realistic individual Clipper TVM & animated Elevator F_UV0_MAPS hero GLBs (`--uv0-maps`)
mod trains;
mod subway_life; // Embarcadero commuters, ticketed faregate physics, TVM/booth prompts (`--subway`)
mod park_aaa_assets;
mod filbert_foliage; // (`--no-filbert-steps`) asset-first Telegraph Hill garden foliage bridge
mod ggb_heroes; // Golden Gate Bridge F_UV0_MAPS hero GLBs & world decals (`--uv0-maps`, `--world-decals`)
mod city_heroes; // Bay Bridge, Ferry Building, Conservatory & Dolores Park F_UV0_MAPS hero GLBs & world decals
mod play;
mod props; // props
mod bench;
mod boat_interiors;
mod boats; // the moored boats' poses each frame (on the drawn sea, the physics near the player)
mod garage_decks; // (`--garage-structures`) the garages' decks, ramps and walls as collision
mod garage_cars; // (`--garage-structures` with `--lot-cars`) the cars on the garages' decks
mod measured; // what normal play turns on because it was seen and timed (`--no-measured-defaults`)
mod map_pois; // the map's marks: the garages (`--garage-structures`) and the underground railway (`--subway`)
mod yards; // the measured rear-yard fences' block of the props arena (`--yard-detail`)
mod site_options;
mod underpass; // the 7th & Harrison underpass's fences, in the same block (`--underpass-dressing`)
mod dive_sites;
mod environment;
mod ocean_habitat;
mod fauna; // the rock pigeons' habitat grid (`--pigeons`, wired by the integration branch)
mod cove_bed;
mod cc0_runtime; // the CC0 scanned sets at run time
mod far_traffic; // (`--far-car-lights`) the far city's lanes
mod farshore; // the far terrain's load and attach
mod ground_tone; // the terrain's vertex tone and the far land (the scene build's closures)
mod hill_outcrops; // the hills' scanned rock placed again on the drawn ground (`--no-outcrop-cache`)
mod fade; // the landmark lift's fade and prompt
mod ferry_clock; // live moving 4-face Ferry Building clock hands (`--ferry-architecture`), moved in scene vertices
mod lifts; // the lifts' cars on a ride (eo-player lift.rs), moved in the scene's vertices
mod models;
mod net; // net
mod photo; // photo mode (--play, --connect; `--no-photo-mode`, `--no-dof`)
mod devlog; // unified runtime DevLogs mode (`--devlogs` / `EO_DEVLOGS` / F9 / UI toggle)
mod perf_log; // structured, tagged perf debugging logs (`--perf-log` / `EO_PERF_LOG`)
mod planet;
mod fly; // fly mode (--play, O; `--no-fly-mode`)
mod quality; // `--quality` tiers and the lighting switches
mod startup; // start-up phases: `startup:` lines and the bench report's `load_ms.phases`
mod switches; // the switch registry: every vegetation switch, its reader, its play-look default and its status (census tests)
mod streets;
mod street_life; // litter, graffiti, posters (`--street-life`): the level and its survey
mod structures; // grade-separated roads (`--structures`): build and attach
mod solids; // play's drawn solids for collision: landmark meshes, kit prisms and parts, props (eo-player solids.rs)
mod cluster_scene;
mod shader_lab;
mod flags;
mod display;
mod window;
mod game_lane; // the game lane's switches (GA): one table, read by every parser into `Args::game`
mod audio; // the sound (eo-audio), see audio.rs
mod block_at; // the city block around a point, from the road map (scoped live settings)
mod switch_census; // `--switch-census IN OUT` and `--switch-report` (plan EN12, QA12)
mod ui; // the interface (eo-ui): `--ui`, `--capture-ui`, `--ui-bench`; at the crate root so its tests run

use anyhow::Result;
use eo_assets::kit::{self, KitLibrary};
use eo_assets::placement::PlacementConstants;
use eo_data::{CaStandards, City, DataPaths, ElevationGrid, LandCover};
use eo_render::KitUpload;
use eo_render::authored::AuthoredSet;
use eo_render::kit::{KitRadii, KitSet};
use eo_render::scene::{CutSources, Scene, SceneInputs, build_scene_with_park_patches};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Args {
    pub(crate) lighting_launch: flags::lumen::Launch,
    pub beaver_house: bool,
    pub golden_gate_park: bool,
    pub capture_park: bool,
    pub park_materials: bool,
    pub park_trees: bool,
    pub park_canopy: bool,
    pub park_crown_views: bool,
    pub park_ground_cover: bool,
    pub park_habitat: bool,
    pub park_margins: bool,
    pub park_aerial_ground: bool,
    pub park_polo_track: bool,
    pub park_cycle_alignment: bool,
    pub park_cycle_grade: bool,
    pub park_cycle_verge: bool,
    pub park_upper_track: bool,
    pub park_upper_wear: bool,
    pub park_verge_life: bool,
    pub park_turf_fibres: bool,
    pub park_polo_hedge: bool,
    pub park_conservatory: bool,
    pub park_flower_detail: bool,
    pub park_bed_edges: bool,
    pub park_bank_relief: bool,
    pub park_bank_flowers: bool,
    pub park_birds: bool,
    pub water_life: bool,
    pub beach_life: bool,
    pub park_trails: bool,
    pub park_lake_optics: bool,
    pub park_widths: bool,
    pub park_aaa_assets: bool,
    pub interior_lighting: bool,
    pub house_finishes: bool,
    pub house_patina: bool,
    pub house_furniture: bool,
    pub house_photo: bool,
    pub house_photo_lod: bool,
    pub house_blender_bedroom: bool,
    pub house_mission_roof: bool,
    pub house_dining_light: bool,
    pub house_downstairs_light: bool,
    pub house_table_light: bool,
    pub house_oak_finish: bool,
    pub house_oak_joinery: bool,
    pub house_floor_reflections: bool,
    pub house_fitted_dining: bool,
    pub house_fitted_finishes: bool,
    pub house_kitchen_light: bool,
    pub house_window_linen: bool,
    pub house_street_garden: bool,
    pub house_front_daylight: bool,
    pub house_wall_daylight: bool,
    pub house_window_optics: bool,
    pub house_joinery_light: bool,
    pub house_porch_lamp: bool,
    pub house_fired_stoop: bool,
    pub house_site_camera: bool,
    pub house_dining_meter: bool,
    pub house_glazing: bool,
    pub bench: bool,
    pub start_underwater: bool,
    pub dive_site: Option<eo_render::seabed::Habitat>,
    pub underwater_habitats: bool,
    pub cove_detail: bool,
    /// the harbours' floating docks (eo-landmarks floating_docks.rs); `--no-floating-docks` leaves them out.
    pub floating_docks: bool,
    /// Citywide mapped SF lakes, lagoons, and reservoirs (`eo-landmarks::InlandWater`); `--no-citywide-lakes` turns them off.
    pub citywide_lakes: bool,
    pub black_point_intertidal: bool,
    pub black_point_rockweed: bool,
    pub cove_pile_contact: bool,
    pub surface_start: bool,
    /// `--quality` (default medium: the street look); expanded into `look` once
    /// every argument is read (quality.rs), and the bench's frame budget.
    pub quality: quality::Quality,
    pub frames: usize,
    pub warmup: usize,
    pub width: u32,
    pub height: u32,
    pub msaa: u32,
    /// wgpu's check of indirect draws' arguments (`--no-indirect-validation`; eo-render indirect_calls.rs).
    pub indirect_validation: bool,
    /// (`--split-finish`, off by default: one command buffer a frame, finished
    /// on the render thread) the bench's, play's and the window's frames cut
    /// into parts that worker threads finish (eo-render split_finish.rs). The
    /// same commands in the same order: it frees render-thread CPU but costs
    /// GPU time (wall +0.07 to +0.49 ms), so it stays opt-in.
    pub split_finish: bool,
    pub no_indirect_count: bool,
    /// Without MULTI_DRAW_INDIRECT_COUNT (Metal): the per-slot fallback instead of the count emulation.
    pub no_count_emulation: bool,
    /// `--bounded-draws` (opt-in; `--no-bounded-draws` wins wherever it stands):
    /// with the count emulation, the lists the culls count guards for drawn to
    /// a bound from those guards (eo-render bounds.rs, `GpuOptions::bounded_draws`).
    pub bounded_draws: bool,
    pub shader_lab: bool,
    pub lab_smoke: bool,
    pub vsync: bool,
    pub hdr: bool,
    pub(crate) window_hdr: display::WindowHdr,
    pub out_dir: Option<std::path::PathBuf>,
    pub label: Option<String>,
    pub capture: bool,
    /// Far plane, metres (default: the game camera's 4200 m).
    pub far: f32,
    /// Stress: draw every object this many times (1, 4, 16, ...).
    pub multiply: u32,
    /// Exit non-zero when a standard path's median frame exceeds the budget.
    pub check_budget: bool,
    /// Override of the 10 ms budget, only to prove the check fails (self-test).
    pub budget_ms: Option<f64>,
    /// Draw the Blender-built buildings' models (off: slice 1's footprints).
    pub models: bool,
    /// Coarse terrain past TERRAIN_LOD_DISTANCE_M (off: slice 1's full grid).
    pub terrain_lod: bool,
    /// Model cache directory (default native/cache).
    pub cache_dir: Option<std::path::PathBuf>,
    /// Do not read or write any cache: every model cooked from its GLB.
    pub no_cache: bool,
    pub no_pbr_maps_cache: bool,
    /// (`--no-street-world-cache`) Build the street world even when the cache
    /// holds it for these inputs, and write it again (`streets::WorldCache`).
    pub no_street_world_cache: bool,
    /// Read the shop lights' placement from the cache (`--no-shop-light-cache`: placed afresh, still
    /// written; eo-render shop_light_cache.rs).
    pub shop_light_cache: bool,
    /// (`--no-structures-cache`) Solve the structures and their street joins
    /// even when the cache holds them for these inputs, and write them again
    /// (eo-structures `cache`).
    pub no_structures_cache: bool,
    /// (`--no-lawn-blades-cache`) Extract the lawn blades' chunks from the
    /// static scene even when the cache holds them for it, and write them
    /// again (eo-render `lawn_blades::cache`).
    pub no_lawn_blades_cache: bool,
    pub stream_threads: usize,
    /// Models load only within this distance of the camera.
    pub stream_radius: f32,
    /// Bench only these segments (comma list).
    pub segments: Option<Vec<String>>,
    /// Slice 3: kit (archetype) buildings (off: slice 2's footprints for them).
    pub kit: bool,
    pub kit_threads: usize,
    /// One object per building, rung and material instead of per building and rung.
    pub kit_split_materials: bool,
    /// Bytes written to the GPU per frame at most (all streamed content).
    pub upload_budget: u64,
    /// Kit arena capacities: vertices, indices, objects.
    pub kit_vertices: u32,
    pub kit_indices: u32,
    pub kit_objects: u32,
    pub kit_radii: KitRadii,
    /// Frames of the `drive` path (it streams while it measures; may exceed 1024).
    pub drive_frames: usize,
    /// Slice 4: streets, sidewalks and grounded buildings (off: slice 3's ribbons and bases).
    pub streets: bool,
    /// clock hour (0..24) of the sun, sky and light rig; shadow quality.
    pub time_of_day: f64,
    pub look: eo_render::look::LookOptions,
    /// draw the simulated cars and people (and run the simulation); `--no-agents` turns it off.
    pub agents: bool,
    pub crowd_walls: bool,
    /// population multiplier (1 = 42 moving cars + People medium).
    pub agent_density: u32,
    pub bicycle: bool,
    pub vehicle_occupants: bool,
    pub vehicle_entry: bool,
    /// Apply the motion switch when launching. Registry probes also use the parser.
    pub people_motions: bool,
    /// (`--fleet-v4`; off in plain runs, on in the play look) the bodies public/assets/vehicles/fleet-v4
    /// holds draw from its files instead of fleet-v3's (eo-agents
    /// `CookOptions::fleet_v4`); `--no-fleet-v4`: fleet-v3's, as before.
    pub fleet_v4: bool,
    /// `--sf-patrol-sedan`: the patrol sedan from its new files (eo-agents `catalog::PATROL_SEDAN`).
    pub sf_patrol_sedan: bool,
    pub studio_cars: bool,
    /// (`--fleet-v5`; off in plain runs, on in the play look) the next road cars from their own files (eo-agents `catalog::FLEET_V5`).
    pub fleet_v5: bool,
    /// (`--walk-in-vehicles`; off in plain runs, on in the play look) F at a standing city bus opens its door; the player walks in and rides. Local play only.
    pub walk_in_vehicles: bool,
    /// `--sf-city-bus`: the city bus from its own files (eo-agents `catalog::CITY_BUS`).
    pub sf_city_bus: bool,
    /// (`--lounge` / `--no-lounge`; on by default) baked ground-lounging loops (`eo-agents`
    /// `CookOptions::lounge_motions`) and player lounging controls (`L`, `5..8`); `--no-lounge`
    /// restores the pre-lounge cook/cache key and upright visitor fallback.
    pub lounge_motions: bool,
    /// street props, trees and parked cars (`--no-props` turns them off).
    pub props: bool,
    /// the furniture kinds, ez-tree trees, overhead, wires and their shading (`--no-props2` etc.).
    pub props2: props::Props2Args,
    pub boat_interiors: bool,
    pub palm_leaflets: bool,
    /// occlusion / hitch: visibility culling and frame-hitch options.
    pub perf: PerfArgs,
    /// the bridges, shore edges, piers and open spaces (`--no-landmarks` turns them off).
    pub landmarks: bool,
    /// the waterfront, the landmark buildings, the park ground, the beach band and the bridges' lights
    /// (`--no-landmarks2` turns them all off, the A/B).
    pub landmarks2: bool,
    /// the grade-separated roads (`--structures`; `--tunnels` for the bores
    /// and portals): None (the default) builds none. A world switch: client
    /// and server must agree. Set by `quality::Switches::apply`.
    pub structures: Option<eo_structures::StructureOptions>,
    /// the facade clutter (`--facade-clutter [1|2]`, stage W3; eo-kit
    /// clutter.rs): fire escapes, awnings, signs, services and roof clutter on
    /// the kit buildings; 0 (the default) none. Set by `quality::Switches::apply`.
    pub facade_clutter: u8,
    /// high-detail modular kit geometry (`--kit-detail`, `--no-kit-detail`;
    /// eo-kit `typology::set_detail`): off on `low`/`medium` to keep the 10 ms
    /// triangle budget, on in `high`/`hyper`/`--play`. Set by `quality::Switches::apply`.
    pub kit_detail: bool,
    /// vertical concrete curb edges on paved sidewalks instead of sloped verge banks
    /// (`--urban-curb-edges`, `--no-urban-curb-edges`; eo-street `options::set_urban_curb_edges`):
    /// off on `low`/`medium` default, on in `high`/`hyper`/`--play-look`/`--play`.
    pub urban_curb_edges: bool,
    /// other players' ground contact is drawn (`--connect` without
    /// `--no-player-contact` or `--no-remote-bodies`; net.rs): its shader
    /// code is compiled in (`ShaderFeatures::player_contact`). False
    /// everywhere else.
    pub player_contact: bool,
    /// the landmarks' walkable decks, their lifts and the tower bands they open
    /// (`--no-landmark-access` builds the landmarks as before, with no decks).
    pub landmark_access: bool,
    /// the cars' detail (`--car-detail [1|2]`): the far slot a simplified body
    /// instead of three boxes (eo-agents `far_body`) and the nearest cars kept
    /// at full detail further out (eo-render `Tiers::with_car_detail`); 0 (the
    /// default) as before. Set by `quality::Switches::apply`.
    pub car_detail: u8,
    /// The play look's process-wide switches (`--play`, or `--play-look` on
    /// `--shots`, `--scene-cards`, `--clip`, `--bench`; play.rs
    /// `play_look_defaults`), applied before the world loads; None without
    /// them, the frame as before.
    pub play_globals: Option<play::PlayGlobals>,
    pub(crate) geometry: cluster_scene::Geometry,
    /// (`--npc-life`; off by default: no tier, `--play` or `--play-look` turns it on)
    /// persistent residents with routines, cars, stalls, social encounters and
    /// handheld props (eo-sim `life`; quality.rs `NpcLifeOptions`).
    pub npc: quality::NpcLifeOptions,
    /// (`--pigeons`; off by default: no tier, `--play` or `--play-look` turns it on) rock-pigeon
    /// flocks where rock pigeons live (eo-sim `fauna`, eo-app `fauna.rs`): they walk and peck,
    /// flush from the player on foot, perch and come back.
    pub pigeons: bool,
    /// (`--crows`; off by default: no tier, `--play` or `--play-look` turns it on) American crow
    /// family groups strictly in SF park, meadow, golf and woodland-edge turf near tall trees
    /// (eo-sim `fauna`, eo-app `fauna.rs::build_crow`): they forage on open grass, perch and roost
    /// high in tall tree crowns (`PERCH_TREE`), and fly patrols between trees and lawns.
    pub crows: bool,
    /// (on; `--no-animal-sounds` off) the dogs' and pigeons' sounds, played from
    /// their clips (eo-audio `animals`): paws, barks, breath, the Pee and Poop
    /// sounds; wings, coos. Only with the animals drawn (`--npc-life` dogs,
    /// `--pigeons`); without them the bank and the mix are as before.
    pub animal_sounds: bool,
    /// One private fitted adult attached to an existing walker at startup.
    pub metahuman_actor: Option<quality::ActorSource>,
    pub metahuman_fit: Option<quality::ActorSource>,
    pub metahuman_crowd: Option<quality::ActorSource>,
    /// (`--supermarket`; off by default: no tier, `--play` or `--play-look` turns it on) the
    /// walkable Bay Market at 182 2nd Street (supermarket.rs): its shell, fixtures and goods
    /// with UV0-mapped maps, its practicals, sliding doors and collision, the street props
    /// off its floor and doorway; with `--npc-life` the residents shop in it.
    pub supermarket: bool,
    /// (`--gas-station`; on in the play look) the hand-built
    /// fuel station on 19th Avenue (gas_station.rs): its canopy, pump islands, dispensers,
    /// shop, interior and price pylon in place of the two records' kit boxes, with its
    /// own collision.
    pub gas_station: bool,
    /// (`--aged-signs` / `--no-aged-signs`; on by default when `--gas-station` is active,
    /// strictly off otherwise) real-time directional coastal sign weathering shader pass
    /// (`eo_render::look` `SF_COASTAL_AGED_SIGNS`) for A/B visual and timing comparisons; the same switch
    /// drives the streetscape's weathered signage (`aged_signs()`, `SF_AGED_SIGNS`).
    pub aged_signs: bool,
    /// (`--site-driveways` / `--no-site-driveways`; on by default when `--gas-station` is active,
    /// strictly off otherwise) SF DPW commercial driveway curb cuts, concrete frontage transition
    /// and driveway-throat prop exclusions (`eo_street::set_site_driveways`) for A/B comparisons.
    pub site_driveways: bool,
    /// (`--audio-cues`; off by default: no tier, `--play` or `--play-look` turns it on)
    /// the procedural sound cues (eo-audio `synth`, `cues`): the residents' voices and
    /// car doors with `--npc-life`, the market's doors, checkout, trolleys and room
    /// tone with `--supermarket`; silent without either.
    pub audio_cues: bool,
    /// (game_lane.rs) The game lane's switches: `--latch-taps`, `--play-hud`, `--jump-assist`, `--tap-script N`.
    pub game: game_lane::GameSwitches,
    /// The critic-gated lighting switches (eo-ui light_switches.rs: `--sky-transport`,
    /// `--source-lighting`, `--night-sky`, ...): the tier's, the play look's or a Settings
    /// preset's from the table, the line's `--X` / `--no-X` over them (`quality::Switches`).
    /// Read through `light.effective()` (models.rs, quality.rs `settle_light`).
    pub light: eo_ui::light_switches::LightChoice,
}

impl Args {
    /// Enable or disable Golden Gate Park and all 26 companion `--park-*` layers
    /// (`--golden-gate-park-all` / `--no-golden-gate-park-all`).
    pub fn set_golden_gate_park_all(&mut self, on: bool) {
        for (_, layer) in self.park_layers_mut() {
            *layer = on;
        }
    }

    /// Golden Gate Park and its 27 layers, each by its `--no-` switch: the one
    /// list `--golden-gate-park-all` and the play look's defaults both set.
    pub fn park_layers_mut(&mut self) -> [(&'static str, &mut bool); 28] {
        [
            ("--no-golden-gate-park", &mut self.golden_gate_park),
            ("--no-park-materials", &mut self.park_materials),
            ("--no-park-trees", &mut self.park_trees),
            ("--no-park-canopy", &mut self.park_canopy),
            ("--no-park-crown-views", &mut self.park_crown_views),
            ("--no-park-ground-cover", &mut self.park_ground_cover),
            ("--no-park-habitat", &mut self.park_habitat),
            ("--no-park-margins", &mut self.park_margins),
            ("--no-park-aerial-ground", &mut self.park_aerial_ground),
            ("--no-park-polo-track", &mut self.park_polo_track),
            ("--no-park-cycle-alignment", &mut self.park_cycle_alignment),
            ("--no-park-cycle-grade", &mut self.park_cycle_grade),
            ("--no-park-cycle-verge", &mut self.park_cycle_verge),
            ("--no-park-upper-track", &mut self.park_upper_track),
            ("--no-park-upper-wear", &mut self.park_upper_wear),
            ("--no-park-verge-life", &mut self.park_verge_life),
            ("--no-park-turf-fibres", &mut self.park_turf_fibres),
            ("--no-park-polo-hedge", &mut self.park_polo_hedge),
            ("--no-park-conservatory", &mut self.park_conservatory),
            ("--no-park-flower-detail", &mut self.park_flower_detail),
            ("--no-park-bed-edges", &mut self.park_bed_edges),
            ("--no-park-bank-relief", &mut self.park_bank_relief),
            ("--no-park-bank-flowers", &mut self.park_bank_flowers),
            ("--no-park-birds", &mut self.park_birds),
            ("--no-park-trails", &mut self.park_trails),
            ("--no-park-lake-optics", &mut self.park_lake_optics),
            ("--no-park-widths", &mut self.park_widths),
            ("--no-park-aaa-assets", &mut self.park_aaa_assets),
        ]
    }

    #[cfg(test)]
    pub fn park_layer_flags(&self) -> [(&'static str, bool); 28] {
        self.clone().park_layers_mut().map(|(name, on)| (name, *on))
    }
}

/// occlusion / hitch: one `Args` field, so `play.rs` and `ui.rs` name it once.
#[derive(Clone, Debug)]
pub struct PerfArgs {
    /// GPU occlusion culling (two-phase hierarchical Z); `--no-occlusion` for A/B.
    pub occlusion: bool,
    /// `--occlusion-check`: the ground-truth visibility test on every bench path.
    pub occlusion_check: bool,
    /// How the streaming drive gets real time (`--pace realtime|60hz|all-60hz|none`).
    pub pace: Pace,
    /// Render thread above normal, streaming workers below (`--no-thread-priority` for A/B).
    pub thread_priority: bool,
    /// Worst frames per path kept with their breakdown in the bench JSON.
    pub worst_frames: usize,
    /// `--check-max`: exit 1 when any path's worst frame reaches the budget.
    pub check_max: bool,
    /// streamed bulk writes through the staging ring (`--no-upload-ring` for A/B).
    pub upload_ring: bool,
    /// the bench steers the driver's periodic submission spike into
    /// its wait for the GPU (`eo_render::pace`; `--no-submit-pacing` for A/B).
    pub submit_pacing: bool,
    /// the best-quality layer (kit near packs, full street tiles,
    /// Blender models) only for what is in view (`--no-view-detail` for A/B;
    /// `--view-margin-deg`, `--view-predict-s`, `--view-hold-s`).
    pub view_detail: eo_render::view_detail::ViewDetailConfig,
    /// a capture's or bench's settle pumps once a frame while it only waits on
    /// worker threads (bench.rs `settle_p`; `--no-settle-pace`: every millisecond, as before).
    pub settle_pace: bool,
    /// (`--one-cascade C`, the free camera's bench only; None: the usual rotation) every
    /// frame after the first refreshes sun cascade C alone, for every caster
    /// (eo-render look.rs `refresh_mask`). `bench::run` hands it to the renderer.
    pub one_cascade: Option<usize>,
}

/// the drive's camera moves at 60 km/h of wall time so the streamers
/// get real time. How its frames are paced:
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    /// (default) The camera is where the wall clock puts it; frames are
    /// rendered back to back, as an uncapped game loop renders. The GPU stays
    /// at its working clocks.
    Realtime,
    /// Each frame waits for its 1/60 s slot (before this change, the default).
    /// The GPU idles about three quarters of each frame and the driver drops
    /// it to a power-saving state (P3/P5: memory 810 MHz instead of 9751),
    /// so every pass measures several times slower.
    Hz60,
    /// Every path at 60 Hz (the experiment that shows the clock effect).
    All60,
    /// No pacing at all: the drive's camera advances one 1/60 s step a frame.
    None,
}

impl Default for PerfArgs {
    fn default() -> Self {
        Self {
            occlusion: true,
            occlusion_check: false,
            pace: Pace::Realtime,
            thread_priority: true,
            worst_frames: 12,
            check_max: false,
            upload_ring: true,
            submit_pacing: true,
            view_detail: eo_render::view_detail::ViewDetailConfig::on(),
            settle_pace: true,
            one_cascade: None,
        }
    }
}

fn apply_cove_look(args: &mut Args, raw: &[String]) {
    // The underwater environment's opt-in parts (`--pier-piles`, `--kelp-variety`,
    // `--fish-flight`, `--bed-ripples`): drawn where the habitats are.
    args.look.habitat_env = eo_render::ocean_life::env_from_args(raw);
    if args.underwater_habitats {
        args.look.ocean_life = true;
        args.look.ocean_reef = true;
        args.look.dive_detail = true;
        args.look.coastal_habitat = true;
        args.look.reef_materials = true;
        args.look.dive_daylight = true;
        args.look.reef_kelp = true;
        args.look.reef_canopy_light = true;
        args.look.reef_rocks = true;
        args.cove_detail = true;
        args.look.cove_detail = true;
        args.look.cove_canopy = true;
        args.look.cove_sediment = true;
        args.look.cove_daylight = true;
        args.cove_pile_contact = true;
        args.black_point_intertidal = true;
        args.black_point_rockweed = true;
        args.look.water_optics = true;
        args.look.dive_exposure = true;
        args.look.sky.cove_cumulus = args.look.sky.clouds;
    } else if args.cove_detail {
        args.cove_pile_contact = true;
        args.look.cove_detail = true;
        args.look.water_optics = true;
        args.look.dive_exposure = true;
        args.look.sky.cove_cumulus = args.look.sky.clouds;
    }
}

// Apply after the tier and play defaults so the opt-in works for a plain
// capture too. The parent turf switch still disables the whole lawn pass.
fn apply_natural_grass(args: &mut Args, raw: &[String]) {
    args.look.tree_shadow_detail = args.props2.tree_shadow_detail;
    if args.look.natural_grass {
        if raw.iter().any(|s| s == "--no-turf" || s == "--no-foliage-light") {
            args.look.natural_grass = false;
        } else {
            args.look.nature |= eo_render::look::NATURE_TURF;
        }
    }
    if args.look.clump_sward {
        if raw.iter().any(|s| s == "--no-turf" || s == "--no-foliage-light") {
            args.look.clump_sward = false;
        } else {
            args.look.nature |= eo_render::look::NATURE_TURF;
        }
    }
}

fn configure_survey_foliage(a: &Args) -> Result<()> {
    // (`--tree-impostors`) read by the far trees' list and the renderer from here on
    eo_render::tree_impostors::set_enabled(a.props2.tree_impostors);
    eo_render::tree_impostors::set_shadows(a.props2.tree_impostor_shadow);
    eo_render::tree_impostors::set_full_far(a.props2.full_far_crowns);
    eo_render::tree_impostors::set_by_size(a.props2.tree_screen_size);
    eo_render::tree_impostors::plant_pictures::set_enabled(a.props && a.props2.tree_impostors && a.props2.plant_pictures);
    eo_render::tree_impostors::park_pictures::set_enabled(a.props && a.props2.eztree && a.props2.tree_impostors && a.props2.park_tree_pictures);
    eo_render::props::set_tree_shadow_detail(a.props2.tree_shadow_detail);
    eo_props::crown_light::set_enabled(a.props && a.props2.eztree && a.props2.leaf_light);
    eo_render::props_yards::set_room_light(a.props && a.props2.prop_room_light);
    eo_render::props_leaf_glint::set_leaf_glint(a.props && a.props2.leaf_glint);
    let surveyed = a.props && a.props2.eztree;
    let far = surveyed && a.props2.tree_impostors && a.props2.photoreal_impostors;
    eo_props::survey_models::set_natural_leaves(a.props && a.props2.natural_leaves);
    eo_props::survey_models::configure(surveyed && a.props2.photoreal_trees, far);
    eo_props::survey_models::collection::set_street_pack(
        surveyed && a.props2.photoreal_trees && a.props2.natural_leaves && a.props2.street_tree_pack,
    )?;
    eo_props::survey_models::set_leaf_geometry(a.props && a.props2.leaf_geometry_enabled());
    eo_props::survey_models::set_botanical_box(a.props && a.props2.botanical_box);
    eo_props::survey_models::set_box_growth(a.props && a.props2.box_growth);
    // (`--leaf-shapes`) the close blade polygons draw their kind's leaves (with `--leaf-geometry`)
    eo_props::survey_models::leaf_shapes::set(a.props && a.props2.leaf_shapes);
    // (`--leaf-relief`) the drawn leaves' relief, gloss by kind and difference from leaf to leaf
    eo_props::survey_models::leaf_relief::set(a.props && a.props2.leaf_relief);
    // (`--tree-forms`, `--measured-leaves`, `--full-crowns`, `--species-bark`) each species' own
    // size and shapes, leaf area, branching and stem
    eo_props::survey_models::forms::set(a.props && a.props2.tree_forms);
    eo_props::survey_models::leaf_shapes::set_measured(a.props && a.props2.measured_leaves);
    eo_props::survey_models::leaf_shapes::set_full(a.props && a.props2.full_crowns);
    eo_props::survey_models::stem::set_species_bark(a.props && a.props2.species_bark);
    if eo_props::survey_models::survey_required() {
        eo_props::survey_models::vacant_ids()?;
    }
    eo_render::impostor_bake::set_photoreal(far);
    eo_render::impostor_bake::set_geometry_impostors(far && a.props2.leaf_geometry_enabled() && a.props2.geometry_impostors);
    eo_render::impostor_bake::set_plane_crowns(far && a.props2.plane_crowns);
    Ok(())
}

fn parse_args() -> Result<Args> {
    let mut raw = std::env::args().skip(1).collect();
    play::apply_population_default(&mut raw);
    parse_args_from(&raw)
}

// The play and capture entry points share the opt-in road and bridge switches.
const ROAD_REVIEW_SWITCHES: &[&str] = &[
    "--golden-gate-finish", "--no-golden-gate-finish",
    "--golden-gate-surfaces", "--no-golden-gate-surfaces",
    "--golden-gate-net", "--no-golden-gate-net",
    "--golden-gate-floorbeams", "--no-golden-gate-floorbeams",
    "--golden-gate-pylons", "--no-golden-gate-pylons",
    "--distant-bridge-decks", "--no-distant-bridge-decks",
    "--bridge-deck-markings", "--no-bridge-deck-markings",
    "--bay-bridge-pavement", "--no-bay-bridge-pavement",
    "--yerba-buena-lighting", "--no-yerba-buena-lighting",
    "--east-span-lighting", "--no-east-span-lighting",
    "--east-span-pavement", "--no-east-span-pavement",
    "--yerba-buena-vault-finish", "--no-yerba-buena-vault-finish",
    "--tunnel-mouth-lighting", "--no-tunnel-mouth-lighting",
    "--no-tunnel-curb-alignment",
    "--stockton-side-lighting", "--no-stockton-side-lighting",
    "--golden-gate-pylon-silhouette", "--no-golden-gate-pylon-silhouette",
    "--golden-gate-pavement", "--no-golden-gate-pavement",
    "--bridge-wire-joints", "--no-bridge-wire-joints",
    "--tunnel-portal-exposure", "--no-tunnel-portal-exposure",
    "--physical-portal-sky", "--no-physical-portal-sky",
    "--dome-cladding", "--no-dome-cladding",
    "--civic-entrance", "--no-civic-entrance",
    "--coit-openings", "--no-coit-openings",
    "--tunnel-lamps", "--no-tunnel-lamps", "--tunnel-portal-sky", "--no-tunnel-portal-sky",
    "--no-tunnel-relief-cuts", "--no-tunnel-plant-clearance",
    "--tunnel-rock-clearance", "--no-tunnel-rock-clearance",
    "--yerba-buena-section", "--no-yerba-buena-section",
    "--presidio-tunnel-finish", "--no-presidio-tunnel-finish",
    "--golden-gate-wheel-wear", "--no-golden-gate-wheel-wear",
    "--bay-center-anchorage-opening", "--no-bay-center-anchorage-opening",
    "--bay-linear-lenses", "--no-bay-linear-lenses",
    "--bay-lower-lighting", "--no-bay-lower-lighting",
    "--bay-upper-lamp-alignment", "--no-bay-upper-lamp-alignment",
    "--distant-road-surfaces", "--no-distant-road-surfaces",
    "--east-span-optics", "--no-east-span-optics",
    "--east-span-shoulders", "--no-east-span-shoulders",
    "--golden-gate-deck-seals", "--no-golden-gate-deck-seals",
    "--golden-gate-distant-lamps", "--no-golden-gate-distant-lamps",
    "--golden-gate-exposed-aggregate", "--no-golden-gate-exposed-aggregate",
    "--golden-gate-lamp-arms", "--no-golden-gate-lamp-arms",
    "--golden-gate-lamp-housings", "--no-golden-gate-lamp-housings",
    "--golden-gate-lens-angles", "--no-golden-gate-lens-angles",
    "--golden-gate-lens-light", "--no-golden-gate-lens-light",
    "--golden-gate-road-landings", "--no-golden-gate-road-landings",
    "--golden-gate-safety-railing", "--no-golden-gate-safety-railing",
    "--golden-gate-toll-canopy", "--no-golden-gate-toll-canopy",
    "--golden-gate-toll-cushions", "--no-golden-gate-toll-cushions",
    "--golden-gate-toll-lanes", "--no-golden-gate-toll-lanes",
    "--highway-rock-clearance", "--no-highway-rock-clearance",
    "--joined-road-decks", "--no-joined-road-decks",
    "--shared-ramp-joints", "--no-shared-ramp-joints",
    "--stacked-portal-cover", "--no-stacked-portal-cover",
    "--structure-edge-lines", "--no-structure-edge-lines",
];

// Read directly by RoomFixes and weathering before the first upload.
const SURFACE_OVERRIDES: &[&str] = &[
    "--area-paint", "--no-area-paint", "--no-room-frames", "--no-room-dim",
    "--no-room-blind-runs", "--no-room-lit-runs", "--no-pane-transmittance",
    "--room-atlas", "--no-room-atlas",
];

/// `parse_args_from` for the switch census (switch_census.rs): Ok when the parser takes `raw`.
pub(crate) fn census_parse_main(raw: &[String]) -> Result<()> {
    parse_args_from(raw).map(|_| ())
}

/// `parse_args` over the given arguments (the program name left out).
fn parse_args_from(raw: &[String]) -> Result<Args> {
    let mut a = Args {
        lighting_launch: Default::default(),
        game: Default::default(),
        interior_lighting: true,
        house_finishes: false,
        house_patina: false,
        house_furniture: false,
        house_photo: false,
        house_photo_lod: false,
        house_blender_bedroom: false,
        house_mission_roof: false,
        house_dining_light: false,
        house_downstairs_light: false,
        house_table_light: false,
        house_oak_finish: false,
        house_oak_joinery: false,
        house_floor_reflections: false,
        house_fitted_dining: false,
        house_fitted_finishes: false,
        house_kitchen_light: false,
        house_window_linen: false,
        house_street_garden: false,
        house_front_daylight: false,
        house_wall_daylight: false,
        house_window_optics: false,
        house_joinery_light: false,
        house_porch_lamp: false,
        house_fired_stoop: false,
        house_site_camera: false,
        house_dining_meter: false,
        house_glazing: true,
        beaver_house: false,
        golden_gate_park: false,
        capture_park: false,
        park_materials: false,
        park_trees: false,
        park_canopy: false,
        park_crown_views: false,
        park_ground_cover: false,
        park_habitat: false,
        park_margins: false,
        park_aerial_ground: false,
        park_polo_track: false,
        park_cycle_alignment: false,
        park_cycle_grade: false,
        park_cycle_verge: false,
        park_upper_track: false,
        park_upper_wear: false,
        park_verge_life: false,
        park_turf_fibres: false,
        park_polo_hedge: false,
        park_conservatory: false,
        park_flower_detail: false,
        park_bed_edges: false,
        park_bank_relief: false,
        park_bank_flowers: false,
        park_birds: false,
        water_life: false,
        beach_life: false,
        park_trails: false,
        park_lake_optics: false,
        park_widths: false,
        park_aaa_assets: false,
        bench: false,
        start_underwater: false,
        dive_site: None,
        underwater_habitats: false,
        cove_detail: false,
        floating_docks: true,
        citywide_lakes: true,
        black_point_intertidal: false,
        black_point_rockweed: false,
        cove_pile_contact: false,
        surface_start: false,
        quality: Default::default(),
        frames: 720,
        warmup: 60,
        width: 1920,
        height: 1080,
        msaa: 1,
        indirect_validation: true,
        split_finish: false,
        no_indirect_count: false,
        no_count_emulation: false,
        bounded_draws: false,
        shader_lab: false,
        lab_smoke: false,
        vsync: true,
        hdr: false,
        window_hdr: Default::default(),
        out_dir: None,
        label: None,
        capture: false,
        far: eo_render::camera::GAME_FAR_M,
        multiply: 1,
        check_budget: false,
        budget_ms: None,
        models: true,
        terrain_lod: true,
        cache_dir: None,
        no_cache: false,
        no_pbr_maps_cache: false,
        no_street_world_cache: false,
        shop_light_cache: true,
        no_structures_cache: false,
        no_lawn_blades_cache: false,
        stream_threads: 6,
        stream_radius: f32::INFINITY,
        segments: None,
        kit: true,
        kit_threads: 6,
        kit_split_materials: false,
        upload_budget: 4 << 20,
        kit_vertices: 16_000_000,
        kit_indices: 26_000_000,
        kit_objects: 32_768,
        kit_radii: KitRadii::default(),
        drive_frames: 3600,
        streets: true,
        time_of_day: eo_render::look::DEFAULT_HOUR,
        look: Default::default(),
        agents: true, // agents
        crowd_walls: false,
        agent_density: 1,
        bicycle: false,
        vehicle_occupants: false,
        vehicle_entry: false,
        people_motions: true,
        sf_patrol_sedan: false,
        fleet_v4: false, // `--fleet-v4`
        studio_cars: false,
        fleet_v5: false,
        walk_in_vehicles: false,
        sf_city_bus: false,
        lounge_motions: true, // `--no-lounge` turns off
        props: true, // props
        palm_leaflets: false,
        boat_interiors: raw.iter().any(|s| s == "--boat-interiors")
            && !raw.iter().any(|s| s == "--no-boat-interiors"),
        props2: Default::default(),
        perf: Default::default(), // occlusion / hitch
        landmarks: true,          // landmarks
        landmarks2: true,
        structures: None, // `--structures` (quality::Switches)
        facade_clutter: 0, // `--facade-clutter` (quality::Switches)
        kit_detail: false, // `--kit-detail` (quality::Switches)
        urban_curb_edges: false, // `--urban-curb-edges` (quality::Switches)
        player_contact: false, // set by net.rs (`--connect`)
        landmark_access: true,
        car_detail: 0, // `--car-detail` (quality::Switches)
        play_globals: None, // `--play-look`, below
        geometry: cluster_scene::Geometry::from_args(raw, false),
        npc: quality::NpcLifeOptions::OFF, // `--npc-life`, `--npc-hero`
        pigeons: false, // `--pigeons`
        crows: false, // `--crows`
        animal_sounds: true, // `--no-animal-sounds`
        metahuman_actor: None,
        metahuman_fit: None,
        metahuman_crowd: None,
        supermarket: false, // `--supermarket`
        gas_station: false, // `--gas-station`
        aged_signs: true, // `--aged-signs` / `--no-aged-signs` (gated on `--gas-station`)
        site_driveways: true, // `--site-driveways` / `--no-site-driveways` (gated on `--gas-station`)
        audio_cues: false, // `--audio-cues`
        light: Default::default(), // the critic-gated lighting switches (quality::Switches)
    };
    let mut tier = quality::Switches::default(); // `--quality` and the lighting switches, applied after the loop
    // `--play-look`: the frame `--play` draws (its tier first, so any switch on the line overrides it).
    let play_look = raw.iter().any(|s| s == "--play-look");
    if play_look {
        play::play_tier(&mut tier)?;
    }
    // `--scene-cards` renders at 2560 x 1440 unless a size is given.
    let (mut sized, mut scene_cards) = (false, false);
    let mut screen_gi = None::<bool>;
    let mut npc_fade: Option<bool> = None;
    let mut it = raw.iter();
    while let Some(s) = it.next() {
        if let Some(n) = house_plans_switch(s, it.as_slice().first().map(String::as_str)) {
            it.by_ref().take(n).for_each(drop); // the plan id, if one was given
            continue;
        }
        if let Some(n) = tier.take(s, it.as_slice().first().map(String::as_str))? {
            it.by_ref().take(n).for_each(drop); // the value it took, if any
            continue;
        }
        if let Some(n) = devlog::consume_cli_flag(s, it.as_slice().first().map(String::as_str)) {
            it.by_ref().take(n).for_each(drop);
            continue;
        }
        if let Some(n) = perf_log::consume_cli_flag(s, it.as_slice().first().map(String::as_str)) {
            it.by_ref().take(n).for_each(drop);
            continue;
        }
        if let Some(n) = a.game.take(s, it.as_slice().first().map(String::as_str))? {
            it.by_ref().take(n).for_each(drop); // (game_lane.rs) the game lane's switches
            continue;
        }
        let mut val = || it.next().cloned().ok_or_else(|| anyhow::anyhow!("{s} needs a value"));
        match s.as_str() {
            "--bench" => a.bench = true,
            "--frames" => a.frames = val()?.parse()?,
            "--warmup" => a.warmup = val()?.parse()?,
            "--width" => {
                a.width = val()?.parse()?;
                sized = true;
            }
            "--height" => {
                a.height = val()?.parse()?;
                sized = true;
            }
            // offscreen shots and the visual-gate scene cards (bench/shots.rs reads the values).
            "--shots" | "--clip" => {
                val()?;
                a.bench = true;
            }
            "--scene-cards" => {
                a.bench = true;
                scene_cards = true;
            }
            "--shots-only" | "--card8-fps" | "--card8-seconds" | "--card8-speed" | "--settle-timeout" => {
                val()?;
            }
            // the scale check card (bench/scale_card.rs reads the values; it wins over `--scene-cards`).
            "--scale-card" => a.bench = true,
            "--scale-card-at" | "--scale-card-tolerance" | "--scale-card-pin" | "--scale-card-match" => {
                val()?;
            }
            "--msaa" => a.msaa = val()?.parse()?,
            // (the vegetation programme) the leaf pipeline's debug path: 1-5 (props.rs `VegSwitches`)
            "--leaf-diag" => a.props2.veg.leaf_diag = props::VegSwitches::parse_leaf_diag(&val()?)?,
            "--indirect-validation" | "--no-indirect-validation" => a.indirect_validation = s == "--indirect-validation",
            "--split-finish" | "--no-split-finish" => a.split_finish = s == "--split-finish",
            // (`--no-steer-slew`: the raw rack angle) the player car's front wheels at a road wheel's pace (agents.rs `steer_follow`)
            "--steer-slew" | "--no-steer-slew" => crate::agents::STEER_SLEW.store(s == "--steer-slew", std::sync::atomic::Ordering::Relaxed),
            // (`--no-motion-interp`: the newest whole step, as before) the movers at the display time (agents.rs `AGENT_INTERP`, `PLAYER_INTERP`)
            "--motion-interp" | "--no-motion-interp" | "--agent-interp" | "--no-agent-interp" | "--player-interp" | "--no-player-interp" => crate::agents::set_motion_interp(s),
            "--no-indirect-count" => a.no_indirect_count = true,
            "--no-count-emulation" => a.no_count_emulation = true,
            // the agents' draw shader with Metal's fast math, as before (eo-render agents.rs DRAW_MODULE_LABEL)
            "--no-agents-relaxed-math" => eo_render::agents::set_relaxed_math(false),
            // (start-up only, the same aprons) the driveway aprons fitted one drive at a time, each
            // building its receiving road's paving again, as before (eo-street `set_grouped_fit`)
            "--no-driveway-groups" | "--driveway-groups" => eo_street::set_grouped_fit(s == "--driveway-groups"),
            // (start-up only, the same tiles) the street world's tile caches at the play budgets from the
            // structures' hand-over, each load sweep building its tiles again, as before (startup.rs `hold_street_tiles`)
            "--no-load-tile-hold" | "--load-tile-hold" => startup::set_tile_hold(s == "--load-tile-hold"),
            // (start-up only, the same masks) the lawn's hardscape masks rasterized on one thread, as before
            "--no-lawn-mask-threads" | "--lawn-mask-threads" => eo_render::lawn_blades::set_lawn_mask_threads(s == "--lawn-mask-threads"),
            // (start-up only, the same pipelines) the renderer's pipelines built one at a time where they
            // are made, each waiting for Metal's compiler, as before (eo-render pipeline_threads.rs)
            "--no-pipeline-threads" | "--pipeline-threads" => eo_render::pipeline_threads::set_pipeline_threads(s == "--pipeline-threads"),
            // the kerbside parking stacks as the JS drew them: a coloured band over grey rules (eo-props overhead `set_sign_legends`)
            "--no-sign-legends" | "--sign-legends" => eo_props::overhead::set_sign_legends(s == "--sign-legends"),
            // the sign legends' type squeezed to the FHWA series widths as before, uprights thin (eo-props sign_art `set_even_strokes`)
            "--no-even-sign-strokes" | "--even-sign-strokes" => eo_props::sign_atlas::art::set_even_strokes(s == "--even-sign-strokes"),
            "--bounded-draws" => a.bounded_draws = true,
            "--no-bounded-draws" => {} // read after the loop: it wins over `--bounded-draws`
            "--shader-lab" | "--no-shader-lab" => a.shader_lab = s == "--shader-lab",
            "--pavement-distress" | "--no-pavement-distress" | "--sf-street-profiles" | "--no-sf-street-profiles" => {}
            "--lab-smoke" | "--no-lab-smoke" => a.lab_smoke = s == "--lab-smoke",
            "--no-vsync" => a.vsync = false,
            "--hdr" => a.hdr = true,
            "--no-hdr" => a.hdr = false,
            "--out" => a.out_dir = Some(val()?.into()),
            "--label" => a.label = Some(val()?),
            "--capture" => a.capture = true,
            "--far" => a.far = val()?.parse()?,
            "--multiply" => a.multiply = val()?.parse::<u32>()?.max(1),
            "--check-budget" => a.check_budget = true,
            "--budget-ms" => {
                let ms: f64 = val()?.parse()?;
                anyhow::ensure!(ms.is_finite() && ms > 0., "--budget-ms requires a finite positive duration");
                a.budget_ms = Some(ms);
            }
            "--capture-golden-gate-park" => { a.capture_park = true; a.bench = true; }
            "--golden-gate-park-all" => a.set_golden_gate_park_all(true),
            "--no-golden-gate-park-all" => a.set_golden_gate_park_all(false),
            "--golden-gate-park" => a.golden_gate_park = true,
            "--no-golden-gate-park" => a.golden_gate_park = false,
            "--park-widths" => a.park_widths = true,
            "--no-park-widths" => a.park_widths = false,
            "--park-aaa-assets" => a.park_aaa_assets = true,
            "--no-park-aaa-assets" => a.park_aaa_assets = false,
            "--park-lake-optics" => a.park_lake_optics = true,
            "--no-park-lake-optics" => a.park_lake_optics = false,
            "--park-trails" => a.park_trails = true,
            "--no-park-trails" => a.park_trails = false,
            "--park-bank-flowers" => a.park_bank_flowers = true,
            "--no-park-bank-flowers" => a.park_bank_flowers = false,
            "--park-bank-relief" => a.park_bank_relief = true,
            "--no-park-bank-relief" => a.park_bank_relief = false,
            "--park-bed-edges" => a.park_bed_edges = true,
            "--no-park-bed-edges" => a.park_bed_edges = false,
            "--park-flower-detail" => a.park_flower_detail = true,
            "--no-park-flower-detail" => a.park_flower_detail = false,
            "--park-birds" => a.park_birds = true,
            "--no-park-birds" => a.park_birds = false,
            "--park-conservatory" => a.park_conservatory = true,
            "--no-park-conservatory" => a.park_conservatory = false,
            "--park-margins" => a.park_margins = true,
            "--no-park-margins" => a.park_margins = false,
            "--park-aerial-ground" => a.park_aerial_ground = true,
            "--no-park-aerial-ground" => a.park_aerial_ground = false,
            "--park-polo-track" => a.park_polo_track = true,
            "--park-cycle-alignment" => a.park_cycle_alignment = true,
            "--park-cycle-grade" => a.park_cycle_grade = true,
            "--no-park-cycle-grade" => a.park_cycle_grade = false,
            "--no-park-cycle-alignment" => a.park_cycle_alignment = false,
            "--no-park-polo-track" => a.park_polo_track = false,
            "--park-cycle-verge" => a.park_cycle_verge = true,
            "--park-upper-track" => a.park_upper_track = true,
            "--park-verge-life" => a.park_verge_life = true,
            "--park-turf-fibres" => a.park_turf_fibres = true,
            "--no-park-verge-life" => a.park_verge_life = false,
            "--no-park-turf-fibres" => a.park_turf_fibres = false,
            "--park-upper-wear" => a.park_upper_wear = true,
            "--park-polo-hedge" => a.park_polo_hedge = true,
            "--no-park-polo-hedge" => a.park_polo_hedge = false,
            "--no-park-cycle-verge" => a.park_cycle_verge = false,
            "--no-park-upper-track" => a.park_upper_track = false,
            "--no-park-upper-wear" => a.park_upper_wear = false,
            "--park-habitat" => a.park_habitat = true,
            "--no-park-habitat" => a.park_habitat = false,
            "--park-ground-cover" => a.park_ground_cover = true,
            "--no-park-ground-cover" => a.park_ground_cover = false,
            "--park-crown-views" => a.park_crown_views = true,
            "--no-park-crown-views" => a.park_crown_views = false,
            "--park-canopy" => a.park_canopy = true,
            "--no-park-canopy" => a.park_canopy = false,
            "--park-trees" => a.park_trees = true,
            "--no-park-trees" => a.park_trees = false,
            "--park-materials" => a.park_materials = true,
            "--no-park-materials" => a.park_materials = false,
            "--beaver-house" => {
                a.beaver_house = true;
                if let Some(level) = it.as_slice().first().map(String::as_str) {
                    match level {
                        "basic" => {
                            it.next();
                        }
                        "furnished" => {
                            it.next();
                            a.house_finishes = true;
                            a.house_patina = true;
                            a.house_furniture = true;
                        }
                        "photo" => {
                            it.next();
                            a.house_finishes = true;
                            a.house_patina = true;
                            a.house_furniture = true;
                            a.house_photo = true;
                        }
                        "fitted" => {
                            it.next();
                            a.house_finishes = true;
                            a.house_patina = true;
                            a.house_furniture = true;
                            a.house_photo = true;
                            a.house_fitted_dining = true;
                            a.house_fitted_finishes = true;
                        }
                        _ => {}
                    }
                }
            }
            "--no-interior-lighting" => a.interior_lighting = false,
            "--house-finishes" => a.house_finishes = true,
            "--house-patina" => { a.house_finishes = true; a.house_patina = true; }
            "--no-house-patina" => { a.house_patina = false; a.house_furniture = false; a.house_photo = false; }
            "--house-furniture" => { a.beaver_house = true; a.house_finishes = true; a.house_patina = true; a.house_furniture = true; }
            "--no-house-furniture" => { a.house_furniture = false; a.house_photo = false; }
            "--house-photo" => { a.beaver_house = true; a.house_finishes = true; a.house_patina = true; a.house_furniture = true; a.house_photo = true; }
            "--no-house-photo" => a.house_photo = false,
            "--house-blender-bedroom" | "--house-mission-roof" | "--house-dining-light" | "--house-downstairs-light" | "--house-table-light" | "--house-oak-finish" | "--house-oak-joinery" | "--house-floor-reflections" | "--house-dining-meter" | "--house-fitted-dining" | "--house-fitted-finishes" | "--house-kitchen-light" | "--house-window-linen" | "--house-street-garden" | "--house-front-daylight" | "--house-wall-daylight" | "--house-site-camera" | "--house-window-optics" | "--house-joinery-light" | "--house-porch-lamp" | "--house-fired-stoop" => {
                a.beaver_house = true;
                a.house_finishes = true;
                a.house_patina = true;
                a.house_furniture = true;
                a.house_photo = true;
                match s.as_str() {
                    "--house-dining-light" => a.house_dining_light = true,
                    "--house-downstairs-light" => a.house_downstairs_light = true,
                    "--house-table-light" => a.house_table_light = true,
                    "--house-street-garden" => a.house_street_garden = true,
                    "--house-site-camera" => a.house_site_camera = true,
                    "--house-porch-lamp" => a.house_porch_lamp = true,
                    "--house-fired-stoop" => a.house_fired_stoop = true,
                    "--house-joinery-light" => a.house_joinery_light = true,
                    "--house-window-optics" => a.house_window_optics = true,
                    "--house-wall-daylight" => a.house_wall_daylight = true,
                    "--house-front-daylight" => { a.house_street_garden = true; a.house_front_daylight = true; }
                    "--house-window-linen" => { a.house_fitted_dining = true; a.house_window_linen = true; }
                    "--house-kitchen-light" => { a.house_fitted_dining = true; a.house_kitchen_light = true; }
                    "--house-fitted-finishes" => { a.house_fitted_dining = true; a.house_fitted_finishes = true; }
                    "--house-fitted-dining" => a.house_fitted_dining = true,
                    "--house-oak-finish" => a.house_oak_finish = true,
                    "--house-dining-meter" => a.house_dining_meter = true,
                    "--house-floor-reflections" => a.house_floor_reflections = true,
                    "--house-oak-joinery" => a.house_oak_joinery = true,
                    "--house-mission-roof" => a.house_mission_roof = true,
                    _ => a.house_blender_bedroom = true,
                }
            }
            "--no-house-dining-light" => a.house_dining_light = false,
            "--no-house-downstairs-light" => a.house_downstairs_light = false,
            "--no-house-table-light" => a.house_table_light = false,
            "--no-house-fitted-finishes" => a.house_fitted_finishes = false,
            "--no-house-street-garden" => a.house_street_garden = false,
            "--no-house-site-camera" => a.house_site_camera = false,
            "--no-house-porch-lamp" => a.house_porch_lamp = false,
            "--no-house-fired-stoop" => a.house_fired_stoop = false,
            "--no-house-joinery-light" => a.house_joinery_light = false,
            "--no-house-window-optics" => a.house_window_optics = false,
            "--no-house-wall-daylight" => a.house_wall_daylight = false,
            "--no-house-front-daylight" => a.house_front_daylight = false,
            "--no-house-window-linen" => a.house_window_linen = false,
            "--no-house-kitchen-light" => a.house_kitchen_light = false,
            "--no-house-fitted-dining" => a.house_fitted_dining = false,
            "--no-house-oak-finish" => a.house_oak_finish = false,
            "--no-house-dining-meter" => a.house_dining_meter = false,
            "--no-house-floor-reflections" => a.house_floor_reflections = false,
            "--no-house-oak-joinery" => a.house_oak_joinery = false,
            "--no-house-mission-roof" => a.house_mission_roof = false,
            "--no-house-blender-bedroom" => a.house_blender_bedroom = false,
            "--house-photo-lod" => a.house_photo_lod = true,
            "--no-house-photo-lod" => a.house_photo_lod = false,
            "--no-house-glazing" => a.house_glazing = false,
            "--no-house-finishes" => a.house_finishes = false,
            "--no-beaver-house" => {
                a.beaver_house = false;
                a.house_finishes = false;
                a.house_patina = false;
                a.house_furniture = false;
                a.house_photo = false;
                a.house_fitted_dining = false;
                a.house_fitted_finishes = false;
            }
            "--no-models" => a.models = false,
            "--no-terrain-lod" => a.terrain_lod = false,
            "--no-kit" => a.kit = false,
            "--no-pavement-repairs" => {}, // applied before the game or capture constructs its street world
            "--gutter-pan" | "--no-gutter-pan" => {}, // applied before the game or capture constructs its street world (eo-street `set_gutter_pan`)
            "--no-osm-way-tags" => {}, // applied before the city's roads and streets load (eo-data `way_traffic`)
            "--no-surveyed-junction" => {}, // read by StreetOptions::load
            "--no-streets" => a.streets = false,
            "--cache" => a.cache_dir = Some(val()?.into()),
            "--no-cache" => a.no_cache = true,
            "--no-pbr-maps-cache" => a.no_pbr_maps_cache = true,
            "--pbr-maps-cache" => a.no_pbr_maps_cache = false,
            "--no-street-world-cache" => a.no_street_world_cache = true,
            "--no-shop-light-cache" => a.shop_light_cache = false,
            "--no-structures-cache" => a.no_structures_cache = true,
            "--no-lawn-blades-cache" => a.no_lawn_blades_cache = true,
            "--stream-threads" => a.stream_threads = val()?.parse::<usize>()?.max(1),
            "--stream-radius" => a.stream_radius = val()?.parse()?,
            "--kit-threads" => a.kit_threads = val()?.parse::<usize>()?.max(1),
            "--kit-split-materials" => {
                a.kit_split_materials = true;
                a.kit_objects = a.kit_objects.max(524_288);
            }
            "--upload-budget-mb" => a.upload_budget = (val()?.parse::<f64>()? * 1048576.0) as u64,
            "--kit-arena-vertices" => a.kit_vertices = val()?.parse()?,
            "--kit-arena-indices" => a.kit_indices = val()?.parse()?,
            "--kit-arena-objects" => a.kit_objects = val()?.parse()?,
            "--kit-near-load" => a.kit_radii.near_load = val()?.parse()?,
            "--kit-mid-load" => {
                a.kit_radii.mid_load = val()?.parse()?;
                a.kit_radii.mid_drop = a.kit_radii.mid_load + 80.0;
            }
            "--drive-frames" => a.drive_frames = val()?.parse()?,
            // look
            "--time-of-day" => a.time_of_day = val()?.parse()?,
            "--shadow-map" => a.look.shadow_map = val()?.parse::<u32>()?.clamp(256, 8192),
            "--blender-camera" => a.look.blender_camera = true,
            "--no-blender-camera" => a.look.blender_camera = false,
            "--no-shadows" => a.look.shadows = false,
            "--stable-car-shadows" | "--no-stable-car-shadows" => a.look.stable_car_shadows = s == "--stable-car-shadows",
            "--virtual-shadow-maps" | "--no-virtual-shadow-maps" => a.look.virtual_shadow_maps = s == "--virtual-shadow-maps",
            "--vsm-compact-receivers" | "--no-vsm-compact-receivers" => a.look.vsm_compact_receivers = s == "--vsm-compact-receivers",
            "--wheel-finish" | "--no-wheel-finish" => a.look.wheel_finish = s == "--wheel-finish",
            "--rotor-pbr" | "--no-rotor-pbr" => a.look.rotor_pbr = s == "--rotor-pbr",
            "--caliper-pbr" | "--no-caliper-pbr" => a.look.caliper_pbr = s == "--caliper-pbr",
            "--rail-lighting" | "--no-rail-lighting" => a.look.rail_lighting = s == "--rail-lighting",
            "--rail-finish" | "--no-rail-finish" => a.look.rail_finish = s == "--rail-finish",
            "--liquid-physics" | "--no-liquid-physics" => a.look.liquid_physics = s == "--liquid-physics",
            "--liquid-micro" | "--no-liquid-micro" => a.look.liquid_micro = s == "--liquid-micro",
            "--no-ao" => a.look.ao = false, // no occlusion + bounce pass
            "--no-atlas2" => a.look.facade &= !eo_render::facade::RUN_ATLAS2, // facade
            "--no-probe" => a.look.facade &= !eo_render::facade::RUN_PROBE, // facade
            "--no-lamp-spread" => {} // read by eo_render::sky::lamp_spread_enabled
            "--no-far-street-light" => {} // read by eo_render::sky::far_street_light_enabled
            "--night-light" | "--no-night-light" => {} // (the night-light track; off by default) read by eo_sky::night::night_light
            // (plan LI0, LI1; opt-in) read by eo_look::light_truth::light_truth
            "--real-sun" | "--no-real-sun" | "--true-dark" | "--no-true-dark" | "--luminance-view" | "--no-luminance-view" | "--one-lux-scale" | "--no-one-lux-scale" => {}
            // (the corridor's date palm leaflets lit as a measured leaf; opt-in) read by eo_look::light_truth::light_truth
            "--palm-leaf-light" | "--no-palm-leaf-light" => {}
            "--sun-year" => {
                val()?;
            }
            // test-locked & experimental facade switches (`--aaa-buildings` expands the rest via `eo_render::facade::set_play_defaults`)
            "--facade-glass" | "--no-facade-glass" | "--far-facades" | "--no-far-facades"
            | "--facade-weather" | "--no-facade-weather" | "--canyon-glass" | "--no-canyon-glass"
            | "--facade-patina" | "--no-facade-patina" | "--window-depth" | "--no-window-depth" => {}
            "--drip-grime" | "--no-drip-grime" => {} // read by eo_render::facade::drip_grime_from_args
            "--far-city" | "--no-far-city" => {} // read by eo_render::facade::far_city_from_args
            "--far-canopy" | "--no-far-canopy" => {} // read by eo_render::farshore::far_canopy
            "--no-agent-occlusion" => a.look.facade &= !eo_render::facade::RUN_AGENT_HZB, // agents not tested against the pyramid
            "--no-probe-defer" => a.look.facade &= !eo_render::facade::RUN_PROBE_DEFER, // a probe face on any frame
            // canonical group 1: soft & distant shadows (`--soft-shadows` / `--no-soft-shadows`)
            "--soft-shadows" | "--no-soft-shadows" => a.look.soft_shadows = s == "--soft-shadows",
            // unified physical reflections & window interior sunlight (`--unified-reflect`, `--window-sunlight`)
            "--unified-reflect" | "--no-unified-reflect" => a.look.unified_reflect = s == "--unified-reflect",
            "--window-sunlight" | "--no-window-sunlight" => a.look.window_sunlight = s == "--window-sunlight",
            // canonical group 2: indirect light & bounce (`--screen-gi` / `--no-screen-gi`, expanded after tier.apply)
            "--screen-gi" | "--no-screen-gi" => screen_gi = Some(s == "--screen-gi"),
            "--sun-bounce-reach" | "--no-sun-bounce-reach" => a.look.sun_bounce_reach = s == "--sun-bounce-reach",
            // (`--bounce-color`, eo-render far_shadow.rs) the sun bounce in each sunlit wall's own colour; off by default everywhere
            "--bounce-color" | "--no-bounce-color" => a.look.bounce_color = s == "--bounce-color",
            // (`--canopy-light`, eo-render canopy.rs) the trees' crowns over the ground; off by default everywhere
            "--canopy-light" | "--no-canopy-light" => a.look.canopy_light = s == "--canopy-light",
            // (plan LI5.4; opt-in) the crowns' map with measured optics and the corridor palms (eo-look light_truth)
            // (`--no-canopy-shade` anywhere on the line keeps the frame before: eo-look light_truth reads the same)
            "--canopy-shade" => a.look.canopy_light |= !raw.iter().any(|s| s == "--no-canopy-shade"),
            "--no-canopy-shade" => {}
            // weather (a preset or the shared schedule) and the stage switches.
            "--weather" => {
                let v = val()?;
                a.look.sky.weather = match v.as_str() {
                    "schedule" | "auto" => eo_render::sky::WeatherMode::Schedule,
                    k => eo_render::sky::WeatherMode::Preset(eo_sky::Kind::parse(k).ok_or_else(|| anyhow::anyhow!("--weather clear|marine|overcast|fog|drizzle|light-rain|sun-rain|rain|heavy-rain|storm|damp|schedule, not {k}"))?),
                }
            }
            "--weather-seed" => a.look.sky.seed = val()?.parse()?,
            "--world-time" => a.look.sky.world_time_s = val()?.parse()?,
            "--moon-day" => a.look.sky.moon_day = val()?.parse()?,
            "--sky-quality" => {
                a.look.sky.quality = match val()?.as_str() {
                    "low" => 0,
                    "high" => 2,
                    _ => 1,
                }
            }
            "--no-sky" => a.look.sky = eo_render::sky::SkyOptions { weather: a.look.sky.weather, ..eo_render::sky::SkyOptions::off() },
            "--fair-cumulus" => a.look.sky.fair_cumulus = true,
            "--no-fair-cumulus" => a.look.sky.fair_cumulus = false,
            "--sky-ground-light" => a.look.sky.sky_ground_light = true,
            "--no-sky-ground-light" => a.look.sky.sky_ground_light = false,
            "--haze-medium" => a.look.sky.haze_medium = true,
            "--no-haze-medium" => a.look.sky.haze_medium = false,
            // the far city in the air's own haze, its glass filtered by its footprint (on in the
            // play look; eo-render `LookOptions::far_haze`, `LookOptions::far_filter`)
            "--far-haze" | "--no-far-haze" => a.look.far_haze = s == "--far-haze",
            "--far-filter" | "--no-far-filter" => a.look.far_filter = s == "--far-filter",
            // every glass path on one pane model (off everywhere; eo-render `LookOptions::pane_grid`)
            "--pane-grid" | "--no-pane-grid" => a.look.pane_grid = s == "--pane-grid",
            "--rt-leaf-shadows" | "--no-rt-leaf-shadows" => a.look.rt_leaf_shadows = s == "--rt-leaf-shadows",
            "--rt-wind-leaf-shadows" | "--no-rt-wind-leaf-shadows" => a.look.rt_wind_leaf_shadows = s == "--rt-wind-leaf-shadows",
            "--foliage-velocity" | "--no-foliage-velocity" => a.look.foliage_velocity = s == "--foliage-velocity",
            // the night's windows: a lit shop's room at its window's own luminance, and homes lit
            // by the room near and far (off unless asked, the play look included; eo-render
            // `LookOptions::shop_luminance`, `LookOptions::lit_windows`)
            "--shop-luminance" | "--no-shop-luminance" => a.look.shop_luminance = s == "--shop-luminance",
            "--lit-windows" | "--no-lit-windows" => a.look.lit_windows = s == "--lit-windows",
            "--deck-sun" => a.look.sky.deck_sun = true,
            "--no-deck-sun" => a.look.sky.deck_sun = false,
            "--ground-light" => a.look.sky.ground_light = true,
            "--no-ground-light" => a.look.sky.ground_light = false,
            "--cloud-fringe" => a.look.sky.cloud_fringe = true,
            "--no-cloud-fringe" => a.look.sky.cloud_fringe = false,
            "--cloud-sculpt" => a.look.sky.cloud_sculpt = true,
            "--no-cloud-sculpt" => a.look.sky.cloud_sculpt = false,
            "--cloud-lab" => a.look.sky.cloud_lab = true,
            "--no-cloud-lab" => a.look.sky.cloud_lab = false,
            "--spectral-sky" => a.look.sky.spectral_sky = true,
            "--no-spectral-sky" => a.look.sky.spectral_sky = false,
            "--photo-tonemap" => a.look.photo_tonemap = true,
            "--no-photo-tonemap" => a.look.photo_tonemap = false,
            "--hyper-tonemap" => a.look.hyper_tonemap = true,
            "--no-hyper-tonemap" => a.look.hyper_tonemap = false,
            "--natural-grade" | "--no-natural-grade" => a.look.natural_grade = s == "--natural-grade",
            "--neutral-sun-key" | "--no-neutral-sun-key" => a.look.neutral_sun_key = s == "--neutral-sun-key",
            "--scene-tonemap" | "--no-scene-tonemap" => a.look.scene_tonemap = s == "--scene-tonemap",
            // canonical group 3: volumetric clouds (`--volumetric-clouds` / `--no-volumetric-clouds`)
            "--volumetric-clouds" | "--no-volumetric-clouds" => {
                let on = s == "--volumetric-clouds";
                a.look.sky.volumetric_clouds = on;
                a.look.sky.cloud_depth_haze = on;
                if on {
                    a.look.sky.clouds = true;
                    a.look.sky.cloud_shadows = true;
                }
            }
            // capture-card simulated traffic warmup (agents.rs `warm_traffic`; off by default).
            "--car-traffic" | "--no-car-traffic" => crate::agents::set_warm_traffic(s == "--car-traffic"),
            // opt-in living-city traffic incidents and emergency services (both OFF by default so baseline holds 0 collisions).
            "--traffic-incidents" | "--no-traffic-incidents" => crate::agents::set_traffic_incidents(s == "--traffic-incidents"),
            "--traffic-emergencies" | "--no-traffic-emergencies" => crate::agents::set_traffic_emergencies(s == "--traffic-emergencies"),
            // Phase 4A opt-in render switches (`--structure-weather`, `--car-signals`, `--injury-fx`/`--no-injury-fx`).
            "--structure-weather" | "--no-structure-weather" => a.look.structure_weather = s == "--structure-weather",
            "--car-signals" | "--no-car-signals" => a.look.car_signals = s == "--car-signals",
            // the cinematic grade's retuned day and golden hours (opt-in, under `--look cinematic`; eo-render `LookOptions::grade_retune`)
            "--grade-retune" | "--no-grade-retune" => a.look.grade_retune = s == "--grade-retune",
            // the air and the lens (opt-in, under `--look cinematic`; eo-render `LookOptions::air_lens`)
            "--air-lens" | "--no-air-lens" => a.look.air_lens = s == "--air-lens",
            // Phase 5/6 cinematic photoreal shaders (opt-in, under `--look cinematic`; eo-render `LookOptions::cinematic_shaders`)
            "--cinematic-shaders" | "--no-cinematic-shaders" => a.look.cinematic_shaders = s == "--cinematic-shaders",
            // Physically based game cinematography lookdev (opt-in; eo-render `LookOptions::game_cinematic`)
            "--game-cinematic" | "--no-game-cinematic" => a.look.game_cinematic = s == "--game-cinematic",
            "--injury-fx" | "--no-injury-fx" => {
                let on = s == "--injury-fx";
                a.look.injury_fx = on;
                crate::agents::set_injury_fx(on);
            }
            // canonical group 4: weather FX & rain (`--weather-fx` / `--no-weather-fx`)
            "--weather-fx" | "--no-weather-fx" => a.look.sky.weather_fx = s == "--weather-fx",
            "--continuous-weather" | "--no-continuous-weather" => a.look.sky.continuous_weather = s == "--continuous-weather",
            // canonical group 23: vehicle detail & traffic finish (`--car-finish` / `--no-car-finish`)
            "--car-finish" | "--no-car-finish" => {
                let on = s == "--car-finish";
                let v = u8::from(on);
                a.look.car_materials = v;
                a.look.car_contact = v;
                a.look.car_reflections = v;
                a.look.car_finish = v;
                eo_render::agents::set_car_panels(on);
                crate::agents::set_car_density(on);
            }
            // canonical group 26 (experimental, Apple Metal caution with --tunnels): dynamic car lamps & wet street reflection cut
            "--car-lamps" | "--no-car-lamps" => {
                a.look.car_lamps = u8::from(s == "--car-lamps");
                if a.look.car_lamps > 0 {
                    a.look.car_materials = 1;
                }
            }
            "--car-wet" | "--no-car-wet" => {
                a.look.car_wet = u8::from(s == "--car-wet");
                if a.look.car_wet > 0 {
                    a.look.car_materials = 1;
                }
            }
            // canonical group 14: traffic signals & furniture (`--signals` / `--no-signals`)
            "--signals" | "--no-signals" => {
                let on = s == "--signals";
                a.props2.set_signals(on);
                a.look.sky.signal_spill = on;
                eo_render::props::set_signal_chroma(on);
                eo_render::props::set_signal_unlit(on);
                eo_render::props::set_signal_hold_all(on);
                eo_render::props::set_signal_unlit_look(on);
                eo_render::props::set_signal_bounce(on);
            }
            // canonical group 16: foliage, palms & hills (`--foliage-light` / `--no-foliage-light`)
            "--foliage-light" => {
                a.look.nature = eo_render::look::NATURE_ALL;
                eo_landmarks::features::set_palm_detail(true);
            }
            "--no-foliage-light" => {
                a.look.nature = 0;
                eo_landmarks::features::set_palm_detail(false);
            }
            // (BU2, off by default) the authored skyline and waterfront buildings at the heights
            // the building record's lidar measures (eo-landmarks skyline.rs `fit_to_lidar`)
            "--record-heights" | "--no-record-heights" => eo_landmarks::features::set_record_heights(s == "--record-heights"),
            // (BU7/IN7, off by default) the towers' arcade storefronts as clear glass over a lit
            // sales floor (eo-landmarks shopfront.rs, landmarks_surface.wgsl `lm_shopfront`)
            "--shop-depth" | "--no-shop-depth" => eo_landmarks::features::set_shop_depth(s == "--shop-depth"),
            // (BU8, off by default) the landmark class draws the skyline's trim and roofs as the
            // one shader does (look.rs `landmark_class_source`): masonry, not a 10 cm tile grid
            "--landmark-trim" | "--no-landmark-trim" => eo_render::look::set_landmark_trim(s == "--landmark-trim"),
            "--mown-grass" | "--no-mown-grass" => {} // read by eo_landmarks::ground_cover::mown_grass (the play look sets it: play.rs PlayGlobals)
            "--lawn-pattern" => a.look.nature |= eo_render::look::NATURE_LAWN_PATTERN,
            "--no-lawn-pattern" => a.look.nature &= !eo_render::look::NATURE_LAWN_PATTERN,
            "--lawn-tone" => a.look.nature |= eo_render::look::NATURE_LAWN_TONE,
            "--no-lawn-tone" => a.look.nature &= !eo_render::look::NATURE_LAWN_TONE,
            "--lawn-keep" => a.look.nature |= eo_render::look::NATURE_LAWN_KEEP,
            "--no-lawn-keep" => a.look.nature &= !eo_render::look::NATURE_LAWN_KEEP,
            // (`--turf-sward`; off by default, in every tier and the play look) the mapped lawns as a mown sward
            "--turf-sward" | "--no-turf-sward" => a.look.turf_sward = s == "--turf-sward",
            // (`--natural-ground`; off by default, not part of the play look) the hills' natural ground as a canopy (eo-render terrain_cover.rs)
            "--natural-ground" | "--no-natural-ground" => a.look.natural_ground = s == "--natural-ground",
            "--natural-grass" | "--no-natural-grass" => a.look.natural_grass = s == "--natural-grass",
            "--clump-sward" | "--no-clump-sward" => a.look.clump_sward = s == "--clump-sward",
            // `--fog`/`--no-fog`, `--shafts`/`--no-shafts`, `--god-rays`/`--no-god-rays`, `--marine-fog`/`--no-marine-fog`,
            // `--taa`/`--no-taa`, `--tsr`/`--no-tsr`, `--cmaa2`/`--no-cmaa2`, `--metalfx`/`--no-metalfx`, `--aniso-16x`/`--no-aniso-16x`,
            // `--procedural-aa`/`--no-procedural-aa`, `--taa-polish`/`--no-taa-polish`,
            // `--render-scale`/`--taau`/`--no-taau`/`--ssaa`/`--no-ssaa`, `--rcas`/`--no-rcas`,
            // `--auto-exposure-v2`/`--no-auto-exposure-v2`, `--dof`/`--no-dof`, `--motion-blur`/`--no-motion-blur`,
            // `--bloom`/`--no-bloom`, and `--bloom-karis`/`--no-bloom-karis` are handled by quality::Switches.
            "--no-ssr" => a.look.sky.ssr = false,
            // canonical group 24: cinematic camera & photo mode (`--cine-camera` / `--no-cine-camera`)
            "--shade-exposure" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE,
            "--no-shade-exposure" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE,
            "--daylight-shoulder" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER,
            "--no-daylight-shoulder" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER,
            "--cine-camera" | "--no-cine-camera" => {
                let on = s == "--cine-camera";
                a.look.sky.cine_camera = on;
                let keep = a.look.sky.cam_bits
                    & (eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE | eo_render::cine_post::CAM_BIT_ADAPT_GLARE
                       | eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER);
                a.look.sky.cam_bits = if on { eo_render::cine_post::CAM_BITS_ALL | keep } else { 0 };
            }
            "--anamorphic" | "--no-anamorphic" => a.look.anamorphic = s == "--anamorphic",
            "--cinematic-reflections" | "--no-cinematic-reflections" => a.look.cinematic_reflections = s == "--cinematic-reflections",
            "--camera-hue" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_HUE,
            "--no-camera-hue" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_HUE,
            "--photo-meter" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_METER,
            "--no-photo-meter" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_METER,
            "--camera-chroma" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_CHROMA,
            "--no-camera-chroma" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_CHROMA,
            "--wb-luma-weight" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_WB_LUMA,
            "--no-wb-luma-weight" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_WB_LUMA,
            "--sunlit-meter" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_SUNLIT,
            "--no-sunlit-meter" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_SUNLIT,
            "--shade-balance" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_SHADE_BAL,
            "--no-shade-balance" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_SHADE_BAL,
            "--anamorphic-lens" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ANAMORPHIC,
            "--no-anamorphic-lens" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ANAMORPHIC,
            "--adapt-glare" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ADAPT_GLARE,
            "--no-adapt-glare" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ADAPT_GLARE,
            "--no-contact-shadows" => a.look.sky.contact = false,
            // canonical group 7: physical atmosphere (`--phys-sky` / `--no-phys-sky`)
            "--phys-sky" | "--no-phys-sky" => {
                let on = s == "--phys-sky";
                a.look.sky.phys_sky = on;
                a.look.sky.ap_lut = on;
                a.look.sky.atmosphere = on;
                a.look.sky.sky_vis = on;
            }
            "--no-farshore" => {} // farshore.rs reads it (no far terrain)
            "--no-mountain-collision" => eo_render::farshore::set_close_detail_on(false), // eo-player world_ground.rs also reads it (A/B diagnostic switch)
            s if eo_player::solids::SWITCHES.contains(&s) => {} // read by eo-player (solids.rs): the drawn solids' collision in play
            "--no-street-near-ring" => {} // play only (solids.rs `street_near_ring`)
            "--no-hillside-grounding" => {} // eo-street grounding.rs reads it (A/B diagnostic switch)
            s if eo_render::street_render::accepts(s) => {} // read by eo-render street_render.rs (the street render fixes)
            s if eo_render::virtual_texture::visible::accepts(s) => {} // read by eo-render (virtual_texture/visible.rs)
            s if eo_render::virtual_texture::resolved::accepts(s) => {} // read by eo-render (virtual_texture/resolved.rs)
            s if eo_render::lawn_blades::depth_first::accepts(s) => {} // read by eo-render (lawn_blades/depth_first.rs)
            s if eo_render::rest_order::accepts(s) => {} // read by eo-render (rest_order.rs)
            s if eo_render::city_solid::accepts(s) => {} // read by eo-render (city_solid.rs)
            s if eo_render::city_bins::accepts(s) => {} // read by eo-render (city_bins.rs)
            s if eo_render::city_counts::accepts(s) => {} // read by eo-render (city_counts.rs)
            s if eo_render::city_clusters::accepts(s) => {} // read by eo-render (city_clusters.rs)
            s if eo_render::surface_wear::accepts(s) => {} // read by eo-render (surface_wear.rs)
            s if eo_agents::people_variety::accepts(s) => {} // read by eo-agents (people_variety.rs)
            s if eo_render::plate_blur::accepts(s) => {} // read by eo-render (plate_blur.rs)
            s if eo_render::animal_coats::accepts(s) => {} // read by eo-render (animal_coats.rs)
            s if eo_render::people_surface::accepts(s) => {} // read by eo-render (people_surface.rs)
            s if eo_agents::alive::accepts(s) => {} // read by eo-agents (alive.rs)
            s if eo_agents::unique::accepts(s) => {} // read by eo-agents (unique.rs)
            s if eo_player::train_cab::accepts(s) => {} // read by eo-player (train_cab.rs)
            s if eo_agents::props::umbrella_hold_accepts(s) => {} // read by eo-agents (props.rs)
            s if eo_render::far_cars::accepts(s) => {} // read by eo-render (far_cars.rs)
            s if eo_render::model_lods::accepts(s) => {} // read by eo-render (model_lods.rs)
            s if eo_render::lens_detail::accepts(s) => {} // read by eo-render (lens_detail.rs)
            s if eo_render::still_water::accepts(s) || eo_render::lit_rain::accepts(s) || eo_render::long_reflections::accepts(s) || eo_render::true_streaks::accepts(s) || eo_render::rain_beads::accepts(s) || eo_render::bay_water::accepts(s) || eo_render::water_line::accepts(s) || eo_render::surf::accepts(s) => {} // read by eo-render (the water's switches)
            s if eo_render::crown_gaps::accepts(s) => {} // read by eo-render (crown_gaps.rs)
            s if eo_render::crown_form::accepts(s) => {} // read by eo-render (crown_form.rs)
            s if eo_render::crown_rim::accepts(s) => {} // read by eo-render (crown_rim.rs)
            s if eo_render::leaf_size::accepts(s) => {} // read by eo-render (leaf_size.rs)
            s if eo_render::leaf_glow::accepts(s) => {} // read by eo-render (leaf_glow.rs)
            s if eo_render::lawn_patches::accepts(s) => {} // read by eo-render (lawn_patches.rs)
            s if eo_render::lamp_leaves::accepts(s) => {} // read by eo-render (lamp_leaves.rs)
            s if eo_render::twig_groups::accepts(s) => {} // read by eo-render (twig_groups.rs)
            s if eo_render::wild_slopes::accepts(s) => {} // read by eo-render (wild_slopes.rs)
            s if eo_render::tree_individual::accepts(s) => {} // read by eo-render (tree_individual.rs) and props/surveyed.rs
            s if eo_render::crown_shade::accepts(s) => {} // read by eo-render (crown_shade.rs)
            s if eo_render::bluff_relief::accepts(s) => {} // read by eo-render (bluff_relief.rs)
            s if eo_landmarks::headland::bluffs_accepts(s) => {} // read by eo-landmarks (headland.rs)
            s if eo_render::park_soil_tone::accepts(s) => {} // read by eo-render (park_soil_tone.rs)
            s if crate::props::tree_stature_accepts(s) => {} // read by eo-app (props/surveyed.rs)
            s if eo_render::scattered_undersides::accepts(s) => {} // read by eo-render (scattered_undersides.rs)
            s if eo_render::motion_blur::accepts(s) => {} // read by eo-render (motion_blur.rs)
            "--light-calendar" => {
                let v = val()?;
                if !["plain", "holiday", "auto"].contains(&v.as_str()) {
                    return Err(anyhow::anyhow!("--light-calendar plain|holiday|auto, not {v}"));
                }
            }
            s if eo_render::far_wear::accepts(s) => {} // read by eo-render (far_wear.rs)
            s if eo_render::glass_runs::accepts(s) => {} // read by eo-render (glass_runs.rs)
            s if eo_render::light_by_cause::accepts(s) => {} // read by eo-render (light_by_cause.rs)
            s if eo_render::bounce_by_ray::accepts(s) => {} // read by eo-render (bounce_by_ray.rs)
            s if eo_render::one_light_cache::accepts(s) => {} // read by eo-render (one_light_cache.rs)
            s if eo_render::lamps_once::accepts(s) => {} // read by eo-render (lamps_once.rs)
            s if eo_render::storey_lamps::accepts(s) => {} // read by eo-render (storey_lamps.rs)
            s if eo_render::seamless_detail::accepts(s) => {} // read by eo-render (seamless_detail.rs)
            s if eo_render::own_detail::accepts(s) => {} // read by eo-render (own_detail.rs)
            s if eo_render::probe_handover::accepts(s) => {} // read by eo-render (probe_handover.rs)
            s if eo_render::thin_edges::accepts(s) => {} // read by eo-render (thin_edges.rs)
            s if eo_render::plain_stucco::accepts(s) => {} // read by eo-render (plain_stucco.rs)
            s if eo_render::fence_boards::accepts(s) => {} // read by eo-render (fence_boards.rs)
            s if eo_render::one_exposure_meter::accepts(s) => {} // read by eo-render (one_exposure_meter.rs)
            s if eo_render::trim_on_masonry::accepts(s) => {} // read by eo-render (trim_on_masonry.rs)
            s if eo_render::foot_dirt::accepts(s) => {} // read by eo-render (foot_dirt.rs)
            s if eo_render::sill_runs::accepts(s) => {} // read by eo-render (sill_runs.rs)
            s if eo_street::options::accepts(s) => {} // read by eo-street (options.rs)
            s if eo_landmarks::headland::accepts(s) => {} // read by eo-landmarks (headland.rs)
            s if eo_props::bed_variety::accepts(s) => {} // read by eo-props (bed_variety.rs)
            s if eo_render::front_yard::PLAIN_SWITCHES.contains(&s) => {} // read by eo-render (front_yard.rs)
            s if eo_render::front_fit::SWITCHES.contains(&s) => {} // read by eo-render (front_fit.rs)
            s if eo_render::indoor_finish::accepts(s) => {} // read by eo-render (indoor_finish.rs)
            s if eo_render::radiance_cache::accepts_local_light(s) => {} // read by eo-render (radiance_cache.rs)
            s if eo_render::frontage_walk_tone::accepts(s) => {} // read by eo-render (frontage_walk_tone.rs)
            s if eo_render::lens_streaks::accepts(s) => {} // read by eo-render (lens_streaks.rs)
            s if eo_render::lamp_kinds::accepts(s) => {} // read by eo-render (lamp_kinds.rs)
            s if eo_render::natural_sky::accepts(s) => {} // read by eo-render (natural_sky.rs)
            s if eo_render::edge_history::accepts(s) => {} // read by eo-render (edge_history.rs)
            s if eo_render::history_sharp::accepts(s) => {} // read by eo-render (history_sharp.rs)
            s if eo_render::light_list::accepts(s) => {} // read by eo-render (light_list.rs)
            s if eo_render::true_sources::accepts(s) => {} // read by eo-render (true_sources.rs)
            s if eo_render::landmarks::accepts_flood(s) => {} // read by eo-render (landmarks.rs)
            s if eo_render::lamp_air::accepts(s) => {} // read by eo-render (lamp_air.rs)
            s if eo_render::cloud_form::accepts(s) => {} // read by eo-render (cloud_form.rs)
            s if eo_render::lamp_maps_rest::accepts(s) => {} // read by eo-render (lamp_maps_rest.rs)
            s if eo_render::rt_scene::room::accepts(s) => {} // read by eo-render (rt_scene/room.rs)
            s if eo_render::rt_leaf::every_tree::accepts(s) => {} // read by eo-render (rt_leaf/every_tree.rs)
            s if eo_render::pane_mirror::accepts(s) => {} // read by eo-render (pane_mirror.rs)
            s if eo_render::lumen_haze::accepts(s) => {} // read by eo-render (lumen_haze.rs)
            s if eo_render::sealed_rooms::accepts(s) => {} // read by eo-render (sealed_rooms.rs)
            s if eo_render::quiet_probe_faces::accepts(s) => {} // read by eo-render (quiet_probe_faces.rs)
            s if eo_render::sun_rule::accepts(s) => {} // read by eo-render (sun_rule.rs)
            s if eo_render::far_shade_by_ray::accepts(s) => {} // read by eo-render (far_shade_by_ray.rs)
            s if eo_render::rays_leave_stand_ins::accepts(s) => {} // read by eo-render (rays_leave_stand_ins.rs)
            s if eo_render::probe_rest::accepts(s) => {} // read by eo-render (probe_rest.rs)
            s if eo_render::rooms_reflect_rooms::accepts(s) => {} // read by eo-render (rooms_reflect_rooms.rs)
            s if eo_render::rooms_traced_light::accepts(s) => {} // read by eo-render (rooms_traced_light.rs)
            s if eo_render::room_bounce_mean::accepts(s) => {} // read by eo-render (room_bounce_mean.rs)
            s if eo_render::room_light_frames::accepts(s) => {} // read by eo-render (room_light_frames.rs)
            s if eo_render::room_light_frames::STILL_SWITCHES.contains(&s) => {} // read by eo-render (room_light_frames.rs)
            s if eo_render::room_base::accepts(s) => {} // read by eo-render (room_base.rs)
            s if eo_render::room_smooth::accepts(s) => {} // read by eo-render (room_smooth.rs)
            s if eo_render::room_edge_light::accepts(s) => {} // read by eo-render (room_edge_light.rs)
            s if eo_render::room_lamp_limit::accepts(s) => {} // read by eo-render (room_lamp_limit.rs)
            s if eo_render::room_lamp_body::accepts(s) => {} // read by eo-render (room_lamp_body.rs)
            s if eo_render::room_cell_blend::accepts(s) => {} // read by eo-render (room_cell_blend.rs)
            s if eo_render::room_cell_memory::accepts(s) => {} // read by eo-render (room_cell_memory.rs)
            s if eo_render::room_sun_patch::accepts(s) => {} // read by eo-render (room_sun_patch.rs)
            s if eo_render::ray_true_albedo::accepts(s) => {} // read by eo-render (ray_true_albedo.rs)
            s if eo_render::bulb_light::accepts(s) => {} // read by eo-render (bulb_light.rs)
            s if eo_render::room_contact_shade::accepts(s) => {} // read by eo-render (room_contact_shade.rs)
            s if eo_render::thin_cloth::accepts(s) => {} // read by eo-render (thin_cloth.rs)
            s if eo_render::room_shared_weights::accepts(s) => {} // read by eo-render (room_shared_weights.rs)
            s if eo_render::room_window_rays::accepts(s) => {} // read by eo-render (room_window_rays.rs)
            s if eo_render::indoor_meter::REACH_SWITCHES.contains(&s) => {} // read by eo-render (indoor_meter.rs)
            s if eo_render::coat_ledger::accepts(s) => {} // read by eo-render (coat_ledger.rs)
            s if eo_render::ray_turf::accepts(s) => {} // read by eo-render (ray_turf.rs)
            s if eo_render::room_air::accepts(s) => {} // read by eo-render (room_air.rs)
            s if eo_render::city_bins::old_light::accepts(s) => {} // read by eo-render (city_bins/old_light.rs)
            s if eo_render::city_bins::surfaces::accepts(s) => {} // read by eo-render (city_bins/surfaces.rs)
            s if eo_render::hex_skip::accepts(s) => {} // read by eo-render (hex_skip.rs)
            s if measured::accepts(s) => {} // read above (measured.rs)
            s if eo_render::one_joint::accepts(s) => {} // read by eo-render (one_joint.rs)
            s if eo_render::even_classes::accepts(s) => {} // read by eo-render (even_classes.rs)
            s if eo_render::class_turns::accepts(s) => {} // read by eo-render (class_turns.rs)
            s if eo_render::kit::accepts_shared_room(s) => {} // read by eo-render (kit.rs)
            s if eo_render::kit_weld::accepts(s) => {} // read by eo-render (kit_weld.rs)
            s if eo_render::agents::accepts_by_kind(s) => {} // read by eo-render (agents/by_kind.rs)
            s if eo_render::receivers_first::accepts(s) => {} // read by eo-render (receivers_first.rs)
            s if eo_render::agents::depth_first::accepts(s) => {} // read by eo-render (agents/depth_first.rs)
            s if eo_render::shadow_bounds::accepts(s) => {} // read by eo-render (shadow_bounds.rs)
            s if eo_render::shadow_bounds::keep::accepts(s) => {} // read by eo-render (shadow_bounds/keep.rs)
            s if eo_render::props_page_cull::accepts(s) => {} // read by eo-render (props_page_cull.rs)
            s if eo_render::shadow_local::accepts(s) => {} // read by eo-render (shadow_local.rs)
            s if eo_render::reflect_read_only::accepts(s) => {} // read by eo-render (reflect_read_only.rs)
            s if eo_render::drawn_ground::accepts(s) => {} // read by eo-render (drawn_ground.rs)
            s if crate::startup::TILE_RELEASE_SWITCHES.contains(&s) => {} // read by startup.rs
            s if eo_render::ray_guards::accepts(s) => {} // read by eo-render (ray_guards.rs)
            s if eo_render::water::near_fine::accepts(s) => {} // read by eo-render (water/near_fine.rs)
            s if eo_render::light_field::accepts_history(s) => {} // read by eo-render (light_field/history.rs)
            s if eo_render::rt_scene::local::accepts(s) => {} // read by eo-render (rt_scene/local.rs)
            s if eo_render::rt_scene::refit::accepts(s) => {} // read by eo-render (rt_scene/refit.rs)
            s if eo_render::rt_scene::moved::accepts(s) => {} // read by eo-render (rt_scene/moved.rs)
            s if eo_render::rt_scene::lamp_table::accepts(s) => {} // read by eo-render (rt_scene/lamp_table.rs)
            s if eo_render::early_tests::accepts(s) => {} // read by eo-render (early_tests.rs)
            s if eo_render::small_tiles::accepts(s) => {} // read by eo-render (small_tiles.rs)
            s if eo_render::people_hero::station_lamps::accepts(s) => {} // read by eo-render (people_hero/station_lamps.rs)
            s if eo_render::people_hero::bounce_light::accepts(s) => {} // read by eo-render (people_hero/bounce_light.rs)
            s if eo_render::rooms::STEADY_SWITCHES.contains(&s) => {} // read by eo-render (rooms.rs)
            s if eo_render::people_strands::accepts(s) => {} // read by eo-render (people_strands.rs)
            s if eo_render::pipeline_threads::loop_switch(s) => {}
            s if eo_render::pipeline_threads::ray_structure_switch(s) => {}
            s if eo_render::settled_uniforms::accepts(s) => {}
            s if eo_render::frame_order::accepts(s) => {}
            s if eo_render::pipeline_threads::archive_switch(s) => {}
            s if eo_render::pipeline_threads::command_buffer_switch(s) => {}
            "--start-underwater" => a.start_underwater = true,
            "--dive-site" => {
                let s_site = val()?;
                a.surface_start = false;
                a.dive_site = Some(match s_site.as_str() {
                    "bay" | "bay-surface" => {
                        a.surface_start = s_site == "bay-surface";
                        eo_render::seabed::Habitat::Eelgrass
                    },
                    "pacific" => eo_render::seabed::Habitat::Sand,
                    "black-point" => eo_render::seabed::Habitat::Rocky,
                    other => anyhow::bail!("unknown dive site {other}; choose bay, bay-surface, black-point or pacific"),
                });
            }
            // the swimmer's switches act only in `--play` (play.rs); accepted here so a fly-camera
            // bench (`bay_dive`) can be run with and without them
            "--swim-waves" | "--no-swim-waves" | "--swim-current" | "--no-swim-current" | "--swim-surge" | "--no-swim-surge" | "--swim-entry" | "--no-swim-entry" | "--swim-rocks" | "--no-swim-rocks" => {}
            "--floating-docks" => a.floating_docks = true,
            "--no-floating-docks" => a.floating_docks = false,
            "--water-profiles" | "--no-water-profiles" => a.look.water_profiles = s == "--water-profiles",
            "--water-life" | "--no-water-life" => a.water_life = s == "--water-life",
            "--beach-life" | "--no-beach-life" => a.beach_life = s == "--beach-life",
            "--clear-water" | "--no-clear-water" => a.look.clear_water = s == "--clear-water",
            "--water-waves" | "--no-water-waves" => a.look.water_waves = s == "--water-waves",
            "--wave-optics" | "--no-wave-optics" => a.look.wave_optics = s == "--wave-optics",
            "--lake-gusts" | "--no-lake-gusts" => a.look.lake_gusts = s == "--lake-gusts",
            "--citywide-lakes" => a.citywide_lakes = true,
            "--no-citywide-lakes" => a.citywide_lakes = false,
            // canonical group 20: coastal & underwater habitats (`--underwater-habitats` / `--no-underwater-habitats`)
            "--underwater-habitats" => a.underwater_habitats = true,
            "--no-underwater-habitats" => a.underwater_habitats = false,
            s if eo_render::ocean_life::is_env_switch(s) => {} // read by apply_cove_look
            "--no-water" => a.look.water = false, // the flat sea quad, as before
            "--no-water-glint" => a.look.water_features &= !eo_render::water::FEAT_GLINT, // quality::tests
            // the short chop runs up to walls (eo-render FEAT_BASIN; eo-water `sea` reads it for the physics too)
            "--no-basin-chop" => a.look.water_features &= !eo_render::water::FEAT_BASIN,
            // the sea drawn inside the floating hulls, as before (eo-render FEAT_HULLS)
            "--no-dry-hulls" => a.look.water_features &= !eo_render::water::FEAT_HULLS,
            "--water-foam-lit" => a.look.water_features |= eo_render::water::FEAT_FOAM_LIT,
            "--no-water-foam-lit" => a.look.water_features &= !eo_render::water::FEAT_FOAM_LIT,
            // previous procedural foam & surf lace (eo-render FEAT_FOAM_LACE)
            "--no-water-foam-lace" => a.look.water_features &= !eo_render::water::FEAT_FOAM_LACE,
            // aerial & multi-weather ocean cinematography (eo-render FEAT_AERIAL_OCEAN)
            "--water-gi" => a.look.water_features |= eo_render::water::FEAT_WATER_GI,
            "--no-water-gi" => a.look.water_features &= !eo_render::water::FEAT_WATER_GI,
            "--water-bubbles" => a.look.water_features |= eo_render::water::FEAT_BUBBLES,
            "--no-water-bubbles" => a.look.water_features &= !eo_render::water::FEAT_BUBBLES,
            "--water-ppr" => a.look.water_features |= eo_render::water::FEAT_PPR,
            "--no-water-ppr" => a.look.water_features &= !eo_render::water::FEAT_PPR,
            "--aerial-ocean" => a.look.water_features |= eo_render::water::FEAT_AERIAL_OCEAN,
            "--no-aerial-ocean" => a.look.water_features &= !eo_render::water::FEAT_AERIAL_OCEAN,
            // the physics' first-order height over a point (read by eo-water `sea::inverse`)
            s if s == eo_water::sea::EXACT_HEIGHT_SWITCH => {}
            // agents
            "--no-agents" => a.agents = false,
            "--traffic-street-plan" | "--no-traffic-street-plan" | "--no-traffic-passing" | "--no-traffic-model-footprints" | "--no-traffic-recycle-spread"
            | "--no-traffic-lane-openings"
            | "--traffic-bend-braking" | "--no-traffic-bend-braking" => {} // read when each traffic source is loaded
            "--no-props" => a.props = false, // props
            "--walk-scoring" => a.look.cc0 |= eo_render::cc0::RUN_WALK_SCORING,
            "--no-walk-scoring" => a.look.cc0 &= !eo_render::cc0::RUN_WALK_SCORING,
            "--palm-leaflets" => a.palm_leaflets = true,
            "--no-palm-leaflets" => a.palm_leaflets = false,
            "--boat-interiors" | "--no-boat-interiors" => {}
            "--no-landmarks" => a.landmarks = false, // landmarks
            "--no-cc0" => a.look.cc0 = 0, // disable CC0 scanned texture sets
            "--cc0-4k" => eo_assets::cc0::set_material_res(eo_assets::cc0::MATERIAL_RES_4K)?,
            "--no-cc0-4k" => eo_assets::cc0::set_material_res(eo_assets::cc0::MATERIAL_RES_2K)?,
            "--rough-mips" => if !play_look { eo_assets::cc0::set_rough_mips(true); },
            "--no-rough-mips" => if !play_look { eo_assets::cc0::set_rough_mips(false); },
            "--cc0-res" => {
                let v = val()?;
                let res: u32 = v.parse().map_err(|_| anyhow::anyhow!("--cc0-res expects 2048 or 4096, got {v}"))?;
                eo_assets::cc0::set_material_res(res)?;
            }
            "--no-landmarks2" => a.landmarks2 = false,
            "--no-rail-tunnel-filter" => eo_landmarks::features::set_rail_tunnel_filter(false), // underground rail ways drawn in the street, as before
            "--transit-stops" | "--no-transit-stops" => if !play_look { eo_landmarks::features::set_transit_stops(s == "--transit-stops"); }, // the street rail stops' boarding islands
            "--transit-stop-furniture" | "--no-transit-stop-furniture" => if !play_look { eo_landmarks::features::set_transit_stop_furniture(s == "--transit-stop-furniture"); }, // citywide platform tactile strips, curved glass shelters, benches, guardrails & stop pylons
            "--ferry-architecture" | "--no-ferry-architecture" => if !play_look { eo_landmarks::features::set_ferry_architecture(s == "--ferry-architecture"); }, // authentic Ferry Building Beaux-Arts pavilion, diamond tracery, rooftop sign & bay mezzanine
            "--ferry-interior" | "--no-ferry-interior" => if !play_look { eo_landmarks::features::set_ferry_interior(s == "--ferry-interior"); }, // walkable 200 m Ferry Building Great Nave interior, vaulted skylight trusses, 2F 1898 marble mosaic & artisan stalls
            "--corridor-plaza-arch" | "--no-corridor-plaza-arch" => if !play_look { eo_landmarks::features::set_corridor_plaza_arch(s == "--corridor-plaza-arch"); }, // Harry Bridges Plaza beacon towers, granite slabs, spherical bollards, guide rails, pylons, benches & hatches
            "--bus-sign" => *BUS_SIGN_ROUTE.lock().unwrap_or_else(|e| e.into_inner()) = Some(BUS_SIGN_DEFAULT_ROUTE.to_string()), // the bus's destination sign as an LED matrix with a feed route (opt-in; off: the model's lettering, as before)
            "--bus-sign-route" => *BUS_SIGN_ROUTE.lock().unwrap_or_else(|e| e.into_inner()) = Some(val()?), // (`--bus-sign` with this route_short_name)
            "--no-bus-sign" => *BUS_SIGN_ROUTE.lock().unwrap_or_else(|e| e.into_inner()) = None,
            "--muni-livery" | "--no-muni-livery" => eo_render::agents::set_muni_livery(s == "--muni-livery"), // the city bus in the measured Muni livery (opt-in; off: its paint, as before)
            s if s == eo_landmarks::features::FERRY_PHOTO_FRONTAGE_SWITCH => eo_landmarks::features::set_ferry_photo_frontage(false), // the Ferry Building's slate-blue tints and 10 mm forecourt weld, as before
            s if s == eo_landmarks::features::PLAZA_SURVEYS_SWITCH => eo_landmarks::features::set_plaza_surveys(false), // surveyed plazas paved by tag or hash, as before
            // Underground stations (on in the play look, else opt-in; initialized once at startup by `subway_flags()` and read by
            // `station::textures_on()` for `--no-station-textures`).
            s if SUBWAY_SWITCHES.contains(&s) => {}
            // canonical group 10: bridge architectural detail (`--bridge-detail`; `--no-bridge-detail` in suspension::SWITCHES)
            "--bridge-detail" => {}
            s if eo_landmarks::suspension::SWITCHES.contains(&s) => {} // read by eo_landmarks::suspension::features (the bridges)
            // canonical group 21: walkable landmark decks (`--landmark-access` / `--no-landmark-access`)
            "--landmark-access" => a.landmark_access = true,
            "--no-landmark-access" => a.landmark_access = false,
            // canonical groups 12 & 13: street PBR (`--street-pbr`) and surveyed streets (`--street-survey`) + test-locked sub-switches & streetscape opt-ins
            "--street-pbr" | "--no-street-pbr"
            | "--street-survey" | "--no-street-survey"
            | "--streetscape" | "--no-streetscape"
            | "--auto-merge" | "--no-auto-merge"
            | "--procedural-signs" | "--no-procedural-signs"
            | "--streetscape-traffic-laws" | "--no-streetscape-traffic-laws"
            | "--streetscape-look" | "--no-streetscape-look"
            | "--streetscape-far-lod" | "--no-streetscape-far-lod"
            | "--kit-wall-feet" | "--no-kit-wall-feet"
            | "--signal-corridor-finishes" | "--no-signal-corridor-finishes"
            | "--fit-name-blades" | "--no-fit-name-blades"
            | "--sign-art-fallback" | "--no-sign-art-fallback"
            | "--pad-cap-hull" | "--no-pad-cap-hull"
            | "--far-walk-yield" | "--no-far-walk-yield"
            | "--streetscape-level-sections" | "--no-streetscape-level-sections"
            | "--streetscape-close-kerbs" | "--no-streetscape-close-kerbs"
            | "--streetscape-apron-ownership" | "--no-streetscape-apron-ownership"
            | "--streetscape-verge-banks" | "--no-streetscape-verge-banks"
            | "--streetscape-paint-over" | "--no-streetscape-paint-over"
            | "--smooth-curb-step" | "--no-smooth-curb-step"
            // (`--camera-feel`, `--no-camera-shake`; opt-in) play.rs reads them into eo-player `Player::camera_feel`
            | "--camera-feel" | "--no-camera-feel" | "--camera-shake" | "--no-camera-shake" | "--head-bob" | "--no-head-bob"
            | "--real-time-clock" | "--no-real-time-clock"
            | "--no-live-editor"
            | "--no-hot-reload"
            | "--sidewalk-blend" | "--no-sidewalk-blend"
            | "--surveyed-frontages" | "--no-surveyed-frontages"
            | "--bike-separators" | "--no-bike-separators"
            | "--driveway-cuts" | "--no-driveway-cuts"
            | "--real-paving" | "--no-real-paving"
            // (`--slab-pours`, SU3; opt-in) the walk slabs' tones measured from photographs (eo-render street_pbr.rs)
            | "--slab-pours" | "--no-slab-pours"
            // (`--lane-wear`, SU4; opt-in) a green lane's tyre marks measured from a photograph (eo-render street_pbr.rs)
            | "--lane-wear" | "--no-lane-wear"
            // (`--walk-chroma`, SU1; opt-in) the walk concrete's colour measured against white paint (eo-render weathering.rs)
            | "--walk-chroma" | "--no-walk-chroma"
            // (`--brick-tone`, SU1; opt-in) the brick pavers' colour measured against their concrete (eo-render street_pbr.rs)
            | "--brick-tone" | "--no-brick-tone"
            // (`--market-corridor-look`; opt-in) Market Street 1:1 vlog-referenced corridor lookdev & architectural fidelity
            | "--market-corridor-look" | "--no-market-corridor-look" => {
                if s == "--market-corridor-look" || s == "--no-market-corridor-look" {
                    let on = s == "--market-corridor-look";
                    eo_landmarks::features::set_market_corridor_look(on);
                    eo_render::street_pbr::set_market_corridor_look(on);
                }
            }
            "--switchback-streets" | "--no-switchback-streets"
            | "--road-wear" | "--no-road-wear" | "--pavement-age" | "--no-pavement-age"
            | "--street-tapers" | "--no-street-tapers" | "--bikeways" | "--no-bikeways"
            | "--bike-lane-green" | "--no-bike-lane-green"
            | "--white-posts" | "--no-white-posts" | "--matte-lane-paint" | "--no-matte-lane-paint"
            | "--survey-parking" | "--no-survey-parking" | "--midblock-crossings" | "--no-midblock-crossings"
            // (`--market-brick`; on in the play look) Market Street's surveyed brick footways, read at startup
            | "--market-brick" | "--no-market-brick" => {}
            // the open-air car parks' paving and stalls (opt-in in every mode, not in the play look until it wins a blind A/B)
            "--lot-surface" | "--no-lot-surface" | "--lot-oil" | "--no-lot-oil" | "--lot-cars" | "--no-lot-cars" | "--garage-structures" | "--no-garage-structures" | "--garage-excavation" | "--no-garage-excavation" | "--garage-lights" | "--no-garage-lights" | "--garage-deck-fill" | "--no-garage-deck-fill" | "--garage-enclosure" | "--no-garage-enclosure" | "--garage-cinematic" | "--no-garage-cinematic" | "--garage-grime" | "--no-garage-grime" | "--ref-lookdev" | "--no-ref-lookdev" | "--garage-deck-finish" | "--no-garage-deck-finish" | "--garage-floor" | "--no-garage-floor" | "--garage-floor-decals" | "--no-garage-floor-decals" | "--garage-patina" | "--no-garage-patina" | "--garage-arrows" | "--no-garage-arrows" | "--garage-pillars" | "--no-garage-pillars" | "--garage-bays" | "--no-garage-bays" | "--garage-recorded-levels" | "--no-garage-recorded-levels" | "--garage-cores" | "--no-garage-cores" | "--garage-ceiling" | "--no-garage-ceiling" | "--kerb-stalls" | "--no-kerb-stalls" => {}
            // the map's marks over its cartography (the pause map and the HUD radar): the garages with
            // `--garage-structures`, the stations with `--subway`, the city's rail lines, the landmarks built this
            // run (map_pois.rs); `--no-map-places` leaves out only the places built by hand, `--no-map-rail-lines`
            // draws only the tunnel ways (with `--subway`), `--no-map-station-icons` the stations as dots,
            // `--no-map-layers` no layer toggles, `--no-map-hide-lines` the transit lines shown from the start,
            // `--no-map-palette` the marks' classic colours (`--map-palette-<harbor|signal|glass>` picks one),
            // `--no-map-declutter` no clusters, `--no-map-walk-time` no distance on the cards
            "--map-pois" | "--no-map-pois" | "--map-places" | "--no-map-places" | "--map-rail-lines" | "--no-map-rail-lines" | "--map-station-icons" | "--no-map-station-icons" | "--map-layers" | "--no-map-layers" | "--map-hide-lines" | "--no-map-hide-lines" | "--map-declutter" | "--no-map-declutter" | "--map-walk-time" | "--no-map-walk-time" | "--map-palette" | "--no-map-palette" | "--map-palette-harbor" | "--map-palette-signal" | "--map-palette-glass" => {}
            // (`--uv0-maps`, `--world-decals`) Phase 3 runtime `F_UV0_MAPS` hero auto-enable & Y-banded world weathering decals (default ON; `--no-*` kill-switches)
            "--uv0-maps" | "--no-uv0-maps" | "--world-decals" | "--no-world-decals" => {}
            // the CC0 set A uses (opt-in in every mode, in no tier and not in the play look): read where the
            // shaders are chosen (models.rs, eo-render cc0.rs `set_a_from_args`) and the rock library loads
            // (`--rock-variety`, eo-landmarks rocks::scan `Switches`)
            s if eo_render::cc0::SET_A_FLAGS.contains(&s) => {}
            "--no-audio" | "--audio-null" => {} // read by audio::AudioRuntime::start
            "--no-photo-mode" | "--photo-bench" => {} // read by photo.rs (and the bench, `--photo-bench`; `--no-dof` is handled by quality::Switches + photo.rs)
            s if a.props2.parse_flag(s) => {}
            // the fleet-v4 car bodies (`--fleet-v4`; off in plain runs and tiers, on in the play look)
            // (`--sf-patrol-sedan`; off by default, in every tier and the play look) the new patrol sedan
            "--sf-patrol-sedan" | "--no-sf-patrol-sedan" => a.sf_patrol_sedan = s == "--sf-patrol-sedan",
            "--fleet-v4" | "--no-fleet-v4" => a.fleet_v4 = s == "--fleet-v4",
            "--studio-cars" | "--no-studio-cars" => a.studio_cars = s == "--studio-cars",
            "--fleet-v5" | "--no-fleet-v5" => a.fleet_v5 = s == "--fleet-v5", // the next road cars (off in plain runs, on in the play look)
            "--walk-in-vehicles" | "--no-walk-in-vehicles" => a.walk_in_vehicles = s == "--walk-in-vehicles", // walk into the city bus (off in plain runs, on in the play look)
            // (`--sf-city-bus`; off by default, in every tier and the play look) the new city bus
            "--sf-city-bus" | "--no-sf-city-bus" => a.sf_city_bus = sf_city_bus(s)?,
            // (`--bus-livery`; off by default, in every tier and the play look) the new city bus's
            // paint schemes (eo-agents bus_livery.rs, eo-render agents_draw.wgsl `// sf:BUS_LIVERY+`)
            "--bus-livery" => eo_agents::bus_livery::set_chosen(Some(eo_agents::bus_livery::Choice::named(&val()?)?)),
            "--no-bus-livery" => eo_agents::bus_livery::set_chosen(None),
            "--lounge" | "--no-lounge" => a.lounge_motions = s == "--lounge",
            // (`--npc-interact`; off by default) interactive play's bumps and car theft (play.rs); nothing here.
            "--npc-interact" | "--no-npc-interact" | "--npc-daily" | "--no-npc-daily" => {}
            // (`--npc-life`; off by default) resident NPC life: routines, cars, stalls, social, props.
            "--vehicle-occupants" | "--no-vehicle-occupants" => a.vehicle_occupants = s == "--vehicle-occupants",
            "--npc-life" | "--no-npc-life" => a.npc = a.npc.relife(s == "--npc-life"),
            // (`--npc-life`; on with it) the residents' dogs as the skinned bulldog on a leash; off: the box dog as before.
            "--npc-dogs" | "--no-npc-dogs" => a.npc.no_dogs = s == "--no-npc-dogs",
            // (`--play` only) accepted here so scripts can pass the switch across modes.
            "--dog-physics" | "--no-dog-physics" => {}
            // (`--pigeons`; off by default) rock-pigeon flocks where rock pigeons live.
            "--pigeons" | "--no-pigeons" => a.pigeons = s == "--pigeons",
            // (`--crows`; off by default) American crow family groups in SF parks & woodland edges with tall tree homes.
            "--crows" | "--no-crows" => a.crows = s == "--crows",
            // (on with the animals) their sounds; off: silent animals, the bank as before.
            "--animal-sounds" | "--no-animal-sounds" => a.animal_sounds = s == "--animal-sounds",
            // (`--npc-fade` / `--no-npc-fade`; on automatically with `--npc-life`, off otherwise)
            "--npc-fade" | "--no-npc-fade" => npc_fade = Some(s == "--npc-fade"),
            // (`--car-rt`; off by default, in every tier and the play look) traced reflections on the
            // near cars' lacquer, glass and bare metal (eo-render agents_rt.wgsl; needs the traced scene,
            // `--glass-rt` or another RT switch, and the cars' own pipelines, `--car-finish`)
            "--car-rt" | "--no-car-rt" => eo_render::agents::set_car_rt(s == "--car-rt"),
            // (`--car-rt-maps`; off by default, in every tier and the play look; with `--car-rt`)
            // the near cars' paint from each car's own traced environment map (eo-render
            // agents_car_rt.rs, agents_rt_maps.wgsl) instead of `--car-rt`'s mirror ray per pixel
            "--car-rt-maps" | "--no-car-rt-maps" => eo_render::agents::set_car_rt_maps(s == "--car-rt-maps"),
            // (`--car-split`; off by default, in every tier and the play look) each car pipeline
            // compiled for the materials its list draws (eo-render agents_car_split.rs; with the
            // cars' own pipelines, `--car-finish`; the same pixels, `--no-car-split`: one module)
            "--car-split" | "--no-car-split" => eo_render::agents::set_car_split(s == "--car-split"),
            // (`--car-glass-master`; off by default, in every tier and the play look; CM5) the
            // windows' light-through by position and body type (eo-render agents_draw.wgsl
            // `// sf:CAR_GLASS+`, with `--car-materials`); off, compiled out, the frame as before
            "--car-glass-master" | "--no-car-glass-master" => eo_render::agents::set_car_glass_master(s == "--car-glass-master"),
            // (`--car-day-glass`; off by default, in every tier and the play look) a cabin lit only
            // through its windows, and windows that show what their ray met (eo-render
            // agents_draw.wgsl `// sf:CAR_DAY_GLASS+`)
            "--car-day-glass" | "--no-car-day-glass" => eo_render::agents::set_car_day_glass(s == "--car-day-glass"),
            // (`--car-fleet-finish`; off by default, in every tier and the play look) the fleet's
            // metallic paint by record, and a finish on any car (car-paint.json `fleet-flakes`)
            "--car-fleet-finish" | "--no-car-fleet-finish" => eo_render::agents::set_car_fleet_finish(s == "--car-fleet-finish"),
            // (`--car-lamp-master`; off by default, in every tier and the play look; CM6) the cars'
            // lamps from their records (eo-render car_lamp_master.rs; `--no-car-lamp-master`: as before)
            "--car-lamp-master" | "--no-car-lamp-master" => eo_render::car_lamp_master::set_car_lamp_master(s == "--car-lamp-master"),
            // (`--car-wheel-master`; off by default, in every tier and the play look; CM7) the
            // wheels from their records and the tyres' maps (eo-render car_wheel_master.rs;
            // `--no-car-wheel-master`: as before)
            "--car-wheel-master" | "--no-car-wheel-master" => eo_render::car_wheel_master::set_car_wheel_master(s == "--car-wheel-master"),
            // (`--car-paint-master`; off by default, in every tier and the play look; CM4) the
            // cars' paint as layers: the lacquer conserving, pigment and flakes, orange peel
            // near the camera, the flakes' glints from every light, the fleet's colours by
            // their sourced shares (eo-render agents_car_paint.rs, eo-agents car_paint.rs)
            "--car-paint-master" | "--no-car-paint-master" => {
                eo_render::agents::set_car_paint_master(s == "--car-paint-master");
                eo_agents::car_paint::set_colour_shares(s == "--car-paint-master");
            }
            // (`--car-surfaces`; on in the play look, off in every tier) leather, cloth and plastic
            // grain from external/vehicle-surfaces (eo-render car_surfaces.rs)
            "--car-surfaces" | "--no-car-surfaces" => eo_render::car_surfaces::set_car_surfaces(s == "--car-surfaces"),
            // (`--car-damage`; on in the play look, off in every tier) the per-car crash
            // record the authoritative contact step writes (eo-player damage.rs; online, the
            // server's, eo-server damage.rs); `--no-car-damage`: nothing measured, kept or sent
            "--car-damage" | "--no-car-damage" => eo_player::damage::set_car_damage(s == "--car-damage"),
            // (`--car-body-shape`; off by default, in every tier and the play look) cars collide
            // as their lower body and cabin, measured on the drawn body (eo-player vehicle/body.rs)
            "--car-body-shape" | "--no-car-body-shape" => eo_player::vehicle::set_body_shapes(s == "--car-body-shape"),
            // (`--car-tyre-slip`; off by default, in every tier and the play look) tyres past their
            // grip: wheels that lock and spin (eo-player vehicle/slip.rs)
            "--car-tyre-slip" | "--no-car-tyre-slip" => eo_player::vehicle::settings::set_tyre_slip(s == "--car-tyre-slip"),
            // (`--car-own-drive`; off by default, in every tier and the play look) each car's own
            // power, gears, drag and top speed (eo-player vehicle/settings.rs)
            "--car-own-drive" | "--no-car-own-drive" => eo_player::vehicle::settings::set_own_drive(s == "--car-own-drive"),
            s if eo_data::drive_next::is_flag(s) => {} // the DRIVE switches, after the loop (drive_switches.rs)
            // (`--crash-drive`; off by default, in every tier and the play look; needs
            // `--car-damage`) a hard crash takes power and bends the front end, and a wrecked
            // traffic car stays in the road with its hazards on (eo-player vehicle/wreck.rs).
            "--crash-drive" | "--no-crash-drive" => eo_player::vehicle::settings::set_crash_drive(s == "--crash-drive"),
            // (`--struck-people`; on) a person whom a car hits slides over the ground and is thrown as
            // far as measured, not metres up (eo-player people_contact.rs, world.rs `ground_edges`).
            "--struck-people" | "--no-struck-people" => eo_player::people_contact::set_struck_people(s == "--struck-people"),
            // (`--struck-joints`; on in the play look, off in every tier; with `--struck-people`) a
            // person whom a car knocks down falls, lies and gets up as a body with joints (eo-player
            // people_joints.rs).
            "--struck-joints" | "--no-struck-joints" => eo_player::people_joints::set_struck_joints(s == "--struck-joints"),
            // who sits in the cars and how the parked ones are hit (agents/parked.rs)
            "--all-drivers" | "--no-all-drivers" => agents::parked::set_all_drivers(s == "--all-drivers"),
            "--parked-knock" | "--no-parked-knock" => agents::parked::set_parked_knock(s == "--parked-knock"),
            "--parked-occupants" | "--no-parked-occupants" => agents::parked::set_parked_occupants(s == "--parked-occupants"),
            // (`--crash-crumple`; on in the play look, off in every tier; needs
            // `--car-damage`) a car folds up against what it hits (eo-player crumple.rs).
            "--crash-crumple" | "--no-crash-crumple" => eo_player::vehicle::settings::set_crash_crumple(s == "--crash-crumple"),
            // (`--crash-sound`; off by default, in every tier and the play look) what the cars
            // strike and scrape is heard (eo-player impacts.rs, eo-audio crash.rs)
            "--crash-sound" | "--no-crash-sound" => eo_player::impacts::set_crash_sound(s == "--crash-sound"),
            // (`--breakaway-props`; off by default, in every tier and the play look) a sign post, a
            // bin or a hydrant gives way to a car that hits it hard enough (eo-player breakaway.rs)
            "--breakaway-props" | "--no-breakaway-props" => props::set_breakaway(s == "--breakaway-props"),
            // (`--solid-traffic`; off by default, in every tier and the play look) trains,
            // cyclists and yard fences a car can hit (eo-player moving_solids.rs)
            "--solid-traffic" | "--no-solid-traffic" => eo_player::moving_solids::set_solid_traffic(s == "--solid-traffic"),
            // (`--car-wear`; off by default, in every tier and the play look) the fleet bodies'
            // baked masks in the car shader, their occlusion on the near cars (eo-render car_wear.rs)
            "--car-wear" | "--no-car-wear" => eo_render::car_wear::set_car_wear(s == "--car-wear"),
            // (`--car-live-look`; off by default, in every tier and the play look) the car shader reads
            // its look constants from the material buffer, so the live editor can change them with no
            // compile (eo-render car_records.rs)
            "--car-live-look" | "--no-car-live-look" => eo_render::car_records::set_live_look(s == "--car-live-look"),
            // (`--car-decals`; on in the play look, off in every tier) the cars'
            // stickers and liveries in the car shader (eo-render car_decals.rs)
            "--car-decals" | "--no-car-decals" => eo_render::car_decals::set_car_decals(s == "--car-decals"),
            // (`--settings-layer <file>`; none by default) settings for one thing, material, place or the
            // world, as the live editor saves them (scoped_settings.rs)
            "--settings-layer" => scoped_settings::load(&val()?)?,
            // (`--car-full`; off by default, in every tier and the play look) the car look
            // switches above together, each one's own switch winning (car_full.rs)
            "--car-full" | "--no-car-full" => car_full::set(raw, s == "--car-full"),
            // (`--supermarket`; off by default) the walkable Bay Market (supermarket.rs).
            "--supermarket" | "--no-supermarket" => a.supermarket = s == "--supermarket",
            // (`--gas-station`; off by default) the hand-built fuel station on 19th Avenue (gas_station.rs).
            "--gas-station" | "--no-gas-station" => a.gas_station = s == "--gas-station",
            // (`--aged-signs` / `--no-aged-signs`) coastal sign-aging shader kill switch (active only with `--gas-station`);
            // the same switch also drives the streetscape's weathered signage, read from the arguments by `aged_signs()`.
            "--aged-signs" | "--no-aged-signs" => a.aged_signs = s == "--aged-signs",
            // (`--site-driveways` / `--no-site-driveways`) surveyed commercial driveway cut kill switch (active only with `--gas-station`).
            "--site-driveways" | "--no-site-driveways" => a.site_driveways = s == "--site-driveways",
            // (`--audio-cues`; off by default) the procedural sound cues (audio.rs).
            "--audio-cues" | "--no-audio-cues" => a.audio_cues = s == "--audio-cues",
            // Universal soft NPC ground contact shadows (default on across all tiers; `--no-people-contact` restores prior output).
            // 13-capsule + local-lamp shadow pass (default on `high`/`hyper`/`--crowd`; `--no-people-capsules` falls back to soft contact).
            // Resolved from `raw` + `a.quality` via `people_ground_switches_from_args` below.
            "--people-contact" | "--no-people-contact" | "--people-capsules" | "--no-people-capsules" => {}
            // (`--people-depth-contact`; opt-in, off by default) the capsules' ground darkening reckoned
            // on the surface the depth shows, after the city pass (eo-render people_contact_depth.wgsl);
            // `--no-people-depth-contact` (or neither) draws the city pass's ground quad as before.
            "--people-depth-contact" | "--no-people-depth-contact" => {}
            // (`--player-stance`; opt-in, off by default) the player's body and a capture's standing
            // subject stand in the crowd's standing repertoire (eo-agents `motion::stance_loop`), a new
            // stance each time the body sets off; `--no-player-stance` (or neither) stands in `idle-a`.
            "--player-stance" | "--no-player-stance" => {}
            // canonical group 22: crowds & pedestrian detail (`--crowd` / `--no-crowd`)
            s if agents::life_switch(s) => {} // `--people-loose`, `--car-street-mix` (agents.rs)
            "--crowd-walls" | "--no-crowd-walls" => a.crowd_walls = s == "--crowd-walls",
            "--crowd" | "--no-crowd" => {
                let on = s == "--crowd";
                agents::CROWD.store(on, std::sync::atomic::Ordering::Relaxed);
                agents::PEOPLE_GROUPS.store(on, std::sync::atomic::Ordering::Relaxed);
                agents::PEOPLE_CROSSWALKS.store(on, std::sync::atomic::Ordering::Relaxed);
                agents::PEOPLE_WINDOWS.store(on, std::sync::atomic::Ordering::Relaxed);
                agents::PEOPLE_STAGGER.store(on, std::sync::atomic::Ordering::Relaxed);
                agents::PEOPLE_EVENING.store(on, std::sync::atomic::Ordering::Relaxed);
                eo_agents::feed::set_personal_space(on);
                eo_render::agents::set_people_shading(on);
                eo_render::agents::set_people_bounce(on);
                eo_render::agents::set_people_lamps(on);
                eo_agents::motion::set_steady_heads(on);
                eo_agents::motion::set_more_idles(on);
                eo_agents::motion::set_realistic_gait(on);
                eo_agents::npc_gait::set_enabled(on);
            }
            "--people-gait" | "--no-people-gait" => {
                eo_agents::motion::set_realistic_gait(s == "--people-gait");
            }
            "--hero-locomotion" | "--no-hero-locomotion" => {
                eo_agents::hero_locomotion::set_enabled(s == "--hero-locomotion");
            }
            "--npc-hero-gait" | "--no-npc-hero-gait" => {
                eo_agents::npc_gait::set_enabled(s == "--npc-hero-gait");
            }
            "--no-hero-motions-cache" => {
                eo_agents::cmu_retarget::set_cache_enabled(false);
            }
            // read by eo_render::hlod::HlodOptions::from_env (`--no-hlod`, etc.)
            s if eo_render::hlod::HlodOptions::FLAGS.iter().any(|(f, _)| *f == s) => {
                if eo_render::hlod::HlodOptions::FLAGS.iter().any(|(f, v)| *f == s && *v) {
                    val()?;
                }
            }
            "--agent-density" => a.agent_density = val()?.parse::<u32>()?.clamp(1, 64),
            // read by `groundscale_flags` (main).
            "--ground-scale" | "--height-scale" | "--people-scale" | "--vehicle-scale" => {
                val()?;
            }
            "--low-camera" | "--default-camera" => {}
            // canonical groups 18 & 26: rear yards (`--yard-detail`), distant tree crowns (`--tree-crowns`) & per-species distant forms (`--species-lod`), applied in `roofs_flags`
            "--yard-detail" | "--no-yard-detail" | "--tree-crowns" | "--no-tree-crowns" | "--species-lod" | "--no-species-lod" => {}
            // the 7th & Harrison underpass dressing (eo-props `underpass`, eo-app underpass.rs), applied in `roofs_flags`
            "--underpass-dressing" | "--no-underpass-dressing" => {}
            "--no-external" => {} // read by `external_flag` (main): the optional sets only from their variables
            // the Golden Gate photo-realism pass's switches, each read by its crate from the command line
            // (the bridges' own are in eo_landmarks::suspension::SWITCHES, above).
            "--no-gg2-camera" | "--no-camera-look" | "--no-scene-meter" | "--no-lamp-photocell" | "--no-night-lift" => {} // read by its crate (the camera)
            "--no-gg2-daylight" | "--no-ground-albedo" | "--no-photo-date" | "--no-cirrus" | "--no-clear-sky-state" | "--no-vol-sky-state" | "--no-measured-aerosol" | "--no-wb-high-sun" => {} // read by its crate (the daylight)
            "--sky-fit" | "--no-sky-fit" => {} // eo-look features::sky_fit (the clear sky inside the CIE clear skies)
            "--overcast-measured" | "--no-overcast-measured" => {} // eo-look features::overcast_measured (no display lift of a dry overcast sky)
            "--overcast-sky-light" | "--no-overcast-sky-light" => {} // eo-look features::overcast_sky_light (under cloud the fill takes the drawn sky's colour)
            "--deck-law" | "--no-deck-law" => {} // eo-look features::deck_law (a dry deck from its optical depth under the CIE overcast law)
            "--spectral-air" | "--no-spectral-air" => {} // eo-look features::spectral_air (the clear air's aerial perspective per colour channel, Koschmieder)
            arg if eo_water::transport::is_switch(arg) => {}
            "--no-water-physics" | "--water-physics" | "--no-gg2-water" | "--no-water-exposure" | "--no-water-current" | "--no-water-ppr-blur" | "--no-beach-profiles" | "--no-water-streak-caps" | "--no-water-far-calm" | "--no-baker-surf" => {} // read by its crate (the water)
            "--no-gg2-ground" | "--no-beach-sand-limit" | "--no-sand-albedo" | "--no-rocks" | "--no-riprap" | "--no-pier-lines" | "--no-ground-steps" | "--no-season-seam" => {} // read by its crate (the shore ground)
            "--no-chinatown" => {} // read once by eo-kit and shared at startup
            "--no-gg2-far" | "--no-far-fallback" | "--no-landmark-far-models" | "--no-far-tree-density" | "--no-presidio-rule" | "--no-far-paint" => {} // read by its crate (the far layer)
            "--no-corridor-traffic" | "--no-deck-walkers" => {} // read by its crate (the corridor traffic)
            "--no-gg2-vegetation" | "--no-coastal-trees" | "--no-ground-cover" => {} // read by its crate (the vegetation)
            "--no-aerial-ground" => {} // read by eo-render (aerial_ground.rs: the open ground's colour from the aerial survey)
            "--no-city-canopy-trees" => {} // read by props/vegetation.rs (park_tree_canopy_ok: the park trees only under the aerial image's canopy)
            "--no-lidar-trees" => {} // read by props/lidar_trees.rs (the hill parks' trees from the lidar, not the greens' lattice)
            "--no-tree-variety" => {} // read by props/lidar_trees.rs (the lidar trees' species by height and crown alone, not each park's own mix)
            "--grove-trees" | "--no-grove-trees" => {} // read by props/grove_trees.rs (the groves' trees as the coastal tree models)
            "--measured-canopy" | "--no-measured-canopy" => {} // read by props/lidar_trees.rs (opt-in: the greens' trees measured from the height map)
            s if s == crate::props::lidar_trees::PARK_FAR_DEDUPE_SWITCH => {} // read by props/lidar_trees.rs (the lidar far cards inside the surveyed park kept, as before)
            "--no-hill-outcrops" => {} // read by eo-landmarks (rocks/hills.rs: the hills' scanned rock faces, stones and cliffs)
            "--no-outcrop-cache" => {} // read by eo-landmarks (rocks/outcrop_cache.rs: the hills' rock placed on the ground read again, its cache written again)
            eo_landmarks::palace::SWITCH | eo_landmarks::palace::CACHE_SWITCH | eo_landmarks::palace::CINEMATIC | eo_landmarks::palace::NO_CINEMATIC
            | eo_landmarks::palace::GARDEN | eo_landmarks::palace::NO_GARDEN
            | eo_landmarks::palace::EVENT_HALL | eo_landmarks::palace::NO_EVENT_HALL | eo_landmarks::palace::NO_APPROACH
            | eo_landmarks::palace::VERGE | eo_landmarks::palace::NO_VERGE => {} // read by eo-landmarks
            eo_render::landmarks::PALACE_LAWN_LAYERS | eo_render::landmarks::NO_PALACE_LAWN_LAYERS => {} // read by eo-render
            eo_render::landmarks::PALACE_TURF_COVER | eo_render::landmarks::NO_PALACE_TURF_COVER => {} // read by eo-render
            eo_render::cine_post::SURFACES | eo_render::cine_post::NO_SURFACES => {} // read by eo-render
            "--no-dolores-park" | "--no-dolores-landmarks" | "--no-dolores-foliage" | "--no-lawn-blades" | "--no-dolores-life" | "--dolores-optics" | "--no-dolores-optics" => {} // read by their crates (Mission Dolores Park 1:1)
            "--no-embarcadero-detail" => {} // read by eo-landmarks (embarcadero_detail.rs) & eo-props (embarcadero_props.rs)
            "--market-street-detail" | "--no-market-street-detail" | "--no-market-street-detail-cache" => {} // read by eo-landmarks & eo-props (Market Street 1:1 corridor)
            "--stockton-tunnel" | "--no-stockton-tunnel" => {} // read by eo-structures, eo-landmarks, eo-props, eo-kit & eo-app (Stockton Tunnel 1:1 corridor)
            "--fillmore-geary-detail" | "--no-fillmore-geary-detail" | "--no-fillmore-geary-detail-cache" => {} // read by eo-landmarks (Fillmore St Bridge & Geary Blvd Underpass 1:1)
            "--underpass-bridge-fix" | "--no-underpass-bridge-fix" => {} // read by eo-structures & eo-street (grade-separated bridge/underpass geometry fix)
            "--no-russian-hill-detail" | "--no-russian-hill-detail-cache" => {} // read by eo-landmarks (russian_hill_detail.rs)
            "--no-filbert-steps" | "--no-filbert-steps-cache" => {} // read by eo-landmarks (filbert_steps.rs: Telegraph Hill Filbert Street Steps 1:1)
            "--corridor-life" | "--no-corridor-life" => {} // read by eo-agents & eo-app (corridor_life.rs: 4-corridor SF street life)
            s if s == eo_landmarks::vegetation::DOLORES_PALM_RECORDS_SWITCH => {} // read by its crates (the Dolores palm rows as their records give them, eo-landmarks and eo-render)
            "--no-deck-ground" => {} // read by eo-data (decks.rs: the roof decks the survey keeps as ground, Moscone South's, down to the streets' grade)
            "--no-real-stature" => {} // read by eo-data (stature.rs: the drawn adults at their authored size)
            "--no-city-relief" => {} // read by eo-render (terrain_detail.rs `cooked`: the hill builder's 2 m relief over the city's hills)
            "--no-city-planting" => {} // read by props/vegetation.rs (the hill builder's planting map)
            s if s == crate::props::vegetation::CITY_LITHOLOGY_SWITCH => {} // read by props/vegetation.rs (the rock by the city's bedrock map)
            s if s == eo_landmarks::vegetation::CITY_GRASS_SWITCH => {} // read by its crate (the city's annual grassland canopy, props/vegetation.rs passes it on)
            // the round-3 tracks' switches: one list per track, each in a file the track owns (read by its crate)
            s if eo_render::pace::GG3_SWITCHES.contains(&s) => {} // read by its crate (the frame budget; --no-gg3 every track's roll-up)
            s if s == eo_render::CityClasses::SWITCH => {} // read by its crate (the city pass's classes, one pipeline each)
            s if s == eo_render::CityGlass::SWITCH => {} // read by its crate (opaque glass stays in the general class)
            s if s == eo_render::VolumeClasses::SWITCH => {} // read by its crate (the general and street classes split by the interior volumes)
            s if s == eo_render::counted::MotionBounds::SWITCH => {} // read by its crate (the count emulation's motion-aware bounds)
            s if s == eo_render::probe::ProbeFaceCounts::SWITCH => {} // read by its crate (the count emulation's probe faces drawn to their count pass)
            s if s == eo_render::counted::CutWindow::SWITCH => {} // read by its crate (the count emulation's fresh read-back window on a cut)
            s if s == eo_render::counted::TurnMemory::SWITCH => {} // read by its crate (the count emulation's memory of the views a fast turn returns to)
            s if s == eo_render::look::RecoveryCascades::SWITCH => {} // read by its crate (the count recovery's shadow cull of every cascade)
            s if eo_render::shadow_merge::SWITCHES.contains(&s) => {} // read by its crate (one pass per sun cascade)
            s if eo_render::ao_chain::SWITCHES.contains(&s) => {} // read by its crate (the occlusion passes without their copies)
            s if eo_render::sky::POST_MRT_SWITCHES.contains(&s) => {} // read by its crate (the resolve writes the post target itself)
            s if eo_render::icb_draws::SWITCHES.contains(&s) || eo_render::icb_draws::RAY_SWITCHES.contains(&s) || eo_render::icb_draws::COLOUR_SWITCHES.contains(&s) => {} // read by eo-render (icb_draws.rs)
            s if s == eo_render::counted::OverflowWindow::SWITCH => {} // read by its crate (an overflow outside a cut recovers from the read-back window)
            s if s == eo_render::sky::UndergroundCull::SWITCH => {} // read by its crate (underground station exterior-pass culling)
            s if s == eo_render::alloc::VmBlocks::SWITCH => {} // read by its crate (macOS: blocks of 1 MiB and more from the VM)
            s if eo_look::season::SWITCHES.contains(&s) => {} // read by its crate (the photo dates, season and sky)
            s if eo_look::features::GG3_SWITCHES.contains(&s) => {} // read by its crate (the colour and camera)
            s if eo_landmarks::vegetation::GG3_SWITCHES.contains(&s) => {} // read by its crate (the coastal vegetation)
            s if eo_landmarks::vegetation::GRASS2_SWITCHES.contains(&s) => {} // read by its crate (the second grass pass)
            s if eo_landmarks::vegetation::GRASS3_SWITCHES.contains(&s) => {} // read by its crate (the third grass pass)
            s if eo_landmarks::vegetation::PLANT_DETAIL_SWITCHES.contains(&s) => {} // read by its crate (the near-plant detail pass)
            "--open-scrub" => {} // read by eo-render (vegetation_models::open_scrub)
            "--sward-light" | "--no-sward-light" => {} // read by eo-render (lawn_blades_sward_light.rs)
            "--one-lawn" | "--no-one-lawn" => {} // read by eo-render (one_lawn.rs)
            s if eo_render::props_leaf_vein::SWITCHES.contains(&s) => {} // read by its crate (the leaves' venation programs)
            s if s == eo_landmarks::park_verge_life::NO_SWARD_PARK_MAP_SWITCH => {} // read by its crate (with --turf-sward, the park's open lawn in the sward's lawn map)
            s if eo_landmarks::flora::FLORA_SWITCHES.contains(&s) => {} // read by its crate (the flora pass)
            s if eo_landmarks::flora2::FLORA2_SWITCHES.contains(&s) => {} // read by its crate (the second flora pass)
            s if eo_landmarks::features::GG3_SWITCHES.contains(&s) => {} // read by its crate (the terrain surface)
            s if eo_landmarks::hill_rock::SWITCHES.contains(&s) => {} // read by its crate (the scanned rock; --no-hill-rock)
            s if s == eo_structures::NO_JOIN_WARM_SWITCH => {} // read by its crate (stage A6's probe streets build each solve's tiles as they are read)
            s if s == eo_data::tables::NO_LIVE_DATA_SWITCH => {} // read by its crate (every data table from the binary's built-in copy)
            s if s == eo_structures::NO_FIRST_SOLVE_WARM_SWITCH => {} // read by its crate (stage A6's first solve builds its tiles as it reads them)
            s if eo_water::switches::GG3_SWITCHES.contains(&s) => {} // read by its crate (the surf and bathymetry)
            s if s == eo_render::water::SEA_EASE_SWITCH => {} // read by its crate (a new sea plan eased in)
            "--dynamic-lighting" | "--no-dynamic-lighting" | "--cluster-geometry" | "--no-cluster-geometry" => {}
            "--virtual-geometry" | "--no-virtual-geometry" | "--shared-geometry" | "--no-shared-geometry" => {}
            "--nanite-pages" | "--no-nanite-pages" | "--nanite-lod" | "--no-nanite-lod"
            | "--nanite-foliage" | "--no-nanite-foliage"
            | "--nanite-groves" | "--no-nanite-groves"
            | "--grove-transmission" | "--no-grove-transmission"
            | "--grove-ovate" | "--no-grove-ovate"
            | "--nanite-city" | "--no-nanite-city" => {}
            "--light-field" | "--no-light-field" => {} // quality.rs `apply_light_field`
            "--cluster-cache" | "--no-cluster-cache" | "--cluster-view" | "--no-cluster-view" => {}
            "--light-samples" | "--no-light-samples" => {}
            "--sync-capture" | "--no-sync-capture" => {}
            "--capture-lock" | "--no-capture-lock" => {} // read by bench/shots.rs (a shot's packs from empty arenas, its people built step by step)
            "--enclosed-light" | "--no-enclosed-light" => {}
            "--source-lighting" | "--no-source-lighting" => {}
            "--rt-interior-emitters" | "--no-rt-interior-emitters" => {}
            "--lamp-ownership" | "--no-lamp-ownership" | "--far-lamp-photometry" | "--no-far-lamp-photometry" => {}
            "--pool-return" | "--no-pool-return" | "--cluster-fit" | "--no-cluster-fit" | "--true-lamp-colour" | "--no-true-lamp-colour" => {}
            "--visible-bounce" | "--no-visible-bounce" => {}
            "--sky-transport" | "--no-sky-transport" | "--shadow-grain" | "--no-shadow-grain" => {}
            "--gi-visibility" | "--no-gi-visibility" => {}
            "--contact-visibility" | "--no-contact-visibility" => {} // read in models.rs (the shader feature; the traced pass is made with it)
            "--night-sky" | "--no-night-sky" => {} // read in models.rs (the shader feature)
            "--cache-precision" | "--no-cache-precision" | "--cache-visibility" | "--no-cache-visibility" => {}
            "--stable-shadows" | "--no-stable-shadows" => {}
            "--daylight-highlights" | "--no-daylight-highlights" => {}
            "--shade-tone" | "--no-shade-tone" => {}
            "--continuous-surfaces" | "--no-continuous-surfaces" => {}
            "--cladding-finish" | "--no-cladding-finish" | "--cladding-flood" | "--no-cladding-flood" => {}
            s if eo_render::water::WATER_REPROJECTION_SWITCHES.contains(&s) => {}
            s if eo_render::cc0::PLANET_ROOF_LAP_SWITCHES.contains(&s) => {}
            s if eo_render::water::UNDERWATER_FX_SWITCHES.contains(&s) || eo_render::water::UNDERWATER_FX_OPT_IN.contains(&s) => {} // read by its crate (the underwater light and effects)
            s if eo_landmarks::suspension::GG3_SWITCHES.contains(&s) => {} // read by its crate (the bridge finish)
            s if eo_render::shade_fix::SWITCHES.contains(&s) => {} // read by its crate (`--shade-fix`: the traced sun shadow only darkens)
            s if eo_render::rt_scene::RT_CANOPY_SWITCHES.contains(&s) => {} // read by its crate (`--rt-canopy` / `--no-rt-canopy`)
            s if eo_render::rt_scene::RT_UNDERGROUND_SWITCHES.contains(&s) => {} // read by its crate (`--rt-underground` / `--no-rt-underground`)
            s if eo_render::rt_scene::RT_EMISSIVE_BOUNCE_SWITCHES.contains(&s) => {} // read by its crate (`--rt-emissive-bounce` / `--no-rt-emissive-bounce`)
            s if eo_render::rt_match::SWITCHES.contains(&s) => {} // read by its crate (`--rt-scene-match`: the traced scene holds what is drawn)
            s if eo_render::lawn_blades::sward::LAWN_MIX_SWITCHES.contains(&s) => {} // read by its crate (`--lawn-mix`; play look sets it via PlayGlobals)
            s if eo_render::lawn_blades::sward::LAWN_KINDS_SWITCHES.contains(&s) => {} // read by its crate (`--lawn-kinds`; play look sets it via PlayGlobals)
            s if eo_render::lawn_blades::sward::LAWN_PHOTOREAL_SWITCHES.contains(&s) => {} // read by its crate (`--lawn-photoreal`; play look sets it via PlayGlobals)
            s if eo_render::props_lib2::FOLIAGE_PHOTOREAL_SWITCHES.contains(&s) => {} // read by its crate (`--foliage-photoreal`; play look sets it via PlayGlobals)
            s if eo_landmarks::ground_cover::CORRIDOR_GRASS_SWITCHES.contains(&s) => {} // read by its crate (`--corridor-grass`; play look sets it via PlayGlobals)
            s if eo_props::vlog_street_props::SWITCHES.contains(&s) => {} // read by its crate (`--vlog-street-assets`; play look sets it via PlayGlobals)
            s if eo_assets::street_props_4k::SWITCHES.contains(&s) => {} // read by its crate (`--street-props-4k`; play look sets it via PlayGlobals)
            s if eo_render::front_yard::SWITCHES.contains(&s) => {} // read by its crate (`--frontage-paths`; play look sets it via PlayGlobals)
            s if eo_street::options::REAL_SWITCHBACKS_SWITCHES.contains(&s) => {} // read by its crate (`--real-switchbacks`; play look sets it via PlayGlobals)
            s if eo_render::optics_pbr::SWITCHES.contains(&s) => {} // read by its crate (`--optics-pbr`; play look sets it via PlayGlobals)
            s if eo_render::pbr_pipeline::SWITCHES.contains(&s) => {} // read by its crate (Priorities 2-8 PBR & geometry pipeline)
            s if s == eo_render::pbr_pipeline::TEXTURE_POOL_MB_SWITCH => { val()?; }
            s if crate::ROAD_REVIEW_SWITCHES.contains(&s) => {}
            s if crate::SURFACE_OVERRIDES.contains(&s) => {}
            s if site_options::SWITCHES.contains(&s) => {}
            s if models::street_detail_switch(s) => {}
            s if eo_landmarks::suspension::AGING_SWITCHES.contains(&s) => {} // read by its crate (the Golden Gate's aging)
            // (`--rt-contact`; off by default, in no tier nor the play look) traced contact grounding.
            "--rt-contact" | "--no-rt-contact" => a.look.rt_contact = s == "--rt-contact",
            "--segments" => a.segments = Some(val()?.split(',').map(|s| s.trim().to_string()).collect()),
            // (bench only, VEGETATION-PLAN V0) every frame refreshes sun cascade C (0, 1 or 2) alone,
            // for every caster (eo-render look.rs `refresh_mask`); checked after the loop
            "--one-cascade" => {
                let v = val()?;
                let c: usize = v.parse().ok().filter(|&c| c < eo_look::shadow::CASCADES).ok_or_else(|| anyhow::anyhow!("--one-cascade takes a sun cascade 0..{}, not {v}", eo_look::shadow::CASCADES - 1))?;
                a.perf.one_cascade = Some(c);
            }
            // occlusion / hitch
            "--no-occlusion" => a.perf.occlusion = false,
            "--occlusion-check" => a.perf.occlusion_check = true,
            "--no-thread-priority" => a.perf.thread_priority = false,
            "--no-settle-pace" => a.perf.settle_pace = false,
            "--worst-frames" => a.perf.worst_frames = val()?.parse()?,
            "--check-max" => a.perf.check_max = true,
            "--no-upload-ring" => a.perf.upload_ring = false,
            "--no-submit-pacing" => a.perf.submit_pacing = false,
            "--no-view-detail" => a.perf.view_detail.enabled = false,
            "--view-margin-deg" => a.perf.view_detail.margin_deg = val()?.parse()?,
            "--view-predict-s" => a.perf.view_detail.predict_s = val()?.parse()?,
            "--view-hold-s" => a.perf.view_detail.hold_s = val()?.parse()?,
            "--pace" => {
                a.perf.pace = match val()?.as_str() {
                    "realtime" => Pace::Realtime,
                    "60hz" => Pace::Hz60,
                    "all-60hz" => Pace::All60,
                    "none" => Pace::None,
                    other => anyhow::bail!("--pace realtime|60hz|all-60hz|none, not {other}"),
                }
            }
            "-h" | "--help" => {
                println!(
                    "Earth Online native client (see native/README.md for full documentation)\n\
\n\
Modes:\n\
  eo-app                                 Windowed free-fly camera\n\
  eo-app --sf-street-profiles --pavement-distress    SF surfaces and report-based wear preview\n\
  eo-app --shader-lab                    Orbit materials, Tab city views, 1/2/3 light, M smoke\n\
  eo-app --play [switches]               Interactive player (on foot + driving, High tier + full AAA stack)\n\
  eo-app --ui [switches]                 Interface shell (title, settings, HUD, pause, map)\n\
  eo-app --connect ADDR|local [switches] Online multiplayer client (--name, --spawn, --net-bench, --net-capture, --net-shots)\n\
  eo-app --bench [switches]              Offscreen 1920x1080 timing run (--check-budget, --check-max, --budget-ms MS)\n\
  eo-app --shots FILE.json --out DIR     Settled offscreen PNG captures + JSON manifests (--shots-only, --settle-timeout)\n\
  eo-app --scene-cards --out DIR         Eight visual-gate scene cards at 2560x1440 (--card8-fps, --card8-seconds, --card8-speed)\n\
  eo-app --scale-card --out DIR          The scale check card: six stills with rulers against real and surveyed sizes (--scale-card-at, --scale-card-tolerance, --scale-card-pin, --scale-card-match)\n\
  eo-app --clip FILE.json --out DIR      Moving 60 Hz camera-path frame sequences\n\
  eo-app --capture-ui SCREEN --out DIR   Offscreen UI captures (title|loading|pause|settings|hud|map|all)\n\
  eo-app --ui-bench                      UI frame-time benchmark (HUD <= 0.3 ms, menus <= 1.0 ms)\n\
  eo-app --audio-render all --out DIR    Offline audio mix renderer (no GPU or audio device)\n\
  eo-app --photo-bench                   Photo mode pass timing benchmark\n\
\n\
Quality tiers (--quality low|medium|high|hyper; default medium, explicit switches override the tier):\n\
  low     8.0 ms budget  (--shadow-map 2048, --no-ssr, --no-contact-shadows, --sky-quality low, --no-ao, --no-shafts, --no-bloom)\n\
  medium 10.0 ms budget  (default street look: --grime 1, --stand-ins, --surveyed-furniture, --tree-basins)\n\
  high   16.6 ms budget  (--cascade-blend, --far-shadows 1, --ambient-volume 1, --light-shadows 16, --headlight-shadows 2,\n\
                          --lit-fog 1, --god-rays, --marine-fog, --smooth-time, --shadow-slope-bias, --grime 1, --street-life 1,\n\
                          --photo-finish 1, --facade-clutter 1, --shop-light 1, --neon-lights, --car-detail 1, --look cinematic,\n\
                          --water-detail, --aaa-buildings, --street-pbr, --wet-surfaces, --rear-lamps, --signal-spill,\n\
                          --vehicle-signal-lights, --night-photometry, --lit-rooms, --room-depth, --office-floors,\n\
                          --lamp-bounce, --lamp-units, --luminaires, --tsr, --taa-polish, --aniso-16x, --procedural-aa,\n\
                          --rcas, --auto-exposure-v2, --dof, --motion-blur, --bloom-karis, --motion-vectors)\n\
  hyper  33.3 ms budget  (high at level 2, --shadow-map 4096, --sky-quality high, --probe-grid 2, --light-shadows 48, --light-shadow-moving)\n\
\n\
Live flag controller (CLI, MCP changes.flags and the in-game F2 Flags panel):\n\
  --flags on|off|toggle  Set or toggle every live sky flag (same as MCP changes {{\"flags\": ...}})\n\
  --flags-prefix PREFIX  Restrict --flags to live names or CLI parameters starting with PREFIX (cloud, lamp, wet, all)\n\
  --no-flags             Same as --flags off; --flags-on / --flags-off / --flags-toggle are short forms\n\
  Actual parameter forms of the live flags work too: --clouds / --no-clouds, --fog / --no-fog, --contact-shadows / --no-contact-shadows, ...\n\
\n\
Canonical feature groups (each has --<group> and --no-<group> kill switches):\n\
  Lighting & Sky:\n\
    --soft-shadows       Soft sun penumbra & distant shadow refinements (--shadow-slope-bias, --cascade-blend, --far-shadows)\n\
    --screen-gi          Screen-space GI, sun bounce, albedo AO, occluder light & sky dome env (--ambient-volume, --probe-grid)\n\
                         (--bounce-color, opt-in: the sun bounce in each sunlit wall's own colour, from the far sun map's albedo layer)\n\
    --volumetric-clouds  Deep volumetric cloudscape & cloud depth haze (--cloud-sculpt, --spectral-sky, --god-rays, --marine-fog, --fog, --shafts)\n\
    --weather-fx         Physical rain splashes, standing puddles, wind sway & wet driving physics\n\
    --wet-surfaces       Porous wet darkening, rut ponding, screen reflections & wet tail-lamp streaks (--wet [0..1] / --no-wet)\n\
    --night-photometry   Night photometry, lamp bounce, urban sky, office floors, luminaires & lit windows (--shop-light, --neon-lights, --light-shadows, --lit-fog)\n\
    --phys-sky           Physical atmosphere, aerial-perspective LUT & canyon sky visibility\n\
  World & Streets:\n\
    --structures         Grade-separated roads (freeways, ramps, road bridges; client/server handshake switch)\n\
    --tunnels            Tunnel bores & portals (requires --structures; client/server handshake switch)\n\
    --bridge-detail      Golden Gate & Bay Bridge architectural detail preview\n\
    --aaa-buildings      AAA building & skyline shaders, facade detail & glazing (--kit-detail, --facade-clutter)\n\
    --stucco-variety     Stucco row houses vary their fronts within their style, house to house (off in all presets)\n\
    --kit-relief         Kit roofs and copings in relief: plant as equipment on curbs, flashing, drips and bevels (off in all presets)\n\
    --wall-palette-v2    The stucco wall palette measured from the street: fewer near-white rows (off in all presets)\n\
    --stucco-storey-heights Stucco rows as tall as SF Planning's measured garage + living storey + roof zone (on; --no-stucco-storey-heights: the old stack)\n\
    --real-doors         Door leaves at least the standard 2.03 m; base plinths stop at doors, garages & shop fronts (on; --no-real-doors: as before)\n\
    --front-walk-floor   Kit floors raised to the walk beside their front; front yards paved to the facade; foundation slabs (on by default)\n\
    --enterable-houses   In --play, walk into the kit's houses: the front door swings open as you reach it; with it --house-plans [id,id...] lays the rooms out from floor-plan templates (off in all presets; --no-enterable-houses, --no-house-plans)\n\
    --open-windows       Some windows stand open, by weather, hour and use; needs --real-windows (off everywhere; --no-open-windows)\n\
    --insect-screens     Insect screens over many homes' windows; needs --real-windows (off everywhere; --no-insect-screens)\n\
    --window-joinery     Window frames, putty and mullions filtered to the pixel at any distance (off everywhere; --no-window-joinery)\n\
    --pane-weather       Rain on window glass, and condensation inside it (off everywhere; --no-pane-weather)\n\
    --tower-glass        A tower's glass in its own facade's storeys, panes and rooms (off everywhere; --no-tower-glass)\n\
    --reflected-city     Mirrors show the far city's own buildings, from 400 m to 1.5 km (off everywhere; --no-reflected-city)\n\
    --facade-sun         Sunlight that towers' glass throws on the street; needs --tower-glass and --real-windows (off everywhere; --no-facade-sun)\n\
    --indoor-white       The camera adapts to a room's warm lamps; needs --white-balance (off everywhere; --no-indoor-white)\n\
    --cafe-life          A cafe's guests meet, talk, look at a phone and look up (off everywhere; --no-cafe-life)\n\
    --window-view        Keep the street behind a window visible from a room by day (off everywhere; --no-window-view)\n\
    --lamp-glow          A lamp's face glows at night and shows in mirrors (on everywhere; --no-lamp-glow)\n\
    --window-habits      Lamps, blinds and screens behind windows by the hour (off everywhere; --no-window-habits)\n\
    --furnished-rooms    the lived-in rooms behind windows: homes at their own size, lit by their own lamps, at twice the detail (off everywhere; --no-furnished-rooms)\n\
    --room-glass         small glass in a room with windows mirrors the room by a ray, not the open sky (off everywhere; --no-room-glass)\n\
    --room-pixels        the rooms behind glass are filtered for this frame's pixels and lens, not for 1080 rows (off everywhere; --no-room-pixels)\n\
    --indoor-meter       One camera meter for every interior, shop, home, garage or station, at any hour (off everywhere; --no-indoor-meter)\n\
    --walk-in-shops      Cafes with staff and guests to walk into, where a shop's plan fits its building; with --enterable-houses --house-plans and --npc-life (off everywhere; --no-walk-in-shops)\n\
    --row-front-floor    Kit floors, clutter, shop lights and back yards find a stucco row's front by its own frame (on by default)\n\
    --front-yards        Front yards paved to the facade at the walk's level, dressed with driveways, entry paths, beds and lawns (on by default; needs --front-walk-floor)\n\
    --ground-level       Houses that meet their street: the frontage stops at the outline, front yards drawn from the house's planned front (the walk's concrete before doors, a lawn or bed elsewhere, nothing before shops), stucco storeys in a real band (off by default; yards need --front-walk-floor and --front-yards)\n\
    --plan-yard-ground   A house plan's yard is drawn with the ground the plan gives it: lawn, soil, paving, deck; with --house-plans and --yard-detail (off by default; --no-plan-yard-ground: the open ground)\n\
    --full-bay-openings The wall behind a stucco row's bay window opens up to its glass's head (off by default; --no-full-bay-openings: 2.46 m)\n\
    --stucco-front-profile A stucco row house's bay window over the street wall ends in a moulded band instead of a plain slab, and its open front stair has no stub piers beside it (off by default; --no-stucco-front-profile: as before)\n\
    --bevel-free-edges Only the edges of a building's boxes that nothing touches are bevelled, no grooves where two meet in one wall; with --edge-bevel (off by default; --no-bevel-free-edges: every edge)\n\
    --smooth-doors Doors whose finish is a siding's scan are drawn in smooth paint of the same colour (off by default; --no-smooth-doors: as before)\n\
    --low-frontage-floor A building that also fronts a street a storey or more below its chosen front, where its address or the lidar ground puts it on that street, stands on the lower street: front, floor and shop ground there (off by default; --no-low-frontage-floor: as before)\n\
    --street-dress       A kerb cut and driveway apron at every kit garage or loading door facing a street; parked cars keep off them (off in all presets)\n\
    --street-pbr         Physically based street surfaces, aggregate, setts, walk relief & wear (--road-wear, --pavement-age, --grime, --street-life)\n\
    --street-survey      Surveyed street geometry: tapers, bikeways, parking & midblock crossings (--street-tapers, --bikeways, --survey-parking, --midblock-crossings)\n\
    --market-brick       Market Street's surveyed red brick herringbone footways, The Embarcadero to Octavia (on in the play look)\n\
    --one-ground         One ground height: streets on the surveyed ground (no 0.34 m fill), the carpet held under the gutter, the street ground held to the walk round buildings (no moat), seats on the drawn ground (opt-in; --no-one-ground: as before)\n\
    --no-road-seams      Every run drawn whole at its own datum (eo-street seams; on by default)\n\
    --no-walk-yield-strict  Junction walks yield as before the strict rule (on by default)\n\
    --no-junction-ground Junction pads and corners level between their mouths, not following the ground (on by default)\n\
    --no-wall-coping     Retaining walls behind walks without their coping (on by default)\n\
    --no-street-ground   No 2 m street ground round the streets: the 8 m carpet only (on by default)\n\
    --no-street-islands  No kerbed islands inside road rings (on by default)\n\
    --no-cut-slopes      No graded cut slope behind a walk cut into a hill (on by default)\n\
    --street-relief      With --one-ground: the measured ground behind a walk cut into a hill (the survey and the cooked 2 m relief of the 1 m DEM), not the inferred 1V:1.5H cut slope (opt-in; --no-street-relief: as before)\n\
    --smooth-curb-step   Smooth angled pedestrian curb traversal without jumping (opt-in; --no-smooth-curb-step)\n\
    --jump-assist        In --play: coyote time and a jump buffer on foot, a Jump still starting just after walking off a kerb or ledge and a Jump pressed just before landing starting on landing (opt-in; --no-jump-assist: as before; no effect with --connect)\n\
    --camera-feel        In --play: the car, bicycle and boat camera trails turns, rides a spring over bumps and stops, and aims ahead by speed and steering; trauma screen shake from hard landings and vehicle impacts (the play look has the trail and springs without the shake; --camera-feel adds it; --no-camera-feel: the camera as before)\n\
    --no-head-bob        In --play first person: the head stays still as you walk (the play look moves it with the steps; --head-bob restores)\n\
    --no-camera-shake    With --camera-feel: no screen shake (a comfort choice); the lag and look-ahead stay (--camera-shake restores)\n\
    --no-real-time-clock In --play: the world clock (water, clouds, escalator steps) advances 1/60 s a frame as before, not by the real frame time\n\
    --sidewalk-blend     Automatic walkable sidewalk-to-ground blending & urban plaza stitching (opt-in; --no-sidewalk-blend)\n\
    --surveyed-frontages  Per-side widths and sidewalk connections to nearby walls with --streetscape (opt-in, --no-surveyed-frontages)\n\
    --bike-separators    Surveyed cycle buffer posts and stripes with --surveyed-frontages --bikeways (--no-bike-separators)\n\
    --driveway-cuts      3D depressed driveway, drive-through, and parking-lot curb cuts in --streetscape (opt-in; --no-driveway-cuts)\n\
    --no-auto-merge      With --streetscape: disable Phase I safe near-miss endpoint auto-merging (--auto-merge restores)\n\
    --no-procedural-signs With --streetscape: disable procedural S7/eo-props traffic sign fill (--procedural-signs restores)\n\
    --no-streetscape-traffic-laws With --streetscape: disable streaming StreetContract traffic laws into eo-sim (--streetscape-traffic-laws restores)\n\
    --no-streetscape-look With --streetscape: disable auto-enabled layout-driven AAA street PBR, real paving, matte lane paint, market brick, lit wires & wet taillight streaks (--streetscape-look restores)\n\
    --aged-signs         Physically grounded weathered traffic, street-name & storefront signage (`SF_AGED_SIGNS`, auto-on with --streetscape + --streetscape-look; --no-aged-signs disables)\n\
    --streetscape-far-lod With --streetscape: cook every tile's far/coarse street levels from eo-streetscape at startup (opt-in, slow; --no-streetscape-far-lod)\n\
    --no-kit-wall-feet   With --streetscape: the fronts' base courses stop at the floor as before, not carried 0.65 m below it (--kit-wall-feet: on without --streetscape)\n\
    --no-signal-corridor-finishes With --streetscape: every signal pole's finish by the 48 m hash, no corridor boxes (--signal-corridor-finishes: on without it)\n\
    --no-fit-name-blades With --streetscape: a mast arm's name sign too long for its gap is left off, not scaled to fit (--fit-name-blades: on without it)\n\
    --no-sign-art-fallback With --streetscape: without the official sign art no arm name signs, not the procedural fallback (--sign-art-fallback: on without it)\n\
    --pad-cap-hull       A junction holds the ground carpet down only under its pad, not over the disc to its farthest mouth (opt-in: it lifts the ground over Octavia Boulevard at Market Street)\n\
    --no-far-walk-yield  The far and coarse street levels draw every walk whole again, also where the near level yields or narrows it (walks over other paving past ~220 m)\n\
    --no-streetscape-level-sections With --streetscape: paving follows the hillside under each vertex again (roads tilted across), not laid level from its centreline ground\n\
    --no-streetscape-close-kerbs With --streetscape: kerb tops left open over the carriageway (corner returns, ramp flanks) keep no kerb face again\n\
    --no-streetscape-apron-ownership With --streetscape: frontage aprons and banks behind facing walks run on over each other again (two levels on one point)\n\
    --streetscape-verge-banks With --streetscape: ground falling away behind a walk gets an earth bank where it fits, not the coping cap and concrete wall (opt-in)\n\
    --no-streetscape-paint-over With --streetscape: green bike crossings drawn as a second carriageway sheet 6 mm over the datum again (under the junction asphalt between their corners), and markings lifted over the asphalt at their corners only\n\
    --real-paving        3-tier real-life street, sidewalk, plaza, and curb 4K CC0 paving materials (opt-in; --no-real-paving)\n\
    --switchback-streets Universal Z-style serpentine switchback roadways, curved retaining walls & teardrop terraces in --streetscape (opt-in; --no-switchback-streets)\n\
    --lot-surface        The open-air car parks drawn as paving with surveyed stall rows and the CBC's accessible spaces (opt-in; --no-lot-surface)\n\
    --no-lot-oil         With --lot-surface: no oil drips under the stalls\n\
    --lot-cars           With --lot-surface: parked cars in the lots' stalls (opt-in; --no-lot-cars)\n\
    --garage-structures  The city's multi-storey garages as open-deck parking structures: decks, columns, open bays, entrances (opt-in)\n\
    --no-garage-excavation  With --garage-structures: leave the terrain inside the garages' footprints (the excavation off)\n\
    --garage-lights  With --garage-structures: the decks' luminaires, lit at all hours to the CBC egress minimum (opt-in)\n\
    --no-garage-deck-fill  With --garage-lights: no deck fill (the decks past the near luminaires' reach, and those seen from the street, unlit)\n\
    --no-garage-enclosure  With --garage-lights: unattenuated outdoor ambient inside garage storeys (no open-side enclosure scale)\n\
    --no-garage-cinematic  With --garage-structures / --garage-lights: disable the cinematic garage lookdev pass (directional open-bay sidelight, motivated LED pools + soffit wash, burnished concrete roughness & saw-cut joints, 4 mm near-field contact AO, and zero-lift indoor glare)\n\
    --no-garage-grime      With --garage-structures: disable aged concrete cracking, mortar patches, rust/efflorescence leaks, seepage puddles, floor drain grates, flaking traffic paint, lobby chewing gum, weathered steel bollards/bins, 3D wind-trap litter, column corner guards, fire cabinets, clearance bars, and convex ramp mirrors\n\
    --ref-lookdev          Opt-in real-world reference-matched lookdev pass (Docs/GAME-REF-AUDIT.md): night garage ceiling falloff & moody exposure, anisotropic linear-LED grazing floor sheen, brushed metallic stainless lift doors/bins, warm California precast concrete & midday headroom, and tight near-field contact AO (--no-ref-lookdev off; default off)\n\
    --no-garage-deck-finish  With --garage-structures: the decks in the roof membrane they first took, unpainted (no bare concrete, no stall lines)\n\
    --no-garage-floor        With the deck finish: restore the earlier worn-concrete floor scan (#8f8b84, flat-roof seams included) instead of dirty concrete with mottle and oil pools\n\
    --no-garage-floor-decals With the garage floor: omit per-garage directional aisle tyre tracks and stall-centered oil drips from the decal grid (falls back to cell-grid oil pools)\n\
    --no-garage-patina       With --garage-structures: disable interior painted-concrete patina (column base grime, scuffs, soffit formwork mottling, worn stall paint, and suppression of exterior precast V-grooves)\n\
    --no-garage-arrows       With the deck finish: no direction arrows in the decks' drive aisles (the approved garage-aisle-arrows: CA MUTCD's 18 ft Type I arrow on the aisle's centre line, one each way near its upstream end)\n\
    --no-garage-pillars      With --garage-structures: the plan's own column grid (some in the aisles) and white paint instead of columns along the aisles' edges at the stall lines, and where a garage is photographed its line colour and its levels' column colours\n\
    --no-garage-bays         With the surveyed paint: no car-share or reserved bays marked (833 Mission St: four green car-share bays by the main entrance, twelve reserved on decks 1 and 2 by the entrances; their words stencilled 12 in)\n\
    --no-garage-recorded-levels  With --garage-structures: a garage's decks from its height again where only the area guesses it (9 decks for any garage over 2,600 m2), not from its surveyed or recorded storeys (833 Mission St: 6 and the roof)\n\
    --no-garage-cores        With --garage-structures: no stair or elevator cores (the towers set in each garage's longest wall, their doors on every deck, a headhouse over the roof)\n\
    --no-garage-ceiling      With --garage-structures: the slab's underside in the deck's concrete and no beams, pipes or conduit under it (the built ceiling: each column's downstand beam across its stall rows, a run of pipes on hangers along each aisle, the luminaires' conduit)\n\
    --no-map-pois           The pause map and the HUD radar without the garages' marks (with --garage-structures), the railway's stations (with --subway) and rail lines, nor the pause map's places and layer toggles\n\
    --no-map-places         The pause map without its places built by hand (the landmarks this run builds, a fuel station: a badge and a name each, a click marks it and its teleport); the other marks as they are\n\
    --transit-stops         The street-running rail stops: each mapped streetcar / light-rail boarding island of the corridor as a kerbed concrete island at the city's standard curb height, matched to the transit feeds' rail stops (opt-in; off: no island, as before)\n\
    --no-map-rail-lines     The map's railway as before: only the tunnel ways (with --subway), BART blue and the rest Muni red, not every line of the city in its own colour (BART, Muni Metro, streetcar, cable car, Caltrain)\n\
    --no-map-station-icons  The pause map's stations as dots, as before, not train badges in their lines' colours\n\
    --no-map-layers         No layer toggles on the pause map (Landmarks, Stations, Transit lines, Parking, Fuel, each with its count, and the lines' key): every mark drawn, as before\n\
    --no-map-hide-lines     The map's transit lines shown from the start, not hidden until the player shows them\n\
    --map-palette-NAME      The map marks' palette: harbor (the default), signal or glass; --no-map-palette the classic colours, the freeways amber\n\
    --no-map-declutter      Every place pin and mark label drawn, not clustered (a count badge, a click zooms in) or waiting for a closer zoom\n\
    --no-map-walk-time      A pin's card without the distance and the walking time (California MUTCD walking speed, 3.5 ft/s)\n\
    --kerb-stalls  The metered kerbs' parallel stalls marked, T and L marks from the city's meter inventory (opt-in; parking plan P10)\n\
    --signals            Modelled traffic signals, mast arms, cabinets, signs & street furniture (--signal-light, --surveyed-furniture, --stand-ins, --poster-hoardings, --ped-posts-from-signals, --standpipes-from-facades, --wire-junctions, --wire-gauge)\n\
    --beaver-house [basic|furnished|photo|fitted]  Walkable 21 Beaver Street terrace house\n\
    --subway             Underground Embarcadero Station blockout, stairwells, escalators & lift (opt-in; world switch)\n\
    --subway-art         With --subway: baked Blender station art & 4K CC0 materials (--no-station-textures: flat)\n\
    --interior-volumes   Multi-volume interior lighting, sealing, depth haze & local cubemap probes (auto with --subway/--supermarket/--interior-pbr; --no-interior-volumes: legacy)\n\
    --station-patina     Lived-in station human wear, worn multi-walk stairs, damp reflective recesses & directional lighting (auto with --subway; --no-station-patina: clean/flat)\n\
    --station-gi         Recursive temporal visibility-bitmask multi-bounce SSGI inside underground stations (auto with --station-patina; --no-station-gi: off)\n\
    --global-gi          Unified engine-wide multi-bounce SSGI across streets and interiors (opt-in; off in all presets; --no-global-gi: off)\n\
    --hybrid-reflect     Unified hybrid reflections: textured Hi-Z SSR first with hardware RT fallback (opt-in; off in all presets; --no-hybrid-reflect: off)\n\
    --radiance-cache     Real-time world-space cascaded DDGI multi-bounce radiance cache (on in --play/--play-look; opt-in in quality tiers; --no-radiance-cache: off)\n\
    --realtime-gi        Lumen-style hybrid real-time GI: --unified-gi + half-res per-pixel 1st-bounce --rt-gi with DDGI multi-bounce (on in --play/--play-look; opt-in in quality tiers; --no-realtime-gi: off)\n\
    --realtime-pt        NVIDIA-style unified real-time path tracing: --path-trace + --pt-restir-di + --restir-gi + --sharc + --pt-specular + --rt-shadows + --rt-local-lights (opt-in everywhere; --no-realtime-pt: off)\n\
    --pt-restir-di       NVIDIA ReSTIR DI full-BRDF cluster-guided spatiotemporal direct illumination across all local lights & interior fixtures (--no-pt-restir-di: off)\n\
    --restir-gi          NVIDIA ReSTIR GI spatiotemporal path reservoir resampling with Jacobian + visibility check (--no-restir-gi: off)\n\
    --sharc              NVIDIA SHaRC world-space Spatial Hash Radiance Cache for infinite multi-bounce terminal closure (--no-sharc: off)\n\
    --pt-specular        Unified multi-bounce GGX VNDF specular path tracer with ReBLUR virtual-motion denoiser (--no-pt-specular: off)\n\
    --pt-reference       Unbiased 4-bounce stationary Monte Carlo reference mode up to 1,024 spp (--no-pt-reference: off)\n\
    --rt-dynamic-lights  Feed dynamic moving vehicle headlights/taillights into real-time GI local-light bounce (auto with --realtime-gi / --radiance-cache + --rt-local-lights unless --no-rt-dynamic-lights)\n\
    --rt-canopy          Add lightweight tree-crown canopy proxies for park specimens, forked grove trees & tea trees to RtScene (on with --radiance-cache unless --no-rt-canopy)\n\
    --rt-underground     Trace underground station art (--subway-art) & playable interiors (--gas-station, --beaver-house) in RtScene (on with --radiance-cache unless --no-rt-underground)\n\
    --rt-emissive-bounce Inject emissive mesh bounce (neon signs, lit windows, streetlamps) into RtScene & DDGI (on with --radiance-cache or --rt-gi unless --no-rt-emissive-bounce)\n\
    --rt-screen-trace    Lumen-style screen-space Hi-Z trace before hardware ray fallback in --rt-gi (on with --rt-gi unless --no-rt-screen-trace)\n\
    --global-patina      Global material-class surface patina, stair wear & grounding citywide (opt-in; off in all presets; --no-global-patina: off)\n\
    --advanced-pbr       glTF material factors, rough diffuse, material parallax and multiple-scattering GGX (opt-in, --no-advanced-pbr resets)\n\
    --gltf-materials     Import and shade glTF material extensions (opt-in, --no-gltf-materials resets)\n\
    --rough-diffuse      Oren-Nayar diffuse response under sunlight (opt-in, --no-rough-diffuse resets)\n\
    --ms-ggx             The GGX lobe's multiple-scattering term (Turquin 2019; SU1; opt-in; --no-ms-ggx: off)\n\
    --ground-contact-blend  Scanned rock's foot blended into the soil or lawn it stands on: ground tone, splashed soil, damp band (opt-in; --no-ground-contact-blend: off)\n\
    --micro-shadow       The scanned surfaces' occlusion narrows the sun's and moon's light in mortar joints, paver gaps and pits (Chan 2018; opt-in; --no-micro-shadow: off)\n\
    --slab-pours         Walk slabs poured in lot-long runs, their tones from photographs of SF walks (SU3; opt-in; --no-slab-pours: off)\n\
    --lane-wear          Green lanes' tyre marks and road relief measured from a photograph of Valencia St (SU4; opt-in; --no-lane-wear: off)\n\
    --walk-chroma        Walk concrete's colour measured against white paint on SF photographs, needs --photo-tonemap (SU1; opt-in; --no-walk-chroma: off)\n\
    --brick-tone         Brick pavers' colour and lightness measured against their concrete on Market St photographs (SU1; opt-in; --no-brick-tone: off)\n\
    --kit-scan-gaps      Kit finishes with no scan take their kind's 4K scan class (signal-red as painted-white; SU2; opt-in; --no-kit-scan-gaps: off)\n\
    --uv0-maps           Auto-enable direct UV0 PBR maps whenever any F_UV0_MAPS hero asset is registered (on by default; --no-uv0-maps: off)\n\
    --world-decals       Generalized Y-banded world PBR weathering decals for stations, bridges & plazas (on by default; --no-world-decals: off)\n\
    --embarcadero        In --play / --connect: start on Market St outside Embarcadero Station (--spawn-subway; --spawn X,Z[,YAW])\n\
  Nature & Yards:\n\
    --foliage-light      Subsurface foliage, palm detail, turf, hillside cover & relief\n\
    --fig-visible-normals Sample camera brick normals for the paired fig (off by default, --no-fig-visible-normals)\n\
    --fig-trace          Trace the paired fig with --rt-scene-match and a traced pass (off by default, --no-fig-trace)\n\
    --fig-assembly       Use the optional close fig on TreeID 190157 (--photoreal-trees required, --no-fig-assembly restores the survey model)\n\
    --street-trees       Surveyed street trees & basins (--tree-keep, --tree-sizes, --tree-species, --tree-basins; opt-in --inventory-trees, --tree-walk-room)\n\
    --arbor              Generated hero street-tree species, their own branching and leaf cards (--leaf-pbr two-faced leaves)\n\
    --tree-impostors     Distant trees as octahedral impostors of the near forms (--no-tree-impostor-shadow)\n\
    --tree-tone | --no-tree-tone  Recover tree shade and soften leaf highlights in daylight\n\
    --street-tree-pack | --no-street-tree-pack  Use the local source pack on identified cypress and gum trees in play\n\
    --tree-collection | --no-tree-collection  Inspect all profiles at the Polo Fields with the play look\n\
    --tree-nursery | --no-tree-nursery  Show four temporary tree specimens in the Polo Fields (requires the local source pack)\n\
    --photoreal-trees | --no-photoreal-trees  Generated forms only on unambiguous, placed SF street trees (off by default)\n\
    --photoreal-impostors | --no-photoreal-impostors  With --tree-impostors, use confirmed Monterey cypress and lemon-scented gum views\n\
    --geometry-impostors | --no-geometry-impostors  Bake close models for placed trees with --leaf-geometry --photoreal-impostors --tree-impostors\n\
    --leaf-geometry | --no-leaf-geometry  Use close camera meshes with --photoreal-trees --natural-leaves (on in the play look, else off)\n\
    --leaf-shapes | --no-leaf-shapes  With --leaf-geometry, cut each species kind's own leaves out of the close polygons (on in the play look, else off)\n\
    --tree-forms | --no-tree-forms  With --photoreal-trees --natural-leaves, give each surveyed street tree its species' own height, width and trunk, in one of several shapes (off)\n\
    --leaf-relief | --no-leaf-relief  With --leaf-shapes, give a near drawn leaf its veins and cup as relief, gloss by kind and its own age (off)\n\
    --measured-leaves | --no-measured-leaves  With --natural-leaves, give each surveyed species its measured leaf area and blade length at every distance (off)\n\
    --full-crowns | --no-full-crowns  With --measured-leaves, hang twigs on each other, make limbs as thick as what they carry and crowns as full as measured city trees' (off)\n\
    --species-bark | --no-species-bark  With --leaf-geometry, a welded near stem in the species' scanned bark (off)\n\
    --natural-leaves | --no-natural-leaves  Curve leaf clusters and grow individual blades on near survey trees (off by default)\n\
    --no-photoreal-trees-cache  Rebuild the prop library with generated forms\n\
    --yard-detail        Measured rear yards, fences, plantings & back stairs (requires EO_PARCELS_DIR)\n\
    --underpass-dressing The 7th & Harrison lots under I-80 dressed: OSM fences as Caltrans A85 chain link\n\
    --water-profiles     Vary clarity and colour with the water body, depth and suspended matter\n\
    --no-water-profiles  Restore the original marine and lake optics (default)\n\
    --clear-water        Resolve calm lake reflections and remove camera grain across the frame\n\
    --no-clear-water     Restore the original reflection filtering and camera grain (default)\n\
    --[no-]water-ppr     Project scene geometry into visible Bay water (on by default)\n\
    --water-gi           Receive cache irradiance on Bay water and foam (--no-water-gi by default)\n\
    --water-waves        Inland wind waves, reflected light and depth-dependent clarity\n\
    --no-water-waves     Restore the previous inland surface (default)\n\
    --no-lake-gusts     Restore the previous inland ripple pattern under --wave-optics (--lake-gusts re-enables gusts)\n\
    --wave-optics       Filter lake reflections, ripples and submerged light (--no-wave-optics restores the previous optics)\n\
    --beach-life       Beach picnics, walking groups and anchored boats (--no-beach-life by default)\n\
    --water-life        Visitors on beaches and shoreline walks (--no-water-life by default)\n\
    --water-detail       Ocean wind texture, anisotropic lean & waterfront quay detail (--water-wind-texture, --water-lean)\n\
    --underwater-habitats Coastal & Bay seabed habitats, kelp reefs, Aquatic Park cove, intertidal rock & dive optics (--dive-site, --start-underwater)\n\
    --golden-gate-park-all Golden Gate Park at 1:1 scale with all 26 --park-* layers (on in --play/--play-look; later --no-park-* flags override individual layers)\n\
    --landmark-access    Walkable landmark decks, towers & lifts\n\
  Life & Camera:\n\
    --crowd              Place-and-hour crowds, social groups, crosswalks, shading, capsules & idles\n\
    --people-contact     Universal soft NPC ground contact shadows (on by default across all tiers; --no-people-contact: off)\n\
    --people-capsules    Full 13-capsule + local-lamp NPC ground shadows (on in high/hyper/--crowd; --no-people-capsules: soft contact)\n\
    --no-npc-daily       Disable default map-aware residents, interactions, occupied traffic and vehicle transfers\n\
    --npc-life           Resident NPCs: daily routines, own cars & kerb stalls, chats & conflicts, handheld props, leashed dogs (off in all presets)\n\
    --no-npc-dogs        With --npc-life: the residents' dogs as the old box dog, no leash (the skinned bulldog by default)\n\
    --no-dog-physics     In --play with --npc-life: disable dynamic dog rigid-body physics (mass, collisions, taut-leash tension)\n\
    --pigeons            Rock-pigeon flocks at piers, stations, plazas, food streets and park lawns; they flush when you walk up (off in all presets)\n\
    --crows              American crow families in SF parks, meadows, golf courses and woodland edges with tall tree homes & patrol flights (off in all presets)\n\
    --no-animal-sounds   Silent dogs, pigeons and crows: no paws, barks, breath, wings, coos or caws (on whenever they are drawn)\n\
    --npc-interact       In --play: bump and shove walkers (off in all presets)\n\
    --no-car-theft       In --play: disable taking parked and slow traffic cars with F (on by default)\n\
    --npc-hero           Near-field hero people: live poses (IK, car entry and exit, seated drivers with --npc-life), HD heads, facial morphs, subsurface skin, eyes, hair, street bounce probe (on in --play / --play-look; opt-in in quality tiers; --no-npc-hero or granular --no-people-* / --no-hero-probe kill switches)\n\
    --npc-living         Opt-in bundle enabling --npc-behavior, --npc-live-motion, --npc-voice, --npc-realism and --npc-stories together (off in all presets; individual --no-npc-* overrides win; --npc-raw-dialogue stays explicit opt-in)\n\
    --npc-llm-mind       Local Qwen3 suggestions for resident trips and dialogue, off by default (--no-npc-llm-mind)\n\
    --npc-behavior       Opt-in predictive NPC memory, kinematic intent, Boltzmann tactical reactions, spoken dialogue director & micro-behavior cues (off in all presets)\n\
    --npc-live-motion    Opt-in near-field live NPC animation, inertialization, eyes->head->shoulders anticipation, co-articulated lip-sync & conversational gestures (off in all presets)\n\
    --npc-voice          Opt-in real-time spatialized neural NPC voice engine & 60 Hz viseme lip-sync pipeline (off in all presets)\n\
    --npc-realism        Opt-in photorealistic character skin/flush/sweat/eye/wetness/cloth/grounding shaders (off in all presets)\n\
    --npc-stories        Opt-in autonomous street stories, corner hangouts, humane unhoused routines, escalating shove-to-brawl, occupied carjacking, store robbery & witness 911 police dispatch (off in all presets; included in --npc-living)\n\
    --npc-raw-dialogue   Opt-in gritty street dialogue register for heated confrontations (explicit opt-in only; off in all presets even under --npc-living)\n\
    --portrait-dof       With --npc-hero under the camera model, focus on the nearest hero's eyes (off in all presets)\n\
    --metahumans / --no-metahumans  Discover installed actors and crowds or disable all human characters.\n\
    --metahuman-actor [DIR]  Use a measured actor from DIR, EO_METAHUMAN_ACTOR or external/metahuman-actor.\n\
    --metahuman-fit [DIR]  Apply matching rest measurements from DIR, EO_METAHUMAN_FIT or external/metahuman-fit.\n\
    --metahuman-crowd [DIR]  Use residents from DIR, EO_METAHUMAN_CROWD or external/metahuman-crowd.\n\
    --no-metahuman-actor / --no-metahuman-fit / --no-metahuman-crowd  Disable individual sources.\n\
    --resident-seed N     Stable unsigned 64-bit appearance seed (default 42).\n\
    --people-motions / --no-people-motions  Use installed movement and idle clips (on by default).\n\
    --people-portrait / --no-people-portrait  Select detail by projected head size and enable live eye and speech controls where available (off by default).\n\
    --human-proportions / --no-human-proportions  Fit varied adult faces, builds, clothing and heights. Off by default.\n\
    --resident-variants / --no-resident-variants  Cook a second look per fitted head with a crowd, portrait rendering and proportions. Off by default.\n\
    --portrait-sculpt / --no-portrait-sculpt  Use scoped cheek and jaw contours and brow diameter on compatible --people-portrait actors. Off by default.\n\
    --portrait-tint / --no-portrait-tint    Enable a live lip stain on measured portrait actors. Off by default.\n\
    --portrait-hair-all / --no-portrait-hair-all  Mix every fitted cut, including waves and long bobs. Off by default.\n\
    --portrait-hair / --no-portrait-hair  Use varied cuts unless a scoped npc/portrait.hair or npc/portrait.actor_hair is set. Negative switch restores source.\n\
    --supermarket        Walkable Bay Market at 2nd & Howard: UV0 PBR fixtures & goods, practicals, sliding doors (off in all presets; --interior-pbr: its interior shading)\n\
    --gas-station        Hand-built fuel station on 19th Avenue: canopy, islands, dispensers, shop, interior, pylon, collision (off in all presets; --no-site-driveways: disable Lincoln Way curb cut)\n\
    --audio-cues         Synthesised sound cues: residents' voices & car doors (--npc-life), the market's doors, checkout & room tone (--supermarket) (off in all presets)\n\
    --car-finish         Vehicle materials, contact occlusion, reflections, panels & class-based density (--car-detail)\n\
    --cinematic-surfaces Global material, reflection and daylight lens response (--no-cinematic-surfaces restores the prior look)\n\
    --cine-camera        Cinematic camera response, tone, white balance, halation, flare & photo mode (--look, --photo-finish, --no-photo-mode,\n\
                         --taa, --tsr, --cmaa2, --metalfx, --aniso-16x, --procedural-aa, --taa-polish, --render-scale <0.5..=2.0>, --taau, --ssaa [1.0..=2.0], --rcas, --auto-exposure-v2, --dof, --motion-blur, --bloom, --bloom-karis)\n\
    --anamorphic         Oval bokeh and lens ghosts (default in --play and --play-look)\n\
    --lens-streaks       A long level line through each bright lamp under --anamorphic, in place of short spikes (off)\n\
    --no-anamorphic      Restore the standard aperture and diffraction\n\
    --no-close-camera    Restore the wider walking camera and scene autofocus in --play\n\
    --no-player-focus    Use scene autofocus with the close walking camera in --play\n\
    --hyper-tonemap      Unified global exposure, sensitometric AgX & neutral-safe Oklab color (on in --play / --play-look; --no-hyper-tonemap: off)\n\
    --scene-tonemap      Hue-preserving whole-scene curve and highlight metering under --hyper-tonemap\n\
    --no-scene-tonemap   Restore the previous exposure and color response (default)\n\
    --natural-grade      Gentler color with no extra blue boost under --hyper-tonemap (off by default)\n\
    --no-natural-grade   Restore the usual color strength\n\
    --neutral-sun-key    Use physical clear high-sun chroma in the city, holding direct luminance (opt-in)\n\
    --no-neutral-sun-key Restore the usual near-city sunlight tint\n\
    --adapt-glare        Transient dark-to-light eye-adaptation glare burst & decaying streak on bright lights (on in --play / --play-look; --no-adapt-glare: off)\n\
    --light-transport    Enable all twelve experimental lighting options (see Kill switches in native/README.md)\n\
    --transport-fast     Specialize enabled lighting and share repeated work (--no-transport-fast to compare)\n\
    --no-light-transport Reset those options. Individual switches apply in command order.\n\
    --cinematic-reflections    Match reflected light to the sky's radiance\n\
    --no-cinematic-reflections Restore the standard reflection lighting (default)\n\
    --virtual-geometry   Stream detail for opaque objects (on in play, --play-look and multiplayer windows)\n\
    --shared-geometry    Reuse city vertices and faces for virtual draws (default with virtual geometry)\n\
    --nanite-pages       Repack static shared pages at launch (off by default, --no-nanite-pages restores the original layout)\n\
    --nanite-city        Admit visible kit, streamed models, city buildings and rigid landmarks with --nanite-pages --nanite-lod (default --no-nanite-city)\n\
    --nanite-groves      Stream low grove plants with --nanite-foliage and --grove-trees (default --no-nanite-groves)\n\
    --grove-ovate         Use folded ovate understory blades with --nanite-groves (default --no-grove-ovate)\n\
    --grove-transmission  Transmit light through modeled blades with --nanite-groves and --foliage-light (default --no-grove-transmission)\n\
    --nanite-foliage     Page native plant models and lawn topology with --nanite-pages --nanite-lod (default --no-nanite-foliage)\n\
    --nanite-lod         Select rigid detail by projected sphere with --nanite-pages (default --no-nanite-lod)\n\
    --no-shared-geometry Store independent virtual vertex and index packets for comparison\n\
    --no-virtual-geometry Restore ordinary geometry unless --cluster-geometry is selected\n\
  Experimental (Metal caution — off in all presets):\n\
    --dynamic-lighting   Feed cached indirect light to traced reflections, with a screen fallback (--no-dynamic-lighting by default)\n\
    --light-field        One runtime indirect-light path from rays, nothing baked per place; turns the ambient volume off (--no-light-field by default)\n\
    --cluster-geometry   Stream fine index pages over pinned coarse geometry (--no-cluster-geometry by default)\n\
    --light-samples      Record linear lighting, camera and display samples at EO_LIGHT_SAMPLES points\n\
    --daylight-shoulder     Limit bright midtones in clear Hyper daylight (--no-daylight-shoulder restores default)\n\
    --shade-exposure        Retain detail in outdoor daytime shadows (--no-shade-exposure restores default)\n\
    --daylight-highlights   Keep shaded midtones outside highlight expansion (--no-daylight-highlights restores default)\n\
    --shade-tone            Show open shade at street-photo contrast in the day's display (--no-shade-tone restores default)\n\
    --stable-shadows   Stabilize soft sun shadows and cascade transitions (--no-stable-shadows restores default)\n\
    --cache-precision  Preserve dim indirect light in the compact cache buffer (--no-cache-precision restores default)\n\
    --cache-visibility Resolve half-resolution probe light on matching surfaces (--no-cache-visibility restores default)\n\
    --gi-visibility    Reject indirect light from other depths at screen edges (--no-gi-visibility restores default)\n\
    --contact-visibility  With a traced scene: the sky and bounce hidden within 0.7 m of a contact, traced, the lesser of it and the screen's kept (--no-contact-visibility restores default)\n\
    --night-sky        The clear night sky from its sources: natural sky, moonlight, the street lamps' glow, stars at their flux; no night tint or floor (--no-night-sky restores default)\n\
    --sky-transport    Separate sky visibility and ground return in daylight (--no-sky-transport restores default)\n\
    --shadow-grain     Camera grain from the camera's gain: at most one 8-bit code by day, a real sensor's noise at the night's ISO (--no-shadow-grain restores default)\n\
    --ground-transport  Combine measured bounce, sky transport and wall coverage (--no-ground-transport restores defaults)\n\
    --visible-bounce   Avoid adding street light twice in covered areas (--no-visible-bounce restores default)\n\
    --source-lighting   Use source-driven lighting and visible sky fill (--no-source-lighting restores default)\n\
    --rt-interior-emitters  With --source-lighting outside PT modes, trace shared diffuser widths and cones (--no-rt-interior-emitters restores point falloff)\n\
    --lamp-ownership    With --source-lighting, show each street lamp's lens once, by the brighter of the near and far lamp draws (--no-lamp-ownership restores default)\n\
    --far-lamp-photometry   Parsed and reported; changes nothing (its first law was taken out)\n\
    --pool-return       With --source-lighting, light walls past the near lamps by the street's return of its lamp pools (--no-pool-return restores default)\n\
    --cluster-fit       With --source-lighting, put each light only in the light cells its beam reaches (--no-cluster-fit restores default)\n\
    --true-lamp-colour  With --source-lighting, lamps and shops emit their own colour and the camera alone balances it (--no-true-lamp-colour restores default)\n\
    --shop-luminance    With --hybrid-rooms, light a lit shop's room to its window's own luminance (--no-shop-luminance restores default)\n\
    --lit-windows       Light homes by the room at night, near and far: fewer lit windows, each at its own level and lamp colour (--no-lit-windows restores default)\n\
    --enclosed-light    Respect blocked daylight indoors (--no-enclosed-light restores default)\n\
    --continuous-surfaces   Keep smooth finishes continuous around curved surfaces (--no-continuous-surfaces restores default)\n\
    --no-physical-materials   Restore legacy materials (--physical-materials is the default)\n\
    --no-stable-reflections   Disable reflection stabilization (--stable-reflections with physical materials)\n\
    --no-brushed-metal        Disable directional grain and highlights (--brushed-metal with physical materials)\n\
    --surface-lighting | --no-surface-lighting   Override metal energy and traced lighting (follows physical materials by default)\n\
    --water-reprojection Match Bay reflection samples to the previous camera (--no-water-reprojection restores default)\n\
    --[no-]lumen           Toggle the listed Lumen components in argument order (launch only, off by default). Keeps the selected tier and RT passes. Active Lumen consumers inherit --trace-authored unless explicitly disabled.\n\
    --[no-]lumen-probe-visibility Guard probe interpolation when the Lumen gather is active\n\
    --[no-]lumen-isolated-gather Average eight rays when guarded GI cannot use a screen probe\n\
    --[no-]lumen-screen-trace Use screen tracing for RT GI and Lumen reflections\n\
    --[no-]lumen-surface-cache Use the traced scene surface cache where supported\n\
    --[no-]lumen-radiosity Add card radiosity to an active Lumen surface cache\n\
    --[no-]lumen-radiance-cache Explicit receiver cache pilot. Needs RT GI and a radiance cache. --no-lumen clears it\n\
    --[no-]lumen-reflections Use Lumen on the opaque RT reflection pass\n\
    --[no-]lumen-screen-probes Use the screen-probe gather on active opaque RT GI\n\
    --[no-]trace-authored       Include nearby detailed static models in the traced scene (opt-in)\n\
    --rt-gi              Ray-traced one-bounce diffuse GI (requires hardware ray queries)\n\
    --rt-reflect         Ray-traced reflections on streets & glazing (requires hardware ray queries)\n\
    --rt-refine          With --rt-gi/--rt-reflect: near-field offsets, emissive hits, normal-aware upsample, shade sky floor\n\
    --glass-rt           True 3D hardware RT reflections on building glass (opaque + blended; activates --rt-reflect + glass optics)\n\
    --adaptive-glass     Share rays on flat, distant windows with --glass-rt (--no-adaptive-glass to disable)\n\
    --rt-shadows         Primary hardware RT sun shadows (full-scene contact shadows & soft penumbrae; off in all presets)\n\
    --rt-leaf-shadows    With --rt-shadows, trace leaf cards at the alpha cutoff (--no-rt-leaf-shadows restores proxies)\n\
    --rt-wind-leaf-shadows  Pose nearby traced cards with --rt-shadows --rt-leaf-shadows and prop wind (--no-rt-wind-leaf-shadows restores traced cards)\n\
    --foliage-velocity   Reproject swaying foliage in TAA while keeping camera-only blur (--no-foliage-velocity restores the default)\n\
    --car-rt             Ray-traced reflections on near cars' paint lacquer, glass & chrome (on in --play/--play-look with --car-rt-maps; opt-in in quality tiers; --no-car-rt: off)\n\
    --bus-sign           The city bus's front destination sign as a 16 x 160 LED matrix showing the photographed bus's route (49) from the Muni feed (opt-in; off: the model's own lettering, as before)\n\
    --bus-sign-route R   --bus-sign with the feed route whose route_short_name is R\n\
    --muni-livery        The city bus in the Muni livery measured on a real Muni bus: silver with red bands (opt-in; off: the bus's own paint, as before)\n\
    --walk-in-vehicles   F at a standing city bus opens its door: walk in, ride, get off when it stands (local play; with --sf-city-bus; off in plain runs, on in the play look; --no-walk-in-vehicles: as before)\n\
    --sf-city-bus        The city bus as the new 40 ft body built from photographs, in its true size (opt-in; refuses until its files are pinned; --no-sf-city-bus: the fleet's bus, as before)\n\
    --bus-livery NAME    The new city bus in one of its paint schemes, or 'mixed': each bus its own, by how many wear each (eo-agents/data/bus-liveries.json; opt-in; with --sf-city-bus; turns --car-materials on; the live settings car/bus change it as the game runs; --no-bus-livery: as before)\n\
    --car-rt-maps        With --car-rt: near cars' paint, glass & bare metal sample each car's traced octahedral map with zero fragment rays (on in --play/--play-look; --no-car-rt-maps: per-pixel --car-rt)\n\
    --car-split          Each car pipeline (opaque list, glass list) compiled for the materials it draws, the same pixels (opt-in; with --car-finish; --no-car-split: one module, as before)\n\
    --car-glass-master   The cars' windows pass light by position and body type (privacy glass on SUVs, vans and pickups, film), at the angle seen, with the film and water spots of days since a wash (opt-in; with --car-materials; --no-car-glass-master: as before)\n\
    --car-day-glass      A car's cabin is lit only by what comes in through its windows, so they look dark by day, and a window shows the people and cars its ray met with no sky over them (opt-in; with --car-materials; --no-car-day-glass: as before)\n\
    --car-fleet-finish   How many cars are metallic and how much flake each colour has, from a record, and a finish set on any car (opt-in; with --car-materials; --no-car-fleet-finish: as before)\n\
    --car-live-look      The cars' look constants (coat, flakes, glass transmission) read from the material buffer, for the live editor to change with no compile (opt-in; --no-car-live-look: compiled in, as before)\n\
    --car-lamp-master    The cars' lamps from their FMVSS 108 records: one set of rear-lamp numbers, J578 lamp colours (opt-in; --no-car-lamp-master: as before)\n\
    --car-wheel-master   The wheels from their records: tyre tread and sidewall maps, new rubber and its bloom, the rotor's swept track and rust, floating calipers (opt-in; --no-car-wheel-master: as before)\n\
    --car-damage         Each car's crash record: hits over the 49 CFR 581 bumper speeds and their dents, kept by the authoritative side and sent to every player, and drawn (on in --play/--play-look and in a --connect window; opt-in elsewhere; --no-car-damage: nothing measured)\n\
    --car-body-shape     Cars collide as their lower body and cabin, measured on the drawn body: nothing solid over a bonnet or a pickup's bed (opt-in, local play; with --car-materials; --no-car-body-shape: a box to the roof, as before)\n\
    --crash-drive        A hard crash takes engine power and bends the front end, and a wrecked traffic car stays in the road with its hazards on (opt-in, local play; with --car-damage; --no-crash-drive: a crash changes nothing in the driving, as before)\n\
    --no-struck-people   A person whom a car hits can catch on the ground's inner edges and fly metres up, as before 2026-12-24 (default on: they slide, and are thrown as far as measured)\n\
    --all-drivers        Every driven car within the reach of the cars' near bodies has its driver, not only the nearest eight within 32 m (on in --play/--play-look; --no-all-drivers)\n\
    --parked-knock       A parked car is hit by a struck car as by yours, and a resident's parked car stays where it was pushed (on in --play/--play-look; --no-parked-knock)\n\
    --parked-occupants   Parked cars have someone at the wheel too (off everywhere; --no-parked-occupants)\n\
    --struck-joints      A person whom a car knocks down falls and lies as a body with joints, at most six at once, and gets up through a crouch; without a live pose near the camera they stay in one piece (on in --play/--play-look, local play only; --no-struck-joints: one stiff shape, as before)\n\
    --crash-crumple      A car folds up against what it hits, as deep as its dent, and springs back by the speed it hit with; the dent shows as it folds (on in --play/--play-look and in a --connect window; with --car-damage; --no-crash-crumple: it stops in one step, as a box, as before)\n\
    --crash-sound        The cars' crashes and scrapes, made from the blow itself, and tyres that squeal by their own slip (opt-in, local play; --no-crash-sound: a crash is silent, as before)\n\
    --breakaway-props    Sign posts, bins, hydrants and other street furniture give way to a car that hits them hard enough, by a table of published strengths (opt-in, local play; --no-breakaway-props: every one stops a car dead, as before)\n\
    --solid-traffic      Trains, cyclists and yard fences a car can hit (opt-in, local play; --no-solid-traffic: cars pass through them, as before)\n\
    --car-tyre-slip      Tyres past their grip: less for a loaded or sliding tyre, brakes that can lock a wheel and power that can spin one where the car has no ABS or traction control (opt-in; --no-car-tyre-slip: every wheel stays at its peak, as before)\n\
    --car-own-drive     Each car's own published power, torque, gears, drag and top speed limiter (opt-in; --no-car-own-drive: a car that uses another's record has that one's, and no limiter, as before)\n\
    --drive-next        Enable the play driving features in other modes. --no-<name> disables one.\n\
    --car-openings      Doors, trunk and bonnet as things that open (on in play)\n\
    --car-pull-out      The scripted pull-out of a driver (on in play)\n\
    --newest-cars       Only cars whose profile gives them a street share drive and park (on in play)\n\
    --car-head-motion   The driver's head moves with the car (on in play)\n\
    --car-eye-flow      First person goes through the door into the seat (on in play)\n\
    --car-hud           The HUD while driving (on in play)\n\
    --car-lights        The driver's lamp switch and indicators (on in play)\n\
    --car-sound         The player's car synthesised; N sounds the horn (on in play)\n\
    --seated-light      The windows' light on people in cars (on in play)\n\
    --vehicle-check     A car that fails its profile check is not entered (on in play)\n\
    --car-wear           The fleet bodies' baked masks in the car shader: their occlusion on the near cars, faded out over the finest level's range (opt-in; needs the masks fetched; --no-car-wear: as before)\n\
    --car-decals         The cars' stickers in the car shader: plate registration stickers, old SF permits, toll tags, clean-air decals, bumper stickers, taxi and van liveries (on in --play/--play-look, opt-in elsewhere; needs the sticker atlas fetched; --no-car-decals: as before)\n\
    --car-surfaces       Leather, cloth, plastic, rubber, carbon, wood and brushed metal inside and on the trim take their grain from external/vehicle-surfaces, true to size, within a few metres (on in --play/--play-look, opt-in elsewhere; with --car-materials; --no-car-surfaces: as before)\n\
    --car-full           --car-paint-master, --car-glass-master, --car-lamp-master, --car-wheel-master, --car-wear, --car-damage, --car-decals, --car-day-glass and --car-fleet-finish together; a switch of its own wins, wherever it stands (opt-in; with --car-materials)\n\
    --rt-contact         With a traced scene (--rt-shadows): traced near-field occlusion + contact-true RT sun shadows (on in --play/--play-look; opt-in in quality tiers; --no-rt-contact: off)\n\
    --rt-scene-match     With a traced scene: trace the kit rung the raster draws and the nearest people/animals at their drawn pose (EO_RT_MATCH_PARTS 1 kit, 2 people; off in all presets)\n\
    --photoreal          Unified photorealism lookdev pass (opt-in; bundles --light-balance, --air-lens, --camera-chroma, --cinematic-shaders, --grade-retune, --shade-fix; --no-photoreal restores baseline)\n\
    --rt-local-lights    Evaluate real per-frame lt_frame local lights inside RtScene at night (on when RT is active; --no-rt-local-lights restores legacy grid)\n\
    --restir-di          ReSTIR DI / MegaLights stochastic many-light RT shadowing (alias --megalights; on in --play/--play-look, off in medium/--bench; --no-restir-di / --no-megalights: off)\n\
    --hybrid-rooms       Hybrid 3D interiors: Tier A instanced 3D rooms (<56 m) + Tier B dual-BC7 parallax interiors (off in all presets)\n\
    --window-glass       Windows: coherent pane reflections, aged glass, tenant-run office floors, varied night window light (off in all presets)\n\
    --traced-windows     With --glass-rt: a window the traced glass reflection meets shows its own reflection over its room (off in all presets and the play look)\n\
    --far-facades        HLOD far building facades (Metal shader compiler caution with High/Hyper)\n\
    --tree-crowns        Distant tree crown hulls past 70 m\n\
    --car-lamps          Dynamic vehicle lamp lights (Metal shader compiler caution with --tunnels)\n\
    --car-wet            Wet street car reflection cuts (Metal shader compiler caution with --tunnels)\n\
  Diagnostics & DevLogs:\n\
    --devlogs [PATH]     Enable DevLogs mode (all debug channels + [PERF:*] + live F9 HUD drawer; optional log file)\n\
    --no-devlogs         Disable DevLogs mode (overrides EO_DEVLOGS and saved settings)\n\
    --devlogs-hud        Show the DevLogs drawer when logging is enabled (default)\n\
    --no-devlogs-hud     Hide the DevLogs drawer while retaining logging and live log access\n\
    --devlogs-filter CSV Filter DevLogs channels (all, perf, gpu, stream, assets, world, sim, ui, audio, net, app; -name excludes)\n\
    --perf-log [PATH]    Enable tagged [PERF:*] performance logs only (optional log file)\n\
    --perf-tags CSV      Filter [PERF:*] tags (config, shader, window, gpu, cpu, draws, hitch, sync)\n\
\n\
Display, world, capture, streaming & hardware:\n\
  --hdr / --no-hdr     Override Settings > Display for this run. HDR stills use 4x SDR white\n\
  --width W --height H --msaa 1|4 --no-vsync --far M --time-of-day H --weather KIND --weather-seed N --world-time S --moon-day D\n\
  --frames N --warmup N --drive-frames N --segments LIST (veg: the seven vegetation paths) --one-cascade 0|1|2 --out DIR --label NAME --capture --pace realtime|60hz|all-60hz|none --worst-frames N\n\
  --cache DIR --no-cache --no-street-world-cache --no-structures-cache --no-lawn-blades-cache --no-external --stream-threads N --stream-radius M --kit-threads N --upload-budget-mb MB --agent-density N\n\
  --cc0-4k --no-cc0-4k --cc0-res 2048|4096 --rough-mips --no-rough-mips --no-cc0\n\
  --no-rt-near-streets --no-street-asphalt-4k --no-street-sharp --no-street-bank-pbr --no-street-near-zone --no-smooth-carriageway\n\
  --ground-scale F --height-scale F --people-scale F --vehicle-scale F --low-camera|--default-camera\n\
  --no-models --no-kit --no-streets --no-props --no-agents --no-landmarks --no-water --no-farshore --no-sky --no-shadows --stable-car-shadows|--no-stable-car-shadows --virtual-shadow-maps|--no-virtual-shadow-maps --vsm-compact-receivers|--no-vsm-compact-receivers --no-audio --audio-null\n\
  --no-occlusion --occlusion-check --no-view-detail --no-upload-ring --no-submit-pacing --no-thread-priority --no-indirect-count --no-count-emulation --bounded-draws|--no-bounded-draws\n\
  --play --metahuman-actor [DIR] --metahuman-crowd [DIR] --resident-seed N"
                );
                std::process::exit(0);
            }
            "--play-look" => {}
            // (off unless given) main prints the `switch report:` line at start (switch_census.rs)
            "--switch-report" => {}
            // (`--window-glass`; off by default, in no tier, not in the play look) read by eo_render::hybrid_rooms::window_glass_from_args
            "--window-glass" | "--no-window-glass" => {}
            // (`--traced-windows`; off by default, in no tier, not in the play look) read by eo_render::rt_reflect::traced_windows_from_args
            "--traced-windows" | "--no-traced-windows" => {}
            // (on; `--no-pane-reflectance` gives clear kit panes the traced windows' own F0 again) read by eo_render::rooms::RoomFixes
            "--pane-reflectance" | "--no-pane-reflectance" => {}
            // (BU6, off by default, not in the play look) a home's pane by day: covering and room keep the light
            // the glass lets through, and a near pane shows its covering; read by eo_render::rooms::RoomFixes
            "--window-daylight" | "--no-window-daylight" => {}
            // (every window by day in real light units; off by default, not in the play look) read by eo_render::rooms::real_windows
            "--glass-detail" | "--no-glass-detail" => {} // read by eo-render `rt_reflect::glass_detail_from_args`
            "--real-windows" | "--no-real-windows" => {}
            // Opt-in glass tracing and history controls read by eo_render::rt_reflect.
            "--adaptive-glass" | "--no-adaptive-glass" => {}
            "--glass-reproject" | "--no-glass-reproject" => {}
            // (`--scene-light-capture`, CA0; off by default) read by eo_render::scene_light::enabled
            "--scene-light-capture" | "--no-scene-light-capture" => {}
            // (`--one-camera`, CA1; off by default) read by eo_render::one_camera::enabled
            "--one-camera" | "--no-one-camera" => {}
            "--indoor-meter" | "--no-indoor-meter" => {} // read by eo_render::indoor_meter::on
            "--room-glass" | "--no-room-glass" => {} // read by eo_render::room_glass
            "--room-pixels" | "--no-room-pixels" | "--even-slats" | "--no-even-slats" => {} // read by eo_render::room_pixels
            "--furnished-rooms" | "--no-furnished-rooms" => {} // read by eo_render::furnished_rooms
            "--window-habits" | "--no-window-habits" | "--covering-relief" | "--no-covering-relief" => {} // read by eo_render::window_habits
            "--coated-aluminium" | "--no-coated-aluminium" => {} // read by eo_render::finish
            "--lamp-glow" | "--no-lamp-glow" => {} // read by eo_render::lamp_glow
            "--window-view" | "--no-window-view" => {} // read by eo_render::window_view::on
            "--cafe-life" | "--no-cafe-life" => {} // read by crate::shops::life
            "--indoor-white" | "--no-indoor-white" => {} // read by eo_render::indoor_white
            "--facade-sun" | "--no-facade-sun" => {} // read by eo_render::facade_sun
            "--reflected-city" | "--no-reflected-city" => {} // read by eo_render::reflected_city
            "--tower-glass" | "--no-tower-glass" => {} // read by eo_render::tower_glass
            "--pane-weather" | "--no-pane-weather" => {} // read by eo_render::pane_weather
            "--whole-panes" | "--no-whole-panes" => {} // read by eo_render::whole_panes
            "--mirrored-windows" | "--no-mirrored-windows" => {} // read by eo_render::mirrored_windows
            "--window-joinery" | "--no-window-joinery" => {} // read by eo_render::window_joinery
            "--insect-screens" | "--no-insect-screens" => {} // read by eo_render::window_openings
            "--open-windows" | "--no-open-windows" => {} // read by eo_render::window_openings
            // (`--sensor-noise`, CA1/CA2; off by default, acts with `--one-camera`) read by eo_render::sensor_noise::enabled
            "--sensor-noise" | "--no-sensor-noise" => {}
            // (`--camera-colour`, CA1/CA7; off by default) read by eo_render::camera_colour::enabled
            "--camera-colour" | "--no-camera-colour" => {}
            // (`--camera-curve`, CA7; off by default) read by eo_render::camera_curve::enabled
            "--camera-curve" | "--no-camera-curve" => {}
            // the kit look switches (`--stucco-variety`, `--wall-palette-v2`), set before any kit tile is cooked
            flag if kit_look_switch(flag) => {}
            // the street geometry switches (`--no-road-seams`, `--no-street-ground`, `--one-ground`, ...), before any street world
            flag if street_geometry_switch(flag) => {}
            // a play-look switch main.rs has no arm for (`--no-crowd`, `--no-yard-detail`, ...):
            // play_look_defaults reads it from `raw` below.
            flag if play_look && play::play_look_switches().iter().any(|n| n == flag) => {}
            // (`--light-balance`, eo-render light_balance.rs) read from `raw` below
            flag if eo_render::light_balance::is_switch(flag) => {}
            flag if eo_render::transport::is_switch(flag) => {}
            s if crate::flags::lumen::recognizes(s) => {}
            s if crate::flags::parse_switch(s).is_some() => {}
            other => anyhow::bail!("unknown argument {other} (try --help)"),
        }
    }
    tier.apply(&mut a); // the tier, then the lighting switches over it
    if let Some(on) = screen_gi {
        a.look.screen_gi = on;
        a.look.dome_env = on;
        a.look.dome_yield = on;
        a.look.ao_albedo = on;
        a.look.occluder_light = on && a.look.lighting.ambient_volume > 0;
        a.look.sun_bounce = on && a.look.lighting.far_shadows > 0;
    }
    // `--no-bounded-draws` restores the count emulation's bounds wherever it stands.
    a.bounded_draws = a.bounded_draws && !raw.iter().any(|s| s == "--no-bounded-draws");
    if a.dive_site.is_some() && !raw.iter().any(|flag| flag == "--no-underwater-habitats") {
        a.underwater_habitats = true;
    }
    apply_cove_look(&mut a, raw);
    if play_look {
        let mut g = play::PlayGlobals::default();
        play::play_look_defaults(raw, &mut a, &mut g);
        g.people_motions = Some(a.people_motions); // as `--play` sets it
        a.play_globals = Some(g);
    }
    play::daily_life_options(raw, &mut a);
    apply_natural_grass(&mut a, raw);
    quality::apply_photoreal_bundle(raw, &mut a);
    // Under `--streetscape` (unless `--no-streetscape-look` is explicitly passed), auto-enable the
    // layout-driven AAA street PBR stack, overhead trolley wire lighting, and wet rear-lamp streaks
    // while honoring individual `--no-*` kill switches. Default `medium` without `--streetscape`
    // stays 100% unchanged.
    if streetscape_look_auto_in(raw) {
        if last_switch_in(raw, "street-pbr").is_none() {
            a.look.street_pbr = true;
        }
        if last_switch_in(raw, "wire-light").is_none()
            && last_switch_in(raw, "night-photometry") != Some(false)
        {
            a.look.sky.wire_light = true;
        }
        if last_switch_in(raw, "lamp-streaks").is_none()
            && last_switch_in(raw, "wet-surfaces") != Some(false)
        {
            a.look.sky.lamp_streaks = true;
        }
    }
    crate::quality::apply_dynamic_lighting(raw, &mut a);
    crate::quality::apply_light_field(raw, &mut a);
    // (`--rt-gi`, `--rt-reflect`, `--path-trace`, `--realtime-pt`, `--glass-rt`, `--rt-shadows`, `--radiance-cache`, `--restir-di`) the device asks for ray queries.
    let rt_pt_any = a.look.lighting.path_trace || a.look.lighting.pt_restir_di || a.look.lighting.sharc || a.look.lighting.restir_gi || a.look.lighting.pt_specular || a.look.lighting.pt_reference;
    eo_render::rt_scene::set_wanted(a.look.lighting.rt_gi || a.look.lighting.rt_reflect || rt_pt_any || a.look.glass_rt || a.look.rt_shadows || a.look.radiance_cache || a.look.restir_di);
    // (`--rt-canopy` / `--no-rt-canopy`, `--rt-underground` / `--no-rt-underground`, `--rt-emissive-bounce` / `--no-rt-emissive-bounce`) on with GI/PT unless kill-switched; off by default.
    eo_render::rt_scene::set_rt_canopy(eo_render::rt_scene::rt_canopy_last_given(raw).unwrap_or(a.look.radiance_cache || rt_pt_any));
    eo_render::rt_scene::set_rt_emissive_bounce(eo_render::rt_scene::rt_emissive_bounce_resolved(raw, a.look.radiance_cache || a.look.lighting.rt_gi || rt_pt_any));
    // (`--shade-fix`, off by default; bundled with `--photoreal` unless `--no-shade-fix`) before any pipeline or the traced prop library is made.
    eo_render::shade_fix::set_enabled(quality::photoreal_shade_fix(raw, a.look.photoreal));
    // (`--rt-scene-match`, off by default) before the traced scene or the agents are made.
    eo_render::rt_match::set_from_args(raw);
    // (`--lawn-mix`, `--lawn-kinds`, `--lawn-photoreal`, `--foliage-photoreal`; off by default on medium, enabled by `--play-look` via PlayGlobals)
    eo_render::lawn_blades::sward::set_lawn_mix_from_args(raw);
    eo_render::lawn_blades::sward::set_lawn_kinds_from_args(raw);
    eo_render::lawn_blades::sward::set_lawn_photoreal_from_args(raw);
    eo_render::props_lib2::set_foliage_photoreal(eo_render::props_lib2::foliage_photoreal_in_args(raw));
    eo_landmarks::ground_cover::set_corridor_grass_from_args(raw);
    eo_props::vlog_street_props::set_from_args(raw);
    eo_assets::street_props_4k::set_from_args(raw);
    eo_render::front_yard::set_frontage_paths_from_args(raw);
    eo_street::options::set_real_switchbacks_from_args(raw);
    eo_render::optics_pbr::set_from_args(raw);
    eo_render::pbr_pipeline::set_from_args(raw);
    eo_render::virtual_texture::set_upload_budget(a.upload_budget);
    // (`--hybrid-rooms`) Tier A instanced 3D rooms & near-rung kit glass partition.
    eo_render::hybrid_rooms::set_enabled(a.look.hybrid_rooms);
    // (`--light-balance`, off by default; bundled with `--photoreal` unless `--no-light-balance`) indirect light of the right amount and kind.
    eo_render::light_balance::set_enabled(quality::photoreal_light_balance(raw, a.look.photoreal));
    if scene_cards && !sized {
        (a.width, a.height) = (2560, 1440);
    }
    if a.frames + a.warmup > 1024 {
        // 4 timestamp queries per frame; one query set holds at most 4096.
        anyhow::bail!("--frames + --warmup must be <= 1024 per segment");
    }
    if a.perf.one_cascade.is_some() {
        // a timing switch: the other cascades' maps go stale, so never in a still, a clip or
        // play, and never under the budget checks, which judge the frame play draws
        let stills = ["--shots", "--clip", "--scene-cards", "--scale-card", "--capture-golden-gate-park"];
        if !a.bench || a.capture || a.check_budget || a.perf.check_max || raw.iter().any(|f| stills.contains(&f.as_str())) {
            anyhow::bail!(
                "--one-cascade is bench-only: the timed paths of --bench, without --capture, --shots, --clip, --scene-cards, --scale-card, --capture-golden-gate-park, --check-budget or --check-max"
            );
        }
    }
    // (`--npc-fade`) smooth screen-space dither fade for live `--npc-life` spawns & building portal transitions
    // (gated on `NPC_LIFE_SIM_MASK` rather than `a.npc.any()` so `--npc-hero` in `--play-look` does not alter crowd shaders).
    // (`--car-eye-flow` fades the player's own body where the lens comes close)
    eo_render::agents::set_npc_fade(npc_fade.unwrap_or(a.npc.mask() & quality::NPC_LIFE_SIM_MASK != 0 || eo_data::drive_next::on("car-eye-flow")));
    // (`--people-contact`, `--people-capsules`) universal NPC soft contact shadows default ON
    // across all tiers (`--no-people-contact` restores prior output cleanly); full 13-capsule
    // shadows on `high`/`hyper`/`--crowd` (`--no-people-capsules` falls back to soft contact).
    let (people_contact_on, people_capsules_on) = people_ground_switches_from_args(raw, a.quality);
    eo_render::agents::set_people_contact(people_contact_on);
    eo_render::agents::set_people_capsules(people_capsules_on);
    eo_render::agents::set_people_depth_contact(people_depth_contact_from_args(raw));
    eo_agents::motion::set_player_stance(player_stance_from_args(raw));
    if a.game.vehicle_materials { a.look.car_materials = 1; }
    bus_livery_needs(raw, &mut a);
    flags::resolve_cli(raw, &mut a.look);
    a.lighting_launch = crate::flags::lumen::Launch::resolve(raw, &mut a.look);
    eo_render::rt_scene::set_rt_underground(eo_render::rt_scene::rt_underground_last_given(raw).unwrap_or(a.look.radiance_cache || rt_pt_any || a.look.trace_authored));
    crate::drive_switches::launch(raw);
    Ok(a)
}

/// `--player-stance`: opt-in, the last of it and `--no-player-stance` wins.
fn player_stance_from_args(raw: &[String]) -> bool {
    raw.iter().rev().find(|s| *s == "--player-stance" || *s == "--no-player-stance").is_some_and(|s| s == "--player-stance")
}

/// `--people-depth-contact`: opt-in, the last of it and `--no-people-depth-contact` wins.
fn people_depth_contact_from_args(raw: &[String]) -> bool {
    raw.iter().rev().find(|s| *s == "--people-depth-contact" || *s == "--no-people-depth-contact").is_some_and(|s| s == "--people-depth-contact")
}

/// Pure resolver for `--people-contact` / `--people-capsules` (and `--crowd` / `--no-crowd`)
/// given the resolved quality tier. Returns `(people_contact, people_capsules)`.
fn people_ground_switches_from_args(raw: &[String], quality: quality::Quality) -> (bool, bool) {
    enum Capsules { Auto, Crowd(bool), Explicit(bool) }
    let mut contact: Option<bool> = None;
    let mut capsules = Capsules::Auto;
    for s in raw {
        match s.as_str() {
            "--people-contact" => contact = Some(true),
            "--no-people-contact" => contact = Some(false),
            "--people-capsules" => capsules = Capsules::Explicit(true),
            "--no-people-capsules" => capsules = Capsules::Explicit(false),
            "--crowd" => capsules = Capsules::Crowd(true),
            "--no-crowd" => capsules = Capsules::Crowd(false),
            _ => {}
        }
    }
    let contact_on = contact.unwrap_or(true);
    let capsules_on = match capsules {
        Capsules::Explicit(v) => v,
        Capsules::Crowd(v) => contact_on && v,
        Capsules::Auto => contact_on && matches!(quality, quality::Quality::High | quality::Quality::Hyper),
    };
    (contact_on, capsules_on)
}

/// Pure resolver for `--street-pbr` / `--no-street-pbr`: off by default, auto-enabled
/// under `--streetscape` unless `--no-streetscape-look` or `--no-street-pbr` is given.
pub fn street_pbr_in(args: &[String]) -> bool {
    last_switch_in(args, "street-pbr").unwrap_or_else(|| streetscape_look_auto_in(args))
}

/// `--street-pbr`: the street's physically based surface pass (eo-render
/// street_pbr.wgsl), off by default (auto-enabled under `--streetscape` unless
/// `--no-streetscape-look`); the last of it and `--no-street-pbr` wins.
pub fn street_pbr() -> bool {
    let args: Vec<String> = std::env::args().collect();
    street_pbr_in(&args)
}

/// `--house-plans [id,id...]`: turns the plans on and asks for those plans (none: asks for
/// nothing). Returns how many following arguments it took; None for any other flag.
pub(crate) fn house_plans_switch(flag: &str, next: Option<&str>) -> Option<usize> {
    if flag != "--house-plans" {
        return None;
    }
    kit_look_switch(flag);
    let id = next.filter(|v| !v.starts_with('-'));
    for id in id.into_iter().flat_map(eo_kit::house_plans::asked_ids) {
        if !eo_kit::house_plans::all().iter().any(|p| p.id == id) {
            eprintln!("--house-plans: no plan '{id}'; houses take their usual plans");
        }
    }
    eo_kit::house_plans::set_asked_plan(id);
    if shops::on() {
        shops::ask();
    }
    Some(usize::from(id.is_some()))
}

/// The kit look switches. Off by default in every run and tier: `--stucco-variety` (each
/// stucco row varies its facade within its style) and `--wall-palette-v2` (the stucco palette
/// measured from the street), `--enterable-houses` (in `--play`, the kit's houses open to walk in:
/// their front doors swing) and `--house-plans` (with `--enterable-houses`, on: a walk-in house takes
/// a floor-plan template's rooms; off, the open plan). On by default since the owner's 1:1 decision of 2026-12-03:
/// `--stucco-storey-heights` (stucco rows at least as tall as the type's measured section),
/// `--real-doors` (door leaves at least the standard 2.03 m, base plinths stopped at the
/// doors), `--front-walk-floor` (kit floors raised to the walk beside their front, foundation
/// slabs), `--row-front-floor` (each planned frame's own front: a stucco row's floor, clutter,
/// shop lights and back yards) and `--front-yards` (the front yard paved to the facade and
/// dressed). Each has its `--no-` form. Sets the switch when `flag` is one of them and says so.
/// `--house-interior-detail` (with `--enterable-houses`, on: realistic room finishes & hero props),
/// `--house-cycles-pbr` (with `--enterable-houses` + `--house-interior-detail`, on: Cycles-calibrated
/// interior shading, 4K `uv4k` hero atlases & `RtScene` static house tracing; `--no-house-cycles-pbr`
/// restores the pre-upgrade 512px non-RT look),
/// `--doelger-blueprint` (with `--enterable-houses` + `--house-interior-detail`, on: 1940s Outer Sunset
/// Henry Doelger barrel-bay/open-stair facade, swinging iron tunnel gate & open-sky roof cutouts;
/// `--no-doelger-blueprint` restores legacy `sunset-classic` + `stucco_row` 1:1).
/// Every argument parser (this one, `--play`, `--ui`, `--connect`) passes its flags here before
/// any kit tile is cooked; their tags join the tile cache key, so with a switch off its tiles
/// are as before.
pub(crate) fn kit_look_switch(flag: &str) -> bool {
    match flag {
        "--stucco-variety" | "--no-stucco-variety" => eo_kit::archetypes::stucco_row::set_variety(flag == "--stucco-variety"),
        "--victorian-detail" | "--no-victorian-detail" => eo_kit::archetypes::victorian_ornament::set_enabled(flag == "--victorian-detail"),
        "--facade-orders" | "--no-facade-orders" => eo_kit::facade_orders::set_enabled(flag == "--facade-orders"),
        "--tower-heights" | "--no-tower-heights" => {} // read by eo-data (published_height) as the city loads
        "--tower-records" | "--no-tower-records" => eo_kit::typology::set_records(flag == "--tower-records"),
        "--shed-walls" | "--no-shed-walls" => eo_kit::sheds_roofs::set_sheds(flag == "--shed-walls"),
        "--tower-roofs" | "--no-tower-roofs" => eo_kit::sheds_roofs::set_roofs(flag == "--tower-roofs"),
        "--evening-shops" | "--no-evening-shops" => eo_sky::shops::set_evening(flag == "--evening-shops"),
        "--night-balance" | "--no-night-balance" => eo_landmarks::night_balance::set(flag == "--night-balance"),
        "--cable-fittings" | "--no-cable-fittings" => eo_landmarks::golden_gate::set_cable_fittings(flag == "--cable-fittings"),
        "--tower-variety" | "--no-tower-variety" => eo_kit::archetypes::downtown_tower::set_variety(flag == "--tower-variety"),
        "--victorian-fronts" | "--no-victorian-fronts" => eo_kit::archetypes::victorian_row::set_fronts(flag == "--victorian-fronts"),
        "--victorian-post-fix" | "--no-victorian-post-fix" => eo_kit::archetypes::victorian_row::set_post_fix(flag == "--victorian-post-fix"),
        "--victorian-clad-basement" | "--no-victorian-clad-basement" => eo_kit::archetypes::victorian_row::set_clad_basement(flag == "--victorian-clad-basement"),
        "--shop-signs-lit" | "--no-shop-signs-lit" => {
            eo_sky::shops::set_signs_lit(flag == "--shop-signs-lit");
            eo_kit::clutter::set_signs_lit(flag == "--shop-signs-lit");
        }
        "--house-paints" | "--no-house-paints" => eo_kit::wall_paint::set_house_paints(flag == "--house-paints"),
        "--wall-palette-v2" | "--no-wall-palette-v2" => eo_kit::wall_paint::set_palette_v2(flag == "--wall-palette-v2"),
        "--stucco-storey-heights" | "--no-stucco-storey-heights" => eo_kit::archetypes::stucco_row::set_storey_heights(flag == "--stucco-storey-heights"),
        "--full-bay-openings" | "--no-full-bay-openings" => eo_kit::archetypes::stucco_row::set_full_bay_openings(flag == "--full-bay-openings"),
        "--stucco-front-profile" | "--no-stucco-front-profile" => eo_kit::front_profile::set(flag == "--stucco-front-profile"),
        "--bevel-free-edges" | "--no-bevel-free-edges" => eo_kit::free_edges::set(flag == "--bevel-free-edges"),
        "--real-doors" | "--no-real-doors" => eo_kit::elevation::set_real_doors(flag == "--real-doors"),
        "--plan-yard-ground" | "--no-plan-yard-ground" => eo_props::yards::set_plan_ground(flag == "--plan-yard-ground"),
        "--smooth-doors" | "--no-smooth-doors" => eo_kit::elevation::set_smooth_doors(flag == "--smooth-doors"),
        "--front-walk-floor" | "--no-front-walk-floor" => eo_street::grounding::set_front_walk_floor(flag == "--front-walk-floor"),
        "--row-front-floor" | "--no-row-front-floor" => eo_kit::pipeline::set_row_front_floor(flag == "--row-front-floor"),
        "--front-yards" | "--no-front-yards" => eo_street::grounding::set_front_yards(flag == "--front-yards"),
        "--ground-level" | "--no-ground-level" => eo_render::ground_level::set(flag == "--ground-level"),
        "--low-frontage-floor" | "--no-low-frontage-floor" => eo_render::low_frontage::set(flag == "--low-frontage-floor"),
        "--kit-relief" | "--no-kit-relief" => eo_kit::relief::set_enabled(flag == "--kit-relief"),
        "--pcg-city-infill" | "--no-pcg-city-infill" => eo_kit::pcg::set_city_infill(flag == "--pcg-city-infill"),
        "--pcg-opening-trim" | "--no-pcg-opening-trim" => eo_kit::pcg::set_pcg_opening_trim(flag == "--pcg-opening-trim"),
        "--street-dress" | "--no-street-dress" => eo_street::street_dress::set_street_dress(flag == "--street-dress"),
        "--enterable-houses" | "--no-enterable-houses" => eo_render::kit::set_enterable_houses(flag == "--enterable-houses"),
        "--walk-in-shops" | "--no-walk-in-shops" => shops::set(flag == "--walk-in-shops"),
        "--front-fittings" | "--no-front-fittings" => eo_kit::fittings::set_enabled(flag == "--front-fittings"),
        "--house-plans" | "--no-house-plans" => eo_render::enterable::set_house_plans(flag == "--house-plans"),
        "--house-interior-detail" | "--no-house-interior-detail" => eo_render::enterable::set_house_interior_detail(flag == "--house-interior-detail"),
        "--house-cycles-pbr" | "--no-house-cycles-pbr" => eo_render::enterable::set_house_cycles_pbr(flag == "--house-cycles-pbr"),
        "--doelger-blueprint" | "--no-doelger-blueprint" => eo_kit::house_plans::set_doelger_blueprint(flag == "--doelger-blueprint"),
        // (off by default everywhere) foundation skirts with their sides' outward normals (eo-render scene.rs)
        "--skirt-normals" | "--no-skirt-normals" => eo_render::scene::set_skirt_normals(flag == "--skirt-normals"),
        // (off by default everywhere) the skirts' bays as flat inset panels, no dark recesses
        // (eo-render cc0.rs `set_skirt_panels`; a shader constant, no tile tag)
        "--skirt-panels" | "--no-skirt-panels" => eo_render::cc0::set_skirt_panels(flag == "--skirt-panels"),
        _ => return false,
    }
    true
}

type StreetGeometrySwitch = (&'static str, fn(bool), fn() -> bool);
const STREET_GEOMETRY_SWITCHES: &[StreetGeometrySwitch] = &[
    ("road-seams", eo_street::seams::set_road_seams, eo_street::seams::road_seams),
    ("walk-yield-strict", eo_street::plan::set_walk_yield_strict, eo_street::plan::walk_yield_strict),
    ("junction-ground", eo_street::mesh::set_junction_ground, eo_street::mesh::junction_ground),
    ("wall-coping", eo_street::mesh::set_wall_coping, eo_street::mesh::wall_coping),
    ("street-ground", eo_street::ground::set_street_ground, eo_street::ground::street_ground_on),
    ("street-islands", eo_street::ground::set_street_islands, eo_street::ground::street_islands),
    ("cut-slopes", eo_street::ground::set_cut_slopes, eo_street::ground::cut_slopes),
    ("street-relief", eo_street::ground::set_street_relief, eo_street::ground::street_relief),
    ("one-ground", eo_data::one_ground::set, eo_data::one_ground::on),
];

/// The street geometry switches (eo-street), each with its `--no-` form, all on by default but
/// `--one-ground` and `--street-relief` (opt-in): `--road-seams` (eo-street
/// `seams`: two carriageways alongside each other meet at one surface), `--walk-yield-strict`
/// (`plan`: a junction's walks yield strictly), `--junction-ground` (`mesh`: junction pads and
/// corners follow the ground between their mouths), `--wall-coping` (`mesh`: a retaining wall
/// behind a walk stands proud under a coping), `--street-ground` (`ground`: the 2 m street
/// ground drawn round the streets), `--street-islands` (`ground`: kerbed islands inside road
/// rings), `--cut-slopes` (`ground`: graded cut slopes behind walks), `--street-relief`
/// (`ground`: with the one ground, the measured ground behind walks, not the cut slope) and `--one-ground` (eo-data `one_ground`: one ground height for the
/// street, the terrain, the seats and collision). Sets the switch when `flag` is one of them and says so. Every argument parser
/// (this one, `--play`, `--ui`) passes its flags here before any street world is built; the
/// street world's cache key holds them (eo-street `world_cache::switches`).
pub(crate) fn street_geometry_switch(flag: &str) -> bool {
    let (name, on) = match flag.strip_prefix("--no-") {
        Some(name) => (name, false),
        None => match flag.strip_prefix("--") {
            Some(name) => (name, true),
            None => return false,
        },
    };
    let Some((_, set, _)) = STREET_GEOMETRY_SWITCHES.iter().find(|(key, _, _)| *key == name) else { return false };
    set(on);
    true
}

/// The subway switches accepted across every mode (`main.rs`, `--play`, `--ui`, `--connect`),
/// initialized once at process startup in `subway_flags()` before any mode intercepts.
pub(crate) const SUBWAY_SWITCHES: &[&str] = &[
    "--trains", "--no-trains", "--no-trains-cache", "--trains-cache",
    "--muni-lrv4", "--no-muni-lrv4",
    "--train-patina", "--no-train-patina",
    "--rail-riders", "--no-rail-riders",
    "--rail-entrances", "--no-rail-entrances",
    "--rail-terminal", "--no-rail-terminal",
    "--rail-cabin", "--no-rail-cabin", "--rail-destinations", "--no-rail-destinations",
    "--central-subway", "--no-central-subway",
    "--mission-stations", "--no-mission-stations",
    "--rail-information", "--no-rail-information",
    "--rail-glazing", "--no-rail-glazing",
    "--rail-gestures", "--no-rail-gestures",
    "--subway",
    "--no-subway",
    "--subway-art",
    "--no-subway-art",
    "--no-station-textures",
    "--running-escalators",
    "--no-running-escalators",
    "--lift-interior",
    "--no-lift-interior",
    "--well-daylight",
    "--no-well-daylight",
];

/// Process-wide subway feature toggles resolved once at startup (last switch wins).
/// Both `subway` and `subway_art` are off by default in every mode and tier on the literal line;
/// the play look (`--play`, `--play-look`) turns them on through `PlayGlobals` (`--no-subway` wins).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubwayFlags {
    pub subway: bool,
    pub subway_art: bool,
    pub running_escalators: bool,
    pub lift_interior: bool,
    pub well_daylight: bool,
}

impl SubwayFlags {
    pub fn from_args(args: &[String]) -> Self {
        Self {
            subway: last_switch_in(args, "subway").unwrap_or(false),
            subway_art: last_switch_in(args, "subway-art").unwrap_or(false),
            running_escalators: last_switch_in(args, "running-escalators").unwrap_or(true),
            lift_interior: last_switch_in(args, "lift-interior").unwrap_or(true),
            well_daylight: last_switch_in(args, "well-daylight").unwrap_or(true),
        }
    }

    pub fn apply(self) {
        eo_landmarks::features::set_subway(self.subway);
        eo_landmarks::features::set_subway_art(self.subway_art);
        eo_landmarks::features::set_running_escalators(self.running_escalators);
        eo_landmarks::features::set_lift_interior(self.lift_interior);
        eo_landmarks::features::set_well_daylight(self.well_daylight);
        if eo_landmarks::features::subway() {
            eo_net::game::set_subway(true);
        }
    }
}

fn subway_flags() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    SubwayFlags::from_args(&args).apply();
}

/// Real surveyed Ferry Building architecture, walkable 200 m Great Nave interior,
/// and Embarcadero corridor plaza furniture: enabled natively by default across
/// every launch mode (`--play`, `--ui`, `--connect`, default window, `--shots`, `--bench`),
/// while `--no-ferry-architecture`, `--no-ferry-interior`, and `--no-corridor-plaza-arch`
/// cleanly disable each feature for parity and A/B timing.
fn ferry_corridor_flags() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    eo_landmarks::features::set_ferry_architecture(last_switch_in(&args, "ferry-architecture").unwrap_or(true));
    eo_landmarks::features::set_ferry_interior(last_switch_in(&args, "ferry-interior").unwrap_or(true));
    eo_landmarks::features::set_corridor_plaza_arch(last_switch_in(&args, "corridor-plaza-arch").unwrap_or(true));
}

/// The last of `--<name>` and `--no-<name>` in `args`: on, off or not given.
fn last_switch_in(args: &[String], name: &str) -> Option<bool> {
    let (on, off) = (format!("--{name}"), format!("--no-{name}"));
    args.iter().rev().find(|a| a.as_str() == on || a.as_str() == off).map(|a| a.as_str() == on)
}

/// (`--sf-city-bus`, `--no-sf-city-bus`) Whether the new city bus is drawn; an error while this
/// build has no pins of its files.
pub(crate) fn sf_city_bus(switch: &str) -> Result<bool> {
    let on = switch == "--sf-city-bus";
    if on {
        eo_agents::catalog::city_bus_ready()?;
    }
    Ok(on)
}

/// (`--bus-livery`) Its zones are compiled into the cars' materials (look.rs `BUS_LIVERY`), so
/// it turns `--car-materials` on, as `--car-lamps` does.
pub(crate) fn bus_livery_needs(raw: &[String], a: &mut Args) {
    if raw.iter().rev().find(|s| *s == "--bus-livery" || *s == "--no-bus-livery").is_some_and(|s| s == "--bus-livery") {
        a.look.car_materials = 1;
    }
}

/// The last of `--<name>` and `--no-<name>` on the command line: on, off or not given.
pub(crate) fn last_switch(name: &str) -> Option<bool> {
    let args: Vec<String> = std::env::args().collect();
    last_switch_in(&args, name)
}

/// (`--uv0-maps` / `--no-uv0-maps`) Pure resolver for runtime Path B `F_UV0_MAPS` auto-enable (default ON).
pub fn uv0_maps_enabled_in(args: &[String]) -> bool {
    last_switch_in(args, "uv0-maps").unwrap_or(true)
}

/// (`--uv0-maps` / `--no-uv0-maps`) Whether runtime Path B auto-enables `ShaderFeatures::uv0_maps`
/// whenever any `F_UV0_MAPS` material is registered in `MaterialTable`.
pub fn uv0_maps_enabled() -> bool {
    let args: Vec<String> = std::env::args().collect();
    uv0_maps_enabled_in(&args)
}

/// (`--world-decals` / `--no-world-decals`) Pure resolver for generalized Y-banded world PBR weathering decals (default ON).
pub fn world_decals_enabled_in(args: &[String]) -> bool {
    last_switch_in(args, "world-decals").unwrap_or(true)
}

/// (`--world-decals` / `--no-world-decals`) Whether generalized Y-banded world PBR weathering decals are active.
pub fn world_decals_enabled() -> bool {
    let args: Vec<String> = std::env::args().collect();
    world_decals_enabled_in(&args)
}

/// The last of `--<sub_name>`/`--no-<sub_name>` or `--<group>`/`--no-<group>` on the command line.
fn group_switch(sub: &str, group: &str) -> Option<bool> {
    let (s_on, s_off) = (format!("--{sub}"), format!("--no-{sub}"));
    let (g_on, g_off) = (format!("--{group}"), format!("--no-{group}"));
    std::env::args()
        .rev()
        .find(|a| *a == s_on || *a == s_off || *a == g_on || *a == g_off)
        .map(|a| a == s_on || a == g_on)
}

/// Street PBR sub-features (all expanded by `--street-pbr`).
pub fn street_wear() -> bool {
    street_pbr()
}

pub fn road_wear() -> bool {
    group_switch("road-wear", "street-pbr").unwrap_or(false)
}

pub fn pavement_age() -> bool {
    group_switch("pavement-age", "street-pbr").unwrap_or(false)
}

/// `--streetscape`: opt-in worldwide `eo-streetscape` layout & semantic tile
/// pass (propagated to `StreetOptions::streetscape` and `TileMesh::semantics`).
/// Off by default; the last of it and `--no-streetscape` wins.
pub fn streetscape() -> bool {
    last_switch("streetscape").unwrap_or(false)
}

/// `--pad-cap-hull` / `--no-pad-cap-hull`: a junction holds the ground carpet down under its
/// pad only (eo-street `options::pad_cap_hull`); off by default (S16), the last switch wins.
pub fn pad_cap_hull() -> bool {
    last_switch("pad-cap-hull").unwrap_or(false)
}

/// `--far-walk-yield` / `--no-far-walk-yield`: the far and coarse street levels yield and
/// narrow walks as the near level does (eo-street `options::far_walk_yield`); on by
/// default, the last switch wins.
pub fn far_walk_yield() -> bool {
    last_switch("far-walk-yield").unwrap_or(true)
}

/// `--streetscape-level-sections` / `--no-streetscape-level-sections`: (`--streetscape`) ground
/// streets laid level across from their centreline ground (eo-street
/// `options::streetscape_level_sections`); on by default, the last switch wins.
pub fn streetscape_level_sections() -> bool {
    last_switch("streetscape-level-sections").unwrap_or(true)
}

/// `--streetscape-close-kerbs` / `--no-streetscape-close-kerbs`: (`--streetscape`) open kerb
/// edges over the carriageway get their kerb face (eo-street `options::streetscape_close_kerbs`);
/// on by default, the last switch wins.
pub fn streetscape_close_kerbs() -> bool {
    last_switch("streetscape-close-kerbs").unwrap_or(true)
}

/// `--streetscape-apron-ownership` / `--no-streetscape-apron-ownership`: (`--streetscape`) a
/// frontage apron or bank covers only the ground nearer its own walk edge than a facing one
/// (eo-street `options::streetscape_apron_ownership`); on by default, the last switch wins.
pub fn streetscape_apron_ownership() -> bool {
    last_switch("streetscape-apron-ownership").unwrap_or(true)
}

/// `--streetscape-verge-banks` / `--no-streetscape-verge-banks`: (`--streetscape`) ground
/// falling away behind a walk gets an earth bank where it fits (eo-street
/// `options::streetscape_verge_banks`); off by default (S16), the last switch wins.
pub fn streetscape_verge_banks() -> bool {
    last_switch("streetscape-verge-banks").unwrap_or(false)
}

/// `--streetscape-paint-over` / `--no-streetscape-paint-over`: (`--streetscape`) green bike
/// crossings are paint on the junction asphalt and every ground marking clears the asphalt
/// across its whole face (eo-street `options::streetscape_paint_over`); on by default, the last
/// switch wins.
pub fn streetscape_paint_over() -> bool {
    last_switch("streetscape-paint-over").unwrap_or(true)
}

/// `--kit-wall-feet` / `--no-kit-wall-feet`: the fronts' base courses carried below the floor
/// (eo-kit `typology::wall_feet`, `WALL_FOOT_BELOW_FLOOR_M`). On with `--streetscape`, off
/// without it (the kit as before the global street creator's merge); the last switch wins.
pub fn kit_wall_feet() -> bool {
    last_switch("kit-wall-feet").unwrap_or_else(streetscape)
}

/// `--signal-corridor-finishes` / `--no-signal-corridor-finishes`: the signal poles' corridor
/// finishes (eo-props `signal_poles::corridor_finishes`). On with `--streetscape`, off without
/// it; the last switch wins.
pub fn signal_corridor_finishes() -> bool {
    last_switch("signal-corridor-finishes").unwrap_or_else(streetscape)
}

/// `--fit-name-blades` / `--no-fit-name-blades`: mast arm name signs scaled to fit their gap
/// (eo-props `signal_poles::fit_name_blades`). On with `--streetscape`, off without it; the
/// last switch wins.
pub fn fit_name_blades() -> bool {
    last_switch("fit-name-blades").unwrap_or_else(streetscape)
}

/// `--sign-art-fallback` / `--no-sign-art-fallback`: the procedural sign art when the official
/// art is missing (eo-props `sign_atlas::art::set_fallback`). On with `--streetscape`, off
/// without it; the last switch wins.
pub fn sign_art_fallback() -> bool {
    last_switch("sign-art-fallback").unwrap_or_else(streetscape)
}

/// `--auto-merge` / `--no-auto-merge` (under `--streetscape`): Phase I safe near-miss
/// endpoint snapping & auto-merge (`eo_street::options::auto_merge_gaps`). Default true.
pub fn auto_merge_gaps() -> bool {
    last_switch("auto-merge").unwrap_or(true)
}

/// `--procedural-signs` / `--no-procedural-signs` (under `--streetscape`): S7 + `eo-props`
/// procedural sign fill behind SF's surveyed inventory (`eo_street::options::procedural_signs`).
/// Default true.
pub fn procedural_signs() -> bool {
    last_switch("procedural-signs").unwrap_or(true)
}

/// `--streetscape-traffic-laws` / `--no-streetscape-traffic-laws` (under `--streetscape`):
/// stream lossless merged `StreetContract` traffic laws into `eo-sim`. Default true.
pub fn streetscape_traffic_laws() -> bool {
    last_switch("streetscape-traffic-laws").unwrap_or(true)
}

/// Pure resolver for `--streetscape-look` / `--no-streetscape-look`:
/// auto-enabled whenever `--streetscape` is ON unless `--no-streetscape-look` is explicitly
/// passed; off by default when `--streetscape` is OFF (unless `--streetscape-look` is given).
pub fn streetscape_look_in(args: &[String]) -> bool {
    last_switch_in(args, "streetscape-look")
        .unwrap_or_else(|| last_switch_in(args, "streetscape").unwrap_or(false))
}

/// Whether `--streetscape` is ON and its auto-enabled AAA street PBR look stack is active
/// (i.e. `--no-streetscape-look` was NOT passed).
pub fn streetscape_look_auto_in(args: &[String]) -> bool {
    last_switch_in(args, "streetscape").unwrap_or(false) && streetscape_look_in(args)
}

/// `--streetscape-look`: layout-driven street & sidewalk PBR/weathering
/// (eo-render `StreetVertexSemantics`, `street_pbr.wgsl` `ssl_*`, `SF_STREETSCAPE_LOOK`),
/// accepting explicit per-vertex layout semantics with clean legacy fallback.
/// Auto-enabled whenever `--streetscape` is ON unless `--no-streetscape-look` is passed;
/// off by default without `--streetscape`. The last of it and `--no-streetscape-look` wins.
pub fn streetscape_look() -> bool {
    let args: Vec<String> = std::env::args().collect();
    streetscape_look_in(&args)
}

/// Pure resolver for `--aged-signs` / `--no-aged-signs`:
/// auto-enabled whenever `--streetscape` (with `--streetscape-look`) is ON unless
/// `--no-aged-signs` is explicitly passed; also usable standalone via `--aged-signs`;
/// off by default (`medium` compiles `SF_AGED_SIGNS` completely out).
pub fn aged_signs_in(args: &[String]) -> bool {
    last_switch_in(args, "aged-signs").unwrap_or_else(|| streetscape_look_auto_in(args))
}

/// `--aged-signs` / `--no-aged-signs`: physically grounded weathered traffic, street-name,
/// and storefront signage (`SF_AGED_SIGNS`, `eo_props::signs::set_aged_signs`).
/// Auto-enabled when `--streetscape` (with `--streetscape-look`) is ON unless `--no-aged-signs`
/// is passed; off by default (`medium` parity). The last of it and `--no-aged-signs` wins.
pub fn aged_signs() -> bool {
    let args: Vec<String> = std::env::args().collect();
    aged_signs_in(&args)
}

/// `--streetscape-far-lod` (under `--streetscape`): cook the static far and coarse street
/// levels of every tile from a full `eo-streetscape` solve at startup, as before
/// (`eo_street::options::streetscape_far_lod`). Off by default: those levels are the default
/// builder's and only the near level streamed round the camera is the `eo-streetscape`
/// layout. The last of it and `--no-streetscape-far-lod` wins.
pub fn streetscape_far_lod() -> bool {
    last_switch("streetscape-far-lod").unwrap_or(false)
}

/// `--smooth-curb-step`: smooth angled pedestrian curb traversal without jumping
/// (`eo_player::Character::smooth_curb_step`). Off by default; last switch wins.
pub fn smooth_curb_step() -> bool {
    last_switch("smooth-curb-step").unwrap_or(false)
}

/// `--sidewalk-blend`: automatic walkable sidewalk-to-ground blending and flush
/// urban plaza stitching (`eo_street::options::sidewalk_blend`). Off by default.
pub fn sidewalk_blend() -> bool {
    last_switch("sidewalk-blend").unwrap_or(false)
}

/// `--driveway-cuts`: real 3D depressed driveway, drive-through, and parking-lot
/// curb cuts with flared wings in `--streetscape` (`eo_street::options::driveway_cuts`).
/// Off by default.
pub fn driveway_cuts() -> bool {
    last_switch("driveway-cuts").unwrap_or(false)
}

/// Pure resolver for `--real-paving` / `--no-real-paving`.
pub fn real_paving_in(args: &[String]) -> bool {
    last_switch_in(args, "real-paving").unwrap_or_else(|| streetscape_look_auto_in(args))
}

/// `--real-paving`: planet-ready 3-tier street, sidewalk, plaza, and curb paving
/// materials (`eo_street::options::real_paving`, `eo_render::street_pbr::real_paving`).
/// Off by default; auto-enabled under `--streetscape` unless `--no-streetscape-look` or `--no-real-paving`.
pub fn real_paving() -> bool {
    let args: Vec<String> = std::env::args().collect();
    real_paving_in(&args)
}

/// `--switchback-streets`: universal Z-style serpentine switchback roadways, concentric
/// rounded curb rims, curved retaining walls & watertight teardrop planter terraces in
/// `--streetscape` (`eo_street::options::switchback_streets`). Off by default.
pub fn switchback_streets() -> bool {
    last_switch("switchback-streets").unwrap_or(false)
}

/// `--real-switchbacks`: localized 1:1 curve-aligned 4K brick switchbacks, light-grey curved
/// retaining walls, flanking brick stairs, and terraced gardens activated strictly on switchback
/// tiles without enabling full citywide `--streetscape`. Off by default; on in `--play-look`.
pub fn real_switchbacks() -> bool {
    last_switch("real-switchbacks").unwrap_or(false)
}

pub fn street_tapers() -> bool {
    group_switch("street-tapers", "street-survey").unwrap_or(false)
}

pub fn bikeways() -> bool {
    group_switch("bikeways", "street-survey").unwrap_or(false)
}

/// `--bike-lane-green` (with `--bikeways`; on in `--play` and `--play-look`,
/// play.rs): the bike lane's green drawn at the standards' colour (eo-street
/// `bikeway::srgb_bytes`); `--no-bike-lane-green` draws it as before.
pub fn bike_lane_green() -> bool {
    last_switch("bike-lane-green").unwrap_or(false)
}

/// `--white-posts` (opt-in in every mode, not in the play look): a bike lane's
/// tubular markers keep their white paint, none of the road paint's wear
/// (eo-render `weathering::white_posts`); `--no-white-posts` as before.
pub fn white_posts() -> bool {
    last_switch("white-posts").unwrap_or(false)
}

/// Pure resolver for `--matte-lane-paint` / `--no-matte-lane-paint`.
pub fn matte_lane_paint_in(args: &[String]) -> bool {
    last_switch_in(args, "matte-lane-paint").unwrap_or_else(|| streetscape_look_auto_in(args))
}

/// `--matte-lane-paint`: a wide coloured surfacing (a green bike lane) as rough as the
/// road (eo-render `weathering::matte_lane_paint`); auto-enabled under `--streetscape`
/// unless `--no-streetscape-look` or `--no-matte-lane-paint` is given.
pub fn matte_lane_paint() -> bool {
    let args: Vec<String> = std::env::args().collect();
    matte_lane_paint_in(&args)
}

/// Pure resolver for `--market-brick` / `--no-market-brick`.
pub fn market_brick_in(args: &[String]) -> bool {
    last_switch_in(args, "market-brick").unwrap_or_else(|| streetscape_look_auto_in(args))
}

/// `--market-brick`: Market Street's footways between The Embarcadero and Octavia
/// Boulevard in the surveyed red brick herringbone (eo-street `special_paving`).
/// Off by default, on in the play look and under `--streetscape` (unless
/// `--no-streetscape-look` or `--no-market-brick`); the last switch wins.
pub fn market_brick() -> bool {
    let args: Vec<String> = std::env::args().collect();
    market_brick_in(&args)
}

pub fn street_glare() -> bool {
    street_pbr()
}

pub fn quay_fill() -> bool {
    last_switch("water-detail").unwrap_or(false)
}

static BRIDGE_DETAIL_DEFAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set stored settings default for `--bridge-detail` (startup only, before world build).
pub fn set_bridge_detail(on: bool) {
    BRIDGE_DETAIL_DEFAULT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `--bridge-detail`: the Golden Gate's opt-in detail preview, off by default
/// (left out, the bridge draws as before). It draws only the parts the
/// bridges' own passes leave as exported (eo-landmarks golden_gate.rs).
/// `--no-bridge-detail` is not its off form: it is those passes' kill switch
/// (`eo_landmarks::suspension::BridgeFeatures::detail`), so with both given
/// the preview's legs and portal struts stand in for the passes' detail.
pub fn bridge_detail() -> bool {
    std::env::args().any(|a| a == "--bridge-detail")
        || (!std::env::args().any(|a| a == "--no-bridge-detail")
            && BRIDGE_DETAIL_DEFAULT.load(std::sync::atomic::Ordering::Relaxed))
}

pub struct World {
    pub house_layer_count: u32,
    /// (`--supermarket`) the market's UV0 map layers in the kit texture array, after the
    /// shore rock's and before the house's (0 without it).
    pub supermarket_layer_count: u32,
    /// (`--park-aaa-assets`) Golden Gate Park UV0-mapped hero & CC0 GLB texture layers in the
    /// kit texture array, after the market's and before the Phase 3 heroes', the gas station's and the house's (0 without it).
    pub park_aaa_layer_count: u32,
    /// (`--uv0-maps`) Phase 3 hero GLB (`station_modular`, `ggb_heroes`, `city_heroes`) UV0
    /// texture layers in the kit texture array, after park AAA and before the house's (0 when empty).
    pub hero_uv0_layer_count: u32,
    /// (`--gas-station`) the fuel station's UV0 graphic/decal texture layers in the kit texture
    /// array, after the Phase 3 heroes' (`hero_uv0_layer_count`) and before the house's (0 without it).
    pub gas_station_layer_count: u32,
    /// (`--supermarket`) the walkable Bay Market and where its doors and objects are in the scene.
    pub supermarket: Option<Arc<supermarket::Supermarket>>,
    pub supermarket_handles: Option<supermarket::SupermarketSceneHandles>,
    /// (`--gas-station`) the hand-built fuel station on 19th Avenue (gas_station.rs).
    pub gas_station: Option<Arc<gas_station::GasStation>>,
    pub gas_station_objects: Option<(usize, usize)>,
    /// (`--subway-art`) the station art's objects in the scene's table (station.rs).
    pub station_objects: Option<(usize, usize)>,
    /// (`--beaver-house`) the playable house's objects in the scene's table (house.rs).
    pub house_objects: Option<(usize, usize)>,
    /// (`--subway-art`) base vertex index where `station` was appended to `scene.vertices`.
    pub station_vertex_base: usize,
    /// (`--subway-art`) verified station art handle (retained for faregate door leaf lookup).
    pub station: Option<Arc<station::Station>>,
    /// (`--subway-art`) the station's camera zone (sky.rs `set_station`).
    pub station_zone: Option<eo_render::sky::StationZone>,
    /// (`--subway-art`) its textured materials, resolved to the CC0 layers in models.rs.
    pub station_textures: Option<station::Textures>,
    /// (`--uv0-maps`, `--subway`) dynamic 72-inch clear polycarbonate Next-Gen faregate door
    /// leaves and emerald Clipper tap-confirmation beacons handed directly to `SubwayLife`.
    pub hero_faregate_leaves: Vec<subway_life::DoorLeaf>,
    pub hero_faregate_beacons: Vec<subway_life::GateBeacon>,
    /// The lifts in the collision world's order (eo-net `decks_of`), and their cars as drawn (lifts.rs), cut from
    /// the scene's vertices while it holds them: the clip bench's rides (`"ride"`).
    pub lift_defs: Vec<eo_player::LiftDef>,
    pub lift_cars: Option<std::sync::Mutex<lifts::LiftVisuals>>,
    /// (`--ferry-architecture`) Live 4-face Ferry Building tower clock hands animated to `time_of_day`.
    pub ferry_clock: Option<std::sync::Mutex<ferry_clock::FerryClockVisuals>>,
    pub house_vertex_base: usize,
    pub house: Option<Arc<house::House>>,
    pub stucco_house: Option<Arc<house_furnishings::StuccoHouseInterior>>,
    pub house_items: Option<Arc<house_items::HouseItems>>,
    /// (`--front-fittings`) the fitting textures' full-size layers.
    pub fittings_uv4k: Vec<cc0_runtime::Uv4kSpec>,
    pub stucco_house_objects: Option<(usize, usize)>,
    pub stucco_house_dynamic: Option<house_furnishings::StuccoHouseDynamic>,
    pub park: Option<Arc<park::Preview>>,
    pub paths: DataPaths,
    pub city: Arc<City>,
    pub elevation: ElevationGrid,
    pub scene: Scene,
    pub authored: Arc<AuthoredSet>,
    /// The kit bake, running on its own thread; None when nothing textured draws.
    pub kit_rx: Option<Receiver<Result<(KitUpload, f64), String>>>,
    /// Slice 3: the kit buildings (groups, tiles, palette) and the planner's
    /// city, being built on its own thread.
    pub kit: Option<Arc<KitSet>>,
    pub kit_city_rx: Option<Receiver<Result<(Arc<eo_kit::city::KitCity>, String), String>>>,
    /// (`--shop-light`, `--neon-lights`) the shop windows' & neon signs' lights, placed beside
    /// the load from the moment the planner's city is built (models.rs `spawn_shop_lights`),
    /// keyed by `(shop_light_level, neon_lights)`; taken by `ModelRuntime::start`.
    pub shop_lights: Option<((u8, bool), Receiver<models::ShopLights>)>,
    /// Slice 4: street tiles (groups after the kit's) and the street world.
    pub street: Option<Arc<eo_render::street::StreetSet>>,
    pub load_ms: LoadTimes,
    /// the street's scanned sets (public/assets), and whether they came from the cache.
    pub street_maps: Option<(Arc<eo_assets::street_maps::StreetMaps>, bool)>,
    /// the facade-detail-v1 sheet (public/assets, verified, cached decoded).
    pub facade_detail: Option<Arc<eo_assets::facade_detail::FacadeDetail>>,
    /// the citywide shore field and the FFT spectrum (drawn unless `--no-water`).
    pub water: Option<Arc<eo_water::WaterData>>,
    pub dive_sites: Vec<dive_sites::Site>,
    pub marine_floor: Option<eo_render::ocean_life::field::Sampler>,
    /// The corridor's pier piles and decks (eo-landmarks `waterfront::pier_piles`), for `--pier-piles`.
    pub pier_piles: Option<Arc<eo_landmarks::waterfront::PierPiles>>,
    /// what the scene build added (LOD groups after the street's, the wire members).
    pub landmarks: Option<Arc<eo_render::landmarks::LandmarkStatic>>,
    /// Citywide mapped SF inland lakes/lagoons/reservoirs (`eo-landmarks::InlandWater`),
    /// shared by terrain carving, `LiquidBedSource` bank reflections, and `eo-player` water depth.
    pub inland_water: Option<Arc<eo_landmarks::InlandWater>>,
    /// the far layer's cells (every building drawn as a building, in one cell each).
    pub hlod: Option<Arc<eo_render::hlod_bake::HlodSet>>,
    /// the distant trees, gathered on their own thread during the load.
    pub hlod_trees: Option<Receiver<eo_render::hlod_trees::FarTreeList>>,
    /// the grade-separated roads (`--structures` with streets; built beside
    /// the load, structures.rs), shared by the renderer, the player's ground,
    /// the agents' feed, the props world and the in-process server. None without the switch.
    pub structures: Option<Arc<eo_structures::StructureWorld>>,
    /// what the renderer draws of them (groups, materials, the static far
    /// and coarse levels, the arena they need); None without the switch or
    /// for an empty world.
    pub structures_drawn: Option<Arc<eo_render::structures::StructurePrepared>>,
    /// the berths along the harbours' floating docks (eo-landmarks), where the
    /// props draw the moored boats; empty without the docks.
    pub berths: Arc<Vec<eo_landmarks::floating_docks::Berth>>,
    /// The boats in those berths (eo-props `boats::moor`) as the physics floats them
    /// (eo-player `harbour`), and each one's body (`eo_props::boats::BODIES`); None
    /// without boats (`--no-boats`, `--no-props2`, no berths).
    pub fleet: Option<Arc<eo_player::harbour::Fleet>>,
    pub fleet_bodies: Arc<Vec<usize>>,
    pub beach_picnics: Arc<[beach_life::Picnic]>,
    pub boat_interiors: Arc<Vec<boat_interiors::InteriorAsset>>,
    /// Rendered landmark footways: quay aprons, pier decks and plazas.
    /// Local play uses these triangles for collision and the crowd for footing.
    pub footway_decks: Arc<Vec<[[f32; 3]; 3]>>,
    /// (`--no-landmark-colliders` off, play) The landmarks' drawn meshes as play's collision
    /// solids (solids.rs `landmark_solids`); None outside play or without landmarks.
    pub landmark_solids: Option<Arc<eo_player::solids::MeshSolids>>,
    /// The records a landmark draws (the kit draws nothing there), ids without `sf-building-`.
    pub landmark_claims: Arc<HashSet<String>>,
    /// (play, `--no-kit-prisms` / `--no-kit-part-colliders` off) The planner's city once it is built,
    /// for the kit's collision solids (solids.rs `KitSolids`); empty until then.
    pub kit_city_shared: Arc<std::sync::OnceLock<Arc<eo_kit::city::KitCity>>>,
    /// The visible float sides and guide piles used by local hull contacts.
    pub dock_walls: Vec<[[f64; 3]; 3]>,
    /// (`--garage-structures`) The garages' excavations the scene's terrain was cut with, for
    /// play's collision ground (None without the rule).
    pub garage_cuts: Option<Arc<eo_structures::cut_ground::CutIndex>>,
    /// The drawn east sidewalk, kept at its own elevation for crowd contacts.
    pub bridge_walk: Option<Arc<eo_agents::feed::Decks>>,
    pub promenades: Vec<eo_landmarks::promenade::Surfaces>,
    /// GPU-instanced Russian Hill botanicals routed through `switchback_plants` (empty when `--no-russian-hill-detail`).
    pub russian_hill_plants: Arc<Vec<eo_landmarks::russian_hill_detail::CorridorPlant>>,
    /// (`--grown-palms`) the corridor's surveyed palms, planted by the props (empty without it).
    pub corridor_palms: Arc<Vec<eo_landmarks::palms::CorridorPalm>>,
    /// GPU-instanced Fillmore–Geary retaining-wall planter & Webster courtyard shrubs
    /// routed through `switchback_plants` (empty when `--no-fillmore-geary-detail`).
    pub fillmore_geary_plants: Arc<Vec<eo_landmarks::russian_hill_detail::CorridorPlant>>,
    /// The terrain's drawn heights and colours on the elevation grid, copied out of
    /// `scene` once at the load for the vegetation and the ocean floor (None when
    /// neither reads them): `scene`'s vertices are freed once uploaded.
    pub terrain_grid: Option<Arc<props::vegetation::TerrainGrid>>,
    /// `scene.vertices` and `scene.indices` were freed after the renderer took them
    /// (`release_scene_geometry`); the objects and the stats stay.
    pub scene_released: bool,
    /// The house door's leaf as built, kept when the scene's vertices are freed (a clip swings it).
    pub(crate) house_door_rest: Vec<(usize, Vec<eo_render::scene::Vertex>)>,
    /// (`--npc-life`) The semantic place index (homes, workplaces, shops, cafes,
    /// parks, landmarks) the residents' routines read, loaded beside the world
    /// only with the switch (None without it).
    pub places: Option<Arc<eo_data::places::PlaceIndex>>,
    /// Cooked regional farshore terrain (`eo-farshore`), shared by the far
    /// layer renderer and `WorldGround` collision outside the SF grid.
    pub farshore: Option<Arc<eo_farshore::FarTerrain>>,
}

fn floating_dock_walls(structures: &[eo_landmarks::set::Structure], sea: f64) -> Vec<[[f64; 3]; 3]> {
    use eo_landmarks::floating_docks::{FLOAT_DRAFT_M, FREEBOARD_M};
    let Some(docks) = structures.iter().find(|s| s.name == "waterfront:floating-docks") else {
        return Vec::new();
    };
    let vertices = &docks.mesh.positions;
    docks.mesh.indices.chunks_exact(3).filter_map(|indices| {
        let point = |index: u32| {
            let start = 3 * index as usize;
            let p = vertices.get(start..start + 3)?;
            Some(glam::DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
        };
        let [a, b, c] = [point(indices[0])?, point(indices[1])?, point(indices[2])?];
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let min_y = a.y.min(b.y).min(c.y);
        let max_y = a.y.max(b.y).max(c.y);
        // The deck tops already provide a separate walking surface.
        (normal != glam::DVec3::ZERO && normal.y.abs() < 0.25
            && min_y <= sea + FREEBOARD_M && max_y >= sea - FLOAT_DRAFT_M)
            .then_some([a.to_array(), b.to_array(), c.to_array()])
    }).collect()
}

impl World {
    /// First house finish in the uploaded texture array. Keep this order
    /// in sync with the map appends in load_world and the scan bindings.
    fn house_first_layer(&self) -> usize {
        let kit = &self.authored.materials;
        kit.layers.len()
            + usize::from(kit.by_name(eo_render::seabed::rock_maps::NAME).is_some())
            + self.supermarket_layer_count as usize
            + self.park_aaa_layer_count as usize
            + self.hero_uv0_layer_count as usize
            + self.gas_station_layer_count as usize
    }

    /// Free the static scene's CPU vertices and indices (~0.9 GB for the city) once the
    /// renderer has them. Nothing reads them after `make_renderer`: the front door keeps
    /// its own leaf, the vegetation and the ocean floor read `terrain_grid`, and the
    /// objects (which later code filters by kind) stay.
    pub fn release_scene_geometry(&mut self) {
        if let Some(house) = self.house.as_ref().filter(|_| !self.scene_released) {
            match crate::house::Door::rest(house, &self.scene, self.house_vertex_base) {
                Ok(rest) => self.house_door_rest = rest,
                Err(e) => eprintln!("house door: {e:#}"),
            }
        }
        self.scene.vertices = Vec::new();
        self.scene.indices = Vec::new();
        self.scene_released = true;
    }
}

/// the JS street ground materials' scanned sets, as
/// `STREET_SURFACE_PBR_SETS` names them (eo-street/data/street-material.json).
fn spawn_street_maps(repo_root: std::path::PathBuf, cache: Option<std::path::PathBuf>) -> std::thread::JoinHandle<Result<(eo_assets::street_maps::StreetMaps, bool)>> {
    std::thread::spawn(move || {
        let m = eo_street::material::StreetMaterial::get();
        let (a, c) = (&m.pbr_sets.carriageway, &m.pbr_sets.concrete);
        let sets = [
            (a.id.as_str(), a.provenance.as_str(), a.diffuse.as_str(), a.nra.as_str()),
            (c.id.as_str(), c.provenance.as_str(), c.diffuse.as_str(), c.nra.as_str()),
        ];
        // (`--no-street-scan-cracks` off) the asphalt scan's crack coverage in its alpha
        let cracks = eo_render::street_render::scan_crack_mask(a.tile_metres);
        eo_assets::street_maps::load_cached(&repo_root, &sets, cache.as_deref(), cracks)
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadTimes {
    pub city_ms: f64,
    pub elevation_ms: f64,
    pub land_cover_ms: f64,
    pub authored_prepare_ms: f64,
    pub kit_prepare_ms: f64,
    pub scene_build_ms: f64,
}

pub fn cache_dir(args: &Args) -> Option<std::path::PathBuf> {
    if args.no_cache {
        return None;
    }
    Some(args.cache_dir.clone().unwrap_or_else(eo_assets::default_cache_dir))
}

/// Where the lawn blades' chunks are cached (`--no-lawn-blades-cache`, `--no-cache`).
pub fn lawn_cache_use(args: &Args) -> eo_render::lawn_blades::cache::CacheUse {
    eo_render::lawn_blades::cache::CacheUse { dir: cache_dir(args), read: !args.no_lawn_blades_cache }
}

pub fn load_world(args: &Args) -> Result<World> {
    load_world_with_footways(args, agents::crowd_on(), false)
}

/// Each world build starts its own terrain workers: unit tests share the machine by
/// constructing one world at a time (and set the world's process-wide switches under it).
#[cfg(test)]
static WORLD_BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn groves_requested(args: &Args, raw: &[String]) -> bool {
    cluster_scene::foliage_requested(args, raw)
        && last_switch_in(raw, "nanite-groves") == Some(true)
        && args.play_globals.as_ref().and_then(|g| g.grove_trees)
            .unwrap_or_else(|| props::grove_trees::from_args(raw))
}

fn grove_ovate_requested(args: &Args, raw: &[String]) -> bool {
    last_switch_in(raw, "grove-ovate") == Some(true) && groves_requested(args, raw)
}

fn grove_transmission_requested(args: &Args, raw: &[String]) -> bool {
    last_switch_in(raw, "grove-transmission") == Some(true)
        && args.look.nature & eo_render::look::NATURE_FOLIAGE != 0
        && groves_requested(args, raw)
}

/// The tree list's switches, before any list is loaded (the props, the corridor palms, the
/// far tree cards), so every one reads the same list: (`--inventory-trees`) the inventory's
/// trees the exported list lacks.
fn set_tree_list_switches(args: &Args) {
    eo_props::inventory_trees::set_enabled(args.props2.inventory_trees);
}

/// `play_solids`: play's collision world will take the drawn solids (eo-player solids.rs):
/// the landmarks' meshes are kept for it and the planner's city shared with it.
/// The planner's city on a thread of its own, started as soon as the city is loaded.
///
/// What it reads that somebody in this process sets: the roof colours (installed here first, as
/// the kit's thread does; the build itself holds none, the planner reads them later), and the
/// ground and height scales (`eo_data::groundscale`, set by the switches before `City::load`
/// reads them). Its other inputs are the city, the tenancy files and the exclusions file.
/// `eo_kit`'s planning switches, the street's options and the wall and plant settings are read
/// when a building is planned, not here.
fn planner_city_job(city: Arc<City>, repo_root: std::path::PathBuf) -> std::thread::JoinHandle<Result<Arc<eo_kit::city::KitCity>, String>> {
    std::thread::spawn(move || {
        eo_data::roof_colours::install(&repo_root);
        let tenancy = eo_kit::tenancy::Tenancy::load(&repo_root)?;
        Ok(Arc::new(eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions())))
    })
}

fn load_world_with_footways(args: &Args, keep_footways: bool, play_solids: bool) -> Result<World> {
    // the last load's floor and lot cuts are not this one's: the house takes its floor from the
    // street as built, before any cut (a second load in one process read the first's clipped
    // paving and stood 6 um lower, at a clipped corner's f32 height)
    eo_street::set_site_openings(vec![]);
    let mut laps = startup::Laps::new();
    let launch = std::env::args().skip(1).collect::<Vec<_>>();
    eo_render::rigid_vegetation::set_foliage_enabled(cluster_scene::foliage_requested(args, &launch));
    eo_render::rigid_vegetation::grove::set_enabled(groves_requested(args, &launch));
    eo_render::rigid_vegetation::grove::set_transmission(grove_transmission_requested(args, &launch));
    let palm_leaflets = args.palm_leaflets;
    // (`--palm-leaf-albedo`, opt-in) the corridor palms' leaflets at their measured reflectance.
    eo_landmarks::features::set_palm_leaf_albedo(args.props2.palm_leaf_albedo);
    eo_kit::typology::set_detail(args.kit_detail);
    eo_street::options::set_urban_curb_edges(args.urban_curb_edges);
    eo_render::park_tree_mesh::set_wind_forms(args.golden_gate_park && args.park_materials && args.park_margins);
    // one world at a time in unit tests (`WORLD_BUILD`).
    #[cfg(test)]
    let _build_guard = WORLD_BUILD.lock().unwrap_or_else(|error| error.into_inner());
    eo_render::configure_gltf_map_cache(if args.no_pbr_maps_cache { None } else { cache_dir(args) });
    eo_render::settled_uniforms::remember(cache_dir(args));
    eo_render::pipeline_threads::keep_archives(cache_dir(args));
    // street props v2 (`--no-street-props-v2`): before anything reads the props manifest.
    eo_props::props_v2::set_street_props_v2(args.props && args.props2.street_v2);
    // wall-mounted electric utility meters (`--no-wall-meter-model`): before prop library & furniture build.
    eo_props::wall_meter::set_enabled(args.props && args.props2.wall_meter_model);
    eo_props::wall_meter::set_facade_clutter_active(args.facade_clutter > 0);
    // (`--grown-palms`, opt-in) before the corridor's palms and the props library.
    eo_props::palm_kinds::set_enabled(args.props && args.props2.grown_palms);
    // the modelled signal heads (`--no-signal-models`): before the props manifest is read, as v2.
    eo_props::signal_models::set_signal_models(args.props && args.props2.signal_models);
    // the signal lenses as lights (`--no-signal-light`): before the props draw module is built.
    eo_render::props::set_signal_light(args.props2.signal_light);
    // the vegetation programme's switches (`--crown-v2` .. `--legacy-leaf-hue`, `--leaf-diag`,
    // `--veg-baseline`): before the arbor cook, the furniture walk and the props modules.
    args.props2.veg.apply();
    // (`--arbor2`, with `--arbor`) the grown arbor trees: the cook's flag and the walk's placement
    eo_props::arbor::set_arbor2(args.props2.arbor && args.props2.arbor2);
    // (`--arbor-fit`, with `--arbor2`)
    eo_props::arbor::set_arbor_fit(args.props2.arbor && args.props2.arbor2 && args.props2.arbor_fit);
    set_tree_list_switches(args);
    // (`--leaf-fall`) before the props modules are built
    eo_render::props::set_leaf_fall(args.props2.leaf_fall);
    let use_site_driveways = args.gas_station && args.site_driveways;
    if !use_site_driveways {
        eo_street::set_site_driveways(vec![]);
    }
    let mut street_plan = (args.streets && !use_site_driveways)
        .then(|| streets::spawn_plan(args.golden_gate_park && args.park_widths));
    let paths = DataPaths::discover()?;
    load_bus_sign(&paths.repo_root);
    let street_maps_job = args.streets.then(|| spawn_street_maps(paths.repo_root.clone(), cache_dir(args)));
    // the detail sheet, decoded (or read from the cache) beside the load.
    let facade_job = {
        let (root, cache) = (paths.repo_root.clone(), cache_dir(args));
        std::thread::spawn(move || eo_assets::facade_detail::load_cached(&root, cache.as_deref()))
    };
    // the shore field (baked from sf-city.json's boundary, or read from the cache) and the spectrum, beside the load
    // (also with `--no-water`: the bench's water paths are placed on the field; nothing is drawn from it then).
    farshore::spawn(&paths.repo_root, cache_dir(args)); // the far terrain, beside the load
    let water_job = Some({
        let (root, cache) = (paths.repo_root.clone(), cache_dir(args));
        std::thread::spawn(move || eo_water::load(&root, cache.as_deref()))
    });
    let t = Instant::now();
    let city = Arc::new(City::load(&paths)?);
    let city_ms = t.elapsed().as_secs_f64() * 1e3;
    // (the walk-in house) the planner's city, once: built beside the load, and handed to the kit's thread.
    let mut kit_city_job = (eo_render::kit::enterable_houses() && eo_render::enterable::house_interior_detail())
        .then(|| planner_city_job(city.clone(), paths.repo_root.clone()));
    if use_site_driveways {
        let find = |id: &str| city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == id);
        let canopy = find(gas_station::CANOPY_ID).ok_or_else(|| anyhow::anyhow!("missing the fuel canopy's footprint ({})", gas_station::CANOPY_ID))?;
        let shop = find(gas_station::SHOP_ID).ok_or_else(|| anyhow::anyhow!("missing the station shop's footprint ({})", gas_station::SHOP_ID))?;
        eo_street::set_site_driveways(gas_station::surveyed_driveways(canopy, shop, &paths.repo_root)?);
        street_plan = args.streets.then(|| streets::spawn_plan(args.golden_gate_park && args.park_widths));
    }
    let t = Instant::now();
    let elevation = ElevationGrid::load(&paths)?;
    let elevation_ms = t.elapsed().as_secs_f64() * 1e3;
    // (`--no-hill-outcrops`) the hills' scanned rock reads the aerial image through the hill
    // builder's planting map (props/vegetation.rs `city_planting`, read on first use).
    if eo_landmarks::rocks::hills::switch_on() {
        eo_landmarks::rocks::hills::install_aerial(Box::new(|x, z, side| {
            let gs = eo_data::groundscale::scale();
            crate::props::vegetation::city_planting()?.shares(x / gs, z / gs, side / gs).map(|n| eo_landmarks::rocks::hills::Aerial { bare: n.bare, soil: n.soil.max(n.warm), canopy: n.canopy })
        }));
    }
    // the bridges and the citywide shore edge, built beside the load on the drawn ground.
    // (`--grove-trees`) the groves' trees left to the coastal tree models (props/grove_trees.rs).
    eo_landmarks::grove::set_grove_trees(args.play_globals.as_ref()
        .and_then(|g| g.grove_trees).unwrap_or_else(crate::props::grove_trees::enabled));
    let landmark_job = args.landmarks.then(|| {
        let (g, p) = (elevation.clone(), paths.clone());
        // `--no-landmarks2` builds the set as the first landmarks slice did.
        let opts = if args.landmarks2 { eo_landmarks::set::Options { access: args.landmark_access, ..Default::default() } } else { eo_landmarks::set::Options::off() };
        let opts = eo_landmarks::set::Options { bridge_detail: bridge_detail(), ..opts };
        let opts = eo_landmarks::set::Options { cove_detail: args.cove_detail, ..opts };
        let opts = eo_landmarks::set::Options {
            floating_docks: opts.floating_docks && args.floating_docks,
            citywide_lakes: opts.citywide_lakes && args.citywide_lakes && args.look.water,
            citywide_lakes_exclude_ggp: args.golden_gate_park,
            ..opts
        };
        std::thread::spawn(move || -> Result<eo_landmarks::LandmarkSet> {
            let ca = CaStandards::load(&p)?;
            eo_landmarks::LandmarkSet::build_with(&p.repo_root, &|x: f64, z: f64| g.sample(x, z), &ca, opts)
        })
    });
    // the open spaces' ground (the greens' tones, beach sand) beside the load.
    let cover_job = (args.landmarks && args.landmarks2).then(|| {
        let root = paths.repo_root.clone();
        std::thread::spawn(move || eo_landmarks::ground_cover::GroundCover::load(&root))
    });
    // (`--npc-life`) the semantic place index the residents' routines read, beside the load; none without it.
    let places_job = (args.agents && args.npc.any_sim()).then(|| {
        let (p, c) = (paths.clone(), city.clone());
        std::thread::spawn(move || eo_data::places::PlaceIndex::load(&p, &c))
    });
    let t = Instant::now();
    let land = LandCover::load(&paths).ok().map(Arc::new);
    // the land-cover classes the daylight's ground albedo reads (eo-look `phys`).
    if let Some(l) = &land {
        let l = l.clone();
        eo_look::phys::set_ground_classes(Box::new(move |x: f64, z: f64| l.class_at(x, z)));
    }
    let land_cover_ms = t.elapsed().as_secs_f64() * 1e3;
    let street_job = street_plan.map(|p| streets::spawn(p, &city, &elevation, streets::WorldCache { dir: cache_dir(args), rebuild: args.no_street_world_cache }));
    eo_render::lawn_blades::cache::set_cache(lawn_cache_use(args));
    let standards = CaStandards::load(&paths)?;
    let mut kit_rx = None;
    let mut kit_lib = if args.models || args.kit || args.beaver_house || args.supermarket || args.gas_station { Some(KitLibrary::load()?) } else { None };
    if args.gas_station {
        // (`--gas-station`) the station's photovoltaic finish, added in memory before any material resolves
        gas_station::extend_kit(kit_lib.as_mut().expect("the kit library is loaded with the station"))?;
    }
    let mut authored = if args.models {
        let constants = PlacementConstants::load()?;
        AuthoredSet::prepare_cached(&paths.repo_root, &city, &elevation, kit_lib.as_ref().unwrap(), &constants, args.look.pbr, cache_dir(args).as_deref())?
    } else {
        AuthoredSet::empty()
    };
    authored.materials.gltf_materials = args.look.pbr.materials();
    authored.materials.gltf_factors_only = !args.look.pbr.maps();
    authored.materials.gltf_transmission = args.look.pbr.has(eo_render::brdf::PbrFeatures::TRANSMISSION);
    laps.lap("load: city data, standards, authored prepare");
    let street_world = match street_job {
        Some(j) => Some(j.join().map_err(|_| anyhow::anyhow!("street world thread panicked"))??),
        None => None,
    };
    laps.lap("load: waiting for the street world");
    // the grade-separated roads over the street world (`--structures`), built beside the rest of the load.
    eo_structures::set_hand_over_loading(startup::tile_hold());
    let mut structures_job = street_world.as_ref().and_then(|sw| structures::spawn(args.structures, sw, &city, &standards, structures::cache_use(args)));
    // with them the street is built again with their joins (stage A6:
    // junction legs, capped, raised and lowered stubs): that street world is
    // the one everything below stands on (street tiles, kit floors, terrain
    // carpet, plazas, shore, props, player, agents), as eo-net's server
    // builds it. Without `--structures` the first one stands, untouched.
    let street_world = match (structures_job.as_mut(), street_world) {
        (Some(j), Some(sw)) => Some(j.streets(sw)?),
        (_, sw) => sw,
    };
    if let Some(sw) = &street_world {
        startup::hold_street_tiles(sw);
        // (`--low-frontage-floor`) the planner's grade-aware front pick over this street world,
        // before anything plans a kit building (off: none installed, the fronts as before)
        if eo_render::low_frontage::on() {
            eo_render::low_frontage::install(sw.clone(), &city);
        }
    }
    laps.lap("load: waiting for the structures' joined street");
    // the paved plazas, planned and laid at the street world's
    // footway datum (plaza-paving.js), and the Ocean Beach and Sunset Dunes
    // seawalls on the drawn land and beach (the carpet), beside the rest of the load.
    let plaza_job = match (&street_world, args.landmarks) {
        (Some(sw), true) => {
            let (sw, city, root, standards, plaza_cache) = (sw.clone(), city.clone(), paths.repo_root.clone(), standards.clone(), cache_dir(args));
            let structures_world = structures_job.as_ref().and_then(|j| j.world().cloned());
            let authored_records: HashSet<String> = authored.group_of_record.keys().cloned().collect();
            let bay_tones = args.landmarks2;
            Some(std::thread::spawn(move || -> Result<(eo_landmarks::LandmarkSet, eo_landmarks::set::PlazaReport, [(usize, usize); 2])> {
                let mut laps = startup::Laps::new();
                let fps: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
                // The footway datum (`curbTopY(datum) + curbTopFall` = ground + footwayLift), which
                // stands well over the carpet (ground + openGroundLift) the JS also keeps it above.
                let o = &sw.o;
                let mut s = eo_landmarks::LandmarkSet::default();
                // Real surface paving only — never let tucked `Layer::Verge` skirts punch holes
                // out of granite plazas (e.g. Harry Bridges Plaza / Ferry Building forecourt)!
                let surface_paved_at = |x: f64, z: f64| match sw.paved_layer_at(x, z) {
                    Some(
                        eo_street::Layer::Sidewalk
                        | eo_street::Layer::CurbTop
                        | eo_street::Layer::Ramp
                        | eo_street::Layer::Carriageway,
                    ) => sw.paved_at(x, z),
                    _ => None,
                };
                // (`--urban-curb-edges`, on in `high`/`hyper`/the play look, or `--streetscape`)
                // clip plazas and the Ferry Building forecourt cleanly along exact sidewalk outer
                // edges, weld boundary elevations flush to adjacent sidewalks, and add perimeter
                // skirts over lower open ground. Off in default `medium`: unchanged.
                let stitch = o.urban_curb_edges || o.streetscape;
                let far_sw = sw.far_surface_world();
                if o.streetscape {
                    // Pre-warm the ~116 plaza tiles in parallel before `add_plazas_stitched` runs
                    // its single-threaded `clip_segments_for` collection (~1 s vs ~15 s serial).
                    if let Ok((greens, _)) = eo_landmarks::plaza::load_areas(&root) {
                        let js = eo_landmarks::LandmarksJs::get();
                        let mut tile_keys = std::collections::BTreeSet::<(i32, i32)>::new();
                        let margin = 14.0;
                        for g in &greens {
                            if g.ground == "paved"
                                && js.open_space.plaza.plaza_kinds.contains(&g.kind)
                                && g.polygon.len() >= 3
                            {
                                let (mut x0, mut x1, mut z0, mut z1) =
                                    (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                                for p in &g.polygon {
                                    x0 = x0.min(p[0]);
                                    x1 = x1.max(p[0]);
                                    z0 = z0.min(p[1]);
                                    z1 = z1.max(p[1]);
                                }
                                let (tx0, tz0) = eo_street::tile_key(x0 - margin, z0 - margin);
                                let (tx1, tz1) = eo_street::tile_key(x1 + margin, z1 + margin);
                                for tz in tz0..=tz1 {
                                    for tx in tx0..=tx1 {
                                        tile_keys.insert((tx, tz));
                                    }
                                }
                            }
                        }
                        let keys: Vec<(i32, i32)> = tile_keys.into_iter().collect();
                        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12);
                        let next = std::sync::atomic::AtomicUsize::new(0);
                        std::thread::scope(|sc| {
                            for _ in 0..threads.min(keys.len()) {
                                let sw_ref = &sw;
                                let keys_ref = &keys;
                                let next_ref = &next;
                                sc.spawn(move || loop {
                                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some(&k) = keys_ref.get(idx) else { break };
                                    let _ = sw_ref.cached_mesh(k);
                                });
                            }
                        });
                    }
                }
                // Under `--streetscape`, a clipped plaza vertex lying exactly on a sidewalk boundary
                // edge can hit `SurfaceTile` via the `1e-6` barycentric epsilon and trick
                // `collect_uncovered` into punching diagonal bites (exposing green terrain
                // triangles) along an already-exact cut seam. Require strict hard-paving interior
                // (`+/-0.015 m` probes all paved) while still returning `Some(walk_y)` for
                // `weld_vertex_y`'s `0.04 / 0.12 / 0.28 m` cross-edge probes so vertices weld flush.
                let paved_hard_strict = |x: f64, z: f64| -> Option<f64> {
                    let h = sw.paved_hard_at(x, z)?;
                    if !o.streetscape {
                        return Some(h);
                    }
                    const INSET: f64 = 0.015;
                    if sw.paved_hard_at(x + INSET, z).is_some()
                        && sw.paved_hard_at(x - INSET, z).is_some()
                        && sw.paved_hard_at(x, z + INSET).is_some()
                        && sw.paved_hard_at(x, z - INSET).is_some()
                    {
                        Some(h)
                    } else {
                        None
                    }
                };
                let r = if stitch {
                    s.add_plazas_stitched(
                        &root,
                        &|x, z| sw.buildings.contains(x, z),
                        &fps,
                        &|x, z| sw.ground(x, z) + o.footway_lift,
                        &paved_hard_strict,
                        &|min_x, min_z, max_x, max_z| sw.sidewalk_clip_segments_in_bbox(min_x, min_z, max_x, max_z),
                        o.verge_max_drop,
                        bay_tones,
                    )?
                } else {
                    s.add_plazas_with(&root, &|x, z| sw.buildings.contains(x, z), &fps, &|x, z| sw.ground(x, z) + o.footway_lift, &surface_paved_at, o.verge_max_drop, bay_tones)?
                }; // bay tones
                // (`--streetscape`) None of SF's 48 mapped open-space plazas carry an OSM `surface=brick`
                // tag, so `eo-landmarks::plaza` randomly hashes ~1/3 of concrete/stone park plazas
                // (notably Patricia's Green at Octavia & Fell) to flat terracotta-orange `plazaBrick`
                // (`#c48a72`). Under `--streetscape`, re-calibrate those randomly-hashed terracotta
                // plaza bays to SF's architectural warm-stone concrete plaza tone (`#c2bfba`, matching
                // `SurfaceKind::Plaza`) while preserving per-bay `bay_tones` variation.
                if o.streetscape {
                    // Linear RGB of calibrated warm-stone concrete plaza `[194, 191, 186]`
                    // (`srgb_decode([0.761, 0.749, 0.729])`) and reference `#c48a72` luminance.
                    const PLAZA_STONE_LIN: [f32; 3] = [0.539, 0.521, 0.491];
                    const BRICK_REF_LUMA: f32 = 0.305;
                    for st in &mut s.structures {
                        if st.name != "plaza-paving" {
                            continue;
                        }
                        for rgb in st.mesh.colors.chunks_exact_mut(3) {
                            let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
                            if r > g * 1.55 && r > b * 2.1 {
                                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                                let bay_scale = (luma / BRICK_REF_LUMA).clamp(0.85, 1.15);
                                rgb[0] = (PLAZA_STONE_LIN[0] * bay_scale).min(1.0);
                                rgb[1] = (PLAZA_STONE_LIN[1] * bay_scale).min(1.0);
                                rgb[2] = (PLAZA_STONE_LIN[2] * bay_scale).min(1.0);
                            }
                        }
                    }
                }
                laps.lap("plazas: paved plazas");
                let carpet = |x: f64, z: f64| sw.carpet_y(x, z);
                let pr = s.add_promenades(&carpet, &carpet);
                laps.lap("plazas: promenades");
                // the Ferry Building on the footway datum (eo-landmarks ferry_building.rs) and the
                // corridor's streetcar rails in the drawn paving, a paint step over the junction paint.
                if bay_tones {
                    if stitch {
                        let _ = s.add_ferry_building_stitched(
                            &|x, z| sw.ground(x, z) + o.footway_lift,
                            &|x, z| sw.paved_hard_at(x, z),
                            &|min_x, min_z, max_x, max_z| sw.sidewalk_clip_segments_in_bbox(min_x, min_z, max_x, max_z),
                            &|x, z| sw.carpet_y(x, z),
                        );
                    } else {
                        let _ = s.add_ferry_building(&|x, z| sw.ground(x, z) + o.footway_lift, &surface_paved_at, &|x, z| sw.carpet_y(x, z));
                    }
                    let _ = s.add_dolores_landmarks(&|x, z| sw.ground(x, z) + o.footway_lift);
                    laps.lap("plazas: ferry building, dolores landmarks");
                    let lift = o.junction_paint_lift + (o.junction_paint_lift - o.marking_lift).abs();
                    if let Err(e) = s.add_tram_tracks(&root, &|x, z| far_sw.surface_at(x, z, None), lift) {
                        eprintln!("warning: streetcar rails not built ({e:#})");
                    }
                    laps.lap("plazas: streetcar rails");
                    // the street rail stops' boarding islands (`--transit-stops`), on the drawn street.
                    {
                        let m = eo_street::material::StreetMaterial::get();
                        let hex = |k: &str| {
                            let c = m.tint(k);
                            ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32
                        };
                        let tints = eo_landmarks::transit_stops::Tints { curb_face: hex("curbFace"), curb_top: hex("curbTop"), top: hex("sidewalk") };
                        match s.add_transit_stops(&root, &|x, z| sw.surface_at(x, z, None), tints) {
                            Ok(Some(r)) => {
                                let matched = r.stops.iter().filter(|s| s.2.is_some_and(|m| m.1 <= eo_landmarks::transit_stops::MATCH_M)).count();
                                eprintln!(
                                    "transit stops: {} islands drawn of {} eligible in the corridor ({} merged into an island: {:?}; {} platforms in the table), {} tris; feeds: {} rail stops in the corridor, {} within {} m of an island, read in {:.2} s{}",
                                    r.islands, r.eligible, r.merged.len(), r.merged, r.table, r.triangles, r.stops.len(), matched, eo_landmarks::transit_stops::MATCH_M, r.feed_s,
                                    r.feed_error.as_deref().map(|e| format!(" (feeds not read: {e})")).unwrap_or_default()
                                );
                                for (id, routes, m) in &r.stops {
                                    eprintln!("transit stops:   feed stop {id} ({routes}): {}", m.map(|(p, d)| format!("island {p} at {d:.1} m")).unwrap_or_else(|| "no island".into()));
                                }
                            }
                            Ok(None) => {}
                            Err(e) => eprintln!("warning: transit stops not built ({e:#})"),
                        }
                    }
                    laps.lap("plazas: transit stops");
                    // the corridor's surveyed palms (eo-landmarks palms.rs) from the street tree list.
                    if eo_landmarks::features::corridor_palms() {
                        match eo_props::JsProps::load() {
                            Ok(js) => {
                                let t = &js.trees;
                                let st = t.stride.max(3);
                                let palm = t.forms.iter().position(|f| f == "palm");
                                let list: Vec<(f64, f64, Option<f64>, Option<f64>, u32)> = (0..t.data.len() / st)
                                    .filter(|&i| palm.is_some_and(|p| t.data[i * st + 2] as usize == p))
                                    .map(|i| {
                                        let d = &t.data[i * st..i * st + st];
                                        let dm = |k: usize| (st > k && d[k] > 0).then(|| d[k] as f64 / 10.0);
                                        (d[0] as f64 / 10.0, d[1] as f64 / 10.0, dm(3), dm(4), i as u32)
                                    })
                                    .collect();
                                if eo_props::palm_kinds::enabled() {
                                    // (`--grown-palms`) the props plant them
                                    s.add_corridor_palm_wells(&list, &|x, z| far_sw.surface_at(x, z, None), &|x, z| sw.buildings.contains(x, z));
                                } else {
                                    let _ = s.add_corridor_palms(&list, &|x, z| far_sw.surface_at(x, z, None), &|x, z| sw.buildings.contains(x, z), palm_leaflets);
                                }
                                // (`--canopy-shade`, plan LI5.4) the palms' crowns into the canopy map
                                if eo_look::light_truth::light_truth().canopy_shade {
                                    let c = eo_landmarks::set::LandmarkSet::corridor_palm_crowns(&list, &|x, z| far_sw.surface_at(x, z, None), &|x, z| sw.buildings.contains(x, z), palm_leaflets);
                                    crate::props::canopy_feed::record_palms(&c);
                                }
                            }
                            Err(e) => eprintln!("warning: corridor palms not built ({e:#})"),
                        }
                    }
                    market_street::add(&mut s, &root, &standards, &sw, &city, &authored_records, plaza_cache.as_deref(), lift);
                    fillmore_geary::add(&mut s, &standards, &sw, structures_world.as_deref(), plaza_cache.as_deref());
                }
                laps.lap("plazas: corridor palms, market street detail");
                Ok((s, r, pr))
            }))
        }
        _ => None,
    };
    // the building records the landmark buildings draw instead.
    let mut landmark_claims: HashSet<String> = if args.landmarks && args.landmarks2 { eo_landmarks::set::claimed_records_with(eo_landmarks::set::Options::default()) } else { HashSet::new() };
    // stage A9 (`--tunnels`): a building over a tunnel's approach cut or portal canopy is
    // left out as a claimed one (none without tunnels: the claims and every key as before).
    if let Some(w) = structures_job.as_ref().and_then(|j| j.world()).filter(|w| !w.terrain_cuts().is_empty()) {
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        landmark_claims.extend(w.buildings_over_cuts(&rings).into_iter().map(|i| city.buildings[i].id.trim_start_matches("sf-building-").to_string()));
    }
    if (args.golden_gate_park || args.park_conservatory) && args.landmarks {
        if args.park_conservatory {
            landmark_claims.extend(eo_landmarks::conservatory::KIOSKS.into_iter().map(str::to_owned));
            landmark_claims.insert(eo_landmarks::conservatory::RECORD_ID.to_owned());
        }
        if args.golden_gate_park {
            landmark_claims.extend(eo_landmarks::park_buildings::RECORDS.into_iter().map(str::to_owned));
        }
    }
    let finishes = (args.beaver_house && args.house_finishes)
        .then(|| house::Finishes::load(&paths.repo_root, args))
        .transpose()?;
    laps.lap("load: claims, house finishes");
    let house = if args.beaver_house {
        let record = city.buildings.iter().find(|b| house::owns(&b.id)).ok_or_else(|| anyhow::anyhow!("missing Beaver Street house footprint"))?;
        landmark_claims.insert(house::ID.to_string());
        let ground = |x, z| street_world.as_ref().map_or_else(|| elevation.ground(x, z), |w| w.surface_at(x, z, None));
        Some(Arc::new(house::House::build(args.interior_lighting, finishes.as_ref(), record, &ground, street_world.as_deref(), &paths.repo_root, kit_lib.as_ref().unwrap(), &mut authored.materials)?))
    } else { None };
    // (`--enterable-houses` + `--house-interior-detail`) furnished interior, Cycles-baked F_UV0_MAPS
    // hero assets, warm ceiling lighting, local reflection probes, and walkable furniture collision
    // for the featured Sunset stucco-row house on 37th Avenue.
    laps.lap("load: Beaver Street house");
    let mut kit_city_made = None;
    let mut walk_in_record: Option<String> = None;
    let (stucco_house, mut stucco_house_hero_lib) = if eo_render::kit::enterable_houses()
        && eo_render::enterable::house_interior_detail()
        && let (Some(sw), Some(kl)) = (street_world.as_deref(), kit_lib.as_ref())
    {
        let job = kit_city_job.take().ok_or_else(|| anyhow::anyhow!("the planner's city was not asked for"))?;
        let kc = job.join().map_err(|_| anyhow::anyhow!("the planner's city did not build"))?.map_err(|e| anyhow::anyhow!("{e}"))?;
        kit_city_made = Some(kc.clone());
        laps.lap("load: walk-in house, the kit city to find it");
        let found = kit_doors::walk_in_house(&kc, &city, sw);
        laps.lap("load: walk-in house, finding it");
        match found {
            Some(entry) => {
                walk_in_record = Some(entry.id.clone());
                let (interior, hero_lib) = house_furnishings::StuccoHouseInterior::build_for_entry(
                    &paths.repo_root,
                    &entry,
                    kl,
                    &mut authored.materials,
                )?;
                (Some(Arc::new(interior)), hero_lib)
            }
            None => (None, None),
        }
    } else {
        (None, None)
    };
    // (`--supermarket`) the walkable Bay Market on its footprint, claimed from the kit and the far layer.
    laps.lap("load: walk-in stucco house");
    let mut supermarket_loaded = if args.supermarket {
        let record = city.buildings.iter().find(|b| supermarket::owns(&b.id)).ok_or_else(|| anyhow::anyhow!("missing the Bay Market's footprint ({})", supermarket::ID))?;
        landmark_claims.insert(supermarket::ID.to_string());
        let ground = |x, z| street_world.as_ref().map_or_else(|| elevation.ground(x, z), |w| w.surface_at(x, z, None));
        Some(supermarket::Supermarket::load(record, &ground, &paths.repo_root, kit_lib.as_ref().unwrap(), &mut authored.materials)?)
    } else { None };
    // (`--gas-station`) the hand-built fuel station on its lot, claimed from the kit and the far layer.
    laps.lap("load: supermarket");
    let mut gas_station_loaded = if args.gas_station {
        let find = |id: &str| city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == id);
        let canopy = find(gas_station::CANOPY_ID).ok_or_else(|| anyhow::anyhow!("missing the fuel canopy's footprint ({})", gas_station::CANOPY_ID))?;
        let shop = find(gas_station::SHOP_ID).ok_or_else(|| anyhow::anyhow!("missing the station shop's footprint ({})", gas_station::SHOP_ID))?;
        landmark_claims.insert(gas_station::CANOPY_ID.to_string());
        landmark_claims.insert(gas_station::SHOP_ID.to_string());
        if find(gas_station::PHANTOM_FOOTPRINT).is_some() {
            // (`--gas-station`) the assessor footprint that would stand inside the store and across the
            // rear forecourt: OpenStreetMap and the aerial show open ground there (gas_station.rs).
            landmark_claims.insert(gas_station::PHANTOM_FOOTPRINT.to_string());
            eprintln!("gas station: left out the footprint {} (no building there in OpenStreetMap or the aerial)", gas_station::PHANTOM_FOOTPRINT);
        }
        // Sample the continuous street-datum surface (`ground + road_lift`) rather
        // than `surface_at` (which jumps by ~0.5 m between bare lot terrain and the
        // north Lincoln Way sidewalk), so the forecourt slab follows the true lidar
        // slope and meets all four 19th Ave & Lincoln Way driveway aprons flush.
        let ground = |x, z| match &street_world {
            Some(w) => w.ground(x, z) + w.o.road_lift,
            None => elevation.ground(x, z),
        };
        let loaded = gas_station::GasStation::load(canopy, shop, &ground, &paths.repo_root, kit_lib.as_ref().unwrap(), &mut authored.materials)?;
        if let Some(sw) = &street_world {
            sw.refresh_site_openings();
        }
        Some(loaded)
    } else {
        eo_street::set_site_openings(vec![]);
        if let Some(sw) = &street_world {
            sw.refresh_site_openings();
        }
        None
    };
    laps.lap("load: gas station");
    // the houses and shops with a floor of their own: nothing of the street inside their walls
    // (the gas station's lot, set above, stays in the list)
    if let Some(sw) = &street_world {
        let own = |id: &str| {
            let id = id.trim_start_matches("sf-building-");
            (args.beaver_house && house::owns(id))
                || (args.supermarket && supermarket::owns(id))
                || walk_in_record.as_deref().is_some_and(|w| w.trim_start_matches("sf-building-") == id)
        };
        let mut openings = eo_street::site_openings();
        for b in city.buildings.iter().filter(|b| own(&b.id)) {
            let ring: Vec<[f64; 2]> = b.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
            openings.extend(eo_street::floor_openings(&ring));
        }
        eo_street::set_site_openings(openings);
        sw.refresh_site_openings();
    }
    // (`--subway-art`, with `--subway`) Embarcadero station's baked art, on the layout the deck builds
    // on eo-net's ground (the elevation grid: game.rs `decks_of`), so the art stands on the collision.
    let mut station = if eo_landmarks::features::subway() && eo_landmarks::features::subway_art() {
        let st = station::Station::load(&paths.repo_root, &|x, z| elevation.sample(x, z).unwrap_or(0.0), &mut authored.materials)?;
        eprintln!("subway: {} station art, {} triangles", station::STATION, st.triangles());
        Some(st)
    } else { None };
    laps.lap("load: station art");
    // (`--park-aaa-assets`) Golden Gate Park Cycles-baked hero & CC0 scanned GLBs (with the park, on in the play look;
    // suppresses only procedural stand-ins whose GLBs actually loaded from disk).
    eo_landmarks::park_aaa::clear_anchors();
    let mut park_aaa_loaded = if (args.golden_gate_park || args.park_conservatory) && args.park_aaa_assets && kit_lib.is_some() {
        let loaded = park_aaa_assets::ParkAaaAssets::load(
            &paths.repo_root,
            args.park_conservatory,
            &mut authored.materials,
        );
        eo_landmarks::park_aaa::set_suppressed(loaded.suppression_mask());
        (!loaded.is_empty()).then_some(loaded)
    } else {
        eo_landmarks::park_aaa::set_suppressed(0);
        None
    };
    laps.lap("load: park hero assets");
    // Kit buildings: every building the authored registry does not draw.
    let t = Instant::now();
    let mut kit_set = None;
    let mut kit_city_rx = None;
    let mut shop_lights = None;
    if args.kit {
        let mut excluded: HashSet<String> = authored.group_of_record.keys().cloned().collect();
        for id in eo_kit::city::load_exclusions() {
            excluded.insert(id.trim_start_matches("sf-building-").to_string());
        }
        let group_base = authored.groups.len() as u32;
        let mut set = KitSet::prepare(&city, &elevation, &excluded, group_base, &mut authored.materials, kit_lib.as_ref().unwrap());
        // the records a landmark building draws (its `claims`)
        // keep their kit group (the cached tile packs carry them), which never
        // draws a level. The kit's own exclusion set is left as it was.
        for (i, b) in city.buildings.iter().enumerate() {
            if landmark_claims.contains(b.id.trim_start_matches("sf-building-")) {
                let g = set.building_group[i];
                if g != eo_render::scene::NO_GROUP {
                    let k = (g - set.group_base) as usize;
                    set.groups[k].kind = eo_render::kit::GROUP_KIND_CLAIMED;
                    set.groups[k].level = eo_render::kit::LEVEL_NONE;
                }
            }
        }
        // (the joined street's tag keys its own tiles; none without `--structures`: the key is unchanged.)
        let street_tag = street_world.as_ref().map(|w| {
            let mut tag = w.o.structures_tag();
            if !w.o.pavement_repairs { tag.push_str(":no-pavement-repairs"); }
            tag.push_str(&eo_street::street_dress::cache_tag()); // (`--street-dress`; off: empty, the key as before)
            tag
        }).unwrap_or_default();
        // the facade clutter the kit tiles are cooked with (`--facade-clutter`; 0: none, the tiles and their key as before).
        eo_kit::clutter::set_level(args.facade_clutter);
        eo_kit::typology::set_detail(args.kit_detail);
    eo_street::options::set_urban_curb_edges(args.urban_curb_edges);
        eo_render::wall_settings::set_city(scoped_settings::in_city, eo_data::geo::GeoFrame::of_city(&city.meta));
        eo_render::veg_family::catalog::plant_settings::set_city(scoped_settings::in_city, eo_data::geo::GeoFrame::of_city(&city.meta));
        kit_city_rx = Some(eo_render::kit::spawn_kit_city_from(kit_city_made.take(), city.clone(), paths.repo_root.clone(), set.palette.clone(), args.streets, street_tag));
        set.streets = street_world.clone();
        kit_set = Some(Arc::new(set));
        // (`--shop-light`, `--neon-lights`) the shop windows' & neon signs' lights are placed
        // beside the rest of the load as soon as the planner's city is built (15 s on 4 threads),
        // not from the first pump after the renderer is made, when a capture's
        // first settle waited on them.
        let level = args.look.sky.shop_light;
        let neon = args.look.sky.neon_lights;
        if (level > 0 || neon) && let (Some(rx), Some(set)) = (kit_city_rx.take(), kit_set.clone()) {
            let (city_rx, lights) = models::spawn_shop_lights(rx, models::far_kit_set(&set), level, neon, models::shop_light_cache(args));
            kit_city_rx = Some(city_rx);
            shop_lights = Some(((level, neon), lights));
        }
    }
    laps.lap("load: kit buildings");
    let house_has_scans = finishes.as_ref().is_some_and(|f| !f.scans.is_empty());
    let finish_maps = finishes.map(house::Finishes::into_maps).unwrap_or_default();
    let house_layer_count = finish_maps.len() as u32;
    // (`--supermarket`) the market's UV0 maps: their layers after the shore rock's, before park AAA & house.
    let supermarket_maps = supermarket_loaded.as_mut().map(supermarket::Supermarket::take_texture_maps).unwrap_or_default();
    let supermarket_layer_count = supermarket_maps.len() as u32;
    let supermarket = supermarket_loaded.map(Arc::new);
    // (`--park-aaa-assets`) Golden Gate Park UV0 maps: after the market's, before Phase 3 heroes, gas station & house.
    let park_aaa_maps = park_aaa_loaded.as_mut().map(park_aaa_assets::ParkAaaAssets::take_texture_maps).unwrap_or_default();
    let park_aaa_layer_count = park_aaa_maps.len() as u32;
    // (`--uv0-maps`) Phase 3 `F_UV0_MAPS` hero libraries (`station_modular`, `ggb_heroes`, `city_heroes`):
    // loaded and texture-registered before the kit bake thread starts, then instanced onto `scene`
    // below after terrain detail relief is installed (`--no-uv0-maps` skips loading and keeps UV0_MAPS off).
    laps.lap("load: finish, market and park maps");
    let mut hero_uv0 = models::HeroUv0Registry::new();
    let mut station_modular_idx: Option<usize> = None;
    let mut station_heroes_idx: Option<usize> = None;
    let mut ggb_heroes_idx: Option<usize> = None;
    let mut city_heroes_idx: Option<usize> = None;
    let mut stockton_heroes_idx: Option<usize> = None;
    let mut stucco_house_heroes_idx: Option<usize> = None;
    if uv0_maps_enabled() && kit_lib.is_some() {
        if let Some(lib) = stucco_house_hero_lib.take() && !lib.is_empty() {
            stucco_house_heroes_idx = Some(hero_uv0.register(lib));
        }
        if eo_landmarks::features::subway() {
            let loaded = station_modular::StationModularAssets::load(&paths.repo_root, &mut authored.materials);
            if !loaded.is_empty() {
                station_modular_idx = Some(hero_uv0.register(loaded.into_library()));
            }
        }
        if eo_landmarks::features::subway() || args.landmarks {
            let loaded = station_heroes::StationHeroAssets::load(&paths.repo_root, &mut authored.materials);
            if !loaded.is_empty() {
                station_heroes_idx = Some(hero_uv0.register(loaded.into_library()));
            }
        }
        if args.landmarks {
            let loaded = ggb_heroes::GgbHeroes::load(&paths.repo_root, &mut authored.materials);
            if !loaded.is_empty() {
                ggb_heroes_idx = Some(hero_uv0.register(loaded.into_library()));
            }
            let city_lib = city_heroes::load_library(&paths.repo_root, &mut authored.materials);
            if !city_lib.is_empty() {
                city_heroes_idx = Some(hero_uv0.register(city_lib));
            }
            if eo_landmarks::stockton_tunnel_detail::enabled() {
                let st_lib = stockton_tunnel::load_library(&paths.repo_root, &mut authored.materials);
                if !st_lib.is_empty() {
                    stockton_heroes_idx = Some(hero_uv0.register(st_lib));
                }
            }
        }
    }
    // (`--model-lods`) the levels are kept beside the cluster cache.
    laps.lap("load: station, bridge, city and tunnel heroes");
    eo_render::model_lods::set_cache_dir(cache_dir(args).map(|d| d.join("geometry")));
    // (`--house-plans`) the items the plans in play place: nothing is read without such a plan.
    let mut house_items = (uv0_maps_enabled() && kit_lib.is_some() && eo_render::kit::enterable_houses() && eo_render::enterable::house_plans())
        .then(|| house_items::HouseItems::load(&paths.repo_root, eo_kit::house_plans::all(), eo_kit::house_plans::asked_plan().as_deref(), &mut authored.materials))
        .flatten();
    let mut hero_uv0_maps = hero_uv0.take_all_maps();
    // the items' maps after the heroes', in the same span of layers
    let item_maps_at = hero_uv0_maps.len();
    if let Some(items) = &mut house_items {
        hero_uv0_maps.extend(items.lib.take_texture_maps());
    }
    // (`--front-fittings`) the fronts' items, their maps after those
    laps.lap("load: house items");
    let mut front_fittings = (eo_kit::fittings::enabled() && uv0_maps_enabled() && kit_lib.is_some())
        .then(|| house_items::load_fittings(&paths.repo_root, &mut authored.materials))
        .flatten();
    let fitting_maps_at = hero_uv0_maps.len();
    if let Some(fittings) = &mut front_fittings {
        hero_uv0_maps.extend(fittings.lib.take_texture_maps());
    }
    let mut fittings_uv4k = vec![];
    let hero_uv0_layer_count = hero_uv0_maps.len() as u32;
    // (`--gas-station`) Fuel station UV0 graphic/decal maps: after the Phase 3 heroes', before the house's.
    let gas_station_maps = gas_station_loaded.as_mut().map(gas_station::GasStation::take_texture_maps).unwrap_or_default();
    let gas_station_layer_count = gas_station_maps.len() as u32;
    let gas_station = gas_station_loaded.map(Arc::new);
    let kit_prepare_ms = t.elapsed().as_secs_f64() * 1e3;
    laps.lap("load: kit prepare, house, station, park assets");
    let mut street_parts = None;
    if let Some(sw) = &street_world {
        let group_base = authored.groups.len() as u32 + kit_set.as_ref().map(|k| k.groups.len() as u32).unwrap_or(0);
        // the street draws its own material (the JS ground materials over the scanned sets).
        let pal = Some(eo_render::street::StreetPalette::new(authored.materials.street()));
        street_parts = Some(streets::prepare(sw.clone(), group_base, &mut authored, &city, pal));
    }
    let mut rock_material = eo_render::scene::MATERIAL_VERTEX_COLOUR;
    if let Some(kit) = kit_lib {
        // The kit bake runs beside the first frames; models and kit packs wait for it.
        // the shore rock takes the layer right after the kit's bake; (`--supermarket`) the market's
        // UV0 maps follow it, then the house's (at the array's end, where draw.wgsl finds them).
        let rock_maps = args.black_point_intertidal
            .then(|| eo_render::seabed::rock_maps::load(&paths.repo_root)).transpose()?;
        if !supermarket_maps.is_empty() {
            let first = authored.materials.layers.len() + usize::from(rock_maps.is_some());
            supermarket::Supermarket::bind_texture_layers(&mut authored.materials, first);
        }
        if !park_aaa_maps.is_empty() {
            let first = authored.materials.layers.len() + usize::from(rock_maps.is_some()) + supermarket_maps.len();
            park_aaa_assets::ParkAaaAssets::bind_texture_layers(&mut authored.materials, first);
        }
        if !hero_uv0_maps.is_empty() {
            let first = authored.materials.layers.len()
                + usize::from(rock_maps.is_some())
                + supermarket_maps.len()
                + park_aaa_maps.len();
            hero_uv0.bind_all(&mut authored.materials, first);
            if let Some(items) = &house_items {
                items.lib.bind_texture_layers(&mut authored.materials, first + item_maps_at);
            }
            if let Some(fittings) = front_fittings.take() {
                fittings.lib.bind_texture_layers(&mut authored.materials, first + fitting_maps_at);
                eo_render::fittings::install(eo_render::fittings::FitSet::new(fittings.table, &fittings.lib, &mut authored.materials, fittings.cache_tag));
                fittings_uv4k = fittings.specs;
            }
        }
        if !gas_station_maps.is_empty() {
            let first = authored.materials.layers.len()
                + usize::from(rock_maps.is_some())
                + supermarket_maps.len()
                + park_aaa_maps.len()
                + hero_uv0_maps.len();
            gas_station::GasStation::bind_texture_layers(&mut authored.materials, first);
        }
        if house_has_scans {
            house::Scan::bind(
                &mut authored.materials,
                usize::from(rock_maps.is_some()) + supermarket_maps.len() + park_aaa_maps.len() + hero_uv0_maps.len() + gas_station_maps.len(),
            );
        }
        let layers = authored.materials.layers.clone();
        if let Some(maps) = &rock_maps {
            rock_material = eo_render::seabed::rock_maps::register(&mut authored.materials, layers.len(), maps);
        }
        let cache = cache_dir(args);
        let (tx, rx) = std::sync::mpsc::channel();
        let repo_root = paths.repo_root.clone();
        let physical_materials = args.look.physical_materials;
        std::thread::spawn(move || {
            let t = Instant::now();
            let r = kit::bake_all(&kit, &layers, kit::HIGH_RES, cache.as_deref())
                .map(|mut maps| {
                    // a finish the JS draws from the scanned facade
                    // atlas (`atlasId`) takes that atlas cell, not a bake.
                    for (i, name) in layers.iter().enumerate() {
                        let Some(cell) = kit.specs.get(name).and_then(|s| s.atlas_id.clone()) else { continue };
                        match eo_assets::street_maps::facade_atlas_cell_cached(&repo_root, &cell, kit::HIGH_RES, cache.as_deref()) {
                            Ok((a, n, o)) => {
                                maps[i].albedo = a;
                                maps[i].normal = n;
                                maps[i].orm = o;
                            }
                            Err(e) => eprintln!("warning: facade atlas cell {cell} not loaded ({e:#}); {name} keeps its bake"),
                        }
                    }
                    // the layers after the kit's bake: the shore rock (`rock_maps::register`
                    // above), (`--supermarket`) the market's UV0 maps (`Supermarket::bind_texture_layers`),
                    // then the house's maps (`house::Finishes::into_maps`), which
                    // its materials address from their first layer and draw.wgsl from the array's end.
                    maps.extend(rock_maps);
                    maps.extend(supermarket_maps);
                    maps.extend(park_aaa_maps);
                    maps.extend(hero_uv0_maps);
                    maps.extend(gas_station_maps);
                    maps.extend(finish_maps);
                    (KitUpload::build_with_materials(&maps, physical_materials), t.elapsed().as_secs_f64() * 1e3)
                })
                .map_err(|e| format!("{e:#}"));
            let _ = tx.send(r);
        });
        kit_rx = Some(rx);
    }
    let kit_groups: Vec<u32> = kit_set.as_ref().map(|k| k.building_group.clone()).unwrap_or_default();
    // the far boxes' floors near the kit rungs' street-front floor.
    let t_floor = Instant::now();
    let box_floors: Vec<Option<f32>> = match &street_world {
        Some(sw) if !kit_groups.is_empty() => {
            let n = city.buildings.len();
            let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).min(16);
            let chunk = n.div_ceil(threads);
            std::thread::scope(|s| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        let (sw, city, kg) = (sw.clone(), city.clone(), &kit_groups);
                        s.spawn(move || {
                            (t * chunk..((t + 1) * chunk).min(n))
                                .map(|i| {
                                    if kg.get(i).is_none_or(|g| *g == eo_render::scene::NO_GROUP) {
                                        return None;
                                    }
                                    let ring: Vec<[f64; 2]> = city.buildings[i].ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
                                    Some(eo_render::kit::far_floor_estimate(&sw, &ring) as f32)
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        }
        _ => vec![],
    };
    let _box_floor_ms = t_floor.elapsed().as_secs_f64() * 1e3;
    let box_floor_fn = |i: usize| box_floors.get(i).copied().flatten();
    let skip_claimed = |i: usize| landmark_claims.contains(city.buildings[i].id.trim_start_matches("sf-building-"));
    // the shore field (joined here: the ground under the rings' sea is
    // pressed to the seabed, the JS ground rule, while the water pass is on).
    let water = match water_job.map(|j| j.join()) {
        Some(Ok(Ok(d))) => Some(Arc::new(d)),
        Some(Ok(Err(e))) => {
            eprintln!("warning: water not loaded ({e:#}); the flat sea draws");
            None
        }
        Some(Err(_)) => anyhow::bail!("water thread panicked"),
        None => None,
    };
    // the far tier's bluff cypress reads the citywide shore field's distance, as the near tier
    // does (eo-landmarks `vegetation::install_shore_distance`; the first install wins, before the
    // distant-tree thread below starts), not the drawn sea's estimate (hlod_trees `shore_estimate`)
    if let Some(w) = water.clone() {
        eo_landmarks::vegetation::install_shore_distance(Box::new(move |x, z| w.field.signed_at(x, z).abs()));
    }
    let press = water.clone().filter(|_| args.look.water);
    let profile = press.as_ref().filter(|_| args.cove_detail || args.capture || args.bench)
        .map(|p| Arc::new(cove_bed::CoveBed::new(&elevation, &p.field)));
    let cove = profile.clone().filter(|_| args.cove_detail);
    // (water r2) piers on piles over the water, unless --no-water-shore
    eo_water::field::PIERS_OVER_WATER.store(args.look.water_features & eo_render::water::FEAT_SHORE != 0, std::sync::atomic::Ordering::Relaxed);
    // the beach foreshore goes into the street world's carpet, which the
    // drawn ground, the collision ground (eo-player StreetGround) and the
    // agents all read, so they agree on the lowered beach.
    if let (Some(sw), Some(p)) = (&street_world, &press) {
        let p = p.clone();
        let cove = cove.clone();
        sw.set_shore_press(Arc::new(move |x, z, y| {
            if let Some((h, w)) = cove.as_ref().and_then(|c| c.sample(x, z)) {
                let old = p.field.press_ground(x, z, y);
                return old + w * (h - old);
            }
            p.field.press_beach(x, z, y)
        }));
    }
    let elev = &elevation;
    let carpet_fn: Option<Box<dyn Fn(f32, f32) -> f32 + Sync + '_>> = match (street_world.clone(), press.clone()) {
        (Some(w), Some(p)) => Some(Box::new(move |x: f32, z: f32| {
            let y = w.carpet_vertex(x, z);
            if cove.as_ref().is_some_and(|c| c.sample(x as f64, z as f64).is_some()) { y }
            else { p.field.press_ground_rings(x as f64, z as f64, y as f64) as f32 }
        })), // the beach is in the carpet already
        (Some(w), None) => Some(Box::new(move |x: f32, z: f32| w.carpet_vertex(x, z))),
        (None, Some(p)) => Some(Box::new(move |x: f32, z: f32| {
            let (x, z) = (x as f64, z as f64);
            let old = p.field.press_ground(x, z, elev.ground(x, z));
            cove.as_ref().and_then(|c| c.sample(x, z)).map_or(old, |(h, w)| old + w * (h - old)) as f32
        })),
        (None, None) => None,
    };
    // the landmark set joined before the scene build (it was done
    // long before: the wall and the piers take about half a second beside the
    // street world); its waterfront press shapes the terrain under the pier
    // decks and behind the quay walls.
    laps.lap("load: street parts, kit floors, water");
    let landmark_wait = Instant::now();
    let mut landmark_set = match landmark_job {
        Some(job) => Some(job.join().map_err(|_| anyhow::anyhow!("landmark thread panicked"))??),
        None => None,
    };
    let landmark_wait_ms = landmark_wait.elapsed().as_secs_f64() * 1e3;
    laps.lap("load: waiting for the landmarks");
    // (`--quay-fill`) the promenade paved on from the quay apron to the street's
    // walk where the ground between them lies lower (no sunken strip behind the seawall).
    if quay_fill()
        && let (Some(ls), Some(sw)) = (landmark_set.as_mut(), street_world.as_ref())
    {
        let t = Instant::now();
        let far_sw = sw.far_surface_world();
        let walk_at = |x: f64, z: f64| match far_sw.paved_layer_at(x, z) {
            Some(eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop | eo_street::Layer::Ramp | eo_street::Layer::Carriageway) => far_sw.paved_at(x, z),
            _ => None,
        };
        let (filled, tried) = ls.add_quay_fill(&|x, z| elevation.sample(x, z), &walk_at, &|x, z| sw.buildings.contains(x, z), &|x, z| sw.carpet_y(x, z), sw.ramp_running_slope_max);
        eprintln!("quay fill: {filled} of {tried} stations along the quay walls paved on to the street's walk ({:.0} ms)", t.elapsed().as_secs_f64() * 1e3);
    }
    // (`--turf-sward` or `--clump-sward`, unless `--no-sward-park-map`) the park's open lawn feeds the sward's lawn map
    eo_landmarks::park_verge_life::set_turf_sward(args.look.turf_sward || args.look.clump_sward);
    let (park, park_structures) = if args.golden_gate_park && landmark_set.is_some() {
        let (site, structures) = park::Preview::build(&paths.repo_root, &city, &elevation, land.as_deref(), street_world.as_deref(), park::SiteOptions {
            water: args.look.water,
            ground_cover: args.park_ground_cover && args.park_materials,
            habitat: args.park_habitat,
            margins: args.park_margins && args.park_materials,
            polo_track: args.park_polo_track && args.park_materials,
            cycle_alignment: args.park_cycle_alignment,
            cycle_grade: args.park_cycle_grade,
            cycle_verge: args.park_cycle_verge,
            upper_track: args.park_upper_track,
            upper_wear: args.park_upper_wear,
            verge_life: args.park_verge_life,
            turf_fibres: args.park_turf_fibres,
            polo_hedge: args.park_polo_hedge,
            canopy: args.park_canopy && eo_landmarks::vegetation::switches().coastal_trees,
            conservatory: args.park_conservatory,
            flower_detail: args.park_flower_detail,
            bed_edges: args.park_bed_edges && args.park_materials,
            bank_relief: args.park_bank_relief,
            bank_flowers: args.park_bank_flowers,
            birds: args.park_birds,
            trails: args.park_trails,
            widths: args.park_widths,
            lake_optics: (args.park_lake_optics && args.park_materials) || args.look.water_profiles || args.look.water_waves,
        })?;
        (Some(Arc::new(site)), structures)
    } else if args.park_conservatory && landmark_set.is_some() {
        // Standalone `--park-conservatory` without `--golden-gate-park`: build the Conservatory of Flowers
        // glasshouse, its lily pools & projection kiosks, and its entrance garden beds directly.
        let mut structures = Vec::new();
        if let Some(rec) = city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == eo_landmarks::conservatory::RECORD_ID) {
            let ring: Vec<[f64; 2]> = rec.ring.iter().map(|p| [f64::from(p[0]), f64::from(p[1])]).collect();
            let ground = |x: f64, z: f64| match &street_world {
                Some(sw) => sw.surface_at(x, z, None).max(sw.carpet_y(x, z)),
                None => elevation.ground(x, z),
            };
            structures.extend(eo_landmarks::conservatory::build(&ring, &ground));
            for id in eo_landmarks::conservatory::KIOSKS {
                if let Some(k) = city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == id) {
                    let kring: Vec<[f64; 2]> = k.ring.iter().map(|p| [f64::from(p[0]), f64::from(p[1])]).collect();
                    structures.push(eo_landmarks::conservatory::kiosk(&format!("conservatory:projection-kiosk-{id}"), &kring, &ground));
                }
            }
            if let Ok(garden) = eo_landmarks::conservatory_garden::build(
                &paths.repo_root,
                &ground,
                eo_landmarks::conservatory_garden::Bedding { detail: args.park_flower_detail, birds: false, turf_ground: None },
            ) {
                structures.extend(garden.surfaces);
            }
        }
        (None, structures)
    } else { (None, Vec::new()) };
    let inland_water = landmark_set.as_ref().and_then(|s| s.inland_water.clone());
    let shore_press = landmark_set.as_ref().and_then(|s| s.press.clone());
    let pier_ground_water = eo_landmarks::embarcadero_detail::enabled()
        .then(|| shore_press.clone())
        .flatten();
    // The street ground (eo-street `ground_overlay`) must stand down wherever coastal
    // water press, pier decks/shore press, Golden Gate Park's carved lakes/shorelines/bridge
    // banks, OR citywide mapped lakes own the terrain, otherwise uncarved raw-DEM triangles
    // float over water or pier entry throats.
    if let Some(sw) = &street_world
        && (press.is_some() || park.is_some() || inland_water.is_some() || pier_ground_water.is_some())
    {
        let p = press.clone();
        let g = sw.terrain.grid.clone();
        let park_water = park.clone();
        let city_water = inland_water.clone();
        sw.set_ground_water(Arc::new(move |x, z| {
            if park_water
                .as_ref()
                .is_some_and(|site| site.suppresses_street_ground(x, z))
            {
                return true;
            }
            if city_water
                .as_ref()
                .is_some_and(|iw| iw.near_water(x, z, 2.0))
            {
                return true;
            }
            let y = g.ground(x, z);
            if pier_ground_water
                .as_ref()
                .is_some_and(|sp| sp.suppresses_street_ground(x, z, y))
            {
                return true;
            }
            let Some(p) = &p else { return false };
            (p.field.press_ground_rings(x, z, y) - y).abs() > 0.01
                || (p.field.press_beach(x, z, y) - y).abs() > 0.01
        }));
    }
    eo_landmarks::park_aaa::set_suppressed(0);
    // a terrain vertex's colour from the open-space ground: beach
    // sand (its shore distance, metres inland, in the alpha byte: 1.5 a metre
    // from 64 m offshore; 255 is no beach) or a green's tone; sRGB bytes as
    // the terrain's vertex colours are (draw.wgsl decodes them with a 2.2 power).
    let cover = match cover_job.map(|j| j.join()) {
        Some(Ok(Ok(c))) => {
            // The props tiles plant the park trees from it (props.rs `cook`).
            let c = Arc::new(c);
            eo_landmarks::ground_cover::install(c.clone());
            Some(c)
        }
        Some(Ok(Err(e))) => {
            eprintln!("warning: landmarks2 ground cover not loaded ({e:#}); the terrain keeps its land-cover tint");
            None
        }
        Some(Err(_)) => anyhow::bail!("ground cover thread panicked"),
        None => None,
    };
    // stage 4, the distant trees: the street tree survey on the footway and
    // the ground cover's park trees over the whole city, gathered beside the rest of the load.
    let hlod_trees = match (&street_world, &cover, eo_render::hlod::HlodOptions::from_env().on && eo_render::hlod::HlodOptions::from_env().trees && args.kit) {
        (Some(sw), cover, true) => {
            let far_sw = sw.far_surface_world();
            let (sw, cover, g) = (sw.clone(), cover.clone(), (elevation.meta.origin_x, elevation.meta.origin_z, elevation.max_x(), elevation.max_z()));
            let (tx, rx) = std::sync::mpsc::channel();
            let cove_detail = args.cove_detail;
            let cuts = crate::props::vegetation::portal_ground(structures_job.as_ref().and_then(|j| j.world())).cloned();
            let far_palms = args.look.nature & eo_render::look::NATURE_FAR_PALMS != 0; // (`--far-palms`)
            let park_trees = park.clone();
            let species = args.park_trees && eo_landmarks::vegetation::switches().coastal_trees;
            let habitat = args.park_habitat;
            let park_crown_root = (args.park_crown_views && park.as_ref().is_some_and(|p| p.has_survey())).then(|| paths.repo_root.clone());
            let canopy_root = (cove_detail && args.look.cove_canopy).then(|| paths.repo_root.clone());
            std::thread::spawn(move || {
                let t = Instant::now();
                let Ok(js) = eo_props::JsProps::load() else { return };
                let lift = sw.o.footway_lift;
                let mut trees = eo_render::hlod_trees::street_trees_with(&js, &|x, z| sw.ground(x, z) + lift, far_palms);
                // (`--tree-impostors`) each street tree's index in the list, by which the near tier patches it
                let mut ids: Vec<u32> = (0..trees.len() as u32).collect();
                if eo_props::survey_models::survey_required() {
                    let vacant = eo_props::survey_models::vacant_ids().expect("validated survey manifest");
                    // Filter both arrays by original JS id, before terrain cuts reindex the slots.
                    for &id in vacant.iter().rev() {
                        if (id as usize) < ids.len() {
                            trees.remove(id as usize);
                            ids.remove(id as usize);
                        }
                    }
                }
                if let Some(w) = &cuts {
                    let keep: Vec<bool> = trees.iter().map(|t| w.terrain_cut_at(t.pos[0] as f64, t.pos[2] as f64).is_none()).collect();
                    let mut k = keep.iter();
                    trees.retain(|_| *k.next().unwrap());
                    let mut k = keep.iter();
                    ids.retain(|_| *k.next().unwrap());
                }
                let street_n = trees.len();
                if let Some(site) = &park_trees {
                    trees.extend(site.survey_trees().map(|c| {
                        let mut far = eo_render::hlod_trees::park_tree(c.stem);
                        eo_render::hlod_trees::apply_grove_form(&mut far, c.form);
                        if c.palm_scale.is_some() { far.species = eo_render::hlod_trees::FORM_PALM; }
                        else if park_crown_root.is_some() { eo_render::hlod_trees::set_survey_axes(&mut far, c); }
                        far
                    }));
                    trees.extend(site.all_trees().map(|t| {
                        let mut far = eo_render::hlod_trees::park_tree(t);
                        if species { eo_render::hlod_trees::apply_grove_form(&mut far, eo_landmarks::park::GroveForm::at(t.x,t.z)); }
                        far
                    }));
                }
                if let Some(cover) = &cover {
                    let sea = eo_water::SEA_LEVEL_Y;
                    let blocked = |x: f64, z: f64| cuts.as_ref().is_some_and(|w| w.terrain_cut_at(x, z).is_some()) || sw.buildings.contains(x, z) || far_sw.paved_at(x, z).is_some() || sw.ground(x, z) < sea + 0.3;
                    let ground = |x, z| sw.ground(x, z);
                    // (`--no-city-canopy-trees`) as the near tier: a park tree only under the aerial image's canopy
                    // (`--no-lidar-trees`) and, where the lidar measured the park's trees, none (they stand below).
                    let mut mapped: Vec<_> = eo_render::hlod_trees::park_trees(cover, g.0, g.1, g.2, g.3, &ground, &blocked)
                        .into_iter()
                        .filter(|t| crate::props::vegetation::park_tree_canopy_ok(t.pos[0] as f64, t.pos[2] as f64) && !crate::props::lidar_trees::covers(t.pos[0] as f64, t.pos[2] as f64))
                        .collect();
                    if let Some(site) = &park_trees && site.has_survey() {
                        mapped.retain(|t| !site.contains(t.pos[0] as f64, t.pos[2] as f64));
                    }
                    if let Some(site) = &park_trees && (species || site.has_trails()) {
                        mapped.retain(|t| !site.blocks_planting(t.pos[0] as f64, t.pos[2] as f64));
                    }
                    if species && let Some(site) = &park_trees {
                        for t in &mut mapped {
                            let (x, z) = (t.pos[0] as f64, t.pos[2] as f64);
                            if site.is_grove(cover, x, z) { eo_render::hlod_trees::apply_grove_form(t, eo_landmarks::park::GroveForm::at(x, z)); }
                        }
                    }
                    trees.extend(mapped);
                    // (`--no-lidar-trees`, Docs/HILLS-PLAN.md H6c) the hill parks' trees as the USGS 3DEP lidar
                    // measured them, each the near tier's model as a card (props/lidar_trees.rs).
                    let far_species = eo_landmarks::vegetation::gg3().far_species;
                    let lidar = crate::props::lidar_trees::placed_in(g.0, g.1, g.2, g.3, &ground, &blocked, false);
                    // (`--no-park-far-dedupe`) none inside the surveyed park, whose crowns draw its trees: as the lattice
                    // above and the near tier (props.rs `cook`), Golden Gate Park's west end left to its surveyed crowns.
                    let (cards, left_out) = crate::props::lidar_trees::lidar_far_cards(&lidar, far_species, park_trees.as_deref());
                    if left_out > 0 {
                        eprintln!("park far dedupe: {left_out} of {} lidar far cards inside the surveyed park left to its crowns ({})", lidar.len(), crate::props::lidar_trees::PARK_FAR_DEDUPE_SWITCH);
                    }
                    trees.extend(cards);
                    // (`--grove-trees`) the Mount Sutro and Pioneer Park groves' trees, each its coastal model's card.
                    let groves = crate::props::grove_trees::placed_in(g.0, g.1, g.2, g.3, &ground, &blocked, false);
                    trees.extend(groves.iter().map(|p| crate::props::lidar_trees::far_tree(p, far_species)));
                    if cove_detail {
                        // (`--measured-canopy`: the Presidio's trees there are measured; none are filled in)
                        eo_render::hlod_trees::fill_black_point(&mut trees, cover, &ground, &|x, z| blocked(x, z) || crate::props::lidar_trees::canopy_covers(x, z));
                    }
                }
                // `--yard-lidar-trees`: residential measured trees past the near props too, by
                // props.rs `cook`'s rules (off the footprints, the drawn street, hill-park lidar areas and parks' tree classes).
                let sea = eo_water::SEA_LEVEL_Y;
                for (i, lt) in eo_props::lidar_trees::all().iter().enumerate() {
                    let (x, z) = (lt.x, lt.z);
                    // (`--yard-detail` with the canopy map: the yards draw a yard's trees, eo-app yards.rs.)
                    if eo_props::yards::in_yard(x, z) || crate::props::lidar_trees::covers(x, z) || sw.buildings.contains(x, z) || far_sw.paved_at(x, z).is_some() || sw.ground(x, z) < sea + 0.3 || cover.as_ref().is_some_and(|c| c.tree_class_at(x, z) != 0) {
                        continue;
                    }
                    let seed = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x1d4a_7c15;
                    let g = 90 + (seed % 30);
                    let tint = (52 + (seed >> 8) % 16) | (g << 8) | ((40 + (seed >> 16) % 14) << 16) | (255 << 24);
                    trees.push(eo_render::hlod_trees::FarTree { pos: [x as f32, sw.ground(x, z) as f32, z as f32], height: lt.height_m as f32, crown: lt.crown_r_m as f32, tint, seed, species: 0 });
                }
                let _ = (street_n, t);
                // (`--tree-impostors`) the round crowns the near tier draws as street species' models (park and
                // measured trees) as those forms' impostors, to be patched to the near tier's own; the street
                // trees' estimates come with the props (eo-app props.rs `TiLoad`)
                let impostors = eo_render::tree_impostors::requested();
                if impostors {
                    let n_street = eo_props::eztree::street_tree_species().map(|s| s.len()).unwrap_or(0).min(eo_render::props_lib2::MAX_TREE_SPECIES as usize) as u32;
                    let layout = eo_render::impostor_bake::Layout { street: n_street, coastal: 0, arbor: 0, photoreal: false, geometry: 0 };
                    for t in &mut trees[street_n..] {
                        if let Some(i) = t.park_impostor(layout) {
                            *t = i;
                        }
                    }
                }
                ids.resize(trees.len(), u32::MAX);
                // Ordered by block here, off the render thread (the GPU culls the blocks).
                let mut list = if impostors { eo_render::hlod_trees::into_blocks_with(trees, ids, 4.0) } else { eo_render::hlod_trees::into_blocks(trees) };
                if let Some(root) = canopy_root {
                    list.bake_black_point_canopy(&root, &js);
                }
                if let Some(root) = park_crown_root { list.bake_park_crowns(&root, &js, habitat); }
                // (`--far-canopy`) the same trees as a map for the far terrain past the cards
                if eo_render::farshore::far_canopy::requested() {
                    eo_render::farshore::far_canopy::publish(&list.trees, [g.0 as f32, g.1 as f32, g.2 as f32, g.3 as f32]);
                }
                let _ = tx.send(list);
            });
            Some(rx)
        }
        _ => None,
    };
    let water_field = water.clone();
    // the far land's height and a terrain vertex's colour from the open-space
    // ground (ground_tone.rs): beach sand (its shore distance, metres inland,
    // in the alpha byte) or a green's tone. With `--cove-detail` the cells
    // under Municipal Pier (its deck's own LiDAR returns) are never far land.
    let municipal = shore_press.clone().filter(|_| args.cove_detail);
    // (`--ground-cover`) the hills' tones without the per-vertex jitter (the shader draws the mosaic)
    eo_render::ground2::set_cover(args.look.nature & eo_render::look::NATURE_COVER != 0);
    // (`--bare-ground`) bare ground and the revetments marked for the city shader, the shore band drawn as inland
    eo_render::ground2::set_bare(args.look.nature & eo_render::look::NATURE_BARE != 0);
    let far_land_fn = ground_tone::far_land(cover.as_deref(), water_field.as_deref(), elev, municipal.as_deref());
    let ground_tone_fn = ground_tone::ground_tone(cover.as_deref(), water_field.as_deref(), elev, land.as_deref(), municipal.as_deref());
    // the street ground (eo-street `ground`) is drawn as terrain in the street
    // packs, cooked on their threads for the whole run: the terrain tiles'
    // vertex colour (scene.rs `colour_at`) over the same inputs, owned for the process.
    if let Some(grid) = street_world.as_ref().map(|w| w.terrain.grid.clone()).filter(|_| eo_street::ground::street_ground_on()) {
        let owned: &'static (Option<Arc<_>>, Option<Arc<_>>, Option<Arc<LandCover>>, Option<Arc<_>>, Arc<ElevationGrid>) = Box::leak(Box::new((cover.clone(), water_field.clone(), land.clone(), municipal.clone(), grid)));
        let tone = ground_tone::ground_tone(owned.0.as_deref(), owned.1.as_deref(), &owned.4, owned.2.as_deref(), owned.3.as_deref());
        let vertex = move |x: f32, z: f32| tone(x, z).unwrap_or_else(|| eo_render::scene::terrain_land_colour(owned.2.as_deref(), &owned.4, x, z));
        // the terrain tiles colour their 8 m vertices (a per-vertex patchwork
        // tuned to that spacing, ground2.rs) and blend between them; the street
        // ground's 2 m lattice takes that blend, not its own vertices' tones.
        let m = &owned.4.meta;
        let (ox, oz, cell) = (m.origin_x as f32, m.origin_z as f32, m.cell_size as f32);
        eo_render::street::set_ground_colour(Arc::new(move |x: f32, z: f32| {
            let (fx, fz) = ((x - ox) / cell - 0.5, (z - oz) / cell - 0.5);
            let (cx, cz) = (fx.floor(), fz.floor());
            let (u, v) = (fx - cx, fz - cz);
            let at = |i: f32, j: f32| vertex(ox + (cx + i + 0.5) * cell, oz + (cz + j + 0.5) * cell);
            let c = [at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0), at(1.0, 1.0)];
            let w = [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v];
            let mut out = 0u32;
            for ch in 0..4 {
                let sum: f32 = (0..4).map(|k| ((c[k] >> (8 * ch)) & 255) as f32 * w[k]).sum();
                out |= (sum.round().clamp(0.0, 255.0) as u32) << (8 * ch);
            }
            out
        }));
    }
    // land beyond the city's shoreline rings. The rings call the
    // Marin headlands across the Golden Gate sea (they are not San
    // Francisco's), so the water press drew the elevation grid's own ground
    // there (it reaches z -7,512) as the seabed and the bridge's north end
    // stood in open water. Ground more than `ground_tone::FAR_LAND_ABOVE_SEA_M` over the
    // sea and more than `ground_tone::FAR_LAND_SHORE_M` out from every ring edge (never a
    // quay's or a pier's own LiDAR cells, which the sampler reads a few metres
    // out over the water) keeps its height; the sea is drawn under it.
    let far_land = &far_land_fn;
    let carpet_fn: Option<Box<dyn Fn(f32, f32) -> f32 + Sync + '_>> = match (carpet_fn, shore_press) {
        (Some(f), Some(sp)) => Some(Box::new(move |x: f32, z: f32| match far_land(x as f64, z as f64) {
            Some(h) => h as f32,
            None => sp.press(x as f64, z as f64, f(x, z) as f64) as f32,
        })),
        (None, Some(sp)) => Some(Box::new(move |x: f32, z: f32| sp.press(x as f64, z as f64, elev.ground(x as f64, z as f64)) as f32)),
        (f, None) => f,
    };
    let marine_geo = eo_data::geo::GeoFrame::of_city(&city.meta);
    let marine_relief = (args.look.ocean_life && args.look.water)
        .then(|| eo_data::shelf::Shelf::load(&paths)).transpose()?;
    let carpet_fn: Option<Box<dyn Fn(f32, f32) -> f32 + Sync + '_>> = match (marine_relief.as_ref(), water.as_ref(), carpet_fn) {
        (Some(shelf), Some(data), Some(base)) => Some(Box::new(move |x, z| {
            ocean_habitat::survey_floor(elev, shelf, marine_geo, &data.field, x, z, base(x, z))
        })),
        (_, _, original) => original,
    };
    let carpet_fn: Option<Box<dyn Fn(f32, f32) -> f32 + Sync + '_>> = if let Some(site) = &park {
        Some(Box::new(move |x, z| {
            let base = carpet_fn.as_ref().map_or_else(|| elev.ground(x as f64, z as f64), |f| f(x, z) as f64);
            site.ground_y(x as f64, z as f64, base) as f32
        }))
    } else { carpet_fn };
    let carpet_fn: Option<Box<dyn Fn(f32, f32) -> f32 + Sync + '_>> = if let Some(iw) = &inland_water {
        Some(Box::new(move |x, z| {
            let base = carpet_fn.as_ref().map_or_else(|| elev.ground(x as f64, z as f64), |f| f(x, z) as f64);
            iw.ground_under_water(x as f64, z as f64, base) as f32
        }))
    } else { carpet_fn };
    // the tunnels' open cuts and portal canopies (`--structures --tunnels`; none otherwise) cut the terrain.
    let terrain_cuts = structures_job.as_ref().and_then(|j| j.world()).map(|w| w.as_ref());
    // (`--garage-structures`) the garages the kit draws stand on their own ground deck: the terrain
    // inside their footprints is cut out (eo-render `kit::garage_terrain_cuts`), here and in play's
    // collision ground. None without the rule, the kit or the streets.
    let garage_cuts: Option<Arc<eo_structures::cut_ground::CutIndex>> = match street_world.as_ref() {
        Some(sw) if args.kit && eo_kit::garages::enabled() => {
            let excluded: HashSet<String> = eo_kit::city::load_exclusions().iter().map(|id| id.trim_start_matches("sf-building-").to_string()).collect();
            let skip = |k: &str| authored.group_of_record.contains_key(k) || landmark_claims.contains(k) || excluded.contains(k);
            let cuts = eo_render::kit::garage_terrain_cuts(&city, sw, &skip);
            eprintln!("garage excavations: {} cuts", cuts.len());
            Some(Arc::new(eo_structures::cut_ground::CutIndex::new(cuts)))
        }
        _ => None,
    };
    // Refine 2 m terrain patches around all mapped citywide inland lakes (and merge with GGP
    // `park.terrain_patches` when present) so coarse 8 m or pre-existing uncarved DEM triangles
    // never poke through lake surfaces in any quality tier.
    let lake_patches = {
        let mut p = park.as_ref().map(|s| s.terrain_patches.clone());
        if let Some(iw) = &inland_water {
            match p.as_mut() {
                Some(existing) => existing.extend_banks(iw.lake_bounds()),
                None => {
                    let grid = eo_render::scene::terrain_detail::Lattice {
                        ox: elevation.meta.origin_x,
                        oz: elevation.meta.origin_z,
                        cell: elevation.meta.cell_size,
                        width: elevation.meta.width as i64,
                        height: elevation.meta.height as i64,
                    };
                    p = Some(eo_render::scene::terrain_detail::ParkPatches::new(grid, [0.0, 0.0, -1.0, -1.0], iw.lake_bounds()));
                }
            }
        }
        p
    };
    let mut scene = build_scene_with_park_patches(&SceneInputs { // mut (the landmarks are appended)
        city: &city,
        elevation: &elevation,
        land: land.as_deref(),
        standards: &standards,
        authored: &authored.group_of_record,
        terrain_lod: args.terrain_lod,
        kit_groups: &kit_groups,
        carpet: carpet_fn.as_deref(), // the street carpet, pressed under the sea
        street: street_parts.as_ref().map(|p| &p.1),
        skirts: street_parts.as_ref().map(|p| p.2.as_slice()).unwrap_or(&[]),
        box_floor: if box_floors.is_empty() { None } else { Some(&box_floor_fn) },
        skip_building: if landmark_claims.is_empty() { None } else { Some(&skip_claimed) },
        ground_tone: if cover.is_some() { Some(&ground_tone_fn) } else { None },
        smooth_terrain: args.landmarks && args.landmarks2,
    }, CutSources { structures: terrain_cuts, extra: garage_cuts.as_deref() }, lake_patches.as_ref())?;
    if args.park_materials && let (Some(site), Some(cover)) = (&park, &cover) {
        site.tag_terrain(&mut scene, cover, land.as_deref());
    }
    // (`--no-hill-outcrops`, `--no-outcrop-cache`) the hills' scanned rock placed again on the ground
    // the scene draws, beside the rest of the load (hill_outcrops.rs).
    if eo_landmarks::rocks::scan::hills_pending() {
        hill_outcrops::spawn(elevation.clone(), paths.repo_root.clone(), street_world.clone());
    }
    // the street ground takes the terrain tiles' own vertex data where it is drawn over them (eo_render::street::set_ground_from_scene)
    if eo_street::ground::street_ground_on() {
        eo_render::street::set_ground_from_scene(&scene, &elevation.meta);
    }
    let house_vertex_base = scene.vertices.len();
    let house_objects = house.as_ref().map(|house| {
        let first = scene.objects.len();
        house.append(&mut scene, &authored.materials, args.house_photo_lod);
        (first, scene.objects.len())
    });
    let mut stucco_house_dynamic = None;
    let mut stucco_house_objects = None;
    if let Some(sh) = &stucco_house {
        let first = scene.objects.len();
        let hero_lib = stucco_house_heroes_idx.and_then(|i| hero_uv0.get(i));
        let (count, dyn_handles) = sh.append(&mut scene, &authored.materials, hero_lib);
        let last = scene.objects.len();
        if last > first {
            stucco_house_objects = Some((first, last));
        }
        eprintln!(
            "stucco house interior: {count} draw objects appended ({first}..{last}, {} interior doors, {} switches, {} seats, entry_gate={})",
            dyn_handles.interior_doors.len(),
            dyn_handles.light_switches.len(),
            dyn_handles.seats.len(),
            dyn_handles.entry_gate.is_some(),
        );
        stucco_house_dynamic = Some(dyn_handles);
    }
    let supermarket_handles = supermarket.as_ref().map(|sm| sm.append(&mut scene, &authored.materials)); // (`--supermarket`)
    let gas_station_objects = gas_station.as_ref().map(|gs| gs.append(&mut scene, &authored.materials)); // (`--gas-station`)
    if let Some((first, last)) = gas_station_objects {
        eprintln!("gas station: {} objects drawn ({first}..{last})", last - first);
    }
    let station_vertex_base = scene.vertices.len();
    let station_objects = station.as_ref().map(|st| st.append(&mut scene, &authored.materials)); // (`--subway-art`)
    let station_zone = station.as_ref().map(station::Station::zone);
    let station_textures = station.as_mut().and_then(station::Station::take_textures);
    let station = station.map(Arc::new);
    if let Some(park_aaa) = &park_aaa_loaded {
        let (cons_anchors, wm_anchors) = eo_landmarks::park_aaa::snapshot_anchors();
        let outdoor = park.as_ref().map(|p| &p.outdoor_aaa);
        let stats = park_aaa.append(
            &mut scene,
            &authored.materials,
            cons_anchors.as_ref(),
            &wm_anchors,
            outdoor,
        );
        eprintln!(
            "park aaa assets: placed {} instances ({} tris, {} texture layers, {} hero / {} cc0 slots)",
            stats.instances, stats.triangles, park_aaa_layer_count, stats.hero_slots, stats.cc0_slots
        );
        if args.landmarks2 && eo_landmarks::filbert_steps::enabled() {
            let filbert_ground = |x: f64, z: f64| {
                eo_data::detail_ground::height(x, z)
                    .unwrap_or_else(|| street_world.as_ref().map_or_else(|| elevation.ground(x, z), |sw| sw.carpet_y(x, z)))
            };
            let filbert_anchors = eo_landmarks::filbert_steps::hero_botanical_placements(&filbert_ground);
            let fstats = park_aaa.append_filbert_steps(&mut scene, &authored.materials, &filbert_anchors);
            eprintln!("filbert-steps hero flora: placed {} Cycles-baked GLB instances ({} tris)", fstats.instances, fstats.triangles);
        }
    }
    // (`--uv0-maps`, `--world-decals`) Phase 3 authored `F_UV0_MAPS` hero GLBs & Y-banded `cc0_decals`
    // world weathering decals for Embarcadero Station, Golden Gate Bridge, Bay Bridge, Ferry Building,
    // Conservatory of Flowers, and Mission Dolores Park.
    let world_decals_on = world_decals_enabled();
    eo_render::cc0_decals::set_world_decals_enabled(world_decals_on);
    eo_render::cc0_decals::set_world_decals(Vec::new());
    let mut hero_faregate_leaves = Vec::new();
    let mut hero_faregate_beacons = Vec::new();
    if eo_landmarks::features::subway() && (station_modular_idx.is_some() || station_heroes_idx.is_some() || world_decals_on) {
        let station_ground = |x: f64, z: f64| elevation.sample(x, z).unwrap_or(0.0);
        match station_modular::build_embarcadero_deck(&station_ground) {
            Ok(build) => {
                if let Some(lib) = station_modular_idx.and_then(|i| hero_uv0.get(i)) {
                    let placements = station_modular::plan_embarcadero_placements(&build);
                    let stats = station_modular::append_placements_with_library(lib, &mut scene, &authored.materials, &placements);
                    eprintln!(
                        "station modular heroes: placed {} instances ({} tris, {} assets)",
                        stats.instances, stats.triangles, stats.assets_loaded
                    );
                }
                if let Some(lib) = station_heroes_idx.and_then(|i| hero_uv0.get(i)) {
                    let placements = station_heroes::plan_embarcadero_static_heroes(&build);
                    let stats = station_modular::append_placements_with_library(lib, &mut scene, &authored.materials, &placements);
                    let (fg_leaves, fg_beacons, fg_stats) = station_heroes::append_hero_faregate_doors_and_beacons(
                        lib,
                        &mut scene,
                        &authored.materials,
                        &build,
                    );
                    hero_faregate_leaves = fg_leaves;
                    hero_faregate_beacons = fg_beacons;
                    eprintln!(
                        "station hyper heroes: placed {} static ({} tris) + {} faregate animated ({} tris, {} assets)",
                        stats.instances, stats.triangles, fg_stats.instances, fg_stats.triangles, stats.assets_loaded
                    );
                }
                if world_decals_on {
                    streets::register_world_decals(
                        "embarcadero-station",
                        station_modular::build_embarcadero_decals(&build),
                    );
                }
            }
            Err(e) => eprintln!("warning: Embarcadero modular heroes/decals skipped ({e:#})"),
        }
    }
    if args.landmarks && (ggb_heroes_idx.is_some() || world_decals_on) {
        let bridge_ground = |x: f64, z: f64| elevation.ground(x, z);
        if let Some(lib) = ggb_heroes_idx.and_then(|i| hero_uv0.get(i)) {
            let stats = ggb_heroes::append_with_library(lib, &mut scene, &authored.materials, &bridge_ground);
            eprintln!(
                "ggb heroes: placed {} instances ({} tris, {} assets)",
                stats.instances, stats.triangles, stats.assets_loaded
            );
        }
        if world_decals_on {
            streets::register_world_decals(
                "golden-gate-bridge",
                ggb_heroes::build_world_decals(&bridge_ground),
            );
        }
    }
    if args.landmarks && (city_heroes_idx.is_some() || world_decals_on) {
        let elev_ground = |x: f64, z: f64| elevation.ground(x, z);
        let ferry_level = |x: f64, z: f64| match &street_world {
            Some(sw) => sw.ground(x, z) + sw.o.footway_lift,
            None => elevation.ground(x, z),
        };
        let conservatory_ground = |x: f64, z: f64| match &street_world {
            Some(sw) => sw.surface_at(x, z, None).max(sw.carpet_y(x, z)),
            None => elevation.ground(x, z),
        };
        let dolores_ground = |x: f64, z: f64| {
            eo_data::detail_ground::height(x, z)
                .unwrap_or_else(|| street_world.as_ref().map_or_else(|| elevation.ground(x, z), |sw| sw.carpet_y(x, z)))
        };
        let ferry_base_y = args.landmarks2.then(|| city_heroes::ferry_building_base_y(&ferry_level));
        let conservatory_ring: Option<Vec<[f64; 2]>> = args.park_conservatory
            .then(|| {
                city.buildings
                    .iter()
                    .find(|b| b.id.trim_start_matches("sf-building-") == eo_landmarks::conservatory::RECORD_ID)
                    .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            })
            .flatten();
        let dolores_on = args.landmarks2 && eo_landmarks::dolores_park::enabled();

        if let Some(lib) = city_heroes_idx.and_then(|i| hero_uv0.get(i)) {
            let mut placements = city_heroes::bay_bridge_hero_placements(&elev_ground);
            if let Some(base_y) = ferry_base_y {
                placements.extend(city_heroes::ferry_building_hero_placements(base_y));
            }
            if let Some(ring) = conservatory_ring.as_deref() {
                placements.extend(city_heroes::conservatory_hero_placements(ring, &conservatory_ground));
            }
            if dolores_on {
                placements.extend(city_heroes::dolores_park_hero_placements(&dolores_ground));
            }
            let mut stats = eo_render::authored::Uv0HeroStats {
                assets_loaded: lib.len(),
                ..Default::default()
            };
            for (key, placement) in placements {
                lib.append_instance(&mut scene, &authored.materials, key, placement, &mut stats);
            }
            eprintln!(
                "city heroes: placed {} instances ({} tris, {} assets)",
                stats.instances, stats.triangles, stats.assets_loaded
            );
        }
        if world_decals_on {
            let mut decals = city_heroes::bay_bridge_world_decals(&elev_ground);
            if let Some(base_y) = ferry_base_y {
                decals.extend(city_heroes::ferry_building_world_decals(base_y));
            }
            if let Some(ring) = conservatory_ring.as_deref() {
                decals.extend(city_heroes::conservatory_world_decals(ring, &conservatory_ground));
            }
            if dolores_on {
                decals.extend(city_heroes::dolores_park_world_decals(&dolores_ground));
            }
            streets::register_world_decals("city-heroes", decals);
            if eo_landmarks::stockton_tunnel_detail::enabled() {
                let st_surface = |x: f64, z: f64| -> f64 {
                    street_world
                        .as_deref()
                        .map(|sw| sw.surface_at(x, z, None))
                        .unwrap_or_else(|| elevation.ground(x, z))
                };
                streets::register_world_decals(
                    "stockton-tunnel",
                    stockton_tunnel::world_decals(&st_surface, &elev_ground),
                );
            }
        }
    }
    let mut dive_sites = vec![];
    if args.look.water && (args.underwater_habitats || args.cove_detail || args.dive_site.is_some() || args.capture || args.bench)
        && let (Some(data), Some(height)) = (&water, &carpet_fn)
    {
        let rocky_site = (args.black_point_intertidal || args.dive_site == Some(eo_render::seabed::Habitat::Rocky)
            || args.segments.as_ref().is_some_and(|p| p.iter().any(|n| n == "black_point_rocks"))).then_some(args.black_point_intertidal);
        let mut bed = dive_sites::terrain_bed(elev, height.as_ref());
        if args.cove_pile_contact && let Some(set) = &mut landmark_set {
            set.seat_municipal_piles(|x, z| bed(glam::Vec2::new(x, z)));
        }
        dive_sites = dive_sites::prepare(&mut scene, &data.field, elev, height.as_ref(), &mut bed, args.underwater_habitats, args.cove_detail, rocky_site.map(|draw| eo_render::seabed::IntertidalOptions { draw, material: rock_material, rockweed: args.black_point_rockweed }), profile.as_deref());
    }
    drop(carpet_fn); // water
    laps.lap("load: scene build (terrain, ground tone, outcrops, decals)");
    // (the ground-tone closures borrow the elevation, which the world takes below)
    drop(ground_tone_fn);
    drop(far_land_fn);
    // the bridges (eo-landmarks, the JS generators ported) on the
    // drawn ground, appended to the static table; their LOD groups follow the street's.
    let mut berths = Vec::new();
    let mut beach_picnics = Vec::new();
    let mut pier_piles = None;
    let mut footway_decks = Vec::new();
    let mut dock_walls = Vec::new();
    let mut bridge_walk = None;
    let mut promenades = Vec::new();
    let mut russian_hill_plants = Vec::new();
    let mut corridor_palms = Vec::new();
    let mut fillmore_geary_plants = Vec::new();
    let mut landmark_solids = None;
    let (mut lift_defs, mut lift_cars, mut ferry_clock) = (vec![], None, None);
    let landmarks = if let Some(mut set) = landmark_set {
        let _ = landmark_wait_ms;
        corridor_palms = std::mem::take(&mut set.corridor_palms); // (`--grown-palms`)
        // (the park's own structures are its ground's collision: solids.rs)
        let park_names: HashSet<String> = park_structures.iter().map(|s| s.name.clone()).collect();
        set.structures.extend(park_structures);
        berths = std::mem::take(&mut set.berths);
        pier_piles = Some(Arc::new(std::mem::take(&mut set.pier_piles)));
        // The paved plazas and the promenade seawalls (built on their own thread
        // since the street world arrived; on the bare ground without one).
        let _pr = if let Some(job) = plaza_job {
            let (mut plazas, _r, pr) = job.join().map_err(|_| anyhow::anyhow!("plaza thread panicked"))??;
            set.structures.extend(plazas.structures);
            set.lights.extend(plazas.lights);
            set.promenade_surfaces.extend(plazas.promenade_surfaces);
            fillmore_geary_plants = std::mem::take(&mut plazas.fillmore_geary_plants);
            pr
        } else {
            let ground = |x: f64, z: f64| elevation.ground(x, z);
            if args.landmarks2 {
                set.add_ferry_building(&ground, &|_, _| None, &|_, _| f64::NEG_INFINITY);
                set.add_dolores_landmarks(&ground);
            }
            set.add_promenades(&ground, &ground)
        };
        if args.landmarks2 {
            let drawn_ground = |x: f64, z: f64| {
                eo_data::detail_ground::height(x, z)
                    .unwrap_or_else(|| street_world.as_ref().map_or_else(|| elevation.ground(x, z), |sw| sw.carpet_y(x, z)))
            };
            let _ = set.add_dolores_park(&drawn_ground);
            let _ = set.add_dolores_life(&drawn_ground);
            if args.beach_life && args.look.water && let (Some(w), Some(sw)) = (&water, &street_world) {
                beach_picnics = beach_life::picnics(&w.field, |x, z| {
                    if sw.buildings.contains(x, z) || sw.paved_layer_at(x, z).is_some() { return None; }
                    Some(sw.carpet_y(x, z))
                });
                beach_life::dress(&beach_picnics, &|x, z| sw.carpet_y(x, z), &mut set.structures);
            }
            let emb_ground = |x: f64, z: f64| {
                street_world.as_ref().map_or_else(|| elevation.ground(x, z), |sw| sw.surface_at(x, z, None))
            };
            let emb_building = |x: f64, z: f64| {
                street_world.as_ref().is_some_and(|sw| sw.buildings.contains(x, z))
            };
            let _ = set.add_embarcadero_detail(&emb_ground, &emb_building);
            if eo_landmarks::russian_hill_detail::enabled()
                && let Some(sw) = street_world.as_deref()
            {
                let rh_spans: Vec<eo_landmarks::russian_hill_detail::StreetSpan> = sw
                    .plan
                    .entries
                    .iter()
                    .filter(|e| e.structure_leg.is_none())
                    .filter_map(|e| {
                        let name = &sw.city.segments[e.road].street_name;
                        (eo_landmarks::russian_hill_detail::is_russian_hill_street(name)
                            && e.points.iter().any(|p| eo_landmarks::russian_hill_detail::in_russian_hill(p[0], p[1])))
                        .then(|| {
                            let blocked = |side: usize| -> Vec<[f64; 2]> {
                                e.kerb_ramps[side]
                                    .iter()
                                    .map(|r| [r.flare_lo.min(r.lo), r.flare_hi.max(r.hi)])
                                    .chain(e.walk_yield_spans[side].iter().copied())
                                    .collect()
                            };
                            eo_landmarks::russian_hill_detail::StreetSpan {
                                street_name: name.clone(),
                                highway: e.highway.clone(),
                                points: e.points.clone(),
                                half_width: e.half,
                                walks: e.walks,
                                s0: e.s0(),
                                s1: e.s1(),
                                blocked_curb: [blocked(0), blocked(1)],
                            }
                        })
                    })
                    .collect();
                let rail_lift = sw.o.junction_paint_lift + (sw.o.junction_paint_lift - sw.o.marking_lift).abs();
                let rh_cache = cache_dir(args);
                let switchback_active = sw.switchbacks_active();
                if let Err(e) = set.add_russian_hill_detail(
                    &paths.repo_root,
                    rh_cache.as_deref(),
                    &rh_spans,
                    &|x, z| sw.surface_at(x, z, None),
                    &drawn_ground,
                    &|x, z| sw.buildings.at(x, z).is_some(),
                    rail_lift,
                    switchback_active,
                ) {
                    eprintln!("warning: russian-hill-detail not built ({e:#})");
                } else {
                    russian_hill_plants = std::mem::take(&mut set.russian_hill_plants);
                }
            }
            let _ = set.add_filbert_steps(&drawn_ground);
            if let Some(sw) = &street_world
                && eo_landmarks::stockton_tunnel_detail::enabled()
            {
                let st_inputs = stockton_tunnel::surveyed_portal_inputs(
                    &|x, z| sw.surface_at(x, z, None),
                    &drawn_ground,
                );
                if let Some(rep) = set.add_stockton_tunnel_detail(
                    &st_inputs,
                    &|x, z| sw.surface_at(x, z, None),
                    &drawn_ground,
                ) {
                    eprintln!(
                        "stockton-tunnel-detail: {} structures ({} tris, {} lights, {} walk faces)",
                        rep.structures, rep.triangles, rep.lights, rep.walk_faces
                    );
                }
            }
            if eo_kit::chinatown_enabled() {
                eo_landmarks::dragon_gate::add(&mut set, &|x, z| {
                    street_world.as_ref().and_then(|sw| sw.paved_hard_at(x, z)).unwrap_or_else(|| drawn_ground(x, z))
                });
            }
            set.add_palace(&drawn_ground);
            if let Some(sw) = &street_world
                && let Some(width) = palace_walk_width(sw)
                && let Some(path) = eo_landmarks::palace::approach_path(
                    &drawn_ground, &|x, z| sw.paved_hard_at(x, z), width,
                    set.inland_water.as_ref().and_then(|water| water.by_id(eo_landmarks::palace::LAGOON_ID)).map(|w| w.level),
                )
            {
                set.structures.push(path);
            }
        }
        let base = authored.groups.len() as u32 + kit_set.as_ref().map(|k| k.groups.len() as u32).unwrap_or(0) + street_parts.as_ref().map(|p| p.0.groups.len() as u32).unwrap_or(0);
        if keep_footways || args.agents {
            promenades = std::mem::take(&mut set.promenade_surfaces);
        }
        if args.agents && set.landmarks.iter().any(|l| l.id == "golden-gate-bridge") {
            bridge_walk = Some(agents::bridge_walk(set.access.as_deref(), &elevation));
        }
        // (`--subway`) the running escalators' belts for the city's vertex shader (eo-render escalators.rs), the
        // ones the player rides: set before the shaders are made
        eo_render::escalators::set_belts(set.access.as_ref().map(|a| a.decks.iter().flat_map(|d| d.conveyors.iter().cloned()).collect()).unwrap_or_default());
        if keep_footways {
            footway_decks = agents::footway_decks(&set.structures);
            // Include the Ferry Building's open arcade gallery floor & western forecourt slab so
            // promenade/arcade pedestrians ground flush on `ferry-building:floor` with zero sink/float.
            if eo_landmarks::features::corridor_plaza_arch() {
                if let Some(fb) = set.landmarks.iter().find(|l| l.id == "ferry-building") {
                    for dr in fb.draws.iter().filter(|d| d.key == "floor" && d.role == eo_landmarks::set::Role::Near) {
                        let p = &dr.mesh.positions;
                        let v = |i: u32| -> Option<[f32; 3]> { let k = 3 * i as usize; p.get(k..k + 3).map(|x| [x[0], x[1], x[2]]) };
                        for t in dr.mesh.indices.chunks_exact(3) {
                            if let (Some(a), Some(b), Some(c)) = (v(t[0]), v(t[1]), v(t[2])) {
                                footway_decks.push([a, b, c]);
                            }
                        }
                    }
                }
            }
            let sea = eo_landmarks::LandmarksJs::get().sea_level_y;
            footway_decks.extend(eo_landmarks::floating_docks::walkable(&set.docks, sea));
            if args.props && args.props2.boats && args.props2.features & eo_render::props::F_AFLOAT != 0 {
                dock_walls = floating_dock_walls(&set.structures, sea);
            }
        }
        if play_solids && eo_player::solids::landmark_colliders() {
            // (play) the landmarks' meshes as they are drawn, for the collision tiles (solids.rs)
            let t = Instant::now();
            let m = solids::landmark_solids(&set, &park_names);
            eprintln!("collision: landmark solids {} triangles, {:.1} MB, {:.0} ms", m.triangle_count(), m.bytes() as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3);
            landmark_solids = Some(Arc::new(m));
        }
        let mut lm = eo_render::landmarks::append_with_water_profiles(&mut scene, &set, &mut authored.materials, base, args.look.water_profiles || args.look.water_waves);
        lift_defs = set.access.as_deref().map(|a| eo_net::game::decks_of(a).lifts).unwrap_or_default();
        if eo_landmarks::features::lift_interior()
            && !lm.lift_parts.is_empty()
            && let Some(lib) = station_heroes_idx.and_then(|i| hero_uv0.get(i))
            && let Some(access) = set.access.as_deref()
        {
            let access_lifts: Vec<eo_landmarks::access::Lift> = access
                .decks
                .iter()
                .flat_map(|d| d.lifts.iter().cloned())
                .collect();
            let lstats = station_heroes::upgrade_lift_parts_with_heroes(
                lib,
                &mut scene,
                &authored.materials,
                &access_lifts,
                &mut lm.lift_parts,
            );
            if lstats.instances > 0 {
                eprintln!(
                    "elevator hero rigs: upgraded {} moving lift parts ({} tris)",
                    lstats.instances, lstats.triangles
                );
            }
        }
        lift_cars = (!lm.lift_parts.is_empty()).then(|| std::sync::Mutex::new(lifts::LiftVisuals::new(&scene.vertices, &lm.lift_parts, &lift_defs)));
        // the cars as they stand between rides, in the scene before it is drawn in any mode (a tower's out of sight)
        if let Some(Ok(mut cars)) = lift_cars.as_ref().map(|c| c.lock()) {
            for (at, v) in cars.update(None, 0.0) {
                scene.vertices[at as usize..at as usize + v.len()].copy_from_slice(&v);
            }
        }
        // (`--ferry-architecture`) Live 4-face Ferry Building clock hands synchronized to initial `args.time_of_day`
        // before GPU upload so every mode (`play`, `net`, `--shots`, `--clip`, `--bench`) starts on exact time.
        ferry_clock = lm
            .ferry_clock_hands
            .and_then(|(at, count)| ferry_clock::FerryClockVisuals::new(&scene.vertices, at, count, lm.ferry_base_y))
            .map(std::sync::Mutex::new);
        if let Some(Ok(mut clock)) = ferry_clock.as_ref().map(|c| c.lock())
            && let Some((at, v)) = clock.update(args.time_of_day)
        {
            scene.vertices[at as usize..at as usize + v.len()].copy_from_slice(&v);
        }
        Some(Arc::new(lm))
    } else {
        None
    };
    // (`--real-windows`) whose windows a live glass setting can change: every building and landmark.
    {
        let (city, kit, authored, landmarks) = (city.clone(), kit_set.clone(), authored.group_of_record.clone(), landmarks.clone());
        let owners = move || eo_render::glass_settings::city_owners(&city, kit.as_deref(), &authored, landmarks.as_deref());
        eo_render::glass_settings::set_city(Box::new(owners), scoped_settings::block);
    }
    // the far layer's cells; a code-built authored building's box gets a group of its own (after every other group).
    let hlod = match (&kit_set, eo_render::hlod::HlodOptions::from_env().on && args.models && args.kit) {
        (Some(k), true) => {
            let before = authored.groups.len() + k.groups.len() + street_parts.as_ref().map(|p| p.0.groups.len()).unwrap_or(0) + landmarks.as_ref().map(|l| l.groups.len()).unwrap_or(0);
            let set = eo_render::hlod_bake::HlodSet::prepare(&city, k, &authored, &landmark_claims, &mut scene, before as u32);
            Some(Arc::new(set))
        }
        _ => None,
    };
    laps.lap("load: landmarks and plazas joined, far layer");
    let load_ms = LoadTimes {
        city_ms,
        elevation_ms,
        land_cover_ms,
        authored_prepare_ms: authored.prepare_ms,
        kit_prepare_ms,
        scene_build_ms: scene.stats.build_ms,
    };
    if eo_render::devlog::channel_on(eo_render::devlog::Channel::World) {
        eo_render::devlog::info(
            eo_render::devlog::Channel::World,
            &format!(
                "world loaded quality={} objs={} tris={} authored={} city={city_ms:.0}ms elev={elevation_ms:.0}ms scene={:.0}ms",
                args.quality.name(),
                scene.stats.objects,
                scene.stats.triangles,
                authored.buildings.len(),
                scene.stats.build_ms,
            ),
        );
    }
    let street = street_parts.map(|p| Arc::new(p.0));
    let street_maps = match street_maps_job.map(|j| j.join()) {
        Some(Ok(Ok((m, cached)))) => Some((Arc::new(m), cached)),
        Some(Ok(Err(e))) => {
            eprintln!("warning: street surface sets not loaded ({e:#}); the street draws its flat palette tints");
            None
        }
        Some(Err(_)) => anyhow::bail!("street surface set thread panicked"),
        None => None,
    };
    // facade
    let facade_detail = match facade_job.join() {
        Ok(Ok(d)) => Some(Arc::new(d)),
        Ok(Err(e)) => {
            eprintln!("warning: facade-detail-v1 not loaded ({e:#}); kit walls draw without its relief and cavity");
            None
        }
        Err(_) => anyhow::bail!("facade detail thread panicked"),
    };
    // the grade-separated roads (None without `--structures`); a failed build stops the load.
    let (structures, structures_drawn) = match structures_job {
        Some(j) => {
            let b = j.join()?;
            (Some(b.world), b.drawn)
        }
        None => (None, None),
    };
    if structures_drawn.is_some() {
        authored.materials.named(
            eo_render::structures::BRIDGE_STEEL_MATERIAL_NAME,
            eo_render::structures::bridge_steel_material(),
        );
    }
    if args.landmarks
        && eo_landmarks::stockton_tunnel_detail::enabled()
        && let Some(lib) = stockton_heroes_idx.and_then(|i| hero_uv0.get(i))
    {
        let st_surface = |x: f64, z: f64| -> f64 {
            street_world
                .as_deref()
                .map(|sw| sw.surface_at(x, z, None))
                .unwrap_or_else(|| elevation.ground(x, z))
        };
        let st_ground = |x: f64, z: f64| -> f64 { elevation.ground(x, z) };
        let placements = stockton_tunnel::hero_placements(structures.as_deref(), &st_surface, &st_ground);
        let mut stats = eo_render::authored::Uv0HeroStats {
            assets_loaded: lib.len(),
            ..Default::default()
        };
        for (key, placement) in placements {
            lib.append_instance(&mut scene, &authored.materials, key, placement, &mut stats);
        }
        eprintln!(
            "stockton-tunnel heroes: placed {} instances ({} tris, {} assets)",
            stats.instances, stats.triangles, stats.assets_loaded
        );
    }
    // the moored boats: which lies in each berth (eo-props `boats`), as the physics floats them (eo-player `harbour`).
    let boats_enabled = args.props && args.props2.boats && !berths.is_empty();
    let boat_interiors = Arc::new(if boats_enabled && args.boat_interiors
        && args.look.water && args.props2.features & eo_render::props::F_AFLOAT != 0
    {
        match boat_interiors::read(&paths.repo_root) {
            Ok(assets) => assets,
            Err(e) => {
                eprintln!("boats: close-view interiors unavailable ({e:#})");
                vec![]
            }
        }
    } else {
        vec![]
    });
    let (fleet, fleet_bodies) = match boats_enabled.then(|| eo_props::boats::load_bodies(&paths.repo_root)) {
        Some(Ok(bodies)) => {
            let mut moored = eo_props::boats::moor(&berths, &bodies);
            if args.beach_life && args.look.water && let Some(w) = &water {
                beach_life::anchor_boats(&mut moored, &bodies, &w.field, |x, z| elevation.ground(x, z));
            }
            let boats = moored
                .iter()
                .map(|m| {
                    use eo_player::harbour::Motor;
                    use eo_props::boats::Kind;
                    let b = &bodies[m.body];
                    let motor = match b.kind {
                        Kind::Sail => boat_interiors.get(m.body).and_then(|a| a.layout.helm).map(|_| Motor::Auxiliary),
                        Kind::Motor => Some(Motor::Yacht),
                        Kind::Fishing => Some(Motor::Fishing),
                        Kind::Jet => Some(Motor::Jet),
                    };
                    eo_player::harbour::Moored { hull: eo_player::harbour::Hull { loa: b.loa, beam: b.beam, mass_kg: b.mass_kg }, pos: m.pos, heading: m.heading, motor }
                })
                .collect();
            let sea_y = eo_landmarks::data::LandmarksJs::get().sea_level_y;
            let interiors = moored.iter().enumerate()
                .filter_map(|(index, m)| Some((index, boat_interiors.get(m.body)?.layout.clone())))
                .collect();
            (Some(Arc::new(eo_player::harbour::Fleet { boats, sea_y, interiors })), Arc::new(moored.iter().map(|m| m.body).collect()))
        }
        Some(Err(e)) => {
            eprintln!("boats: not moored ({e:#})");
            (None, Arc::new(vec![]))
        }
        None => (None, Arc::new(vec![])),
    };
    let places = match places_job.map(|j| j.join()) {
        Some(Ok(Ok(index))) => Some(Arc::new(index)),
        Some(Ok(Err(e))) => {
            eprintln!("npc-life: the place index is not loaded ({e:#}); residents fall back to the network's edges");
            None
        }
        Some(Err(_)) => anyhow::bail!("the place index loader panicked"),
        None => None,
    };
    let farshore = farshore::take();
    // (play, eo-player solids.rs) the planner's city shared with the kit's collision solids once built
    let kit_city_shared: Arc<std::sync::OnceLock<Arc<eo_kit::city::KitCity>>> = Arc::new(std::sync::OnceLock::new());
    let kit_city_rx = match kit_city_rx {
        Some(rx) if play_solids && (eo_player::solids::kit_prisms() || eo_player::solids::kit_part_colliders()) => Some(solids::tee_kit_city(rx, kit_city_shared.clone())),
        rx => rx,
    };
    let landmark_claims = Arc::new(landmark_claims.clone());
    if args.shader_lab {
        shader_lab::append(&mut scene, &mut authored.materials, shader_lab::center());
    }
    let house_items = house_items.map(Arc::new);
    let mut world = World { fittings_uv4k, house_items, landmark_solids, landmark_claims, kit_city_shared, farshore, park, places, terrain_grid: None, scene_released: false, house_door_rest: Vec::new(), marine_floor: None, house_layer_count, supermarket_layer_count, park_aaa_layer_count, hero_uv0_layer_count, supermarket, supermarket_handles, gas_station_objects, station_objects, house_objects, stucco_house_dynamic, stucco_house, stucco_house_objects, station_vertex_base, station, station_zone, station_textures, hero_faregate_leaves, hero_faregate_beacons, lift_defs, lift_cars, ferry_clock, house_vertex_base, house, paths, city, elevation, scene, authored: Arc::new(authored), kit_rx, kit: kit_set, kit_city_rx, shop_lights, street, load_ms, street_maps, facade_detail, water, dive_sites, landmarks, inland_water, hlod, hlod_trees, structures, structures_drawn, berths: Arc::new(berths), pier_piles, fleet, fleet_bodies, beach_picnics: beach_picnics.into(), boat_interiors, dock_walls, footway_decks: Arc::new(footway_decks), garage_cuts, bridge_walk, promenades, russian_hill_plants: Arc::new(russian_hill_plants), corridor_palms: Arc::new(corridor_palms), fillmore_geary_plants: Arc::new(fillmore_geary_plants), gas_station_layer_count, gas_station }; // hlod
    let marine = args.look.ocean_life && args.look.water;
    // the vegetation's (props.rs) and the ocean floor's ground, copied before the scene's vertices are freed.
    if marine || eo_landmarks::vegetation::switches().any() {
        world.terrain_grid = props::vegetation::TerrainGrid::from_scene(&world.scene, &world.elevation.meta).map(Arc::new);
    }
    if marine {
        world.marine_floor = Some(ocean_habitat::sampler(&world, args.look.look.is_cinematic() && eo_render::farshore::world_edge_on())?);
    }
    laps.lap("load: street maps, facade detail, boats, places, far shore joined");
    Ok(world)
}

/// the street size. `--ground-scale S` (an explicit ground-plan
/// scale for A/B; 1.0 is the surveyed, standard world; default: the approved
/// ground-plan deviation, 1.25), `--default-camera` (the player camera as it
/// was; the lower camera is the default), and the trial's visual-only
/// `--people-scale P` / `--vehicle-scale V` and (hills) `--height-scale H`
/// (the ground heights about sea level; default: they follow the plan, so
/// every grade is the surveyed one; `--height-scale 1.0` is the 1.25 plan with
/// real heights) set the environment switches
/// every crate reads (`eo_data::groundscale`), before any thread starts; the
/// mode parsers skip them. Then the scale is resolved once (an unapproved
/// deviation or a bad value stops here) and named on one line.
fn golden_gate_park_scale_default(args: &[String]) -> bool {
    args.iter()
        .rev()
        .find(|v| {
            matches!(
                v.as_str(),
                "--golden-gate-park"
                    | "--no-golden-gate-park"
                    | "--golden-gate-park-all"
                    | "--no-golden-gate-park-all"
            )
        })
        .is_some_and(|v| matches!(v.as_str(), "--golden-gate-park" | "--golden-gate-park-all"))
}

fn groundscale_flags() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let site = golden_gate_park_scale_default(&a);
    let value_of = |flag: &str| -> Result<Option<&str>> {
        match a.iter().position(|x| x == flag) {
            Some(i) => Ok(Some(a.get(i + 1).map(String::as_str).ok_or_else(|| anyhow::anyhow!("{flag} needs a value"))?)),
            None => Ok(None),
        }
    };
    if let Some(v) = value_of("--ground-scale")? {
        eo_data::groundscale::set_scale(eo_data::groundscale::parse_scale(v)?);
    } else if site {
        eo_data::groundscale::set_scale(1.0);
    }
    if let Some(v) = value_of("--height-scale")? {
        eo_data::groundscale::set_height_scale(eo_data::groundscale::parse_scale(v)?);
    } else if site {
        eo_data::groundscale::set_height_scale(1.0);
    }
    if let Some(v) = value_of("--people-scale")? {
        if let Ok(p) = v.trim().parse::<f64>() {
            eo_data::groundscale::set_people_scale(p);
        }
    } else if site {
        eo_data::groundscale::set_people_scale(1.0);
    }
    if let Some(v) = value_of("--vehicle-scale")? {
        if let Ok(p) = v.trim().parse::<f64>() {
            eo_data::groundscale::set_vehicle_scale(p);
        }
    } else if site {
        eo_data::groundscale::set_vehicle_scale(1.0);
    }
    if a.iter().any(|x| x == "--default-camera") {
        eo_data::groundscale::set_low_camera(false);
    } else if a.iter().any(|x| x == "--low-camera") {
        eo_data::groundscale::set_low_camera(true);
    }
    let s = eo_data::groundscale::resolve()?;
    let h = eo_data::groundscale::resolve_height()?; // hills
    eprintln!(
        "street size: ground plan x{s} ({}), heights x{h} ({}), {} camera",
        eo_data::groundscale::source(),
        eo_data::groundscale::height_source(),
        if eo_data::groundscale::low_camera() { "the lower" } else { "the default" }
    );
    Ok(())
}

/// Apply opt-in yard-detail, tree-crown and species-lod flags via typed setters
/// before any worker thread starts.
fn roofs_flags() {
    let a: Vec<String> = std::env::args().collect();
    site_options::apply(&a);
    let has = |flag: &str| a.iter().any(|x| x == flag);
    // `--yard-detail` (off by default); `--no-yard-detail` wins.
    eo_props::yards::set_enabled(has("--yard-detail") && !has("--no-yard-detail"));
    // `--tree-crowns` (off by default); `--no-tree-crowns` wins.
    eo_props::eztree::crown::set_tree_crowns_enabled(has("--tree-crowns") && !has("--no-tree-crowns"));
    // `--species-lod` (off by default): each street species' own window and far forms; the last wins.
    eo_props::eztree::set_species_lod_enabled(last_switch("species-lod").unwrap_or(false));
    // `--underpass-dressing` (off by default): the 7th & Harrison underpass's chain-link fences; the last wins.
    eo_props::underpass::set_enabled(last_switch("underpass-dressing").unwrap_or(false));
}

/// `--no-external`: the optional sets are read only from the folders their
/// variables name, not from `<repo>/external/<set>` (eo_data::external).
fn external_flag() {
    if std::env::args().any(|x| x == "--no-external") {
        eo_data::external::set_default_enabled(false);
    }
}

/// `--cc0-4k`, `--no-cc0-4k`, `--cc0-res 2048|4096`: set the CC0 material
/// texture resolution before any mode runs or worker starts (default 4096;
/// `--no-cc0-4k` / `--cc0-res 2048` restores 2048 px). Last switch wins.
fn cc0_res_flags() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let Some(res) = cc0_resolution(&args)? {
        eo_assets::cc0::set_material_res(res)?;
    }
    if let Some(on) = last_switch_in(&args, "rough-mips") {
        eo_assets::cc0::set_rough_mips(on);
    }
    Ok(())
}

fn cc0_resolution(args: &[String]) -> Result<Option<u32>> {
    use eo_assets::cc0::{MATERIAL_RES_2K, MATERIAL_RES_4K};
    let mut res = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cc0-4k" => res = Some(MATERIAL_RES_4K),
            "--no-cc0-4k" => res = Some(MATERIAL_RES_2K),
            "--cc0-res" => {
                let v = args.next().ok_or_else(|| anyhow::anyhow!("--cc0-res needs a value (2048 or 4096)"))?;
                let n = v.parse::<u32>().map_err(|_| anyhow::anyhow!("--cc0-res expects 2048 or 4096, got {v}"))?;
                anyhow::ensure!(matches!(n, MATERIAL_RES_2K | MATERIAL_RES_4K), "CC0 material resolution must be 2048 or 4096, got {n}");
                res = Some(n);
            }
            _ => {}
        }
    }
    Ok(res)
}

/// (`--bus-sign`) The route whose names the bus's destination sign shows:
/// route 49, the route of the Muni bus the sign was measured on
/// (engine-loop refs/vehicles/muni-sign.json); `--bus-sign-route` another.
const BUS_SIGN_DEFAULT_ROUTE: &str = "49";
static BUS_SIGN_ROUTE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// (`--bus-sign`) Read the sign's route from the Muni feed (at run time; the
/// feed is never copied) and hand its text to the renderer. No feed or no
/// such route: a warning, and the model's lettering as without the switch.
fn load_bus_sign(repo_root: &std::path::Path) {
    let Some(route) = BUS_SIGN_ROUTE.lock().unwrap_or_else(|e| e.into_inner()).clone() else { return };
    use eo_landmarks::{transit_schedule as sch, transit_stops as ts};
    let zip = ts::feed_zips(&ts::feeds_root(repo_root)).into_iter().find(|z| z.to_string_lossy().contains("muni"));
    match zip.map(|z| sch::route_sign(&z, &route)) {
        Some(Ok(r)) => {
            eprintln!("bus sign: route {} \"{}\" headsigns \"{}\" / \"{}\" (16 x 160 LED matrix on the city bus)", r.short, r.long, r.headsigns[0], r.headsigns[1]);
            eo_render::agents::set_bus_sign(Some(eo_render::agents::pack_bus_sign(&r.short, &r.long, [&r.headsigns[0], &r.headsigns[1]])));
        }
        Some(Err(e)) => eprintln!("bus sign: off: {e:#}"),
        None => eprintln!("bus sign: off: no Muni feed under {}", ts::feeds_root(repo_root).display()),
    }
}

// The connector and the asphalt walk have equal plan widths. Never
// substitute a guessed width when the street data is unavailable.
fn palace_walk_width(sw: &eo_street::StreetWorld) -> Option<f64> {
    if !eo_landmarks::palace::approach_enabled() { return None; }
    let width = |id| sw.city.segments.iter()
        .find(|s| s.street_id.as_deref() == Some(id)).map(|s| s.width);
    let w = width("sf-street-32774728")?;
    (w > 0.0 && w == width("sf-street-69020318")?).then_some(w)
}

fn main() -> Result<()> {
    // SAFETY: saved launch preferences must precede all startup reads and workers.
    unsafe { environment::load()? };
    // normal play's proven features, before anything reads the command line (`--no-measured-defaults`)
    measured::start_completed()?;
    eo_landmarks::features::set_true_sources(eo_render::true_sources::on());
    eo_kit::archetypes::parking_structure::set_design_lux(eo_render::true_sources::on());
    // the place for code that is swapped in later: first, while the memory near the program is free
    #[cfg(feature = "engine")]
    eo_hot::runtime::reserve();
    #[cfg(eo_resident_host)]
    play::resident::start()?;
    // the data tables' built-in copies, before anything reads a table (eo_data::tables; `--no-live-data`)
    eo_builtin::install();
    perf_log::init_from_cli_and_env();
    devlog::init_from_cli_and_env();
    // `--switch-census IN OUT`: ask the parsers about each name and exit (switch_census.rs).
    {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        if raw.iter().any(|a| a == "--switch-census") {
            return switch_census::run(&raw);
        }
        if raw.iter().any(|a| a == "--switch-report") {
            eprintln!("{}", switch_census::report_line(&raw));
        }
    }
    groundscale_flags()?;
    // (plan LI0, LI1) the light-truth switches and the light ledger's coverage, for the run's log
    eprintln!("{}", eo_look::light_truth::report());
    roofs_flags();
    external_flag();
    cc0_res_flags()?;
    eo_props::overhead::set_chinatown(eo_kit::chinatown_enabled());
    if std::env::args_os().any(|a| a == "--no-pavement-repairs") {
        if std::env::args_os().any(|a| a == "--connect") {
            anyhow::bail!("multiplayer uses the standard pavement geometry on both peers");
        }
        eo_street::options::set_pavement_repairs(false);
    }
    // `--gutter-pan`: the gutter pan from the standards table (2 ft at 8.33 %)
    // instead of the options file's 0.45 m and 10 mm (eo-street `set_gutter_pan`).
    if last_switch_in(&std::env::args().skip(1).collect::<Vec<_>>(), "gutter-pan") == Some(true) {
        if std::env::args_os().any(|a| a == "--connect") {
            anyhow::bail!("multiplayer uses the standard gutter geometry on both peers");
        }
        eo_street::options::set_gutter_pan(true);
    }
    // (`--one-ground`) the fill the street datum stood on, for the landmarks that meet the
    // street (eo-data `one_ground::on_street`), before any mode reads one
    eo_street::StreetOptions::publish_street_fill()?;
    // (`--street-relief`) the measured relief the street ground reads behind a walk cut into a
    // hill: the hill builder's cooked 2 m relief (eo-hills `relief`), read on its first use
    // (only with the switch and the one ground on); none with `--no-city-relief` or no file
    if !std::env::args().any(|a| a == "--no-city-relief") {
        if let Some((relief, id)) = eo_hills::relief::street_sampler(&eo_hills::cache_dir()) {
            eo_street::ground::set_measured_relief(relief, id);
        }
    }
    // `--no-osm-way-tags`: the packed files' own road directions and lanes,
    // not the OSM table's (eo-data `way_traffic`). The server always uses the table.
    if std::env::args_os().any(|a| a == "--no-osm-way-tags") {
        if std::env::args_os().any(|a| a == "--connect") {
            anyhow::bail!("multiplayer uses the OSM road directions on both peers");
        }
        eo_data::way_traffic::set_enabled(false);
    }
    // `--no-traffic-lane-openings`: a lane opening beside a through lane gets no
    // way in (eo-sim `native::set_lane_openings`), as before.
    if std::env::args_os().any(|a| a == "--no-traffic-lane-openings") {
        eo_sim::native::set_lane_openings(false);
    }
    // `--street-survey` expands to the 4 surveyed street switches (individual switches override).
    eo_street::options::set_tapers(street_tapers());
    eo_street::options::set_bikeways(bikeways());
    eo_street::options::set_bike_lane_green(bike_lane_green());
    eo_render::weathering::set_white_posts(white_posts());
    eo_render::weathering::set_matte_lane_paint(matte_lane_paint());
    eo_street::options::set_survey_parking(group_switch("survey-parking", "street-survey").unwrap_or(false));
    eo_street::options::set_midblock(group_switch("midblock-crossings", "street-survey").unwrap_or(false));
    eo_street::options::set_lot_surface(last_switch("lot-surface").unwrap_or(false));
    eo_street::options::set_lot_oil(last_switch("lot-oil").unwrap_or(true));
    eo_props::lots::set_lot_cars(last_switch("lot-cars").unwrap_or(false));
    // Mesh producers can start before the kit, including in modes without buildings.
    let continuous = last_switch("continuous-surfaces").unwrap_or(false);
    eo_kit::clutter::set_continuous_surfaces(continuous);
    eo_landmarks::geometry::set_continuous_surfaces(continuous);
    eo_kit::garages::set_enabled(last_switch("garage-structures").unwrap_or(false));
    eo_kit::garages::set_stockton_garage(eo_landmarks::stockton_tunnel_detail::enabled());
    eo_render::kit::set_garage_excavation(last_switch("garage-excavation").unwrap_or(true));
    eo_kit::garages::set_lights(last_switch("garage-lights").unwrap_or(false));
    eo_render::garage_lights::set_deck_fill(last_switch("garage-deck-fill").unwrap_or(true));
    eo_render::garage_lights::set_enclosure(last_switch("garage-enclosure").unwrap_or(true));
    eo_render::garage_lights::set_cinematic(last_switch("garage-cinematic").unwrap_or(true));
    eo_render::garage_lights::set_ref_lookdev(last_switch("ref-lookdev").unwrap_or(false));
    eo_kit::garages::set_grime(last_switch("garage-grime").unwrap_or(true));
    eo_kit::garages::set_deck_finish(last_switch("garage-deck-finish").unwrap_or(true));
    eo_render::cc0::set_garage_floor(last_switch("garage-floor").unwrap_or(true));
    eo_render::cc0_decals::set_garage_floor_decals(last_switch("garage-floor-decals").unwrap_or(true));
    eo_render::cc0_decals::set_world_decals_enabled(world_decals_enabled());
    eo_render::cc0::set_garage_patina(last_switch("garage-patina").unwrap_or(true));
    eo_kit::garages::set_aisle_arrows(last_switch("garage-arrows").unwrap_or(true));
    eo_kit::garages::set_pillars(last_switch("garage-pillars").unwrap_or(true));
    eo_kit::garages::set_bays(last_switch("garage-bays").unwrap_or(true));
    eo_kit::garages::set_recorded_levels(last_switch("garage-recorded-levels").unwrap_or(true));
    eo_kit::garages::set_cores(last_switch("garage-cores").unwrap_or(true));
    eo_kit::garages::set_ceiling(last_switch("garage-ceiling").unwrap_or(true));
    eo_street::options::set_kerb_stalls(last_switch("kerb-stalls").unwrap_or(false));
    // `--subway` / `--no-subway`: the underground stations, a world switch (eo-landmarks `features::subway`,
    // which the station's decks, the map's marks and the bench read). Read here, before any mode builds a
    // world, as the garage switches are; `parse_args` reads it again for the modes that run it.
    if let Some(on) = last_switch("subway") {
        eo_landmarks::features::set_subway(on);
    }
    eo_street::options::set_streetscape(streetscape());
    eo_street::options::set_pad_cap_hull(pad_cap_hull());
    eo_street::options::set_far_walk_yield(far_walk_yield());
    eo_street::options::set_streetscape_level_sections(streetscape_level_sections());
    eo_street::options::set_streetscape_close_kerbs(streetscape_close_kerbs());
    eo_street::options::set_streetscape_apron_ownership(streetscape_apron_ownership());
    eo_street::options::set_streetscape_verge_banks(streetscape_verge_banks());
    eo_street::options::set_streetscape_paint_over(streetscape_paint_over());
    eo_render::street::set_streetscape_look(streetscape_look());
    // the global creator's kit and props defaults (on with `--streetscape`; off: as before its merge)
    eo_kit::typology::set_wall_feet(kit_wall_feet());
    eo_props::signal_poles::set_corridor_finishes(signal_corridor_finishes());
    eo_props::signal_poles::set_fit_name_blades(fit_name_blades());
    eo_props::sign_atlas::art::set_fallback(sign_art_fallback());
    let aged_on = aged_signs();
    eo_render::props::set_aged_signs(aged_on);
    eo_props::signs::set_aged_signs(aged_on);
    eo_street::options::set_streetscape_far_lod(streetscape_far_lod());
    eo_street::options::set_auto_merge_gaps(auto_merge_gaps());
    eo_street::options::set_procedural_signs(procedural_signs());
    eo_street::options::set_streetscape_traffic_laws(streetscape_traffic_laws());
    eo_street::options::set_sidewalk_blend(sidewalk_blend());
    eo_street::options::set_surveyed_frontages(last_switch("surveyed-frontages").unwrap_or(false));
    eo_street::options::set_bike_separators(last_switch("bike-separators").unwrap_or(false));
    eo_street::options::set_driveway_cuts(driveway_cuts());
    eo_street::options::set_real_paving(real_paving());
    eo_render::street_pbr::set_real_paving(real_paving());
    eo_street::options::set_switchback_streets(switchback_streets());
    eo_street::options::set_real_switchbacks(real_switchbacks());
    eo_street::options::set_market_brick(market_brick());
    // `--subway` / `--subway-art` (off unless named, except in the play look) and companion switches:
    // initialized before `net::intercept`, `play::intercept`, `ui::run`, and `parse_args()` so every mode
    // opens the street stairwells, builds the station deck/lifts/conveyors, and loads the baked art.
    subway_flags();
    // Surveyed Ferry Building Beaux-Arts architecture, walkable Great Nave interior, live clock, and
    // Embarcadero plaza furniture: natively on by default across all modes, with `--no-*` kill switches.
    ferry_corridor_flags();
    let process_start = Instant::now();
    startup::set_process_start(process_start);
    // `--connect ADDR|local` (online: window, --net-bench, --net-capture), see net.rs.
    if let Some(r) = net::intercept(process_start) {
        return r;
    }
    // `--audio-render` (the offline mixes, no GPU), see audio.rs.
    if let Some(r) = audio::intercept(process_start) {
        return r;
    }
    // ==== eo-player: `--play` (window) and `--bench --play` (offscreen), see play.rs ====
    if let Some(r) = play::intercept(process_start) {
        return r;
    }
    // ==== end eo-player hook ====
    // ---- eo-ui (interface): --ui, --capture-ui SCREEN, --ui-bench; see ui.rs. Default paths untouched. ----
    if let Some(flags) = ui::Flags::from_env() {
        return ui::run(flags, process_start);
    }
    // ---- end eo-ui ----
    let args = parse_args()?;
    eo_agents::motion::set_enabled(args.people_motions);
    args.lighting_launch.lumen.apply();
    // Validate optional tree assets at startup, after parsing, as in play::intercept.
    configure_survey_foliage(&args)?;
    // the ground plants' parts (`--basin-plants` .. `--wall-ivy`; on in the play look).
    props::ground_plants::apply(&args);
    // `--play-look`: the play look's statics, before the world loads or any worker starts.
    if let Some(g) = &args.play_globals {
        g.apply();
    }
    eo_kit::typology::set_detail(args.kit_detail);
    eo_street::options::set_urban_curb_edges(args.urban_curb_edges);
    // Enable play-mode facade defaults (glass depth, weather, canyon glass, patina, window depth)
    // whenever `--aaa-buildings` (`--quality high`/`hyper`) is active so `--shots` captures match `--play`
    // while keeping default `medium` untouched and honoring every `--no-<feature>` kill switch.
    if args.look.aaa_buildings != 0 {
        eo_render::facade::set_play_defaults(true);
    }
    if args.bench { bench::run(&args, process_start) } else { window::run(&args, process_start) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn npc_motion_probe_leaves_the_live_crowd_alone() {
        let before = eo_agents::motion::enabled();
        let off = super::parse_args_from(&["--no-people-motions".into()]).unwrap();
        assert!(!off.people_motions);
        assert!(super::parse_args_from(&[]).unwrap().people_motions);
        assert!(super::parse_args_from(&["--no-people-motions".into(), "--people-motions".into()]).unwrap().people_motions);
        assert_eq!(eo_agents::motion::enabled(), before);
    }

    /// (`--inventory-trees`, on in play) the switch as parsed reaches the list loader (eo-props
    /// `inventory_trees`) through `load_world`'s `set_tree_list_switches`; without it, and with
    /// `--no-inventory-trees` even in `--play-look`, the list as exported. Under `WORLD_BUILD`, as a
    /// world build sets it.
    #[test]
    fn the_inventory_trees_switch_reaches_the_list_loader() {
        let _build = super::WORLD_BUILD.lock().unwrap_or_else(|e| e.into_inner());
        let parse = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for (line, on) in [(&["--inventory-trees"][..], true), (&[], false), (&["--inventory-trees", "--no-inventory-trees"], false), (&["--play-look"], true), (&["--play-look", "--no-inventory-trees"], false), (&["--play-look", "--inventory-trees"], true)] {
            let a = parse(line);
            assert_eq!(a.props2.inventory_trees, on, "{line:?}");
            super::set_tree_list_switches(&a);
            let set = eo_props::inventory_trees::enabled();
            eo_props::inventory_trees::set_enabled(false);
            assert_eq!(set, on, "{line:?}: the list loader's switch");
        }
    }

    /// `--pane-reflectance` / `--no-pane-reflectance` (eo-render `rooms::RoomFixes`) parse here,
    /// with the play look and with `--connect`.
    #[test]
    fn the_pane_reflectance_switch_parses_in_every_mode() {
        for form in ["--pane-reflectance", "--no-pane-reflectance"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--glass-rt".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
    }

    /// `--one-cascade C` parses with `--bench` alone (a cascade 0-2) into `PerfArgs`, is
    /// refused in every other mode and under the budget checks, and is off unless given.
    /// Parsing never sets the renderer's switch (`bench::run` does), so this test touches
    /// no process-wide state.
    #[test]
    fn the_one_cascade_switch_is_bench_only() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [
            &["--one-cascade", "1"][..],
            &["--one-cascade", "3"],
            &["--bench", "--one-cascade", "3"],
            &["--bench", "--one-cascade", "near"],
            &["--bench", "--capture", "--one-cascade", "0"],
            &["--bench", "--check-budget", "--one-cascade", "0"],
            &["--bench", "--one-cascade", "0", "--check-max"],
            &["--shots", "cards.json", "--one-cascade", "0"],
            &["--clip", "clip.json", "--one-cascade", "0"],
            &["--scene-cards", "--one-cascade", "0"],
            &["--scale-card", "--one-cascade", "0"],
            &["--capture-golden-gate-park", "--one-cascade", "0"],
            &["--play-look", "--one-cascade", "0"],
        ] {
            let e = super::parse_args_from(&raw(bad)).err().unwrap_or_else(|| panic!("{bad:?} must be refused")).to_string();
            assert!(e.contains("--one-cascade"), "{bad:?} refused for another reason: {e}");
        }
        let a = super::parse_args_from(&raw(&["--bench", "--segments", "veg", "--one-cascade", "2"])).unwrap();
        assert_eq!(a.perf.one_cascade, Some(2));
        assert_eq!(super::parse_args_from(&raw(&["--bench"])).unwrap().perf.one_cascade, None, "off unless given");
        assert_eq!(eo_render::look::one_cascade(), None, "parsing sets nothing in the renderer");
        assert!(super::parse_args_from(&raw(&["--bench", "--veg-one-cascade", "0"])).is_err(), "the old name is gone");
    }

    /// `--window-daylight` / `--no-window-daylight` (eo-render `rooms::RoomFixes`) parse here,
    /// with the play look and with `--connect`.
    #[test]
    fn the_window_daylight_switch_parses_in_every_mode() {
        for form in ["--window-daylight", "--no-window-daylight"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--glass-rt".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
    }

    /// `--scene-light-capture` (eo-render `scene_light`, CA0) parses, with the play look.
    #[test]
    fn the_scene_light_capture_switch_parses() {
        for form in [eo_render::scene_light::SWITCH, "--no-scene-light-capture"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--scene-cards".into()]).is_ok(), "{form} with --play-look");
        }
    }

    /// `--one-camera` (eo-render `one_camera`, CA1) parses, with the play look.
    #[test]
    fn the_one_camera_switch_parses() {
        for form in [eo_render::one_camera::SWITCH, "--no-one-camera"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--scene-cards".into()]).is_ok(), "{form} with --play-look");
        }
    }

    /// `--sensor-noise` (eo-render `sensor_noise`, CA1/CA2) parses, with the play look.
    #[test]
    fn the_sensor_noise_switch_parses() {
        for form in [eo_render::sensor_noise::SWITCH, "--no-sensor-noise"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--one-camera".into(), "--scene-cards".into()]).is_ok(), "{form} with --play-look");
        }
    }

    /// `--camera-colour` (eo-render `camera_colour`) parses, with the play look.
    #[test]
    fn the_camera_colour_switch_parses() {
        for form in [eo_render::camera_colour::SWITCH, eo_render::camera_colour::SWITCH_OFF] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--scene-cards".into()]).is_ok(), "{form} with --play-look");
        }
    }

    #[test]
    fn tree_tone_is_independent_of_the_camera() {
        let parse = |args: &[&str]| super::parse_args_from(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        let base = parse(&["--play-look", "--scene-cards"]);
        let on = parse(&["--play-look", "--scene-cards", "--tree-tone"]);
        let off = parse(&["--play-look", "--scene-cards", "--tree-tone", "--no-tree-tone"]);
        assert!(!base.props2.tree_tone && on.props2.tree_tone && !off.props2.tree_tone);
        for a in [on, off] {
            assert_eq!(a.look.hyper_tonemap, base.look.hyper_tonemap);
            assert_eq!(a.look.photo_tonemap, base.look.photo_tonemap);
            assert_eq!(a.look.sky.cam_bits, base.look.sky.cam_bits);
        }
    }

    /// `--camera-curve` (eo-render `camera_curve`) parses, with the play look.
    #[test]
    fn the_camera_curve_switch_parses() {
        for form in [eo_render::camera_curve::SWITCH, eo_render::camera_curve::SWITCH_OFF] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--scene-cards".into()]).is_ok(), "{form} with --play-look");
        }
    }

    /// Every round-3 track's lists, as main.rs accepts them.
    const GG3_LISTS: [&[&str]; 9] = [
        eo_render::pace::GG3_SWITCHES,
        eo_look::season::SWITCHES,
        eo_look::features::GG3_SWITCHES,
        eo_landmarks::vegetation::GG3_SWITCHES,
        eo_landmarks::features::GG3_SWITCHES,
        eo_landmarks::hill_rock::SWITCHES,
        eo_water::switches::GG3_SWITCHES,
        eo_landmarks::suspension::GG3_SWITCHES,
        eo_landmarks::suspension::AGING_SWITCHES,
    ];

    #[test]
    fn every_listed_switch_parses() {
        let mut seen = std::collections::HashSet::new();
        for list in GG3_LISTS.iter().chain([&eo_landmarks::suspension::SWITCHES]) {
            for name in list.iter() {
                assert!(name.starts_with("--no-"), "{name}");
                assert!(seen.insert(*name), "{name} is in two lists");
                if let Err(e) = super::parse_args_from(&[name.to_string()]) {
                    panic!("{name} does not parse: {e}");
                }
            }
        }
        for name in ["--no-gg3", "--no-gg3-perf", "--no-gg3-sky", "--no-gg3-colour", "--no-gg3-vegetation", "--no-gg3-ground", "--no-gg3-rock", "--no-gg3-water", "--no-gg3-bridge", "--no-bridges5", "--no-hill-rock"] {
            assert!(seen.contains(name), "{name} is reserved");
        }
        assert!(super::parse_args_from(&["--no-such-switch".to_string()]).is_err());
    }

    /// The underwater environment's opt-in parts (eo-render `ocean_life::ENV_*`)
    /// parse in every mode, stay off unless asked for (the pier piles: on in the
    /// play look with `--play-round3`), and the last form wins.
    #[test]
    fn the_underwater_environment_switches_parse_and_stay_opt_in() {
        use eo_render::ocean_life::{ENV_FISH_FLIGHT, ENV_KELP_VARIETY, ENV_PIER_PILES, ENV_SWITCHES};
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(super::parse_args_from(&raw(&["--play-look"])).unwrap().look.habitat_env, 0);
        // (the blind review's round 3) the pier piles alone come with `--play-round3`
        assert_eq!(super::parse_args_from(&raw(&["--play-look", "--play-round3"])).unwrap().look.habitat_env, ENV_PIER_PILES);
        assert_eq!(super::parse_args_from(&raw(&["--play-look", "--play-round3", "--no-pier-piles"])).unwrap().look.habitat_env, 0);
        assert_eq!(super::parse_args_from(&raw(&["--underwater-habitats"])).unwrap().look.habitat_env, 0);
        for (bit, name) in ENV_SWITCHES.iter().enumerate() {
            for form in [format!("--{name}"), format!("--no-{name}")] {
                let a = super::parse_args_from(&[form.clone(), "--underwater-habitats".into()]).unwrap_or_else(|e| panic!("{form}: {e}"));
                assert_eq!(a.look.habitat_env, if form.starts_with("--no-") { 0 } else { 1 << bit }, "{form}");
                assert!(super::parse_args_from(&[form.clone(), "--play-look".into()]).is_ok(), "{form} with --play-look");
                assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.clone()]).is_ok(), "{form} with --connect");
            }
        }
        let a = super::parse_args_from(&raw(&["--play-look", "--pier-piles", "--fish-flight", "--kelp-variety", "--no-fish-flight"])).unwrap();
        assert_eq!(a.look.habitat_env, ENV_PIER_PILES | ENV_KELP_VARIETY);
        let _ = ENV_FISH_FLIGHT;
    }

    /// `--camera-feel` and `--camera-shake`, both forms, parse in every mode: the shots and
    /// benches, the play look, play (which reads them) and `--connect`.
    #[test]
    fn the_camera_feel_switches_parse_in_every_mode() {
        for form in ["--camera-feel", "--no-camera-feel", "--camera-shake", "--no-camera-shake"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::play::parse_full_for_test(&["--play".into(), form.to_string()]).is_ok(), "{form} with --play");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
    }

    /// `--no-live-data` (eo-data `tables`, read by that crate: every data table from the
    /// binary's built-in copy) parses in every mode this parser and `--connect` take.
    #[test]
    fn the_live_data_kill_switch_parses_in_every_mode() {
        let form = eo_data::tables::NO_LIVE_DATA_SWITCH.to_string();
        assert!(super::parse_args_from(&[form.clone()]).is_ok());
        assert!(super::parse_args_from(&[form.clone(), "--play-look".into()]).is_ok(), "with --play-look");
        assert!(super::parse_args_from(&["--quality".into(), "hyper".into(), form.clone()]).is_ok(), "with --quality");
        assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form]).is_ok(), "with --connect");
    }

    /// `--traced-windows` (eo-render `rt_reflect::traced_windows_from_args`, read by that crate)
    /// parses here and with `--connect` (`--play`: play.rs), and is not part of the play look
    /// or `--window-glass`.
    #[test]
    fn the_command_buffer_switch_parses_in_all_four_modes() {
        for form in eo_render::pipeline_threads::COMMAND_BUFFER_SWITCHES {
            super::parse_args_from(&[form.to_string()]).unwrap_or_else(|e| panic!("{form}: {e}"));
            crate::play::parse_full_for_test(&["--play".into(), form.to_string()]).unwrap_or_else(|e| panic!("{form} with --play: {e}"));
            crate::net::census_parse(form).unwrap_or_else(|e| panic!("{form} with --connect: {e}"));
            crate::ui::census_parse(form).unwrap_or_else(|e| panic!("{form} with --ui: {e}"));
        }
    }

    #[test]
    fn the_street_render_switches_parse_in_every_mode() {
        for &form in crate::SURFACE_OVERRIDES {
            super::parse_args_from(&[form.to_string()]).unwrap();
            crate::play::parse_full_for_test(&["--play".into(), form.to_string()]).unwrap();
            crate::net::census_parse(form).unwrap();
            crate::ui::census_parse(form).unwrap();
        }
        // (eo-render `street_render::SWITCHES`, read by that crate) the shots, `--play` and `--connect`
        // (in two halves: one chain of them all is a type too deep for the compiler)
        let first: Vec<_> = eo_render::street_render::SWITCHES.iter().chain(eo_render::street_render::ASPHALT_DETAIL_SWITCHES)
            .chain(eo_render::street_render::PAVING_FEEDBACK_SWITCHES)
            .chain(eo_render::virtual_texture::visible::SWITCHES.iter().chain(&eo_render::virtual_texture::resolved::SWITCHES))
            .chain(eo_render::rt_scene::local::SWITCHES.iter().chain(&eo_render::early_tests::SWITCHES))
            .chain(&eo_render::quiet_probe_faces::SWITCHES)
            .chain(eo_render::far_shade_by_ray::SWITCHES.iter().chain(&eo_render::rays_leave_stand_ins::SWITCHES))
            .chain(eo_render::sun_rule::FOOTPRINT_SWITCHES.iter().chain(&eo_render::sun_rule::ONE_ANSWER_SWITCHES))
            .chain(&eo_render::sun_rule::CLIPMAP_SWITCHES)
            .chain(eo_render::probe_rest::SWITCHES.iter().chain(&eo_render::rooms_reflect_rooms::SWITCHES))
            .chain(eo_render::small_tiles::SWITCHES.iter().chain(&eo_render::people_hero::station_lamps::SWITCHES))
            .chain(eo_render::people_hero::bounce_light::SWITCHES.iter().chain(&eo_render::rooms::STEADY_SWITCHES))
            .chain(eo_render::people_strands::CORE_SKIP_SWITCHES.iter().chain(&eo_render::people_strands::STACKS_SWITCHES))
            .chain(eo_render::people_strands::RECORD_EARLY_SWITCHES.iter().chain(&eo_render::people_strands::SPREAD_SWITCHES))
            // (one link for the five: each link of this chain is one more level of its type, and the compiler has a limit)
            .chain([&eo_render::room_base::SWITCHES, &eo_render::rooms_traced_light::SWITCHES, &eo_render::room_bounce_mean::SWITCHES, &eo_render::room_light_frames::SWITCHES, &eo_render::room_light_frames::STILL_SWITCHES, &eo_render::room_smooth::SWITCHES, &eo_render::room_edge_light::SWITCHES, &eo_render::room_lamp_limit::SWITCHES, &eo_render::room_lamp_body::SWITCHES, &eo_render::room_cell_blend::SWITCHES, &eo_render::room_cell_memory::SWITCHES, &eo_render::room_sun_patch::SWITCHES, &eo_render::ray_true_albedo::SWITCHES, &eo_render::room_shared_weights::SWITCHES, &eo_render::room_contact_shade::SWITCHES, &eo_render::room_air::SWITCHES, &eo_render::indoor_meter::REACH_SWITCHES, &eo_render::ray_turf::SWITCHES, &eo_render::coat_ledger::SWITCHES, &eo_render::thin_cloth::SWITCHES, &eo_render::room_window_rays::SWITCHES, &eo_render::bulb_light::SWITCHES, &eo_render::lumen_haze::SWITCHES, &eo_render::plain_stucco::SWITCHES].into_iter().flatten())
            .chain(&eo_render::city_solid::SWITCHES)
            .chain(&eo_render::city_bins::SWITCHES)
            .chain(&eo_render::city_counts::SWITCHES)
            .chain(&eo_render::city_clusters::SWITCHES)
            .chain(&eo_render::model_lods::SWITCHES)
            .chain(&eo_render::far_cars::SWITCHES)
            .chain(&eo_render::plate_blur::SWITCHES)
            .chain(&eo_render::animal_coats::SWITCHES)
            .chain(&eo_render::people_surface::SWITCHES)
            .chain(&eo_agents::alive::SWITCHES)
            .chain(&eo_agents::unique::SWITCHES)
            .chain(&eo_player::train_cab::SWITCHES)
            .chain(&eo_agents::props::UMBRELLA_HOLD_SWITCHES)
            .chain(&eo_agents::people_variety::SWITCHES)
            .chain(&eo_render::still_water::SWITCHES)
            .chain(&eo_render::bay_water::SWITCHES)
            .chain(&eo_render::water_line::SWITCHES)
            .chain(&eo_render::surf::SWITCHES)
            .chain(&eo_render::lit_rain::SWITCHES)
            .chain(&eo_render::long_reflections::SWITCHES)
            .chain(&eo_render::true_streaks::SWITCHES)
            .chain(&eo_render::rain_beads::SWITCHES)
            .chain(&eo_render::surface_wear::SWITCHES)
            .chain(eo_render::natural_sky::TWILIGHT.iter().chain(&eo_render::natural_sky::BILLOWS))
            .chain(&eo_render::natural_sky::FOG_SEA)
            .chain(&eo_render::natural_sky::DUSK_CLOUDS)
            .chain(&eo_render::edge_history::SWITCHES)
            .chain(&eo_render::lamp_air::SWITCHES)
            .chain(&eo_render::cloud_form::SWITCHES)
            .chain(eo_render::natural_sky::SKY_LEVEL.iter().chain(&eo_render::natural_sky::LAMP_WHITE))
            .chain(&eo_render::natural_sky::DUSK)
            .chain(&eo_render::natural_sky::LOW_BALANCE)
            .chain(eo_render::natural_sky::RIDER_LIGHT.iter().chain(&eo_render::natural_sky::POOL_GAPS))
            .chain(&eo_render::natural_sky::LOW_BEAM)
            .chain(&eo_render::natural_sky::LENS_SPILL)
            .chain(&eo_render::natural_sky::LAMP_OPTICS)
            .chain(&eo_render::far_wear::SWITCHES)
            .chain(&eo_render::light_list::SWITCHES)
            .chain(&eo_render::true_sources::SWITCHES)
            .chain(&eo_render::landmarks::FLOOD_SWITCHES)
            .chain(&eo_render::glass_runs::SWITCHES)
            .chain(&eo_render::city_bins::old_light::SWITCHES).collect();
        for form in first.into_iter()
            .chain(&eo_render::city_bins::surfaces::SWITCHES)
            .chain(&eo_render::hex_skip::SWITCHES)
            .chain(&eo_render::one_joint::SWITCHES)
            .chain(&eo_render::even_classes::SWITCHES)
            .chain(&eo_render::class_turns::SWITCHES)
            .chain(&eo_render::kit::SHARED_ROOM_SWITCHES)
            .chain(&eo_render::kit_weld::SWITCHES)
            .chain(&eo_render::agents::BY_KIND_SWITCHES)
            .chain(&eo_render::receivers_first::SWITCHES)
            .chain(&eo_render::agents::depth_first::SWITCHES)
            .chain(&eo_render::shadow_bounds::SWITCHES)
            .chain(&["--keep-sun-pages", "--no-keep-sun-pages"])
            .chain(&["--posed-page-cull", "--no-posed-page-cull"])
            .chain(&["--local-shadow-updates", "--no-local-shadow-updates"])
            .chain(&["--reflect-read-only", "--no-reflect-read-only"])
            .chain(&eo_render::drawn_ground::SWITCHES)
            .chain(&crate::startup::TILE_RELEASE_SWITCHES)
            .chain(&eo_render::ray_guards::SWITCHES)
            .chain(&eo_render::water::near_fine::SWITCHES)
            .chain(&eo_render::light_field::HISTORY_SWITCHES)
            .chain(&eo_render::lawn_blades::depth_first::SWITCHES)
            .chain(&eo_render::rest_order::SWITCHES)
            .chain(&eo_render::pipeline_threads::LOOP_SWITCHES)
            .chain(&eo_render::pipeline_threads::RAY_STRUCTURE_SWITCHES)
            .chain(&eo_render::settled_uniforms::SWITCHES)
            .chain(&eo_render::frame_order::SWITCHES)
            .chain(&eo_render::pipeline_threads::ARCHIVE_SWITCHES)
            .chain(&eo_render::indirect_calls::SWITCHES)
            .chain(&eo_render::shadow_merge::SWITCHES)
            .chain(&eo_render::rt_scene::refit::SWITCHES)
            .chain(&eo_render::rt_scene::moved::SWITCHES)
            .chain(&eo_render::rt_scene::lamp_table::SWITCHES)
            .chain(&eo_render::ao_chain::SWITCHES)
            .chain(&eo_render::sky::POST_MRT_SWITCHES)
            .chain(&eo_render::pipeline_threads::COMMAND_BUFFER_SWITCHES)
            .chain(&eo_render::icb_draws::SWITCHES)
            .chain(&eo_render::icb_draws::RAY_SWITCHES)
            .chain(&eo_render::icb_draws::COLOUR_SWITCHES)
        {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::play::parse_full_for_test(&["--play".into(), form.to_string()]).is_ok(), "{form} with --play");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
    }

    #[test]
    fn the_traced_windows_switch_parses_in_every_mode() {
        for form in ["--traced-windows", "--no-traced-windows", "--glass-detail", "--no-glass-detail"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--glass-rt".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
        let line = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!eo_render::rt_reflect::traced_windows_in(&line(&["--play", "--play-look", "--glass-rt", "--window-glass"])), "not in the play look");
        assert!(eo_render::rt_reflect::traced_windows_in(&line(&["--play", "--traced-windows"])));
    }

    /// `--rt-scene-match` (eo-render `rt_match`, read by that crate) parses here, with the play
    /// look and with `--connect`; it is off unless asked for (not part of the play look) and the
    /// last of its pair wins.
    #[test]
    fn the_scene_match_switch_parses_and_stays_off_unless_asked() {
        for form in eo_render::rt_match::SWITCHES {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--rt-shadows".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
        let line = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(eo_render::rt_match::last_given(&line(&["--play", "--play-look", "--rt-shadows"])), None, "not in the play look");
        assert_eq!(eo_render::rt_match::last_given(&line(&["--rt-scene-match", "--no-rt-scene-match"])), Some(false));
        assert_eq!(eo_render::rt_match::last_given(&line(&["--no-rt-scene-match", "--rt-scene-match"])), Some(true));
    }

    #[test]
    fn dynamic_lighting_is_independent_and_respects_overrides() {
        let parse = |args: &[&str]| super::parse_args_from(&args.iter().map(|&x| x.into()).collect::<Vec<_>>()).unwrap().look;
        let off = parse(&["--play-look", "--no-realtime-gi", "--dynamic-lighting", "--no-dynamic-lighting"]);
        assert!(!off.dynamic_lighting && !off.radiance_cache);
        let plain_off = parse(&["--dynamic-lighting", "--no-dynamic-lighting"]);
        assert!(!plain_off.dynamic_lighting && !plain_off.radiance_cache);
        let play_off = parse(&["--play-look", "--dynamic-lighting", "--no-dynamic-lighting"]);
        assert!(!play_off.dynamic_lighting && play_off.radiance_cache);
        assert!(!parse(&["--play-look", "--no-radiance-cache"]).radiance_cache);
        let on = parse(&["--play-look", "--dynamic-lighting"]);
        assert!(on.dynamic_lighting && on.radiance_cache && on.lighting.rt_reflect);
        assert!(on.hybrid_reflect && on.screen_gi && on.sky.ssr && on.rt_local_lights);
        assert!(!on.lighting.path_trace);
        let screen = parse(&["--play-look", "--dynamic-lighting", "--no-rt-reflect", "--no-radiance-cache"]);
        assert!(screen.screen_gi && screen.sky.ssr && !screen.lighting.rt_reflect && !screen.radiance_cache);
    }

    /// `--light-field` is off in the play look; on, it brings its traced parts and turns the
    /// ambient volume off unless that is asked for, and each part's own `--no-` still wins.
    #[test]
    fn light_field_brings_its_parts_and_drops_the_volume() {
        let parse = |args: &[&str]| super::parse_args_from(&args.iter().map(|&x| x.into()).collect::<Vec<_>>()).unwrap().look;
        let look = parse(&["--play-look"]);
        assert!(!look.light_field);
        let off = parse(&["--play-look", "--light-field", "--no-light-field"]);
        assert!(!off.light_field && off.lighting.ambient_volume == look.lighting.ambient_volume && off.occluder_light == look.occluder_light);
        let on = parse(&["--play-look", "--light-field"]);
        assert!(on.light_field && on.lighting.rt_gi && on.radiance_cache && on.dynamic_lighting && on.rt_local_lights && on.rt_refine);
        assert!(on.lighting.ambient_volume == 0 && !on.lighting.ground_bounce && !on.occluder_light && !on.lighting.path_trace);
        let kept = parse(&["--play-look", "--light-field", "--ambient-volume"]);
        assert!(kept.light_field && kept.lighting.ambient_volume > 0);
        let part = parse(&["--play-look", "--light-field", "--no-rt-refine"]);
        assert!(part.light_field && !part.rt_refine && part.lighting.rt_gi);
    }

    /// `--contact-visibility` is a switch of its own: it leaves `--rt-contact` (and with it the
    /// traced sun shadow's refinement) as asked for, and the last of its pair wins.
    #[test]
    fn contact_visibility_leaves_rt_contact_alone() {
        let parse = |args: &[&str]| super::parse_args_from(&args.iter().map(|&x| x.into()).collect::<Vec<_>>()).unwrap().look;
        assert!(parse(&["--play-look"]).rt_contact, "on in the play look");
        assert!(!parse(&["--play-look", "--no-rt-contact"]).rt_contact, "--no-rt-contact disables it");
        assert!(!parse(&["--play-look", "--no-rt-contact", "--contact-visibility"]).rt_contact);
        assert!(!parse(&["--contact-visibility"]).rt_contact, "off outside the play look");
        assert!(parse(&["--play-look", "--rt-contact", "--no-contact-visibility"]).rt_contact);
        let line = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(super::last_switch_in(&line(&["--contact-visibility"]), "contact-visibility"), Some(true));
        assert_eq!(super::last_switch_in(&line(&["--contact-visibility", "--no-contact-visibility"]), "contact-visibility"), Some(false));
        assert_eq!(super::last_switch_in(&line(&["--play-look"]), "contact-visibility"), None);
    }

    /// `--night-sky` / `--no-night-sky` (models.rs reads it as the shader feature) parse with and
    /// without the play look and with `--connect`; off unless asked, the last of the pair wins.
    #[test]
    fn the_night_sky_switch_parses_and_stays_off_unless_asked() {
        for form in ["--night-sky", "--no-night-sky"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&["--play-look".into(), form.to_string()]).is_ok(), "{form} with --play-look");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
        let line = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(super::last_switch_in(&line(&["--play-look"]), "night-sky"), None, "off unless asked");
        assert_eq!(super::last_switch_in(&line(&["--play-look", "--night-sky"]), "night-sky"), Some(true));
        assert_eq!(super::last_switch_in(&line(&["--night-sky", "--no-night-sky"]), "night-sky"), Some(false));
        assert_eq!(super::last_switch_in(&line(&["--no-night-sky", "--night-sky"]), "night-sky"), Some(true));
    }

    #[test]
    fn rt_wind_leaf_shadows_require_both_traced_passes() {
        let flags = |args: &[&str]| {
            let args = args.iter().map(|&s| s.into()).collect::<Vec<_>>();
            let look = super::parse_args_from(&args).unwrap().look;
            eo_render::look::ShaderFeatures::of(&look, false, false, false).rt_wind_leaf_shadows
        };
        let on = "--rt-wind-leaf-shadows";
        let off = "--no-rt-wind-leaf-shadows";
        let sun = "--rt-shadows";
        let leaves = "--rt-leaf-shadows";
        assert!(!flags(&["--play-look", sun, leaves]));
        assert!(!flags(&[on, leaves]));
        assert!(!flags(&[on, sun]));
        assert!(flags(&[sun, leaves, off, on]));
        assert!(!flags(&[sun, leaves, on, off]));
    }

    #[test]
    fn recovered_render_options_are_opt_in_and_last_flag_wins() {
        let parse = |line: &[&str]| super::parse_args_from(&line.iter().map(|&s| s.into()).collect::<Vec<_>>()).unwrap().look;
        let bits = |a: eo_render::look::LookOptions| [a.pane_grid, a.bounce_color, a.foliage_velocity, a.rt_leaf_shadows];
        for base in [&[][..], &["--play-look"][..]] {
            let on = ["--pane-grid", "--bounce-color", "--foliage-velocity", "--rt-leaf-shadows"];
            let off = ["--no-pane-grid", "--no-bounce-color", "--no-foliage-velocity", "--no-rt-leaf-shadows"];
            assert_eq!(bits(parse(base)), [false; 4]);
            assert_eq!(bits(parse(&[base, &off, &on].concat())), [true; 4]);
            assert_eq!(bits(parse(&[base, &on, &off].concat())), [false; 4]);
        }
    }

    #[test]
    fn stockton_side_lighting_switches_parse() {
        for form in ["--stockton-side-lighting", "--no-stockton-side-lighting", "--no-tunnel-curb-alignment"] {
            assert!(super::parse_args_from(&[form.into(), "--play-look".into()]).is_ok(), "{form}");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.into()]).is_ok(), "{form}");
        }
    }

    /// `--shop-luminance` and `--lit-windows` (the night's windows; eo-render `LookOptions`):
    /// off unless asked, the play look included; asked, kept under the play look whichever comes
    /// first; the last of a switch and its `--no-` wins; both forms parse with `--connect`.
    #[test]
    fn the_night_window_switches_parse_and_stay_off_unless_asked() {
        let _table = eo_ui::light_switches::TableGuard::all_off(); // (the table's tiers: quality.rs `light_switch_tests`)
        let parse = |args: &[&str]| super::parse_args_from(&args.iter().map(|&x| x.into()).collect::<Vec<_>>()).unwrap().look;
        let (plain, play) = (parse(&[]), parse(&["--play-look"]));
        assert!(!plain.shop_luminance && !plain.lit_windows, "off unless asked");
        assert!(!play.shop_luminance && !play.lit_windows, "not in the play look");
        let first = parse(&["--shop-luminance", "--lit-windows", "--play-look"]);
        let last = parse(&["--play-look", "--shop-luminance", "--lit-windows"]);
        assert!(first.shop_luminance && first.lit_windows && last.shop_luminance && last.lit_windows, "asked: kept under the play look");
        let one = parse(&["--play-look", "--lit-windows"]);
        assert!(one.lit_windows && !one.shop_luminance, "each its own switch");
        let off = parse(&["--play-look", "--shop-luminance", "--lit-windows", "--no-shop-luminance", "--no-lit-windows"]);
        assert!(!off.shop_luminance && !off.lit_windows, "the last of a switch and its --no- wins");
        assert!(parse(&["--no-lit-windows", "--lit-windows"]).lit_windows);
        for form in ["--shop-luminance", "--no-shop-luminance", "--lit-windows", "--no-lit-windows"] {
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.into()]).is_ok(), "{form} with --connect");
        }
    }

    #[test]
    fn physical_materials_defaults_and_overrides_reach_every_viewer() {
        use eo_render::look::ShaderFeatures;
        let modes: &[&[&str]] = &[&[], &["--play-look"], &["--play"], &["--connect", "local"]];
        let cases: &[(&[&str], (bool, bool, bool, bool))] = &[
            (&[], (true, true, true, true)),
            (&["--no-physical-materials"], (false, false, false, false)),
            (&["--no-physical-materials", "--stable-reflections", "--surface-lighting"], (false, true, false, false)),
            (&["--no-physical-materials", "--physical-materials", "--no-surface-lighting"], (true, false, true, true)),
            (&["--stable-reflections", "--no-stable-reflections"], (true, true, false, true)),
            (&["--no-stable-reflections", "--stable-reflections"], (true, true, true, true)),
            (&["--brushed-metal", "--no-brushed-metal"], (true, true, true, false)),
            (&["--no-brushed-metal", "--brushed-metal"], (true, true, true, true)),
            (&["--no-physical-materials", "--brushed-metal"], (false, false, false, false)),
        ];
        for &mode in modes {
            for &(flags, expected) in cases {
                let raw: Vec<String> = mode.iter().chain(flags).map(|s| s.to_string()).collect();
                let args = match mode.first() {
                    Some(&"--play") => crate::play::parse_play_for_test(&raw),
                    Some(&"--connect") => crate::net::parse_args_for_test(&raw),
                    _ => super::parse_args_from(&raw),
                }.unwrap_or_else(|e| panic!("{raw:?}: {e:#}"));
                let f = ShaderFeatures::of(&args.look, false, false, false);
                assert_eq!((f.physical_materials, f.surface_lighting, f.stable_reflections, f.brushed_metal), expected, "{raw:?}");
            }
        }
    }

    #[test]
    fn surface_lighting_and_water_reprojection_switches_parse() {
        let normal = super::parse_args_from(&["--play-look".into()]).unwrap();
        let sky = normal.look.lighting;
        eprintln!("play look: ambient volume {}, ground bounce {}, occluder light {}, interior volumes {}, leaf pbr {}, lawn pattern {}, sward {}, GI {}, PT {}",
            sky.ambient_volume, sky.ground_bounce, normal.look.occluder_light, normal.look.interior_volumes,
            normal.props2.leaf_pbr, normal.look.nature & eo_render::look::NATURE_LAWN_PATTERN != 0, normal.look.turf_sward, sky.rt_gi, sky.path_trace);
        assert!(sky.rt_gi && !sky.path_trace);
        assert!(!super::parse_args_from(&["--play-look".into(), "--no-realtime-gi".into()]).unwrap().look.lighting.rt_gi);
        for form in ["--rt-interior-emitters", "--no-rt-interior-emitters"] {
            crate::ui::census_parse(form).unwrap();
            assert!(crate::play::parse_play_for_test(&["--play".into(), form.into()]).is_ok());
        }
        for form in ["--source-lighting", "--no-source-lighting", "--rt-interior-emitters", "--no-rt-interior-emitters", "--lamp-ownership", "--no-lamp-ownership", "--far-lamp-photometry", "--no-far-lamp-photometry", "--pool-return", "--no-pool-return", "--cluster-fit", "--no-cluster-fit", "--true-lamp-colour", "--no-true-lamp-colour","--visible-bounce", "--no-visible-bounce", "--sky-transport", "--no-sky-transport", "--shadow-grain", "--no-shadow-grain", "--gi-visibility", "--no-gi-visibility", "--contact-visibility", "--no-contact-visibility", "--night-sky", "--no-night-sky", "--cache-precision", "--no-cache-precision", "--cache-visibility", "--no-cache-visibility", "--stable-shadows", "--no-stable-shadows", "--daylight-highlights", "--no-daylight-highlights", "--shade-tone", "--no-shade-tone", "--continuous-surfaces", "--no-continuous-surfaces", "--coit-openings", "--no-coit-openings", "--civic-entrance", "--no-civic-entrance", "--dome-cladding", "--no-dome-cladding", "--tunnel-portal-exposure", "--no-tunnel-portal-exposure", "--physical-portal-sky", "--no-physical-portal-sky", "--no-tunnel-portal-sky", "--tunnel-portal-sky", "--tunnel-lamps", "--no-tunnel-lamps", "--light-samples", "--no-light-samples", "--enclosed-light", "--no-enclosed-light", "--physical-materials", "--no-physical-materials", "--surface-lighting", "--no-surface-lighting", "--water-reprojection", "--no-water-reprojection"] {
            assert!(super::parse_args_from(&[form.into()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.into(), "--play-look".into(), "--path-trace".into()]).is_ok(), "{form} with tracing");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.into()]).is_ok(), "{form} with --connect");
        }
    }

    /// `--glass-reproject` / `--no-glass-reproject` (eo-render `rt_reflect::glass_reproject_from_args`,
    /// read by that crate) parse here, with `--connect` and with `--play` (play.rs); off unless asked for.
    #[test]
    fn the_glass_reproject_switch_parses_in_every_mode() {
        for form in ["--glass-reproject", "--no-glass-reproject", "--adaptive-glass", "--no-adaptive-glass"] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into(), "--glass-rt".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
        }
        let line = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!eo_render::rt_reflect::glass_reproject_in(&line(&["--play", "--play-look"])), "off in the play look");
        assert!(eo_render::rt_reflect::glass_reproject_in(&line(&["--play", "--glass-reproject"])));
        assert!(!eo_render::rt_reflect::glass_reproject_in(&line(&["--play", "--no-glass-reproject"])));
    }

    #[test]
    fn light_transport_switches_parse_in_each_viewer() {
        for name in eo_render::transport::FEATURES.into_iter().chain(["light-transport", "transport-fast"]) {
            for flag in [format!("--{name}"), format!("--no-{name}")] {
                super::parse_args_from(&["--play-look".into(), flag.clone()]).unwrap();
                crate::play::parse_full_for_test(&["--play".into(), flag.clone()]).unwrap();
                crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), flag]).unwrap();
            }
        }
    }

    #[test]
    fn the_russian_hill_detail_switches_parse_in_every_mode() {
        for form in [eo_landmarks::russian_hill_detail::SWITCH, eo_landmarks::russian_hill_detail::CACHE_SWITCH] {
            assert!(super::parse_args_from(&[form.to_string()]).is_ok(), "{form}");
            assert!(super::parse_args_from(&[form.to_string(), "--play-look".into()]).is_ok(), "{form} with --play-look");
            assert!(crate::play::parse_full_for_test(&[form.to_string()]).is_ok(), "{form} with --play");
            assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), form.to_string()]).is_ok(), "{form} with --connect");
            assert!(crate::ui::parse_args(&[form.to_string()]).is_ok(), "{form} with --ui");
        }
    }

    /// `--no-city-classes` and `--no-city-glass` (eo-render `CityClasses`, `CityGlass`,
    /// read by that crate) parse.
    #[test]
    fn the_city_classes_switch_parses() {
        assert_eq!(eo_render::CityClasses::SWITCH, "--no-city-classes");
        assert!(super::parse_args_from(&[eo_render::CityClasses::SWITCH.to_string()]).is_ok());
        assert_eq!(eo_render::CityGlass::SWITCH, "--no-city-glass");
        assert!(super::parse_args_from(&[eo_render::CityGlass::SWITCH.to_string()]).is_ok());
    }

    /// `--no-volume-classes` (eo-render `VolumeClasses`, read by that crate) parses.
    #[test]
    fn the_volume_classes_switch_parses() {
        assert_eq!(eo_render::VolumeClasses::SWITCH, "--no-volume-classes");
        assert!(super::parse_args_from(&[eo_render::VolumeClasses::SWITCH.to_string()]).is_ok());
    }

    /// `--no-ferry-photo-frontage` (eo-landmarks `features::ferry_photo_frontage`) parses and
    /// turns the Ferry Building's photo-fitted tints and flush forecourt joint off.
    #[test]
    fn the_ferry_photo_frontage_switch_parses() {
        assert_eq!(eo_landmarks::features::FERRY_PHOTO_FRONTAGE_SWITCH, "--no-ferry-photo-frontage");
        assert!(super::parse_args_from(&[eo_landmarks::features::FERRY_PHOTO_FRONTAGE_SWITCH.to_string()]).is_ok());
        assert!(!eo_landmarks::features::ferry_photo_frontage());
        eo_landmarks::features::set_ferry_photo_frontage(true);
    }

    /// `--no-street-world-cache` (streets.rs `WorldCache`, eo-street `world_cache`) parses
    /// here and with `--connect`, and only asks for the street world to be built again.
    #[test]
    fn the_street_world_cache_switch_parses() {
        let a = super::parse_args_from(&["--no-street-world-cache".to_string()]).unwrap();
        assert!(a.no_street_world_cache && !a.no_cache);
        assert!(super::cache_dir(&a).is_some(), "the entry is still written");
        assert!(!super::parse_args_from(&[]).unwrap().no_street_world_cache, "read from the cache by default");
        assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), "--no-street-world-cache".into()]).is_ok());
    }

    /// `--no-structures-cache` (structures.rs `cache_use`, eo-structures `cache`) parses here, with
    /// `--connect`, in the play launcher and the menu's, and only asks for the structures to be solved again.
    #[test]
    fn the_structures_cache_switch_parses() {
        let a = super::parse_args_from(&["--no-structures-cache".to_string()]).unwrap();
        assert!(a.no_structures_cache && !a.no_cache);
        let (on, off) = (crate::structures::cache_use(&super::parse_args_from(&[]).unwrap()), crate::structures::cache_use(&a));
        assert!(on.read && !off.read && off.dir.is_some() && off.dir == on.dir, "the entry is still written");
        assert!(crate::structures::cache_use(&super::parse_args_from(&["--no-cache".to_string()]).unwrap()).dir.is_none());
        assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), "--no-structures-cache".into()]).is_ok());
        assert!(eo_structures::cache::NOT_IN_KEY.contains(&"--no-structures-cache"), "the switch does not move the key");
    }

    /// `--no-lawn-blades-cache` (`lawn_cache_use`, eo-render `lawn_blades::cache`) parses here,
    /// with `--connect`, in the play launcher and the menu's, and only asks for the lawn to be built again.
    #[test]
    fn the_lawn_blades_cache_switch_parses() {
        let a = super::parse_args_from(&["--no-lawn-blades-cache".to_string()]).unwrap();
        assert!(a.no_lawn_blades_cache && !a.no_cache && !a.no_structures_cache);
        let (on, off) = (super::lawn_cache_use(&super::parse_args_from(&[]).unwrap()), super::lawn_cache_use(&a));
        assert!(on.read && !off.read && off.dir.is_some() && off.dir == on.dir, "the entry is still written");
        assert!(super::lawn_cache_use(&super::parse_args_from(&["--no-cache".to_string()]).unwrap()).dir.is_none());
        assert!(crate::net::parse_connect_for_test(&["--connect".into(), "local".into(), "--no-lawn-blades-cache".into()]).is_ok());
    }

    /// `--no-plaza-surveys` (eo-landmarks `features::plaza_surveys`) parses and turns the records off.
    #[test]
    fn the_plaza_surveys_switch_parses() {
        assert_eq!(eo_landmarks::features::PLAZA_SURVEYS_SWITCH, "--no-plaza-surveys");
        assert!(super::parse_args_from(&[eo_landmarks::features::PLAZA_SURVEYS_SWITCH.to_string()]).is_ok());
        assert!(!eo_landmarks::features::plaza_surveys());
        eo_landmarks::features::set_plaza_surveys(true);
    }

    /// `--no-shop-light-cache` parses: the shop lights placed afresh, the cache's folder still the run's.
    #[test]
    fn the_shop_light_cache_switch_parses() {
        let on = super::parse_args_from(&[]).unwrap();
        assert!(on.shop_light_cache);
        let off = super::parse_args_from(&["--no-shop-light-cache".to_string()]).unwrap();
        assert!(!off.shop_light_cache);
        assert_eq!(crate::models::shop_light_cache(&off).dir, crate::models::shop_light_cache(&on).dir);
        assert!(!crate::models::shop_light_cache(&off).read && crate::models::shop_light_cache(&on).read);
        assert_eq!(crate::models::shop_light_cache(&super::parse_args_from(&["--no-cache".to_string()]).unwrap()).dir, None);
    }

    /// `--no-motion-bounds` (eo-render `counted::MotionBounds`, read by that crate) parses.
    #[test]
    fn the_motion_bounds_switch_parses() {
        assert_eq!(eo_render::counted::MotionBounds::SWITCH, "--no-motion-bounds");
        assert!(super::parse_args_from(&[eo_render::counted::MotionBounds::SWITCH.to_string()]).is_ok());
    }

    /// `--no-underground-cull` (eo-render `sky::UndergroundCull`, read by that crate) parses.
    #[test]
    fn the_underground_cull_switch_parses() {
        assert_eq!(eo_render::sky::UndergroundCull::SWITCH, "--no-underground-cull");
        assert!(super::parse_args_from(&[eo_render::sky::UndergroundCull::SWITCH.to_string()]).is_ok());
    }

    /// `--no-park-far-dedupe` (props/lidar_trees.rs, read there) parses, alone and with the play look.
    #[test]
    fn the_park_far_dedupe_switch_parses() {
        let name = crate::props::lidar_trees::PARK_FAR_DEDUPE_SWITCH;
        assert_eq!(name, "--no-park-far-dedupe");
        assert!(super::parse_args_from(&[name.to_string()]).is_ok());
        assert!(super::parse_args_from(&[name.to_string(), "--play-look".into()]).is_ok(), "with the play look");
    }

    /// The underwater light-and-effects switches (eo-render `water::UNDERWATER_FX_SWITCHES`,
    /// read by that crate) parse, alone and with the play look.
    #[test]
    fn the_underwater_effect_switches_parse() {
        for name in eo_render::water::UNDERWATER_FX_SWITCHES {
            assert!(name.starts_with("--no-"), "{name}");
            assert!(super::parse_args_from(&[name.to_string()]).is_ok(), "{name}");
            assert!(super::parse_args_from(&[name.to_string(), "--play-look".into()]).is_ok(), "{name} with the play look");
        }
        for name in eo_render::water::UNDERWATER_FX_OPT_IN {
            assert!(super::parse_args_from(&[name.to_string(), "--play-look".into()]).is_ok(), "{name} with the play look");
        }
    }

    /// `--no-probe-face-counts` (eo-render `probe::ProbeFaceCounts`, read by that crate) parses.
    #[test]
    fn the_probe_face_counts_switch_parses() {
        assert_eq!(eo_render::probe::ProbeFaceCounts::SWITCH, "--no-probe-face-counts");
        assert!(super::parse_args_from(&[eo_render::probe::ProbeFaceCounts::SWITCH.to_string()]).is_ok());
    }

    /// `--no-cut-window` (eo-render `counted::CutWindow`, read by that crate) parses.
    #[test]
    fn the_cut_window_switch_parses() {
        assert_eq!(eo_render::counted::CutWindow::SWITCH, "--no-cut-window");
        assert!(super::parse_args_from(&[eo_render::counted::CutWindow::SWITCH.to_string()]).is_ok());
    }

    /// `--no-turn-memory` (eo-render `counted::TurnMemory`, read by that crate) parses.
    #[test]
    fn the_turn_memory_switch_parses() {
        assert_eq!(eo_render::counted::TurnMemory::SWITCH, "--no-turn-memory");
        assert!(super::parse_args_from(&[eo_render::counted::TurnMemory::SWITCH.to_string()]).is_ok());
    }

    /// `--no-recovery-cascades` (eo-render `look::RecoveryCascades`, read by that crate) parses.
    #[test]
    fn the_recovery_cascades_switch_parses() {
        assert_eq!(eo_render::look::RecoveryCascades::SWITCH, "--no-recovery-cascades");
        assert!(super::parse_args_from(&[eo_render::look::RecoveryCascades::SWITCH.to_string()]).is_ok());
    }

    /// `--no-overflow-window` (eo-render `counted::OverflowWindow`, read by that crate) parses.
    #[test]
    fn the_overflow_window_switch_parses() {
        assert_eq!(eo_render::counted::OverflowWindow::SWITCH, "--no-overflow-window");
        assert!(super::parse_args_from(&[eo_render::counted::OverflowWindow::SWITCH.to_string()]).is_ok());
    }

    /// `--no-vm-blocks` (eo-render `alloc::VmBlocks`, read by that crate) parses.
    #[test]
    fn the_vm_blocks_switch_parses() {
        assert_eq!(eo_render::alloc::VmBlocks::SWITCH, "--no-vm-blocks");
        assert!(super::parse_args_from(&[eo_render::alloc::VmBlocks::SWITCH.to_string()]).is_ok());
    }

    /// The bounded draws are opt-in, and `--no-bounded-draws` wins wherever it stands.
    #[test]
    fn bounded_draws_are_opt_in_and_the_off_switch_wins() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert!(!args(&[]).bounded_draws);
        assert!(args(&["--bounded-draws"]).bounded_draws);
        assert!(!args(&["--no-bounded-draws", "--bounded-draws"]).bounded_draws);
        assert!(!args(&["--bounded-draws", "--no-bounded-draws"]).bounded_draws);
    }

    #[test]
    fn virtual_shadow_maps_are_explicit_even_in_the_play_look() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert!(!args(&[]).look.virtual_shadow_maps);
        assert!(!args(&["--play-look"]).look.virtual_shadow_maps);
        assert!(args(&["--play-look", "--virtual-shadow-maps"]).look.virtual_shadow_maps);
        assert!(!args(&["--virtual-shadow-maps", "--no-virtual-shadow-maps"]).look.virtual_shadow_maps);
        let active = |line: &[&str]| eo_render::look::ShaderFeatures::of(&args(line).look, false, false, false).vsm_compact_receivers;
        assert!(!active(&["--play-look", "--virtual-shadow-maps"]));
        assert!(!active(&["--play-look", "--vsm-compact-receivers"]));
        assert!(active(&["--virtual-shadow-maps", "--vsm-compact-receivers"]));
        assert!(!active(&["--virtual-shadow-maps", "--vsm-compact-receivers", "--no-vsm-compact-receivers"]));
    }

    #[test]
    fn stable_car_shadows_defaults_on_and_kill_switch_restores_off() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert!(args(&[]).look.stable_car_shadows);
        assert!(!args(&["--no-stable-car-shadows"]).look.stable_car_shadows);
        assert!(args(&["--no-stable-car-shadows", "--stable-car-shadows"]).look.stable_car_shadows);
        assert!(!args(&["--stable-car-shadows", "--no-stable-car-shadows"]).look.stable_car_shadows);
    }

    #[test]
    fn liquid_physics_defaults_on_and_kill_switch_restores_off() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert!(args(&[]).look.liquid_physics);
        assert!(!args(&["--no-liquid-physics"]).look.liquid_physics);
        assert!(args(&["--no-liquid-physics", "--liquid-physics"]).look.liquid_physics);
        assert!(!args(&["--liquid-physics", "--no-liquid-physics"]).look.liquid_physics);
    }

    #[test]
    fn liquid_micro_and_citywide_lakes_default_on_with_kill_switches() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert!(args(&[]).look.liquid_micro);
        assert!(!args(&["--no-liquid-micro"]).look.liquid_micro);
        assert!(args(&["--no-liquid-micro", "--liquid-micro"]).look.liquid_micro);
        assert!(args(&[]).citywide_lakes);
        assert!(!args(&["--no-citywide-lakes"]).citywide_lakes);
        assert!(args(&["--no-citywide-lakes", "--citywide-lakes"]).citywide_lakes);
    }

    #[test]
    fn anamorphic_is_opt_in_at_every_quality_tier() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["low", "medium", "high", "hyper"] {
            let base = args(&["--quality", tier]).look;
            let on = args(&["--anamorphic", "--quality", tier]).look;
            assert!(!base.anamorphic && on.anamorphic);
            assert_eq!(on.sky.cine_camera, base.sky.cine_camera);
            assert_eq!(on.sky.cam_bits, base.sky.cam_bits);
            let off = args(&["--quality", tier, "--anamorphic", "--no-anamorphic"]).look;
            assert_eq!(format!("{off:?}"), format!("{base:?}"));
        }
    }

    #[test]
    fn cinematic_reflections_are_independent_of_the_tier_and_lens() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["low", "medium", "high", "hyper"] {
            let base = args(&["--quality", tier]).look;
            let on = args(&["--cinematic-reflections", "--quality", tier]).look;
            assert!(!base.cinematic_reflections && on.cinematic_reflections);
            assert!(!on.anamorphic);
            let off = args(&["--quality", tier, "--cinematic-reflections", "--no-cinematic-reflections"]).look;
            assert_eq!(format!("{off:?}"), format!("{base:?}"));
        }
    }

    #[test]
    fn water_profiles_are_independent_of_tier_and_reversible() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["medium", "hyper"] {
            let base = args(&["--quality", tier]);
            assert!(!base.look.water_profiles);
            let on = args(&["--quality", tier, "--no-water-profiles", "--water-profiles"]);
            assert!(on.look.water_profiles);
            let off = args(&["--quality", tier, "--water-profiles", "--no-water-profiles"]);
            assert!(!off.look.water_profiles);
            assert_eq!(base.look.water_features, off.look.water_features);
            assert_eq!(base.park_lake_optics, off.park_lake_optics);
        }
    }

    #[test]
    fn clear_water_is_independent_of_tier_and_reversible() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["medium", "hyper"] {
            let base = args(&["--quality", tier]);
            assert!(!base.look.clear_water);
            let on = args(&["--quality", tier, "--no-clear-water", "--clear-water"]);
            assert!(on.look.clear_water);
            let off = args(&["--quality", tier, "--clear-water", "--no-clear-water"]);
            assert!(!off.look.clear_water);
            assert_eq!(base.look.water_features, off.look.water_features);
            assert_eq!(base.park_lake_optics, off.park_lake_optics);
        }
    }

    #[test]
    fn water_waves_are_independent_of_tier_and_reversible() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["medium", "hyper"] {
            let base = args(&["--quality", tier]);
            assert!(!base.look.water_waves);
            let on = args(&["--quality", tier, "--no-water-waves", "--water-waves"]);
            assert!(on.look.water_waves);
            let off = args(&["--quality", tier, "--water-waves", "--no-water-waves"]);
            assert!(!off.look.water_waves);
            assert_eq!(base.look.water_features, off.look.water_features);
            assert_eq!(base.park_lake_optics, off.park_lake_optics);
        }
    }

    #[test]
    fn wave_optics_are_independent_of_tier_and_reversible() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["medium", "hyper"] {
            let base = args(&["--quality", tier]);
            assert!(!base.look.wave_optics);
            let on = args(&["--quality", tier, "--no-wave-optics", "--wave-optics"]);
            assert!(on.look.wave_optics);
            let off = args(&["--quality", tier, "--wave-optics", "--no-wave-optics"]);
            assert!(!off.look.wave_optics);
            assert_eq!(base.look.water_features, off.look.water_features);
            assert_eq!(base.park_lake_optics, off.park_lake_optics);
        }
    }

    #[test]
    fn wave_optics_lake_gusts_switch_is_reversible() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        for tier in ["low", "medium", "high", "hyper"] {
            let alone = args(&["--quality", tier, "--lake-gusts"]);
            assert!(!alone.look.wave_optics && !alone.look.water_waves);
            let base = args(&["--quality", tier, "--wave-optics", "--water-waves"]);
            let off = args(&["--quality", tier, "--wave-optics", "--water-waves", "--lake-gusts", "--no-lake-gusts"]);
            let on = args(&["--quality", tier, "--wave-optics", "--water-waves", "--no-lake-gusts", "--lake-gusts"]);
            assert!(base.look.lake_gusts && on.look.lake_gusts && !off.look.lake_gusts);
            assert!(off.look.wave_optics && off.look.water_waves);
            assert_eq!(base.look.water_features, off.look.water_features);
            assert_eq!(base.park_lake_optics, off.park_lake_optics);
        }
    }

    #[test]
    fn wave_optics_whitecap_switch_only_affects_crest_shading() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        let bit = eo_render::water::FEAT_FOAM_LIT;
        for tier in ["low", "medium", "high", "hyper"] {
            let base = args(&["--quality", tier]).look.water_features;
            let off = args(&["--quality", tier, "--wave-optics", "--water-foam-lit", "--no-water-foam-lit"]);
            let on = args(&["--quality", tier, "--wave-optics", "--no-water-foam-lit", "--water-foam-lit"]);
            assert_eq!(off.look.water_features, base & !bit);
            assert_eq!(on.look.water_features, base | bit);
            assert!(off.look.wave_optics && on.look.wave_optics);
        }
    }

    #[test]
    fn water_ppr_toggles_only_projected_reflections_in_each_launcher() {
        use eo_render::water::FEAT_PPR;
        let modes: &[&[&str]] = &[
            &[], &["--play-look"], &["--play"], &["--connect", "local"], &["--ui"],
        ];
        for &mode in modes {
            for tier in ["low", "medium", "high", "hyper"] {
                let parse = |options: &[&str]| {
                    let raw: Vec<String> = mode.iter().copied()
                        .chain(["--quality", tier])
                        .chain(options.iter().copied())
                        .map(str::to_owned)
                        .collect();
                    let args = match mode.first().copied() {
                        Some("--connect") => crate::net::parse_args_for_test(&raw),
                        Some("--play") => crate::play::parse_play_for_test(&raw),
                        Some("--ui") => crate::ui::parse_args(&raw),
                        _ => super::parse_args_from(&raw),
                    }.unwrap_or_else(|e| panic!("{raw:?}: {e}"));
                    args.look.water_features
                };
                let base = parse(&[]);
                assert_ne!(base & FEAT_PPR, 0, "{mode:?} {tier}");
                assert_eq!(parse(&["--water-ppr"]), base);
                assert_eq!(parse(&["--no-water-ppr"]), base & !FEAT_PPR);
                assert_eq!(parse(&["--water-ppr", "--no-water-ppr"]), base & !FEAT_PPR);
                assert_eq!(parse(&["--no-water-ppr", "--water-ppr"]), base);
                let other = parse(&["--no-aerial-ocean"]);
                assert_eq!(parse(&["--no-water-ppr", "--no-aerial-ocean"]), other & !FEAT_PPR);
            }
        }
        let capture = |flags: &[&str]| {
            let raw = flags.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            super::parse_args_from(&raw).unwrap().look.water_features
        };
        let full = capture(&["--water-gi"]);
        assert_eq!(capture(&["--water-gi", "--no-water-ppr-blur"]), full);
        assert_eq!(capture(&["--water-gi", "--no-water-ppr"]), full & !FEAT_PPR);
    }

    #[test]
    fn water_gi_is_opt_in_and_only_changes_the_requested_receiver() {
        use eo_render::water::FEAT_WATER_GI;
        crate::ui::census_parse("--water-gi").unwrap();
        crate::ui::census_parse("--no-water-gi").unwrap();
        let profiles: &[&[&str]] = &[&[], &["--play-look", "--quality", "high", "--water-bubbles"]];
        for profile in profiles {
            let parse = |switches: &[&str]| {
                let mut raw: Vec<_> = profile.iter().chain(switches).map(|s| s.to_string()).collect();
                let capture = super::parse_args_from(&raw).unwrap();
                raw.insert(0, "--play".into());
                let play = crate::play::parse_play_for_test(&raw).unwrap();
                [capture.look.water_features, play.look.water_features]
            };
            let base = parse(&[]);
            assert!(base.iter().all(|bits| bits & FEAT_WATER_GI == 0));
            assert_eq!(parse(&["--water-gi", "--no-water-gi"]), base);
            assert_eq!(parse(&["--no-water-gi", "--water-gi"]), base.map(|bits| bits | FEAT_WATER_GI));
        }
    }

    #[test]
    fn bubble_preview_in_play_and_captures_is_opt_in() {
        crate::ui::census_parse("--water-bubbles").unwrap();
        crate::ui::census_parse("--no-water-bubbles").unwrap();
        for (switches, expected) in [
            (vec![], false),
            (vec!["--water-bubbles"], true),
            (vec!["--water-bubbles", "--no-water-bubbles"], false),
        ] {
            let mut raw = switches.into_iter().map(str::to_owned).collect::<Vec<_>>();
            let capture = super::parse_args_from(&raw).unwrap();
            raw.insert(0, "--play".into());
            let play = crate::play::parse_play_for_test(&raw).unwrap();
            for args in [capture, play] {
                assert_eq!(args.look.water_features & eo_render::water::FEAT_BUBBLES != 0, expected);
            }
        }
    }

    #[test]
    fn aerial_ocean_defaults_on_and_kill_switch_restores_off() {
        let args = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        let bit = eo_render::water::FEAT_AERIAL_OCEAN;
        assert_ne!(args(&[]).look.water_features & bit, 0);
        assert_eq!(args(&["--no-aerial-ocean"]).look.water_features & bit, 0);
        assert_ne!(args(&["--no-aerial-ocean", "--aerial-ocean"]).look.water_features & bit, 0);
        assert_eq!(args(&["--aerial-ocean", "--no-aerial-ocean"]).look.water_features & bit, 0);
    }

    /// All 26 canonical feature groups parse in both `--<group>` and `--no-<group>` forms and expand cleanly.
    #[test]
    fn all_26_canonical_feature_groups_parse_and_expand() {
        let parse = |line: &[&str]| super::parse_args_from(&line.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        const CANONICAL_GROUPS: &[&str] = &[
            "soft-shadows", "screen-gi", "volumetric-clouds", "weather-fx", "wet-surfaces",
            "night-photometry", "phys-sky", "structures", "tunnels", "bridge-detail",
            "aaa-buildings", "street-pbr", "street-survey", "signals", "beaver-house",
            "foliage-light", "street-trees", "yard-detail", "water-detail", "underwater-habitats",
            "landmark-access", "crowd", "car-finish", "cine-camera",
            "rt-gi", "rt-reflect", "path-trace", "far-facades", "tree-crowns", "car-lamps", "car-wet",
        ];
        for g in CANONICAL_GROUPS {
            let on = format!("--{g}");
            let off = format!("--no-{g}");
            super::parse_args_from(&[on.clone()]).unwrap_or_else(|e| panic!("{on} failed: {e}"));
            super::parse_args_from(&[off.clone()]).unwrap_or_else(|e| panic!("{off} failed: {e}"));
        }
        // Check expansion of key consolidated groups
        let a = parse(&["--quality", "high", "--screen-gi", "--wet-surfaces", "--night-photometry", "--foliage-light", "--underwater-habitats", "--car-finish", "--cine-camera", "--street-trees", "--water-detail", "--beaver-house", "photo"]);
        assert!(a.look.screen_gi && a.look.dome_env && a.look.ao_albedo && a.look.sun_bounce && a.look.occluder_light);
        assert!(a.look.sky.wet_surfaces && a.look.sky.wet_relief && a.look.sky.screen_reflect && a.look.sky.lamp_streaks);
        assert!(a.look.sky.night_photometry && a.look.sky.lamp_bounce && a.look.sky.urban_sky && a.look.sky.luminaires && a.props2.luminaires);
        assert_eq!(a.look.nature, eo_render::look::NATURE_ALL);
        assert!(a.underwater_habitats && a.look.ocean_life && a.look.ocean_reef && a.look.coastal_habitat && a.cove_detail && a.look.water_optics && a.look.dive_exposure);
        assert_eq!((a.look.car_materials, a.look.car_contact, a.look.car_reflections, a.look.car_finish), (1, 1, 1, 1));
        assert!(a.look.sky.cine_camera && a.look.sky.cam_bits == eo_render::cine_post::CAM_BITS_ALL);
        assert!(a.props2.tree_keep && a.props2.tree_sizes && a.props2.tree_species && a.props2.tree_basins);
        assert_ne!(a.look.water_features & eo_render::water::FEAT_WIND, 0);
        assert_eq!(a.look.water_parts_off, 0);
        assert!(a.beaver_house && a.house_photo);
        // Check kill switches turn expanded subsystems off
        let b = parse(&["--quality", "high", "--no-water-detail", "--no-street-trees", "--no-phys-sky", "--no-signals", "--no-landmark-access"]);
        assert_eq!(b.look.water_features & eo_render::water::FEAT_WIND, 0);
        assert_ne!(b.look.water_parts_off & eo_water::switches::LEAN, 0);
        assert!(!b.props2.tree_keep && !b.props2.tree_sizes && !b.props2.tree_species && !b.props2.tree_basins);
        assert!(!b.look.sky.phys_sky && !b.look.sky.ap_lut && !b.look.sky.atmosphere && !b.look.sky.sky_vis);
        assert!(!b.props2.signal_light && !b.props2.signal_models && !b.props2.signal_poles);
        assert!(!b.landmark_access);
    }

    /// `--golden-gate-park-all` turns on Golden Gate Park and all 26 companion `--park-*` layers
    /// in one switch, honours any later `--no-park-*` / `--no-golden-gate-park*` overrides and
    /// triggers the 1:1 park scale default. Plain runs leave the park off; the play look draws it
    /// (owner, 2026-12-08: a place in the map, not a look under review).
    #[test]
    fn golden_gate_park_all_expands_respects_overrides_and_keeps_defaults_unchanged() {
        let raw = |line: &[&str]| line.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let parse = |line: &[&str]| super::parse_args_from(&raw(line)).unwrap();

        // Plain runs and tiers stay off (all 28 park switches); the play look turns all 28 on.
        for line in [&[][..], &["--quality", "hyper"][..]] {
            let a = parse(line);
            assert!(!a.capture_park, "{line:?}");
            assert!(a.park_layer_flags().iter().all(|(_, on)| !*on), "park layers stay off for {line:?}");
            assert!(!super::golden_gate_park_scale_default(&raw(line)), "{line:?}");
        }
        for line in [&["--play-look"][..], &["--play-look", "--quality", "hyper"][..]] {
            let a = parse(line);
            assert!(!a.capture_park, "{line:?}");
            assert!(a.park_layer_flags().iter().all(|(_, on)| *on), "the play look draws the park for {line:?}");
        }
        let off = parse(&["--play-look", "--no-golden-gate-park-all"]);
        assert!(off.park_layer_flags().iter().all(|(_, on)| !*on));

        // Umbrella switch enables all 27 flags without touching capture/bench mode or play-look fields.
        let all = parse(&["--golden-gate-park-all"]);
        assert!(!all.capture_park && !all.bench);
        assert!(all.park_layer_flags().iter().all(|(_, on)| *on));

        let play_look = parse(&["--play-look"]);
        let play_look_all = parse(&["--play-look", "--golden-gate-park-all"]);
        assert!(play_look_all.park_layer_flags().iter().all(|(_, on)| *on));
        assert_eq!(format!("{:?}", play_look_all.look), format!("{:?}", play_look.look));
        assert_eq!(format!("{:?}", play_look_all.props2), format!("{:?}", play_look.props2));
        assert_eq!(play_look_all.play_globals, play_look.play_globals);

        // Every individual `--no-*` kill switch overrides only its own field after `--golden-gate-park-all`.
        for (i, (off_flag, _)) in all.park_layer_flags().iter().enumerate() {
            let overridden = parse(&["--golden-gate-park-all", off_flag]);
            for (j, (name, on)) in overridden.park_layer_flags().iter().enumerate() {
                assert_eq!(*on, i != j, "after --golden-gate-park-all {off_flag}, expected {name} = {}", i != j);
            }
        }

        // Last-flag-wins semantics for `--no-golden-gate-park-all` and re-enabling after an off switch.
        let cleared = parse(&["--golden-gate-park-all", "--no-golden-gate-park-all"]);
        assert!(cleared.park_layer_flags().iter().all(|(_, on)| !*on));
        let last_wins = parse(&["--no-park-birds", "--golden-gate-park-all", "--no-park-trails", "--park-trails"]);
        assert!(last_wins.park_layer_flags().iter().all(|(_, on)| *on));

        // 1:1 ground-scale trigger follows `--golden-gate-park` / `--golden-gate-park-all` last-wins order.
        assert!(super::golden_gate_park_scale_default(&raw(&["--golden-gate-park-all"])));
        assert!(super::golden_gate_park_scale_default(&raw(&["--golden-gate-park-all", "--no-park-birds"])));
        assert!(!super::golden_gate_park_scale_default(&raw(&["--golden-gate-park-all", "--no-golden-gate-park"])));
        assert!(!super::golden_gate_park_scale_default(&raw(&["--golden-gate-park-all", "--no-golden-gate-park-all"])));
        assert!(!super::golden_gate_park_scale_default(&raw(&["--golden-gate-park", "--no-golden-gate-park-all"])));
        assert!(super::golden_gate_park_scale_default(&raw(&["--no-golden-gate-park", "--golden-gate-park-all"])));
    }

    #[test]
    fn the_unified_reflect_and_window_sunlight_switches_parse_and_stay_opt_in() {
        let parse = |args: &[&str]| super::parse_args_from(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        let def = parse(&[]);
        assert!(!def.look.unified_reflect && !def.look.window_sunlight);
        let play = parse(&["--play-look"]);
        assert!(play.look.unified_reflect && play.look.window_sunlight);
        let play_off = parse(&["--play-look", "--no-glass-rt", "--no-hybrid-rooms"]);
        assert!(!play_off.look.unified_reflect && !play_off.look.window_sunlight);
        let both = parse(&["--unified-reflect", "--window-sunlight"]);
        assert!(both.look.unified_reflect && both.look.window_sunlight);
        let off = parse(&["--unified-reflect", "--window-sunlight", "--no-unified-reflect", "--no-window-sunlight"]);
        assert!(!off.look.unified_reflect && !off.look.window_sunlight);
    }

    /// `--cc0-4k`, `--no-cc0-4k`, and `--cc0-res 2048|4096` switch the runtime CC0
    /// material resolution cleanly and reject unsupported resolutions.
    #[test]
    fn cc0_resolution_switches_parse_and_restore_2k() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        super::parse_args_from(&raw(&["--no-cc0-4k"])).unwrap();
        assert_eq!(eo_assets::cc0::material_res(), eo_assets::cc0::MATERIAL_RES_2K);
        super::parse_args_from(&raw(&["--cc0-4k"])).unwrap();
        assert_eq!(eo_assets::cc0::material_res(), eo_assets::cc0::MATERIAL_RES_4K);
        super::parse_args_from(&raw(&["--cc0-res", "2048"])).unwrap();
        assert_eq!(eo_assets::cc0::material_res(), eo_assets::cc0::MATERIAL_RES_2K);
        super::parse_args_from(&raw(&["--cc0-res", "4096"])).unwrap();
        assert_eq!(eo_assets::cc0::material_res(), eo_assets::cc0::MATERIAL_RES_4K);
        assert!(super::parse_args_from(&raw(&["--cc0-res", "1024"])).is_err());
        assert_eq!(eo_assets::cc0::material_res(), eo_assets::cc0::MATERIAL_RES_4K);
    }

    /// The subway switches resolve last-switch-wins, leave `--subway` and `--subway-art` off on
    /// the literal line in every mode and tier (the play look turns them on through
    /// `PlayGlobals`), and parse cleanly with or without `--play-look`.
    #[test]
    fn subway_flags_resolve_last_switch_wins_and_stay_opt_in() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!eo_landmarks::features::subway() && !eo_landmarks::features::subway_art(), "process defaults stay off");

        // Literal-line defaults: subway & subway_art off; companion features default on.
        for line in [&[][..], &["--play"], &["--play-look"], &["--ui"], &["--connect", "local"], &["--quality", "low"], &["--quality", "medium"], &["--quality", "high"], &["--quality", "hyper"]] {
            let f = super::SubwayFlags::from_args(&raw(line));
            assert_eq!(f, super::SubwayFlags { subway: false, subway_art: false, running_escalators: true, lift_interior: true, well_daylight: true }, "{line:?}");
        }

        // Enabling and last-switch-wins semantics for every toggle.
        let on = super::SubwayFlags::from_args(&raw(&["--play", "--subway", "--subway-art"]));
        assert!(on.subway && on.subway_art && on.running_escalators && on.lift_interior && on.well_daylight);
        let toggled = super::SubwayFlags::from_args(&raw(&[
            "--subway", "--no-subway", "--subway-art", "--no-subway-art",
            "--no-running-escalators", "--no-lift-interior", "--no-well-daylight",
        ]));
        assert_eq!(toggled, super::SubwayFlags { subway: false, subway_art: false, running_escalators: false, lift_interior: false, well_daylight: false });
        let restored = super::SubwayFlags::from_args(&raw(&[
            "--no-subway", "--subway", "--no-subway-art", "--subway-art",
            "--no-running-escalators", "--running-escalators",
            "--no-lift-interior", "--lift-interior",
            "--no-well-daylight", "--well-daylight",
        ]));
        assert_eq!(restored, super::SubwayFlags { subway: true, subway_art: true, running_escalators: true, lift_interior: true, well_daylight: true });

        // Every listed subway switch parses in main.rs alone, with `--play-look`, and with every tier,
        // without mutating process-wide statics.
        for &flag in super::SUBWAY_SWITCHES {
            assert!(super::parse_args_from(&raw(&[flag])).is_ok(), "main refuses {flag}");
            assert!(super::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refuses {flag}");
            assert!(super::parse_args_from(&raw(&["--quality", "hyper", flag])).is_ok(), "--quality hyper refuses {flag}");
        }
        assert!(!eo_landmarks::features::subway() && !eo_landmarks::features::subway_art(), "parsing leaves process defaults untouched");
    }

    /// Universal NPC soft contact shadows default ON across all tiers (`--no-people-contact`
    /// restores prior off output cleanly), while `--people-capsules` activates on
    /// `high`/`hyper`/`--crowd` (`--no-people-capsules` falls back to soft contact).
    #[test]
    fn people_contact_defaults_on_across_tiers_with_kill_switch_and_capsules_on_high() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let resolve = |a: &[&str]| {
            let r = raw(a);
            let parsed = super::parse_args_from(&r).unwrap();
            super::people_ground_switches_from_args(&r, parsed.quality)
        };

        assert_eq!(resolve(&[]), (true, false), "medium default: soft contact ON, capsules OFF");
        assert_eq!(resolve(&["--quality", "low"]), (true, false), "low tier: soft contact ON");
        assert_eq!(resolve(&["--no-people-contact"]), (false, false), "kill switch restores off");
        assert_eq!(resolve(&["--no-people-contact", "--people-contact"]), (true, false), "last switch wins");
        assert_eq!(resolve(&["--quality", "high"]), (true, true), "high tier: capsules ON");
        assert_eq!(resolve(&["--quality", "hyper"]), (true, true), "hyper tier: capsules ON");
        assert_eq!(resolve(&["--quality", "high", "--no-people-capsules"]), (true, false), "high + --no-people-capsules falls back to soft contact");
        assert_eq!(resolve(&["--quality", "high", "--no-people-contact"]), (false, false), "high + --no-people-contact disables ground shadows");
        assert_eq!(resolve(&["--quality", "high", "--no-people-contact", "--people-contact"]), (true, true), "re-enabling contact on high restores capsules");
        assert_eq!(resolve(&["--crowd"]), (true, true), "--crowd enables capsules");
        assert_eq!(resolve(&["--crowd", "--no-people-capsules"]), (true, false), "--crowd + --no-people-capsules keeps soft contact");
        assert_eq!(resolve(&["--crowd", "--no-people-contact"]), (false, false), "--crowd + --no-people-contact disables ground shadows");
        assert_eq!(resolve(&["--no-crowd"]), (true, false), "--no-crowd disables capsules, keeps default soft contact");
        assert_eq!(resolve(&["--no-people-contact", "--people-capsules"]), (false, true), "explicit --people-capsules honored");

        // Restore process default (`medium`).
        let _ = super::parse_args_from(&raw(&[])).unwrap();
    }

    /// `--uv0-maps` / `--no-uv0-maps` and `--world-decals` / `--no-world-decals` default ON,
    /// honour last-switch-wins, and parse cleanly across plain runs, `--play-look`, and tiers.
    #[test]
    fn uv0_maps_and_world_decals_switches_default_on_and_honor_kill_switches() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(super::uv0_maps_enabled_in(&raw(&[])));
        assert!(!super::uv0_maps_enabled_in(&raw(&["--no-uv0-maps"])));
        assert!(super::uv0_maps_enabled_in(&raw(&["--no-uv0-maps", "--uv0-maps"])));
        assert!(!super::uv0_maps_enabled_in(&raw(&["--uv0-maps", "--no-uv0-maps"])));

        assert!(super::world_decals_enabled_in(&raw(&[])));
        assert!(!super::world_decals_enabled_in(&raw(&["--no-world-decals"])));
        assert!(super::world_decals_enabled_in(&raw(&["--no-world-decals", "--world-decals"])));
        assert!(!super::world_decals_enabled_in(&raw(&["--world-decals", "--no-world-decals"])));

        for flag in ["--uv0-maps", "--no-uv0-maps", "--world-decals", "--no-world-decals"] {
            assert!(super::parse_args_from(&raw(&[flag])).is_ok(), "main refuses {flag}");
            assert!(super::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refuses {flag}");
            assert!(super::parse_args_from(&raw(&["--quality", "hyper", flag])).is_ok(), "--quality hyper refuses {flag}");
        }
        let _ = super::parse_args_from(&raw(&[])).unwrap();
    }

    /// `--streetscape` auto-enables the layout-driven AAA street PBR stack, real paving,
    /// matte lane paint, Market brick, lit overhead wires, and wet taillight streaks;
    /// `--no-streetscape-look` cleanly restores prior output; default `medium` stays untouched.
    #[test]
    fn streetscape_auto_enables_aaa_look_stack_with_kill_switches_and_keeps_medium_untouched() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let parse = |a: &[&str]| super::parse_args_from(&raw(a)).unwrap();

        // Default `medium` (without `--streetscape`): every streetscape look feature stays OFF.
        for line in [&[][..], &["--quality", "medium"][..]] {
            let r = raw(line);
            assert!(!super::streetscape_look_in(&r), "{line:?}");
            assert!(!super::streetscape_look_auto_in(&r), "{line:?}");
            assert!(!super::aged_signs_in(&r), "{line:?}");
            assert!(!super::street_pbr_in(&r), "{line:?}");
            assert!(!super::real_paving_in(&r), "{line:?}");
            assert!(!super::matte_lane_paint_in(&r), "{line:?}");
            assert!(!super::market_brick_in(&r), "{line:?}");
            let a = parse(line);
            assert!(!a.look.street_pbr, "{line:?}");
            assert!(!a.look.sky.wire_light, "{line:?}");
            assert!(!a.look.sky.lamp_streaks, "{line:?}");
        }

        // Plain `--streetscape`: entire layout-driven AAA street look stack + `--aged-signs` auto-enables.
        let r_on = raw(&["--streetscape"]);
        assert!(super::streetscape_look_in(&r_on));
        assert!(super::streetscape_look_auto_in(&r_on));
        assert!(super::aged_signs_in(&r_on));
        assert!(super::street_pbr_in(&r_on));
        assert!(super::real_paving_in(&r_on));
        assert!(super::matte_lane_paint_in(&r_on));
        assert!(super::market_brick_in(&r_on));
        let a_on = parse(&["--streetscape"]);
        assert!(a_on.look.street_pbr);
        assert!(a_on.look.sky.wire_light);
        assert!(a_on.look.sky.lamp_streaks);

        // `--streetscape --no-streetscape-look`: restores prior output cleanly (including aged-signs).
        let r_kill = raw(&["--streetscape", "--no-streetscape-look"]);
        assert!(!super::streetscape_look_in(&r_kill));
        assert!(!super::streetscape_look_auto_in(&r_kill));
        assert!(!super::aged_signs_in(&r_kill));
        assert!(!super::street_pbr_in(&r_kill));
        assert!(!super::real_paving_in(&r_kill));
        assert!(!super::matte_lane_paint_in(&r_kill));
        assert!(!super::market_brick_in(&r_kill));
        let a_kill = parse(&["--streetscape", "--no-streetscape-look"]);
        assert!(!a_kill.look.street_pbr);
        assert!(!a_kill.look.sky.wire_light);
        assert!(!a_kill.look.sky.lamp_streaks);

        // Last-switch-wins restoration and `--no-streetscape`.
        let r_restore = raw(&["--streetscape", "--no-streetscape-look", "--streetscape-look"]);
        assert!(super::streetscape_look_in(&r_restore));
        assert!(super::streetscape_look_auto_in(&r_restore));
        assert!(super::aged_signs_in(&r_restore));
        assert!(super::real_paving_in(&r_restore));
        let r_off = raw(&["--streetscape", "--no-streetscape"]);
        assert!(!super::streetscape_look_in(&r_off));
        assert!(!super::streetscape_look_auto_in(&r_off));
        assert!(!super::aged_signs_in(&r_off));
        assert!(!super::real_paving_in(&r_off));

        // `--aged-signs` / `--no-aged-signs` standalone & kill-switch contract.
        assert!(super::aged_signs_in(&raw(&["--aged-signs"])));
        assert!(super::parse_args_from(&raw(&["--aged-signs"])).is_ok());
        assert!(super::parse_args_from(&raw(&["--no-aged-signs"])).is_ok());
        assert!(!super::aged_signs_in(&raw(&["--aged-signs", "--no-aged-signs"])));
        assert!(super::aged_signs_in(&raw(&["--no-aged-signs", "--aged-signs"])));
        assert!(!super::aged_signs_in(&raw(&["--streetscape", "--no-aged-signs"])));
        assert!(super::aged_signs_in(&raw(&["--streetscape", "--no-aged-signs", "--aged-signs"])));
        assert!(super::aged_signs_in(&raw(&["--streetscape", "--no-streetscape-look", "--aged-signs"])));
        assert!(!super::streetscape_look_in(&raw(&["--aged-signs"])));

        // Individual `--no-*` kill switches override only their own feature under `--streetscape`.
        assert!(!super::street_pbr_in(&raw(&["--streetscape", "--no-street-pbr"])));
        assert!(!parse(&["--streetscape", "--no-street-pbr"]).look.street_pbr);
        assert!(parse(&["--streetscape", "--no-street-pbr"]).look.sky.wire_light);
        assert!(!super::real_paving_in(&raw(&["--streetscape", "--no-real-paving"])));
        assert!(!super::matte_lane_paint_in(&raw(&["--streetscape", "--no-matte-lane-paint"])));
        assert!(!super::market_brick_in(&raw(&["--streetscape", "--no-market-brick"])));
        assert!(!parse(&["--streetscape", "--no-wire-light"]).look.sky.wire_light);
        assert!(parse(&["--streetscape", "--no-wire-light"]).look.sky.lamp_streaks);
        assert!(!parse(&["--streetscape", "--no-lamp-streaks"]).look.sky.lamp_streaks);
        assert!(parse(&["--streetscape", "--no-lamp-streaks"]).look.sky.wire_light);
        assert!(!parse(&["--streetscape", "--no-night-photometry"]).look.sky.wire_light);
        assert!(!parse(&["--streetscape", "--no-wet-surfaces"]).look.sky.lamp_streaks);

        let _ = parse(&[]);
    }
}
