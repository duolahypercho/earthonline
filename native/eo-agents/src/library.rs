//! Every body and character in one GPU-ready library: one vertex array, one
//! index array, a mesh table (an opaque and a transparent index range per
//! LOD), a model table (four LOD slots, wheel pivots, bounds, skeleton), one
//! material table, the civilian atlases and the baked joint matrices.
//!
//! Built from the verified GLBs (several threads), or read from
//! `cache/agents/<key>.eoal`, content-addressed by the SHA-256 of every source
//! digest, the JS export and this cook's version, with its own payload digest
//! checked on read (a damaged file is cooked again from the GLBs).

use crate::catalog::{AgentsJs, read_verified};
use crate::motion::MotionRoots;
use crate::people::{Atlas, CookedTier, HdHeadLayer, HeroModelMeta};
use crate::rocketbox;
use crate::vehicles::{CookedBody, FAR_BODY_ERROR_M, FAR_BODY_TRIANGLES, FAR_BODY_VERSION, LampColours, VehicleCabinMeta, box_body, cabin_meta_from_body, contact_shape, contact_words, far_body};
use crate::{AgentMaterial, AgentVertex, CLASS_PERSON, CLASS_VEHICLE, CLIPS, GpuMesh, GpuModel, HeroMorphDelta, HeroMorphHeader, HeroStrandGroom, HeroVertexExtra, LODS, M_ATLAS, M_HERO_HEAD, NO_MESH};
use anyhow::{Context, Result, anyhow, bail, ensure};
use eo_assets::material_extensions::ExternalImage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// (`--people-motion`) Bump when `rocketbox::steady_head` changes (part of the key with the option on).
pub const STEADY_HEADS_VERSION: u32 = 1;
/// (`--people-idles`) Bump when `motion::MORE_IDLES` changes (part of the key with the option on).
pub const MORE_IDLES_VERSION: u32 = 1;
/// (`--npc-life`) Bump when the rich motions or the child avatars' cook change (part of the key with the option on).
pub const RICH_MOTIONS_COOK_VERSION: u32 = 2;
/// (`lounge_motions`) Bump when the park-lounging or transit pose bake changes (part of the key only when enabled).
pub const LOUNGE_MOTIONS_COOK_VERSION: u32 = 2;
/// (`--npc-hero`, `--player-dna`) Bump when the hero cook (HD heads, morphs, hero cast, the
/// cars' cabins) changes (part of the key only with those options on).
pub const HERO_COOK_VERSION: u32 = 15; // -> 15 (the HD maps sampled by their own source region only)
/// (`--people-gait`) Bump when the realistic-gait cook changes (part of the key with the option on).
pub const REALISTIC_GAIT_COOK_VERSION: u32 = 1;
/// (`--no-corridor-life`) Bump when SF corridor human atlas calibration or slope/stair/carry gaits change.
pub const CORRIDOR_LIFE_COOK_VERSION: u32 = 2;
/// Bump when the cooked layout or the cook changes.
pub const COOK_VERSION: u32 = 9; // -> 9 (the cars' bound rows, `Library::bound`)
const MAGIC: &[u8; 4] = b"EOAL";
/// People tiers in LOD slot order.
pub const PERSON_TIERS: [&str; LODS] = ["hero", "near", "mid", "far"];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DriverCabin {
    pub seat: [f32; 3],
    #[serde(default)]
    pub handle: Option<[f32; 3]>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// The name of the selfie's phone slab (`rig::phone_body`), cooked after the
/// people. `install_handheld_props` points `Meta::phone_model` at the detailed
/// phone and leaves the slab a model of its own.
pub const PHONE_SLAB_NAME: &str = "phone";

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Meta {
    pub model_names: Vec<String>,
    pub vehicle_models: BTreeMap<String, u32>,
    /// Set after the shared library is loaded. The local car never enters the fleet cache.
    #[serde(skip)]
    pub workshop_id: Option<String>,
    #[serde(skip)]
    pub workshop_paint: Option<String>,
    #[serde(skip)]
    pub instruments: Option<local_coupe::instruments::Instruments>,
    /// Body ID, LOD and image pin. Resolve directories from the active catalogue only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vehicle_images: Vec<(String, usize, ExternalImage)>,
    #[serde(skip)]
    pub retry_vehicle_maps: bool,
    /// The people of the street pool (model indices).
    pub people_models: Vec<u32>,
    pub player_model: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bicycle: Option<crate::bicycle::Model>,
    /// Metre-space driver cushion anchors, keyed by the actual drawn body.
    pub driver_cabins: BTreeMap<u32, DriverCabin>,
    pub vehicle_poses: bool,
    pub clip_frames: [u32; CLIPS],
    pub clip_base: [u32; CLIPS],
    /// Seconds a clip slot loops over (the walk: one cycle).
    pub clip_seconds: [f32; CLIPS],
    pub atlas_res: u32,
    /// Opaque + transparent triangles per mesh.
    pub mesh_triangles: Vec<u32>,
    /// Assets not in this checkout (a box stands in), or refused.
    pub missing: Vec<String>,
    pub skeletons: u32,
    pub family_heights: Vec<f32>,
    /// Adult rest profiles in people-pool order. The player keeps its own rig.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub builds: Vec<Option<crate::humans::Build>>,
    /// who walks the streets: "rocketbox", or "none" (no people drawn).
    pub people_source: String,
    /// why no people are drawn, when they are not.
    pub people_fallback: Option<String>,
    /// Rocketbox avatars kept out of the random pool, by role (not cooked).
    pub reserved: BTreeMap<String, Vec<String>>,
    /// pool avatars left out by the mesh budget, and tiers replaced.
    pub people_notes: Vec<String>,
    /// (CM8) vehicle bodies drawn without something optional, one line each: "masks not
    /// fetched: ..." for a masked body whose baked masks are not in this checkout; (CM7)
    /// "treads not fetched: ..." once for each tyre type whose tread maps are not.
    pub vehicle_notes: Vec<String>,
    /// (CM7) each vehicle body's levels of detail as this run's catalogue names them (its
    /// overlays applied): the tyres' measurements key on these very files. Not cached.
    #[serde(skip)]
    pub vehicle_lods: BTreeMap<String, Vec<crate::catalog::Lod>>,
    /// first-run cook of the people, ms (0 when read from the cache).
    pub people_cook_ms: f64,
    /// bytes of the people's joint-matrix tables.
    pub people_bone_bytes: u64,
    /// distinct Bip01 skeletons baked (proportion groups).
    pub people_groups: u32,
    /// the slots' layout and each person's walk (empty: today's layout).
    pub motion: crate::motion::MotionMeta,
    /// The phone a player's selfie holds (`rig::phone`), a model of its own
    /// (no traffic or parked pool reads it).
    pub phone_model: Option<u32>,
    /// The ground-contact patch under another player's feet, shins and
    /// hips (`rig::contacts`), appended after loading (`Library::add_contact_model`):
    /// it is not cooked, so the cache is the same with or without it.
    pub contact_model: Option<u32>,
    /// (`--npc-life`) The handheld prop models in `props::ALL_PROPS` order, appended
    /// after loading (`Library::install_handheld_props`): not cooked, not cached.
    #[serde(skip)]
    pub handheld_prop_models: Vec<u32>,
    /// Preserve the single actor's baked socket on a missing or refused prop.
    #[serde(skip)]
    pub carry_grip_requested: bool,
    /// Which active prop slots support live grips. Rebuilt after every cache read.
    #[serde(skip)]
    pub carry_grip: [bool; crate::props::HANDHELD_PROP_COUNT],
    /// (`--npc-life`) The companion dog's procedural model, appended with the props.
    #[serde(skip)]
    pub dog_model: Option<u32>,
    /// (`CookOptions::creatures`) The animals drawn from their shipped GLBs
    /// (`creatures::ALL` that cooked), appended after loading: not cooked, not cached.
    #[serde(skip)]
    pub creatures: Vec<crate::creatures::CreatureMeta>,
    /// (`CookOptions::creatures`) A leash's segment (`creatures::leash_segment_body`,
    /// a creature model drawn with `CREATURE_STRETCH`).
    #[serde(skip)]
    pub leash_model: Option<u32>,
    /// (`CookOptions::creatures`) What a walked dog leaves on the pavement: the
    /// puddle and the pieces (`public/assets/animals/dog-puddle.glb`, `dog-poop.glb`).
    #[serde(skip)]
    pub dog_puddle_model: Option<u32>,
    #[serde(skip)]
    pub dog_poop_model: Option<u32>,
    /// (`--npc-life`, `CookOptions::rich_motions`) The Rocketbox child avatars
    /// (manifest role `child`); empty, and absent from the cache, without it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub child_models: Vec<u32>,
    /// Index into `motion.person_group` and `family_heights` for each of `child_models`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub child_pools: Vec<usize>,
    /// (`--npc-hero`, `--player-dna`) Per-person hero metadata (HD head layer, morphs,
    /// eyes, skin): empty, and absent from the cache, without them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hero_models: Vec<HeroModelMeta>,
    /// Measured from this library's opaque indices, rebuilt after cooking or cache load.
    #[serde(skip)]
    pub live_mesh_spans: LiveMeshSpans,
    /// Local NPCs installed after cache load.
    #[serde(skip)]
    pub metahuman_actor: Option<metahuman::Installed>,
    /// Optional local appearances for generated walkers. These never change the
    /// generator's stable body, motion group or player model indices.
    #[serde(skip)]
    pub metahuman_crowd: Option<metahuman::Installed>,
    /// (`--npc-hero`) The close-up cast's person models; empty without it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hero_cast_models: Vec<u32>,
    /// (`--npc-hero`) Each car body's seats, steering wheel and door hinges (the live
    /// poses' car entry and exit, the seated drivers); empty, and absent from the cache, without it.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub vehicle_cabins: BTreeMap<String, VehicleCabinMeta>,
    /// (CM8, `--car-wear`) Each body whose baked masks are here (automotive/masks.rs): where
    /// its finest mesh's triangles find their corners' mask coordinates. Empty without masks.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub vehicle_masks: BTreeMap<String, VehicleMasks>,
}

/// (CM8, `--car-wear`) A masked body's finest mesh and its masks: the opaque list's
/// primitives as `[start, count, first corner]` (vehicles.rs `CornerRun`), in list order;
/// the corner coordinates themselves stay in the masks' file (`lod0_url`'s in
/// data/vehicle-masks.json) until the renderer reads them.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct VehicleMasks {
    pub lod0_url: String,
    pub model: u32,
    pub opaque: Vec<[u32; 3]>,
}

impl Meta {
    fn verify_vehicle_images(&self, root: &Path, js: &AgentsJs) -> Result<()> {
        for (id, lod, pin) in &self.vehicle_images {
            let source = js.vehicles.get(id).and_then(|b| b.lods.get(*lod))
                .with_context(|| format!("unknown vehicle image source {id} LOD {lod}"))?;
            let path = source.asset().path(root);
            pin.read(path.parent().context("missing vehicle image directory")?)
                .with_context(|| format!("{id} LOD {lod}"))?;
        }
        Ok(())
    }

    /// Whether person `i` (an index into `family_heights`) is a woman: a pool
    /// person's by its avatar id (`female-adult-01`, `business-male-02`), else
    /// its proportion group's; None when neither is known.
    pub fn person_female(&self, i: usize) -> Option<bool> {
        if let Some(id) = self.people_models.get(i).and_then(|&m| self.model_names.get(m as usize)) {
            if id.contains("female") || id.contains("male") {
                return Some(id.contains("female"));
            }
        }
        let g = *self.motion.person_group.get(i)?;
        self.motion.group_female.get(g as usize).copied()
    }

    /// The drawn scale of person `i`: an adult's authored height brought to
    /// the mean height of its sex (`eo_data::stature`, off with
    /// `--no-real-stature`), times the trial's people scale; a child
    /// (`child_pools`) or a person of unknown sex at the people scale alone.
    pub fn person_scale(&self, i: usize) -> f64 {
        let people = eo_data::groundscale::people();
        if self.child_pools.contains(&i) {
            return people;
        }
        if let (Some(Some(build)), Some(&authored)) = (self.builds.get(i), self.family_heights.get(i))
            && eo_data::stature::real()
            && (eo_data::stature::ADULT_AUTHORED_M.0..=eo_data::stature::ADULT_AUTHORED_M.1)
                .contains(&f64::from(authored))
        {
            return f64::from(build.height_m) / f64::from(authored) * people;
        }
        match (self.family_heights.get(i), self.person_female(i)) {
            (Some(&h), Some(f)) => eo_data::stature::adult_factor(h as f64, f) * people,
            _ => people,
        }
    }

    /// `person_scale` of the pool person that wears `model` (the people scale
    /// alone for any other model).
    pub fn model_scale(&self, model: u32) -> f64 {
        match self.people_models.iter().position(|&m| m == model) {
            Some(i) => self.person_scale(i),
            None => eo_data::groundscale::people(),
        }
    }

    /// The drawn height of person `i` at `person_scale`, metres (1.75 when unknown).
    pub fn drawn_height(&self, i: usize) -> f64 {
        self.family_heights.get(i).map_or(1.75, |&h| h as f64 * self.person_scale(i))
    }
}

/// where the street people come from.
#[derive(Clone, Debug, PartialEq)]
pub enum PeopleSource {
    /// No people (`--no-rocketbox`, or no copy in the people folder).
    Off,
    /// The Rocketbox avatars under this root (no people if they cannot be cooked).
    Rocketbox(PathBuf),
}

impl PeopleSource {
    /// The people folder (`<repo>/external/people`, or the one `EO_PEOPLE_ROOT`
    /// names) when it holds a copy, else no people.
    pub fn from_env() -> Self {
        match rocketbox::root_from_env() {
            Some(p) => PeopleSource::Rocketbox(p),
            None => PeopleSource::Off,
        }
    }
}

/// What the cook makes beyond the sources themselves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CookOptions {
    /// Keep the authored material extension rows in the GPU library.
    pub gltf_materials: bool,
    /// Keep the material factors while skipping all map decoding and UV packing.
    pub gltf_factors_only: bool,
    pub gltf_transmission: bool,
    /// `--car-detail`: each body's far slot (LOD 3) is `far_body`, its coarsest
    /// cooked LOD past LOD 0 (LOD 2, else LOD 1) simplified to `FAR_BODY_ERROR_M`, instead of the
    /// three-box stand-in. Off: the box, and the library and its cache key
    /// are as before.
    pub far_body: bool,
    /// `--car-materials`: each vehicle material's role in its flags, the
    /// licence plates' own coordinates and the normals' refinement
    /// (eo-agents `vehicles::cook_body_with`), and each body's occluder boxes
    /// (`vehicles::contact_shape`, read by `--car-contact`) in its model's
    /// spare words. Off: the library and its cache key are as before.
    pub car_materials: bool,
    /// Optional shared finish assignments for vehicle meshes, including the far bodies.
    pub vehicle_materials: Option<crate::automotive::Bindings>,
    /// `--car-panels` (with `car_materials`): the paint's normals filtered taut
    /// and the badges' emblems in a role and coordinates of their own
    /// (eo-agents `vehicles::cook_body_opts`). Off: the library and its cache
    /// key are as before.
    pub car_panels: bool,
    /// `--people-motion`: the people's heads held steady in the bake
    /// (`rocketbox::steady_head`), and the feed's motion choices that go
    /// with it (`motion::MotionMeta::steady`). Off: the bake and the cache
    /// key are as before.
    pub steady_heads: bool,
    /// `--people-idles`: the standing repertoire `motion::MORE_IDLES` baked
    /// after `motion::ROLES`' loops. Off: the bake and the cache key are as before.
    pub more_idles: bool,
    /// `--fleet-v4`: the bodies fleet-v4 holds cooked from its files
    /// (`catalog::AgentsJs::load_fleet`) instead of fleet-v3's. Off: no
    /// fleet-v4 file is read, and the library and its cache key are as before.
    /// `--sf-patrol-sedan`: the patrol sedan from its new files (`catalog::PATROL_SEDAN`). Off:
    /// no file of it is read, and the library and its cache key are as before.
    pub sf_patrol_sedan: bool,
    pub fleet_v4: bool,
    /// Replace the four studio bodies at all three authored detail levels.
    pub studio_cars: bool,
    /// `--fleet-v5`: the next road cars (`catalog::FLEET_V5`). Off: no file of them is read, and
    /// the library and its cache key are as before.
    pub fleet_v5: bool,
    /// `--sf-city-bus`: the city bus from its own files (`catalog::CITY_BUS`). Off: no file of
    /// it is read, and the library and its cache key are as before.
    pub sf_city_bus: bool,
    /// `--npc-life`: the residents' clips (`motion::RICH_ROLES`) and walk
    /// (`motion::RICH_STYLES`) baked after the others, the child avatars cooked,
    /// and room kept for the props. Off: the bake and the cache key are as before.
    pub rich_motions: bool,
    pub vehicle_poses: bool,
    pub cabin_windows: bool,
    pub bicycle: bool,
    /// `--npc-life`: the handheld props and the companion dog appended after
    /// loading (`Library::install_handheld_props`). Not cooked: the cache and its key
    /// are the same with or without it.
    pub handheld_props: bool,
    /// Launch-only. The variant is appended after disk cache publication.
    pub carry_grip: bool,
    /// `--people-gait`: symmetric Rocketbox avatar facing, flat-grounded foot
    /// retargeting, stance foot-lock IK, natural everyday arm swing, and 100STYLE
    /// jog/run/sprint/crouch cycles. Off: the cook and cache key are as before.
    pub realistic_gait: bool,
    /// `--npc-hero-gait`: 4 distinct walking types and 4 distinct running types
    /// extracted from multi-performer HOLD 120 Hz Vicon mocap (`external/hero-motions`)
    /// and baked into slot 0 for street NPCs. Off: the cook and cache key are as before.
    pub npc_hero_gait: bool,
    /// Park-lounging & sunbathing loops (`motion::LOUNGE_ROLES`, slot 3) baked
    /// after the other standing roles. Off by default in `CookOptions::default()`
    /// so default tables, `clip_phase` hashes, and cache keys stay byte-identical.
    pub lounge_motions: bool,
    /// (`--npc-life` dogs, `--pigeons`) the animals (`creatures::ALL`), a leash's
    /// segment and the dog's props appended after loading
    /// (`Library::install_creatures`). Not cooked: the cache and its key are the
    /// same with or without it.
    pub creatures: bool,
    /// `--npc-hero`: the people's LOD 0 with 1024 px head, hair and body maps, smooth
    /// tangents, local skin thickness and material roles (`HeroVertexExtra`), and the
    /// cars' cabins. Off: the library and its cache key are as before.
    pub hd_head: bool,
    /// (`--npc-hero` on `--quality hyper`) the head, hair and body maps at 2048 px.
    pub hd_head_2k: bool,
    /// `--npc-hero`: the 67 facial blendshapes (ARKit + visemes) on LOD 0, as sparse fp16 deltas.
    pub morphs: bool,
    /// `--npc-hero`: a close-up cast of avatars with HD heads and morphs for the residents
    /// the sim marks as hero candidates.
    pub hero_cast: bool,
    /// `--player-dna`: the people from the unified digital-human pack (`external/human-dna`,
    /// `EO_HUMAN_DNA_ROOT`) through its own `HUM1` cache, the player one of them; the Rocketbox
    /// people when the pack is absent. Off: the library and its cache key are as before.
    pub human_dna: bool,
    /// (`--no-corridor-life`) SF outdoor human clothing/skin atlas calibration, slope/stair/carry
    /// baked locomotion styles, and corridor handheld props + companion bulldog. Off by default in
    /// `CookOptions::default()` so legacy tests and `--no-corridor-life` keep bit-identical caches.
    pub corridor_life: bool,
    /// Build the original body rig and clothes directly in the agent library.
    pub generate_outfits: bool,
    /// Fit the original cast to separate muscle, mass and pelvic profiles.
    pub human_body: crate::humans::BodyStyle,
    /// Stable cut selection, consumed once while cooking the generated population.
    pub portrait_hair: crate::PortraitHair,
    /// Permute the body and clothing racks once, without changing actor slots.
    pub recipe_seed: Option<u64>,
    /// Optional stock of body dimensions. Shapes are cooked once per world.
    pub build_seed: Option<u64>,
    /// (`--shared-skeleton`) the original cast refitted onto the crowd's own
    /// adult Bip01 binds (`humans::refit`) and moved by the crowd's clips and
    /// walks. Off: the generated rig and its own four loops, and the library
    /// and its cache key are as before.
    pub shared_skeleton: bool,
    /// Bake the optional motion packs once on the generated cast's own bind.
    pub generated_motions: bool,
    /// `--car-damage` (CM11's drawing): each caged body's dent weights and cage
    /// (`Library::dents`, `automotive::dent_stream`). Off: the library and its cache key are as before.
    pub car_damage: bool,
    /// (`--car-lamp-master`) a high-mounted stop lamp on each road car whose mesh has none
    /// (`automotive::high_stop`). Off: the library and its cache key are as before.
    pub high_stop: bool,
}

impl CookOptions {
    /// The Rocketbox avatars' hero cook (`--npc-hero`).
    pub fn hero_cook(self) -> rocketbox::HeroCookOpts {
        rocketbox::HeroCookOpts { hd_head: self.hd_head || self.hero_cast, hd_head_2k: self.hd_head_2k, morphs: self.morphs || self.hero_cast }
    }

    /// Whether any hero cook option is on (the cars' cabins, the hero part of the key).
    pub fn any_hero(self) -> bool {
        self.hd_head || self.hd_head_2k || self.morphs || self.hero_cast || self.human_dna
    }
}

/// (`--hero-locomotion`) Runtime live-palette player model and continuous
/// 60 fps motion-matching database, attached at load without altering the city cache.
#[derive(Clone, Debug)]
pub struct HeroLocomotionAssets {
    /// Cloned `GpuModel` sharing the player's vertices/indices/materials with `live_palette = 1`.
    pub model: u32,
    /// Joint offset in `Library::bones` (1 joint = 3 `vec4<f32>` rows = 48 bytes).
    pub palette: u32,
    /// Joint count in the live palette (55).
    pub joints: u32,
    /// Continuous mirrored 60 fps pose-search database.
    pub db: crate::cmu_retarget::MotionDatabase,
    /// Bip01 bind positions for the player's proportion group.
    pub bind: Vec<[f32; 3]>,
}

/// LOD0 meshes without authored hero metadata. Each entry holds the mesh
/// descriptor and one past its highest referenced vertex, relative to the base.
#[derive(Clone, Debug, Default)]
pub struct LiveMeshSpans(std::sync::Arc<Vec<Option<(GpuMesh, u32)>>>);

impl LiveMeshSpans {
    // A pool can outlive its library. Keep the old spans alive for the
    // identity check so a recycled vertex address cannot reuse its shoes.
    pub(crate) fn same_source(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Library {
    pub vertices: Vec<AgentVertex>,
    pub indices: Vec<u32>,
    pub meshes: Vec<GpuMesh>,
    pub materials: Vec<AgentMaterial>,
    /// The rows of `materials` a car finish was bound to, and what they were before it
    /// (`automotive::rebind`); empty without `vehicle_materials`.
    pub bound: Vec<crate::automotive::rebind::BoundRow>,
    pub gltf_maps: eo_assets::extension_atlas::Atlas,
    pub models: Vec<GpuModel>,
    pub bones: Vec<[f32; 4]>,
    pub atlases: Vec<Atlas>,
    /// Private GLB base colour, normal and ORM. Installed after cache load.
    pub coupe_maps: Option<[Vec<u8>; 3]>,
    /// (`--npc-hero`, `--player-dna`) Per-vertex hero extension, 1:1 with `vertices` when a hero
    /// cook option is on; empty without them.
    pub hero_extra: Vec<HeroVertexExtra>,
    /// (`--npc-hero`, `--player-dna`) Per-morphed-vertex sparse morph ranges; empty without them.
    pub morph_headers: Vec<HeroMorphHeader>,
    /// (`--npc-hero`, `--player-dna`) Sparse fp16 morph deltas; empty without them.
    pub morph_deltas: Vec<HeroMorphDelta>,
    /// (`--npc-hero`, `--player-dna`) The 1K/2K/4K head, hair and body texture layers; empty without them.
    pub hd_heads: Vec<HdHeadLayer>,
    /// (`--player-dna`) The `.eohair` strand grooms (hair, brows, lashes, beards); empty without it.
    pub strand_grooms: Vec<HeroStrandGroom>,
    /// (`--player-dna`) The unified digital-human catalog; None without it.
    pub human_dna: Option<crate::human_dna::HumanDnaCatalog>,
    /// Runtime appearance choices, independent of the cached body library.
    pub generator: Option<crate::wardrobe::Generator>,
    pub test_player: Option<crate::test_characters::PlayerBody>,
    /// (`--hero-locomotion`) Live-palette clone of the player model + continuous motion-matching DB.
    pub hero_locomotion: Option<HeroLocomotionAssets>,
    /// Lightweight 55-joint live palette clone of the player model for stair IK, door/button reach & sitting.
    pub player_live_rig: Option<crate::player_rig::PlayerLiveRig>,
    /// (`--car-damage`, CM11's drawing) The caged bodies' dent weights and cages
    /// (`automotive::dent_stream`); None without the switch or with no cage fetched.
    pub dents: Option<crate::automotive::dent_stream::DentStream>,
    pub meta: Meta,
    /// How it was loaded (not cached).
    pub from_cache: bool,
    pub load_ms: f64,
    pub cache_path: Option<PathBuf>,
}

struct Builder {
    lib: Library,
    mat_ids: HashMap<Vec<u8>, u32>,
}

pub mod local_coupe;

/// The dent weights of a car's three cooked levels, one set a vertex (`dent_stream`).
type LevelWords = [Vec<[u32; 4]>; 3];
pub mod metahuman;
mod people_lod;

impl Builder {
    /// Append a vehicle's levels as one model. With `cages` (`--car-damage`: the body's cage per level of detail) each
    /// cooked level's dent weights and the model's cage in `Library::dents`.
    /// `words`: each level's weights already made (an imported car's coarser levels have no
    /// cage of their own); None makes each level's from its own cage.
    #[allow(clippy::too_many_arguments)]
    fn vehicle_caged(&mut self, id: &str, lods: &[Option<CookedBody>; 3], length: f32, wheel_radius: f32, opts: CookOptions, compact: bool, cages: Option<&[crate::automotive::cages::Cage]>, words: Option<&LevelWords>) {
        // Bounds from the finest LOD present, else from the manifest length.
        let (min, max) = lods
            .iter()
            .flatten()
            .next()
            .map(|c| (c.min, c.max))
            .unwrap_or_else(|| {
                let l = length;
                ([-0.9, 0.0, -l / 2.0], [0.9, 1.5, l / 2.0])
            });
        let boxed = box_body(min, max);
        let mut meshes = [NO_MESH; LODS];
        // One block of cage offsets serves every level (agents_dents.wgsl): their cages' points must agree.
        let cages = match cages {
            Some(c) if c.iter().any(|l| l.points != c[0].points) => {
                self.lib.meta.vehicle_notes.push(format!("{id}: drawn undented (its levels' cages differ)"));
                None
            }
            c => c,
        };
        let mut caged = cages.is_some();
        // (`--car-damage`) the levels a dent bends, their long triangles cut (`dent_stream::split_long`),
        // each with its weights, and the finest one's cuts
        let mut cuts = vec![];
        let mut bent: [Option<(CookedBody, Vec<[u32; 4]>)>; 3] = Default::default();
        for k in 0..3 {
            use crate::automotive::dent_stream::{SPLIT_M, body_words, point_words, split_long};
            let (Some(cages), Some(c)) = (cages, &lods[k]) else { continue };
            let made = match words {
                Some(w) => Ok(w[k].clone()),
                None => cages.get(k).context("no cage for this level").and_then(|cage| body_words(cage, &c.prims)),
            };
            match made {
                Ok(mut w) => {
                    // (a part the cook added is in no cage file)
                    let mut c = c.clone();
                    w.extend(c.vertices[w.len().min(c.vertices.len())..].iter().map(|v| point_words(&cages[0].points, v.pos.into())));
                    // (not the far level: at its distance no part shows through)
                    let rows = if k < 2 { split_long(&mut c, &mut w, &cages[0].points, SPLIT_M) } else { vec![] };
                    if k == 0 {
                        cuts = rows;
                    }
                    bent[k] = Some((c, w));
                }
                Err(e) => {
                    self.lib.meta.vehicle_notes.push(format!("{id}: drawn undented (level {k}: {e:#})"));
                    caged = false;
                }
            }
        }
        for k in 0..3 {
            let (level, words) = match &mut bent[k] {
                Some((c, w)) => (Some(&*c), Some(std::mem::take(w))),
                None => (lods[k].as_ref(), None),
            };
            let (mesh, remap) = match level {
                Some(c) if compact => {
                    let (mesh, remap) = self.compact_body_remap(c, opts.vehicle_materials);
                    (mesh, Some(remap))
                }
                Some(c) => (self.body_with_presets(c, opts.vehicle_materials), None),
                None => (self.body_with_presets(&boxed, opts.vehicle_materials), None),
            };
            meshes[k] = mesh;
            if let Some(words) = words
                && let Err(e) = self.dent_weights(mesh, words, remap.as_deref())
            {
                self.lib.meta.vehicle_notes.push(format!("{id}: drawn undented (level {k}: {e:#})"));
                caged = false;
            }
        }
        // The far slot: the three boxes, or (`--car-detail`) the coarsest cooked
        // LOD past LOD 0 simplified (LOD 2, else LOD 1; a body with LOD 0 alone keeps the box).
        meshes[3] = match (opts.far_body, lods[2].as_ref().or(lods[1].as_ref())) {
            (true, Some(src)) => self.body_with_presets(&far_body(src, FAR_BODY_TRIANGLES, FAR_BODY_ERROR_M), opts.vehicle_materials),
            _ => self.body_with_presets(&boxed, opts.vehicle_materials),
        };
        let pivots = lods.iter().flatten().next().map(|c| c.pivots).unwrap_or_default();
        let mut wheel = [[0f32; 4]; 4];
        for (w, p) in pivots.iter().enumerate() {
            let p = p.unwrap_or([0.0; 3]);
            wheel[w] = [p[0], p[1], p[2], 0.0];
        }
        // (`--car-materials`) the body's occluder boxes for the ground round it (`--car-contact`), in the spare words.
        let mut pad = [0u32; 4];
        if opts.car_materials {
            if let Some(src) = lods.iter().flatten().next() {
                let (words, extra) = contact_words(&contact_shape(src));
                pad = words;
                wheel[0][3] = extra[0];
                wheel[1][3] = extra[1];
            }
        }
        let c = [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, (min[2] + max[2]) / 2.0];
        let r = ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt() / 2.0;
        let m = self.lib.models.len() as u32;
        if opts.vehicle_poses && let Some(seat) = lods.iter().flatten().find_map(|lod| lod.driver_seat) {
            let handle = lods.iter().flatten().find_map(|lod| lod.driver_handle);
            self.lib.meta.driver_cabins.insert(self.lib.models.len() as u32, DriverCabin { seat, handle, min, max });
        }
        let driver_door = lods.iter().flatten().find_map(|lod| lod.driver_door).map_or([0.0; 4], |door| door.pivot_and_angle);
        // (`--npc-hero`) the cabin the live poses get in and out of and the seated drivers sit in.
        if opts.any_hero() {
            if let Some(finest) = lods.iter().flatten().next() {
                self.lib.meta.vehicle_cabins.insert(id.to_owned(), cabin_meta_from_body(finest));
            }
        }
        self.lib.models.push(GpuModel { meshes, wheel, center: c, radius: r, class: CLASS_VEHICLE, skeleton: 0, joints: 0, wheel_radius: wheel_radius, driver_door, pad });
        self.lib.meta.model_names.push(id.to_owned());
        self.lib.meta.vehicle_models.insert(id.to_owned(), m);
        // (`--car-damage`) the model's cage: its rest points and its tyres (the finest level's), and
        // where its cut triangles lie for the masks (kept with a level refused above: they are drawn).
        if let (Some(cage), Some(finest)) = (cages.and_then(|c| c.first()), lods.iter().flatten().next())
            && (caged || !cuts.is_empty())
        {
            use crate::automotive::dent_stream::{DentModel, wheel_solids};
            let dents = self.lib.dents.get_or_insert_with(Default::default);
            let run = [dents.cuts.len() as u32, cuts.len() as u32];
            dents.cuts.extend(cuts);
            let points = if caged { cage.points.clone() } else { vec![] };
            dents.models.push(DentModel { model: m, points, wheels: wheel_solids(&finest.vertices), cuts: run });
        }
    }

    /// (`--car-damage`) Library mesh `mesh`'s dent weights: `words`, one a vertex of the cooked
    /// level it was made from (`remap`: the compaction's old-to-new vertex map, if any).
    fn dent_weights(&mut self, mesh: u32, mut words: Vec<[u32; 4]>, remap: Option<&[u32]>) -> Result<()> {
        use crate::automotive::dent_stream::NO_STREAM;
        let count = self.lib.vertices.len() - self.lib.meshes[mesh as usize].base_vertex as usize;
        if let Some(remap) = remap {
            let mut packed = vec![[0u32; 4]; count];
            ensure!(words.len() == remap.len(), "{} weights for {} cooked vertices", words.len(), remap.len());
            for (old, &new) in remap.iter().enumerate() {
                if new != u32::MAX {
                    packed[new as usize] = words[old];
                }
            }
            words = packed;
        }
        ensure!(words.len() == count, "{} weights for {count} drawn vertices", words.len());
        let dents = self.lib.dents.get_or_insert_with(Default::default);
        if dents.meshes.len() <= mesh as usize {
            dents.meshes.resize(mesh as usize + 1, NO_STREAM);
        }
        dents.meshes[mesh as usize] = dents.weights.len() as u32;
        dents.weights.extend_from_slice(&words);
        Ok(())
    }

    fn material(&mut self, m: &AgentMaterial) -> u32 {
        self.bound_material(m, None)
    }

    /// The row of `m`. `bound`: the finish it was bound to and what it was before. Rows that
    /// look the same now but were bound otherwise stay apart, so an edit to one finish does
    /// not reach another's parts.
    fn bound_material(&mut self, m: &AgentMaterial, bound: Option<(crate::automotive::Binding, AgentMaterial)>) -> u32 {
        let mut key = bytemuck::bytes_of(m).to_vec();
        bound_key(&mut key, bound);
        if let Some(&i) = self.mat_ids.get(&key) {
            return i;
        }
        let i = self.lib.materials.len() as u32;
        self.lib.materials.push(*m);
        self.bound_row(i, bound, m.emissive[3]);
        self.mat_ids.insert(key, i);
        i
    }

    fn bound_row(&mut self, row: u32, bound: Option<(crate::automotive::Binding, AgentMaterial)>, extensions: f32) {
        if let Some((binding, mut before)) = bound {
            before.emissive[3] = extensions;
            self.lib.bound.push(crate::automotive::rebind::BoundRow { row, binding, before });
        }
    }

    /// Append a cooked body as one mesh; returns the mesh index.
    fn body(&mut self, b: &CookedBody) -> u32 {
        self.body_with_presets(b, None)
    }

    fn body_with_presets(&mut self, b: &CookedBody, presets: Option<crate::automotive::Bindings>) -> u32 {
        let remap: Vec<u32> = b.materials.iter().enumerate().map(|(i, &source)| {
            let mut m = source;
            let mut bound = None;
            if let (Some(set), Some(name)) = (&presets, b.material_names.get(i)) {
                let workshop = b.workshop_pigment.then(|| b.extension_maps.get(i).is_some_and(|maps| maps.iter().any(|map|
                    map.kind == eo_assets::material_extensions::MapKind::MetallicRoughness)));
                bound = set.bind_named(name, &mut m, workshop).map(|b| (b, source));
            }
            let maps = b.extension_maps.get(i).map(Vec::as_slice).unwrap_or_default();
            let Some(p) = b.extensions.get(i).filter(|p| **p != Default::default() || !maps.is_empty()) else {
                return self.bound_material(&m, bound);
            };
            // Include the factors in the key. Rebase the pair only after deduplication.
            let mut key = bytemuck::bytes_of(&m).to_vec();
            key.extend_from_slice(bytemuck::bytes_of(p));
            let mut descriptors = self.lib.gltf_maps.descriptors(maps);
            let height = if m.flags & (crate::M_HEIGHT | crate::F_GLASS | crate::F_BLEND) == crate::M_HEIGHT && p.optics[1] == 0. {
                let name = b.material_names.get(i).map(String::as_str).unwrap_or_default();
                eo_assets::extension_atlas::set_height(&mut descriptors, eo_assets::material_tags::height_depth_m(name))
            } else { 0 };
            descriptors.extend(p.scatter_row());
            key.extend_from_slice(bytemuck::cast_slice(&descriptors));
            bound_key(&mut key, bound);
            if let Some(&id) = self.mat_ids.get(&key) { return id; }
            let mut parent = m;
            parent.emissive[3] = -(self.lib.materials.len() as f32 + 1.);
            let mut rows = p.rows();
            rows[1].layer = -1 - descriptors.len() as i32;
            rows[1].flags = height;
            self.lib.materials.extend(rows.into_iter().chain(descriptors).map(bytemuck::cast::<_, AgentMaterial>));
            let id = self.lib.materials.len() as u32;
            self.lib.materials.push(parent);
            self.bound_row(id, bound, parent.emissive[3]);
            self.mat_ids.insert(key, id);
            id
        }).collect();
        let base = self.lib.vertices.len() as i32;
        for v in &b.vertices {
            let local = v.tag & 0xffff;
            let mut v = *v;
            v.tag = (v.tag & !0xffff) | remap[local as usize];
            self.lib.vertices.push(v);
        }
        let first = self.lib.indices.len() as u32;
        self.lib.indices.extend_from_slice(&b.opaque);
        let glass_first = self.lib.indices.len() as u32;
        self.lib.indices.extend_from_slice(&b.glass);
        self.lib.meshes.push(GpuMesh {
            first_index: first,
            index_count: b.opaque.len() as u32,
            glass_first,
            glass_count: b.glass.len() as u32,
            base_vertex: base,
            pad: b.driver_door.map_or([0; 3], |door| door.axis.map(f32::to_bits)),
        });
        self.lib.meta.mesh_triangles.push(b.triangles);
        self.lib.meshes.len() as u32 - 1
    }

    /// UV islands can leave identical GPU vertices once the material is packed.
    /// Compare all vertex bytes, keeping both draw ranges and their triangle order.
    /// The original cook remains available for the far mesh and collision bounds.
    /// Returns the mesh and its old-to-new vertex map (`u32::MAX`: a vertex no triangle uses).
    fn compact_body_remap(&mut self, body: &CookedBody, presets: Option<crate::automotive::Bindings>) -> (u32, Vec<u32>) {
        let mesh = self.body_with_presets(body, presets);
        let m = &self.lib.meshes[mesh as usize];
        let base = m.base_vertex as usize;
        let vertices = &self.lib.vertices[base..];
        let indices = &mut self.lib.indices[m.first_index as usize..];
        let (count, remap) = meshopt::generate_vertex_remap(vertices, Some(indices));
        let packed = meshopt::remap_vertex_buffer(vertices, count, &remap);
        for index in indices {
            *index = remap[*index as usize];
        }
        self.lib.vertices.truncate(base);
        self.lib.vertices.extend_from_slice(&packed);
        (mesh, remap)
    }

    fn tier(&mut self, t: &CookedTier, material: u32, skeleton: u32, joints: u32) -> u32 {
        self.tier_with_hero(t, material, skeleton, joints, None, None)
    }

    fn tier_with_hero(
        &mut self,
        t: &CookedTier,
        material: u32,
        skeleton: u32,
        joints: u32,
        hero_extra: Option<&[HeroVertexExtra]>,
        morphs: Option<&crate::morphs::CookedMorphs>,
    ) -> u32 {
        let base = self.lib.vertices.len() as i32;
        if hero_extra.is_some() && self.lib.hero_extra.len() < self.lib.vertices.len() {
            self.lib.hero_extra.resize(
                self.lib.vertices.len(),
                HeroVertexExtra {
                    tangent: [127, 0, 0, 127],
                    attrs: [255, 128, 255, 0],
                    hd_uv: [0, 0],
                    morph_vertex: u32::MAX,
                },
            );
        }
        let header_base = self.lib.morph_headers.len() as u32;
        let delta_base = self.lib.morph_deltas.len() as u32;
        if let Some(cm) = morphs {
            for h in &cm.headers {
                self.lib.morph_headers.push(HeroMorphHeader {
                    delta_offset: h.delta_offset + delta_base,
                    delta_count: h.delta_count,
                });
            }
            self.lib.morph_deltas.extend_from_slice(&cm.deltas);
        }
        for (i, v) in t.vertices.iter().enumerate() {
            let mut v = *v;
            if material != u32::MAX {
                v.tag = (v.tag & !0xffff) | material;
            }
            self.lib.vertices.push(v);
            if !self.lib.hero_extra.is_empty() || hero_extra.is_some() {
                let mut ex = hero_extra.and_then(|s| s.get(i).copied()).unwrap_or(HeroVertexExtra {
                    tangent: [127, 0, 0, 127],
                    attrs: [255, 128, 255, 0],
                    hd_uv: v.uv,
                    morph_vertex: u32::MAX,
                });
                if ex.morph_vertex != u32::MAX && morphs.is_some() {
                    ex.morph_vertex += header_base;
                } else if morphs.is_none() {
                    ex.morph_vertex = u32::MAX;
                }
                self.lib.hero_extra.push(ex);
            }
        }
        let first = self.lib.indices.len() as u32;
        self.lib.indices.extend_from_slice(&t.indices);
        self.lib.meshes.push(GpuMesh {
            first_index: first,
            index_count: t.indices.len() as u32,
            glass_first: self.lib.indices.len() as u32,
            glass_count: 0,
            base_vertex: base,
            pad: [skeleton, joints, 0],
        });
        self.lib.meta.mesh_triangles.push(t.indices.len() as u32 / 3);
        self.lib.meshes.len() as u32 - 1
    }

    fn sync_hero_extra_len(&mut self) {
        if !self.lib.hero_extra.is_empty() && self.lib.hero_extra.len() < self.lib.vertices.len() {
            self.lib.hero_extra.resize(
                self.lib.vertices.len(),
                HeroVertexExtra {
                    tangent: [127, 0, 0, 127],
                    attrs: [255, 128, 255, 0],
                    hd_uv: [0, 0],
                    morph_vertex: u32::MAX,
                },
            );
        }
    }
}

/// What tells two bound rows apart beside their bytes. Nothing is added for an unbound one.
fn bound_key(key: &mut Vec<u8>, bound: Option<(crate::automotive::Binding, AgentMaterial)>) {
    if let Some((binding, before)) = bound {
        key.extend_from_slice(bytemuck::bytes_of(&binding));
        key.extend_from_slice(bytemuck::bytes_of(&before));
    }
}

/// The cache key: every source digest, the JS export and the cook version
/// (and, for the Rocketbox people, their manifest, motions and cook versions).
fn cache_key(repo_root: &Path, js: &AgentsJs, people: &PeopleSource, motions: &MotionRoots, opts: CookOptions) -> String {
    let mut h = Sha256::new();
    h.update(COOK_VERSION.to_le_bytes());
    h.update(crate::catalog::AGENTS_JS.as_bytes());
    if opts.bicycle {
        h.update(b"commuter-v2");
        h.update(crate::bicycle::PROVENANCE.as_bytes());
    }
    if opts.vehicle_poses { h.update(b"vehicle-entry-poses-v18"); }
    if opts.cabin_windows { h.update(b"cabin-glazing-v1"); }
    // (`--car-detail`) the far bodies; nothing added without them, so that key is as before.
    if opts.far_body {
        h.update(b"far-body");
        h.update(FAR_BODY_VERSION.to_le_bytes());
        h.update(FAR_BODY_ERROR_M.to_le_bytes());
        h.update((FAR_BODY_TRIANGLES as u64).to_le_bytes());
    }
    // (`--car-materials`) the roles and the plates' coordinates; nothing added without them.
    if opts.gltf_materials {
        h.update(b"glTF-material-extensions-v2");
        h.update([opts.gltf_transmission as u8, opts.gltf_factors_only as u8]);
        h.update(eo_assets::material_extensions::COOK_SOURCE);
        h.update(eo_assets::extension_atlas::COOK_SOURCE);
    }
    // Registration also runs when material rendering is switched off.
    h.update(include_bytes!("automotive/registration.rs"));
    // (CM8) a masked body's baked masks: the check, the list, the masks' folder, and each listed
    // file's presence, size and modification time there (a fetch or a bake changes the key).
    h.update(include_bytes!("automotive/masks.rs"));
    h.update(crate::automotive::masks::VEHICLE_MASKS.as_bytes());
    let masks = crate::automotive::masks::Masks::compiled().unwrap_or_default();
    let masks_root = crate::automotive::masks::root(repo_root);
    h.update(masks_root.as_deref().map(|r| r.to_string_lossy().into_owned()).unwrap_or_default().as_bytes());
    for b in js.vehicles.values() {
        for f in b.lods.first().map(|l| masks.files(&l.url)).unwrap_or_default() {
            let meta = masks_root.as_deref().and_then(|r| f.at(r)).and_then(|p| std::fs::metadata(p).ok());
            let stamp = meta.map(|m| {
                let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                (m.len(), t)
            });
            h.update(format!("{stamp:?}").as_bytes());
        }
    }
    // (CM11) a caged body's crash cages, the same way, every level of detail.
    h.update(include_bytes!("automotive/cages.rs"));
    h.update(crate::automotive::cages::VEHICLE_CAGES.as_bytes());
    let cages = crate::automotive::cages::Cages::compiled().unwrap_or_default();
    let cages_root = crate::automotive::cages::root(repo_root);
    h.update(cages_root.as_deref().map(|r| r.to_string_lossy().into_owned()).unwrap_or_default().as_bytes());
    for b in js.vehicles.values() {
        for f in b.lods.first().map(|l| cages.files(&l.url)).unwrap_or_default() {
            let meta = cages_root.as_deref().and_then(|r| f.at(r)).and_then(|p| std::fs::metadata(p).ok());
            let stamp = meta.map(|m| {
                let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                (m.len(), t)
            });
            h.update(format!("{stamp:?}").as_bytes());
        }
    }
    // (`--car-damage`) the dent weights and cages; nothing added without them.
    if opts.car_damage {
        h.update(b"car-damage-dents-v1");
        h.update(include_bytes!("automotive/dent_stream.rs"));
    }
    // (`--car-lamp-master`) the high-mounted stop lamps the cook adds; nothing added without it.
    if opts.high_stop {
        h.update(b"high-stop");
        h.update(include_bytes!("automotive/high_stop.rs"));
    }
    // (CM7) the tyres' measurements and tread maps: the check, the list, the records, the maps'
    // folder, and each listed map's presence, size and modification time there.
    h.update(include_bytes!("automotive/treads.rs"));
    h.update(crate::automotive::treads::VEHICLE_TREADS.as_bytes());
    h.update(crate::automotive::treads::CAR_WHEELS.as_bytes());
    let treads = crate::automotive::treads::Treads::compiled().unwrap_or_default();
    let treads_root = crate::automotive::treads::root(repo_root);
    h.update(treads_root.as_deref().map(|r| r.to_string_lossy().into_owned()).unwrap_or_default().as_bytes());
    for f in treads.files() {
        let meta = treads_root.as_deref().and_then(|r| f.at(r)).and_then(|p| std::fs::metadata(p).ok());
        let stamp = meta.map(|m| {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            (m.len(), t)
        });
        h.update(format!("{stamp:?}").as_bytes());
    }
    h.update(include_bytes!("automotive.rs"));
    h.update(include_bytes!("automotive/surface.rs"));
    h.update(include_bytes!("automotive/records.rs"));
    h.update(include_bytes!("automotive/rebind.rs"));
    // (CM2) the finishes the roles bind, as this run reads them (eo-agents/data/car-finishes.json):
    // an edited value re-cooks; an edit to a master's shared look (a shader constant) does not.
    h.update(format!("{:?}", crate::automotive::records::current().catalog).as_bytes());
    h.update(include_bytes!("vehicles.rs"));
    if let Some(set) = opts.vehicle_materials {
        h.update(b"vehicle-materials-v1");
        h.update(set.0);
    }
    if opts.car_materials {
        h.update(b"car-materials");
        h.update(crate::vehicles::CAR_MATERIALS_VERSION.to_le_bytes());
        // (`--car-panels`) the panels' filter and the badges; nothing added without them.
        if opts.car_panels {
            h.update(b"car-panels");
            h.update(crate::vehicles::CAR_PANELS_VERSION.to_le_bytes());
        }
    }
    // (`--fleet-v4`) the overlay that put fleet-v4's files in `js`; nothing added without it.
    if opts.fleet_v4 {
        h.update(b"fleet-v4");
        h.update(crate::catalog::FLEET_V4.as_bytes());
    }
    if opts.studio_cars {
        h.update(crate::catalog::STUDIO_CARS.as_bytes());
        h.update(b"metro-vertices-v1");
    }
    if opts.fleet_v5 {
        h.update(b"fleet-v5");
        h.update(crate::catalog::fleet_v5().unwrap_or_default().as_bytes());
        // each body's kit (`masks::kit`): a kit made or taken away re-cooks
        for b in js.vehicles.values() {
            let kit = b.lods.first().and_then(|l| crate::automotive::masks::kit::of_url(&l.url).ok().flatten());
            h.update(kit.and_then(|k| std::fs::read(k.dir.join("kit.json")).ok()).unwrap_or_default());
        }
    }
    if opts.sf_city_bus {
        h.update(crate::catalog::CITY_BUS.as_bytes());
    }
    if opts.sf_patrol_sedan {
        h.update(crate::catalog::PATROL_SEDAN.as_bytes());
    }
    // Which vehicle files this checkout holds (a body left out of it is not drawn).
    for b in js.vehicles.values() {
        for l in &b.lods {
            h.update([l.asset().path(repo_root).is_file() as u8]);
        }
    }
    if opts.generate_outfits {
        h.update(include_bytes!("humans.rs"));
        h.update(include_bytes!("humans/head.rs"));
        h.update(include_bytes!("humans/topology.rs"));
        h.update(include_bytes!("humans/refine.rs"));
        h.update(include_bytes!("humans/strands.rs"));
        h.update(include_bytes!("humans/atlas.rs"));
        crate::humans::atlas::fingerprint(&mut h, opts.human_body);
        if opts.portrait_hair != crate::PortraitHair::Source {
            h.update(include_bytes!("portrait_hair.rs"));
            h.update(include_bytes!("portrait_hair/crop.rs"));
            h.update(include_bytes!("portrait_hair/ponytail.rs"));
            h.update(include_bytes!("portrait_hair/waves.rs"));
            h.update(include_bytes!("portrait_hair/lob.rs"));
            h.update([opts.portrait_hair as u8]);
        }
        if let Some(seed) = opts.build_seed {
            h.update(b"human-proportions-2");
            h.update(include_bytes!("humans/build.rs"));
            h.update(seed.to_le_bytes());
        }
        if let Some(seed) = opts.recipe_seed {
            h.update(b"cast-recipes");
            h.update(include_bytes!("library/people_lod.rs"));
            h.update(seed.to_le_bytes());
        }
        h.update(include_bytes!("humans/tops.rs"));
        if opts.human_body != crate::humans::BodyStyle::Original {
            h.update([u8::from(opts.human_body.training()), u8::from(opts.human_body.sculpt())]);
            if opts.human_body.closeup() {
                h.update(b"closeup");
            }
            h.update(include_bytes!("humans/body.rs"));
            h.update(include_bytes!("humans/hands.rs"));
            h.update(include_bytes!("humans/lower.rs"));
        }
        h.update(include_bytes!("humans/animate.rs"));
        h.update(include_bytes!("humans/skin.rs"));
        h.update(crate::humans::skin::INFO.as_bytes());
        if opts.vehicle_poses {
            h.update(include_bytes!("occupants.rs"));
            h.update(include_bytes!("occupants/car_entry.rs"));
            h.update(include_bytes!("occupants/climb.rs"));
            h.update(include_bytes!("bicycle_pedaling.rs"));
            h.update(include_bytes!("pose_edit.rs"));
        }
        h.update(include_bytes!("library.rs"));
        // (`--shared-skeleton`) the crowd's binds and every clip baked on them; nothing added without it.
        if opts.generated_motions && !opts.shared_skeleton {
            h.update(b"generated-motions-v1");
            h.update(include_bytes!("rocketbox.rs"));
            if opts.build_seed.is_some() {
                h.update(include_bytes!("rocketbox/arms.rs"));
            }
            h.update(include_bytes!("humans/refit.rs"));
            h.update(rocketbox::Manifest::digest().as_bytes());
            motion_key(&mut h, motions, opts);
            motions_in_key(&mut h, motions);
        }
        if opts.shared_skeleton {
            h.update(b"shared-skeleton");
            h.update(include_bytes!("humans/refit.rs"));
            for id in crate::humans::refit::CROWD_BINDS {
                h.update(id.as_bytes());
            }
            h.update(rocketbox::COOK_VERSION.to_le_bytes());
            h.update(rocketbox::Manifest::digest().as_bytes());
            motion_key(&mut h, motions, opts);
            motions_in_key(&mut h, motions);
        }
    } else if let PeopleSource::Rocketbox(_) = people {
        h.update(b"rocketbox");
        motion_key(&mut h, motions, opts);
        h.update(rocketbox::COOK_VERSION.to_le_bytes());
        h.update(rocketbox::Manifest::digest().as_bytes());
        // which motions are cooked in.
        motions_in_key(&mut h, motions);
        // (`--npc-hero`) the HD heads, the morphs, the close-up cast; nothing added without them.
        if opts.hd_head || opts.hd_head_2k || opts.morphs || opts.hero_cast {
            h.update(b"hero-people");
            h.update(HERO_COOK_VERSION.to_le_bytes());
            h.update([opts.hd_head as u8, opts.hd_head_2k as u8, opts.morphs as u8, opts.hero_cast as u8]);
        }
    }
    // (`--npc-hero`, `--player-dna`) the cars' cabins; nothing added without them.
    if opts.any_hero() {
        h.update(b"vehicle-cabins");
        h.update(HERO_COOK_VERSION.to_le_bytes());
    }
    eo_assets::glb::sha256_hex(&h.finalize())
}

/// The motion options a bake of the Rocketbox clips and 100STYLE walks depends
/// on (the crowd's, and `--shared-skeleton`'s cast).
fn motion_key(h: &mut Sha256, motions: &MotionRoots, opts: CookOptions) {
    // (`--people-motion`) the steady heads; nothing added without them, so that key is as before.
    if opts.steady_heads && motions.any() {
        h.update(b"steady-heads");
        h.update(STEADY_HEADS_VERSION.to_le_bytes());
        for x in rocketbox::NOD_MEAN.iter().chain(&rocketbox::NOD_FRAME).chain(std::iter::once(&rocketbox::NOD_NECK_SHARE)) {
            h.update(x.to_le_bytes());
        }
    }
    // (`--people-idles`) the wider standing repertoire; nothing added without it.
    if opts.more_idles && motions.any() {
        h.update(b"more-idles");
        h.update(MORE_IDLES_VERSION.to_le_bytes());
        for r in &crate::motion::MORE_IDLES {
            h.update(format!("{}|{}|{}|{}|{}|{}|{}|{}|{:?}", r.name, r.slot, r.female, r.male, r.start_s, r.start_m, r.seconds, r.fps, r.family).as_bytes());
        }
    }
    // (`--npc-life`) the residents' clips and walk, the child avatars; nothing added without it.
    if opts.rich_motions && motions.any() {
        h.update(b"rich-motions");
        h.update(b"child-avatars-v1");
        h.update(RICH_MOTIONS_COOK_VERSION.to_le_bytes());
        h.update(crate::motion::RICH_MOTIONS_VERSION.to_le_bytes());
        for (style, phone) in crate::motion::RICH_STYLES {
            h.update(style.as_bytes());
            h.update([phone as u8]);
        }
        for r in &crate::motion::RICH_ROLES {
            h.update(format!("{}|{}|{}|{}|{}|{}|{}|{}|{:?}", r.name, r.slot, r.female, r.male, r.start_s, r.start_m, r.seconds, r.fps, r.family).as_bytes());
        }
    }
    // Park-lounging & transit commuter loops; nothing added when off so existing cache keys stay untouched.
    if opts.lounge_motions && motions.any() {
        h.update(b"lounge-motions");
        h.update(LOUNGE_MOTIONS_COOK_VERSION.to_le_bytes());
        h.update(crate::motion::LOUNGE_MOTIONS_VERSION.to_le_bytes());
        for r in &crate::motion::LOUNGE_ROLES {
            h.update(format!("{}|{}|{}|{}|{}|{}|{}|{}|{:?}", r.name, r.slot, r.female, r.male, r.start_s, r.start_m, r.seconds, r.fps, r.family).as_bytes());
        }
        h.update(b"transit-motions");
        h.update(crate::motion::TRANSIT_MOTIONS_VERSION.to_le_bytes());
        for r in &crate::motion::TRANSIT_ROLES {
            h.update(format!("{}|{}|{}|{}|{}|{}|{}|{}|{:?}", r.name, r.slot, r.female, r.male, r.start_s, r.start_m, r.seconds, r.fps, r.family).as_bytes());
        }
    }
    // (`--walk-in-shops`) the seated sip; nothing added without it.
    if opts.lounge_motions && crate::motion::walk_in_shops() && motions.any() {
        h.update(b"shop-motions-v1");
    }
    // (`--people-gait`) symmetric facing, foot-grounded multi-gait bake; nothing added without it.
    if opts.realistic_gait && motions.any() {
        h.update(b"realistic-gait");
        h.update(REALISTIC_GAIT_COOK_VERSION.to_le_bytes());
        h.update(crate::motion::REALISTIC_GAIT_VERSION.to_le_bytes());
        for (name, clip_id, kind) in crate::motion::GAIT_CLIPS {
            h.update(name.as_bytes());
            h.update(clip_id.as_bytes());
            h.update([kind as u8]);
            let present = motions.styles.as_ref().is_some_and(|root| {
                let rel = crate::motion::style_clip_file(clip_id);
                rel.split('/').fold(root.to_path_buf(), |acc, c| acc.join(c)).is_file()
            });
            h.update([present as u8]);
        }
    }
    // (`--npc-hero-gait`) 8 multi-performer HOLD Vicon NPC walk/run cycles; nothing added when off.
    if opts.npc_hero_gait && motions.any() {
        h.update(b"npc-hero-gait");
        h.update(crate::npc_gait::NPC_HERO_GAIT_COOK_VERSION.to_le_bytes());
        h.update(crate::cmu_retarget::HERO_DB_VERSION.to_le_bytes());
        h.update(eo_assets::glb::sha256_hex(crate::cmu_retarget::HERO_MOTIONS_MANIFEST_JSON.as_bytes()).as_bytes());
        let hero_present = eo_data::external::HERO_MOTIONS.root().is_some_and(|d| d.join("hold").is_dir());
        h.update([hero_present as u8]);
    }
    // (`--no-corridor-life`) SF human atlas calibration and slope/stair/carry cycles; nothing added when off.
    if opts.corridor_life {
        h.update(b"corridor-life");
        h.update(CORRIDOR_LIFE_COOK_VERSION.to_le_bytes());
        if motions.any() {
            h.update(crate::motion::CORRIDOR_GAIT_VERSION.to_le_bytes());
        }
    }
}

/// Which motion copies are cooked in (the clips' and walks' manifests).
fn motions_in_key(h: &mut Sha256, motions: &MotionRoots) {
    if motions.any() {
        h.update(b"rocketbox-motions");
        h.update(crate::motion::COOK_VERSION.to_le_bytes());
        if motions.clips.is_some() {
            h.update(b"clips");
            h.update(eo_assets::glb::sha256_hex(crate::motion::CLIPS_MANIFEST_JSON.as_bytes()).as_bytes());
        }
        if motions.styles.is_some() {
            h.update(b"styles");
            h.update(eo_assets::glb::sha256_hex(crate::motion::STYLES_MANIFEST_JSON.as_bytes()).as_bytes());
            // The walked styles themselves, so trimming the list re-cooks.
            for (style, phone) in crate::motion::STYLES {
                h.update(style.as_bytes());
                h.update([phone as u8]);
            }
        }
    }
}

pub fn cache_path(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join("agents").join(format!("{key}.eoal"))
}

/// (`--player-dna`) The unified digital-human library's own cache file.
pub fn hum1_cache_path(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join("agents").join(format!("{key}.hum1"))
}

fn hum1_cache_key(base_key: &str, manifest_digest: &str, opts: CookOptions) -> String {
    let mut h = Sha256::new();
    h.update(crate::human_dna::HUM1_MAGIC);
    h.update(crate::human_dna::HUMAN_DNA_COOK_VERSION.to_le_bytes());
    h.update(base_key.as_bytes());
    h.update(manifest_digest.as_bytes());
    h.update([opts.hd_head_2k as u8, opts.rich_motions as u8, opts.steady_heads as u8, opts.more_idles as u8]);
    // (`--npc-hero-gait`) 8 multi-performer HOLD Vicon walk/run cycles baked onto DNA Bip01 skeletons; nothing added when off.
    if opts.npc_hero_gait {
        h.update(b"npc-hero-gait");
        h.update(crate::npc_gait::NPC_HERO_GAIT_COOK_VERSION.to_le_bytes());
        h.update(crate::cmu_retarget::HERO_DB_VERSION.to_le_bytes());
        h.update(eo_assets::glb::sha256_hex(crate::cmu_retarget::HERO_MOTIONS_MANIFEST_JSON.as_bytes()).as_bytes());
        let hero_present = eo_data::external::HERO_MOTIONS.root().is_some_and(|d| d.join("hold").is_dir());
        h.update([hero_present as u8]);
    }
    eo_assets::glb::sha256_hex(&h.finalize())
}

impl Library {
    fn prepare_live_mesh_spans(&mut self) {
        let mut spans = Vec::new();
        for &model in self.meta.people_models.iter().chain(&self.meta.child_models) {
            let Some(person) = self.models.get(model as usize) else { continue };
            if person.class != CLASS_PERSON || self.meta.hero_models.iter().any(|h| h.model == model) {
                continue;
            }
            let id = person.meshes[0] as usize;
            let Some(&mesh) = self.meshes.get(id) else { continue };
            if spans.len() <= id {
                spans.resize(id + 1, None);
            }
            spans[id] = Some((mesh, self.referenced_vertices(&mesh)));
        }
        self.meta.live_mesh_spans = LiveMeshSpans(std::sync::Arc::new(spans));
    }

    fn opaque_indices(&self, mesh: &GpuMesh) -> Option<&[u32]> {
        self.indices.get(mesh.first_index as usize..)?.get(..mesh.index_count as usize)
    }

    fn referenced_vertices(&self, mesh: &GpuMesh) -> u32 {
        self.opaque_indices(mesh)
            .and_then(|indices| indices.iter().copied().max())
            .and_then(|last| last.checked_add(1))
            .unwrap_or(0)
    }

    pub(crate) fn live_vertex_count(&self, id: u32, mesh: &GpuMesh) -> u32 {
        if self.opaque_indices(mesh).is_none() {
            return 0;
        }
        // Synthetic libraries and meshes replaced after preparation use their own range.
        let count = self.meta.live_mesh_spans.0.get(id as usize)
            .and_then(Option::as_ref)
            .filter(|(source, _)| source == mesh)
            .map_or_else(|| self.referenced_vertices(mesh), |(_, count)| *count);
        count.min(self.vertices.len().saturating_sub(mesh.base_vertex as usize) as u32)
    }

    /// The close-up generator uses its first surface's base channels for
    /// the orbital centre, lid span, lip radius and lid height. Both pose
    /// selection and rendering use the same test for the legacy swatch.
    pub fn generated_lid_fit(&self, mesh: &GpuMesh) -> Option<[f32; 4]> {
        if mesh.index_count == 0 {
            return None;
        }
        let base = usize::try_from(mesh.base_vertex).ok()?;
        let index = *self.indices.get(mesh.first_index as usize)?;
        let v = self.vertices.get(base.checked_add(index as usize)?)?;
        let mat = self.materials.get((v.tag & 0xffff) as usize)?;
        (mat.params[3] > 0.0
            && (0.0..0.1).contains(&mat.base[0])
            && (0.0..0.1).contains(&mat.base[1]))
            .then_some(mat.base)
    }

    /// Append the selected local player after loading the normal agent cache.
    /// The cache contains only the city library and the original player fallback.
    pub fn install_test_player(&mut self, selection: &crate::test_characters::Selection) -> Result<()> {
        use crate::test_characters::{PlayerBody, Pose};
        use glam::Vec3;

        anyhow::ensure!(self.test_player.is_none() && self.meshes.len() < MAX_MESHES, "no free agent mesh for the test player");
        let mut body = crate::test_characters::cook(selection)?;
        // (before anything else changes, so a refusal leaves the library as it was)
        let layer = self.join_atlas(std::mem::take(&mut body.atlas))?;
        let preview = selection.preview.as_deref().map(|name| body.rig.clip(name).expect("verified preview name"));
        let mut bind = Pose::default();
        bind.sample(&body.rig, preview.unwrap_or_else(|| body.rig.idle()), 0.0, preview.is_some(), 1.0);
        let palette = (self.bones.len() / 3) as u32;
        let joints = (bind.rows.len() / 3) as u32;
        self.bones.extend(bind.rows);

        let model = self.models.len() as u32;
        let min = Vec3::from(body.tier.min);
        let max = Vec3::from(body.tier.max);
        // Include the reach of the authored transitions when culling previews.
        let radius = (max - min).length() * 0.5 + 3.0;
        let mut builder = Builder { lib: std::mem::take(self), mat_ids: HashMap::new() };
        let material = builder.material(&AgentMaterial {
            base: [1.0; 4], params: [1.0, 0.0, body.normal_strength, 0.0], layer, flags: M_ATLAS, ..Default::default()
        });
        let mesh = builder.tier(&body.tier, material, palette, joints);
        builder.lib.meshes[mesh as usize].pad[2] = 1; // renderer reads one live palette
        builder.lib.models.push(GpuModel {
            meshes: [mesh; LODS], class: CLASS_PERSON, skeleton: palette, joints, radius,
            center: ((min + max) * 0.5).to_array(), ..Default::default()
        });
        builder.lib.meta.model_names.push(selection.id.clone());
        builder.lib.test_player = Some(PlayerBody { rig: body.rig, model, palette, preview, height: max.y - min.y });
        builder.sync_hero_extra_len();
        *self = builder.lib;
        Ok(())
    }

    /// (`--hero-locomotion`) Attach a dedicated live-palette clone of the player model
    /// and load (or cook & cache) the continuous 60 fps motion-matching database.
    /// Returns `Ok(false)` gracefully if `external/hero-motions` is not installed.
    pub fn install_hero_locomotion(&mut self, cache_dir: Option<&Path>) -> Result<bool> {
        if self.hero_locomotion.is_some() || self.meta.people_models.is_empty() {
            return Ok(false);
        }
        let Some(base_model_idx) = self.models.get(self.meta.player_model as usize).copied() else {
            return Ok(false);
        };
        let player_pool = self
            .meta
            .people_models
            .iter()
            .position(|&m| m == self.meta.player_model)
            .unwrap_or(0);
        let group_idx = self
            .meta
            .motion
            .person_group
            .get(player_pool)
            .copied()
            .unwrap_or(0) as usize;
        let Some(bind) = self
            .meta
            .motion
            .group_bind
            .get(group_idx)
            .filter(|b| b.len() >= crate::pose_pool::LIVE_POSE_JOINTS)
            .cloned()
        else {
            return Ok(false);
        };
        let joints = crate::pose_pool::LIVE_POSE_JOINTS as u32;
        let needed_meshes = base_model_idx.meshes.iter().filter(|&&mi| mi != NO_MESH).count();
        anyhow::ensure!(
            self.meshes.len() + needed_meshes <= MAX_MESHES,
            "no free agent mesh slots for hero locomotion live palette"
        );

        // Sample the player's own native Rocketbox neutral idle pose for calm standing rest.
        let idle_bip = self
            .meshes
            .get(base_model_idx.meshes[0] as usize)
            .map(|mesh| {
                let idle_phase = self.meta.motion.clip_phase(crate::CLIP_IDLE as usize, 0, 0.0);
                crate::pose_pool::sample_baked_slot(
                    self,
                    mesh.pad[0] as usize,
                    mesh.pad[1] as usize,
                    crate::CLIP_IDLE as usize,
                    idle_phase,
                    &bind,
                )
            })
            .unwrap_or_else(|| crate::pose_pool::BipPose::bind(&bind));
        let idle_core = crate::cmu_retarget::core_pose_from_bip(&idle_bip);

        let t0 = std::time::Instant::now();
        let Some((db, hit)) = crate::cmu_retarget::load_or_build(&bind, idle_core, cache_dir)? else {
            return Ok(false);
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "startup: hero-locomotion {} ({:.1} ms, {} clips, {} poses, {} searchable)",
            if hit { "cache hit" } else { "cooked" },
            ms,
            db.clips.len(),
            db.poses.len(),
            db.search_frames.len()
        );

        // Append one 55-joint live palette initialized to the standing idle pose.
        let palette = (self.bones.len() / 3) as u32;
        crate::hero_locomotion::write_skin_rows_exact(&idle_bip, &bind, joints as usize, &mut self.bones);

        // Clone the player model's LOD mesh headers (zero vertex/index/material duplication!)
        // pointing each LOD at the live palette (`pad[0] = palette`, `pad[1] = joints`, `pad[2] = 1`).
        let mut live_meshes = [NO_MESH; LODS];
        for (slot, &mi) in base_model_idx.meshes.iter().enumerate() {
            if mi == NO_MESH {
                continue;
            }
            let Some(mut gm) = self.meshes.get(mi as usize).copied() else {
                continue;
            };
            gm.pad = [palette, joints, 1];
            let new_mi = self.meshes.len() as u32;
            self.meshes.push(gm);
            live_meshes[slot] = new_mi;
        }
        let model = self.models.len() as u32;
        let mut live_model = base_model_idx;
        live_model.meshes = live_meshes;
        // Keep `live_model.skeleton` and `live_model.pad` pointing to the baked skeleton & contact
        // anchors so ground contact / capsule shaders stay valid with zero shader edits.
        self.models.push(live_model);
        self.meta.model_names.push("player_hero_live".to_string());
        self.hero_locomotion = Some(HeroLocomotionAssets { model, palette, joints, db, bind });
        Ok(true)
    }

    /// Attach a lightweight 55-joint live-palette clone of the player model for procedural
    /// stair climbing/descending IK, door/wall-button reach IK, and smooth sofa/chair sitting
    /// (zero external motion-pack requirement; reuses the `hero_palette_offset` GPU bone slot).
    pub fn install_player_live_rig(&mut self) -> Result<bool> {
        if self.hero_locomotion.is_some() || self.player_live_rig.is_some() || self.meta.people_models.is_empty() {
            return Ok(false);
        }
        let Some(base_model_idx) = self.models.get(self.meta.player_model as usize).copied() else {
            return Ok(false);
        };
        let player_pool = self
            .meta
            .people_models
            .iter()
            .position(|&m| m == self.meta.player_model)
            .unwrap_or(0);
        let group_idx = self
            .meta
            .motion
            .person_group
            .get(player_pool)
            .copied()
            .unwrap_or(0) as usize;
        let Some(bind) = self
            .meta
            .motion
            .group_bind
            .get(group_idx)
            .filter(|b| b.len() >= crate::pose_pool::LIVE_POSE_JOINTS)
            .cloned()
        else {
            return Ok(false);
        };
        let joints = crate::pose_pool::LIVE_POSE_JOINTS as u32;
        let needed_meshes = base_model_idx.meshes.iter().filter(|&&mi| mi != NO_MESH).count();
        if self.meshes.len() + needed_meshes > MAX_MESHES {
            return Ok(false);
        }
        let idle_bip = self
            .meshes
            .get(base_model_idx.meshes[0] as usize)
            .map(|mesh| {
                let idle_phase = self.meta.motion.clip_phase(crate::CLIP_IDLE as usize, 0, 0.0);
                crate::pose_pool::sample_baked_slot(
                    self,
                    mesh.pad[0] as usize,
                    mesh.pad[1] as usize,
                    crate::CLIP_IDLE as usize,
                    idle_phase,
                    &bind,
                )
            })
            .unwrap_or_else(|| crate::pose_pool::BipPose::bind(&bind));
        let palette = (self.bones.len() / 3) as u32;
        crate::hero_locomotion::write_skin_rows_exact(&idle_bip, &bind, joints as usize, &mut self.bones);
        let mut live_meshes = [NO_MESH; LODS];
        for (slot, &mi) in base_model_idx.meshes.iter().enumerate() {
            if mi == NO_MESH {
                continue;
            }
            let Some(mut gm) = self.meshes.get(mi as usize).copied() else {
                continue;
            };
            gm.pad = [palette, joints, 1];
            let new_mi = self.meshes.len() as u32;
            self.meshes.push(gm);
            live_meshes[slot] = new_mi;
        }
        let model = self.models.len() as u32;
        let mut live_model = base_model_idx;
        live_model.meshes = live_meshes;
        self.models.push(live_model);
        self.meta.model_names.push("player_live_rig".to_string());
        self.player_live_rig = Some(crate::player_rig::PlayerLiveRig { model, palette, joints, bind });
        Ok(true)
    }

    /// (`--npc-hero`) A car model's seats, steering wheel and door hinges (None without the hero cook).
    pub fn cabin(&self, model: u32) -> Option<&VehicleCabinMeta> {
        let name = self.meta.model_names.get(model as usize)?;
        self.meta.vehicle_cabins.get(name)
    }

    /// Load from the cache, else cook from the GLBs (and write the cache).
    /// The street people are the Rocketbox people when the people folder
    /// holds a copy (`rocketbox::root_from_env`), else there are none.
    pub fn load(repo_root: &Path, cache_dir: Option<&Path>) -> Result<Self> {
        Self::load_with(repo_root, cache_dir, &PeopleSource::from_env())
    }

    /// `load` with the people source chosen by the caller (`--no-rocketbox`).
    pub fn load_with(repo_root: &Path, cache_dir: Option<&Path>, people: &PeopleSource) -> Result<Self> {
        Self::load_opts(repo_root, cache_dir, people, CookOptions::default())
    }

    /// `load_with` and the cook options (`--car-detail`: the far bodies).
    pub fn load_opts(repo_root: &Path, cache_dir: Option<&Path>, people: &PeopleSource, opts: CookOptions) -> Result<Self> {
        Self::load_replacing(repo_root, cache_dir, people, opts, &BTreeMap::new())
    }

    /// `load_opts` with some vehicle files read from other paths (by their path in the tree,
    /// `public/assets/...`), unverified: cooked whole and never cached (the cache is not read either).
    /// A path no vehicle of the library reads is an error.
    pub fn load_replacing(repo_root: &Path, cache_dir: Option<&Path>, people: &PeopleSource, opts: CookOptions, replaced: &BTreeMap<String, PathBuf>) -> Result<Self> {
        let cache_dir = cache_dir.filter(|_| replaced.is_empty());
        let t = Instant::now();
        let mut js = AgentsJs::load_fleet(opts.fleet_v4)?;
        if opts.studio_cars {
            js.apply_studio_cars()?;
        }
        if opts.fleet_v5 {
            js.apply_fleet_v5()?;
        }
        if opts.sf_city_bus {
            js.apply_city_bus()?;
        }
        if opts.sf_patrol_sedan {
            js.apply_sf_patrol_sedan()?;
        }
        crate::catalog::PATROL_SEDAN_LOADED.store(opts.sf_patrol_sedan, std::sync::atomic::Ordering::Relaxed);
        // the Rocketbox clips and the 100STYLE walks, when present and not switched off
        // (`--shared-skeleton`: they move the original cast too).
        let wants_motions = matches!(people, PeopleSource::Rocketbox(_)) || (opts.generate_outfits && (opts.shared_skeleton || opts.generated_motions));
        let motions = if wants_motions { MotionRoots::from_env() } else { MotionRoots::default() };
        let key = cache_key(repo_root, &js, people, &motions, opts);
        // (`--player-dna`) the unified digital-human library has a `HUM1` cache of its own.
        let dna_root = if !opts.generate_outfits && opts.human_dna && !matches!(people, PeopleSource::Off) { crate::human_dna::generated_root() } else { None };
        let dna_key = dna_root.as_ref().and_then(|gr| {
            let raw = std::fs::read(gr.join("manifest.json")).ok()?;
            Some(hum1_cache_key(&key, &eo_assets::glb::sha256_hex(&raw), opts))
        });
        let lods = || js.vehicles.iter().map(|(id, b)| (id.clone(), b.lods.clone())).collect();
        let verify_maps = |mut lib: Self| -> Result<Self> {
            lib.meta.verify_vehicle_images(repo_root, &js)?;
            lib.meta.vehicle_lods = lods();
            Ok(lib)
        };
        if let (Some(dir), Some(dk)) = (cache_dir, dna_key.as_deref()) {
            let p = hum1_cache_path(dir, dk);
            if p.exists() {
                match read_hum1_cache(&p).and_then(verify_maps) {
                    Ok(mut lib) => {
                        if opts.bicycle { crate::bicycle::Manifest::compiled().verified(repo_root)?; }
                        lib.from_cache = true;
                        lib.install_runtime_models(repo_root, opts);
                        lib.load_ms = t.elapsed().as_secs_f64() * 1e3;
                        lib.cache_path = Some(p);
                        say_people(&lib, people, &motions);
                        say_vehicles(&lib);
                        return Ok(lib);
                    }
                    Err(e) => eprintln!("agents: HUM1 cache {} refused ({e:#}); cooking again", p.display()),
                }
            }
        } else if let Some(dir) = cache_dir {
            let p = cache_path(dir, &key);
            if p.exists() {
                match read_cache(&p).and_then(verify_maps) {
                    Ok(mut lib) => {
                        if opts.generate_outfits { crate::humans::skin::verified(repo_root)?; }
                        if opts.bicycle { crate::bicycle::Manifest::compiled().verified(repo_root)?; }
                        lib.from_cache = true;
                        lib.install_runtime_models(repo_root, opts);
                        lib.load_ms = t.elapsed().as_secs_f64() * 1e3;
                        lib.cache_path = Some(p);
                        say_people(&lib, people, &motions);
                        say_vehicles(&lib);
                        return Ok(lib);
                    }
                    Err(e) => eprintln!("agents: cache {} refused ({e:#}); cooking again", p.display()),
                }
            }
        }
        let mut lib = cook_replacing(repo_root, &js, people, &motions, opts, replaced)?;
        lib.meta.vehicle_lods = lods();
        // a library without its people is not cached (the next start tries them again).
        if let Some(dir) = cache_dir.filter(|_| !lib.meta.retry_vehicle_maps && lib.meta.people_fallback.is_none() && lib.meta.motion.fallback.is_empty()) {
            if lib.meta.people_source == "human-dna" {
                // (`--player-dna`) its own cache, never the `.eoal` one.
                if let Some(dk) = dna_key.as_deref() {
                    let p = hum1_cache_path(dir, dk);
                    if let Err(e) = write_hum1_cache(&p, &lib) {
                        eprintln!("agents: could not write HUM1 {} ({e:#})", p.display());
                    } else {
                        lib.cache_path = Some(p);
                    }
                }
            } else {
                let p = cache_path(dir, &key);
                if let Err(e) = write_cache(&p, &lib) {
                    eprintln!("agents: could not write {} ({e:#})", p.display());
                } else {
                    lib.cache_path = Some(p);
                }
            }
        }
        lib.install_runtime_models(repo_root, opts);
        lib.load_ms = t.elapsed().as_secs_f64() * 1e3;
        say_people(&lib, people, &motions);
        say_vehicles(&lib);
        Ok(lib)
    }

    /// Append the ground-contact patch (`rig::contact_body`) as a model of
    /// its own, every level of detail the same quad, where the cull can still
    /// address another mesh. Idempotent.
    pub fn add_contact_model(&mut self) {
        if self.meta.contact_model.is_some() || self.meshes.len() >= MAX_MESHES {
            return;
        }
        let b = crate::rig::contact_body();
        let mat0 = self.materials.len() as u32;
        self.materials.extend_from_slice(&b.materials);
        let base = self.vertices.len() as i32;
        for v in &b.vertices {
            let mut v = *v;
            v.tag = (v.tag & !0xffff) | (mat0 + (v.tag & 0xffff));
            self.vertices.push(v);
        }
        if !self.hero_extra.is_empty() {
            self.hero_extra.resize(self.vertices.len(), HeroVertexExtra { tangent: [127, 0, 0, 127], attrs: [255, 128, 255, 0], hd_uv: [0, 0], morph_vertex: u32::MAX });
        }
        let first = self.indices.len() as u32;
        self.indices.extend_from_slice(&b.opaque);
        let glass_first = self.indices.len() as u32;
        self.indices.extend_from_slice(&b.glass);
        self.meshes.push(GpuMesh { first_index: first, index_count: b.opaque.len() as u32, glass_first, glass_count: b.glass.len() as u32, base_vertex: base, pad: [0; 3] });
        self.meta.mesh_triangles.push(b.triangles);
        let mesh = self.meshes.len() as u32 - 1;
        let m = self.models.len() as u32;
        // The quad spans [-1, 1] in x and z; the instance scale is its half size in metres.
        self.models.push(GpuModel { meshes: [mesh; LODS], wheel: [[0.0; 4]; 4], center: [0.0; 3], radius: std::f32::consts::SQRT_2, class: CLASS_VEHICLE, skeleton: 0, joints: 0, wheel_radius: 0.0, driver_door: [0.0; 4], pad: [0; 4] });
        self.meta.model_names.push("contact".into());
        self.meta.contact_model = Some(m);
    }

    // Appended only after cache publication. Keep the HUM1 and ordinary
    // warm paths in lockstep with a fresh cook, including corridor-only dogs.
    pub(crate) fn install_runtime_models(&mut self, repo_root: &Path, opts: CookOptions) {
        self.add_contact_model();
        if opts.handheld_props || opts.corridor_life {
            self.install_props_with_grip(repo_root, opts.carry_grip);
        }
        if opts.creatures {
            self.install_creatures(repo_root);
        } else if opts.corridor_life {
            self.install_corridor_dog(repo_root);
        }
    }

    /// (`--npc-life`) Append the handheld prop models (`props::ALL_PROPS`) and the
    /// companion dog after loading, where the cull can still address their meshes.
    /// Not cooked: the cache is the same with or without them. Idempotent.
    pub fn install_handheld_props(&mut self, repo_root: &Path) {
        self.install_props_with_grip(repo_root, false);
    }

    pub(crate) fn install_props_with_grip(&mut self, repo_root: &Path, carry_grip: bool) {
        if self.meta.handheld_prop_models.len() == crate::props::HANDHELD_PROP_COUNT {
            return;
        }
        self.meta.carry_grip_requested = carry_grip;
        let mut models = vec![NO_MESH; crate::props::HANDHELD_PROP_COUNT];
        for (slot, &kind) in crate::props::ALL_PROPS.iter().enumerate() {
            if self.meshes.len() >= MAX_MESHES {
                break;
            }
            let (mut body, verified) = crate::props::load_prop_with_uv(repo_root, kind, carry_grip);
            let name = crate::props::prop_model_name(kind);
            if carry_grip {
                use eo_sim::output::HeldPropKind;
                self.meta.carry_grip[slot] = match kind {
                    HeldPropKind::CoffeeCup if verified && crate::props::measured_sleeve(&body) => true,
                    HeldPropKind::CoffeeCup => {
                        eprintln!("agents: no verified sleeve match, keeping the original cup grip");
                        false
                    }
                    HeldPropKind::GroceryBag if verified && crate::props::seat_groceries(&mut body) => true,
                    HeldPropKind::GroceryBag => {
                        eprintln!("agents: no matching paper loops or packing clearance, keeping the original grocery grip");
                        false
                    }
                    _ => false,
                };
            }
            models[slot] = self.append_static_body(&body, name, 0.15);
        }
        self.meta.handheld_prop_models = models;
        if let Some(slot) = crate::props::prop_slot(eo_sim::output::HeldPropKind::Phone) {
            if let Some(&pm) = self.meta.handheld_prop_models.get(slot).filter(|&&m| m != NO_MESH) {
                self.meta.phone_model = Some(pm);
            }
        }
        if self.meta.dog_model.is_none() && self.meshes.len() < MAX_MESHES {
            let body = crate::props::dog_companion_body();
            self.meta.dog_model = Some(self.append_static_body(&body, "prop-dog-companion", 0.25));
        }
    }

    /// (`CookOptions::creatures`) Append the animals (`creatures::ALL`), a
    /// leash's segment and the dog's two props after loading, where the cull
    /// can still address their meshes (and before a test player's live
    /// palette, which must end the joint buffer). Not cooked: the cache and
    /// its key are the same with or without them. An animal whose files are
    /// missing or refused is left out, and said so. Idempotent.
    pub fn install_creatures(&mut self, repo_root: &Path) {
        if self.meta.leash_model.is_some() {
            return;
        }
        for spec in crate::creatures::ALL {
            if self.meshes.len() + LODS > MAX_MESHES {
                eprintln!("agents: no agent mesh left for the creature {}", spec.name);
                break;
            }
            match crate::creatures::cook(repo_root, spec).and_then(|c| self.append_creature(c)) {
                Ok(_) => {}
                Err(e) => eprintln!("agents: creature {} not drawn ({e:#})", spec.name),
            }
        }
        if self.meshes.len() < MAX_MESHES {
            let body = crate::creatures::leash_segment_body();
            let m = self.append_static_body(&body, "leash-segment", 0.0);
            self.models[m as usize].class = crate::CLASS_CREATURE;
            self.models[m as usize].pad[3] = crate::CREATURE_STRETCH;
            self.meta.leash_model = Some(m);
        }
        let dir = repo_root.join(crate::creatures::DIR);
        for (file, name) in [("dog-puddle.glb", "dog-puddle"), ("dog-poop.glb", "dog-poop")] {
            let path = dir.join(file);
            if self.meshes.len() >= MAX_MESHES || !path.is_file() {
                continue;
            }
            match crate::props::load_prop_glb(&path) {
                Ok(body) => {
                    let m = Some(self.append_static_body(&body, name, 0.05));
                    if name == "dog-puddle" {
                        self.meta.dog_puddle_model = m;
                    } else {
                        self.meta.dog_poop_model = m;
                    }
                }
                Err(e) => eprintln!("agents: {} refused ({e:#})", path.display()),
            }
        }
    }

    /// (`--no-corridor-life`) Append ONLY the shipped skinned French bulldog and
    /// catenary leash segment for corridor dog walkers (5 meshes total, leaving
    /// birds/puddles unloaded unless `CookOptions::creatures` is also set). Idempotent.
    pub fn install_corridor_dog(&mut self, repo_root: &Path) {
        if self.creature(crate::creatures::BULLDOG.name).is_none() && self.meshes.len() + LODS <= MAX_MESHES {
            if let Err(e) = crate::creatures::cook(repo_root, &crate::creatures::BULLDOG).and_then(|c| self.append_creature(c)) {
                eprintln!("agents: corridor bulldog not drawn ({e:#})");
            }
        }
        if self.meta.leash_model.is_none() && self.meshes.len() < MAX_MESHES {
            let body = crate::creatures::leash_segment_body();
            let m = self.append_static_body(&body, "leash-segment", 0.0);
            self.models[m as usize].class = crate::CLASS_CREATURE;
            self.models[m as usize].pad[3] = crate::CREATURE_STRETCH;
            self.meta.leash_model = Some(m);
        }
    }

    /// Append one more body's atlas; returns its layer. The atlases are one
    /// texture array, so it takes the library's size and format: the generated
    /// cast's are plain RGBA8, and a compressed body joins them at its own mip
    /// of their size. One that cannot is refused and nothing changes.
    pub(crate) fn join_atlas(&mut self, mut atlas: Atlas) -> Result<i32> {
        if self.atlases.first().is_some_and(|a| a.bc_levels == 0) {
            atlas = plain_atlas(atlas, self.meta.atlas_res);
        }
        if let Some(a) = self.atlases.first() {
            anyhow::ensure!(atlas.res == self.meta.atlas_res && atlas.bc_levels == a.bc_levels, "its atlas ({} px, {} levels) is not the library's ({} px, {} levels)", atlas.res, atlas.bc_levels, self.meta.atlas_res, a.bc_levels);
        } else {
            self.meta.atlas_res = atlas.res;
        }
        self.atlases.push(atlas);
        Ok(self.atlases.len() as i32 - 1)
    }

    /// Append one cooked creature: its bake to the joint buffer, its atlas, its
    /// four levels of detail and its model; returns the model.
    fn append_creature(&mut self, c: crate::creatures::Cooked) -> Result<u32> {
        let layer = self.join_atlas(c.atlas)?;
        let skeleton = (self.bones.len() / 3) as u32;
        self.bones.extend_from_slice(&c.bones);
        let mut builder = Builder { lib: std::mem::take(self), mat_ids: HashMap::new() };
        let material = builder.material(&AgentMaterial { base: [1.0; 4], params: [1.0, 0.0, c.normal_strength, 0.0], layer, flags: M_ATLAS, ..Default::default() });
        let meshes: [u32; LODS] = std::array::from_fn(|i| builder.tier(&c.tiers[i], material, skeleton, c.joints));
        let model = builder.lib.models.len() as u32;
        let m = c.meta;
        builder.lib.models.push(GpuModel {
            meshes,
            wheel: [m.slot_frames.map(|f| f as f32), m.slot_base.map(|b| b as f32), [0.0; 4], [0.0; 4]],
            center: c.center,
            radius: c.radius,
            class: crate::CLASS_CREATURE,
            skeleton,
            joints: c.joints,
            ..Default::default()
        });
        builder.lib.meta.model_names.push(format!("creature-{}", m.name));
        builder.lib.meta.creatures.push(crate::creatures::CreatureMeta { model, ..m });
        *self = builder.lib;
        Ok(model)
    }

    /// Append the creature `spec` cooked from the files in `dir` (tests and
    /// tools; the game's are `install_creatures`'): returns its model.
    pub fn install_creature_from(&mut self, dir: &Path, spec: &crate::creatures::Spec) -> Result<u32> {
        anyhow::ensure!(self.meshes.len() + LODS <= MAX_MESHES, "no agent mesh left for the creature {}", spec.name);
        let c = crate::creatures::cook_in(dir, spec)?;
        self.append_creature(c)
    }

    /// The creature named `name` (`creatures::Spec::name`), when it was installed.
    pub fn creature(&self, name: &str) -> Option<&crate::creatures::CreatureMeta> {
        self.meta.creatures.iter().find(|c| c.name == name)
    }

    /// True if `family` is baked into this library's standing motion tables
    /// (e.g. `Family::SitBench`, `Family::SitDown`, `Family::StandUp`, `Family::LeanWall`, `Family::PhoneBrowse`).
    pub fn has_motion_family(&self, family: crate::motion::Family) -> bool {
        self.meta.motion.has_family(family)
    }

    /// Duration in seconds of the baked loop/transition for `family` (None if not baked).
    pub fn motion_family_seconds(&self, family: crate::motion::Family, key: &str) -> Option<f64> {
        self.meta.motion.family_seconds(family, key)
    }

    /// Apply a looping standing/seated motion `family` (`SitBench`, `SitBenchPhone`,
    /// `LeanWall`, `PhoneBrowse`, etc.) to `agent`, setting `clip`, `clip_phase`, and `speed = 0.0`.
    /// Returns `false` if `family` is not baked in this library.
    pub fn apply_motion_loop(&self, agent: &mut crate::GpuAgent, family: crate::motion::Family, key: &str, time_s: f64, phase_off: f64) -> bool {
        let Some((slot, phase)) = self.meta.motion.sample_loop(family, key, time_s, phase_off) else {
            return false;
        };
        agent.clip = slot;
        agent.clip_phase = phase;
        agent.speed = 0.0;
        true
    }

    /// Apply a one-shot transition clip (`Family::SitDown` or `Family::StandUp`) at
    /// clamped progress `0.0..=1.0` to `agent`, setting `clip`, `clip_phase`, and `speed = 0.0`.
    /// Never wraps `1.0` back to frame `0`. Returns `false` if `family` is not baked.
    pub fn apply_motion_transition(&self, agent: &mut crate::GpuAgent, family: crate::motion::Family, key: &str, progress: f64) -> bool {
        let Some((slot, phase)) = self.meta.motion.sample_transition(family, key, progress) else {
            return false;
        };
        agent.clip = slot;
        agent.clip_phase = phase;
        agent.speed = 0.0;
        true
    }

    /// Best available 3D smartphone prop model index: prefers the detailed Blender
    /// `smartphone.glb` installed via `props::prop_slot(HeldPropKind::Phone)` when
    /// handheld props are loaded, falling back to `meta.phone_model` (always cooked).
    pub fn phone_prop_model(&self) -> Option<u32> {
        crate::props::prop_slot(eo_sim::output::HeldPropKind::Phone)
            .and_then(|slot| self.meta.handheld_prop_models.get(slot).copied())
            .filter(|&m| m != NO_MESH)
            .or(self.meta.phone_model)
    }

    /// Append one static body (every level of detail the same mesh) as a model of its own.
    pub(crate) fn append_static_body(&mut self, body: &CookedBody, name: &str, min_radius: f32) -> u32 {
        let mat0 = self.materials.len() as u32;
        self.materials.extend_from_slice(&body.materials);
        let base = self.vertices.len() as i32;
        for v in &body.vertices {
            let mut v = *v;
            v.tag = (v.tag & !0xffff) | (mat0 + (v.tag & 0xffff));
            self.vertices.push(v);
        }
        if !self.hero_extra.is_empty() {
            self.hero_extra.resize(self.vertices.len(), HeroVertexExtra { tangent: [127, 0, 0, 127], attrs: [255, 128, 255, 0], hd_uv: [0, 0], morph_vertex: u32::MAX });
        }
        let first = self.indices.len() as u32;
        self.indices.extend_from_slice(&body.opaque);
        let glass_first = self.indices.len() as u32;
        self.indices.extend_from_slice(&body.glass);
        self.meshes.push(GpuMesh { first_index: first, index_count: body.opaque.len() as u32, glass_first, glass_count: body.glass.len() as u32, base_vertex: base, pad: [0; 3] });
        self.meta.mesh_triangles.push(body.triangles);
        let mesh = self.meshes.len() as u32 - 1;
        let c = [(body.min[0] + body.max[0]) * 0.5, (body.min[1] + body.max[1]) * 0.5, (body.min[2] + body.max[2]) * 0.5];
        let r = (0..3).map(|k| (body.max[k] - body.min[k]).powi(2)).sum::<f32>().sqrt() * 0.5;
        let m = self.models.len() as u32;
        self.models.push(GpuModel { meshes: [mesh; LODS], wheel: [[0.0; 4]; 4], center: c, radius: r.max(min_radius), class: CLASS_VEHICLE, skeleton: 0, joints: 0, wheel_radius: 0.0, driver_door: [0.0; 4], pad: [0; 4] });
        self.meta.model_names.push(name.into());
        m
    }

    pub fn model(&self, name: &str) -> Option<u32> {
        self.meta.vehicle_models.get(name).copied()
    }

    /// Resolve the same body regardless of whether the consumer draws it or
    /// gives it a local collider. A partial fleet still uses its available models.
    pub fn traffic_model<'a>(&self, catalog: &'a AgentsJs, seed: u32, entity: u32, kind: u16) -> Option<(&'a str, u32)> {
        eo_sim::vehicle_catalogue::resolve(seed, entity, kind, catalog.pool(kind), |id| self.model(id))
    }

    /// Bounds of the finest drawn body, in the model's road-datum frame.
    /// The bottom of the main shell gives the collider room for its tyres.
    /// Thin lateral protrusions (side mirrors spanning a small fraction of
    /// length) are excluded from `min.x` / `max.x` while keeping full
    /// wheelhouse, fender, bumper, and body extents accurate.
    pub fn vehicle_chassis_bounds(&self, model: u32) -> Option<(glam::Vec3, glam::Vec3)> {
        use glam::Vec3;
        const Z_SLICES: usize = 32;
        const MIN_SLICES_FOR_TRIM: usize = 8;
        let model = self.models.get(model as usize).filter(|m| m.class == CLASS_VEHICLE)?;
        let mesh = self.meshes.get(model.meshes[0] as usize)?;
        let base = usize::try_from(mesh.base_vertex).ok()?;
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        let (mut wheel_min_x, mut wheel_max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut shell_bottom = f32::INFINITY;
        let ranges = [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)];
        for (first, count) in ranges {
            let indices = self.indices.get(first as usize..first as usize + count as usize)?;
            for &i in indices {
                let v = self.vertices.get(base + i as usize)?;
                let p = Vec3::from_array(v.pos);
                min = min.min(p);
                max = max.max(p);
                let part = (v.tag >> 16) & 0xff;
                if (1..=8).contains(&part) {
                    wheel_min_x = wheel_min_x.min(p.x);
                    wheel_max_x = wheel_max_x.max(p.x);
                }
                if (part == crate::WHEEL_NONE || part == crate::PART_DRIVER_DOOR)
                    && self.materials[(v.tag & 0xffff) as usize].flags & crate::M_PAINT != 0
                {
                    shell_bottom = shell_bottom.min(p.y);
                }
            }
        }
        let length = max.z - min.z;
        if length.is_finite() && length > 0.1 {
            let mut slice_min_x = [f32::INFINITY; Z_SLICES];
            let mut slice_max_x = [f32::NEG_INFINITY; Z_SLICES];
            for (first, count) in ranges {
                let indices = self.indices.get(first as usize..first as usize + count as usize)?;
                for &i in indices {
                    let v = self.vertices.get(base + i as usize)?;
                    let p = v.pos;
                    let k = (((p[2] - min.z) / length) * Z_SLICES as f32)
                        .floor()
                        .clamp(0.0, (Z_SLICES - 1) as f32) as usize;
                    slice_min_x[k] = slice_min_x[k].min(p[0]);
                    slice_max_x[k] = slice_max_x[k].max(p[0]);
                }
            }
            let mut hi: Vec<f32> = slice_max_x.into_iter().filter(|v| v.is_finite()).collect();
            let mut lo: Vec<f32> = slice_min_x.into_iter().filter(|v| v.is_finite()).collect();
            if hi.len() >= MIN_SLICES_FOR_TRIM && lo.len() >= MIN_SLICES_FOR_TRIM {
                hi.sort_by(f32::total_cmp);
                lo.sort_by(|a, b| b.total_cmp(a));
                let mut trimmed_max_x = hi[((hi.len() - 1) * 85) / 100];
                let mut trimmed_min_x = lo[((lo.len() - 1) * 85) / 100];
                if wheel_max_x.is_finite() {
                    trimmed_max_x = trimmed_max_x.max(wheel_max_x);
                }
                if wheel_min_x.is_finite() {
                    trimmed_min_x = trimmed_min_x.min(wheel_min_x);
                }
                if trimmed_max_x > trimmed_min_x {
                    min.x = trimmed_min_x.max(min.x);
                    max.x = trimmed_max_x.min(max.x);
                }
            }
        }
        // A fallback mesh without a painted shell uses the chassis template's sill.
        min.y = if shell_bottom.is_finite() { shell_bottom.max(0.0) } else { 0.0 };
        (min.is_finite() && max.is_finite() && (max - min).cmpgt(Vec3::ZERO).all()).then_some((min, max))
    }

    /// The same measured road-datum chassis used by local contacts and in the scale report.
    pub fn vehicle_chassis_geometry(&self, model: u32, scale: f32) -> Option<eo_sim::vehicle_catalogue::ChassisGeometry> {
        let (min, max) = self.vehicle_chassis_bounds(model)?;
        let body = &self.models[model as usize];
        Some(eo_sim::vehicle_catalogue::ChassisGeometry {
            min_xyz_m: (min * scale).to_array(),
            max_xyz_m: (max * scale).to_array(),
            wheels_xz_m: body.wheel.map(|p| [p[0] * scale, p[2] * scale]),
            wheel_radius_m: body.wheel_radius * scale,
        })
    }

    pub fn triangles(&self, mesh: u32) -> u32 {
        self.meta.mesh_triangles.get(mesh as usize).copied().unwrap_or(0)
    }

    /// (`--car-lamps`) The models with each vehicle's rear lamps
    /// (`vehicles::rear_lamp` over its full level, opaque and transparent
    /// parts) in its spare words (`vehicles::rear_lamp_words`: wheel 2's and
    /// 3's w); every other model, and a body without rear lamps, as loaded.
    /// Made at load (the library and its cache are unchanged).
    pub fn models_with_rear_lamps(&self) -> Vec<GpuModel> {
        let mut out = self.models.clone();
        for m in out.iter_mut().filter(|m| m.class == crate::CLASS_VEHICLE) {
            let Some(mesh) = self.meshes.get(m.meshes[0] as usize) else { continue };
            let range = |first: u32, count: u32| (first as usize..(first + count) as usize).filter_map(|k| self.indices.get(k));
            let parts = range(mesh.first_index, mesh.index_count).chain(range(mesh.glass_first, mesh.glass_count)).filter_map(|&i| {
                let v = self.vertices.get((mesh.base_vertex + i as i32) as usize)?;
                let flags = self.materials.get((v.tag & 0xffff) as usize)?.flags;
                Some((v, flags))
            });
            if let Some(p) = crate::vehicles::rear_lamp(parts, m.center[2]) {
                let w = crate::vehicles::rear_lamp_words(p);
                m.wheel[2][3] = w[0];
                m.wheel[3][3] = w[1];
            }
        }
        out
    }
}

/// (CM8) One line per vehicle body drawn without something optional (its masks not fetched),
/// (CM7) and one per tyre type drawn without its tread maps.
fn say_vehicles(lib: &Library) {
    for note in &lib.meta.vehicle_notes {
        eprintln!("agents: {note}");
    }
}

/// One line when the people are drawn: which folders they came from.
fn say_people(lib: &Library, people: &PeopleSource, motions: &MotionRoots) {
    if lib.meta.people_source == "human-dna" {
        let identities = lib.human_dna.as_ref().map_or(0, |c| c.identities.len());
        eprintln!(
            "agents: people drawn ({}): the unified digital-human pack ({identities} identities, {} archetypes, {} strand grooms)",
            if lib.from_cache { "from the HUM1 cache" } else { "cooked" },
            lib.meta.people_models.len(),
            lib.strand_grooms.len(),
        );
        return;
    }

    if lib.meta.people_source == "original" && lib.meta.skeletons == 1 && lib.meta.motion.styled() {
        let m = &lib.meta;
        eprintln!(
            "agents: generated cast ({}) on its own 55-joint bind: {} gait cycles, {} standing loops, {:.1} MB of joint rows",
            if lib.from_cache { "from the cache" } else { "cooked" },
            m.motion.styles.len(), m.motion.loops.iter().map(Vec::len).sum::<usize>(),
            m.people_bone_bytes as f64 / 1e6,
        );
        return;
    }
    if lib.meta.people_source == "original" && lib.meta.skeletons == 2 {
        // (`--shared-skeleton`) what moves the original cast.
        let m = &lib.meta;
        let loops: usize = m.motion.loops.iter().map(Vec::len).sum();
        let roles: std::collections::BTreeSet<&str> = m.motion.loops.iter().flatten().map(|l| l.role.as_str()).collect();
        eprintln!(
            "agents: original cast ({}) on the crowd's two adult skeletons ({}): {loops} loops of {} clips, slot frames {:?}, {:.1} MB of joint rows",
            if lib.from_cache { "from the cache" } else { "cooked" },
            crate::humans::refit::CROWD_BINDS.join(", "),
            roles.len(),
            m.clip_frames,
            m.people_bone_bytes as f64 / 1e6,
        );
        for note in &m.people_notes {
            eprintln!("agents: {note}");
        }
        return;
    }
    if let ("rocketbox", PeopleSource::Rocketbox(root), Some(clips), Some(styles)) = (lib.meta.people_source.as_str(), people, &motions.clips, &motions.styles) {
        eprintln!(
            "agents: people drawn ({}): Rocketbox avatars from {}, clips from {}, walks from {}",
            if lib.from_cache { "from the cache" } else { "cooked" },
            root.display(),
            clips.display(),
            styles.display()
        );
    }
}

/// Cook everything from the verified GLBs (no people).
pub fn cook(repo_root: &Path, js: &AgentsJs) -> Result<Library> {
    cook_with(repo_root, js, &PeopleSource::Off)
}

/// cook everything, the street people from `people`.
pub fn cook_with(repo_root: &Path, js: &AgentsJs, people: &PeopleSource) -> Result<Library> {
    let motions = if matches!(people, PeopleSource::Rocketbox(_)) { MotionRoots::from_env() } else { MotionRoots::default() };
    cook_full(repo_root, js, people, &motions)
}

/// `cook_with`, the Rocketbox people moved by `motions`.
pub fn cook_full(repo_root: &Path, js: &AgentsJs, people: &PeopleSource, motions: &MotionRoots) -> Result<Library> {
    cook_opts(repo_root, js, people, motions, CookOptions::default())
}

/// `cook_full` with the cook options (`--car-detail`: the far bodies).
pub fn cook_opts(repo_root: &Path, js: &AgentsJs, people: &PeopleSource, motions: &MotionRoots, opts: CookOptions) -> Result<Library> {
    cook_replacing(repo_root, js, people, motions, opts, &BTreeMap::new())
}

/// `cook_opts` with the vehicle files `replaced` names (by path in the tree) read from their
/// other paths, unverified; their textures are still looked for beside the tree's file.
fn cook_replacing(repo_root: &Path, js: &AgentsJs, people: &PeopleSource, motions: &MotionRoots, opts: CookOptions, replaced: &BTreeMap<String, PathBuf>) -> Result<Library> {
    let read = |l: &crate::catalog::Lod| -> Result<Vec<u8>> {
        let rel = format!("public{}", l.url);
        match replaced.get(&rel) {
            Some(file) => std::fs::read(file).with_context(|| format!("{rel} from {}", file.display())),
            None => read_verified(repo_root, &l.asset()),
        }
    };
    if let Some(rel) = replaced.keys().find(|rel| !js.vehicles.values().flat_map(|b| &b.lods).any(|l| format!("public{}", l.url) == **rel)) {
        // (the same body may be drawn from another fleet's files: name the one in use)
        let name = rel.rsplit('/').next().unwrap_or(rel);
        let used = js.vehicles.values().flat_map(|b| &b.lods).map(|l| format!("public{}", l.url)).find(|u| u.rsplit('/').next() == Some(name));
        bail!("{rel} is not a vehicle file of the agent library{}", used.map(|u| format!(": this body is drawn from {u}")).unwrap_or_default());
    }
    let lamps = LampColours::from_js(js);
    // Registration (CM8): a body of a masked set whose baked masks are present but wrong (or not
    // listed for its GLB) is not drawn at any level of detail, and the reason joins the missing
    // list. One whose masks are not fetched is drawn without them, with a note.
    use crate::automotive::masks::{MaskState, Masks, not_fetched_note};
    let masks = Masks::compiled()?;
    let masks_root = crate::automotive::masks::root(repo_root);
    let mut vehicle_notes = vec![];
    // (`--car-wear`) the bodies whose masks are here and verified
    let mut masked = std::collections::BTreeSet::new();
    let mut unmasked: BTreeMap<String, String> = std::thread::scope(|s| {
        let hs: Vec<_> = js
            .vehicles
            .iter()
            .filter_map(|(id, b)| b.lods.first().filter(|l| Masks::required(&l.url)).map(|l| (id, l)))
            .map(|(id, l)| {
                let (masks, root) = (&masks, masks_root.as_deref());
                s.spawn(move || (id.clone(), l.url.clone(), masks.verify(root, repo_root, l)))
            })
            .collect();
        let mut refused = BTreeMap::new();
        for h in hs {
            match h.join().expect("vehicle mask check thread") {
                (id, _, Err(e)) => {
                    refused.insert(id, format!("{e:#}"));
                }
                (_, url, Ok(MaskState::NotFetched)) => vehicle_notes.push(not_fetched_note(&url, masks_root.as_deref())),
                (id, _, Ok(MaskState::Present)) => {
                    masked.insert(id);
                }
                (_, _, Ok(MaskState::NotRequired)) => {}
            }
        }
        refused
    });
    // Registration (CM11): the same for a caged body's crash cages, every level of detail. One
    // whose cages are not fetched is drawn undented, with a note.
    use crate::automotive::cages::{self, CageState, Cages};
    let cages = Cages::compiled()?;
    let cages_root = cages::root(repo_root);
    let uncaged: BTreeMap<String, String> = std::thread::scope(|s| {
        let hs: Vec<_> = js
            .vehicles
            .iter()
            .filter(|(_, b)| b.lods.first().is_some_and(|l| Cages::required(&l.url)))
            .map(|(id, b)| {
                let (cages, root) = (&cages, cages_root.as_deref());
                s.spawn(move || (id.clone(), b.lods[0].url.clone(), cages.verify(root, repo_root, &b.lods)))
            })
            .collect();
        let mut refused = BTreeMap::new();
        for h in hs {
            match h.join().expect("vehicle cage check thread") {
                (id, _, Err(e)) => {
                    refused.insert(id, format!("{e:#}"));
                }
                (_, url, Ok(CageState::NotFetched)) => vehicle_notes.push(cages::not_fetched_note(&url, cages_root.as_deref())),
                (_, _, Ok(CageState::Present | CageState::NotRequired)) => {}
            }
        }
        refused
    });
    let mut unmasked = unmasked;
    for (id, e) in uncaged {
        unmasked.entry(id).and_modify(|m| *m = format!("{m}; {e}")).or_insert(e);
    }
    // Registration (CM7): a body whose tyres are not measured for its GLBs, or whose type's tread
    // maps are present but wrong, is refused the same way; a type whose maps are not fetched
    // leaves one note.
    let treads = crate::automotive::treads::Treads::compiled()?;
    let treads_root = crate::automotive::treads::root(repo_root);
    let (untread, tread_notes) =
        crate::automotive::treads::register(&treads, treads_root.as_deref(), js.vehicles.iter().map(|(id, b)| (id, &b.lods[..])));
    for (id, e) in untread {
        unmasked.entry(id).and_modify(|m| *m = format!("{m}; {e}")).or_insert(e);
    }
    vehicle_notes.extend(tread_notes);
    vehicle_notes.sort();
    // Vehicles: every LOD of every body, on worker threads.
    let jobs: Vec<(String, usize, crate::catalog::Lod)> = js
        .vehicles
        .iter()
        .filter(|(id, _)| !unmasked.contains_key(*id))
        .flat_map(|(id, b)| b.lods.iter().enumerate().map(move |(k, l)| (id.clone(), k, l.clone())))
        .collect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
    let chunk = jobs.len().div_ceil(threads).max(1);
    let cooked: Vec<(String, usize, Result<(CookedBody, Vec<ExternalImage>)>)> = std::thread::scope(|s| {
        let hs: Vec<_> = jobs
            .chunks(chunk)
            .map(|c| {
                let (lamps, read) = (&lamps, &read);
                s.spawn(move || {
                    c.iter()
                        .map(|(id, k, l)| (id.clone(), *k, read(l).and_then(|bytes| {
                            let path = l.asset().path(repo_root);
                            let mut pins = Vec::new();
                            let body = crate::vehicles::cook_fleet(&bytes, lamps, opts, path.parent().context("missing vehicle directory")?, &mut pins)?;
                            Ok((body, pins))
                        }).with_context(|| l.url.clone())))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("vehicle cook thread")).collect()
    });
    let mut by_body: BTreeMap<String, [Option<CookedBody>; 3]> = BTreeMap::new();
    let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
    for (id, e) in unmasked {
        b.lib.meta.missing.push(e);
        by_body.entry(id).or_default();
    }
    b.lib.meta.vehicle_notes = vehicle_notes;
    for (id, k, r) in cooked {
        match r {
            Ok((c, pins)) => {
                b.lib.meta.vehicle_images.extend(pins.into_iter().map(|pin| (id.clone(), k, pin)));
                by_body.entry(id).or_default()[k.min(2)] = Some(c);
            }
            Err(e) => {
                if replaced.contains_key(&format!("public{}", js.vehicles[&id].lods[k].url)) {
                    return Err(e.context("the replaced file did not cook"));
                }
                // Missing GLBs already affect the cache key. A missing image beside
                // a present GLB can be repaired without changing that key.
                if opts.gltf_materials && !opts.gltf_factors_only && js.vehicles[&id].lods[k].asset().path(repo_root).is_file() {
                    b.lib.meta.retry_vehicle_maps = true;
                }
                b.lib.meta.missing.push(format!("{e:#}"));
                by_body.entry(id).or_default();
            }
        }
    }
    // A body with none of its files in this checkout is left out: traffic draws the others.
    by_body.retain(|id, lods| {
        let any = lods.iter().any(|l| l.is_some());
        if !any {
            eprintln!("agents: vehicle body {id} is not drawn (none of its files is in this checkout or verifies); traffic draws the other bodies");
        }
        any
    });
    // (`--car-damage`) each caged body's cage per level, as registration verified it (none when
    // its cages are not fetched: drawn undented).
    let dent_cages = |url: &str| -> Option<Vec<cages::Cage>> {
        let root = cages_root.as_deref().filter(|_| opts.car_damage)?;
        let files = cages.files(url);
        if files.is_empty() || !files.iter().all(|f| f.at(root).is_some_and(|p| p.is_file())) {
            return None;
        }
        files.iter().map(|f| f.read(root).and_then(|b| cages::Cage::parse(&b))).collect::<Result<Vec<_>>>().ok()
    };
    for (id, lods) in &by_body {
        let body = &js.vehicles[id];
        let caged = body.lods.first().and_then(|l| dent_cages(&l.url));
        // (`--fleet-v5`) a body with a kit of its own: its masks and dent weights, as an imported car's
        let kitted = match (body.lods.first(), &lods[0]) {
            (Some(l), Some(lod0)) if l.url.contains("/fleet-v5/") => local_coupe::Kitted::of(&l.sha256, lod0, lods, opts),
            _ => None,
        };
        let dents = kitted.as_ref().and_then(|k| k.dents.as_ref());
        let cages = dents.map(|d| std::slice::from_ref(&d.0)).or(caged.as_deref());
        b.vehicle_caged(id, lods, body.length_m as f32, body.wheel_radius_m as f32, opts, opts.studio_cars && id == "compactHatchSport", cages, dents.map(|d| &d.1));
        if let Some(opaque) = kitted.and_then(|k| k.opaque) {
            let model = b.lib.models.len() as u32 - 1;
            b.lib.meta.vehicle_masks.insert(id.clone(), VehicleMasks { lod0_url: body.lods[0].url.clone(), model, opaque });
        }
        // (`--car-wear`) a masked body's finest mesh: where its triangles' corners are in its masks
        if masked.contains(id)
            && let Some(lod0) = &lods[0]
            && let Some(runs) = &lod0.corner_runs
        {
            let opaque = runs.iter().filter(|r| !r.glass).map(|r| [r.start, r.count, r.corner]).collect();
            let model = b.lib.models.len() as u32 - 1;
            b.lib.meta.vehicle_masks.insert(id.clone(), VehicleMasks { lod0_url: body.lods[0].url.clone(), model, opaque });
        }
    }
    if let Some(d) = &mut b.lib.dents {
        d.meshes.resize(b.lib.meshes.len(), crate::automotive::dent_stream::NO_STREAM);
    }

    if opts.bicycle {
        let manifest = crate::bicycle::Manifest::compiled();
        let files = manifest.verified(repo_root)?;
        let mut meshes = [NO_MESH; LODS];
        let mut min = glam::Vec3::splat(f32::INFINITY);
        let mut max = glam::Vec3::splat(f32::NEG_INFINITY);
        let rig = &manifest.anchors;
        let steer_from = glam::Vec3::from(rig.steer_lower);
        let steer_axis = (glam::Vec3::from(rig.steer_upper) - steer_from).normalize();
        for (i, file) in files.iter().enumerate() {
            let body = crate::vehicles::cook_bicycle(file, &lamps, opts.car_materials)?;
            meshes[i] = b.body(&body);
            b.lib.meshes[meshes[i] as usize].pad = steer_axis.to_array().map(f32::to_bits);
            min = min.min(body.min.into());
            max = max.max(body.max.into());
        }
        meshes[3] = meshes[2];
        let model = b.lib.models.len() as u32;
        let mut wheel = [rig.front_axle, rig.crank, rig.rear_axle, rig.pedal_left].map(|p| [p[0], p[1], p[2], 0.0]);
        for (pivot, saddle_coordinate) in wheel.iter_mut().zip(rig.saddle) { pivot[3] = saddle_coordinate; }
        b.lib.models.push(GpuModel {
            meshes, center: ((min + max) * 0.5).to_array(), radius: 0.5 * min.distance(max), wheel,
            driver_door: steer_from.extend(0.0).to_array(),
            class: CLASS_VEHICLE, ..GpuModel::default()
        });
        b.lib.meta.model_names.push(crate::bicycle::MODEL_NAME.into());
        b.lib.meta.bicycle = Some(crate::bicycle::Model {
            index: model, anchors: manifest.anchors.clone(), palette: manifest.palette.clone(), wheel_radius: manifest.wheel_radius_m,
        });
    }

    // People: the Rocketbox avatars moved by their own clips and the 100STYLE
    // walks; without them no people are drawn, and one line says why.
    // (`--player-dna`) the unified digital-human pack first, when it is there.
    let mut atlas_res = 0;
    b.lib.meta.people_source = "none".into();
    let mut cooked_dna = false;
    if opts.generate_outfits {
        let t = Instant::now();
        atlas_res = cook_original(&mut b, opts, repo_root, motions)?;
        b.lib.meta.people_source = "original".into();
        b.lib.meta.people_cook_ms = t.elapsed().as_secs_f64() * 1e3;
        cooked_dna = true;
    } else if opts.human_dna && !matches!(people, PeopleSource::Off) {
        if let Some(gen_root) = crate::human_dna::generated_root() {
            let t = Instant::now();
            match cook_human_dna(&mut b, &gen_root, motions, opts) {
                Ok(res) => {
                    atlas_res = res;
                    b.lib.meta.people_source = "human-dna".into();
                    b.lib.meta.people_cook_ms = t.elapsed().as_secs_f64() * 1e3;
                    cooked_dna = true;
                }
                Err(e) => eprintln!("agents: the digital-human pack did not cook ({e:#}); the Rocketbox people instead"),
            }
        } else {
            eprintln!("agents: no digital-human pack at {}; the Rocketbox people instead", eo_data::external::HUMAN_DNA.looked_in());
        }
    }
    if !cooked_dna {
        match people {
            PeopleSource::Rocketbox(root) => {
                let t = Instant::now();
                match cook_rocketbox(&mut b, root, motions, opts) {
                    Ok(res) => {
                        atlas_res = res;
                        b.lib.meta.people_source = "rocketbox".into();
                        b.lib.meta.people_cook_ms = t.elapsed().as_secs_f64() * 1e3;
                    }
                    Err(e) => {
                        eprintln!("agents: people are not drawn: {e:#}");
                        b.lib.meta.people_fallback = Some(format!("{e:#}"));
                    }
                }
            }
            PeopleSource::Off => {
                let why = format!("no Rocketbox people (--no-rocketbox, or no copy at {})", eo_data::external::PEOPLE.looked_in());
                eprintln!("agents: people are not drawn: {why}");
                b.lib.meta.people_fallback = Some(why);
            }
        }
    }
    // The selfie's phone (`rig::phone_body`): the same slab at every level
    // of detail, after the people (it takes none of their mesh budget) and
    // only where the cull can address it.
    if b.lib.meshes.len() < MAX_MESHES {
        let pb = crate::rig::phone_body();
        let mesh = b.body(&pb);
        let c = [(pb.min[0] + pb.max[0]) / 2.0, (pb.min[1] + pb.max[1]) / 2.0, (pb.min[2] + pb.max[2]) / 2.0];
        let r = (0..3).map(|k| (pb.max[k] - pb.min[k]).powi(2)).sum::<f32>().sqrt() / 2.0;
        let m = b.lib.models.len() as u32;
        b.lib.models.push(GpuModel { meshes: [mesh; LODS], wheel: [[0.0; 4]; 4], center: c, radius: r, class: CLASS_VEHICLE, skeleton: 0, joints: 0, wheel_radius: 0.0, driver_door: [0.0; 4], pad: [0; 4] });
        b.lib.meta.model_names.push(PHONE_SLAB_NAME.into());
        b.lib.meta.phone_model = Some(m);
    }
    b.sync_hero_extra_len();
    b.lib.meta.atlas_res = atlas_res;
    if b.lib.indices.is_empty() {
        return Err(anyhow!("agent library is empty"));
    }
    b.lib.prepare_live_mesh_spans();
    Ok(b.lib)
}

/// A block-compressed atlas as plain RGBA8 of `res` px: the level of its own
/// chain of that size, decoded. As it came when the chain has no such level.
fn plain_atlas(atlas: Atlas, res: u32) -> Atlas {
    let level = (0..atlas.bc_levels).find(|&m| atlas.res >> m == res);
    let Some(level) = level else { return atlas };
    let maps = std::array::from_fn(|k| {
        let at: usize = (0..level).map(|m| crate::rocketbox::bc_level_bytes(k, atlas.res >> m)).sum();
        crate::rocketbox::bc_level_rgba(k, &atlas.bc[k][at..at + crate::rocketbox::bc_level_bytes(k, res)], res)
    });
    Atlas { res, maps, ..Atlas::default() }
}

/// the most meshes the agent cull addresses (its record keeps the mesh in 9 bits).
pub const MAX_MESHES: usize = 511;

/// (`--shared-skeleton`) The crowd's adult binds, women then men, with every
/// clip and walk baked on them and appended to the bones: each one's first
/// joint matrix, and the refit carrying the cast onto it.
struct SharedRig {
    at: [u32; 2],
    refit: [crate::humans::refit::Refit; 2],
}

fn bake_shared(b: &mut Builder, opts: CookOptions, motions: &MotionRoots) -> Result<SharedRig> {
    use crate::humans::refit;
    let binds = refit::crowd_binds()?;
    let mut motion = crate::motion::MotionMeta::default();
    let mo = motion_sources(motions, &mut motion, opts.more_idles, opts.rich_motions, opts.lounge_motions, opts.vehicle_poses, opts.realistic_gait, opts.corridor_life, opts.npc_hero_gait)?;
    let mut missing = Vec::new();
    let (segs, tables) = bake_groups(&[&binds[0], &binds[1]], &[true, false], &mo, &mut motion, &mut missing, opts.steady_heads, opts.rich_motions, opts.realistic_gait, opts.corridor_life);
    if tables.iter().any(|t| t.is_none()) {
        bail!("the crowd's adult binds could not be baked: {}", missing.join("; "));
    }
    b.lib.meta.missing.extend(missing);
    let at = install_motion_groups(b, opts, motion, &segs, &tables);
    let old = refit::generated_bind(opts.human_body);
    let refit = [refit::Refit::new(&old, &binds[0]), refit::Refit::new(&old, &binds[1])];
    for (r, id) in refit.iter().zip(refit::CROWD_BINDS) {
        b.lib.meta.people_notes.push(r.note(id));
    }
    Ok(SharedRig { at, refit })
}

fn install_motion_groups(
    b: &mut Builder,
    opts: CookOptions,
    mut motion: crate::motion::MotionMeta,
    segs: &[Seg],
    tables: &[Option<Vec<[f32; 4]>>],
) -> [u32; 2] {
    b.lib.meta.vehicle_poses = opts.vehicle_poses;
    let bones_before = b.lib.bones.len();
    let mut at = [0u32; 2];
    for (g, rows) in tables.iter().flatten().enumerate() {
        at[g] = (b.lib.bones.len() / 3) as u32;
        b.lib.bones.extend_from_slice(rows);
    }
    let meta = &mut b.lib.meta;
    meta.people_groups = tables.len() as u32;
    meta.skeletons = tables.len() as u32;
    meta.people_bone_bytes = ((b.lib.bones.len() - bones_before) * 16) as u64;
    let mut base = 0;
    for k in 0..CLIPS {
        let frames: u32 = if k == 0 && !motion.carry_gaits.is_empty() {
            motion.styles.len() as u32 * (motion.walk_frames + 1)
        } else {
            segs.iter().filter(|s| s.slot == k).map(|s| s.frames).sum()
        };
        meta.clip_frames[k] = frames;
        meta.clip_base[k] = base;
        base += frames;
        meta.clip_seconds[k] = if motion.looped(k) { motion.loops[k].iter().map(|l| l.seconds).sum() } else { 1.0 };
        motion.player_seconds[k] = motion.loops[k].first().map(|l| l.seconds).unwrap_or(1.0);
    }
    motion.slot_frames = meta.clip_frames;
    meta.motion = motion;
    at
}

fn bake_generated_motions(b: &mut Builder, opts: CookOptions, motions: &MotionRoots) -> Result<()> {
    use crate::humans::refit;
    let mut motion = crate::motion::MotionMeta::default();
    let mut mo = motion_sources(
        motions, &mut motion, opts.more_idles, opts.rich_motions, opts.lounge_motions,
        opts.vehicle_poses, opts.realistic_gait, opts.corridor_life, opts.npc_hero_gait,
    )?;
    let [_, source] = refit::crowd_binds()?;
    mo.standing_source = Some(source);
    mo.profile_arms = opts.build_seed.is_some();
    let target = refit::generated_bind(opts.human_body);
    let mut missing = Vec::new();
    let (segs, tables) = bake_groups(
        &[&target], &[false], &mo, &mut motion, &mut missing, opts.steady_heads,
        opts.rich_motions, opts.realistic_gait, opts.corridor_life,
    );
    let mut tables = tables;
    let rows = tables[0].as_mut().ok_or_else(|| anyhow!("generated motion bake: {}", missing.join("; ")))?;
    rocketbox::add_generated_carry_gaits(&target, &mut motion, rows);
    install_motion_groups(b, opts, motion, &segs, &tables);
    Ok(())
}

/// (`--shared-skeleton`) What the Blender authoring scene needs to put cast
/// member `index` on the crowd bind of its sex as the cook does
/// (`scripts/blender-humans/original_refit.py`). `refit` gets the per-joint
/// maps, the head move, the toe pivots and both joint sets; `motion` gets
/// that bind's pivots with the crowd's own Neutral walk, first idle and a
/// seated frame, in the layout of `humans::export_motion`; `gait` takes
/// the foot-grounded bake of `--people-gait` instead of play's default.
pub fn export_shared_skeleton(index: usize, style: crate::humans::BodyStyle, refit: &Path, motion: &Path, gait: bool) -> Result<()> {
    use crate::humans::refit as rf;
    use crate::motion::Family;
    let female = index % 2 == 1;
    let group = usize::from(!female);
    let binds = rf::crowd_binds()?;
    let bind = &binds[group];
    let old = rf::generated_bind(style);
    let maps = rf::Refit::new(&old, bind);
    std::fs::write(refit, serde_json::to_vec(&maps.export(rf::CROWD_BINDS[group], &old, bind))?)?;
    let mut meta = crate::motion::MotionMeta::default();
    // The rich families too, for a chair to sit on.
    let mo = motion_sources(&MotionRoots::from_env(), &mut meta, false, true, false, false, gait, false, false)?;
    let mut missing = Vec::new();
    let (segs, tables) = bake_groups(&[bind], &[female], &mo, &mut meta, &mut missing, false, false, gait, false);
    let rows = tables
        .into_iter()
        .next()
        .flatten()
        .ok_or_else(|| anyhow!("the crowd bind {} could not be baked: {}", rf::CROWD_BINDS[group], missing.join("; ")))?;
    let n = rocketbox::JOINTS.len() * 3;
    let mut base = [0u32; CLIPS];
    let mut total = 0;
    for (k, b) in base.iter_mut().enumerate() {
        *b = total;
        total += segs.iter().filter(|s| s.slot == k).map(|s| s.frames).sum::<u32>();
    }
    let frame = |slot: usize, f: u32| &rows[(base[slot] + f) as usize * n..][..n];
    let clip = |slot: usize, first: u32, count: u32| (first..first + count).map(|f| frame(slot, f)).collect::<Vec<_>>();
    let walk = crate::CLIP_WALK as usize;
    let style = meta.style_index("Neutral").unwrap_or(0);
    let start: u32 = segs
        .iter()
        .filter(|s| s.slot == walk)
        .take_while(|s| !matches!(s.kind, SegKind::Style(x) if x == style))
        .map(|s| s.frames)
        .sum();
    let idle_slot = crate::CLIP_IDLE as usize;
    let idle = meta.loops[idle_slot].first().ok_or_else(|| anyhow!("no crowd idle loop"))?;
    let seated = [Family::SitBench, Family::SitChair];
    let (seat_slot, seat) = seated
        .iter()
        .find_map(|f| meta.loops.iter().enumerate().find_map(|(k, l)| l.iter().find(|l| l.family == *f).map(|l| (k, l))))
        .ok_or_else(|| anyhow!("no crowd seated loop"))?;
    serde_json::to_writer(
        std::io::BufWriter::new(std::fs::File::create(motion)?),
        &serde_json::json!({
            "pivots": meta.group_bind[0],
            // The walk loop without its closing copy; the idle with it.
            "walk": clip(walk, start, meta.walk_frames),
            "idle": clip(idle_slot, idle.first, idle.frames + 1),
            "sit": frame(seat_slot, seat.first + seat.frames / 2),
            "stride": meta.group_walk[0][style][0],
            "seconds": [meta.styles[style].seconds, idle.seconds],
            "crowd_bind": rf::CROWD_BINDS[group],
            "walk_style": meta.styles[style].name,
            "idle_role": idle.role,
            "sit_role": seat.role,
        }),
    )?;
    Ok(())
}

// Measured before reduction. Hair contributes to culling bounds but changing
// a cut must never shorten the wearer or alter a planted foot.
fn generated_stature(vertices: &[AgentVertex]) -> f32 {
    let mut crown = f32::NEG_INFINITY;
    let mut sole = f32::INFINITY;
    for v in vertices {
        if crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN {
            crown = crown.max(v.pos[1]);
        }
        sole = sole.min(v.pos[1]);
    }
    crown - sole
}

#[test]
fn adult_profile_height_is_independent_of_the_cut() {
    use crate::{PortraitHair, humans::{Build, CharacterRecipe, BodyStyle}};
    for index in [6, 9] {
        let height = |cut| {
            let recipe = CharacterRecipe::new(index, index, 3, cut).unwrap();
            let (_, tiers) = recipe.build_profile(BodyStyle::Closeup, Build::seeded(37, index)).unwrap();
            generated_stature(&tiers[0].vertices)
        };
        let bare = height(PortraitHair::Source);
        assert!((1.45..2.05).contains(&bare));
        for cut in [PortraitHair::Bun, PortraitHair::Waves, PortraitHair::Lob] {
            assert!((height(cut) - bare).abs() < 0.0001);
        }
    }
}

fn cook_original(b: &mut Builder, opts: CookOptions, root: &Path, motions: &MotionRoots) -> Result<u32> {
    let reserved = crate::props::HANDHELD_PROP_COUNT + 12;
    let count = (MAX_MESHES.saturating_sub(b.lib.meshes.len() + reserved) / LODS).min(crate::humans::CAST_SIZE);
    if count == 0 { bail!("no room for the generated player in the agent mesh budget"); }
    // (`--shared-skeleton`) the crowd's binds and clips; without a copy of
    // the people or their motions, the generated rig as before (and the
    // library is not cached, so the next start tries again).
    let shared = if opts.shared_skeleton {
        match bake_shared(b, opts, motions) {
            Ok(rig) => Some(rig),
            Err(e) => {
                let why = format!("shared skeleton: {e:#}; the original cast keeps its own rig");
                eprintln!("agents: {why}");
                b.lib.meta.people_fallback = Some(why);
                None
            }
        }
    } else {
        None
    };
    let skeleton = (b.lib.bones.len() / 3) as u32;
    let generated = opts.generated_motions && !opts.shared_skeleton;
    let installed = generated && match bake_generated_motions(b, opts, motions) {
        Ok(()) => true,
        Err(e) => {
            let why = format!("generated motion packs: {e:#}; using the original cast's own loops");
            eprintln!("agents: {why}");
            b.lib.meta.people_fallback = Some(why);
            false
        }
    };
    if shared.is_none() && !installed {
        crate::humans::bake(&mut b.lib, opts.vehicle_poses, opts.human_body != crate::humans::BodyStyle::Original);
    }
    let complexion = (b.lib.atlases.len() + count) as f32;
    let mut head_tiles = Vec::new();
    use crate::humans::CharacterRecipe;
    let cast = opts.recipe_seed.map(|seed| CharacterRecipe::cast(seed, opts.portrait_hair));
    for i in 0..count {
        let recipe = cast.as_ref().map_or_else(|| CharacterRecipe::same(i, opts.portrait_hair), |all| all[i]);
        let build = opts.build_seed.filter(|_| i != 0)
            .map(|seed| crate::humans::Build::seeded(seed, recipe.body()));
        let (atlas, mut tiers) = recipe.cook(opts.human_body, build);
        // All portraits share the small relief tile set. Only explicitly
        // authored identities allocate a full set of skin charts.
        let portrait_offset = head_tiles.len() as f32;
        let tiles = if recipe.has_source_topology() {
            crate::humans::atlas::attach(&mut tiers[0], opts.human_body, recipe.face())?
        } else {
            Vec::new()
        };
        let offset = if tiles.is_empty() { 0.0 } else { portrait_offset };
        head_tiles.extend(tiles);
        let layer = b.lib.atlases.len() as i32;
        b.lib.atlases.push(atlas);
        let mat = b.material(&crate::humans::portrait_material(
            recipe, opts.human_body, build, layer, complexion, offset,
        ));
        let female = recipe.body() % 2 == 1;
        let mut model = GpuModel {
            center: [0., 0.92, 0.], radius: 1.23, class: CLASS_PERSON, skeleton, joints: 55,
            ..GpuModel::default()
        };
        let (mut group, mut height) = (0, 1.79);
        if let Some(rig) = &shared {
            // Women take the crowd's female bind (group 0), men the male one.
            group = usize::from(!female);
            let refit = &rig.refit[group];
            for t in &mut tiers {
                refit.tier(t);
            }
            let (lo, hi) = (glam::Vec3::from(tiers[0].min), glam::Vec3::from(tiers[0].max));
            model.center = ((lo + hi) * 0.5).to_array();
            model.radius = (hi - lo).length() * 0.5 + 0.3;
            model.skeleton = rig.at[group];
            // The generated shader reads the face in its own rest frame.
            model.wheel[0] = [refit.head.x, refit.head.y, refit.head.z, 0.0];
            height = hi.y - lo.y.min(0.0);
        }
        if build.is_some() {
            let (lo, hi) = (glam::Vec3::from(tiers[0].min), glam::Vec3::from(tiers[0].max));
            height = generated_stature(&tiers[0].vertices);
            ensure!((1.4..=2.2).contains(&height), "invalid generated stature for body {i}");
            model.center = ((lo + hi) * 0.5).to_array();
            model.radius = (hi - lo).length() * 0.5 + 0.3;
        }
        if cast.is_some() && i != 0 && opts.human_body.closeup() {
            people_lod::reduce_cast(&mut tiers)?;
        }
        model.meshes = std::array::from_fn(|k| b.tier(&tiers[k], mat, model.skeleton, 55));
        let index = b.lib.models.len() as u32;
        b.lib.models.push(model);
        let meta = &mut b.lib.meta;
        meta.model_names.push(format!("original-{}-{i:02}", if female { "female" } else { "male" }));
        if opts.build_seed.is_some() {
            meta.builds.resize(meta.people_models.len(), None);
            meta.builds.push(build);
        }
        meta.people_models.push(index);
        meta.family_heights.push(height);
        meta.motion.person_group.push(group as u32);
        if i == 0 { meta.player_model = index; }
    }
    b.lib.atlases.extend(crate::humans::skin::tiles(root, opts.human_body.closeup())?);
    b.lib.atlases.extend(head_tiles);
    Ok(256)
}

/// (`--player-dna`) Cook the unified digital-human pack (`external/human-dna/generated/manifest.json`)
/// into `b`, baking all Rocketbox MIT clips and 100STYLE walks onto its canonical `Bip01`
/// skeleton(s) so Player and every street NPC share one identical digital-human pipeline.
fn cook_human_dna(b: &mut Builder, gen_root: &Path, motions: &MotionRoots, opts: CookOptions) -> Result<u32> {
    let mut motion = crate::motion::MotionMeta::default();
    // (`--people-gait`) not on the DNA pack yet: its Bip01 skeletons keep the default gait bake.
    let mo = motion_sources(motions, &mut motion, opts.more_idles, opts.rich_motions, opts.lounge_motions, opts.vehicle_poses, false, false, opts.npc_hero_gait)?;
    b.lib.meta.vehicle_poses = opts.vehicle_poses;
    // (`--npc-life`) room kept for the props and the dog appended after loading, and the phone and the contact patch.
    let reserve = if opts.rich_motions { crate::props::HANDHELD_PROP_COUNT + 1 } else { 0 } + 2;
    let budget = MAX_MESHES.saturating_sub(b.lib.meshes.len() + reserve) / LODS;
    if budget == 0 {
        bail!("no room for Unified DNA people in the {MAX_MESHES}-mesh budget");
    }
    let (mut catalog, strand_grooms, dna_hd_heads, archetypes) =
        crate::human_dna::cook_human_dna_pack(gen_root, opts.hd_head_2k, budget)?;
    if archetypes.is_empty() {
        bail!("human-dna pack yielded zero cooked archetypes");
    }

    let hd_base = b.lib.hd_heads.len() as u32;
    b.lib.hd_heads.extend(dna_hd_heads);

    // Group by `(same_bind, is_male)` so female and male archetypes bake their natural clips.
    let mut group_first: Vec<usize> = Vec::new();
    let mut group_male: Vec<bool> = Vec::new();
    let mut arch_groups: Vec<usize> = Vec::with_capacity(archetypes.len());
    for (i, a) in archetypes.iter().enumerate() {
        let g = match group_first
            .iter()
            .zip(&group_male)
            .position(|(&first, &m)| m == a.is_male && rocketbox::same_bind(&archetypes[first].skeleton, &a.skeleton))
        {
            Some(g) => g,
            None => {
                group_first.push(i);
                group_male.push(a.is_male);
                group_first.len() - 1
            }
        };
        arch_groups.push(g);
    }
    let female: Vec<bool> = group_male.iter().map(|&m| !m).collect();
    let skels: Vec<&rocketbox::BipSkeleton> = group_first.iter().map(|&i| &archetypes[i].skeleton).collect();
    let (segs, tables) = bake_groups(&skels, &female, &mo, &mut motion, &mut b.lib.meta.missing, opts.steady_heads, opts.rich_motions, false, false);
    if tables.iter().all(|t| t.is_none()) {
        bail!("no Unified DNA Bip01 proportion group could be baked");
    }

    let bones_before = b.lib.bones.len();
    let mut group_at = vec![0u32; tables.len()];
    for (g, t) in tables.iter().enumerate() {
        if let Some(rows) = t {
            group_at[g] = (b.lib.bones.len() / 3) as u32;
            b.lib.bones.extend_from_slice(rows);
        }
    }

    let mut groups_used: Vec<usize> = Vec::new();
    for (arch, g) in archetypes.into_iter().zip(arch_groups) {
        if tables[g].is_none() {
            continue;
        }
        let at = group_at[g];
        let layer = b.lib.atlases.len() as i32;
        b.lib.atlases.push(arch.atlas);
        let hd_head_layer = crate::human_dna::pack_hd_layer(
            hd_base + arch.skin_idx as u32,
            hd_base + arch.outfit_idx as u32,
        );
        let mat_flags = M_ATLAS | M_HERO_HEAD;
        let mat = b.material(&AgentMaterial {
            base: [1.0; 4],
            params: [1.0, 0.0, 1.0, 0.0],
            layer,
            flags: mat_flags,
            ..Default::default()
        });
        let mut meshes = [NO_MESH; LODS];
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for (k, t) in arch.tiers.iter().enumerate() {
            for a in 0..3 {
                mn[a] = mn[a].min(t.tier.min[a]);
                mx[a] = mx[a].max(t.tier.max[a]);
            }
            meshes[k] = if k == 0 && !t.hero_extra.is_empty() {
                b.tier_with_hero(
                    &t.tier,
                    mat,
                    at,
                    rocketbox::JOINTS.len() as u32,
                    Some(&t.hero_extra),
                    t.morphs.as_ref(),
                )
            } else {
                b.tier(&t.tier, mat, at, rocketbox::JOINTS.len() as u32)
            };
        }
        let c = [(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, (mn[2] + mx[2]) / 2.0];
        let r = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt() / 2.0 + 0.3;
        let m = b.lib.models.len() as u32;
        b.lib.models.push(GpuModel {
            meshes,
            wheel: [[0.0; 4]; 4],
            center: c,
            radius: r,
            class: CLASS_PERSON,
            skeleton: at,
            joints: rocketbox::JOINTS.len() as u32,
            wheel_radius: 0.0,
            driver_door: [0.0; 4],
            pad: [0; 4],
        });
        b.lib.meta.model_names.push(arch.id);
        b.lib.meta.people_models.push(m);
        b.lib.meta.family_heights.push(arch.height);
        let lod0 = b.lib.meshes[meshes[0] as usize];
        let has_morphs = arch.tiers[0].morphs.as_ref().is_some_and(|cm| !cm.deltas.is_empty());
        let face_first_index = lod0.first_index;
        let face_tri_count = arch.tiers[0].face_tri_count;
        b.lib.meta.hero_models.push(HeroModelMeta {
            model: m,
            lod0_mesh: meshes[0],
            base_vertex: lod0.base_vertex as u32,
            vertex_count: arch.tiers[0].tier.vertices.len() as u32,
            hd_head_layer,
            has_morphs,
            is_hero_cast: false,
            is_male: arch.is_male,
            cloth_kind: arch.cloth_kind,
            age_wrinkle: arch.age_wrinkle,
            has_stubble: arch.has_stubble,
            has_freckles: arch.has_freckles,
            hair_rgb: arch.hair_rgb,
            skin_melanin: arch.skin_melanin,
            iris_color_idx: arch.iris_color_idx,
            eye_left: arch.eye_left,
            eye_right: arch.eye_right,
            head_center: arch.head_center,
            is_human_dna: true,
            face_first_index,
            face_tri_count,
            dna_identity_idx: arch.identity_idx as u16,
            default_grooms: arch.default_grooms,
        });
        catalog.archetypes.push(crate::human_dna::DnaArchetypeRecord {
            identity_idx: arch.identity_idx,
            outfit_idx: arch.outfit_idx,
            skin_idx: arch.skin_idx,
            model: m,
            hd_head_layer,
            face_first_index,
            face_tri_count,
        });
        motion.person_group.push(g as u32);
        if !groups_used.contains(&g) {
            groups_used.push(g);
        }
    }

    if b.lib.meta.people_models.is_empty() {
        bail!("no Unified DNA archetype could be appended");
    }
    if opts.hero_cast {
        b.lib.meta.hero_cast_models = b.lib.meta.people_models.clone();
    }
    b.lib.meta.player_model = b.lib.meta.people_models[0];
    b.lib.meta.people_groups = groups_used.len() as u32;
    b.lib.meta.skeletons = groups_used.len() as u32;
    b.lib.meta.people_bone_bytes = ((b.lib.bones.len() - bones_before) * 16) as u64;
    let mut base = 0;
    for k in 0..CLIPS {
        let frames: u32 = segs.iter().filter(|s| s.slot == k).map(|s| s.frames).sum();
        b.lib.meta.clip_frames[k] = frames;
        b.lib.meta.clip_base[k] = base;
        base += frames;
        b.lib.meta.clip_seconds[k] = if motion.looped(k) { motion.loops[k].iter().map(|l| l.seconds).sum() } else { 1.0 };
        motion.player_seconds[k] = motion.loops[k].first().map(|l| l.seconds).unwrap_or(1.0);
    }
    motion.slot_frames = b.lib.meta.clip_frames;
    b.lib.meta.motion = motion;
    b.lib.strand_grooms = strand_grooms;
    b.lib.human_dna = Some(catalog);
    Ok(rocketbox::ATLAS_RES)
}

/// As many Rocketbox pool avatars as the mesh budget leaves room for (four
/// tiers each), with one bake per distinct Bip01 skeleton, moved by the
/// Rocketbox clips and the 100STYLE walks (both are needed: there is no other
/// motion). The player's body is the first pool avatar. Returns the atlas
/// side. Nothing is appended to the library unless at least one avatar cooked.
fn cook_rocketbox(b: &mut Builder, root: &Path, motions: &MotionRoots, opts: CookOptions) -> Result<u32> {
    let (steady, more_idles, rich_motions, lounge_motions, realistic_gait, corridor_life, npc_hero_gait) =
        (opts.steady_heads, opts.more_idles, opts.rich_motions, opts.lounge_motions, opts.realistic_gait, opts.corridor_life, opts.npc_hero_gait);
    // (`--npc-hero`) the HD heads and the morphs on LOD 0; the default cook without them.
    let hero_opts = opts.hero_cook();
    let manifest = rocketbox::Manifest::load()?;
    // The licence travels with the copy: no LICENSES.md (as the manifest pins it), no people.
    rocketbox::read_verified(root, &manifest, "LICENSES.md").context("the copy's LICENSES.md")?;
    // The motions first: without them nothing could move the avatars.
    let mut motion = crate::motion::MotionMeta::default();
    let mo = motion_sources(motions, &mut motion, more_idles, rich_motions, lounge_motions, opts.vehicle_poses, realistic_gait, corridor_life, npc_hero_gait)?;
    b.lib.meta.vehicle_poses = opts.vehicle_poses;
    // (`--npc-life` / `--no-corridor-life`) room kept for the handheld props and dog appended after loading.
    let reserve = if corridor_life {
        crate::props::HANDHELD_PROP_COUNT + 6
    } else if rich_motions {
        crate::props::HANDHELD_PROP_COUNT + 1
    } else {
        0
    };
    let budget = MAX_MESHES.saturating_sub(b.lib.meshes.len() + reserve) / LODS;
    // (`--npc-life`) the child avatars, cooked after the pool's adults.
    let child_defs: Vec<&rocketbox::ManifestAvatar> =
        if rich_motions { manifest.avatars.iter().filter(|a| a.role == "child").take(4).collect() } else { Vec::new() };
    let wanted = manifest.avatars.iter().filter(|a| a.pool).count();
    let pool = rocketbox::pool(&manifest, budget.saturating_sub(child_defs.len()));
    if pool.is_empty() {
        bail!("no room for people in the {MAX_MESHES}-mesh budget");
    }
    if pool.len() < wanted {
        let left: Vec<&str> = manifest.avatars.iter().filter(|a| a.pool).skip(pool.len()).map(|a| a.id.as_str()).collect();
        b.lib.meta.people_notes.push(format!("{} pool avatars over the {MAX_MESHES}-mesh budget, not cooked: {}", left.len(), left.join(", ")));
    }
    let adult_count = pool.len();
    let mut pool = pool;
    pool.extend(child_defs);
    // Cook on worker threads.
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut avatars = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(a) = pool.get(i) else { break };
                        out.push((i, i >= adult_count, rocketbox::cook_avatar_full(root, &manifest, a, hero_opts, realistic_gait, corridor_life).with_context(|| a.id.clone())));
                    }
                    out
                })
            })
            .collect();
        let mut all: Vec<(usize, bool, Result<rocketbox::RbAvatar>)> = hs.into_iter().flat_map(|h| h.join().expect("people cook thread")).collect();
        all.sort_by_key(|(i, _, _)| *i);
        all
    });
    let mut errors = vec![];
    avatars.retain(|(_, _, r)| match r {
        Ok(_) => true,
        Err(e) => {
            errors.push(format!("{e:#}"));
            false
        }
    });
    if avatars.is_empty() {
        bail!("no avatar cooked: {}", errors.join("; "));
    }
    for e in errors {
        b.lib.meta.missing.push(format!("people: {e}"));
    }
    // One bake per distinct Bip01 skeleton, all computed before anything is
    // appended. Skeletons equal within 1 mm and 0.1 degree share one (an
    // exact key would split the men's one skeleton three ways on a
    // quaternion's sign).
    let mut group_first: Vec<usize> = vec![];
    let mut grouped: Vec<(rocketbox::RbAvatar, usize, bool)> = vec![];
    for (_, is_child, r) in avatars {
        let av = r.expect("kept");
        let g = match group_first.iter().position(|&first| rocketbox::same_bind(&grouped[first].0.skeleton, &av.skeleton)) {
            Some(g) => g,
            None => {
                group_first.push(grouped.len());
                group_first.len() - 1
            }
        };
        grouped.push((av, g, is_child));
    }
    let female: Vec<bool> = (0..group_first.len())
        .map(|g| {
            let ids: Vec<&str> = grouped.iter().filter(|(_, x, _)| *x == g).map(|(a, _, _)| a.id.as_str()).collect();
            2 * ids.iter().filter(|id| id.contains("female")).count() > ids.len()
        })
        .collect();
    let skels: Vec<&rocketbox::BipSkeleton> = group_first.iter().map(|&i| &grouped[i].0.skeleton).collect();
    let (segs, tables) = bake_groups(&skels, &female, &mo, &mut motion, &mut b.lib.meta.missing, steady, rich_motions, realistic_gait, corridor_life);
    let mut kept = vec![];
    for (av, g, is_child) in grouped {
        match &tables[g] {
            Some(_) => kept.push((av, g, is_child)),
            None => b.lib.meta.missing.push(format!("people: {}: its proportion group could not be baked", av.id)),
        }
    }
    if kept.is_empty() {
        bail!("no avatar could be baked");
    }
    let bones_before = b.lib.bones.len();
    let mut group_at = vec![0u32; tables.len()];
    for (g, t) in tables.iter().enumerate() {
        if let Some(rows) = t {
            group_at[g] = (b.lib.bones.len() / 3) as u32;
            b.lib.bones.extend_from_slice(rows);
        }
    }
    let mut groups_used: Vec<usize> = vec![];
    // (`--npc-hero`) the close-up cast's women and men, interleaved below.
    let (mut cast_female, mut cast_male): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
    for (av, g, is_child) in kept {
        let at = group_at[g];
        b.lib.meta.people_notes.extend(av.notes.iter().cloned());
        let layer = b.lib.atlases.len() as i32;
        b.lib.atlases.push(av.atlas);
        // (`--npc-hero`) its HD head, hair and body layer; none without it.
        let hd_head_layer = match av.hd_head {
            Some(hd) => {
                b.lib.hd_heads.push(hd);
                b.lib.hd_heads.len() as u32 - 1
            }
            None => u32::MAX,
        };
        let flags = if hd_head_layer != u32::MAX { M_ATLAS | M_HERO_HEAD } else { M_ATLAS };
        let mat = b.material(&AgentMaterial { base: [1.0; 4], params: [1.0, 0.0, 1.0, 0.0], layer, flags, ..Default::default() });
        let mut meshes = [NO_MESH; LODS];
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for (k, t) in av.tiers.iter().enumerate() {
            for a in 0..3 {
                mn[a] = mn[a].min(t.min[a]);
                mx[a] = mx[a].max(t.max[a]);
            }
            let ct = CookedTier { vertices: t.vertices.clone(), indices: t.indices.clone(), ..Default::default() };
            meshes[k] = if k == 0 && !t.hero_extra.is_empty() {
                b.tier_with_hero(&ct, mat, at, rocketbox::JOINTS.len() as u32, Some(&t.hero_extra), t.morphs.as_ref())
            } else {
                b.tier(&ct, mat, at, rocketbox::JOINTS.len() as u32)
            };
        }
        let c = [(mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0, (mn[2] + mx[2]) / 2.0];
        let r = ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt() / 2.0 + 0.3;
        let m = b.lib.models.len() as u32;
        b.lib.models.push(GpuModel { meshes, wheel: [[0.0; 4]; 4], center: c, radius: r, class: CLASS_PERSON, skeleton: at, joints: rocketbox::JOINTS.len() as u32, wheel_radius: 0.0, driver_door: [0.0; 4], pad: [0; 4] });
        b.lib.meta.model_names.push(av.id.clone());
        if is_child {
            // (`--npc-life`) a child: drawn only for a resident child, never in the street pool.
            b.lib.meta.child_models.push(m);
            b.lib.meta.child_pools.push(motion.person_group.len());
        } else {
            b.lib.meta.people_models.push(m);
        }
        b.lib.meta.family_heights.push(av.height);
        // (`--npc-hero`) what the hero renderer reads of this person; nothing without it.
        let has_morphs = av.tiers[0].morphs.as_ref().is_some_and(|cm| !cm.deltas.is_empty());
        if hero_opts.any() {
            let lod0 = b.lib.meshes[meshes[0] as usize];
            b.lib.meta.hero_models.push(HeroModelMeta {
                model: m,
                lod0_mesh: meshes[0],
                base_vertex: lod0.base_vertex as u32,
                vertex_count: av.tiers[0].vertices.len() as u32,
                hd_head_layer,
                has_morphs,
                is_hero_cast: false,
                is_male: av.is_male,
                cloth_kind: av.cloth_kind,
                age_wrinkle: av.age_wrinkle,
                has_stubble: av.has_stubble,
                has_freckles: av.has_freckles,
                hair_rgb: av.hair_rgb,
                skin_melanin: av.skin_melanin,
                iris_color_idx: av.iris_color_idx,
                eye_left: av.eye_left,
                eye_right: av.eye_right,
                head_center: av.head_center,
                is_human_dna: false,
                face_first_index: 0,
                face_tri_count: 0,
                dna_identity_idx: u16::MAX,
                default_grooms: [u32::MAX; 4],
            });
        }
        if !is_child && opts.hero_cast && hd_head_layer != u32::MAX && has_morphs {
            if female.get(g).copied().unwrap_or(false) {
                cast_female.push(m);
            } else {
                cast_male.push(m);
            }
        }
        motion.person_group.push(g as u32);
        if !groups_used.contains(&g) {
            groups_used.push(g);
        }
    }
    // (`--npc-hero`) the close-up cast: up to eight women and eight men with HD heads and morphs, interleaved.
    if opts.hero_cast {
        for i in 0..cast_female.len().max(cast_male.len()).min(8) {
            b.lib.meta.hero_cast_models.extend(cast_female.get(i).into_iter().chain(cast_male.get(i)).copied());
        }
    }
    // The player's body: the first pool avatar (its table is the same as the street's).
    b.lib.meta.player_model = b.lib.meta.people_models[0];
    b.lib.meta.people_groups = groups_used.len() as u32;
    b.lib.meta.skeletons = groups_used.len() as u32;
    b.lib.meta.people_bone_bytes = ((b.lib.bones.len() - bones_before) * 16) as u64;
    b.lib.meta.reserved = manifest.reserved();
    // The slots as laid out.
    let mut base = 0;
    for k in 0..CLIPS {
        let frames: u32 = segs.iter().filter(|s| s.slot == k).map(|s| s.frames).sum();
        b.lib.meta.clip_frames[k] = frames;
        b.lib.meta.clip_base[k] = base;
        base += frames;
        b.lib.meta.clip_seconds[k] = if motion.looped(k) { motion.loops[k].iter().map(|l| l.seconds).sum() } else { 1.0 };
        motion.player_seconds[k] = motion.loops[k].first().map(|l| l.seconds).unwrap_or(1.0);
    }
    motion.slot_frames = b.lib.meta.clip_frames;
    b.lib.meta.motion = motion;
    Ok(rocketbox::ATLAS_RES)
}

/// what fills one stretch of the tables.
#[derive(Clone, Copy, Debug)]
enum SegKind {
    /// A 100STYLE walk (index into the loaded cycles).
    Style(usize),
    /// (`--npc-hero-gait`) A HOLD 120 Hz Vicon NPC gait cycle (index into `MotionSources::hold_cycles`).
    HoldCycle(usize),
    /// A `motion::roles` loop.
    Role(usize),
    Vehicle,
}

#[derive(Clone, Copy, Debug)]
struct Seg {
    slot: usize,
    kind: SegKind,
    /// Frames stored.
    frames: u32,
}

/// the Rocketbox clips the roles name and the 100STYLE cycles, each file verified.
struct MotionSources {
    standing_source: Option<rocketbox::BipSkeleton>,
    profile_arms: bool,
    clips: HashMap<String, crate::motion::RbClip>,
    styles: Vec<crate::motion::StyleCycle>,
    /// (`--npc-hero-gait`) 4 distinct walking + 4 distinct running HOLD Vicon NPC cycles.
    hold_cycles: Vec<crate::npc_gait::HoldNpcCycle>,
    /// The standing loops baked (`motion::roles`).
    roles: Vec<crate::motion::Role>,
    vehicle: bool,
}

/// Both motion sources, or why the people cannot move.
fn motion_sources(
    roots: &MotionRoots,
    meta: &mut crate::motion::MotionMeta,
    more_idles: bool,
    rich_motions: bool,
    lounge_motions: bool,
    vehicle: bool,
    realistic_gait: bool,
    corridor_life: bool,
    npc_hero_gait: bool,
) -> Result<MotionSources> {
    use crate::motion::{GaitKind, Manifest, load_rb_clip};
    let roles = crate::motion::roles_all(more_idles, rich_motions, lounge_motions);
    let style_list = crate::motion::styles(rich_motions);
    if !crate::motion::enabled() {
        bail!("the Rocketbox motions are switched off (--no-rocketbox-motions), and nothing else moves the people");
    }
    let clips_root = roots.clips.as_ref().ok_or_else(|| anyhow!("no Rocketbox motion clips: no copy at {}", eo_data::external::PEOPLE_MOTIONS.looked_in()))?;
    let styles_root = roots.styles.as_ref().ok_or_else(|| anyhow!("no 100STYLE walks: no copy at {}", eo_data::external::PEOPLE_STYLES.looked_in()))?;
    let clips = (|| -> Result<HashMap<String, crate::motion::RbClip>> {
        let m = Manifest::clips()?;
        m.read(clips_root, "LICENSES.md").context("the copy's LICENSES.md")?;
        let mut ids: Vec<&str> = roles.iter().flat_map(|r| r.clips()).collect();
        if vehicle { ids.extend(["f-sit-chair-idle-neutral-01", "m-sit-chair-idle-neutral-01"]); }
        ids.sort_unstable();
        ids.dedup();
        let loaded: Vec<Result<crate::motion::RbClip>> = std::thread::scope(|s| ids.iter().map(|id| s.spawn(|| load_rb_clip(clips_root, &m, id))).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("motion clip thread")).collect());
        let mut map = HashMap::new();
        for c in loaded {
            let c = c?;
            map.insert(c.id.clone(), c);
        }
        Ok(map)
    })()
    .context("the Rocketbox motion clips")?;
    let styles = (|| -> Result<Vec<crate::motion::StyleCycle>> {
        let m = Manifest::styles()?;
        m.read(styles_root, "LICENSES.md").context("the copy's LICENSES.md")?;
        // Every file read and verified first (a damaged copy is refused) ...
        let files: Vec<Vec<u8>> = style_list.iter().map(|(name, _)| m.read(styles_root, &crate::motion::style_file(name))).collect::<Result<_>>()?;
        let loaded: Vec<Result<crate::motion::StyleCycle>> = std::thread::scope(|s| {
            style_list
                .iter()
                .zip(&files)
                .map(|((name, phone), bytes)| {
                    s.spawn(move || crate::motion::style_from_bytes_opts(bytes, name, *phone, GaitKind::Walk, realistic_gait))
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("style thread"))
                .collect()
        });
        // ... then a take with no clean cycle is left out (the data decides it, not the copy).
        let mut v = vec![];
        for (i, c) in loaded.into_iter().enumerate() {
            match c {
                Ok(c) => v.push(c),
                Err(e) => meta.notes.push(format!("100STYLE {} left out: {e:#}", style_list[i].0)),
            }
        }
        if v.is_empty() {
            bail!("no style gave a gait cycle");
        }
        // (`--people-gait`) Append 100STYLE running and crouched-walk clips after `STYLES`
        // (verified when present on disk; synthesized fallback if an older copy has not
        // yet run `scripts/setup-assets.py --only people-styles`).
        if realistic_gait {
            let extra_files: Vec<Option<Vec<u8>>> = crate::motion::GAIT_CLIPS
                .iter()
                .map(|(_, clip_id, _)| {
                    let rel = crate::motion::style_clip_file(clip_id);
                    let abs = rel.split('/').fold(styles_root.to_path_buf(), |acc, c| acc.join(c));
                    if abs.is_file() {
                        m.read(styles_root, &rel).map(Some)
                    } else {
                        Ok(None)
                    }
                })
                .collect::<Result<_>>()?;
            let extra_loaded: Vec<Option<Result<crate::motion::StyleCycle>>> = std::thread::scope(|s| {
                crate::motion::GAIT_CLIPS
                    .iter()
                    .zip(&extra_files)
                    .map(|((name, _, kind), opt)| {
                        s.spawn(move || {
                            opt.as_ref().map(|bytes| crate::motion::style_from_bytes_opts(bytes, name, false, *kind, true))
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().expect("gait clip thread"))
                    .collect()
            });
            let neutral_base = v.iter().find(|c| c.name == "Neutral").cloned().unwrap_or_else(|| v[0].clone());
            let rushed_base = v.iter().find(|c| c.name == "Rushed").cloned().unwrap_or_else(|| neutral_base.clone());
            let mut run_cycle: Option<crate::motion::StyleCycle> = None;
            for ((name, clip_id, kind), res) in crate::motion::GAIT_CLIPS.iter().zip(extra_loaded) {
                let fallback_base = if kind.is_run() { &rushed_base } else { &neutral_base };
                let cycle = match res {
                    Some(Ok(c)) => c,
                    Some(Err(e)) => {
                        meta.notes.push(format!("100STYLE {clip_id} left out ({e:#}); using fallback for {name}"));
                        crate::motion::synthesize_gait_cycle(fallback_base, name, *kind)
                    }
                    None => {
                        meta.notes.push(format!("100STYLE {clip_id} absent (run scripts/setup-assets.py --only people-styles); using fallback for {name}"));
                        crate::motion::synthesize_gait_cycle(fallback_base, name, *kind)
                    }
                };
                if *kind == GaitKind::Run {
                    run_cycle = Some(cycle.clone());
                }
                v.push(cycle);
            }
            if let Some(rc) = run_cycle {
                v.push(crate::motion::derive_sprint_cycle(&rc));
            }
        }
        // (`--no-corridor-life`) Append slope, stair, and carry-arm locomotion cycles after all
        // existing slot-0 cycles so existing style indices never shift.
        if corridor_life {
            let neutral_base = v.iter().find(|c| c.name == "Neutral").cloned().unwrap_or_else(|| v[0].clone());
            v.extend(crate::motion::derive_corridor_cycles(&neutral_base));
        }
        if let Some(deg) = crate::motion::level_heads(&mut v) {
            meta.notes.push(format!("100STYLE: the Neutral take's mean neck and head rotations ({deg:.1} degrees together) taken out of every style"));
        }
        Ok(v)
    })()
    .context("the 100STYLE walks")?;
    let hold_cycles = if npc_hero_gait {
        match eo_data::external::HERO_MOTIONS.root() {
            Some(hero_root) => {
                let ref_bind = crate::npc_gait::canonical_adult_bind();
                match crate::npc_gait::load_npc_gait_cycles(&hero_root, &ref_bind) {
                    Ok(cycles) => cycles,
                    Err(e) => {
                        meta.notes.push(format!("--npc-hero-gait unavailable ({e:#}); falling back to 100STYLE"));
                        Vec::new()
                    }
                }
            }
            None => {
                meta.notes.push(format!(
                    "--npc-hero-gait absent (no copy at {}; run scripts/setup-assets.py --only hero-motions)",
                    eo_data::external::HERO_MOTIONS.looked_in()
                ));
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    Ok(MotionSources { clips, styles, hold_cycles, roles, vehicle, standing_source: None, profile_arms: false })
}

/// the stretches of every table, in order: one walk loop a style in slot 0,
/// the `motion::roles` loops of each standing slot after it.
fn layout(mo: &MotionSources) -> Vec<Seg> {
    let mut segs: Vec<Seg> = (0..mo.styles.len()).map(|i| Seg { slot: 0, kind: SegKind::Style(i), frames: crate::motion::WALK_FRAMES + 1 }).collect();
    for i in 0..mo.hold_cycles.len() {
        segs.push(Seg { slot: 0, kind: SegKind::HoldCycle(i), frames: crate::motion::WALK_FRAMES + 1 });
    }
    for slot in 1..CLIPS {
        for (i, r) in mo.roles.iter().enumerate().filter(|(_, r)| r.slot == slot) {
            segs.push(Seg { slot, kind: SegKind::Role(i), frames: (r.seconds * r.fps).round() as u32 + 1 });
        }
    }
    if mo.vehicle {
        segs.push(Seg { slot: 3, kind: SegKind::Vehicle, frames: crate::occupants::FRAMES });
    }
    segs
}

/// every group's table over the layout, the motion meta filled for it. None
/// for a group that cannot be baked (its people are left out).
fn bake_groups(
    skels: &[&rocketbox::BipSkeleton],
    female: &[bool],
    mo: &MotionSources,
    meta: &mut crate::motion::MotionMeta,
    missing: &mut Vec<String>,
    steady: bool,
    phone_grip: bool,
    realistic_gait: bool,
    corridor_life: bool,
) -> (Vec<Seg>, Vec<Option<Vec<[f32; 4]>>>) {
    use crate::motion::{GaitKind, LoopMeta, StyleMeta};
    use rocketbox::BakeSrc;
    let roles = &mo.roles;
    let segs = layout(mo);
    let mut tables = vec![];
    let mut strides: Vec<Vec<Option<(f32, f32)>>> = vec![];
    for (g, sk) in skels.iter().enumerate() {
        let clip_of = |r: usize| mo.clips.get(if female[g] { roles[r].female } else { roles[r].male });
        let layer_of = |r: usize| roles[r].layer(female[g]).and_then(|(id, _)| mo.clips.get(id));
        let relaxed = if mo.standing_source.is_none() {
            clip_of(0).and_then(|c| rocketbox::relaxed_hands(sk, c, &roles[0]).ok())
        } else {
            None
        };
        let srcs: Option<Vec<BakeSrc>> = segs
            .iter()
            .map(|s| match s.kind {
                SegKind::Vehicle => Some(BakeSrc::Vehicle {
                    standing: clip_of(0)?,
                    seated: mo.clips.get(if female[g] { "f-sit-chair-idle-neutral-01" } else { "m-sit-chair-idle-neutral-01" })?,
                }),
                SegKind::Style(i) => Some(BakeSrc::Style { cycle: &mo.styles[i] }),
                SegKind::HoldCycle(i) => Some(BakeSrc::HoldCycle { cycle: &mo.hold_cycles[i] }),
                SegKind::Role(r) => clip_of(r).map(|clip| BakeSrc::Clip { clip, role: &roles[r], frames: s.frames, layer: layer_of(r) }),
            })
            .collect();
        match srcs.ok_or_else(|| anyhow!("a role's clip is missing")).and_then(|srcs| rocketbox::bake_list_on_bind(sk, mo.standing_source.as_ref(), &srcs, relaxed.as_deref(), steady, phone_grip, realistic_gait, mo.profile_arms)) {
            Ok(bk) => {
                if g == 0 && steady {
                    let moved: Vec<String> = segs.iter().zip(&bk.nods).filter_map(|(s, n)| n.filter(|(a, b)| (a - b).abs() > 0.5).map(|(a, b)| format!("{} {a:+.0} -> {b:+.0}", match s.kind { SegKind::Style(i) => mo.styles[i].name.clone(), SegKind::HoldCycle(i) => mo.hold_cycles[i].name.clone(), SegKind::Role(r) => roles[r].name.to_string(), SegKind::Vehicle => "vehicle entry".into() }))).collect();
                    meta.notes.push(format!("steady heads (mean nod, degrees down): {}", moved.join(", ")));
                }
                tables.push(Some(bk.rows));
                strides.push(bk.strides);
            }
            Err(e) => {
                missing.push(format!("people: proportion group {g}: bake: {e:#}"));
                tables.push(None);
                strides.push(vec![]);
            }
        }
    }
    meta.walk = "100style".into();
    meta.steady = steady;
    meta.realistic_gait = realistic_gait;
    meta.standing = "rocketbox".into();
    meta.group_female = female.to_vec();
    meta.group_bind = skels.iter().map(|sk| sk.pos.iter().map(|p| p.to_array()).collect()).collect();
    meta.walk_frames = crate::motion::WALK_FRAMES;
    meta.styles = mo
        .styles
        .iter()
        .map(|c| StyleMeta {
            name: c.name.clone(),
            phone: c.phone,
            kind: c.kind,
            seconds: c.seconds,
            stride: c.stride,
            speed: c.speed,
            from_s: c.from_s,
            stride_scale: c.stride_scale,
        })
        .collect();
    let hold_base = meta.styles.len();
    for c in &mo.hold_cycles {
        meta.styles.push(StyleMeta {
            name: c.name.clone(),
            phone: false,
            kind: c.kind,
            seconds: c.seconds,
            stride: c.stride,
            speed: c.speed,
            from_s: c.from_s,
            stride_scale: 1.0,
        });
    }
    if realistic_gait {
        meta.brisk_style = meta.style_index("Rushed").or_else(|| meta.style_index("Proud"));
        meta.jog_style = meta.style_index("NeutralJog").or_else(|| meta.style_index("ProudJog"));
        meta.run_style = meta.style_index("RushedRun").or(meta.jog_style);
        meta.sprint_style = meta.style_index("RushedSprint").or(meta.run_style);
        meta.crouch_style = meta.style_index("Crouched");
        meta.jog_styles = meta
            .styles
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (i < hold_base && s.kind == GaitKind::Jog).then_some(i))
            .collect();
    }
    meta.corridor_life = corridor_life;
    if corridor_life {
        meta.uphill_style = meta.style_index("UphillWalk");
        meta.downhill_style = meta.style_index("DownhillWalk");
        meta.stair_climb_style = meta.style_index("StairClimb");
        meta.stair_descend_style = meta.style_index("StairDescend");
        meta.carry_bag_style = meta.style_index("CarryBagRight");
        meta.carry_coffee_style = meta.style_index("CarryCoffeeRight");
    }
    if !mo.hold_cycles.is_empty() {
        meta.npc_hero_gait = true;
        meta.npc_walk_styles = (hold_base..meta.styles.len())
            .filter(|&i| meta.styles[i].kind == GaitKind::Walk)
            .collect();
        meta.npc_run_styles = (hold_base..meta.styles.len())
            .filter(|&i| meta.styles[i].kind.is_run())
            .collect();
        let hold_jogs: Vec<usize> = (hold_base..meta.styles.len())
            .filter(|&i| meta.styles[i].kind == GaitKind::Jog)
            .collect();
        let hold_runs: Vec<usize> = (hold_base..meta.styles.len())
            .filter(|&i| meta.styles[i].kind == GaitKind::Run)
            .collect();
        let hold_sprints: Vec<usize> = (hold_base..meta.styles.len())
            .filter(|&i| meta.styles[i].kind == GaitKind::Sprint)
            .collect();
        if !hold_jogs.is_empty() {
            meta.jog_styles = hold_jogs;
            meta.jog_style = meta.jog_styles.first().copied();
        }
        if !hold_runs.is_empty() {
            meta.run_styles = hold_runs;
            meta.run_style = meta.run_styles.first().copied();
        }
        if !hold_sprints.is_empty() {
            meta.sprint_styles = hold_sprints;
            meta.sprint_style = meta.sprint_styles.first().copied();
        }
        meta.brisk_style = meta.style_index("HoldWalkBrisk").or(meta.brisk_style);
    }
    for (g, sk) in skels.iter().enumerate() {
        let mut row = vec![];
        for (i, c) in mo.styles.iter().enumerate() {
            let seg = segs.iter().position(|s| matches!(s.kind, SegKind::Style(x) if x == i)).unwrap();
            // Scaled by the leg length (and stance-warp factor) when the planted foot could not be measured.
            let scaled = c.stride * c.stride_scale * (1.0 + c.run_warp) * sk.pos[0].y / c.nodes.iter().find(|n| n.name == "Hips").map(|n| n.t.y).unwrap_or(1.0).max(0.1);
            let tol = if c.kind.is_run() { 0.45 } else { 0.30 };
            let stride = match strides.get(g).and_then(|v| v.get(seg)).copied().flatten() {
                Some((s, slide)) if (s / scaled - 1.0).abs() < tol => {
                    if g == 0 || slide > 0.15 {
                        meta.notes.push(format!("group {g} {}: stride {s:.3} m measured ({scaled:.3} m by leg length), median planted-foot slide {:.0} %", c.name, slide * 100.0));
                    }
                    s
                }
                other => {
                    meta.notes.push(format!("group {g} {}: stride by leg length {scaled:.3} m (measured {other:?})", c.name));
                    scaled
                }
            };
            row.push([stride, stride / c.seconds.max(0.3)]);
        }
        for (i, c) in mo.hold_cycles.iter().enumerate() {
            let seg = segs.iter().position(|s| matches!(s.kind, SegKind::HoldCycle(x) if x == i)).unwrap();
            let leg_ratio = (sk.pos[0].y / c.ref_hip_y.max(0.5)).clamp(0.55, 1.35);
            let scaled = c.stride * leg_ratio;
            let tol = if c.kind.is_run() { 0.45 } else { 0.30 };
            let stride = match strides.get(g).and_then(|v| v.get(seg)).copied().flatten() {
                Some((s, slide)) if (s / scaled - 1.0).abs() < tol => {
                    if g == 0 || slide > 0.15 {
                        meta.notes.push(format!(
                            "group {g} {} ({}): stride {s:.3} m measured ({scaled:.3} m by leg length), median planted-foot slide {:.0} %",
                            c.name, c.label, slide * 100.0
                        ));
                    }
                    s
                }
                other => {
                    meta.notes.push(format!(
                        "group {g} {} ({}): stride by leg length {scaled:.3} m (measured {other:?})",
                        c.name, c.label
                    ));
                    scaled
                }
            };
            row.push([stride, stride / c.seconds.max(0.25)]);
        }
        meta.group_walk.push(row);
    }
    let mut first = [0u32; CLIPS];
    for s in &segs {
        if let SegKind::Role(r) = s.kind {
            let role = &roles[r];
            meta.loops[s.slot].push(LoopMeta { role: role.name.into(), family: role.family, first: first[s.slot], frames: s.frames - 1, seconds: role.seconds, female: role.female.into(), male: role.male.into() });
        }
        first[s.slot] += s.frames;
    }
    for c in mo.styles.iter() {
        meta.notes.push(format!("100STYLE {}: a {:.2} s cycle of {:.2} m ({:.2} m/s) from {:.1} s of the take ({} cycles in it, {:.1} degrees of turn over it and the one before), stride x {:.2}", c.name, c.seconds, c.stride, c.speed, c.from_s, c.cycles, c.turn_deg, c.stride_scale));
    }
    for c in mo.hold_cycles.iter() {
        meta.notes.push(format!(
            "HOLD NPC {} ({}, {:?}, {}): a {:.2} s cycle of {:.2} m ({:.2} m/s) from {:.1} s ({:.1} deg turn, {:.1} deg seam, {:.1} deg elbow)",
            c.name, c.label, c.kind, c.source_clip, c.seconds, c.stride, c.speed, c.from_s, c.turn_deg, c.seam_deg, c.mean_elbow_deg
        ));
    }
    (segs, tables)
}

// ---------------------------------------------------------------- cache

fn put(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn take<'a>(b: &'a [u8], at: &mut usize) -> Result<&'a [u8]> {
    if *at + 8 > b.len() {
        bail!("cache truncated");
    }
    let n = u64::from_le_bytes(b[*at..*at + 8].try_into().unwrap()) as usize;
    *at += 8;
    if *at + n > b.len() {
        bail!("cache truncated");
    }
    let s = &b[*at..*at + n];
    *at += n;
    Ok(s)
}

// A tagged block ahead of the model array keeps map-free caches byte compatible.
// A GpuModel array is never four bytes long.
fn put_maps(payload: &mut Vec<u8>, atlas: &eo_assets::extension_atlas::Atlas) {
    if atlas.is_empty() { return; }
    put(payload, b"MAPS");
    put(payload, &(atlas.images.len() as u32).to_le_bytes());
    for image in &atlas.images {
        put(payload, bytemuck::bytes_of(&[image.width, image.height, image.srgb as u32]));
        put(payload, &image.rgba);
    }
}

fn take_maps(payload: &[u8], at: &mut usize) -> Result<eo_assets::extension_atlas::Atlas> {
    let mut atlas = eo_assets::extension_atlas::Atlas::default();
    let start = *at;
    if take(payload, at)? != b"MAPS" {
        *at = start;
        return Ok(atlas);
    }
    let n = u32::from_le_bytes(take(payload, at)?.try_into().map_err(|_| anyhow!("map count"))?);
    for _ in 0..n {
        let [width, height, colour] = bytemuck::try_pod_read_unaligned::<[u32; 3]>(take(payload, at)?)
            .map_err(|_| anyhow!("map header"))?;
        let bytes = take(payload, at)?;
        if width == 0 || height == 0 || (width as usize * height as usize).checked_mul(4) != Some(bytes.len()) {
            bail!("invalid cached agent material map");
        }
        atlas.images.push(eo_assets::extension_atlas::Image { width, height, srgb: colour != 0, rgba: bytes.into() });
    }
    Ok(atlas)
}

pub fn write_cache(path: &Path, lib: &Library) -> Result<()> {
    let mut payload = vec![];
    put(&mut payload, &serde_json::to_vec(&lib.meta)?);
    put(&mut payload, bytemuck::cast_slice(&lib.vertices));
    put(&mut payload, bytemuck::cast_slice(&lib.indices));
    put(&mut payload, bytemuck::cast_slice(&lib.meshes));
    put(&mut payload, bytemuck::cast_slice(&lib.materials));
    put_maps(&mut payload, &lib.gltf_maps);
    put(&mut payload, bytemuck::cast_slice(&lib.models));
    put(&mut payload, bytemuck::cast_slice(&lib.bones));
    put(&mut payload, &(lib.atlases.len() as u32).to_le_bytes());
    for a in &lib.atlases {
        put(&mut payload, &a.res.to_le_bytes());
        for m in &a.maps {
            put(&mut payload, m);
        }
        // the BC chains.
        put(&mut payload, &a.bc_levels.to_le_bytes());
        for m in &a.bc {
            put(&mut payload, m);
        }
    }
    // (`--npc-hero`) the hero cook's buffers and layers after everything else; nothing without them.
    if !lib.hero_extra.is_empty() || !lib.morph_headers.is_empty() || !lib.hd_heads.is_empty() {
        put(&mut payload, b"HER2");
        put(&mut payload, bytemuck::cast_slice(&lib.hero_extra));
        put(&mut payload, bytemuck::cast_slice(&lib.morph_headers));
        put(&mut payload, bytemuck::cast_slice(&lib.morph_deltas));
        put(&mut payload, &(lib.hd_heads.len() as u32).to_le_bytes());
        for hd in &lib.hd_heads {
            put(&mut payload, &hd.res.to_le_bytes());
            put(&mut payload, &hd.bc_levels.to_le_bytes());
            put(&mut payload, &hd.head_albedo_bc3);
            put(&mut payload, &hd.head_normal_bc5);
            put(&mut payload, &hd.hair_albedo_bc3);
            put(&mut payload, &hd.hair_aux_bc3);
            put(&mut payload, &hd.body_albedo_bc3);
            put(&mut payload, &hd.body_normal_bc5);
        }
    }
    put_dents(&mut payload, lib.dents.as_ref());
    put_bound(&mut payload, &lib.bound);
    let digest = Sha256::digest(&payload);
    let mut out = Vec::with_capacity(payload.len() + 40);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&COOK_VERSION.to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(&payload);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// (tests) A library of one vehicle made through the compaction (`compact_body`), with its cages.
#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;
    pub fn compact_vehicle(lods: &[CookedBody], cages: &[crate::automotive::cages::Cage]) -> Library {
        let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
        let levels = [lods.first().cloned(), lods.get(1).cloned(), lods.get(2).cloned()];
        b.vehicle_caged("compacted", &levels, 4.0, 0.3, CookOptions::default(), true, Some(cages), None);
        b.lib
    }
}

/// (`--car-damage`) The dents' section of a cache (`Library::dents`), after the others.
const DENTS_TAG: &[u8] = b"DNT2";
/// The cars' bound rows (`Library::bound`).
const BOUND_TAG: &[u8] = b"BND1";

fn put_bound(payload: &mut Vec<u8>, bound: &[crate::automotive::rebind::BoundRow]) {
    if !bound.is_empty() {
        put(payload, BOUND_TAG);
        put(payload, bytemuck::cast_slice(bound));
    }
}

fn put_dents(payload: &mut Vec<u8>, dents: Option<&crate::automotive::dent_stream::DentStream>) {
    let Some(d) = dents else { return };
    put(payload, DENTS_TAG);
    put(payload, bytemuck::cast_slice(&d.meshes));
    put(payload, bytemuck::cast_slice(&d.weights));
    put(payload, &(d.models.len() as u32).to_le_bytes());
    for m in &d.models {
        let wheels: Vec<f32> = m.wheels.iter().flat_map(|w| [w.centre[0], w.centre[1], w.centre[2], w.radius, w.half_width]).collect();
        put(payload, &m.model.to_le_bytes());
        put(payload, bytemuck::cast_slice(&wheels));
        put(payload, bytemuck::cast_slice(&m.points));
        put(payload, bytemuck::cast_slice(&m.cuts));
    }
    put(payload, bytemuck::cast_slice(&d.cuts));
}

fn take_dents(payload: &[u8], at: &mut usize) -> Result<crate::automotive::dent_stream::DentStream> {
    use crate::automotive::dent_stream::{DentModel, DentStream, WheelSolid};
    let meshes = bytemuck::pod_collect_to_vec(take(payload, at)?);
    let weights = bytemuck::pod_collect_to_vec(take(payload, at)?);
    let n = u32::from_le_bytes(take(payload, at)?.try_into().map_err(|_| anyhow!("dent model count"))?);
    let mut models = vec![];
    for _ in 0..n {
        let model = u32::from_le_bytes(take(payload, at)?.try_into().map_err(|_| anyhow!("dent model"))?);
        let w: Vec<f32> = bytemuck::pod_collect_to_vec(take(payload, at)?);
        ensure!(w.len() == 20, "dent wheels: {} numbers", w.len());
        let wheels = std::array::from_fn(|i| WheelSolid { centre: [w[5 * i], w[5 * i + 1], w[5 * i + 2]], radius: w[5 * i + 3], half_width: w[5 * i + 4] });
        let points = bytemuck::pod_collect_to_vec(take(payload, at)?);
        let cuts: Vec<u32> = bytemuck::pod_collect_to_vec(take(payload, at)?);
        let cuts = cuts.try_into().map_err(|_| anyhow!("dent model cuts"))?;
        models.push(DentModel { model, points, wheels, cuts });
    }
    let cuts = bytemuck::pod_collect_to_vec(take(payload, at)?);
    Ok(DentStream { meshes, weights, models, cuts })
}

pub fn read_cache(path: &Path) -> Result<Library> {
    let b = std::fs::read(path)?;
    if b.len() < 40 || &b[..4] != MAGIC {
        bail!("not an agent library cache");
    }
    if u32::from_le_bytes(b[4..8].try_into().unwrap()) != COOK_VERSION {
        bail!("cache version differs");
    }
    let payload = &b[40..];
    if Sha256::digest(payload).as_slice() != &b[8..40] {
        bail!("cache payload digest mismatch");
    }
    let mut at = 0;
    let meta: Meta = serde_json::from_slice(take(payload, &mut at)?)?;
    let vertices = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let indices = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let meshes = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let materials = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let gltf_maps = take_maps(payload, &mut at)?;
    let models = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let bones = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let n = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("atlas count"))?);
    let mut atlases = vec![];
    for _ in 0..n {
        let res = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("atlas res"))?);
        let maps = [take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec()];
        let bc_levels = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("atlas levels"))?);
        let bc = [take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec()];
        atlases.push(Atlas { res, maps, bc, bc_levels });
    }
    let (mut hero_extra, mut morph_headers, mut morph_deltas, mut hd_heads) = (vec![], vec![], vec![], vec![]);
    let mut dents = None;
    let mut bound = vec![];
    while at < payload.len() {
        let tag = take(payload, &mut at)?;
        if tag == DENTS_TAG {
            dents = Some(take_dents(payload, &mut at)?);
        } else if tag == BOUND_TAG {
            bound = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
        } else if tag == b"HERO" || tag == b"HER2" {
            let has_body = tag == b"HER2";
            hero_extra = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
            morph_headers = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
            morph_deltas = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
            let hn = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd head count"))?);
            for _ in 0..hn {
                let res = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd head res"))?);
                let bc_levels = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd head levels"))?);
                let head_albedo_bc3 = take(payload, &mut at)?.to_vec();
                let head_normal_bc5 = take(payload, &mut at)?.to_vec();
                let hair_albedo_bc3 = take(payload, &mut at)?.to_vec();
                let hair_aux_bc3 = take(payload, &mut at)?.to_vec();
                let body_albedo_bc3 = if has_body { take(payload, &mut at)?.to_vec() } else { Vec::new() };
                let body_normal_bc5 = if has_body { take(payload, &mut at)?.to_vec() } else { Vec::new() };
                hd_heads.push(HdHeadLayer { res, bc_levels, head_albedo_bc3, head_normal_bc5, hair_albedo_bc3, hair_aux_bc3, body_albedo_bc3, body_normal_bc5, skin_aux_bc3: Vec::new(), wrinkle_normal_bc5: Vec::new(), body_res: 0 });
            }
        } else {
            break; // a section this build does not read
        }
    }
    let mut lib = Library {
        vertices,
        indices,
        meshes,
        materials,
        bound,
        gltf_maps,
        models,
        bones,
        atlases,
        coupe_maps: None,
        hero_extra,
        morph_headers,
        morph_deltas,
        hd_heads,
        dents,
        strand_grooms: Vec::new(),
        human_dna: None,
        generator: None,
        test_player: None,
        hero_locomotion: None,
        player_live_rig: None,
        meta,
        from_cache: true,
        load_ms: 0.0,
        cache_path: None,
    };
    lib.prepare_live_mesh_spans();
    Ok(lib)
}

/// (`--player-dna`) Write the unified digital-human library into its own `HUM1` cache
/// (separate from the Rocketbox people's `EOAL` one).
pub fn write_hum1_cache(path: &Path, lib: &Library) -> Result<()> {
    let mut payload = Vec::new();
    put(&mut payload, &serde_json::to_vec(&lib.meta)?);
    put(&mut payload, &serde_json::to_vec(&lib.human_dna)?);
    put(&mut payload, bytemuck::cast_slice(&lib.vertices));
    put(&mut payload, bytemuck::cast_slice(&lib.indices));
    put(&mut payload, bytemuck::cast_slice(&lib.meshes));
    put(&mut payload, bytemuck::cast_slice(&lib.materials));
    put_maps(&mut payload, &lib.gltf_maps);
    put(&mut payload, bytemuck::cast_slice(&lib.models));
    put(&mut payload, bytemuck::cast_slice(&lib.bones));
    put(&mut payload, &(lib.atlases.len() as u32).to_le_bytes());
    for a in &lib.atlases {
        put(&mut payload, &a.res.to_le_bytes());
        for m in &a.maps {
            put(&mut payload, m);
        }
        put(&mut payload, &a.bc_levels.to_le_bytes());
        for m in &a.bc {
            put(&mut payload, m);
        }
    }
    put(&mut payload, bytemuck::cast_slice(&lib.hero_extra));
    put(&mut payload, bytemuck::cast_slice(&lib.morph_headers));
    put(&mut payload, bytemuck::cast_slice(&lib.morph_deltas));
    put(&mut payload, &(lib.hd_heads.len() as u32).to_le_bytes());
    for hd in &lib.hd_heads {
        put(&mut payload, &hd.res.to_le_bytes());
        put(&mut payload, &hd.bc_levels.to_le_bytes());
        put(&mut payload, &hd.body_res.to_le_bytes());
        put(&mut payload, &hd.head_albedo_bc3);
        put(&mut payload, &hd.head_normal_bc5);
        put(&mut payload, &hd.hair_albedo_bc3);
        put(&mut payload, &hd.hair_aux_bc3);
        put(&mut payload, &hd.body_albedo_bc3);
        put(&mut payload, &hd.body_normal_bc5);
        put(&mut payload, &hd.skin_aux_bc3);
        put(&mut payload, &hd.wrinkle_normal_bc5);
    }
    put(&mut payload, &(lib.strand_grooms.len() as u32).to_le_bytes());
    for gm in &lib.strand_grooms {
        put(&mut payload, gm.id.as_bytes());
        put(&mut payload, &crate::human_dna::write_eohair(gm));
    }
    put_dents(&mut payload, lib.dents.as_ref());
    put_bound(&mut payload, &lib.bound);
    let digest = Sha256::digest(&payload);
    let mut out = Vec::with_capacity(payload.len() + 40);
    out.extend_from_slice(crate::human_dna::HUM1_MAGIC);
    out.extend_from_slice(&crate::human_dna::HUMAN_DNA_COOK_VERSION.to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(&payload);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// (`--player-dna`) Read the unified digital-human library from its `HUM1` cache.
pub fn read_hum1_cache(path: &Path) -> Result<Library> {
    let b = std::fs::read(path)?;
    if b.len() < 40 || &b[..4] != crate::human_dna::HUM1_MAGIC {
        bail!("not a HUM1 human-dna library cache");
    }
    if u32::from_le_bytes(b[4..8].try_into().unwrap()) != crate::human_dna::HUMAN_DNA_COOK_VERSION {
        bail!("HUM1 cache version differs");
    }
    let payload = &b[40..];
    if Sha256::digest(payload).as_slice() != &b[8..40] {
        bail!("HUM1 cache payload digest mismatch");
    }
    let mut at = 0;
    let meta: Meta = serde_json::from_slice(take(payload, &mut at)?)?;
    let human_dna: Option<crate::human_dna::HumanDnaCatalog> = serde_json::from_slice(take(payload, &mut at)?)?;
    let vertices = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let indices = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let meshes = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let materials = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let gltf_maps = take_maps(payload, &mut at)?;
    let models = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let bones = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let n = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("atlas count"))?);
    let mut atlases = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let res = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("atlas res"))?);
        let maps = [take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec()];
        let bc_levels = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("atlas levels"))?);
        let bc = [take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec(), take(payload, &mut at)?.to_vec()];
        atlases.push(Atlas { res, maps, bc, bc_levels });
    }
    let hero_extra = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let morph_headers = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let morph_deltas = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
    let hn = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd head count"))?);
    let mut hd_heads = Vec::with_capacity(hn as usize);
    for _ in 0..hn {
        let res = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd head res"))?);
        let bc_levels = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd head levels"))?);
        let body_res = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("hd body res"))?);
        let head_albedo_bc3 = take(payload, &mut at)?.to_vec();
        let head_normal_bc5 = take(payload, &mut at)?.to_vec();
        let hair_albedo_bc3 = take(payload, &mut at)?.to_vec();
        let hair_aux_bc3 = take(payload, &mut at)?.to_vec();
        let body_albedo_bc3 = take(payload, &mut at)?.to_vec();
        let body_normal_bc5 = take(payload, &mut at)?.to_vec();
        let skin_aux_bc3 = take(payload, &mut at)?.to_vec();
        let wrinkle_normal_bc5 = take(payload, &mut at)?.to_vec();
        hd_heads.push(HdHeadLayer {
            res,
            bc_levels,
            head_albedo_bc3,
            head_normal_bc5,
            hair_albedo_bc3,
            hair_aux_bc3,
            body_albedo_bc3,
            body_normal_bc5,
            skin_aux_bc3,
            wrinkle_normal_bc5,
            body_res,
        });
    }
    let gn = u32::from_le_bytes(take(payload, &mut at)?.try_into().map_err(|_| anyhow!("strand groom count"))?);
    let mut strand_grooms = Vec::with_capacity(gn as usize);
    for _ in 0..gn {
        let id = String::from_utf8(take(payload, &mut at)?.to_vec()).map_err(|_| anyhow!("groom id utf8"))?;
        let blob = take(payload, &mut at)?;
        strand_grooms.push(crate::human_dna::parse_eohair(blob, id)?);
    }
    let (mut dents, mut bound) = (None, vec![]);
    while at < payload.len() {
        let tag = take(payload, &mut at)?;
        if tag == DENTS_TAG {
            dents = Some(take_dents(payload, &mut at)?);
        } else if tag == BOUND_TAG {
            bound = bytemuck::pod_collect_to_vec(take(payload, &mut at)?);
        } else {
            break; // a section this build does not read
        }
    }
    let mut lib = Library {
        vertices,
        indices,
        meshes,
        materials,
        bound,
        gltf_maps,
        models,
        bones,
        atlases,
        coupe_maps: None,
        hero_extra,
        morph_headers,
        morph_deltas,
        hd_heads,
        dents,
        strand_grooms,
        human_dna,
        generator: None,
        test_player: None,
        hero_locomotion: None,
        player_live_rig: None,
        meta,
        from_cache: true,
        load_ms: 0.0,
        cache_path: None,
    };
    lib.prepare_live_mesh_spans();
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_motion_missing_packs_leave_the_procedural_bake_available() {
        let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
        let opts = CookOptions { generate_outfits: true, generated_motions: true, ..Default::default() };
        assert!(bake_generated_motions(&mut b, opts, &MotionRoots::default()).is_err());
        assert!(b.lib.bones.is_empty());
        assert!(!b.lib.meta.motion.any());
        crate::humans::bake(&mut b.lib, false, false);
        assert!(!b.lib.meta.motion.styled());
        assert!(b.lib.meta.motion.has_family(crate::motion::Family::Idle));
        assert!(b.lib.meta.clip_frames[0] > 1);
    }

    #[test]
    fn generated_motion_optional_packs_play_on_one_bind() {
        use crate::humans::{BodyStyle, refit::generated_bind};
        use crate::motion::Family;
        use crate::pose_pool::{J_L_FOOT, sample_baked_slot};
        let roots = MotionRoots::from_env();
        if roots.clips.is_none() || roots.styles.is_none() || rocketbox::root_from_env().is_none() {
            eprintln!("skipping generated motion pack test: external people, motions or styles absent");
            return;
        }
        let opts = CookOptions {
            generate_outfits: true,
            generated_motions: true,
            human_body: BodyStyle::Closeup,
            realistic_gait: true,
            npc_hero_gait: true,
            more_idles: true,
            steady_heads: true,
            corridor_life: true,
            ..Default::default()
        };
        let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
        bake_generated_motions(&mut b, opts, &roots).unwrap();
        let m = &b.lib.meta.motion;
        let expected: Vec<_> = generated_bind(opts.human_body).pos.iter().map(|p| p.to_array()).collect();
        assert_eq!(m.group_bind, [expected]);
        let bind = &m.group_bind[0];
        let mut styles = std::collections::BTreeSet::new();
        let mut idles = std::collections::BTreeSet::new();
        for id in 1..=128 {
            let key = crate::motion::walker_key(id);
            let style = m.pick_style(0, 1.3, 1.0, false, &key);
            assert!(style < m.styles.len());
            assert!(!m.styles[style].phone);
            if m.npc_hero_gait {
                assert!(m.npc_walk_styles.contains(&style));
            }
            styles.insert(style);
            idles.insert(m.pick_loop(Family::Idle, &key).unwrap());
        }
        assert!(styles.len() > 1 && idles.len() > 1);
        for style in styles {
            let pose = |phase| sample_baked_slot(&b.lib, 0, bind.len(), 0, m.walk_anim(style, phase), bind);
            assert!(pose(0.).pos[J_L_FOOT].distance(pose(0.5).pos[J_L_FOOT]) > 0.05);
            assert!(pose(0.).pos[J_L_FOOT].distance(pose(0.99999).pos[J_L_FOOT]) < 0.002);
        }
        for (slot, lp) in idles {
            let phase = m.clip_phase(slot, lp, 0.35);
            let pose = sample_baked_slot(&b.lib, 0, bind.len(), slot, phase, bind);
            assert!(pose.pos.iter().all(|p| p.is_finite()));
        }
    }

    #[test]
    fn generated_live_span_respects_index_ranges_before_and_after_preparation() {
        let mut lib = Library::default();
        let mesh = GpuMesh {
            first_index: 1, index_count: 3, base_vertex: 2, glass_first: 4, glass_count: 3,
            ..Default::default()
        };
        lib.vertices.resize(14, AgentVertex::default());
        lib.vertices[4].tag = 1;
        lib.materials.resize(2, AgentMaterial::default());
        let fit = [0.032, 0.015, 0.023, 1.0];
        lib.materials[1].base = fit;
        lib.materials[1].params[3] = 1.;
        lib.indices = vec![11, 2, 7, 0, 11, 9, 3];
        lib.meshes.push(mesh);
        lib.models.push(GpuModel { class: CLASS_PERSON, ..Default::default() });
        lib.meta.people_models.push(0);
        for _ in 0..2 {
            // The full referenced range matters. Transparent and adjacent
            // draws do not participate in the opaque pose job.
            assert_eq!(lib.live_vertex_count(0, &mesh), 8);
            assert_eq!(lib.generated_lid_fit(&mesh), Some(fit));
            lib.prepare_live_mesh_spans();
        }
        let other = GpuMesh { first_index: 4, ..mesh };
        assert_eq!(lib.live_vertex_count(0, &other), 12);
        assert_eq!(lib.generated_lid_fit(&other), None);
        lib.vertices.truncate(8);
        assert_eq!(lib.live_vertex_count(0, &mesh), 6);
        lib.indices.truncate(2);
        assert_eq!(lib.live_vertex_count(0, &mesh), 0);
        let broken = GpuMesh { first_index: u32::MAX, ..mesh };
        assert_eq!(lib.generated_lid_fit(&broken), None);
        assert_eq!(lib.live_vertex_count(0, &broken), 0);
    }

    /// `--sf-city-bus` as the play look cooks it: this checkout holds the new bus's files, and the
    /// library draws all three levels of it. In another checkout's folder (`EO_REPO_ROOT`) the
    /// body is left out with one line in the log, which is how a whole capture missed it.
    #[test]
    fn bus_livery_body_loads_from_its_own_files() {
        let root = eo_data::DataPaths::discover().expect("repo root").repo_root;
        let opts = CookOptions {
            gltf_materials: true,
            gltf_transmission: true,
            far_body: true,
            car_materials: true,
            car_panels: true,
            vehicle_materials: Some(Default::default()),
            fleet_v4: true,
            sf_city_bus: true,
            ..Default::default()
        };
        let mut lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).expect("the library with the new bus");
        let said: Vec<_> = lib.meta.missing.iter().filter(|m| m.contains("city-bus") || m.contains("cityBus")).collect();
        assert!(said.is_empty(), "{said:?}");
        let bus = lib.model("cityBus").expect("the new bus is in the library") as usize;
        let tris: Vec<u32> = lib.models[bus].meshes.iter().map(|&slot| lib.triangles(slot)).collect();
        assert!(tris[0] > 140_000 && tris[1] < tris[0] / 5 && tris[2] < tris[1] / 3 && tris[2] > 1_000, "{tris:?}");
        // the tint begins between the driver's window and the first passenger window (z 4.85 and 4.53 m),
        // and the windscreen stands well ahead of it
        let rules = crate::automotive::glass::FrameRules::from_records().unwrap();
        let [split, top, _, ahead] = crate::automotive::glass::frame(&lib.models[bus], &lib.meshes, &lib.indices, &lib.vertices, &lib.materials, rules);
        assert!(split > 4.55 && split < 4.83 && top > rules.bus_top && ahead > split + 0.4, "{split} {top} {ahead}");
        assert_eq!(crate::bus_livery::install(&mut lib), 1, "and carries the paint schemes");
        assert!(crate::bus_livery::first_row(&lib.models[bus]).is_some());
    }

    /// `--sf-patrol-sedan` as the play look cooks it: all three of its files pass registration
    /// with their treads, masks and cages, and the fleet's patrol sedan is left as it was without.
    #[test]
    fn sf_patrol_sedan_draws_all_three_levels() {
        let root = eo_data::DataPaths::discover().expect("repo root").repo_root;
        let opts = CookOptions {
            gltf_materials: true,
            far_body: true,
            car_materials: true,
            car_panels: true,
            car_damage: true,
            vehicle_materials: Some(Default::default()),
            fleet_v4: true,
            sf_patrol_sedan: true,
            ..Default::default()
        };
        let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).expect("the library with the new patrol sedan");
        let said: Vec<_> = lib.meta.missing.iter().filter(|m| m.contains("patrol-sedan") || m.contains("patrolSedan")).collect();
        assert!(said.is_empty(), "{said:?}");
        let car = lib.model("patrolSedan").expect("the new patrol sedan is in the library") as usize;
        let tris: Vec<u32> = lib.models[car].meshes.iter().map(|&slot| lib.triangles(slot)).collect();
        assert!(tris[0] > 100_000 && tris[1] < tris[0] / 5 && tris[2] < tris[1] / 2 && tris[2] > 1_000, "{tris:?}");
        assert!(lib.meta.vehicle_masks.contains_key("patrolSedan"));
    }

    #[test]
    fn vehicle_chassis_bounds_excludes_side_mirror_overhang_on_fleet_v4() {
        let root = eo_data::DataPaths::discover().expect("repo root").repo_root;
        let lib = Library::load_opts(
            &root,
            None,
            &PeopleSource::Off,
            CookOptions { fleet_v4: true, ..Default::default() },
        )
        .expect("load fleet-v4 library");

        let raw_bounds = |model: u32| -> (glam::Vec3, glam::Vec3) {
            let m = &lib.models[model as usize];
            let mesh = &lib.meshes[m.meshes[0] as usize];
            let base = mesh.base_vertex as usize;
            let (mut lo, mut hi) = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
            for (first, count) in [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)] {
                for &i in &lib.indices[first as usize..first as usize + count as usize] {
                    let p = glam::Vec3::from_array(lib.vertices[base + i as usize].pos);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
            }
            (lo, hi)
        };

        for (name, min_w, max_w, min_trim) in [
            ("sedan", 1.82_f32, 1.93_f32, 0.25_f32),
            ("compactSuv", 1.82, 1.93, 0.25),
            ("deliveryVan", 2.00, 2.12, 0.40),
            ("cityBus", 2.54, 2.66, 0.40),
        ] {
            let model = lib.model(name).unwrap_or_else(|| panic!("missing model {name}"));
            let (raw_lo, raw_hi) = raw_bounds(model);
            let raw_w = raw_hi.x - raw_lo.x;
            let (lo, hi) = lib.vehicle_chassis_bounds(model).expect("chassis bounds");
            let trimmed_w = hi.x - lo.x;
            assert!(
                (min_w..=max_w).contains(&trimmed_w),
                "{name}: trimmed width {trimmed_w:.3} m outside [{min_w}, {max_w}] (raw {raw_w:.3} m)"
            );
            assert!(
                raw_w - trimmed_w >= min_trim,
                "{name}: expected at least {min_trim:.2} m mirror trim, raw {raw_w:.3} -> {trimmed_w:.3}"
            );
            assert!((lo.z - raw_lo.z).abs() < 1e-4 && (hi.z - raw_hi.z).abs() < 1e-4, "{name}: bumper z changed");
            assert!((hi.y - raw_hi.y).abs() < 1e-4, "{name}: roof y changed");
            let geom = lib.vehicle_chassis_geometry(model, 1.0).expect("chassis geometry");
            assert!(geom.valid(), "{name}: chassis geometry invalid");
        }
    }

    #[test]
    fn advanced_pbr_vehicle_map_uv_and_texture_identity_survive_both_caches() {
        use eo_assets::material_extensions::{ExtensionRow, MapKind};
        use serde_json::json;

        // A plate has its own projected UVs. Its specular tint uses a separate
        // signed, tiled UV0, with all scalar glTF factors left at defaults.
        let mut bin = Vec::new();
        for f in [0.0_f32, 0., 0., 1., 0., 0., 0., 1., 0., -1.25, 2.5, 0., 2.5, -1.25, 3.] {
            bin.extend(f.to_le_bytes());
        }
        let start = bin.len();
        let tint = [17, 34, 51, 68];
        {
            let mut png = png::Encoder::new(&mut bin, 1, 1);
            png.set_color(png::ColorType::Rgba);
            png.set_depth(png::BitDepth::Eight);
            png.write_header().unwrap().write_image_data(&tint).unwrap();
        }
        let doc = json!({
            "asset":{"version":"2.0"}, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[{"buffer":0,"byteLength":start},{"buffer":0,"byteOffset":start,"byteLength":bin.len()-start}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                {"bufferView":0,"byteOffset":36,"componentType":5126,"count":3,"type":"VEC2"}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0}]}],
            "images":[{"bufferView":1,"mimeType":"image/png"}], "textures":[{"source":0}],
            "extensionsUsed":["KHR_materials_specular","KHR_texture_transform"],
            "materials":[{"name":"VehiclePlate","extensions":{"KHR_materials_specular":{
                "specularColorTexture":{"index":0,"extensions":{"KHR_texture_transform":{"offset":[0.5,0.25]}}}
            }}}]
        });
        let bytes = gltf::binary::Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc).unwrap().into(),
            bin: Some(bin.clone().into()),
        }.to_vec().unwrap();
        let lamps = LampColours { head: [1.; 3], tail: [1.; 3], brake: [1.; 3], reverse: [1.; 3], indicator: [1.; 3] };
        let mut body = crate::vehicles::cook_body_with(&bytes, &lamps, true).unwrap();
        let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
        b.body(&body);
        b.body(&body);
        body.extension_maps[0][0].offset[0] = 0.75;
        b.body(&body);
        let other = [200, 120, 80, 255];
        body.extension_maps[0][0].rgba = other.into();
        b.body(&body);

        let file = std::env::temp_dir().join(format!("eo-mapped-agent-{}.eoal", std::process::id()));
        for human_dna in [false, true] {
            let lib = if human_dna {
                write_hum1_cache(&file, &b.lib).unwrap();
                read_hum1_cache(&file).unwrap()
            } else {
                write_cache(&file, &b.lib).unwrap();
                read_cache(&file).unwrap()
            };
            std::fs::remove_file(&file).unwrap();
            assert_eq!(lib.gltf_maps.images.len(), 2);
            let ids = lib.vertices.chunks_exact(3).map(|triangle| {
                let v = triangle[0];
                assert_eq!([f32::from_le_bytes(v.joints), f32::from_le_bytes(v.weights)], [-1.25, 2.5]);
                assert_eq!(triangle[1].uv, [65535, 0]);
                (v.tag & 65535) as usize
            }).collect::<Vec<_>>();
            assert_eq!(ids.len(), 4);
            assert_eq!(ids[0], ids[1]);
            assert_ne!(ids[1], ids[2]);
            assert_ne!(ids[2], ids[3]);
            for (id, u, rgba) in [(ids[0], 0.5, tint), (ids[2], 0.75, tint), (ids[3], 0.75, other)] {
                let first = (-lib.materials[id].emissive[3]) as usize - 1;
                assert_eq!(-1 - lib.materials[first + 1].layer, 1);
                let slot: ExtensionRow = bytemuck::cast(lib.materials[first + 2]);
                assert_eq!(slot.b, [u, 0.25, 1., MapKind::SpecularColor as u32 as f32]);
                let image = &lib.gltf_maps.images[slot.c[0] as usize];
                assert!(image.srgb);
                assert_eq!(&*image.rgba, &rgba);
            }
        }

        // The same tint beside a catalogue GLB, with specular strength on
        // signed UV1. A changed file must invalidate both types of cache.
        let root = std::env::temp_dir().join(format!("eo-fleet-map-{}", std::process::id()));
        let directory = root.join("public/fleet");
        std::fs::create_dir_all(&directory).unwrap();
        let png = bin.split_off(start);
        let image = directory.join("tint.png");
        std::fs::write(&image, &png).unwrap();
        for f in [3.5_f32, -2., 4., -2., 3.5, -1.] { bin.extend(f.to_le_bytes()); }
        let mut doc = doc;
        doc["buffers"][0]["byteLength"] = json!(bin.len());
        doc["bufferViews"] = json!([{"buffer":0,"byteLength":bin.len()}]);
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView":0,"byteOffset":start,"componentType":5126,"count":3,"type":"VEC2"
        }));
        doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = json!(2);
        doc["images"][0] = json!({"uri":"tint.png","mimeType":"image/png","extras":{"sha256":eo_assets::glb::sha256_hex(&png)}});
        let specular = &mut doc["materials"][0]["extensions"]["KHR_materials_specular"];
        specular["specularTexture"] = json!({"index":0,"texCoord":1});
        specular["specularFactor"] = json!(0.5);
        let external = gltf::binary::Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc).unwrap().into(),
            bin: Some(bin.into()),
        }.to_vec().unwrap();
        assert!(crate::vehicles::cook_body_with(&external, &lamps, true).is_err());
        std::fs::write(directory.join("plate.glb"), &external).unwrap();
        let mut js = AgentsJs::load().unwrap();
        let (_, mut plate) = js.vehicles.pop_first().unwrap();
        plate.lods = vec![crate::catalog::Lod {
            url: "/fleet/plate.glb".into(), sha256: eo_assets::glb::sha256_hex(&external), bytes: external.len() as u64,
        }];
        js.vehicles = BTreeMap::from([("plate".into(), plate)]);
        let opts = CookOptions { gltf_materials: true, car_materials: true, ..Default::default() };
        let fleet = |options| cook_opts(&root, &js, &PeopleSource::Off, &MotionRoots::default(), options).unwrap();
        let mapped = fleet(opts);
        assert!(mapped.meta.missing.is_empty(), "{:?}", mapped.meta.missing);
        assert_eq!(mapped.meta.vehicle_images.len(), 1);
        for human_dna in [false, true] {
            let lib = if human_dna {
                write_hum1_cache(&file, &mapped).unwrap();
                read_hum1_cache(&file).unwrap()
            } else {
                write_cache(&file, &mapped).unwrap();
                read_cache(&file).unwrap()
            };
            std::fs::remove_file(&file).unwrap();
            let v = lib.vertices[0];
            let uv = |packed| bytemuck::cast::<[u8; 4], [u16; 2]>(packed).map(crate::morphs::f16_to_f32);
            assert_ne!(v.tag & (1 << 31), 0);
            assert_eq!(uv(v.joints), [-1.25, 2.5]);
            assert_eq!(uv(v.weights), [3.5, -2.]);
            assert_eq!(lib.vertices[1].uv, [65535, 0]);
            lib.meta.verify_vehicle_images(&root, &js).unwrap();
            std::fs::write(&image, b"changed").unwrap();
            assert!(lib.meta.verify_vehicle_images(&root, &js).is_err());
            std::fs::write(&image, &png).unwrap();
        }
        std::fs::remove_file(&image).unwrap();
        assert!(fleet(opts).meta.retry_vehicle_maps);
        for gltf_materials in [false, true] {
            let lib = fleet(CookOptions { gltf_materials, gltf_factors_only: gltf_materials, ..opts });
            assert!(lib.meta.missing.is_empty() && lib.gltf_maps.images.is_empty());
            let v = lib.vertices[0];
            assert_eq!((v.tag >> 31, v.joints, v.weights), (0, [0; 4], [0; 4]));
            assert_eq!(lib.materials[(v.tag & 65535) as usize].emissive[3] < 0., gltf_materials);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn advanced_pbr_fleet_glass_and_anisotropy_reach_the_library() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../public/assets/vehicles/fleet-v4/compactHatch-lod0.glb");
        let lamps = LampColours { head: [1.; 3], tail: [1.; 3], brake: [1.; 3], reverse: [1.; 3], indicator: [1.; 3] };
        let body = crate::vehicles::cook_body_opts(&std::fs::read(path).unwrap(), &lamps, true, true).unwrap();
        let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
        b.body(&body);
        let n = b.lib.materials.len();
        b.body(&body);
        assert_eq!(n, b.lib.materials.len());
        let mut glass = false;
        let mut brushed = false;
        for v in &b.lib.vertices {
            let parent = b.lib.materials[(v.tag & 65535) as usize];
            if parent.emissive[3] >= 0. { continue; }
            let i = (-parent.emissive[3]) as usize - 1;
            let finish = b.lib.materials[i];
            let optics = b.lib.materials[i + 1];
            glass |= parent.flags & crate::F_GLASS != 0 && (optics.emissive[0] - 1.52).abs() < 1e-5
                && (finish.emissive[1] - 0.01).abs() < 1e-5;
            brushed |= finish.emissive[2] > 0.;
        }
        assert!(glass && brushed);
    }

    #[test]
    fn vehicle_chassis_bounds_preserves_box_fallback_width() {
        let mut b = Builder { lib: Library::default(), mat_ids: HashMap::new() };
        let body = crate::vehicles::box_body([-0.92, 0.0, -2.4], [0.92, 1.45, 2.4]);
        let mesh = b.body(&body);
        b.lib.models.push(GpuModel {
            meshes: [mesh; LODS],
            class: CLASS_VEHICLE,
            ..Default::default()
        });
        let (lo, hi) = b.lib.vehicle_chassis_bounds(0).expect("box bounds");
        let expected_x = 0.92 * 0.98;
        assert!((hi.x - expected_x).abs() < 1e-4 && (lo.x + expected_x).abs() < 1e-4, "lo={lo:?} hi={hi:?}");
        assert!((lo.z + 2.4).abs() < 1e-4 && (hi.z - 2.4).abs() < 1e-4);
    }

    #[test]
    fn hum1_cache_key_invalidates_on_npc_hero_gait_and_preserves_off_key() {
        let base_opts = CookOptions { human_dna: true, ..Default::default() };
        let k_off_a = hum1_cache_key("base", "manifest", base_opts);
        let k_off_b = hum1_cache_key("base", "manifest", CookOptions { human_dna: true, npc_hero_gait: false, ..Default::default() });
        assert_eq!(k_off_a, k_off_b, "off key must stay bit-identical");

        let k_on = hum1_cache_key("base", "manifest", CookOptions { human_dna: true, npc_hero_gait: true, ..Default::default() });
        assert_ne!(k_off_a, k_on, "enabling --npc-hero-gait must bust stale .hum1 cache");
    }

    /// (the live A/B's second set) A vehicle file read from elsewhere is cooked in its place, the
    /// other bodies as before; a path no vehicle reads is refused.
    #[test]
    fn a_replaced_vehicle_file_is_cooked_in_its_place() {
        let root = eo_data::DataPaths::discover().expect("repo root").repo_root;
        let mut js = AgentsJs::load().unwrap();
        js.vehicles.retain(|id, _| id == "sedan");
        let rel = format!("public{}", js.vehicles["sedan"].lods[0].url);
        let Ok(bytes) = std::fs::read(root.join(&rel)) else {
            eprintln!("SKIP: no {rel} in this checkout");
            return;
        };
        // its trim lime green
        let glb = gltf::binary::Glb::from_slice(&bytes).unwrap();
        let mut doc: serde_json::Value = serde_json::from_slice(&glb.json).unwrap();
        for m in doc["materials"].as_array_mut().unwrap() {
            if m["name"] == "VehicleTrimBlack" {
                m["pbrMetallicRoughness"]["baseColorFactor"] = serde_json::json!([0.15, 0.85, 0.05, 1.0]);
            }
        }
        let edited = gltf::binary::Glb { header: glb.header, json: serde_json::to_vec(&doc).unwrap().into(), bin: glb.bin.clone() }.to_vec().unwrap();
        let file = std::env::temp_dir().join(format!("eo-replaced-sedan-{}.glb", std::process::id()));
        std::fs::write(&file, &edited).unwrap();
        let opts = CookOptions { gltf_materials: true, ..Default::default() };
        let cook = |replaced: &BTreeMap<String, PathBuf>| cook_replacing(&root, &js, &PeopleSource::Off, &MotionRoots::default(), opts, replaced);
        let own = cook(&BTreeMap::new()).unwrap();
        let replaced = cook(&BTreeMap::from([(rel.clone(), file.clone())])).unwrap();
        let wrong = cook(&BTreeMap::from([("public/assets/vehicles/none.glb".to_string(), file.clone())]));
        std::fs::remove_file(&file).unwrap();
        assert_eq!(own.meta.model_names, replaced.meta.model_names);
        assert_eq!(own.vertices.len(), replaced.vertices.len());
        let green = |l: &Library| l.materials.iter().filter(|m| m.base[1] > 0.8 && m.base[0] < 0.2).count();
        assert_eq!(green(&own), 0);
        assert!(green(&replaced) > 0, "the replaced file's trim is not in the cooked library");
        assert!(format!("{:#}", wrong.err().unwrap()).contains("not a vehicle file"));
    }

    /// (CM8) The cache key changes when a body's masks are fetched, and comes back when they go.
    #[test]
    fn cache_key_follows_the_vehicle_masks() {
        if std::env::var_os(eo_data::external::VEHICLE_MASKS.env).is_some_and(|v| !v.is_empty()) {
            eprintln!("{} is set; skipped", eo_data::external::VEHICLE_MASKS.env);
            return;
        }
        let js = AgentsJs::load_fleet(true).unwrap();
        let opts = CookOptions { fleet_v4: true, ..Default::default() };
        let repo = std::env::temp_dir().join(format!("eo-agents-cm8-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(&repo).unwrap();
        let key = || cache_key(&repo, &js, &PeopleSource::Off, &crate::motion::MotionRoots::default(), opts);
        let none = key();
        let masks = crate::automotive::masks::Masks::compiled().unwrap();
        let file = masks.files("/assets/vehicles/fleet-v4/sedan-lod0.glb")[0];
        let at = file.at(&repo.join("external/vehicle-masks")).unwrap();
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(&at, b"fetched").unwrap();
        let some = key();
        std::fs::remove_file(&at).unwrap();
        let gone = key();
        std::fs::remove_dir_all(&repo).ok();
        assert_ne!(none, some, "fetching masks must cook again");
        assert_eq!(none, gone, "the key without masks is stable");
    }

    /// (CM11) The cache key changes when a body's cages are fetched, and comes back when they go.
    #[test]
    fn cache_key_follows_the_vehicle_cages() {
        if std::env::var_os(eo_data::external::VEHICLE_CAGES.env).is_some_and(|v| !v.is_empty()) {
            eprintln!("{} is set; skipped", eo_data::external::VEHICLE_CAGES.env);
            return;
        }
        let js = AgentsJs::load_fleet(true).unwrap();
        let opts = CookOptions { fleet_v4: true, ..Default::default() };
        let repo = std::env::temp_dir().join(format!("eo-agents-cm11-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(&repo).unwrap();
        let key = || cache_key(&repo, &js, &PeopleSource::Off, &crate::motion::MotionRoots::default(), opts);
        let none = key();
        let cages = crate::automotive::cages::Cages::compiled().unwrap();
        let file = cages.files("/assets/vehicles/fleet-v4/sedan-lod0.glb")[2];
        let at = file.at(&repo.join("external/vehicle-cages")).unwrap();
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(&at, b"fetched").unwrap();
        let some = key();
        std::fs::remove_file(&at).unwrap();
        let gone = key();
        std::fs::remove_dir_all(&repo).ok();
        assert_ne!(none, some, "fetching cages must cook again");
        assert_eq!(none, gone, "the key without cages is stable");
    }

    /// (CM7) The cache key changes when a type's tread maps are fetched, and comes back when they go.
    #[test]
    fn cache_key_follows_the_tread_maps() {
        if std::env::var_os(eo_data::external::VEHICLE_TREADS.env).is_some_and(|v| !v.is_empty()) {
            eprintln!("{} is set; skipped", eo_data::external::VEHICLE_TREADS.env);
            return;
        }
        let js = AgentsJs::load_fleet(true).unwrap();
        let opts = CookOptions { fleet_v4: true, ..Default::default() };
        let repo = std::env::temp_dir().join(format!("eo-agents-cm7-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        std::fs::create_dir_all(&repo).unwrap();
        let key = || cache_key(&repo, &js, &PeopleSource::Off, &crate::motion::MotionRoots::default(), opts);
        let none = key();
        let treads = crate::automotive::treads::Treads::compiled().unwrap();
        let at = treads.types["passenger"].tread.normal.at(&repo.join("external/vehicle-treads")).unwrap();
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(&at, b"fetched").unwrap();
        let some = key();
        std::fs::remove_file(&at).unwrap();
        let gone = key();
        std::fs::remove_dir_all(&repo).ok();
        assert_ne!(none, some, "fetching tread maps must cook again");
        assert_eq!(none, gone, "the key without tread maps is stable");
    }
}
