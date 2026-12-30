//! Moving things on screen, without the GPU: the JS game's traffic bodies and
//! the Rocketbox people cooked into one mesh library, the people's motion
//! baked into joint matrices, and the per-frame instance records the renderer
//! (`eo-render/src/agents.rs`) culls, LOD-selects and draws on the GPU.
//!
//! Sources:
//!   * vehicles: `src/vehicles/hero-vehicle-manifest.js` (the hash-locked LOD
//!     GLBs), `src/vehicles/vehicle-catalogue.js` (`TRAFFIC_KIND_MAP`,
//!     `PAINT_SETS`, `RIM_FINISHES`), `src/render/passes/vehicle-hero-overlay.js`
//!     (wheel rig `Wheel_XX` / `Wheel_XX_Spin`, lamp channels by material name,
//!     `HERO_LAMP`, the hero tiers' radii and caps), `src/citygen/traffic.js`
//!     (`spawnCar`'s keyed catalogue pick);
//!   * people: verified local MetaHuman assemblies sharing one animation palette.
//!
//! The numbers the JS computes are exported by the earlier browser version's exporter
//! into `data/agents-js.json`.

pub mod bicycle;
pub mod cabin; // (`--car-body-shape`) where a drawn car's cabin is, for the physics
mod bicycle_pedaling;
pub mod catalog;
pub mod cmu_retarget; // (`--hero-locomotion`) curated 60 fps continuous athletic mocap retargeter & motion-matching database
pub mod corridor_life; // (`--no-corridor-life`) realistic SF street-life calibration, slope/stair gaits, and curated avatar pools
pub mod creatures; // (`--npc-life` dogs, `--pigeons`) animals skinned from clip sets of their own (`CLASS_CREATURE`)
pub mod feed;
pub mod gait;
pub mod hero_locomotion; // (`--hero-locomotion`) 6-layer motion matching, inertialization, stride/orientation warping, world foot-lock & spine inertia
pub mod interp; // (eo-app `--no-agent-interp`) the movers drawn at the display time between the feed's builds
pub mod unique;
pub mod wardrobe;
pub mod humans;
mod portrait_hair;
pub use portrait_hair::PortraitHair;
pub mod library;
pub mod morphs; // (`--npc-hero`) the 67 facial blendshapes (ARKit + visemes) and the facial controller
pub mod locomotion;
pub mod motion;
pub mod npc_gait; // (`--npc-hero-gait`) 4 distinct Vicon NPC walk types + 4 distinct Vicon NPC run types baked into slot 0
pub mod npc_live_motion; // (`--npc-live-motion`) opt-in near-field NPC inertialization, anticipation, respiration, posture layers & foot-lock IK
pub mod occupants;
pub mod packed_glb; // people
pub mod people;
pub mod player_rig; // live 55-joint player stair IK, reach-to-handle/button IK & smooth seated pose
pub mod attached; // a carried thing is drawn only with its person
pub mod alive; // (`--people-alive`) standing people move, and watch trains
pub mod people_variety; // (`--people-variety`) heights, hair, clothes, no twins
pub mod platform_riders; // (`--platform-riders`) riders waiting along an edge
pub mod pose_edit; // the players' emotes, edited at the bake
pub mod swim;
pub mod pose_pool; // (`--npc-hero`) the near-field live pose pool: IK, upper-body layers, car entry and exit, seated drivers
pub mod props; // (`--npc-life`) socketed handheld props (bag, basket, cart, coffee, briefcase, phone, umbrella) and the companion dog
pub mod rail;
pub mod rail_geometry;
pub mod remote; // other players' bodies (online)
pub mod rig; // where a drawn body's head and hands are (name tags, the selfie's phone)
pub mod skeleton;
pub mod automotive;
pub mod bus_livery; // (`--bus-livery`) the city bus's paint schemes and how a bus carries one
pub mod cockpit; // the steering wheel and needles that move before the driver
pub mod wheel_grip; // the seated player's hands on that wheel, posed live
pub mod car_mix; // (`--car-street-mix`) counted colours and uneven dirt
pub mod car_paint; // (CM4, `--car-paint-master`) the layered paint's records and the fleet's colour shares
pub mod car_lamps; // (CM6) the lamps' FMVSS 108 photometry, J578 colours and cover ageing, as records
pub mod walk_doors; // the door leaves of vehicles a person walks into (`--walk-in-vehicles`)
pub mod game_people; // the people the game draws, for tests that pose them
pub mod seat_slide; // the driver's seat drawn up to the wheel, per car
pub mod vehicle_rig; // a car's profile over its model's nodes: points, openings, lamps, the check
pub mod vehicles;

use bytemuck::{Pod, Zeroable};

/// One vertex of the agent library (32 bytes).
///
/// `tag`: bits 0..16 material index (into `Library::materials`), bits 16..24
/// the wheel part (0 none; 1..=4 a spinning part of wheel FL, FR, RL, RR,
/// which also steers on the front axle; 5..=8 a steer-only part of the same
/// wheel, the caliper), 9 the driver's door, bits 24..32 reserved.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct AgentVertex {
    pub pos: [f32; 3],
    pub normal: [i8; 4],
    /// Texture coordinate, unorm16 (atlas space 0..1).
    pub uv: [u16; 2],
    pub joints: [u8; 4],
    pub weights: [u8; 4],
    pub tag: u32,
}
const _: () = assert!(std::mem::size_of::<AgentVertex>() == 32);

pub const WHEEL_NONE: u32 = 0;
pub const PART_DRIVER_DOOR: u32 = 9;
pub const PART_PASSENGER_DOOR: u32 = 10;

/// Explicit character material role packed in `AgentVertex::tag` bits 24..27
/// and `AgentMaterial::flags` bits 27..30 (0 = unspecified/legacy roughness-band).
pub const VERTEX_ROLE_SHIFT: u32 = 24;
pub const VERTEX_ROLE_MASK: u32 = 0xf << VERTEX_ROLE_SHIFT;
pub const M_ROLE_NONE: u32 = 0;
pub const M_ROLE_FACE_SKIN: u32 = 1;
pub const M_ROLE_BODY_SKIN: u32 = 2;
pub const M_ROLE_LIPS: u32 = 3;
pub const M_ROLE_SCLERA: u32 = 4;
pub const M_ROLE_CORNEA_IRIS: u32 = 5;
pub const M_ROLE_HAIR: u32 = 6;
pub const M_ROLE_BROW_LASH: u32 = 7;
pub const M_ROLE_TEETH: u32 = 8;
pub const M_ROLE_CLOTH: u32 = 9;
pub const M_ROLE_GEAR: u32 = 10;

pub fn tag_with_role(material: u32, part: u32, role: u32) -> u32 {
    (material & 0xffff) | ((part & 0xff) << 16) | ((role & 0xf) << VERTEX_ROLE_SHIFT)
}

#[inline]
pub fn vertex_role(tag: u32) -> u32 {
    (tag >> VERTEX_ROLE_SHIFT) & 0xf
}


pub fn tag(material: u32, wheel: u32) -> u32 {
    (material & 0xffff) | ((wheel & 0xff) << 16)
}

/// One drawable mesh (an LOD of a body or a character tier): an opaque index
/// range and a transparent one, both relative to `base_vertex`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuMesh {
    pub first_index: u32,
    pub index_count: u32,
    pub glass_first: u32,
    pub glass_count: u32,
    pub base_vertex: i32,
    /// Character palette metadata or the body-space door axis as float bits.
    pub pad: [u32; 3],
}

pub const NO_MESH: u32 = u32::MAX;
pub const CLASS_VEHICLE: u32 = 0;
pub const CLASS_PERSON: u32 = 1;
/// An animal (`creatures`): skinned from a clip set of its own, culled in tiers
/// of its own (eo-render `Tiers::cre_radius`), never lit or shaded as a car or
/// a person. Its model's `wheel[0]` holds each slot's frames and `wheel[1]`
/// where each slot starts in its bake (whole numbers as f32), `wheel_radius`
/// is 0; the instance's `steer` is its walk weight 0..1 (not its speed).
pub const CLASS_CREATURE: u32 = 2;
/// A creature model's `pad[3]` bit: an unskinned part stretched along its
/// local z by the instance's `steer` (metres for a unit-long part) and
/// thickened by its `scale` (a leash's segment).
pub const CREATURE_STRETCH: u32 = 1;
/// LOD slots per model. Vehicles: GLB LOD0, LOD1, LOD2, box. People: hero,
/// near, mid, far tier. Creatures: their LOD0..LOD3.
pub const LODS: usize = 4;

/// One model: a vehicle body, a person or a creature (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuModel {
    pub meshes: [u32; LODS],
    /// Vehicles: wheel pivots FL, FR, RL, RR in the body frame (xyz).
    /// Generated people (`--shared-skeleton`): `wheel[0].xyz` is the head's
    /// move from the generated rest frame onto the crowd skeleton (zero
    /// otherwise), which the generated shader takes off its rest positions.
    pub wheel: [[f32; 4]; 4],
    /// Bounding sphere in the body frame.
    pub center: [f32; 3],
    pub radius: f32,
    pub class: u32,
    /// People: first joint matrix of this skeleton's bake (in matrices).
    pub skeleton: u32,
    pub joints: u32,
    pub wheel_radius: f32,
    /// Driver-door hinge position in body space and signed maximum angle.
    pub driver_door: [f32; 4],
    /// Vehicles (`--car-materials` / `--car-contact`): occluder boxes; people
    /// (`--people-contact` / `--people-capsules`): contact anchor range.
    pub pad: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<GpuModel>() == 144);

/// A model that rolls has wheels at least this big, metres.
pub const LAMP_WHEEL_LEAST_M: f32 = 0.05;

impl GpuModel {
    /// Whether this model carries vehicle lamps (headlamps, tail lamps, signals) that light what is
    /// round it: a road vehicle on its wheels, or a rail car. `CLASS_VEHICLE` alone does not say so:
    /// it is every rigid body the agents draw, so also what people hold (phones, bags, cups,
    /// umbrellas), the contact patches under them, leads, bicycles, and the rail's track and
    /// stations. Every reader that hands out lamps asks this (the shaders their copy of it:
    /// sky_lights.wgsl `lt_carries_lamps`, light_shadow.wgsl `ls_carries_lamps`).
    pub fn carries_lamps(&self) -> bool {
        self.is_road_vehicle() || (self.class == CLASS_VEHICLE && rail::is_rolling_stock(self))
    }

    /// A car, van, bus or truck: of the rigid bodies, the one that rolls on its own wheels.
    pub fn is_road_vehicle(&self) -> bool {
        self.class == CLASS_VEHICLE && self.skeleton != rail::RAIL && self.wheel_radius > LAMP_WHEEL_LEAST_M
    }
}

/// One agent instance as the GPU reads it (64 bytes), world space.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuAgent {
    pub pos: [f32; 3],
    pub model: u32,
    /// Orientation quaternion (x, y, z, w).
    pub rot: [f32; 4],
    /// Paint on vehicles. Generated people carry the inverted outfit code in the
    /// low 24 bits. The high byte remains available for the pedestrian fade.
    pub color: u32,
    /// `eo_sim::output::FLAG_*` in the low 16 bits; `AGENT_*` above.
    pub flags: u32,
    /// Vehicles: wheel spin angle, radians. People: walk cycle phase 0..1
    /// (0 = left heel strike); with walk styles, the place in
    /// the walk slot's frames 0..1 (`motion::MotionMeta::walk_anim`).
    pub anim: f32,
    /// Vehicles: front wheel steer angle, radians.
    pub steer: f32,
    pub speed: f32,
    pub scale: f32,
    /// Vehicles: driver-door opening fraction. People: phase 0..1 of the standing clip; with
    /// standing loops, the place in the slot's frames (`MotionMeta::clip_phase`).
    pub clip_phase: f32,
    /// People: the standing clip (`CLIP_*`).
    pub clip: u32,
}
const _: () = assert!(std::mem::size_of::<GpuAgent>() == 64);

/// Emergency lightbar strobe alternation phase (~5 Hz, CPU clock). Lives in bit 8
/// after `Feeder` strips `eo_sim::output::FLAG_LEVEL_MASK | FLAG_SURFACE_Y`.
pub const AGENT_STROBE_PHASE: u32 = 1 << 8;
/// Emergency lightbar palette kind in bits 9..10 (0=police red/blue, 1=ambulance red/white,
/// 2=tow amber, 3=fire red/amber).
pub const AGENT_STROBE_KIND_SHIFT: u32 = 9;
pub const AGENT_STROBE_KIND_MASK: u32 = 0x3 << AGENT_STROBE_KIND_SHIFT;
/// Incident smoke cue (gated by `--traffic-incidents` and `--no-injury-fx`).
pub const AGENT_INCIDENT_SMOKE: u32 = 1 << 11;
/// Incident debris cue (gated by `--traffic-incidents` and `--no-injury-fx`).
pub const AGENT_INCIDENT_DEBRIS: u32 = 1 << 12;

/// (`--npc-hero`) A person the hero renderer draws this frame: the crowd's cull
/// leaves it out of the camera view and the first cascade (eo-render
/// agents_cull.wgsl `AG_HERO_CLAIMED`, compiled in only with the hero), set by
/// `AgentsGpu::upload_with_heroes` on the uploaded copy alone. Every bit of
/// `GpuAgent::flags` has a use already; this one is the simulation's
/// `FLAG_HORN`, which only a car carries and no shader reads, and the cull
/// reads the claim on a person only.
pub const AGENT_HERO_CLAIMED: u32 = 1 << 15;
const _: () = assert!(AGENT_HERO_CLAIMED == eo_sim::output::FLAG_HORN as u32);
const _: () = assert!(AGENT_HERO_CLAIMED & (eo_sim::output::FLAG_PARTY | eo_sim::output::FLAG_PARTY_SLOT_MASK | eo_sim::output::FLAG_CROSSING | eo_sim::output::FLAG_KERB_WAIT) as u32 == 0);

/// The player (or the player's car): drawn whatever its distance (no cap demotion).
pub const AGENT_PLAYER: u32 = 1 << 16;
/// (`--all-drivers`) On a person in a car (`occupants::CABIN_CLIP`) only: drawn as far as cars keep
/// their near bodies, not just 32 m. On the player's own driver (clip 3) it says that they sit in a
/// car, for the cabin's light. (On a vehicle this bit is its cornering lamp.)
pub const AGENT_CABIN_WIDE: u32 = 1 << 7;
/// A car nobody sits in (`eo_sim::output` `FLAG_PARKED` with `FLAG_STOPPED`): all its lamps, dials
/// and screens are dark, however near it is and whatever its body does (a parked car near the
/// player is a physical one, whose speed is never quite 0).
pub const CAR_EMPTY: u32 = (eo_sim::output::FLAG_PARKED | eo_sim::output::FLAG_STOPPED) as u32;
/// Turn signal lamps lit this frame (the blink is decided on the CPU clock).
pub const AGENT_BLINK_ON: u32 = 1 << 17;
/// In a tunnel's bore (`--structures --tunnels`; the feed's `bore_at` for a
/// car on a lane under grade): the renderer lights it as the bore's surfaces
/// are lit (eo-render agents_draw.wgsl, structures.wgsl `sx_bore_light_at`),
/// not by the sun and sky. Never set without bores.
pub const AGENT_IN_BORE: u32 = 1 << 18;
/// A corridor vehicle or walker (eo-sim `corridor`): the box rung is drawn
/// past the near tiers out to the corridor's far distance (eo-render
/// agents_types.wgsl `AG_CORRIDOR`).
pub const AGENT_CORRIDOR: u32 = 1 << 19;
/// With `AGENT_IN_BORE`, the flags' bits from here up carry how far in the
/// agent stands from the bore's nearer portal, in `1 / BORE_DEPTH_QUANT` m
/// steps (saturating at the field's top: deep inside, or no portal). The
/// field sits above `AGENT_CORRIDOR`: twelve bits at four steps a metre reach
/// 1023 m, past the middle of the city's longest bore.
pub const BORE_DEPTH_SHIFT: u32 = 20;
pub const BORE_DEPTH_QUANT: f64 = 4.0;
pub const BORE_DEPTH_MAX_Q: u32 = (1 << (32 - BORE_DEPTH_SHIFT)) - 1;
const _: () = assert!(AGENT_CORRIDOR & (AGENT_PLAYER | AGENT_BLINK_ON | AGENT_IN_BORE | (BORE_DEPTH_MAX_Q << BORE_DEPTH_SHIFT)) == 0);
const _: () = assert!(
    (AGENT_STROBE_PHASE | AGENT_STROBE_KIND_MASK | AGENT_INCIDENT_SMOKE | AGENT_INCIDENT_DEBRIS)
        & (AGENT_PLAYER | AGENT_BLINK_ON | AGENT_IN_BORE | AGENT_CORRIDOR | (BORE_DEPTH_MAX_Q << BORE_DEPTH_SHIFT))
        == 0
);
const _: () = assert!(
    (AGENT_STROBE_PHASE | AGENT_STROBE_KIND_MASK | AGENT_INCIDENT_SMOKE | AGENT_INCIDENT_DEBRIS)
        == (eo_sim::output::FLAG_LEVEL_MASK | eo_sim::output::FLAG_SURFACE_Y) as u32
);

/// The flag bits of an agent in a bore `depth` m in from its nearer portal
/// (`f64::INFINITY` with no portal).
pub fn bore_flags(depth: f64) -> u32 {
    let q = if depth.is_finite() { (depth.max(0.0) * BORE_DEPTH_QUANT).round().min(BORE_DEPTH_MAX_Q as f64) as u32 } else { BORE_DEPTH_MAX_Q };
    AGENT_IN_BORE | (q << BORE_DEPTH_SHIFT)
}

/// The depth in from the portal that `flags` carry (None: not in a bore).
pub fn bore_depth_of_flags(flags: u32) -> Option<f64> {
    (flags & AGENT_IN_BORE != 0).then(|| (flags >> BORE_DEPTH_SHIFT) as f64 / BORE_DEPTH_QUANT)
}

/// Clip slots of the bake (the walk is slot 0; the others are standing clips).
pub const CLIP_WALK: u32 = 0;
pub const CLIP_IDLE: u32 = 1;
pub const CLIP_TALK: u32 = 2;
pub const CLIP_PHONE: u32 = 3;
pub const CLIPS: usize = 4;

/// Material, the same 64-byte layout as `Material` in eo-render's draw.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct AgentMaterial {
    pub base: [f32; 4],
    pub emissive: [f32; 4],
    /// roughness, metalness, normal strength, unused
    pub params: [f32; 4],
    pub layer: i32,
    pub flags: u32,
    pub rough_flatten: f32,
    pub thin_absorption: f32,
}

/// draw.wgsl's flags this library uses.
pub const F_BLEND: u32 = 4;
pub const F_GLASS: u32 = 8;
pub const F_THIN_GLASS: u32 = 16;
/// Agent flags (above draw.wgsl's own bits).
pub const M_PAINT: u32 = 1 << 8;
pub const M_TAIL: u32 = 1 << 9;
pub const M_BRAKE: u32 = 1 << 10;
pub const M_INDICATOR: u32 = 1 << 11;
pub const M_HEAD: u32 = 1 << 12;
pub const M_DRL: u32 = 1 << 13;
pub const M_REVERSE: u32 = 1 << 14;
/// Textured from the person's atlas (layer = person), alpha-tested at 0.5.
pub const M_ATLAS: u32 = 1 << 15;
/// Opaque UV0 map with height in ORM alpha. Its otherwise unused thin
/// absorption carries the authored depth in metres.
pub const M_HEIGHT: u32 = 1 << 31;
/// The rim finish multiplies this material (VehicleAlloy).
pub const M_RIM: u32 = 1 << 16;
/// A bus's window frame (`VehicleBrushed | window frame`): some of its paint schemes
/// (`bus_livery`) paint it. Nothing else reads the bit.
pub const M_WINDOW_FRAME: u32 = 1 << 17;
/// A seeded resident's authored cloth may use the walker's outfit code.
pub const M_RESIDENT_DYE: u32 = 1 << 18;
/// A reflex reflector in a lamp's slot (vehicles.rs `reflex_flag`). Bit 18 is the residents'
/// dyed cloth (`M_RESIDENT_DYE`), bit 19 a house material's in look_light.wgsl.
pub const M_REFLEX: u32 = 1 << 7;
/// A ground-contact patch (`rig::contact_body`): the glass pass darkens the
/// ground under it by the share of its light one box of a body takes away
/// (eo-render `agents_draw.wgsl` `ag_contact`). Above `vehicles::M_ROLE_MASK` (bits 20..23).
pub const M_CONTACT: u32 = 1 << 24;
/// Person material has a dedicated 1K/2K HD head & hair layer in `Library::hd_heads`.
pub const M_HERO_HEAD: u32 = 1 << 25;
/// Explicit character material role (`M_ROLE_*`) stored in `AgentMaterial::flags` bits 27..30.
pub const M_PERSON_ROLE_SHIFT: u32 = 27;
pub const M_PERSON_ROLE_MASK: u32 = 0xf << M_PERSON_ROLE_SHIFT;

// ------------------------------------------------------------------ Hero GPU contract

/// Maximum simultaneous near-field live-posed hero NPCs.
pub const HERO_MAX_SLOTS: usize = 64;
/// Core facial blendshapes: 15 speech visemes (`AA_VI_*`) + 52 ARKit shapes (`AK_*`).
pub const HERO_MORPH_COUNT: usize = 67;
/// Padded morph weight stride per hero slot (17 x vec4<f32> = 68 floats, 16-byte aligned).
pub const HERO_MORPH_WEIGHTS: usize = 68;
/// Joint stride per live-pose slot in `HeroFrameOutput::live_bones` (384 vec4<f32> = 6144 B/slot).
pub const HERO_MAX_JOINTS: usize = 128;

/// `HeroVertexExtra::attrs[3]` bit flags above the low 4-bit `M_ROLE_*`.
pub const HERO_ATTR_HAS_HD_UV: u8 = 0x10;
pub const HERO_ATTR_IS_CORNEA: u8 = 0x20;
/// Set on `Class::Body` vertices whose `hd_uv` samples native 1K/2K `body_albedo`/`body_normal`.
pub const HERO_ATTR_IS_HD_BODY: u8 = 0x40;
/// Set on synthesized 3D micro-groom hair/brow/lash strands (ribbon UV in `hd_uv`, subtype in `attrs[0]`).
pub const HERO_ATTR_MICRO_GROOM: u8 = 0x80;

/// Synthesized 3D micro-groom strand subtype packed into `HeroVertexExtra::attrs[0]`
/// whenever `HERO_ATTR_MICRO_GROOM` is set.
pub const HERO_GROOM_NONE: u8 = 0;
pub const HERO_GROOM_FLYAWAY: u8 = 1;
pub const HERO_GROOM_EYEBROW: u8 = 2;
pub const HERO_GROOM_EYELASH: u8 = 3;
/// Individual slanted 3D male facial stubble whisker blades (`M_ROLE_BROW_LASH`, `attrs[2]` = salt-and-pepper seed).
pub const HERO_GROOM_STUBBLE: u8 = 4;
/// Layered curved 3D cranial hair strand cards (`M_ROLE_HAIR`, `hd_uv` sampling 8-column 2K `hair-strands-atlas.png`).
pub const HERO_GROOM_SCALP_CARD: u8 = 5;
/// Wet lower-eyelid tear meniscus & inner lacrimal caruncle ribbon (`M_ROLE_CORNEA_IRIS | HERO_ATTR_IS_CORNEA`).
pub const HERO_GROOM_TEAR_MENISCUS: u8 = 6;
/// A scalp-bound lock covering the same hair volume through all detail levels.
pub const HERO_GROOM_LOCK: u8 = 8;

/// `HeroInstanceData::rig_info[3]` bit flags.
pub const HERO_FLAG_MORPHS: u32 = 1 << 0;
pub const HERO_FLAG_HD_HEAD: u32 = 1 << 1;
pub const HERO_FLAG_SEATED: u32 = 1 << 3;
pub const HERO_EYE_COLOR_SHIFT: u32 = 4;
/// Eight iris tiles, identical to the three-bit lookup in the eye shader.
pub const HERO_EYE_COLOR_MASK: u32 = 0x7 << HERO_EYE_COLOR_SHIFT;
pub const HERO_FLAG_IN_BORE: u32 = 1 << 8;
/// Male avatar flag for subtle lower-jaw/upper-lip cool chromophore & stubble micro-relief.
pub const HERO_FLAG_IS_MALE: u32 = 1 << 9;
/// Dominant upper-body cloth fabric weave hint (`0=cotton, 1=knit, 2=denim, 3=wool`).
pub const HERO_CLOTH_KIND_SHIFT: u32 = 10;
pub const HERO_CLOTH_KIND_MASK: u32 = 0x3 << HERO_CLOTH_KIND_SHIFT;
pub const HERO_CLOTH_COTTON: u32 = 0;
pub const HERO_CLOTH_KNIT: u32 = 1;
pub const HERO_CLOTH_DENIM: u32 = 2;
pub const HERO_CLOTH_WOOL: u32 = 3;
/// Set when `hd_heads[hd_layer]` includes native 1K/2K `body_albedo_bc3` & `body_normal_bc5`.
pub const HERO_FLAG_HAS_HD_BODY: u32 = 1 << 12;
/// Age / wrinkle maturity tier in bits `13..14` (`0=young, 1=adult, 2=mature, 3=elder`).
pub const HERO_AGE_SHIFT: u32 = 13;
pub const HERO_AGE_MASK: u32 = 0x3 << HERO_AGE_SHIFT;
/// Enables 3D volumetric jaw/chin/upper-lip facial stubble shells on male heroes.
pub const HERO_FLAG_STUBBLE: u32 = 1 << 15;
/// Enables subtle organic nose-bridge & upper-cheek sun-freckles in `people_hero_skin.wgsl`.
pub const HERO_FLAG_FRECKLES: u32 = 1 << 16;
/// (`--struck-joints`) Drawn before anyone nearer, as far as `pose_pool::STRUCK_RADIUS_M`: a person
/// whom a car knocked down, whose fall the crowd's baked poses cannot show.
pub const HERO_FLAG_STRUCK: u32 = 1 << 7;
const _: () = assert!(HERO_FLAG_STRUCK & HERO_EYE_COLOR_MASK == 0);
/// Sampled cheek skin melanin index in bits `24..31` (`0` = fairest pale .. `255` = deepest melanin).
pub const HERO_MELANIN_SHIFT: u32 = 24;
pub const HERO_MELANIN_MASK: u32 = 0xff << HERO_MELANIN_SHIFT;

/// `.eohair` strand groom kind values (`#207` locked binary spec).
pub const EOHAIR_KIND_SCALP: u32 = 0;
pub const EOHAIR_KIND_EYEBROW: u32 = 1;
pub const EOHAIR_KIND_EYELASH: u32 = 2;
pub const EOHAIR_KIND_STUBBLE: u32 = 3;
pub const EOHAIR_KIND_BEARD: u32 = 4;

/// One `.eohair` strand descriptor (32 bytes, GPU-ready, sorted ascending by `lod_priority`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct EoHairStrand {
    /// 0-based triangle index in canonical LOD0 `prim 0` (`dna_face_skin`).
    pub tri_idx: u32,
    /// Barycentric weight for triangle vertex 0 (`w2 = 1.0 - bary_u - bary_v`).
    pub bary_u: f32,
    /// Barycentric weight for triangle vertex 1.
    pub bary_v: f32,
    /// Strand root radius in metres (shader clamps minimum screen coverage >= 1 px).
    pub root_radius: f32,
    /// Strand tip radius in metres.
    pub tip_radius: f32,
    /// Stiffness `[0..1]` (`1.0` = rigid stubble/lash, `0.15` = flowing long hair).
    pub stiffness: f32,
    /// Packed `[0..15]=clump_id, [16..23]=seed, [24..31]=melanin_var (128=neutral)`.
    pub clump_seed_mel: u32,
    /// Spatially stratified `[0..1)` LOD thinning key (pre-sorted ascending).
    pub lod_priority: f32,
}
const _: () = assert!(std::mem::size_of::<EoHairStrand>() == 32);

/// Cooked `.eohair` GPU 3D strand groom stored in `Library::strand_grooms`.
#[derive(Clone, Debug, Default)]
pub struct HeroStrandGroom {
    pub id: String,
    /// `EOHAIR_KIND_*` (`0=scalp_hair, 1=eyebrow, 2=eyelash, 3=facial_stubble, 4=facial_beard`).
    pub kind: u32,
    pub flags: u32,
    pub strand_count: u32,
    pub verts_per_strand: u32,
    pub attach_prim_idx: u32,
    pub attach_tri_count: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub default_color_lin: [f32; 3],
    pub strands: Vec<EoHairStrand>,
    /// Flattened `(ox, oy, oz, t)` control vertices in root triangle `(T, B, N)` frame (`strand_count * verts_per_strand`).
    pub control_verts: Vec<[f32; 4]>,
}

/// Per-frame GPU 3D strand draw instance emitted in `HeroFrameOutput::strand_instances` (32 bytes, Pod).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct HeroStrandInstance {
    /// Index into `HeroFrameOutput::instances` (`0..HERO_MAX_SLOTS`).
    pub hero_slot: u32,
    /// Index into `Library::strand_grooms`.
    pub groom_id: u32,
    /// First index in `Library::indices` of `prim 0` (`dna_face_skin`), vertex indices relative to `base_vertex`.
    pub face_first_index: u32,
    /// Low 4 bits = `EOHAIR_KIND_*` (`0..=4`), remaining bits reserved.
    pub flags: u32,
    /// Linear RGB hair/brow/lash/beard tint (`xyz`) + root-to-tip melanin gradient (`w`, `0..1`).
    pub color_tint: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroStrandInstance>() == 32);

/// Per-vertex hero extension record (16 bytes), 1:1 with `Library::vertices` when hero cooking is enabled.
/// Keeps `AgentVertex` at 32 bytes so the default crowd pipeline pays zero cost.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct HeroVertexExtra {
    /// Smooth orthonormal MikkTSpace-style vertex tangent: snorm8 xyz + handedness sign w (+127 or -127).
    pub tangent: [i8; 4],
    /// `[0]`: baked local skin thickness 0..255 (thin ears/nostrils/lips near 0, cranium near 255).
    /// `[1]`: hair root-to-tip, facial oiliness or fitted portrait body
    /// hinge radius in half millimetres (zero off a bending joint).
    /// `[2]`: hair strand ID (0..255) or vertex cavity/AO (0..255).
    /// `[3]`: low 4 bits = `M_ROLE_*` (0..15) | `0x10` has_hd_uv | `0x20` is_cornea_shell.
    pub attrs: [u8; 4],
    /// Native un-packed 1K/2K head/hair UV (unorm16x2, 0..65535 -> 0..1).
    pub hd_uv: [u16; 2],
    /// Index into `Library::morph_headers` (`u32::MAX` if this vertex has no morph targets).
    pub morph_vertex: u32,
}
const _: () = assert!(std::mem::size_of::<HeroVertexExtra>() == 16);

/// Per-morphed-vertex sparse delta range (8 bytes) into `Library::morph_deltas`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct HeroMorphHeader {
    pub delta_offset: u32,
    pub delta_count: u32,
}
const _: () = assert!(std::mem::size_of::<HeroMorphHeader>() == 8);

/// One sparse fp16 morph target delta (16 bytes), directly unpacked via WGSL `unpack2x16float`.
/// - `shape_and_dx`: low 16 bits = shape index (`0..66`) or EOH2 corrective key, high 16 bits = fp16 `dx`
/// - `dy_dz`: low 16 bits = fp16 `dy`, high 16 bits = fp16 `dz`
/// - `dnx_dny`: low 16 bits = fp16 `dnx`, high 16 bits = fp16 `dny`
/// - `dnz_pad`: low 16 bits = fp16 `dnz`, high 16 bits = signed fp16
///   area compression on fitted portrait skin (zero on all other meshes)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct HeroMorphDelta {
    pub shape_and_dx: u32,
    pub dy_dz: u32,
    pub dnx_dny: u32,
    pub dnz_pad: u32,
}
const _: () = assert!(std::mem::size_of::<HeroMorphDelta>() == 16);

/// Per-frame GPU descriptor for one active near-field Hero NPC (128 bytes, 16-byte aligned).
/// Consumed by `eo-render`'s `people_skin_morph.wgsl` and `people_hero_{skin,eye,hair}.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct HeroInstanceData {
    /// World position (xyz) and uniform scale (w).
    pub pos_scale: [f32; 4],
    /// World orientation quaternion (x, y, z, w).
    pub rot: [f32; 4],
    /// `[base_vertex, vert_count, dyn_vb_offset, ag_agent_index]`.
    pub mesh_slice: [u32; 4],
    /// `[live_slot, joint_count, hd_layer, flags]`.
    pub rig_info: [u32; 4],
    /// `[flush (-0.5..1), pupil (0..1), brow_wrinkle (0..1), smile_wrinkle (0..1)]`.
    pub physiology: [f32; 4],
    /// `[world_target_x, world_target_y, world_target_z, blink (0..1)]`.
    pub eye_target: [f32; 4],
    /// `[inertia_x, inertia_y, inertia_z, wetness (0..1)]`.
    pub hair_dynamics: [f32; 4],
    /// `[hair_tint_r, hair_tint_g, hair_tint_b, blend (0..1)]`.
    pub hair_tint: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroInstanceData>() == 128);

/// Per-frame near-field hero payload emitted alongside `Vec<GpuAgent>` when live pose / hero rendering is enabled.
#[derive(Clone, Debug, Default)]
pub struct HeroFrameOutput {
    /// Active near-field hero descriptors (at most `HERO_MAX_SLOTS`).
    pub instances: Vec<HeroInstanceData>,
    /// Live joint skinning matrices: `instances.len() * HERO_MAX_JOINTS * 3` `vec4<f32>` rows.
    pub live_bones: Vec<[f32; 4]>,
    /// Active morph weights: `instances.len() * HERO_MORPH_WEIGHTS` floats.
    pub morph_weights: Vec<f32>,
    /// Indices into `FeedOutput::agents` that are rendered by `people_hero` this frame.
    pub crowd_dedup_indices: Vec<u32>,
    /// Active GPU 3D strand hair/brow/lash/beard instances for Unified DNA heroes (empty on Rocketbox/`medium`).
    pub strand_instances: Vec<HeroStrandInstance>,
}


/// sRGB byte to linear.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// sRGB byte to linear, bit-exact on every platform (`f32::powf` differs by an
/// ULP between system libms, and the bound car-material rows are hashed).
const SRGB_LINEAR_8: [u32; 256] = [
    0x00000000, 0x399f22b4, 0x3a1f22b4, 0x3a6eb40e, 0x3a9f22b4, 0x3ac6eb61, 0x3aeeb40e, 0x3b0b3e5d, 0x3b1f22b4, 0x3b33070b, 0x3b46eb61, 0x3b5b518d, 0x3b70f18d, 0x3b83e1c6, 0x3b8fe616, 0x3b9c87fd,
    0x3ba9c9b7, 0x3bb7ad6f, 0x3bc63549, 0x3bd56361, 0x3be539c1, 0x3bf5ba70, 0x3c0373b5, 0x3c0c6152, 0x3c15a703, 0x3c1f45be, 0x3c293e6b, 0x3c3391f7, 0x3c3e4149, 0x3c494d43, 0x3c54b6c7, 0x3c607eb1,
    0x3c6ca5df, 0x3c792d22, 0x3c830aa8, 0x3c89af9f, 0x3c9085db, 0x3c978dc5, 0x3c9ec7c2, 0x3ca63433, 0x3cadd37d, 0x3cb5a601, 0x3cbdac20, 0x3cc5e639, 0x3cce54ab, 0x3cd6f7d5, 0x3cdfd010, 0x3ce8ddb9,
    0x3cf2212c, 0x3cfb9ac1, 0x3d02a569, 0x3d0798dc, 0x3d0ca7e6, 0x3d11d2af, 0x3d171963, 0x3d1c7c2e, 0x3d21fb3c, 0x3d2796b2, 0x3d2d4ebb, 0x3d332380, 0x3d39152b, 0x3d3f23e3, 0x3d454fd1, 0x3d4b991c,
    0x3d51ffef, 0x3d58846a, 0x3d5f26b7, 0x3d65e6fe, 0x3d6cc564, 0x3d73c20f, 0x3d7add29, 0x3d810b68, 0x3d84b795, 0x3d887330, 0x3d8c3e4a, 0x3d9018f6, 0x3d940345, 0x3d97fd4a, 0x3d9c0716, 0x3da020bb,
    0x3da44a4b, 0x3da883d7, 0x3daccd70, 0x3db12728, 0x3db59112, 0x3dba0b3b, 0x3dbe95b5, 0x3dc33092, 0x3dc7dbe2, 0x3dcc97b6, 0x3dd1641f, 0x3dd6412c, 0x3ddb2eef, 0x3de02d77, 0x3de53cd5, 0x3dea5d19,
    0x3def8e52, 0x3df4d091, 0x3dfa23e8, 0x3dff8861, 0x3e027f07, 0x3e054280, 0x3e080ea3, 0x3e0ae378, 0x3e0dc105, 0x3e10a754, 0x3e13966b, 0x3e168e52, 0x3e198f10, 0x3e1c98ad, 0x3e1fab30, 0x3e22c6a3,
    0x3e25eb09, 0x3e29186c, 0x3e2c4ed0, 0x3e2f8e41, 0x3e32d6c4, 0x3e362861, 0x3e39831e, 0x3e3ce703, 0x3e405416, 0x3e43ca5f, 0x3e4749e4, 0x3e4ad2ae, 0x3e4e64c2, 0x3e520027, 0x3e55a4e6, 0x3e595303,
    0x3e5d0a8b, 0x3e60cb7c, 0x3e6495e0, 0x3e6869bf, 0x3e6c4720, 0x3e702e0c, 0x3e741e84, 0x3e781890, 0x3e7c1c38, 0x3e8014c2, 0x3e82203c, 0x3e84308d, 0x3e8645ba, 0x3e885fc5, 0x3e8a7eb2, 0x3e8ca283,
    0x3e8ecb3d, 0x3e90f8e1, 0x3e932b74, 0x3e9562f8, 0x3e979f71, 0x3e99e0e2, 0x3e9c274e, 0x3e9e72b7, 0x3ea0c322, 0x3ea31892, 0x3ea57308, 0x3ea7d289, 0x3eaa3718, 0x3eaca0b7, 0x3eaf0f69, 0x3eb18333,
    0x3eb3fc18, 0x3eb67a18, 0x3eb8fd37, 0x3ebb8579, 0x3ebe12e1, 0x3ec0a571, 0x3ec33d2d, 0x3ec5da17, 0x3ec87c33, 0x3ecb2383, 0x3ecdd00b, 0x3ed081cd, 0x3ed338cc, 0x3ed5f50b, 0x3ed8b68d, 0x3edb7d54,
    0x3ede4965, 0x3ee11ac1, 0x3ee3f16b, 0x3ee6cd67, 0x3ee9aeb7, 0x3eec955d, 0x3eef815d, 0x3ef272ba, 0x3ef56976, 0x3ef86594, 0x3efb6717, 0x3efe6e02, 0x3f00bd2d, 0x3f02460e, 0x3f03d1a7, 0x3f055ff9,
    0x3f06f106, 0x3f0884cf, 0x3f0a1b56, 0x3f0bb49b, 0x3f0d50a0, 0x3f0eef67, 0x3f1090f1, 0x3f12353e, 0x3f13dc51, 0x3f15862b, 0x3f1732cd, 0x3f18e239, 0x3f1a946f, 0x3f1c4971, 0x3f1e0141, 0x3f1fbbdf,
    0x3f21794e, 0x3f23398e, 0x3f24fca0, 0x3f26c286, 0x3f288b41, 0x3f2a56d3, 0x3f2c253d, 0x3f2df680, 0x3f2fca9e, 0x3f31a197, 0x3f337b6c, 0x3f355820, 0x3f3737b3, 0x3f391a26, 0x3f3aff7c, 0x3f3ce7b5,
    0x3f3ed2d2, 0x3f40c0d4, 0x3f42b1be, 0x3f44a590, 0x3f469c4b, 0x3f4895f1, 0x3f4a9282, 0x3f4c9201, 0x3f4e946e, 0x3f5099cb, 0x3f52a218, 0x3f54ad57, 0x3f56bb8a, 0x3f58ccb0, 0x3f5ae0cd, 0x3f5cf7e0,
    0x3f5f11ec, 0x3f612eee, 0x3f634eef, 0x3f6571e9, 0x3f6797e3, 0x3f69c0d6, 0x3f6beccd, 0x3f6e1bbf, 0x3f704db8, 0x3f7282af, 0x3f74baae, 0x3f76f5ae, 0x3f7933b9, 0x3f7b74c6, 0x3f7db8e0, 0x3f800000,
];

/// `#rrggbb` to linear RGB.
pub fn hex_linear(hex: &str) -> [f32; 3] {
    let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0xffffff);
    [((v >> 16) & 255) as usize, ((v >> 8) & 255) as usize, (v & 255) as usize]
        .map(|i| f32::from_bits(SRGB_LINEAR_8[i]))
}

/// `#rrggbb` packed as the instance colour (r, g, b, 255 in bytes, sRGB).
pub fn hex_packed(hex: &str) -> u32 {
    let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0xffffff);
    ((v >> 16) & 255) | (((v >> 8) & 255) << 8) | ((v & 255) << 16) | (255 << 24)
}
